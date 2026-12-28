"""
03_dste_texture_xpu.py

DSTE v1.1.2 guarded feature extraction on Intel XPU.
The main experiment uses lbp_direction. Colour is retained for optional ablations.
Normal distance calibration holds out each entire reference image in turn.

Run from the project root:
  python scripts/03_dste_texture_xpu.py --category carpet --seed 42 --ablation lbp_direction

Expected project layout:
  data/mvtec_ad/<category>/...
  results/4shot_reference/reference_manifest_seed_<seed>.csv
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from PIL import Image
from scipy.ndimage import label as connected_components
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)
import torch
import torch.nn.functional as F


# ============================================================
# 1. Fixed experiment configuration
# ============================================================

ROOT = Path(__file__).resolve().parent.parent
DATA_ROOT = ROOT / "data" / "mvtec_ad"
REFERENCE_ROOT = ROOT / "results" / "4shot_reference"

CATEGORIES = ["carpet", "grid", "leather", "tile", "wood"]
SEEDS = [42, 123, 2025]
EXPECTED_TEST_COUNTS = {
    "carpet": (28, 89),
    "grid": (21, 57),
    "leather": (32, 92),
    "tile": (33, 84),
    "wood": (19, 60),
}

IMAGE_SIZE = 240
CELL_SIZE = 16
GRID_SIZE = IMAGE_SIZE // CELL_SIZE

LBP_POINTS = 8
LBP_RADII = (1, 2, 3)
UNIFORM_BINS = 10
ORIENTATION_BINS = 8
NN_K = 3

CALIBRATION_Q_LOW = 0.95
CALIBRATION_Q_HIGH = 0.99
IMAGE_TOP_RATIO = 0.05
FIXED_THRESHOLD = 0.50

# Fixed weights are declared before looking at test results.
ABLATION_WEIGHTS = {
    # Existing pilot settings retained for reproducibility.
    "lbp": {"lbp": 1.0},
    "lbp_direction": {"lbp": 0.67, "direction": 0.33},
    "lbp_color": {"lbp": 0.67, "color": 0.33},
    "full": {"lbp": 0.50, "direction": 0.25, "color": 0.25},

    # New targeted ablations: isolate color and test direction+color
    # without the currently weak LBP branch.
    "color_only": {"color": 1.0},
    "direction_color": {"direction": 0.50, "color": 0.50},
}
IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}


# ============================================================
# 2. General utilities
# ============================================================

def cpu_bilinear_reference(cells: np.ndarray) -> np.ndarray:
    """Independent NumPy CPU check for PyTorch bilinear, align_corners=False."""
    if cells.shape != (GRID_SIZE, GRID_SIZE) or not np.isfinite(cells).all():
        raise ValueError(f"Invalid cell grid: shape={cells.shape}")
    # Map output pixel centers to input pixels, with edge-value padding.
    coords = (np.arange(IMAGE_SIZE, dtype=np.float64) + 0.5) * (
        GRID_SIZE / IMAGE_SIZE
    ) - 0.5
    coords = np.clip(coords, 0, GRID_SIZE - 1)
    lo = np.floor(coords).astype(np.intp)
    hi = np.minimum(lo + 1, GRID_SIZE - 1)
    w = coords - lo
    rows = cells[lo, :] * (1.0 - w[:, None]) + cells[hi, :] * w[:, None]
    return (rows[:, lo] * (1.0 - w[None, :]) + rows[:, hi] * w[None, :]).astype(
        np.float32
    )


def check_pixel_map(pixel_map: np.ndarray, cells: np.ndarray, key: str) -> float:
    """Reject a wrong XPU map before writing it, even if values are in range."""
    if pixel_map.shape != (IMAGE_SIZE, IMAGE_SIZE) or not np.isfinite(pixel_map).all():
        raise RuntimeError(f"Invalid XPU map before save: {key}; shape={pixel_map.shape}")
    if pixel_map.min() < -1e-6 or pixel_map.max() > 1.000001:
        raise RuntimeError(
            f"XPU pixel map outside [0,1] before save: {key}; "
            f"min={pixel_map.min():.9g}, max={pixel_map.max():.9g}"
        )
    reference = cpu_bilinear_reference(cells)
    max_diff = float(np.max(np.abs(pixel_map - reference)))
    if max_diff > 1e-6:
        raise RuntimeError(
            f"XPU/CPU map mismatch before save: {key}; max_abs_diff={max_diff:.9g}; "
            f"xpu_mean={pixel_map.mean():.9g}; cpu_mean={reference.mean():.9g}"
        )
    return max_diff


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def popcount8_xpu(value: torch.Tensor) -> torch.Tensor:
    value = value - torch.bitwise_and(
        torch.bitwise_right_shift(value, 1), 0x55
    )
    value = torch.bitwise_and(value, 0x33) + torch.bitwise_and(
        torch.bitwise_right_shift(value, 2), 0x33
    )
    value = torch.bitwise_and(
        value + torch.bitwise_right_shift(value, 4), 0x0F
    )
    return value


def encode_uniform_lbp_xpu(lbp_code: torch.Tensor) -> torch.Tensor:
    rotated = torch.bitwise_and(
        torch.bitwise_or(
            torch.bitwise_left_shift(lbp_code, 1),
            torch.bitwise_right_shift(lbp_code, 7),
        ),
        0xFF,
    )
    transitions = torch.bitwise_xor(lbp_code, rotated)
    transition_count = popcount8_xpu(transitions)
    one_count = popcount8_xpu(lbp_code)
    return torch.where(
        transition_count <= 2,
        one_count,
        torch.full_like(one_count, 9),
    )


def load_rgb_gray_xpu(
    image_path: Path,
    device: torch.device,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Decode/resize on CPU, then transfer RGB and grayscale tensors to XPU."""
    with Image.open(image_path) as image:
        rgb_image = image.convert("RGB").resize(
            (IMAGE_SIZE, IMAGE_SIZE),
            resample=Image.Resampling.BICUBIC,
        )
        gray_image = image.convert("L").resize(
            (IMAGE_SIZE, IMAGE_SIZE),
            resample=Image.Resampling.BICUBIC,
        )
        rgb_array = np.asarray(rgb_image, dtype=np.uint8).copy()
        gray_array = np.asarray(gray_image, dtype=np.uint8).copy()

    rgb = torch.from_numpy(rgb_array).to(
        device=device, dtype=torch.float32
    ).permute(2, 0, 1).unsqueeze(0).div_(255.0)

    gray = torch.from_numpy(gray_array).to(
        device=device, dtype=torch.float32
    ).unsqueeze(0).unsqueeze(0).div_(255.0)

    return rgb, gray


# ============================================================
# 3. Feature branch A: original multi-scale uniform LBP
# ============================================================

def extract_multiscale_lbp(gray: torch.Tensor) -> torch.Tensor:
    """
    Original 30-D LBP descriptor per 16x16 cell.
    Input:  [1, 1, 240, 240] on XPU.
    Output: [225, 30] on XPU.
    """
    if gray.device.type != "xpu":
        raise RuntimeError(f"LBP input must be on XPU, got {gray.device}.")
    if tuple(gray.shape) != (1, 1, IMAGE_SIZE, IMAGE_SIZE):
        raise ValueError(f"Unexpected grayscale shape: {tuple(gray.shape)}")

    _, _, height, width = gray.shape
    scale_histograms = []

    bin_indices = torch.arange(
        UNIFORM_BINS,
        device=gray.device,
        dtype=torch.long,
    ).view(1, UNIFORM_BINS, 1, 1)

    for radius in LBP_RADII:
        padded = F.pad(
            gray,
            (radius, radius, radius, radius),
            mode="reflect",
        )
        center = padded[
            :, :, radius:radius + height, radius:radius + width
        ]
        lbp_code = torch.zeros_like(center, dtype=torch.long)

        for point in range(LBP_POINTS):
            angle = 2.0 * math.pi * point / LBP_POINTS
            dx = radius * math.cos(angle)
            dy = -radius * math.sin(angle)

            x_floor, x_ceil = math.floor(dx), math.ceil(dx)
            y_floor, y_ceil = math.floor(dy), math.ceil(dy)
            wx, wy = dx - x_floor, dy - y_floor

            def sample_at(offset_y: int, offset_x: int) -> torch.Tensor:
                y0 = radius + offset_y
                x0 = radius + offset_x
                return padded[:, :, y0:y0 + height, x0:x0 + width]

            v00 = sample_at(y_floor, x_floor)
            v01 = sample_at(y_floor, x_ceil)
            v10 = sample_at(y_ceil, x_floor)
            v11 = sample_at(y_ceil, x_ceil)
            neighbour = (
                (1.0 - wy) * (1.0 - wx) * v00
                + (1.0 - wy) * wx * v01
                + wy * (1.0 - wx) * v10
                + wy * wx * v11
            )
            bit = (neighbour >= center).to(torch.long)
            lbp_code = lbp_code + bit * (1 << point)

        uniform_code = encode_uniform_lbp_xpu(lbp_code)
        torch.xpu.synchronize()

        one_hot = (
            uniform_code.squeeze(1).unsqueeze(1) == bin_indices
        ).to(dtype=torch.float32)

        histogram = F.avg_pool2d(
            one_hot,
            kernel_size=CELL_SIZE,
            stride=CELL_SIZE,
        )
        torch.xpu.synchronize()

        del one_hot, uniform_code, lbp_code, padded, center

        if tuple(histogram.shape) != (
            1, UNIFORM_BINS, GRID_SIZE, GRID_SIZE
        ):
            raise RuntimeError(
                f"Unexpected LBP histogram shape: {tuple(histogram.shape)}"
            )
        scale_histograms.append(histogram)

    combined = torch.cat(scale_histograms, dim=1)
    descriptors = (
        combined.squeeze(0)
        .permute(1, 2, 0)
        .reshape(GRID_SIZE * GRID_SIZE, len(LBP_RADII) * UNIFORM_BINS)
    )
    return F.normalize(descriptors, p=2, dim=1, eps=1e-8)


# ============================================================
# 4. Feature branch B: gradient-orientation histogram
# ============================================================

def extract_orientation_descriptors(gray: torch.Tensor) -> torch.Tensor:
    """
    Sobel gradient-orientation histogram per 16x16 cell.
    Uses unsigned orientations in [0, pi), with magnitude weighting.
    Output: [225, 8] L2-normalized descriptors on XPU.
    """
    if gray.device.type != "xpu":
        raise RuntimeError("Orientation input must be on Intel XPU.")

    kx = torch.tensor(
        [[-1.0, 0.0, 1.0],
         [-2.0, 0.0, 2.0],
         [-1.0, 0.0, 1.0]],
        device=gray.device,
        dtype=gray.dtype,
    ).view(1, 1, 3, 3) / 8.0

    ky = torch.tensor(
        [[-1.0, -2.0, -1.0],
         [0.0, 0.0, 0.0],
         [1.0, 2.0, 1.0]],
        device=gray.device,
        dtype=gray.dtype,
    ).view(1, 1, 3, 3) / 8.0

    gx = F.conv2d(gray, kx, padding=1)
    gy = F.conv2d(gray, ky, padding=1)
    magnitude = torch.sqrt(gx.square() + gy.square() + 1e-12)

    angle = torch.remainder(torch.atan2(gy, gx), math.pi)
    bin_index = torch.floor(
        angle * (ORIENTATION_BINS / math.pi)
    ).to(torch.long).clamp(0, ORIENTATION_BINS - 1)

    bins = torch.arange(
        ORIENTATION_BINS,
        device=gray.device,
        dtype=torch.long,
    ).view(1, ORIENTATION_BINS, 1, 1)

    weighted_one_hot = (
        (bin_index == bins).to(torch.float32)
        * magnitude
    )
    histograms = F.avg_pool2d(
        weighted_one_hot,
        kernel_size=CELL_SIZE,
        stride=CELL_SIZE,
    )
    histograms = histograms / (
        histograms.sum(dim=1, keepdim=True) + 1e-8
    )

    descriptors = (
        histograms.squeeze(0)
        .permute(1, 2, 0)
        .reshape(GRID_SIZE * GRID_SIZE, ORIENTATION_BINS)
    )
    return F.normalize(descriptors, p=2, dim=1, eps=1e-8)


# ============================================================
# 5. Feature branch C: local opponent-colour statistics
# ============================================================

def extract_colour_descriptors(rgb: torch.Tensor) -> torch.Tensor:
    """
    Local opponent-colour mean/std per 16x16 cell.
    Opponent channels:
      c1 = R - G
      c2 = B - (R + G)/2
    Output: [225, 4] raw descriptors on XPU.
    """
    if rgb.device.type != "xpu":
        raise RuntimeError("Colour input must be on Intel XPU.")
    if tuple(rgb.shape) != (1, 3, IMAGE_SIZE, IMAGE_SIZE):
        raise ValueError(f"Unexpected RGB shape: {tuple(rgb.shape)}")

    red = rgb[:, 0:1]
    green = rgb[:, 1:2]
    blue = rgb[:, 2:3]

    opponent = torch.cat(
        [
            red - green,
            blue - 0.5 * (red + green),
        ],
        dim=1,
    )

    mean = F.avg_pool2d(
        opponent,
        kernel_size=CELL_SIZE,
        stride=CELL_SIZE,
    )
    second_moment = F.avg_pool2d(
        opponent.square(),
        kernel_size=CELL_SIZE,
        stride=CELL_SIZE,
    )
    variance = (second_moment - mean.square()).clamp_min(0.0)
    std = torch.sqrt(variance + 1e-8)

    descriptors = torch.cat([mean, std], dim=1)
    descriptors = (
        descriptors.squeeze(0)
        .permute(1, 2, 0)
        .reshape(GRID_SIZE * GRID_SIZE, 4)
    )
    # The opponent channels have a fixed physical range, so use L2
    # normalization rather than fitting a scaler on the four references.
    # This also keeps leave-one-reference-image-out calibration honest:
    # a held-out reference image never contributes to its own normalizer.
    return F.normalize(
        descriptors, p=2, dim=1, eps=1e-8
    )


# ============================================================
# 6. Similarity, calibration and score mapping
# ============================================================

def topk_cosine_distance(
    query: torch.Tensor,
    memory: torch.Tensor,
    k: int = NN_K,
) -> torch.Tensor:
    if query.device.type != "xpu" or memory.device.type != "xpu":
        raise RuntimeError("Query and memory descriptors must both be on XPU.")
    if query.ndim != 2 or memory.ndim != 2:
        raise ValueError("Descriptors must be two-dimensional.")
    if query.shape[1] != memory.shape[1]:
        raise ValueError("Query and memory descriptor dimensions do not match.")

    similarities = query @ memory.T
    actual_k = min(k, memory.shape[0])
    nearest = torch.topk(
        similarities,
        k=actual_k,
        dim=1,
        largest=True,
        sorted=True,
    ).values
    return (1.0 - nearest.mean(dim=1)).clamp(0.0, 2.0)


def sorted_quantile(values: torch.Tensor, quantile: float) -> torch.Tensor:
    sorted_values = torch.sort(values.flatten()).values
    index = int(math.ceil(quantile * (sorted_values.numel() - 1)))
    return sorted_values[index]


def calibrate_one_branch(
    reference_descriptors: List[torch.Tensor],
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Leave-one-reference-image-out calibration.
    A robust scale floor prevents a very narrow Q95-Q99 interval from
    becoming the only scale factor.
    """
    calibration_parts = []

    for held_out in range(len(reference_descriptors)):
        memory = torch.cat(
            [
                descriptor
                for index, descriptor in enumerate(reference_descriptors)
                if index != held_out
            ],
            dim=0,
        )
        query = reference_descriptors[held_out]
        calibration_parts.append(
            topk_cosine_distance(query, memory, NN_K)
        )

    calibration = torch.cat(calibration_parts, dim=0)
    if not torch.isfinite(calibration).all():
        raise RuntimeError("Non-finite normal calibration distances.")

    q_low = sorted_quantile(calibration, CALIBRATION_Q_LOW)
    q_high = sorted_quantile(calibration, CALIBRATION_Q_HIGH)
    median = sorted_quantile(calibration, 0.50)
    mad = sorted_quantile(torch.abs(calibration - median), 0.50)
    robust_scale = 1.4826 * mad
    quantile_scale = q_high - q_low
    denominator = torch.maximum(
        robust_scale,
        quantile_scale,
    ).clamp_min(1e-6)

    return calibration, q_low, q_high, denominator


def map_distance_to_score(
    distances: torch.Tensor,
    q_low: torch.Tensor,
    denominator: torch.Tensor,
) -> torch.Tensor:
    """
    Normal-only calibrated anomaly score in [0,1].
    q95 is the lower anchor; denominator is the larger of Q99-Q95
    and the robust MAD scale.
    """
    return ((distances - q_low) / denominator).clamp(0.0, 1.0)


# ============================================================
# 7. Metrics
# ============================================================

def f1_max(labels: np.ndarray, scores: np.ndarray) -> float:
    precision, recall, _ = precision_recall_curve(labels, scores)
    denominator = precision + recall
    f1 = np.divide(
        2.0 * precision * recall,
        denominator,
        out=np.zeros_like(denominator),
        where=denominator > 0,
    )
    return float(np.max(f1))


def fixed_metrics(
    labels: np.ndarray,
    scores: np.ndarray,
    threshold: float,
) -> dict:
    labels = np.asarray(labels, dtype=np.uint8).ravel()
    scores = np.asarray(scores, dtype=np.float64).ravel()
    predictions = (scores >= threshold).astype(np.uint8)

    tp = int(np.sum((predictions == 1) & (labels == 1)))
    fp = int(np.sum((predictions == 1) & (labels == 0)))
    fn = int(np.sum((predictions == 0) & (labels == 1)))
    tn = int(np.sum((predictions == 0) & (labels == 0)))

    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    specificity = tn / (tn + fp) if tn + fp else 0.0
    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall else 0.0
    )
    iou = tp / (tp + fp + fn) if tp + fp + fn else 0.0

    return {
        "Accuracy": float(accuracy_score(labels, predictions)),
        "Precision": precision,
        "Recall": recall,
        "F1": f1,
        "IoU": iou,
        "Specificity": specificity,
        "BalancedAccuracy": (recall + specificity) / 2.0,
        "TN": tn,
        "FP": fp,
        "FN": fn,
        "TP": tp,
    }


def calculate_aupro(
    masks: np.ndarray,
    maps: np.ndarray,
    fpr_limit: float = 0.30,
) -> Tuple[float, int]:
    weights = np.ones(masks.shape, dtype=np.float64)
    region_count = 0

    for index, mask in enumerate(masks):
        regions, count = connected_components(
            mask.astype(np.uint8),
            structure=np.ones((3, 3), dtype=np.uint8),
        )
        region_count += int(count)
        if count:
            counts = np.bincount(regions.ravel())
            positive = regions > 0
            weights[index][positive] = 1.0 / counts[regions[positive]]

    if region_count == 0 or not np.any(masks == 0):
        return float("nan"), region_count

    fpr, pro, _ = roc_curve(
        masks.ravel().astype(np.uint8),
        maps.ravel().astype(np.float64),
        sample_weight=weights.ravel(),
        drop_intermediate=True,
    )

    end = int(np.searchsorted(fpr, fpr_limit, side="right"))
    if end == 0:
        return 0.0, region_count

    xs = fpr[:end]
    ys = pro[:end]

    if xs[-1] < fpr_limit and end < len(fpr):
        x0, x1 = fpr[end - 1], fpr[end]
        y0, y1 = pro[end - 1], pro[end]
        if x1 > x0:
            boundary = y0 + (y1 - y0) * (
                fpr_limit - x0
            ) / (x1 - x0)
            xs = np.append(xs, fpr_limit)
            ys = np.append(ys, boundary)

    if xs[-1] < fpr_limit:
        xs = np.append(xs, fpr_limit)
        ys = np.append(ys, ys[-1])

    area = np.sum((ys[1:] + ys[:-1]) * np.diff(xs) * 0.5)
    return float(area / fpr_limit), region_count


def evaluate_branch(
    branch_name: str,
    image_labels: np.ndarray,
    image_scores: np.ndarray,
    pixel_labels: np.ndarray,
    pixel_scores: np.ndarray,
    masks: np.ndarray,
    maps: np.ndarray,
) -> dict:
    row = {
        "branch": branch_name,
        "image_AUROC": float(roc_auc_score(image_labels, image_scores)),
        "image_AP": float(average_precision_score(image_labels, image_scores)),
        "image_F1max": f1_max(image_labels, image_scores),
        "pixel_AUROC": float(roc_auc_score(pixel_labels, pixel_scores)),
        "pixel_AP": float(average_precision_score(pixel_labels, pixel_scores)),
        "pixel_F1max": f1_max(pixel_labels, pixel_scores),
        "AUPRO_0.30": float(calculate_aupro(masks, maps)[0]),
        "image_fixed_threshold": FIXED_THRESHOLD,
        "pixel_fixed_threshold": FIXED_THRESHOLD,
    }
    row.update({
        f"image_{key}": value
        for key, value in fixed_metrics(
            image_labels, image_scores, FIXED_THRESHOLD
        ).items()
    })
    row.update({
        f"pixel_{key}": value
        for key, value in fixed_metrics(
            pixel_labels, pixel_scores, FIXED_THRESHOLD
        ).items()
    })
    return row


# ============================================================
# 8. Dataset and reference validation
# ============================================================

def list_test_samples(
    category: str,
) -> List[Tuple[Path, str, int]]:
    test_root = DATA_ROOT / category / "test"
    if not test_root.is_dir():
        raise FileNotFoundError(test_root)

    samples = []
    for defect_dir in sorted(test_root.iterdir()):
        if not defect_dir.is_dir():
            continue
        defect = defect_dir.name
        label = int(defect != "good")
        for image_path in sorted(defect_dir.iterdir()):
            if (
                image_path.is_file()
                and image_path.suffix.lower() in IMAGE_EXTENSIONS
            ):
                samples.append((image_path, defect, label))

    normal_count = sum(item[2] == 0 for item in samples)
    abnormal_count = sum(item[2] == 1 for item in samples)
    expected = EXPECTED_TEST_COUNTS[category]
    if (normal_count, abnormal_count) != expected:
        raise ValueError(
            f"{category}: test counts {(normal_count, abnormal_count)} "
            f"do not match expected {expected}."
        )
    return samples


def load_reference_paths(
    category: str,
    seed: int,
) -> Tuple[List[Path], List[dict]]:
    manifest_path = (
        REFERENCE_ROOT / f"reference_manifest_seed_{seed}.csv"
    )
    if not manifest_path.is_file():
        raise FileNotFoundError(
            f"Missing {manifest_path}. Run Stage 01 first."
        )

    manifest = pd.read_csv(manifest_path, encoding="utf-8-sig")
    selected = manifest[manifest["category"] == category].copy()
    if len(selected) != 4:
        raise ValueError(
            f"{category}, seed={seed}: expected four reference rows, "
            f"got {len(selected)}."
        )

    valid = (
        selected["split"].eq("train").all()
        and selected["defect_type"].eq("good").all()
        and selected["label"].eq(0).all()
        and selected["k_shot"].eq(4).all()
    )
    if not valid:
        raise ValueError(
            "Reference manifest contains non-normal or non-training images."
        )

    paths = []
    records = []
    for row in selected.itertuples(index=False):
        source = ROOT / row.source_path
        copied = ROOT / row.copied_path
        expected_dir = (DATA_ROOT / category / "train" / "good").resolve()

        if not source.is_file() or not copied.is_file():
            raise FileNotFoundError(
                f"Reference image missing: {source} or {copied}"
            )
        if expected_dir not in source.resolve().parents:
            raise RuntimeError(
                f"Reference image is not from train/good: {source}"
            )

        source_hash = sha256_file(source)
        copied_hash = sha256_file(copied)
        if source_hash != row.sha256 or copied_hash != row.sha256:
            raise RuntimeError(
                f"SHA256 mismatch for reference image: {copied}"
            )

        paths.append(copied)
        records.append({
            "file_name": row.file_name,
            "source_path": row.source_path,
            "copied_path": row.copied_path,
            "sha256": row.sha256,
        })

    return paths, records


def load_test_mask(
    category: str,
    defect: str,
    image_path: Path,
    label: int,
) -> np.ndarray:
    if label == 0:
        return np.zeros(
            (IMAGE_SIZE, IMAGE_SIZE), dtype=np.uint8
        )

    mask_path = (
        DATA_ROOT
        / category
        / "ground_truth"
        / defect
        / f"{image_path.stem}_mask.png"
    )
    if not mask_path.is_file():
        raise FileNotFoundError(mask_path)

    with Image.open(mask_path) as mask_image:
        mask = mask_image.convert("L").resize(
            (IMAGE_SIZE, IMAGE_SIZE),
            resample=Image.Resampling.NEAREST,
        )
        array = (
            np.asarray(mask, dtype=np.uint8) > 0
        ).astype(np.uint8)

    if array.sum() == 0:
        raise ValueError(
            f"Defect mask became empty after resize: {mask_path}"
        )
    return array


# ============================================================
# 9. Build reference descriptors and calibrate active branches
# ============================================================

def build_reference_descriptors(
    reference_paths: List[Path],
    device: torch.device,
    active_branches: List[str],
) -> Dict[str, List[torch.Tensor]]:
    raw: Dict[str, List[torch.Tensor]] = {
        name: [] for name in active_branches
    }

    for index, image_path in enumerate(reference_paths, start=1):
        rgb, gray = load_rgb_gray_xpu(image_path, device)

        if "lbp" in active_branches:
            raw["lbp"].append(extract_multiscale_lbp(gray))
        if "direction" in active_branches:
            raw["direction"].append(
                extract_orientation_descriptors(gray)
            )
        if "color" in active_branches:
            raw["color"].append(
                extract_colour_descriptors(rgb)
            )

        print(
            f"Reference encoding: {index}/{len(reference_paths)} "
            f"| {image_path.name}",
            flush=True,
        )
        del rgb, gray
        torch.xpu.synchronize()

    return raw


def build_branch_calibrations(
    reference_descriptors: Dict[str, List[torch.Tensor]],
) -> Tuple[dict, dict]:
    memories = {}
    calibrations = {}

    for branch, descriptors in reference_descriptors.items():
        memories[branch] = torch.cat(descriptors, dim=0)
        calibration = calibrate_one_branch(descriptors)
        calibrations[branch] = calibration

        calibration_values, q95, q99, denominator = calibration
        print(
            f"{branch} calibration: n={calibration_values.numel()} "
            f"| q95={float(q95.cpu()):.8f} "
            f"| q99={float(q99.cpu()):.8f} "
            f"| robust_denominator={float(denominator.cpu()):.8f}",
            flush=True,
        )

    return memories, calibrations


# ============================================================
# 10. Run one category / one seed / one ablation
# ============================================================

def run_category(
    category: str,
    seed: int,
    ablation: str,
) -> None:
    if not torch.xpu.is_available():
        raise RuntimeError(
            "Intel XPU is unavailable. This script requires XPU and will "
            "not fall back to CPU."
        )

    device = torch.device("xpu:0")
    device_name = torch.xpu.get_device_name(0)
    weights = ABLATION_WEIGHTS[ablation]
    active_branches = list(weights.keys())

    output_dir = (
        ROOT
        / "results"
        / "dste_texture_xpu_v1_1_2_guarded"
        / f"seed_{seed}"
        / category
        / f"ablation_{ablation}"
    )
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError(
            f"Output folder already contains results: {output_dir}\n"
            "Rename the old folder before rerunning."
        )
    output_dir.mkdir(parents=True, exist_ok=True)

    reference_paths, reference_records = load_reference_paths(
        category, seed
    )
    test_samples = list_test_samples(category)

    print("=" * 78, flush=True)
    print("DSTE v1.1.2 guarded map trial | Intel XPU", flush=True)
    print(f"Category       : {category}", flush=True)
    print(f"Seed           : {seed}", flush=True)
    print(f"Ablation       : {ablation}", flush=True)
    print(f"Active branches: {active_branches}", flush=True)
    print(f"Weights        : {weights}", flush=True)
    print(f"Device         : {device} | {device_name}", flush=True)
    print(f"References     : {len(reference_paths)} train/good images", flush=True)
    print(f"Test images    : {len(test_samples)}", flush=True)
    print("=" * 78, flush=True)

    started = time.perf_counter()

    reference_descriptors = build_reference_descriptors(
        reference_paths,
        device,
        active_branches,
    )
    memories, calibrations = build_branch_calibrations(
        reference_descriptors
    )
    torch.xpu.synchronize()

    config = {
        "experiment": "DSTE texture branch pilot v1.1.2 guarded map trial",
        "status": "pilot_not_final_model_integrity_checked",
        "device": str(device),
        "device_name": device_name,
        "device_policy": "xpu_required_no_cpu_inference_fallback",
        "torch_version": str(torch.__version__),
        "category": category,
        "seed": seed,
        "ablation": ablation,
        "active_branches": active_branches,
        "branch_weights": weights,
        "reference_count": 4,
        "reference_source": "MVTec AD train/good only; Stage 01 manifest",
        "reference_records": reference_records,
        "test_count": len(test_samples),
        "image_size": [IMAGE_SIZE, IMAGE_SIZE],
        "cell_size": CELL_SIZE,
        "grid_size": [GRID_SIZE, GRID_SIZE],
        "lbp_points": LBP_POINTS,
        "lbp_radii": list(LBP_RADII),
        "lbp_descriptor_dimension": len(LBP_RADII) * UNIFORM_BINS,
        "direction_descriptor": (
            f"Sobel magnitude-weighted unsigned orientation histogram, "
            f"{ORIENTATION_BINS} bins"
        ),
        "colour_descriptor": (
            "L2-normalized per-cell mean and standard deviation of R-G "
            "and B-(R+G)/2 opponent channels; no fitted test-dependent scaler"
        ),
        "matching": "mean cosine similarity of top-3 normal patch matches",
        "calibration": (
            "leave-one-reference-image-out; branch-specific Q95 anchor; "
            "denominator=max(Q99-Q95, 1.4826*MAD)"
        ),
        "image_score": (
            "mean of top 5 percent of 225 fused cell scores"
        ),
        "test_images_used_for_reference_memory": False,
        "test_labels_used_for_calibration": False,
        "test_labels_used_for_threshold_selection": False,
        "fixed_threshold": FIXED_THRESHOLD,
        "mask_resize": "nearest-neighbour to 240x240",
        "notes": [
            "This is a pilot feature-branch experiment, not the final DSTE model.",
            "No WinCLIP fusion is implemented in this script.",
            "All feature extraction, matching and score-map generation require Intel XPU.",
            "CPU is used only for image decoding, file I/O and sklearn evaluation.",
        ],
    }

    for branch, calibration in calibrations.items():
        calibration_values, q95, q99, denominator = calibration
        config.setdefault("branch_calibration", {})[branch] = {
            "sample_count": int(calibration_values.numel()),
            "q95": float(q95.cpu()),
            "q99": float(q99.cpu()),
            "robust_denominator": float(denominator.cpu()),
        }

    (output_dir / "experiment_config.json").write_text(
        json.dumps(config, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    raw_dirs = {}
    cell_dirs = {}
    map_dirs = {}
    for branch in active_branches:
        raw_dirs[branch] = output_dir / "raw_distance_maps" / branch
        cell_dirs[branch] = output_dir / "cell_score_maps" / branch
        map_dirs[branch] = output_dir / "branch_maps" / branch
        raw_dirs[branch].mkdir(parents=True, exist_ok=True)
        cell_dirs[branch].mkdir(parents=True, exist_ok=True)
        map_dirs[branch].mkdir(parents=True, exist_ok=True)

    combined_cell_dir = output_dir / "cell_score_maps" / "combined"
    combined_cell_dir.mkdir(parents=True, exist_ok=True)
    combined_map_dir = output_dir / "texture_maps"
    combined_map_dir.mkdir(parents=True, exist_ok=True)

    image_labels: List[int] = []
    masks_list: List[np.ndarray] = []
    prediction_rows = []
    integrity_rows = []

    branch_image_scores = {
        branch: [] for branch in active_branches
    }
    branch_pixel_scores = {
        branch: [] for branch in active_branches
    }
    branch_maps = {
        branch: [] for branch in active_branches
    }

    combined_image_scores = []
    combined_pixel_scores = []
    combined_maps = []

    top_k_cells = max(
        1,
        int(math.ceil(GRID_SIZE * GRID_SIZE * IMAGE_TOP_RATIO)),
    )

    for index, (image_path, defect, label) in enumerate(
        test_samples, start=1
    ):
        rgb, gray = load_rgb_gray_xpu(image_path, device)
        query_features = {}

        if "lbp" in active_branches:
            query_features["lbp"] = extract_multiscale_lbp(gray)
        if "direction" in active_branches:
            query_features["direction"] = (
                extract_orientation_descriptors(gray)
            )
        if "color" in active_branches:
            query_features["color"] = extract_colour_descriptors(rgb)

        branch_score_tensors = {}
        branch_map_arrays = {}
        branch_raw_arrays = {}
        relative_name = f"{index:04d}_{image_path.stem}"

        for branch in active_branches:
            distances = topk_cosine_distance(
                query_features[branch],
                memories[branch],
                NN_K,
            )
            _, q95, _, denominator = calibrations[branch]
            cell_scores = map_distance_to_score(
                distances, q95, denominator
            )

            # Persist the raw distances and 15x15 calibrated scores FIRST.
            # The saved cell-score file is the canonical source for map creation.
            raw_array = (
                distances.reshape(GRID_SIZE, GRID_SIZE)
                .detach().cpu().numpy().astype(np.float32)
            )
            cell_array = (
                cell_scores.reshape(GRID_SIZE, GRID_SIZE)
                .detach().cpu().numpy().astype(np.float32)
            )

            raw_path = raw_dirs[branch] / f"{relative_name}.npy"
            cell_path = cell_dirs[branch] / f"{relative_name}.npy"
            map_path = map_dirs[branch] / f"{relative_name}.npy"

            np.save(raw_path, raw_array)
            np.save(cell_path, cell_array)

            # Reload the exact persisted inputs before constructing the pixel map.
            saved_raw = np.load(raw_path).astype(np.float32)
            saved_cell = np.load(cell_path).astype(np.float32)

            # Verify raw distance -> calibrated cell-score transformation.
            saved_raw_tensor = torch.from_numpy(saved_raw).to(device)
            expected_cell_tensor = map_distance_to_score(
                saved_raw_tensor.reshape(-1), q95, denominator
            ).reshape(GRID_SIZE, GRID_SIZE)
            expected_cell = (
                expected_cell_tensor.detach().cpu().numpy().astype(np.float32)
            )
            raw_to_cell_max_abs_diff = float(
                np.max(np.abs(expected_cell - saved_cell))
            )
            if raw_to_cell_max_abs_diff > 1e-6:
                raise RuntimeError(
                    f"Raw-distance to cell-score mismatch: "
                    f"{branch}/{relative_name}; "
                    f"max_abs_diff={raw_to_cell_max_abs_diff}"
                )

            if not np.isfinite(saved_cell).all():
                raise RuntimeError(
                    f"Non-finite cell-score artifact: {branch}/{relative_name}"
                )
            if saved_cell.min() < -1e-6 or saved_cell.max() > 1.000001:
                raise RuntimeError(
                    f"Cell score outside [0,1]: {branch}/{relative_name}"
                )

            # Generate the 240x240 map ONLY from the reloaded canonical cell file.
            saved_grid_tensor = torch.from_numpy(saved_cell).to(device).reshape(
                1, 1, GRID_SIZE, GRID_SIZE
            )
            rebuilt_map_tensor = F.interpolate(
                saved_grid_tensor,
                size=(IMAGE_SIZE, IMAGE_SIZE),
                mode="bilinear",
                align_corners=False,
            )
            torch.xpu.synchronize(device)
            rebuilt_map = (
                rebuilt_map_tensor.squeeze()
                .detach().cpu().numpy().astype(np.float32)
            )

            # Save and reload that exact map array; verify serialization integrity.
            map_xpu_cpu_error = check_pixel_map(
                rebuilt_map, saved_cell, f"{branch}/{relative_name}"
            )
            np.save(map_path, rebuilt_map)
            saved_map = np.load(map_path).astype(np.float32)
            map_max_abs_diff = float(
                np.max(np.abs(rebuilt_map - saved_map))
            )
            if not np.isfinite(saved_map).all():
                raise RuntimeError(
                    f"Non-finite saved map: {branch}/{relative_name}"
                )
            if saved_map.min() < -1e-6 or saved_map.max() > 1.000001:
                raise RuntimeError(
                    f"Pixel map outside [0,1]: {branch}/{relative_name}"
                )
            if map_max_abs_diff > 1e-7:
                raise RuntimeError(
                    f"Saved map serialization mismatch: "
                    f"{branch}/{relative_name}; "
                    f"max_abs_diff={map_max_abs_diff}"
                )

            # All downstream metrics use the persisted canonical artifacts.
            branch_score_tensors[branch] = (
                torch.from_numpy(saved_cell).to(device).reshape(-1)
            )
            branch_map_arrays[branch] = saved_map
            integrity_rows.append({
                "image": image_path.name,
                "branch": branch,
                "raw_file": raw_path.relative_to(ROOT).as_posix(),
                "cell_score_file": cell_path.relative_to(ROOT).as_posix(),
                "score_map_file": map_path.relative_to(ROOT).as_posix(),
                "raw_sha256": sha256_file(raw_path),
                "cell_score_sha256": sha256_file(cell_path),
                "score_map_sha256": sha256_file(map_path),
                "raw_to_cell_max_abs_diff": raw_to_cell_max_abs_diff,
                "map_xpu_cpu_max_abs_diff": map_xpu_cpu_error,
                "map_save_reload_max_abs_diff": map_max_abs_diff,
            })
            del distances, cell_scores, saved_grid_tensor, rebuilt_map_tensor
        combined_cells = None
        for branch, weight in weights.items():
            contribution = branch_score_tensors[branch] * float(weight)
            combined_cells = (
                contribution
                if combined_cells is None
                else combined_cells + contribution
            )

        # Persist fused 15x15 scores first; this is the canonical fused source.
        combined_cell_array = (
            combined_cells.reshape(GRID_SIZE, GRID_SIZE)
            .detach().cpu().numpy().astype(np.float32)
        )
        combined_cell_path = combined_cell_dir / f"{relative_name}.npy"
        combined_map_path = combined_map_dir / f"{relative_name}.npy"
        np.save(combined_cell_path, combined_cell_array)

        saved_combined_cell = np.load(combined_cell_path).astype(np.float32)
        if not np.isfinite(saved_combined_cell).all():
            raise RuntimeError(f"Non-finite combined cell-score artifact: {relative_name}")
        if (
            saved_combined_cell.min() < -1e-6
            or saved_combined_cell.max() > 1.000001
        ):
            raise RuntimeError(f"Combined cell score outside [0,1]: {relative_name}")

        # Derive both the fused image score and pixel map from the saved cell file.
        saved_combined_grid_tensor = torch.from_numpy(
            saved_combined_cell
        ).to(device).reshape(1, 1, GRID_SIZE, GRID_SIZE)
        saved_combined_cells_tensor = saved_combined_grid_tensor.reshape(-1)
        combined_image_score = float(
            torch.topk(
                saved_combined_cells_tensor,
                k=top_k_cells,
                largest=True,
            ).values.mean().cpu()
        )

        combined_map_tensor = F.interpolate(
            saved_combined_grid_tensor,
            size=(IMAGE_SIZE, IMAGE_SIZE),
            mode="bilinear",
            align_corners=False,
        )
        torch.xpu.synchronize(device)
        combined_map_array = (
            combined_map_tensor.squeeze()
            .detach().cpu().numpy().astype(np.float32)
        )
        combined_xpu_cpu_error = check_pixel_map(
            combined_map_array, saved_combined_cell, f"combined/{relative_name}"
        )
        np.save(combined_map_path, combined_map_array)
        saved_combined_map = np.load(combined_map_path).astype(np.float32)
        combined_map_max_abs_diff = float(
            np.max(np.abs(combined_map_array - saved_combined_map))
        )
        if not np.isfinite(saved_combined_map).all():
            raise RuntimeError(f"Non-finite combined map: {relative_name}")
        if (
            saved_combined_map.min() < -1e-6
            or saved_combined_map.max() > 1.000001
        ):
            raise RuntimeError(f"Combined map outside [0,1]: {relative_name}")
        if combined_map_max_abs_diff > 1e-7:
            raise RuntimeError(
                f"Saved combined map serialization mismatch: "
                f"{relative_name}; max_abs_diff={combined_map_max_abs_diff}"
            )

        combined_map = saved_combined_map
        combined_cells = saved_combined_cells_tensor

        integrity_rows.append({
            "image": image_path.name,
            "branch": "combined",
            "raw_file": "",
            "cell_score_file": combined_cell_path.relative_to(ROOT).as_posix(),
            "score_map_file": combined_map_path.relative_to(ROOT).as_posix(),
            "raw_sha256": "",
            "cell_score_sha256": sha256_file(combined_cell_path),
            "score_map_sha256": sha256_file(combined_map_path),
            "raw_to_cell_max_abs_diff": "",
            "map_xpu_cpu_max_abs_diff": combined_xpu_cpu_error,
            "map_save_reload_max_abs_diff": combined_map_max_abs_diff,
        })

        mask = load_test_mask(category, defect, image_path, label)

        image_labels.append(label)
        masks_list.append(mask)
        combined_image_scores.append(combined_image_score)
        combined_pixel_scores.append(combined_map.reshape(-1))
        combined_maps.append(combined_map)

        row = {
            "category": category,
            "seed": seed,
            "ablation": ablation,
            "image": image_path.name,
            "defect_type": defect,
            "label": label,
            "combined_image_score": combined_image_score,
            "reference_count": 4,
            "reference_source": "train/good",
            "defect_pixels_at_240": int(mask.sum()),
            "combined_cell_score_map": (
                combined_cell_path
            ).relative_to(ROOT).as_posix(),
            "combined_texture_map": (
                combined_map_path
            ).relative_to(ROOT).as_posix(),
        }

        for branch in active_branches:
            branch_score = branch_score_tensors[branch]
            branch_image_score = float(
                torch.topk(
                    branch_score,
                    k=top_k_cells,
                    largest=True,
                ).values.mean().cpu()
            )
            branch_map = branch_map_arrays[branch]

            branch_image_scores[branch].append(branch_image_score)
            branch_pixel_scores[branch].append(
                branch_map.reshape(-1)
            )
            branch_maps[branch].append(branch_map)

            row[f"{branch}_image_score"] = branch_image_score
            row[f"{branch}_raw_map"] = (
                raw_dirs[branch] / f"{relative_name}.npy"
            ).relative_to(ROOT).as_posix()
            row[f"{branch}_cell_score_map"] = (
                cell_dirs[branch] / f"{relative_name}.npy"
            ).relative_to(ROOT).as_posix()
            row[f"{branch}_score_map"] = (
                map_dirs[branch] / f"{relative_name}.npy"
            ).relative_to(ROOT).as_posix()

        prediction_rows.append(row)

        if index % 10 == 0 or index == len(test_samples):
            print(
                f"Test progress: {index}/{len(test_samples)} "
                f"| combined score={combined_image_score:.4f}",
                flush=True,
            )

        del rgb, gray, query_features, branch_score_tensors
        del combined_cells, combined_map_tensor, saved_combined_grid_tensor
        torch.xpu.synchronize()

    image_labels_array = np.asarray(image_labels, dtype=np.uint8)
    pixel_labels_array = np.concatenate(
        [mask.reshape(-1) for mask in masks_list]
    ).astype(np.uint8)
    masks_array = np.stack(masks_list).astype(np.uint8)

    metric_rows = []
    for branch in active_branches:
        metric_rows.append(
            evaluate_branch(
                branch,
                image_labels_array,
                np.asarray(branch_image_scores[branch], dtype=np.float64),
                pixel_labels_array,
                np.concatenate(branch_pixel_scores[branch]).astype(np.float64),
                masks_array,
                np.stack(branch_maps[branch]).astype(np.float32),
            )
        )

    metric_rows.append(
        evaluate_branch(
            "combined",
            image_labels_array,
            np.asarray(combined_image_scores, dtype=np.float64),
            pixel_labels_array,
            np.concatenate(combined_pixel_scores).astype(np.float64),
            masks_array,
            np.stack(combined_maps).astype(np.float32),
        )
    )

    pd.DataFrame(prediction_rows).to_csv(
        output_dir / "dste_texture_predictions.csv",
        index=False,
        encoding="utf-8-sig",
    )
    pd.DataFrame(metric_rows).to_csv(
        output_dir / "dste_texture_metrics.csv",
        index=False,
        encoding="utf-8-sig",
    )
    pd.DataFrame(integrity_rows).to_csv(
        output_dir / "artifact_integrity_report.csv",
        index=False,
        encoding="utf-8-sig",
    )

    print("\nArtifact integrity summary:", flush=True)
    integrity_df = pd.DataFrame(integrity_rows)
    print(
        f"Artifacts checked: {len(integrity_df)} | "
        f"max raw-to-cell error: "
        f"{pd.to_numeric(integrity_df['raw_to_cell_max_abs_diff'], errors='coerce').max():.9g} | "
        f"max XPU/CPU map error: "
        f"{integrity_df['map_xpu_cpu_max_abs_diff'].max():.9g} | "
        f"max map save/reload error: "
        f"{integrity_df['map_save_reload_max_abs_diff'].max():.9g}",
        flush=True,
    )
    raw_to_cell_errors = pd.to_numeric(
        integrity_df["raw_to_cell_max_abs_diff"], errors="coerce"
    ).dropna()
    if (
        (integrity_df["map_save_reload_max_abs_diff"] > 1e-6).any()
        or (raw_to_cell_errors > 1e-6).any()
    ):
        raise RuntimeError("Artifact integrity check failed; metrics must not be reported.")

    print("\n" + "=" * 78, flush=True)
    print("DSTE PILOT COMPLETED", flush=True)
    print(pd.DataFrame(metric_rows).to_string(index=False), flush=True)
    print(f"Elapsed seconds: {time.perf_counter() - started:.2f}", flush=True)
    print(f"Results: {output_dir}", flush=True)
    print("=" * 78, flush=True)

    del memories, reference_descriptors, calibrations
    torch.xpu.empty_cache()


def main() -> None:
    parser = argparse.ArgumentParser(
        description="DSTE texture branch pilot v1.1.2 with targeted ablations and artifact integrity checks on Intel XPU."
    )
    parser.add_argument(
        "--category",
        required=True,
        choices=CATEGORIES,
        help="Run one MVTec AD category.",
    )
    parser.add_argument(
        "--seed",
        required=True,
        type=int,
        choices=SEEDS,
        help="Use the fixed Stage 01 reference seed.",
    )
    parser.add_argument(
        "--ablation",
        required=True,
        choices=list(ABLATION_WEIGHTS.keys()),
        help=(
            "Existing: lbp, lbp_direction, lbp_color, full; new: color_only, direction_color. "
            "Weights are fixed in the script."
        ),
    )
    args = parser.parse_args()
    run_category(args.category, args.seed, args.ablation)


if __name__ == "__main__":
    main()

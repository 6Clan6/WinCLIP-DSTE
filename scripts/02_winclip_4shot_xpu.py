"""
02_winclip_4shot_xpu.py

WinCLIP 4-shot few-shot evaluation on five MVTec AD texture categories.
Text prompts are initialized once by the Anomalib constructor on CPU and
transferred to XPU; reference visual encoding and test inference run on XPU.
- Uses exactly four normal reference images per category from train/good.
- Uses the fixed reference manifests produced by 01_prepare_references.py.
- Runs on Intel XPU only; there is no CPU fallback.
- Keeps each random-seed run in a separate output directory.

Run from the project root:
    python scripts\\02_winclip_4shot_xpu.py --seed 42
    python scripts\\02_winclip_4shot_xpu.py --seed 123
    python scripts\\02_winclip_4shot_xpu.py --seed 2025
"""

from pathlib import Path
import argparse
import gc
import hashlib
import inspect
import json
import time
from importlib.metadata import version

import numpy as np
import pandas as pd
from PIL import Image
from scipy.ndimage import label as connected_components
from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    auc,
    precision_recall_curve,
    roc_curve,
)


# ============================================================
# 1. Project configuration
# ============================================================

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "mvtec_ad"
REFERENCE_ROOT = ROOT / "results" / "4shot_reference"
CATEGORIES = ["carpet", "grid", "leather", "tile", "wood"]
EXPECTED = {
    "carpet": (28, 89),
    "grid": (21, 57),
    "leather": (32, 92),
    "tile": (33, 84),
    "wood": (19, 60),
}
EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp"}
SIZE = (240, 240)
K_SHOT = 4
SEEDS = [42, 123, 2025]
FPR_LIMIT = 0.30
IMAGE_THRESHOLD = 0.5
PIXEL_THRESHOLD = 0.5

BASE_METRICS = [
    "image_AUROC",
    "image_AP",
    "image_F1max",
    "pixel_AUROC",
    "pixel_AP",
    "pixel_F1max",
    "AUPRO_0.30",
]
FIXED_METRICS = [
    "Accuracy",
    "Precision",
    "Recall",
    "F1",
    "Specificity",
    "BalancedAccuracy",
    "IoU",
]
COUNT_FIELDS = ["TN", "FP", "FN", "TP"]


# ============================================================
# 2. Utility functions
# ============================================================

def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def calculate_f1max(labels, scores):
    """Threshold-sweep F1, reported as a diagnostic metric only."""
    precision, recall, _ = precision_recall_curve(labels, scores)
    denominator = precision + recall
    f1 = np.divide(
        2 * precision * recall,
        denominator,
        out=np.zeros_like(denominator),
        where=denominator > 0,
    )
    return float(f1.max())


def fixed_threshold_metrics(labels, scores, threshold, prefix):
    """Fixed-threshold metrics; anomaly is the positive class (1)."""
    labels = np.asarray(labels).ravel()
    scores = np.asarray(scores).ravel()

    if labels.shape != scores.shape or not np.isfinite(scores).all():
        raise ValueError("Label/score shape mismatch or non-finite scores.")
    if not np.isin(labels, [0, 1]).all():
        raise ValueError("Labels must be binary 0/1.")

    positive = labels == 1
    predicted = scores >= threshold

    tp = int(np.count_nonzero(predicted & positive))
    fp = int(np.count_nonzero(predicted & ~positive))
    fn = int(np.count_nonzero(~predicted & positive))
    tn = int(np.count_nonzero(~predicted & ~positive))

    def div(numerator, denominator):
        return numerator / denominator if denominator else 0.0

    recall = div(tp, tp + fn)
    specificity = div(tn, tn + fp)

    result = {
        "threshold": threshold,
        "Accuracy": div(tp + tn, tp + tn + fp + fn),
        "Precision": div(tp, tp + fp),
        "Recall": recall,
        "F1": div(2 * tp, 2 * tp + fp + fn),
        "Specificity": specificity,
        "BalancedAccuracy": (recall + specificity) / 2,
        "IoU": div(tp, tp + fp + fn),
        "TN": tn,
        "FP": fp,
        "FN": fn,
        "TP": tp,
    }
    return {f"{prefix}_{key}": value for key, value in result.items()}


def calculate_aupro(masks, maps, fpr_limit=FPR_LIMIT):
    """
    Region-weighted ROC integration.
    Each 8-connected ground-truth defect region has equal total weight.
    """
    if masks.shape != maps.shape or masks.ndim != 3:
        raise ValueError("Masks and anomaly maps must have matching N×H×W shapes.")

    weights = np.ones(masks.shape, dtype=np.float64)
    region_count = 0

    for index, mask in enumerate(masks):
        regions, number = connected_components(
            mask,
            structure=np.ones((3, 3), dtype=np.uint8),
        )
        region_count += number
        if number:
            counts = np.bincount(regions.ravel())
            positive = regions > 0
            weights[index][positive] = 1.0 / counts[regions[positive]]

    if region_count == 0 or not np.any(masks == 0):
        raise ValueError("AUPRO requires defect regions and normal pixels.")

    fpr, pro, _ = roc_curve(
        masks.ravel(),
        maps.ravel(),
        sample_weight=weights.ravel(),
        drop_intermediate=True,
    )

    end = np.searchsorted(fpr, fpr_limit, side="right")
    xs, ys = fpr[:end], pro[:end]

    if xs[-1] < fpr_limit:
        x0, x1 = fpr[end - 1], fpr[end]
        y0, y1 = pro[end - 1], pro[end]
        boundary = y0 + (y1 - y0) * (fpr_limit - x0) / (x1 - x0)
        xs = np.append(xs, fpr_limit)
        ys = np.append(ys, boundary)

    return float(auc(xs, ys) / fpr_limit), region_count


def add_macro(metrics):
    """Unweighted mean across five categories; sum confusion counts."""
    metrics = metrics.copy()
    macro = {"category": "Macro Average"}

    sum_fields = ["normal_count", "abnormal_count", "defect_regions"] + [
        f"{prefix}_{key}"
        for prefix in ("image", "pixel")
        for key in COUNT_FIELDS
    ]
    mean_fields = BASE_METRICS + [
        f"{prefix}_{key}"
        for prefix in ("image", "pixel")
        for key in FIXED_METRICS
    ]

    for key in sum_fields:
        if key in metrics:
            macro[key] = int(metrics[key].sum())

    for key in mean_fields:
        if key in metrics:
            macro[key] = float(metrics[key].mean())

    macro["image_threshold"] = IMAGE_THRESHOLD
    macro["pixel_threshold"] = PIXEL_THRESHOLD
    return pd.concat([metrics, pd.DataFrame([macro])], ignore_index=True)


def save_metrics(metrics, output_dir: Path):
    metrics.to_csv(
        output_dir / "winclip_4shot_metrics.csv",
        index=False,
        encoding="utf-8-sig",
    )

    for prefix in ("image", "pixel"):
        columns = ["category"] + [
            f"{prefix}_{key}"
            for key in ["threshold"] + FIXED_METRICS + COUNT_FIELDS
        ]
        metrics[columns].to_csv(
            output_dir / f"winclip_4shot_{prefix}_fixed_threshold_metrics.csv",
            index=False,
            encoding="utf-8-sig",
        )


# ============================================================
# 3. Dataset and reference-image validation
# ============================================================

def read_samples(category):
    folder = DATA / category / "test"
    if not folder.is_dir():
        raise FileNotFoundError(folder)

    samples = [
        (path, defect_dir.name, int(defect_dir.name != "good"))
        for defect_dir in sorted(folder.iterdir())
        if defect_dir.is_dir()
        for path in sorted(defect_dir.iterdir())
        if path.is_file() and path.suffix.lower() in EXTENSIONS
    ]

    normal_count = sum(label == 0 for _, _, label in samples)
    abnormal_count = len(samples) - normal_count

    if (normal_count, abnormal_count) != EXPECTED[category]:
        raise ValueError(
            f"{category} test count mismatch: "
            f"{(normal_count, abnormal_count)}; expected {EXPECTED[category]}"
        )

    return samples


def load_reference_paths(category, seed):
    manifest_path = REFERENCE_ROOT / f"reference_manifest_seed_{seed}.csv"
    if not manifest_path.is_file():
        raise FileNotFoundError(
            f"Missing reference manifest: {manifest_path}\n"
            "Run 01_prepare_references.py first."
        )

    manifest = pd.read_csv(manifest_path, encoding="utf-8-sig")
    selected = manifest[manifest["category"] == category].copy()

    if len(selected) != K_SHOT:
        raise ValueError(
            f"{category}, seed={seed}: expected {K_SHOT} reference rows, "
            f"found {len(selected)}."
        )

    if not (
        selected["split"].eq("train").all()
        and selected["defect_type"].eq("good").all()
        and selected["label"].eq(0).all()
        and selected["k_shot"].eq(K_SHOT).all()
    ):
        raise ValueError(
            f"{category}, seed={seed}: reference manifest contains invalid split/labels."
        )

    if selected["sha256"].nunique() != K_SHOT:
        raise ValueError(f"{category}, seed={seed}: duplicate reference hashes.")

    paths = []
    reference_records = []

    for row in selected.itertuples(index=False):
        source_path = ROOT / row.source_path
        copied_path = ROOT / row.copied_path

        if not source_path.is_file() or not copied_path.is_file():
            raise FileNotFoundError(
                f"Reference source/copy missing:\n{source_path}\n{copied_path}"
            )

        expected_train_good = (DATA / category / "train" / "good").resolve()
        if expected_train_good not in source_path.resolve().parents:
            raise RuntimeError(
                f"Reference source is not from train/good: {source_path}"
            )

        source_hash = sha256_file(source_path)
        copied_hash = sha256_file(copied_path)

        if source_hash != row.sha256 or copied_hash != row.sha256:
            raise RuntimeError(
                f"Reference hash mismatch; possible file change: {copied_path}"
            )

        paths.append(copied_path)
        reference_records.append({
            "file_name": row.file_name,
            "source_path": row.source_path,
            "copied_path": row.copied_path,
            "sha256": row.sha256,
        })

    return paths, reference_records


def load_mask(category, defect, image_path, label, original_size):
    if label == 0:
        return np.zeros((SIZE[1], SIZE[0]), dtype=np.uint8)

    mask_path = (
        DATA
        / category
        / "ground_truth"
        / defect
        / f"{image_path.stem}_mask.png"
    )

    with Image.open(mask_path) as image:
        mask_image = image.convert("L")
        if mask_image.size != original_size:
            raise ValueError(f"Mask/image size mismatch: {mask_path}")
        mask_image = mask_image.resize(SIZE, Image.Resampling.NEAREST)

    mask = (np.asarray(mask_image) > 0).astype(np.uint8)
    if not mask.any():
        raise ValueError(f"Empty mask after resizing: {mask_path}")

    return mask


# ============================================================
# 4. WinCLIP few-shot reference encoding
# ============================================================

def build_reference_tensor(model, reference_paths, device, torch):
    """
    Apply the exact same CLIP transform used by the baseline to each
    normal reference image. Return a tensor of shape (4, 3, 240, 240).
    """
    transformed_images = []

    for image_path in reference_paths:
        with Image.open(image_path) as image:
            rgb = image.convert("RGB")
            pixels = np.asarray(rgb)

        image_tensor = torch.from_numpy(pixels.copy()).permute(2, 0, 1)
        transformed = model.transform(image_tensor)

        if transformed.ndim != 3 or transformed.shape[0] != 3:
            raise ValueError(
                f"Unexpected transformed reference shape for {image_path}: "
                f"{tuple(transformed.shape)}"
            )

        if tuple(transformed.shape[-2:]) != (SIZE[1], SIZE[0]):
            raise ValueError(
                f"Reference image transform must produce 240x240: "
                f"{image_path}, got {tuple(transformed.shape)}"
            )

        transformed_images.append(transformed)

    reference_batch = torch.stack(transformed_images, dim=0).to(device)

    if tuple(reference_batch.shape) != (K_SHOT, 3, SIZE[1], SIZE[0]):
        raise ValueError(
            f"Reference tensor shape error: {tuple(reference_batch.shape)}"
        )

    return reference_batch


def collect_reference_embeddings_xpu(model, reference_batch, torch, device):
    """
    Encode the four reference images one at a time on XPU.

    Important:
    WinClipModel.__init__(class_name=...) already calls setup() and creates
    text embeddings. Calling model.setup(...) again after model.to("xpu")
    re-runs CLIP text encoding on XPU. We avoid that second text-encoding
    pass and only build the few-shot visual reference embeddings here.
    """
    if reference_batch.device.type != device.type:
        raise RuntimeError(
            f"Reference batch is on {reference_batch.device}, expected {device}."
        )

    model.reference_images = reference_batch
    model.k_shot = int(reference_batch.shape[0])

    visual_chunks = [[] for _ in model.scales]
    patch_chunks = []

    with torch.inference_mode():
        for index in range(reference_batch.shape[0]):
            print(
                f"Encoding reference image {index + 1}/{reference_batch.shape[0]} "
                f"on {device} ...",
                flush=True,
            )

            _, window_embeddings, patch_embeddings = model.encode_image(
                reference_batch[index:index + 1]
            )

            if len(window_embeddings) != len(model.scales):
                raise RuntimeError(
                    "Unexpected number of WinCLIP window-embedding scales."
                )

            for scale_index, embedding in enumerate(window_embeddings):
                visual_chunks[scale_index].append(embedding.detach())

            patch_chunks.append(patch_embeddings.detach())

            del window_embeddings, patch_embeddings
            torch.xpu.synchronize()
            torch.xpu.empty_cache()

    model._visual_embeddings = [
        torch.cat(chunks, dim=0) for chunks in visual_chunks
    ]
    model._patch_embeddings = torch.cat(patch_chunks, dim=0)

    torch.xpu.synchronize()


def audit_few_shot_model(model, expected_device):
    """Stop if the model did not actually initialize four reference images."""
    if int(model.k_shot) != K_SHOT:
        raise RuntimeError(
            f"Few-shot audit failed: k_shot={model.k_shot}, expected {K_SHOT}"
        )

    if model.reference_images is None:
        raise RuntimeError("Few-shot audit failed: reference_images is None.")

    if model.reference_images.shape[0] != K_SHOT:
        raise RuntimeError(
            "Few-shot audit failed: reference image count is not four."
        )

    if model.reference_images.device.type != expected_device.type:
        raise RuntimeError(
            f"Reference images are on {model.reference_images.device}, "
            f"expected {expected_device}."
        )

    if model._patch_embeddings is None or model._patch_embeddings.numel() == 0:
        raise RuntimeError("Few-shot audit failed: patch reference embeddings are empty.")

    if not model._visual_embeddings:
        raise RuntimeError("Few-shot audit failed: visual reference embeddings are empty.")

    if model._text_embeddings.device.type != expected_device.type:
        raise RuntimeError(
            f"Text embeddings are on {model._text_embeddings.device}, "
            f"expected {expected_device}."
        )

    if model._patch_embeddings.device.type != expected_device.type:
        raise RuntimeError(
            f"Patch embeddings are on {model._patch_embeddings.device}, "
            f"expected {expected_device}."
        )

    for embedding in model._visual_embeddings:
        if embedding.shape[0] != K_SHOT:
            raise RuntimeError(
                "Few-shot audit failed: visual embedding count is not four."
            )
        if embedding.device.type != expected_device.type:
            raise RuntimeError(
                f"Visual embeddings are on {embedding.device}, expected {expected_device}."
            )

    if model.training or model.clip.training:
        raise RuntimeError("Model must be in eval mode.")

    for name, parameter in model.named_parameters():
        if parameter.device.type != expected_device.type:
            raise RuntimeError(
                f"Model parameter {name} is on {parameter.device}, "
                f"expected {expected_device}."
            )


# ============================================================
# 5. Main experiment
# ============================================================

def main(seed: int):
    import torch
    from anomalib.models.image.winclip.torch_model import WinClipModel

    if not torch.xpu.is_available():
        raise RuntimeError(
            "Intel XPU is unavailable. This experiment requires XPU and "
            "will not fall back to CPU."
        )

    device = torch.device("xpu:0")
    device_name = torch.xpu.get_device_name(0)

    output_dir = ROOT / "results" / "winclip_4shot_xpu_fixed" / f"seed_{seed}"
    if output_dir.exists() and any(output_dir.iterdir()):
        final_metrics = output_dir / "winclip_4shot_metrics.csv"
        if final_metrics.exists():
            raise FileExistsError(
                f"This seed already has completed results:\\n{output_dir}\\n"
                "The script will not overwrite a completed experiment."
            )

        # The previous attempt stopped before producing final metrics.
        # Preserve its partial config/log artifacts, then start a clean retry.
        stamp = time.strftime("%Y%m%d_%H%M%S")
        failed_dir = output_dir.with_name(f"{output_dir.name}_failed_{stamp}")
        suffix = 1
        while failed_dir.exists():
            failed_dir = output_dir.with_name(
                f"{output_dir.name}_failed_{stamp}_{suffix}"
            )
            suffix += 1
        output_dir.rename(failed_dir)
        print(f"Preserved incomplete previous run at: {failed_dir}", flush=True)

    output_dir.mkdir(parents=True, exist_ok=True)

    model_source = Path(inspect.getfile(WinClipModel))
    config = {
        "experiment": "WinCLIP 4-shot few-shot evaluation",
        "device": str(device),
        "device_name": device_name,
        "device_policy": "xpu_required_no_cpu_fallback",
        "torch": torch.__version__,
        "anomalib": version("anomalib"),
        "open_clip": version("open-clip-torch"),
        "model": "WinClipModel",
        "scales": [2, 3],
        "seed": seed,
        "k_shot": K_SHOT,
        "reference_source": "MVTec AD train/good only",
        "prompt_embedding_initialization": (
            "Anomalib constructor on CPU, then transferred with model to XPU; "
            "matches zero-shot baseline initialization path"
        ),
        "reference_visual_encoding_device": "xpu:0",
        "reference_visual_encoding_batch_size": 1,
        "reference_manifest": (
            REFERENCE_ROOT / f"reference_manifest_seed_{seed}.csv"
        ).relative_to(ROOT).as_posix(),
        "categories": CATEGORIES,
        "evaluation_size": list(SIZE),
        "mask_resize": "nearest",
        "region_connectivity": 8,
        "pixel_scores": "raw",
        "pixel_pooling": "all test pixels per category",
        "macro_average": "unweighted mean across five categories",
        "image_fixed_threshold": IMAGE_THRESHOLD,
        "pixel_fixed_threshold": PIXEL_THRESHOLD,
        "fixed_threshold_rule": (
            "score >= threshold; no test-label optimization; diagnostic operating point"
        ),
        "fixed_threshold_note": (
            "Raw anomaly scores are not calibrated probabilities. Fixed 0.5 is "
            "illustrative, not validated for deployment."
        ),
        "f1max": "test threshold sweep, diagnostic only",
        "aupro_algorithm": (
            "weighted ROC, tied scores grouped, exact trapezoidal integration to 0.30"
        ),
        "aupro_fpr_limit": FPR_LIMIT,
        "model_source_sha256": hashlib.sha256(model_source.read_bytes()).hexdigest(),
        "reference_records": {},
    }

    (output_dir / "experiment_config.json").write_text(
        json.dumps(config, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    print("=" * 76, flush=True)
    print("WinCLIP 4-shot XPU experiment", flush=True)
    print(f"Device       : {device} | {device_name}", flush=True)
    print(f"Seed         : {seed}", flush=True)
    print(f"Reference k  : {K_SHOT} per category", flush=True)
    print(f"Output       : {output_dir}", flush=True)
    print("=" * 76, flush=True)

    all_rows = []
    metric_rows = []
    start_time = time.perf_counter()

    for category in CATEGORIES:
        samples = read_samples(category)
        reference_paths, reference_records = load_reference_paths(category, seed)
        config["reference_records"][category] = reference_records

        print(
            f"\n========== {category} | test={len(samples)} | "
            f"references={len(reference_paths)} ==========",
            flush=True,
        )

        # WinClipModel.__init__ already calls setup(class_name=...) internally.
        # Keep construction on CPU so Anomalib creates the class text prompts
        # once, as it did for the zero-shot baseline. Then move the full model
        # and text-embedding buffer to XPU.
        model = WinClipModel(
            class_name=category,
            reference_images=None,
            scales=(2, 3),
            apply_transform=False,
        ).eval()

        reference_batch = build_reference_tensor(
            model,
            reference_paths,
            device,
            torch,
        )

        model = model.to(device).eval()

        # Do NOT call model.setup() here: it would re-encode the class text
        # prompts on XPU and trigger the Level Zero resource error seen in
        # the first attempt. Only encode the four visual references on XPU.
        collect_reference_embeddings_xpu(
            model,
            reference_batch,
            torch,
            device,
        )

        model.eval()
        audit_few_shot_model(model, device)

        print(
            "Few-shot audit passed: "
            f"k_shot={model.k_shot}, "
            f"reference_tensor={tuple(model.reference_images.shape)}, "
            f"patch_embeddings={tuple(model._patch_embeddings.shape)}, "
            f"visual_embeddings={[tuple(x.shape) for x in model._visual_embeddings]}",
            flush=True,
        )

        maps = np.empty((len(samples), SIZE[1], SIZE[0]), dtype=np.float32)
        masks = np.empty(maps.shape, dtype=np.uint8)
        category_rows = []

        with torch.inference_mode():
            for index, (image_path, defect, label) in enumerate(samples):
                with Image.open(image_path) as image:
                    rgb = image.convert("RGB")
                    original_size = rgb.size
                    pixels = np.asarray(rgb)

                image_tensor = torch.from_numpy(pixels.copy()).permute(2, 0, 1)
                image_tensor = model.transform(image_tensor).unsqueeze(0).to(device)

                if image_tensor.device.type != "xpu":
                    raise RuntimeError("Test image tensor unexpectedly left the XPU.")

                prediction = model(image_tensor)

                if hasattr(prediction, "pred_score"):
                    score_tensor = prediction.pred_score
                    map_tensor = prediction.anomaly_map
                else:
                    score_tensor, map_tensor = prediction[:2]

                score = float(score_tensor.detach().float().cpu().reshape(-1)[0])
                raw_map = map_tensor.detach().float().cpu().numpy().squeeze()

                if raw_map.shape != (SIZE[1], SIZE[0]):
                    raise ValueError(
                        f"Anomaly map shape error for {image_path}: {raw_map.shape}"
                    )
                if not np.isfinite(raw_map).all() or not np.isfinite(score):
                    raise ValueError(f"NaN/Inf model output: {image_path}")

                mask = load_mask(
                    category,
                    defect,
                    image_path,
                    label,
                    original_size,
                )

                maps[index] = raw_map
                masks[index] = mask

                map_path = (
                    output_dir
                    / "raw_maps"
                    / category
                    / defect
                    / f"{image_path.stem}.npy"
                )
                mask_path = (
                    output_dir
                    / "masks"
                    / category
                    / defect
                    / f"{image_path.stem}.npy"
                )
                map_path.parent.mkdir(parents=True, exist_ok=True)
                mask_path.parent.mkdir(parents=True, exist_ok=True)

                np.save(map_path, raw_map.astype(np.float32, copy=False))
                np.save(mask_path, mask)

                category_rows.append({
                    "category": category,
                    "defect_type": defect,
                    "image": image_path.name,
                    "image_path": image_path.relative_to(ROOT).as_posix(),
                    "label": label,
                    "anomaly_score": score,
                    "seed": seed,
                    "k_shot": int(model.k_shot),
                    "reference_count": K_SHOT,
                    "reference_split": "train/good",
                    "map_path": map_path.relative_to(ROOT).as_posix(),
                    "mask_path": mask_path.relative_to(ROOT).as_posix(),
                    "defect_pixels": int(mask.sum()),
                })

                if (index + 1) % 10 == 0 or index + 1 == len(samples):
                    print(
                        f"Inference progress: {index + 1}/{len(samples)}",
                        flush=True,
                    )

        # Synchronize before freeing XPU memory.
        torch.xpu.synchronize()
        del model, reference_batch, image_tensor, prediction
        del score_tensor, map_tensor
        torch.xpu.empty_cache()
        gc.collect()

        all_rows.extend(category_rows)
        pd.DataFrame(all_rows).to_csv(
            output_dir / "winclip_4shot_predictions.csv",
            index=False,
            encoding="utf-8-sig",
        )

        category_df = pd.DataFrame(category_rows)
        image_labels = category_df["label"].to_numpy()
        image_scores = category_df["anomaly_score"].to_numpy()
        pixel_labels = masks.ravel()
        pixel_scores = maps.ravel()

        pixel_auroc = float(roc_auc_score(pixel_labels, pixel_scores))
        pixel_ap = float(average_precision_score(pixel_labels, pixel_scores))
        pixel_f1max = calculate_f1max(pixel_labels, pixel_scores)
        aupro, region_count = calculate_aupro(masks, maps)

        result = {
            "category": category,
            "normal_count": int((category_df.label == 0).sum()),
            "abnormal_count": int((category_df.label == 1).sum()),
            "image_AUROC": float(roc_auc_score(image_labels, image_scores)),
            "image_AP": float(average_precision_score(image_labels, image_scores)),
            "image_F1max": calculate_f1max(image_labels, image_scores),
            "pixel_AUROC": pixel_auroc,
            "pixel_AP": pixel_ap,
            "pixel_F1max": pixel_f1max,
            "AUPRO_0.30": aupro,
            "defect_regions": region_count,
        }
        result.update(
            fixed_threshold_metrics(
                image_labels,
                image_scores,
                IMAGE_THRESHOLD,
                "image",
            )
        )
        result.update(
            fixed_threshold_metrics(
                pixel_labels,
                pixel_scores,
                PIXEL_THRESHOLD,
                "pixel",
            )
        )

        metric_rows.append(result)
        partial_metrics = pd.DataFrame(metric_rows)
        partial_metrics.to_csv(
            output_dir / "winclip_4shot_metrics_partial.csv",
            index=False,
            encoding="utf-8-sig",
        )

        print(partial_metrics.tail(1).to_string(index=False), flush=True)
        del maps, masks, pixel_labels, pixel_scores
        gc.collect()

        # Persist reference records after each category.
        (output_dir / "experiment_config.json").write_text(
            json.dumps(config, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    metrics = add_macro(pd.DataFrame(metric_rows))
    save_metrics(metrics, output_dir)

    if len(all_rows) != 515:
        raise RuntimeError(f"Expected 515 test images, got {len(all_rows)}.")

    if not (
        (pd.DataFrame(all_rows)["k_shot"] == K_SHOT).all()
        and (pd.DataFrame(all_rows)["reference_count"] == K_SHOT).all()
    ):
        raise RuntimeError("Prediction records contain an invalid k-shot setting.")

    print("\n" + "=" * 76, flush=True)
    print("08 COMPLETED", flush=True)
    print(metrics.to_string(index=False, float_format=lambda value: f"{value:.6f}"))
    print(f"Total test images : {len(all_rows)}", flush=True)
    print(f"Seed              : {seed}", flush=True)
    print(f"Device            : {device} ({device_name})", flush=True)
    print(f"Elapsed seconds   : {time.perf_counter() - start_time:.2f}", flush=True)
    print(f"Results           : {output_dir}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="WinCLIP 4-shot few-shot evaluation on Intel XPU."
    )
    parser.add_argument(
        "--seed",
        type=int,
        choices=SEEDS,
        required=True,
        help="Run one fixed reference-image sampling seed: 42, 123, or 2025.",
    )
    args = parser.parse_args()
    main(args.seed)

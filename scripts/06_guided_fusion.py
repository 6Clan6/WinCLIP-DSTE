# -*- coding: utf-8 -*-
"""
WinCLIP-guided DSTE residual fusion: five-category offline experiment (conservative degenerate-gate fix).

Method:
    When q99 - q90 <= 1e-8 set Rw to zero. Otherwise use the formula below.
    q90 = 90th percentile of the WinCLIP map within each image
    q99 = 99th percentile of the WinCLIP map within each image
    Rw  = clip((W - q90) / (q99 - q90), 0, 1)
    M   = clip(W + beta * D * Rw * (1 - W), 0, 1)

The gate is computed from the WinCLIP map only. It does not use test labels,
ground-truth masks, test-set calibration, or parameter selection.

This script:
    - reads saved WinCLIP and guarded DSTE maps; no inference/XPU;
    - checks image-key alignment, labels, masks, reference counts and map ranges;
    - compares WinCLIP, DSTE, 50:50 fusion, fixed residual fusion, and
      WinCLIP-guided residual fusion;
    - reports per-category and five-category macro metrics;
    - never overwrites an existing output directory.

Run from project root (CMD):
    python scripts\\06_guided_fusion.py --seed 42

Optional:
    --save-maps   Save the generated gate and guided residual maps.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.ndimage import label as connected_components
from sklearn.metrics import (
    auc,
    average_precision_score,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)

IMAGE_SIZE = (240, 240)
TOP_RATIO = 0.05
FPR_LIMIT = 0.30
CATEGORIES = ("carpet", "grid", "leather", "tile", "wood")
EPS = 1e-6
GATE_Q_LOW = 90.0
GATE_Q_HIGH = 99.0


def parse_args():
    p = argparse.ArgumentParser(
        description="Offline WinCLIP-guided DSTE residual fusion."
    )
    p.add_argument("--seed", type=int, default=42, choices=[42, 123, 2025])
    p.add_argument("--beta", type=float, default=0.10)
    p.add_argument("--winclip-csv", default=None)
    p.add_argument(
        "--dste-root",
        default="results/dste_texture_xpu_v1_1_2_guarded",
    )
    p.add_argument(
        "--output-root",
        default="results/winclip_dste_winclip_guided_residual_v2",
    )
    p.add_argument(
        "--save-maps",
        action="store_true",
        help="Save per-image WinCLIP gates and guided residual maps.",
    )
    return p.parse_args()


def resolve(root: Path, value: str | Path) -> Path:
    p = Path(value)
    return p if p.is_absolute() else root / p


def load_map(root: Path, value: str, name: str, unit=True) -> np.ndarray:
    p = resolve(root, value)
    if not p.is_file():
        raise FileNotFoundError(f"{name} not found: {p}")
    a = np.asarray(np.load(p, allow_pickle=False), dtype=np.float32).squeeze()
    if a.shape != IMAGE_SIZE:
        raise ValueError(f"{name} shape must be {IMAGE_SIZE}, got {a.shape}: {p}")
    if not np.isfinite(a).all():
        raise ValueError(f"{name} contains NaN/Inf: {p}")
    if unit:
        lo, hi = float(a.min()), float(a.max())
        if lo < -1e-5 or hi > 1.0 + 1e-5:
            raise ValueError(
                f"{name} outside [0,1] (min={lo:.8g}, max={hi:.8g}): {p}"
            )
        a = np.clip(a, 0.0, 1.0)
    return a


def top_fraction_mean(a: np.ndarray, ratio=TOP_RATIO) -> float:
    flat = np.asarray(a, dtype=np.float32).ravel()
    k = max(1, int(math.ceil(flat.size * ratio)))
    return float(np.partition(flat, flat.size - k)[-k:].mean())


def f1_max(y, scores) -> float:
    p, r, _ = precision_recall_curve(y, scores)
    den = p + r
    f = np.divide(2 * p * r, den, out=np.zeros_like(den), where=den > 0)
    return float(np.max(f))


def calculate_aupro(masks: np.ndarray, maps: np.ndarray):
    weights = np.ones(masks.shape, dtype=np.float64)
    regions_total = 0
    structure = np.ones((3, 3), dtype=np.uint8)
    for i, mask in enumerate(masks):
        regions, n_regions = connected_components(mask, structure=structure)
        regions_total += int(n_regions)
        if n_regions:
            counts = np.bincount(regions.ravel())
            pos = regions > 0
            weights[i][pos] = 1.0 / counts[regions[pos]]
    if regions_total == 0 or not np.any(masks == 0):
        raise ValueError("AUPRO requires defect regions and normal pixels.")
    fpr, pro, _ = roc_curve(
        masks.ravel(),
        maps.ravel(),
        sample_weight=weights.ravel(),
        drop_intermediate=True,
    )
    end = int(np.searchsorted(fpr, FPR_LIMIT, side="right"))
    xs, ys = fpr[:end], pro[:end]
    if len(xs) == 0:
        raise ValueError("Cannot construct AUPRO interval.")
    if xs[-1] < FPR_LIMIT:
        if end >= len(fpr):
            boundary = ys[-1]
        else:
            x0, x1 = fpr[end - 1], fpr[end]
            y0, y1 = pro[end - 1], pro[end]
            boundary = y0 + (y1 - y0) * (FPR_LIMIT - x0) / (x1 - x0)
        xs = np.append(xs, FPR_LIMIT)
        ys = np.append(ys, boundary)
    return float(auc(xs, ys) / FPR_LIMIT), regions_total


def evaluate_variant(name, labels_img, image_scores, masks, score_maps):
    pixel_y = masks.reshape(-1).astype(np.uint8)
    pixel_s = score_maps.reshape(-1).astype(np.float64)
    aupro, n_regions = calculate_aupro(masks, score_maps)
    return {
        "variant": name,
        "image_AUROC_map_top5": float(roc_auc_score(labels_img, image_scores)),
        "image_AP_map_top5": float(average_precision_score(labels_img, image_scores)),
        "image_F1max_map_top5": f1_max(labels_img, image_scores),
        "pixel_AUROC": float(roc_auc_score(pixel_y, pixel_s)),
        "pixel_AP": float(average_precision_score(pixel_y, pixel_s)),
        "pixel_F1max": f1_max(pixel_y, pixel_s),
        "AUPRO_0.30": aupro,
        "defect_regions": int(n_regions),
        "image_score_definition": "mean of top 5% pixels in the corresponding map",
    }


def winclip_candidate_gate(w: np.ndarray):
    """
    Per-image unsupervised gate derived only from the saved WinCLIP map.
    The q90-q99 interval is linearly mapped to [0,1].
    """
    q_low = float(np.percentile(w, GATE_Q_LOW))
    q_high = float(np.percentile(w, GATE_Q_HIGH))
    span = q_high - q_low
    if span <= 1e-8:
        # Conservative degenerate-map fallback:
        # do not add DSTE residual when WinCLIP has no usable spatial contrast.
        # This preserves the original WinCLIP map for this image.
        gate = np.zeros_like(w, dtype=np.float32)
        fallback = True
    else:
        gate = np.clip((w - q_low) / span, 0.0, 1.0).astype(np.float32)
        fallback = False
    return gate, q_low, q_high, fallback


def main():
    args = parse_args()
    if not (0.0 < args.beta <= 0.25):
        raise ValueError("--beta must be in (0, 0.25]; default is 0.10.")

    root = Path(__file__).resolve().parent.parent
    win_csv = (
        resolve(root, args.winclip_csv)
        if args.winclip_csv
        else root / "results" / "winclip_4shot_xpu_fixed"
             / f"seed_{args.seed}" / "winclip_4shot_predictions.csv"
    )
    dste_root = resolve(root, args.dste_root)
    output_dir = resolve(root, args.output_root) / f"seed_{args.seed}"

    if output_dir.exists():
        raise FileExistsError(
            f"Refusing to use an existing output directory: {output_dir}\n"
            "Choose a new --output-root; no existing results will be overwritten."
        )
    if not win_csv.is_file():
        raise FileNotFoundError(f"WinCLIP CSV not found: {win_csv}")

    win_all = pd.read_csv(win_csv)
    required_win = [
        "category", "seed", "defect_type", "image", "label", "anomaly_score",
        "k_shot", "reference_count", "map_path", "mask_path", "defect_pixels",
    ]
    missing = [c for c in required_win if c not in win_all.columns]
    if missing:
        raise ValueError(f"WinCLIP CSV missing columns: {missing}")

    metric_rows, image_rows, gate_rows, config_records = [], [], [], []
    category_counts = {}

    print("=" * 92)
    print("WINCLIP-GUIDED DSTE RESIDUAL FUSION")
    print(f"Project root : {root}")
    print(f"Seed         : {args.seed}")
    print(f"Beta         : {args.beta:.3f} (fixed before evaluation)")
    print(f"Gate         : WinCLIP per-image q{GATE_Q_LOW:.0f} to q{GATE_Q_HIGH:.0f}")
    print("Inference    : none; CPU offline post-processing only")
    print("Test labels  : not used for gate calculation or parameter selection")
    print("Formula      : clip(W + beta * D * Rw * (1-W), 0, 1)")
    print("=" * 92)

    # Validate all input roots/configurations before creating output.
    category_inputs = []
    for category in CATEGORIES:
        win = win_all[
            (win_all["category"] == category)
            & (win_all["seed"].astype(int) == args.seed)
        ].copy()

        dste_dir = (
            dste_root / f"seed_{args.seed}" / category / "ablation_lbp_direction"
        )
        dste_csv = dste_dir / "dste_texture_predictions.csv"
        cfg_path = dste_dir / "experiment_config.json"
        if not dste_csv.is_file() or not cfg_path.is_file():
            raise FileNotFoundError(
                f"Missing guarded DSTE prediction/config for {category}:\n{dste_csv}"
            )

        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        if cfg.get("category") != category or int(cfg.get("seed", -1)) != args.seed:
            raise ValueError(f"DSTE config category/seed mismatch for {category}.")
        if int(cfg.get("reference_count", -1)) != 4:
            raise ValueError(f"Expected four DSTE references for {category}.")
        if cfg.get("test_labels_used_for_calibration") is True:
            raise ValueError(f"DSTE test-label calibration detected for {category}.")
        if cfg.get("test_images_used_for_reference_memory") is True:
            raise ValueError(f"Test images entered DSTE reference memory for {category}.")

        dste = pd.read_csv(dste_csv)
        required_dste = [
            "category", "seed", "ablation", "defect_type", "image", "label",
            "reference_count", "defect_pixels_at_240", "combined_texture_map",
            "lbp_score_map", "direction_score_map", "combined_image_score",
        ]
        missing = [c for c in required_dste if c not in dste.columns]
        if missing:
            raise ValueError(f"DSTE CSV missing columns for {category}: {missing}")
        dste = dste[
            (dste["category"] == category)
            & (dste["seed"].astype(int) == args.seed)
            & (dste["ablation"] == "lbp_direction")
        ].copy()

        keys = ["category", "seed", "defect_type", "image"]
        if win.duplicated(keys).any() or dste.duplicated(keys).any():
            raise ValueError(f"Duplicate matching keys in {category}.")
        merged = win.merge(
            dste, on=keys, how="outer", suffixes=("_w", "_d"),
            indicator=True, validate="one_to_one",
        )
        if not (merged["_merge"] == "both").all():
            raise ValueError(f"WinCLIP/DSTE rows do not match for {category}:\n"
                             + merged.loc[merged["_merge"] != "both", keys]
                             .head(10).to_string())
        merged = merged.drop(columns="_merge").sort_values(
            ["defect_type", "image"]
        ).reset_index(drop=True)

        if not np.array_equal(
            merged["label_w"].astype(int), merged["label_d"].astype(int)
        ):
            raise ValueError(f"Image labels disagree for {category}.")
        if not np.array_equal(
            merged["defect_pixels"].astype(int),
            merged["defect_pixels_at_240"].astype(int),
        ):
            raise ValueError(f"Defect pixel counts disagree for {category}.")
        if not (merged["k_shot"].astype(int) == 4).all():
            raise ValueError(f"WinCLIP is not uniformly 4-shot for {category}.")
        if not (merged["reference_count_w"].astype(int) == 4).all():
            raise ValueError(f"WinCLIP reference count mismatch for {category}.")
        if not (merged["reference_count_d"].astype(int) == 4).all():
            raise ValueError(f"DSTE reference count mismatch for {category}.")

        category_inputs.append((category, merged, cfg))

    # Do not create output until all input CSV/config alignment checks pass.
    output_dir.mkdir(parents=True, exist_ok=False)

    for category, merged, cfg in category_inputs:
        print(f"\n[{category.upper()}]")
        labels_img = merged["label_w"].to_numpy(dtype=np.uint8)
        masks, maps_by_variant = [], {
            "WinCLIP": [],
            "DSTE_LBP": [],
            "DSTE_Direction": [],
            "DSTE_Combined": [],
            "WinCLIP_plus_DSTE_50_50": [],
            "WinCLIP_residual_LBP_beta": [],
            "WinCLIP_residual_Direction_beta": [],
            "WinCLIP_residual_Combined_beta": [],
            "WinCLIP_guided_residual_LBP_beta": [],
            "WinCLIP_guided_residual_Direction_beta": [],
            "WinCLIP_guided_residual_Combined_beta": [],
        }

        for _, row in merged.iterrows():
            image = str(row["image"])
            w = load_map(root, row["map_path"], "WinCLIP map")
            lbp = load_map(root, row["lbp_score_map"], "DSTE LBP map")
            direction = load_map(
                root, row["direction_score_map"], "DSTE Direction map"
            )
            d = load_map(root, row["combined_texture_map"], "DSTE combined map")
            mask = load_map(root, row["mask_path"], "ground-truth mask", unit=False)
            mask = (mask > 0).astype(np.uint8)
            if int(mask.sum()) != int(row["defect_pixels"]):
                raise ValueError(f"Mask pixel count mismatch: {category}/{image}")

            gate, q90, q99, fallback = winclip_candidate_gate(w)
            fixed_residual_lbp = np.clip(
                w + args.beta * lbp * (1.0 - w), 0.0, 1.0
            )
            fixed_residual_direction = np.clip(
                w + args.beta * direction * (1.0 - w), 0.0, 1.0
            )
            fixed_residual = np.clip(
                w + args.beta * d * (1.0 - w), 0.0, 1.0
            )
            guided_lbp = np.clip(
                w + args.beta * lbp * gate * (1.0 - w), 0.0, 1.0
            )
            guided_direction = np.clip(
                w + args.beta * direction * gate * (1.0 - w), 0.0, 1.0
            )
            guided_combined = np.clip(
                w + args.beta * d * gate * (1.0 - w), 0.0, 1.0
            )
            if fallback:
                fallback_diff = float(np.max(np.abs(guided_combined - w)))
                if fallback_diff > 1e-7:
                    raise AssertionError(
                        f"Degenerate gate did not preserve WinCLIP: "
                        f"{category}/{image}, max_diff={fallback_diff}"
                    )
            fixed_50 = 0.5 * w + 0.5 * d

            current = {
                "WinCLIP": w,
                "DSTE_LBP": lbp,
                "DSTE_Direction": direction,
                "DSTE_Combined": d,
                "WinCLIP_plus_DSTE_50_50": fixed_50,
                "WinCLIP_residual_LBP_beta": fixed_residual_lbp,
                "WinCLIP_residual_Direction_beta": fixed_residual_direction,
                "WinCLIP_residual_Combined_beta": fixed_residual,
                "WinCLIP_guided_residual_LBP_beta": guided_lbp,
                "WinCLIP_guided_residual_Direction_beta": guided_direction,
                "WinCLIP_guided_residual_Combined_beta": guided_combined,
            }
            for name, arr in current.items():
                if (
                    not np.isfinite(arr).all()
                    or float(arr.min()) < -1e-6
                    or float(arr.max()) > 1.000001
                ):
                    raise ValueError(f"Invalid map values: {category}/{name}/{image}")
                maps_by_variant[name].append(arr.astype(np.float32, copy=False))

            masks.append(mask)
            gate_rows.append({
                "category": category,
                "seed": args.seed,
                "defect_type": row["defect_type"],
                "image": image,
                "winclip_q90": q90,
                "winclip_q99": q99,
                "gate_mean": float(gate.mean()),
                "gate_fraction_positive": float(np.mean(gate > 0)),
                "gate_fraction_at_one": float(np.mean(gate >= 1)),
                "degenerate_gate_fallback": bool(fallback),
            })
            image_rows.append({
                "category": category,
                "seed": args.seed,
                "defect_type": row["defect_type"],
                "image": image,
                "label": int(row["label_w"]),
                "defect_pixels": int(mask.sum()),
                "winclip_top5": top_fraction_mean(w),
                "dste_combined_top5": top_fraction_mean(d),
                "fixed_residual_lbp_top5": top_fraction_mean(fixed_residual_lbp),
                "fixed_residual_direction_top5": top_fraction_mean(fixed_residual_direction),
                "fixed_residual_top5": top_fraction_mean(fixed_residual),
                "guided_lbp_top5": top_fraction_mean(guided_lbp),
                "guided_direction_top5": top_fraction_mean(guided_direction),
                "guided_combined_top5": top_fraction_mean(guided_combined),
            })

            if args.save_maps:
                map_dir = output_dir / "maps" / category / str(row["defect_type"]) / Path(image).stem
                map_dir.mkdir(parents=True, exist_ok=True)
                np.save(map_dir / "winclip_gate.npy", gate)
                np.save(map_dir / "guided_lbp.npy", guided_lbp)
                np.save(map_dir / "guided_direction.npy", guided_direction)
                np.save(map_dir / "guided_combined.npy", guided_combined)

        masks_array = np.stack(masks).astype(np.uint8)
        for name, list_maps in maps_by_variant.items():
            stack = np.stack(list_maps).astype(np.float32)
            scores = np.asarray(
                [top_fraction_mean(m) for m in stack], dtype=np.float64
            )
            result = evaluate_variant(
                name, labels_img, scores, masks_array, stack
            )
            result["category"] = category
            result["test_images"] = len(merged)
            result["beta"] = args.beta if "residual" in name else np.nan
            result["gate_q_low"] = GATE_Q_LOW if "guided" in name else np.nan
            result["gate_q_high"] = GATE_Q_HIGH if "guided" in name else np.nan
            metric_rows.append(result)

        category_counts[category] = len(merged)
        config_records.append({
            "category": category,
            "test_images": len(merged),
            "dste_reference_count": int(cfg["reference_count"]),
            "dste_calibration": cfg.get("calibration"),
            "dste_branch_calibration": cfg.get("branch_calibration"),
        })
        print(f"Matched images: {len(merged)}/{len(merged)} | masks: PASS")
        print(f"Images evaluated: {len(merged)}; all pixels evaluated.")

    metrics_df = pd.DataFrame(metric_rows)
    metric_cols = [
        "image_AUROC_map_top5", "image_AP_map_top5", "image_F1max_map_top5",
        "pixel_AUROC", "pixel_AP", "pixel_F1max", "AUPRO_0.30",
    ]
    macro_df = metrics_df.groupby("variant")[metric_cols].mean().reset_index()
    macro_df.insert(1, "category_count", len(CATEGORIES))

    metrics_df.to_csv(
        output_dir / "guided_residual_category_metrics.csv",
        index=False, encoding="utf-8-sig",
    )
    macro_df.to_csv(
        output_dir / "guided_residual_macro_metrics.csv",
        index=False, encoding="utf-8-sig",
    )
    pd.DataFrame(image_rows).to_csv(
        output_dir / "guided_residual_image_scores.csv",
        index=False, encoding="utf-8-sig",
    )
    pd.DataFrame(gate_rows).to_csv(
        output_dir / "winclip_gate_diagnostics.csv",
        index=False, encoding="utf-8-sig",
    )

    config_out = {
        "experiment": "WinCLIP-guided DSTE residual fusion",
        "status": "pre_specified_exploratory_comparison",
        "seed": args.seed,
        "categories": list(CATEGORIES),
        "matched_test_images": int(sum(category_counts.values())),
        "category_counts": category_counts,
        "beta": args.beta,
        "gate": {
            "source": "WinCLIP map only",
            "low_quantile": GATE_Q_LOW,
            "high_quantile": GATE_Q_HIGH,
            "formula": "clip((W - percentile(W,90)) / (percentile(W,99)-percentile(W,90)), 0, 1)",
            "fallback": "zero gate if q99-q90 <= 1e-8; preserve WinCLIP map",
            "per_image": True,
        },
        "fusion_formula": "clip(W + beta * DSTE * Rw * (1-W), 0, 1)",
        "test_labels_used_for_gate": False,
        "test_labels_used_for_calibration": False,
        "test_labels_used_for_parameter_selection": False,
        "inference_rerun": False,
        "image_score": "mean of top 5% pixels",
        "pixel_metrics": "all test pixels per category",
        "category_configs": config_records,
        "saved_maps": bool(args.save_maps),
        "note": (
            "The gate is a deterministic per-image spatial weighting based only "
            "on the WinCLIP map. This is an exploratory heuristic, not a calibrated "
            "probability or a guaranteed improvement."
        ),
    }
    (output_dir / "guided_residual_config.json").write_text(
        json.dumps(config_out, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    print("\n" + "=" * 92)
    print("WINCLIP-GUIDED RESIDUAL FUSION COMPLETED")
    print(f"Output: {output_dir}")
    print(f"Matched images: {sum(category_counts.values())}/515")
    print("\nMACRO AVERAGE ACROSS FIVE CATEGORIES")
    print(macro_df.to_string(index=False, float_format=lambda x: f"{x:.6f}"))
    print("\nGate diagnostics:")
    gdf = pd.DataFrame(gate_rows)
    print(
        gdf.groupby("category")[
            ["gate_mean", "gate_fraction_positive", "gate_fraction_at_one"]
        ].mean().to_string(float_format=lambda x: f"{x:.4f}")
    )
    print("=" * 92)


if __name__ == "__main__":
    main()

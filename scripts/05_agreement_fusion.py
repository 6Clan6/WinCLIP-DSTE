# -*- coding: utf-8 -*-
"""
WinCLIP + DSTE branch-agreement-gated residual fusion
Run from project root (CMD):
    python scripts\\05_agreement_fusion.py --seed 42

This is an offline experiment. It reads saved WinCLIP/DSTE maps only:
- no WinCLIP/DSTE inference
- no XPU use
- no test-label calibration or parameter selection
- beta remains fixed at 0.10 for this first hypothesis test
- old result folders are never overwritten

Gate:
    A = 2 * min(LBP, Direction) / (LBP + Direction + eps)
Fusion:
    F = clip(W + beta * DSTE_Combined * A * (1-W), 0, 1)

A is a simple branch-agreement proxy, NOT a learned probability of correctness.
"""

from __future__ import annotations
import argparse, json, math
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.ndimage import label as connected_components
from sklearn.metrics import (
    average_precision_score, auc, precision_recall_curve,
    roc_auc_score, roc_curve
)

SIZE = (240, 240)
CATEGORIES = ("carpet", "grid", "leather", "tile", "wood")
TOP_RATIO = 0.05
FPR_LIMIT = 0.30
EPS = 1e-8


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--seed", type=int, default=42, choices=[42, 123, 2025])
    p.add_argument("--beta", type=float, default=0.10, choices=[0.10])
    p.add_argument("--winclip-csv", default=None)
    p.add_argument("--dste-root", default="results/dste_texture_xpu_v1_1_2_guarded")
    p.add_argument("--output-root", default="results/winclip_dste_agreement_gated_v1")
    p.add_argument("--save-maps", action="store_true")
    return p.parse_args()


def resolve(root, value):
    p = Path(value)
    return p if p.is_absolute() else root / p


def load_map(root, value, name, unit=True):
    p = resolve(root, str(value))
    if not p.is_file():
        raise FileNotFoundError(f"{name} not found: {p}")
    a = np.asarray(np.load(p, allow_pickle=False), dtype=np.float32).squeeze()
    if a.shape != SIZE:
        raise ValueError(f"{name} must be {SIZE}, got {a.shape}: {p}")
    if not np.isfinite(a).all():
        raise ValueError(f"{name} contains NaN/Inf: {p}")
    if unit:
        lo, hi = float(a.min()), float(a.max())
        if lo < -1e-5 or hi > 1.0 + 1e-5:
            raise ValueError(f"{name} outside [0,1]: min={lo}, max={hi}, file={p}")
        a = np.clip(a, 0, 1)
    return a


def top5(a):
    x = np.asarray(a, dtype=np.float32).ravel()
    k = max(1, int(math.ceil(x.size * TOP_RATIO)))
    return float(np.partition(x, x.size-k)[-k:].mean())


def f1max(y, s):
    p, r, _ = precision_recall_curve(y, s)
    den = p + r
    f = np.divide(2*p*r, den, out=np.zeros_like(den), where=den > 0)
    return float(f.max())


def aupro(masks, maps):
    weights = np.ones(masks.shape, dtype=np.float64)
    n_regions = 0
    structure = np.ones((3, 3), dtype=np.uint8)
    for i, mask in enumerate(masks):
        lab, n = connected_components(mask, structure=structure)
        n_regions += int(n)
        if n:
            counts = np.bincount(lab.ravel())
            pos = lab > 0
            weights[i][pos] = 1.0 / counts[lab[pos]]
    if n_regions == 0 or not np.any(masks == 0):
        raise ValueError("AUPRO requires defect regions and normal pixels.")
    fpr, pro, _ = roc_curve(masks.ravel(), maps.ravel(),
                            sample_weight=weights.ravel(),
                            drop_intermediate=True)
    end = int(np.searchsorted(fpr, FPR_LIMIT, side="right"))
    xs, ys = fpr[:end], pro[:end]
    if len(xs) == 0:
        raise ValueError("Cannot construct AUPRO interval.")
    if xs[-1] < FPR_LIMIT:
        if end >= len(fpr):
            boundary = ys[-1]
        else:
            x0, x1 = fpr[end-1], fpr[end]
            y0, y1 = pro[end-1], pro[end]
            boundary = y0 + (y1-y0)*(FPR_LIMIT-x0)/(x1-x0)
        xs, ys = np.append(xs, FPR_LIMIT), np.append(ys, boundary)
    return float(auc(xs, ys)/FPR_LIMIT), n_regions


def metrics(name, labels, masks, maps):
    image_scores = np.asarray([top5(m) for m in maps])
    pix_y, pix_s = masks.ravel().astype(np.uint8), maps.ravel().astype(np.float64)
    area, nreg = aupro(masks, maps)
    return {
        "variant": name,
        "image_AUROC_map_top5": float(roc_auc_score(labels, image_scores)),
        "image_AP_map_top5": float(average_precision_score(labels, image_scores)),
        "image_F1max_map_top5": f1max(labels, image_scores),
        "pixel_AUROC": float(roc_auc_score(pix_y, pix_s)),
        "pixel_AP": float(average_precision_score(pix_y, pix_s)),
        "pixel_F1max": f1max(pix_y, pix_s),
        "AUPRO_0.30": area,
        "defect_regions": int(nreg),
    }


def make_gate(lbp, direction):
    # If both branches are near zero, the gate is near zero.
    # If both respond similarly, the gate approaches one.
    # If they disagree strongly, the gate is reduced.
    return np.clip(
        2.0 * np.minimum(lbp, direction) / (lbp + direction + EPS),
        0.0, 1.0
    ).astype(np.float32)


def main():
    args = parse_args()
    if not (0 < args.beta <= 0.25):
        raise ValueError("--beta must be in (0, 0.25]. Use 0.10 for this first test.")

    root = Path(__file__).resolve().parent.parent
    win_csv = (resolve(root, args.winclip_csv) if args.winclip_csv else
               root / "results/winclip_4shot_xpu_fixed" /
               f"seed_{args.seed}/winclip_4shot_predictions.csv")
    dste_root = resolve(root, args.dste_root)
    outdir = resolve(root, args.output_root) / f"seed_{args.seed}"

    if outdir.exists():
        raise FileExistsError(f"Output folder already exists; refusing overwrite: {outdir}")
    if not win_csv.is_file():
        raise FileNotFoundError(f"WinCLIP CSV not found: {win_csv}")

    win_all = pd.read_csv(win_csv)
    req_w = ["category","seed","defect_type","image","label","k_shot",
             "reference_count","map_path","mask_path","defect_pixels"]
    miss = [c for c in req_w if c not in win_all.columns]
    if miss:
        raise ValueError(f"WinCLIP CSV missing columns: {miss}")

    # Create a new output folder only after the WinCLIP input has passed checks.
    # Optional --save-maps writes into this folder during the category loop.
    outdir.mkdir(parents=True, exist_ok=False)

    metric_rows, image_rows = [], []
    counts_by_cat = {}
    print("="*82)
    print("WINCLIP + DSTE AGREEMENT-GATED RESIDUAL FUSION")
    print(f"Seed={args.seed} | beta={args.beta:.3f} | offline CPU post-processing")
    print("No inference; test labels are used only for evaluation.")
    print("="*82)

    for cat in CATEGORIES:
        print(f"\\n[{cat.upper()}]")
        win = win_all[
            (win_all.category.astype(str).str.lower() == cat) &
            (win_all.seed.astype(int) == args.seed)
        ].copy()
        ddir = dste_root / f"seed_{args.seed}" / cat / "ablation_lbp_direction"
        d_csv, cfg_path = ddir/"dste_texture_predictions.csv", ddir/"experiment_config.json"
        if not d_csv.is_file() or not cfg_path.is_file():
            raise FileNotFoundError(f"Missing DSTE CSV/config for {cat}: {ddir}")
        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        if str(cfg.get("category","")).lower() != cat or int(cfg.get("seed",-1)) != args.seed:
            raise ValueError(f"DSTE category/seed mismatch: {cfg_path}")
        if int(cfg.get("reference_count",-1)) != 4:
            raise ValueError(f"Expected four DSTE references for {cat}")
        if cfg.get("test_labels_used_for_calibration") is True:
            raise ValueError(f"Test labels used for DSTE calibration: {cat}")
        if cfg.get("test_images_used_for_reference_memory") is True:
            raise ValueError(f"Test images entered DSTE memory: {cat}")

        dste = pd.read_csv(d_csv)
        req_d = ["category","seed","ablation","defect_type","image","label",
                 "reference_count","defect_pixels_at_240","combined_texture_map",
                 "lbp_score_map","direction_score_map"]
        miss = [c for c in req_d if c not in dste.columns]
        if miss:
            raise ValueError(f"DSTE CSV missing columns for {cat}: {miss}")
        dste = dste[
            (dste.category.astype(str).str.lower() == cat) &
            (dste.seed.astype(int) == args.seed) &
            (dste.ablation == "lbp_direction")
        ].copy()

        keys = ["category","seed","defect_type","image"]
        if win.duplicated(keys).any() or dste.duplicated(keys).any():
            raise ValueError(f"Duplicate join keys in {cat}")
        merged = win.merge(dste, on=keys, how="outer", suffixes=("_w","_d"),
                           indicator=True, validate="one_to_one")
        if not (merged._merge == "both").all():
            raise ValueError(f"WinCLIP/DSTE unmatched rows in {cat}")
        merged = merged.drop(columns="_merge").sort_values(
            ["defect_type","image"]).reset_index(drop=True)
        if not np.array_equal(merged.label_w.astype(int), merged.label_d.astype(int)):
            raise ValueError(f"Image label disagreement in {cat}")
        if not np.array_equal(merged.defect_pixels.astype(int),
                              merged.defect_pixels_at_240.astype(int)):
            raise ValueError(f"Defect-pixel count disagreement in {cat}")
        if not (merged.k_shot.astype(int) == 4).all():
            raise ValueError(f"WinCLIP is not uniformly 4-shot in {cat}")
        if not (merged.reference_count_w.astype(int) == 4).all() or not (
            merged.reference_count_d.astype(int) == 4).all():
            raise ValueError(f"Reference count mismatch in {cat}")

        labels = merged.label_w.to_numpy(dtype=np.uint8)
        masks = []
        variants = {
            "WinCLIP": [], "DSTE_Combined": [],
            "WinCLIP_residual_beta_010": [],
            "WinCLIP_agreement_gated_beta_010": []
        }
        per_cat_rows = []

        for _, row in merged.iterrows():
            w = load_map(root, row.map_path, "WinCLIP map")
            lbp = load_map(root, row.lbp_score_map, "DSTE LBP map")
            direc = load_map(root, row.direction_score_map, "DSTE Direction map")
            d = load_map(root, row.combined_texture_map, "DSTE combined map")
            mask = load_map(root, row.mask_path, "ground-truth mask", unit=False)
            mask = (mask > 0).astype(np.uint8)
            if int(mask.sum()) != int(row.defect_pixels):
                raise ValueError(f"Mask count mismatch: {cat}/{row.image}")

            gate = make_gate(lbp, direc)
            residual = np.clip(w + args.beta*d*(1-w), 0, 1).astype(np.float32)
            gated = np.clip(w + args.beta*d*gate*(1-w), 0, 1).astype(np.float32)
            current = {
                "WinCLIP": w,
                "DSTE_Combined": d,
                "WinCLIP_residual_beta_010": residual,
                "WinCLIP_agreement_gated_beta_010": gated
            }
            for name, arr in current.items():
                if not np.isfinite(arr).all() or arr.min() < -1e-6 or arr.max() > 1.000001:
                    raise ValueError(f"Invalid {name} map: {cat}/{row.image}")
                variants[name].append(arr.astype(np.float32, copy=False))
            masks.append(mask)
            per_cat_rows.append({
                "category": cat, "seed": args.seed,
                "defect_type": row.defect_type, "image": row.image,
                "label": int(row.label_w), "defect_pixels": int(mask.sum()),
                "winclip_top5": top5(w), "dste_top5": top5(d),
                "residual_top5": top5(residual), "gated_top5": top5(gated),
                "agreement_mean": float(gate.mean()),
                "agreement_top5": top5(gate)
            })

            if args.save_maps:
                sub = str(row.defect_type).replace("/", "_").replace("\\\\", "_")
                stem = Path(str(row.image)).stem
                target = outdir/"maps"/cat/sub
                target.mkdir(parents=True, exist_ok=True)
                np.save(target/f"{stem}_agreement_gate.npy", gate)
                np.save(target/f"{stem}_gated_fusion.npy", gated)

        mask_stack = np.stack(masks).astype(np.uint8)
        for name, arrs in variants.items():
            stack = np.stack(arrs).astype(np.float32)
            res = metrics(name, labels, mask_stack, stack)
            res["category"], res["test_images"] = cat, len(merged)
            metric_rows.append(res)
        image_rows.extend(per_cat_rows)
        counts_by_cat[cat] = len(merged)
        print(f"Matched {len(merged)}/{len(merged)} | masks PASS | "
              f"mean gate={np.mean([r['agreement_mean'] for r in per_cat_rows]):.4f}")

    mdf = pd.DataFrame(metric_rows)
    metric_cols = ["image_AUROC_map_top5","image_AP_map_top5","image_F1max_map_top5",
                   "pixel_AUROC","pixel_AP","pixel_F1max","AUPRO_0.30"]
    macro = mdf.groupby("variant")[metric_cols].mean().reset_index()
    macro.insert(1, "category_count", len(CATEGORIES))
    idf = pd.DataFrame(image_rows)

    mdf.to_csv(outdir/"agreement_gated_category_metrics.csv", index=False, encoding="utf-8-sig")
    macro.to_csv(outdir/"agreement_gated_macro_metrics.csv", index=False, encoding="utf-8-sig")
    idf.to_csv(outdir/"agreement_gated_image_scores.csv", index=False, encoding="utf-8-sig")
    config = {
        "experiment": "WinCLIP + DSTE branch-agreement-gated residual fusion",
        "status": "exploratory_first_hypothesis_test",
        "seed": args.seed, "categories": list(CATEGORIES),
        "category_counts": counts_by_cat, "matched_images": int(sum(counts_by_cat.values())),
        "beta": args.beta,
        "gate": "2*min(LBP,Direction)/(LBP+Direction+1e-8)",
        "fusion": "clip(W + beta*DSTE_Combined*gate*(1-W),0,1)",
        "gate_uses_test_labels": False, "beta_test_tuned": False,
        "inference_rerun": False,
        "caveat": "Agreement is a heuristic reliability proxy, not a calibrated correctness probability."
    }
    (outdir/"agreement_gated_config.json").write_text(
        json.dumps(config, indent=2, ensure_ascii=False), encoding="utf-8")

    pivot = mdf[mdf.variant.isin([
        "WinCLIP","WinCLIP_residual_beta_010",
        "WinCLIP_agreement_gated_beta_010"
    ])].pivot(index="category", columns="variant", values="pixel_AP")
    ax = pivot.plot(kind="bar", figsize=(11,6), width=0.8)
    ax.set_title("Pixel AP by category: baseline and gated residual fusion")
    ax.set_xlabel("Category"); ax.set_ylabel("Pixel AP"); ax.set_ylim(0,1)
    ax.grid(axis="y", alpha=0.25); ax.legend(title="Method")
    plt.xticks(rotation=0); plt.tight_layout()
    plt.savefig(outdir/"agreement_gated_comparison.png", dpi=220)
    plt.close()

    print("\\n" + "="*82)
    print("AGREEMENT-GATED FUSION COMPLETED")
    print(f"Output: {outdir}")
    print("\\nMACRO AVERAGE ACROSS FIVE CATEGORIES")
    print(macro.to_string(index=False, float_format=lambda x: f"{x:.6f}"))
    print("\\nCATEGORY-WISE PIXEL AP")
    print(pivot.to_string(float_format=lambda x: f"{x:.6f}"))
    print("="*82)
    print("Do not claim improvement unless the metrics support it.")


if __name__ == "__main__":
    main()

# -*- coding: utf-8 -*-
"""
DSTE saved heatmap integrity audit (READ ONLY)
================================================
Run from the Industrial_Anomaly_Project root in CMD:

    python scripts\\04_audit_texture_maps.py --seed 42 --category all

Or audit one category first:

    python scripts\\04_audit_texture_maps.py --seed 42 --category carpet

What it checks:
1. Prediction CSV rows, duplicate keys, and required map-path fields.
2. Every referenced LBP / Direction / combined map exists, is 240x240,
   finite, and within [0,1].
3. Corresponding raw-distance and 15x15 cell-score files exist and are valid.
4. Rebuilds 240x240 maps from saved 15x15 cell scores on CPU using bilinear
   interpolation, testing align_corners=False and True, then compares both
   reconstructions with the saved maps.
5. Reports path/file counts and writes audit reports to a NEW output folder.

It does NOT:
- run WinCLIP or DSTE inference;
- access test labels to calibrate or tune anything;
- use XPU;
- modify, overwrite, or delete any existing experiment result.

Important:
The interpolation comparison is diagnostic. The script reports both
align_corners settings and does not silently assume which one the original
pipeline intended.
"""

from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

try:
    import torch
    import torch.nn.functional as F
except Exception as exc:
    raise RuntimeError(
        "This audit requires the project's installed PyTorch. "
        "Activate .venv and run it with that Python interpreter."
    ) from exc

CATEGORIES = ("carpet", "grid", "leather", "tile", "wood")
BRANCHES = ("lbp", "direction")
RAW_SHAPE = (15, 15)
MAP_SHAPE = (240, 240)
EPS = 1e-12


def parse_args():
    p = argparse.ArgumentParser(description="Read-only DSTE heatmap integrity audit")
    p.add_argument("--seed", type=int, default=42, choices=[42, 123, 2025])
    p.add_argument("--category", default="all",
                   choices=["all", *CATEGORIES])
    p.add_argument("--dste-root", default="results/dste_texture_xpu_v1_1_2_guarded")
    p.add_argument("--output-root", default="results/dste_heatmap_integrity_audit_v1")
    return p.parse_args()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def resolve_path(project_root: Path, value) -> Path | None:
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return None
    s = str(value).strip()
    if not s or s.lower() in {"nan", "none", "null"}:
        return None
    p = Path(s)
    if p.is_absolute():
        return p
    return project_root / p


def load_npy(path: Path, expected_shape=None):
    if path is None or not path.is_file():
        return None, "MISSING"
    try:
        a = np.asarray(np.load(path, allow_pickle=False), dtype=np.float32).squeeze()
    except Exception as exc:
        return None, f"LOAD_ERROR:{type(exc).__name__}:{exc}"
    if expected_shape is not None and a.shape != expected_shape:
        return a, f"BAD_SHAPE:{a.shape}"
    if not np.isfinite(a).all():
        return a, "NON_FINITE"
    return a, "PASS"


def interpolation_rebuild(cell: np.ndarray, align_corners: bool):
    t = torch.from_numpy(np.asarray(cell, dtype=np.float32))[None, None]
    with torch.no_grad():
        out = F.interpolate(
            t, size=MAP_SHAPE, mode="bilinear", align_corners=align_corners
        )[0, 0]
    return out.cpu().numpy().astype(np.float32, copy=False)


def diff_stats(a, b):
    d = np.abs(np.asarray(a, dtype=np.float32) - np.asarray(b, dtype=np.float32))
    return {
        "max_abs_diff": float(d.max()),
        "mean_abs_diff": float(d.mean()),
        "fraction_gt_1e-5": float(np.mean(d > 1e-5)),
        "exact_equal": bool(np.array_equal(a, b)),
    }


def find_column(df, candidates):
    for c in candidates:
        if c in df.columns:
            return c
    return None


def derive_companion_path(map_path: Path, run_dir: Path, folder: str, branch: str):
    """
    Use the branch map's stem to locate its paired raw/cell NPY.
    Prefer the canonical directory layout; fall back to a unique recursive hit.
    """
    stem = map_path.stem
    canonical = run_dir / folder / branch / f"{stem}.npy"
    if canonical.is_file():
        return canonical
    hits = list(run_dir.glob(f"{folder}/**/{stem}.npy"))
    if len(hits) == 1:
        return hits[0]
    return canonical


def locate_map_path(project_root, run_dir, value, branch, stem_hint=None):
    p = resolve_path(project_root, value)
    if p is not None and p.is_file():
        return p
    stem = Path(str(value)).stem if value is not None else stem_hint
    if not stem or stem == ".":
        return None
    candidates = [
        run_dir / "branch_maps" / branch / f"{stem}.npy",
        run_dir / "texture_maps" / f"{stem}.npy",
    ]
    for c in candidates:
        if c.is_file():
            return c
    hits = list(run_dir.glob(f"**/{stem}.npy"))
    return hits[0] if len(hits) == 1 else (p if p is not None else None)


def audit_category(project_root: Path, dste_root: Path, seed: int, category: str):
    run_dir = dste_root / f"seed_{seed}" / category / "ablation_lbp_direction"
    csv_path = run_dir / "dste_texture_predictions.csv"
    config_path = run_dir / "experiment_config.json"

    print("\n" + "=" * 94)
    print(f"CATEGORY={category} | SEED={seed}")
    print(f"Run folder: {run_dir}")
    print("=" * 94)

    if not csv_path.is_file():
        print(f"[FATAL] Prediction CSV not found: {csv_path}")
        return [], {"category": category, "status": "MISSING_PREDICTION_CSV"}

    df = pd.read_csv(csv_path)
    print(f"Prediction rows: {len(df)}")
    print(f"CSV columns: {list(df.columns)}")

    cfg = {}
    if config_path.is_file():
        try:
            cfg = json.loads(config_path.read_text(encoding="utf-8"))
        except Exception as exc:
            print(f"[WARN] Config JSON cannot be parsed: {exc}")
    else:
        print("[WARN] experiment_config.json is missing.")

    image_col = find_column(df, ["image", "image_name", "filename", "file_name"])
    key_cols = [c for c in ["category", "seed", "defect_type", image_col] if c]
    if key_cols and df.duplicated(key_cols).any():
        print(f"[FAIL] Duplicate prediction keys: {int(df.duplicated(key_cols).sum())}")
    else:
        print("[PASS] No duplicate prediction keys detected.")

    branch_columns = {
        "lbp": find_column(df, ["lbp_score_map", "lbp_map", "lbp_map_path"]),
        "direction": find_column(df, [
            "direction_score_map", "direction_map", "direction_map_path"
        ]),
    }
    combined_col = find_column(df, [
        "combined_texture_map", "texture_map", "combined_map", "texture_map_path"
    ])
    print(f"Branch map columns: {branch_columns}")
    print(f"Combined map column: {combined_col}")

    if not all(branch_columns.values()):
        print("[FATAL] Could not identify both LBP and Direction map-path columns.")
        return [], {
            "category": category, "status": "UNKNOWN_BRANCH_MAP_COLUMNS",
            "rows": len(df), "columns": list(df.columns)
        }

    rows_out = []
    category_counts = {
        "rows": len(df), "branch_map_pass": 0, "cell_pass": 0,
        "raw_pass": 0, "rebuild_false_pass": 0, "rebuild_true_pass": 0,
        "combined_pass": 0, "path_mismatch": 0, "failures": 0
    }

    for idx, row in df.iterrows():
        image = str(row[image_col]) if image_col else str(idx)
        defect_type = str(row["defect_type"]) if "defect_type" in df.columns else ""
        for branch, map_col in branch_columns.items():
            map_path = locate_map_path(
                project_root, run_dir, row[map_col], branch
            )
            raw_path = derive_companion_path(
                map_path, run_dir, "raw_distance_maps", branch
            ) if map_path else None
            cell_path = derive_companion_path(
                map_path, run_dir, "cell_score_maps", branch
            ) if map_path else None

            saved_map, map_status = load_npy(map_path, MAP_SHAPE)
            raw, raw_status = load_npy(raw_path, RAW_SHAPE)
            cell, cell_status = load_npy(cell_path, RAW_SHAPE)

            in_range = (
                saved_map is not None and
                float(saved_map.min()) >= -1e-5 and
                float(saved_map.max()) <= 1.0 + 1e-5
            )
            raw_nonnegative = (
                raw is not None and float(raw.min()) >= -1e-6
            )
            cell_in_range = (
                cell is not None and
                float(cell.min()) >= -1e-5 and
                float(cell.max()) <= 1.0 + 1e-5
            )

            false_stats = true_stats = None
            false_match = true_match = False
            if saved_map is not None and cell is not None:
                rebuild_false = interpolation_rebuild(cell, False)
                rebuild_true = interpolation_rebuild(cell, True)
                false_stats = diff_stats(saved_map, rebuild_false)
                true_stats = diff_stats(saved_map, rebuild_true)
                false_match = false_stats["max_abs_diff"] <= 1e-5
                true_match = true_stats["max_abs_diff"] <= 1e-5

            branch_ok = map_status == "PASS" and in_range
            raw_ok = raw_status == "PASS" and raw_nonnegative
            cell_ok = cell_status == "PASS" and cell_in_range
            if branch_ok:
                category_counts["branch_map_pass"] += 1
            if raw_ok:
                category_counts["raw_pass"] += 1
            if cell_ok:
                category_counts["cell_pass"] += 1
            if false_match:
                category_counts["rebuild_false_pass"] += 1
            if true_match:
                category_counts["rebuild_true_pass"] += 1

            status = "PASS" if branch_ok and raw_ok and cell_ok and (
                false_match
            ) else "CHECK"
            if status != "PASS":
                category_counts["failures"] += 1

            rows_out.append({
                "category": category, "seed": seed, "image": image,
                "defect_type": defect_type, "branch": branch,
                "map_path": str(map_path) if map_path else "",
                "raw_path": str(raw_path) if raw_path else "",
                "cell_path": str(cell_path) if cell_path else "",
                "map_status": map_status, "map_in_0_1": bool(in_range),
                "raw_status": raw_status, "raw_nonnegative": bool(raw_nonnegative),
                "cell_status": cell_status, "cell_in_0_1": bool(cell_in_range),
                "align_corners_false_max_diff":
                    false_stats["max_abs_diff"] if false_stats else np.nan,
                "align_corners_false_mean_diff":
                    false_stats["mean_abs_diff"] if false_stats else np.nan,
                "align_corners_true_max_diff":
                    true_stats["max_abs_diff"] if true_stats else np.nan,
                "align_corners_true_mean_diff":
                    true_stats["mean_abs_diff"] if true_stats else np.nan,
                "rebuild_match_false": bool(false_match),
                "rebuild_match_true": bool(true_match),
                "sha256_map": sha256_file(map_path) if map_path and map_path.is_file() else "",
                "sha256_cell": sha256_file(cell_path) if cell_path and cell_path.is_file() else "",
                "status": status,
            })

    if combined_col:
        for _, row in df.iterrows():
            p = resolve_path(project_root, row[combined_col])
            if p is None or not p.is_file():
                # fallback by image/map stem
                stem = Path(str(row[combined_col])).stem
                p = run_dir / "texture_maps" / f"{stem}.npy"
            a, st = load_npy(p, MAP_SHAPE)
            ok = st == "PASS" and float(a.min()) >= -1e-5 and float(a.max()) <= 1.0 + 1e-5
            if ok:
                category_counts["combined_pass"] += 1
            else:
                category_counts["failures"] += 1
                rows_out.append({
                    "category": category, "seed": seed,
                    "image": str(row[image_col]) if image_col else "",
                    "branch": "combined", "map_path": str(p),
                    "map_status": st, "map_in_0_1": bool(ok), "status": "CHECK"
                })
    else:
        print("[WARN] Combined texture map column not found; combined maps not checked.")

    n = len(df)
    print("\n[BRANCH MAPS]")
    print(f"  valid 240x240 finite maps in [0,1]: "
          f"{category_counts['branch_map_pass']}/{2*n}")
    print(f"  valid 15x15 raw-distance maps: "
          f"{category_counts['raw_pass']}/{2*n}")
    print(f"  valid 15x15 cell-score maps in [0,1]: "
          f"{category_counts['cell_pass']}/{2*n}")
    print(f"  saved map matches bilinear rebuild align_corners=False: "
          f"{category_counts['rebuild_false_pass']}/{2*n}")
    print(f"  saved map matches bilinear rebuild align_corners=True: "
          f"{category_counts['rebuild_true_pass']}/{2*n}")
    if combined_col:
        print(f"  valid combined 240x240 maps: "
              f"{category_counts['combined_pass']}/{n}")
    print(f"  rows needing inspection: {category_counts['failures']}")

    # Show representative discrepancies rather than dumping hundreds of rows.
    bad = [r for r in rows_out if r.get("status") != "PASS"]
    if bad:
        print("\n[EXAMPLES REQUIRING INSPECTION]")
        for r in bad[:8]:
            print(
                f"  {r.get('image')} | {r.get('branch')} | "
                f"map={r.get('map_status')} | raw={r.get('raw_status')} | "
                f"cell={r.get('cell_status')} | "
                f"diff(false)={r.get('align_corners_false_max_diff')} | "
                f"diff(true)={r.get('align_corners_true_max_diff')}"
            )

    summary = {
        "category": category, "seed": seed,
        "config_category": cfg.get("category"),
        "config_seed": cfg.get("seed"),
        "reference_count": cfg.get("reference_count"),
        "prediction_rows": n,
        **category_counts,
        "result": "PASS" if category_counts["failures"] == 0 else "CHECK_REQUIRED",
    }
    print(f"\nCATEGORY RESULT: {summary['result']}")
    return rows_out, summary


def main():
    args = parse_args()
    project_root = Path(__file__).resolve().parent.parent
    dste_root = Path(args.dste_root)
    if not dste_root.is_absolute():
        dste_root = project_root / dste_root

    categories = CATEGORIES if args.category == "all" else (args.category,)
    output_root = Path(args.output_root)
    if not output_root.is_absolute():
        output_root = project_root / output_root
    output_dir = output_root / f"seed_{args.seed}"

    if output_dir.exists():
        raise FileExistsError(
            f"Audit output folder already exists; refusing overwrite:\n{output_dir}\n"
            "Choose a new --output-root for another audit."
        )

    print("=" * 94)
    print("DSTE HEATMAP INTEGRITY AUDIT — READ ONLY")
    print(f"Project root : {project_root}")
    print(f"DSTE root    : {dste_root}")
    print(f"Seed         : {args.seed}")
    print(f"Categories   : {', '.join(categories)}")
    print("No inference | No XPU | No label-based calibration | No source-result modifications")
    print("=" * 94)

    all_rows, summaries = [], []
    for cat in categories:
        rows, summary = audit_category(project_root, dste_root, args.seed, cat)
        all_rows.extend(rows)
        summaries.append(summary)

    output_dir.mkdir(parents=True, exist_ok=False)
    pd.DataFrame(all_rows).to_csv(
        output_dir / "heatmap_integrity_detail.csv",
        index=False, encoding="utf-8-sig"
    )
    pd.DataFrame(summaries).to_csv(
        output_dir / "heatmap_integrity_summary.csv",
        index=False, encoding="utf-8-sig"
    )
    (output_dir / "heatmap_integrity_summary.json").write_text(
        json.dumps(summaries, indent=2, ensure_ascii=False, default=str),
        encoding="utf-8"
    )

    print("\n" + "=" * 94)
    print("OVERALL SUMMARY")
    print(pd.DataFrame(summaries).to_string(index=False))
    print(f"\nAudit reports saved to: {output_dir}")
    if any(r["result"]!="PASS" or r["combined_pass"]!=r["rows"] or r["rebuild_false_pass"]!=2*r["rows"] for r in summaries):
        raise SystemExit("Audit failed: inspect the exported rows.")
    print("Existing experiment outputs were not modified.")
    print("=" * 94)


if __name__ == "__main__":
    main()

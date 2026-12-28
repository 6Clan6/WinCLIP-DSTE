"""
01_prepare_references.py

Prepare reproducible 4-normal-shot reference sets for five MVTec AD categories.
This script ONLY samples and copies train/good images. It does not run WinCLIP.
"""

from pathlib import Path
import csv
import hashlib
import json
import random
import shutil
from datetime import datetime

from PIL import Image


# ============================================================
# 1. Project configuration
# ============================================================

ROOT = Path(__file__).resolve().parent.parent

# Expected structure:
# project/
#   data/mvtec_ad/carpet/train/good/*.png
#   data/mvtec_ad/grid/train/good/*.png
#   ...
DATA_ROOT = ROOT / "data" / "mvtec_ad"

OUTPUT_ROOT = ROOT / "results" / "4shot_reference"
IMAGE_OUTPUT_ROOT = OUTPUT_ROOT / "reference_images"

CATEGORIES = ["carpet", "grid", "leather", "tile", "wood"]
SEEDS = [42, 123, 2025]
K_SHOT = 4

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}


# ============================================================
# 2. Helper functions
# ============================================================

def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def list_good_images(category: str) -> list[Path]:
    train_good_dir = DATA_ROOT / category / "train" / "good"

    if not train_good_dir.is_dir():
        raise FileNotFoundError(
            f"Cannot find training normal-image folder:\n{train_good_dir}\n"
            "Please check DATA_ROOT and the MVTec AD folder structure."
        )

    images = sorted(
        p for p in train_good_dir.iterdir()
        if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
    )

    if len(images) < K_SHOT:
        raise RuntimeError(
            f"{category}: only {len(images)} images found in train/good; "
            f"at least {K_SHOT} are required."
        )

    return images


def inspect_image(path: Path) -> tuple[int, int, str]:
    try:
        with Image.open(path) as img:
            img.verify()

        with Image.open(path) as img:
            width, height = img.size
            mode = img.mode

        return width, height, mode

    except Exception as exc:
        raise RuntimeError(f"Invalid image file: {path}\nReason: {exc}") from exc


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        raise RuntimeError(f"No rows to write: {path}")

    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


# ============================================================
# 3. Validate dataset root
# ============================================================

print("=" * 72)
print("07 | Prepare reproducible 4-normal-shot reference sets")
print("=" * 72)
print(f"Project root : {ROOT}")
print(f"Dataset root : {DATA_ROOT}")
print(f"Output root  : {OUTPUT_ROOT}")
print(f"Categories   : {CATEGORIES}")
print(f"Seeds        : {SEEDS}")
print(f"K-shot       : {K_SHOT}")

if not DATA_ROOT.is_dir():
    raise FileNotFoundError(
        f"Dataset root does not exist:\n{DATA_ROOT}\n\n"
        "Expected: project/data/mvtec_ad/<category>/train/good/"
    )

OUTPUT_ROOT.mkdir(parents=True, exist_ok=False)
IMAGE_OUTPUT_ROOT.mkdir(parents=True, exist_ok=False)


# ============================================================
# 4. Sample and copy reference images
# ============================================================

all_rows = []
summary_rows = []

for category_index, category in enumerate(CATEGORIES):
    source_images = list_good_images(category)

    print(f"\n[{category}] available train/good images: {len(source_images)}")

    for seed in SEEDS:
        # Independent deterministic random stream for each category and seed.
        effective_seed = seed + category_index * 10000
        rng = random.Random(effective_seed)

        selected = sorted(
            rng.sample(source_images, K_SHOT),
            key=lambda p: p.name
        )

        group_dir = IMAGE_OUTPUT_ROOT / f"seed_{seed}" / category
        group_dir.mkdir(parents=True, exist_ok=True)

        group_rows = []

        for shot_index, source_path in enumerate(selected, start=1):
            # Explicitly guard against accidentally sampling from test/ground_truth.
            source_resolved = source_path.resolve()
            expected_train_good = (
                DATA_ROOT / category / "train" / "good"
            ).resolve()

            if expected_train_good not in source_resolved.parents:
                raise RuntimeError(
                    f"Reference image is outside train/good: {source_resolved}"
                )

            width, height, mode = inspect_image(source_path)

            copied_path = group_dir / source_path.name
            shutil.copy2(source_path, copied_path)

            source_rel = source_path.relative_to(ROOT).as_posix()
            copied_rel = copied_path.relative_to(ROOT).as_posix()
            file_hash = sha256_file(source_path)

            row = {
                "seed": seed,
                "effective_seed": effective_seed,
                "category": category,
                "shot_index": shot_index,
                "k_shot": K_SHOT,
                "split": "train",
                "defect_type": "good",
                "label": 0,
                "file_name": source_path.name,
                "source_path": source_rel,
                "copied_path": copied_rel,
                "width": width,
                "height": height,
                "image_mode": mode,
                "sha256": file_hash,
            }

            group_rows.append(row)
            all_rows.append(row)

        if len(group_rows) != K_SHOT:
            raise RuntimeError(
                f"{category}, seed={seed}: expected {K_SHOT} references, "
                f"got {len(group_rows)}."
            )

        if len({r["sha256"] for r in group_rows}) != K_SHOT:
            raise RuntimeError(
                f"{category}, seed={seed}: duplicate reference image detected."
            )

        per_seed_csv = OUTPUT_ROOT / f"reference_manifest_seed_{seed}.csv"
        # Write each seed manifest after all five categories are processed below.
        summary_rows.append({
            "seed": seed,
            "category": category,
            "available_train_good": len(source_images),
            "selected_reference_images": len(group_rows),
            "reference_folder": group_dir.relative_to(ROOT).as_posix(),
            "status": "OK",
        })

        print(
            f"  seed={seed}: selected {len(group_rows)} images -> "
            f"{group_dir.relative_to(ROOT).as_posix()}"
        )


# ============================================================
# 5. Save manifests
# ============================================================

write_csv(OUTPUT_ROOT / "reference_manifest_all.csv", all_rows)
write_csv(OUTPUT_ROOT / "reference_sampling_summary.csv", summary_rows)

for seed in SEEDS:
    seed_rows = [row for row in all_rows if row["seed"] == seed]
    write_csv(
        OUTPUT_ROOT / f"reference_manifest_seed_{seed}.csv",
        seed_rows
    )

config = {
    "experiment": "WinCLIP 4-normal-shot reference preparation",
    "created_at": datetime.now().isoformat(timespec="seconds"),
    "dataset_root": DATA_ROOT.relative_to(ROOT).as_posix(),
    "categories": CATEGORIES,
    "seeds": SEEDS,
    "k_shot_per_category_per_seed": K_SHOT,
    "groups": len(CATEGORIES) * len(SEEDS),
    "images_per_group": K_SHOT,
    "total_manifest_rows": len(all_rows),
    "total_reference_selections_across_runs": len(all_rows),
    "sampling_source": "train/good only",
    "test_images_used_for_sampling": False,
    "ground_truth_used_for_sampling": False,
    "sampling_method": "Python random.Random.sample without replacement",
    "effective_seed_rule": "master_seed + category_index * 10000",
    "device_note": (
        "This preparation script performs file sampling only and does not run "
        "model inference. WinCLIP reference encoding and all subsequent model "
        "experiments must use Intel XPU; do not silently fall back to CPU."
    ),
}

with (OUTPUT_ROOT / "reference_config.json").open("w", encoding="utf-8") as f:
    json.dump(config, f, ensure_ascii=False, indent=2)


# ============================================================
# 6. Final validation and report
# ============================================================

expected_rows = len(CATEGORIES) * len(SEEDS) * K_SHOT
if len(all_rows) != expected_rows:
    raise RuntimeError(
        f"Manifest row count mismatch: expected {expected_rows}, got {len(all_rows)}"
    )

for seed in SEEDS:
    seed_rows = [r for r in all_rows if r["seed"] == seed]
    if len(seed_rows) != len(CATEGORIES) * K_SHOT:
        raise RuntimeError(
            f"Seed {seed}: expected {len(CATEGORIES) * K_SHOT} images, "
            f"got {len(seed_rows)}"
        )

print("\n" + "=" * 72)
print("07 COMPLETED")
print("=" * 72)
print(f"Reference groups : {len(CATEGORIES) * len(SEEDS)}")
print(f"Images per group : {K_SHOT}")
print(f"Images per seed  : {len(CATEGORIES) * K_SHOT}")
print(f"Manifest rows    : {len(all_rows)}")
print("\nGenerated files:")
print(OUTPUT_ROOT / "reference_manifest_all.csv")
print(OUTPUT_ROOT / "reference_sampling_summary.csv")
for seed in SEEDS:
    print(OUTPUT_ROOT / f"reference_manifest_seed_{seed}.csv")
print(OUTPUT_ROOT / "reference_config.json")
print(IMAGE_OUTPUT_ROOT)
print("\nNo test images or ground-truth masks were used.")
print("No model inference was performed in this step.")

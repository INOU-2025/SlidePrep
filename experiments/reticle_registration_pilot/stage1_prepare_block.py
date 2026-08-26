#!/usr/bin/env python
"""Stage 1: prepare the three registration arms for a chosen contiguous block.

Selects the block's raw tiles (by nominal grid row/col range, from Stage 0's
classification), then calls the existing, unmodified ``main.run_pipeline()``
three times, in-process:

  - ``control_a/``: ``--no-grid`` (format-matched control, no reticle removal)
  - ``control_b/``: ``--no-grid`` again, independently (Decision 6 —
    preparation-level determinism control, not just registration-level)
  - ``treatment/``: full pipeline (reticle removed)

Hard gate (Decision 5): after the treatment run, the masks it just generated
for this block must match, pixel-for-pixel, the masks Stage 0 read from the
whole-acquisition run for the same tiles. If they don't, grid detection is
not deterministic and the stratification (from Stage 0) and the treatment
(from this run) are not describing the same thing — this stops here rather
than silently propagating a broken pairing into Stage 2/3.

Usage:
    python stage1_prepare_block.py \\
        --raw-dir /path/to/raw_686_tiles \\
        --config config/production.json \\
        --stage0-json experiments/reticle_registration_pilot/data/stage0_classification.json \\
        --row-min 10 --row-max 14 --col-min 5 --col-max 9 \\
        --out-base experiments/reticle_registration_pilot/data/block
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import shutil
import sys

import cv2
import numpy as np

from common.repo_path import ensure_repo_root_on_path, chdir_to_repo_root
from common import json_utils

ensure_repo_root_on_path()


def find_raw_file_for_stem(raw_dir: str, stem: str) -> str | None:
    """The raw file matching a cleaned-tile's stem (same stem, whatever the raw extension is)."""
    matches = glob.glob(os.path.join(raw_dir, stem + ".*"))
    return matches[0] if matches else None


def select_block_tiles(stage0: dict, row_min: int, row_max: int, col_min: int, col_max: int) -> list[dict]:
    selected = [
        t for t in stage0["tiles"]
        if row_min <= t["nominal_row"] <= row_max and col_min <= t["nominal_col"] <= col_max
    ]
    return selected


def copy_block_raw_input(raw_dir: str, block_tiles: list[dict], dest_dir: str) -> list[str]:
    os.makedirs(dest_dir, exist_ok=True)
    stems = []
    for tile in block_tiles:
        for fname in tile["filenames_by_channel"].values():
            stem = os.path.splitext(fname)[0]
            raw_path = find_raw_file_for_stem(raw_dir, stem)
            if raw_path is None:
                raise SystemExit(f"No raw file found for stem '{stem}' in {raw_dir}")
            shutil.copy2(raw_path, os.path.join(dest_dir, os.path.basename(raw_path)))
            stems.append(stem)
    return stems


def compare_masks(dir_a: str, dir_b: str, stems: list[str]) -> list[dict]:
    """Pixel-exact comparison of inpaint_masks/<stem>.png between two directories.

    Returns a list of mismatch records (empty list = all match). A stem
    present as a mask in exactly one of the two directories counts as a
    mismatch too, not silently skipped.
    """
    mismatches = []
    for stem in stems:
        path_a = os.path.join(dir_a, f"{stem}.png")
        path_b = os.path.join(dir_b, f"{stem}.png")
        exists_a, exists_b = os.path.exists(path_a), os.path.exists(path_b)
        if exists_a != exists_b:
            mismatches.append({"stem": stem, "reason": "mask exists in one dir but not the other",
                                "exists_a": exists_a, "exists_b": exists_b})
            continue
        if not exists_a:
            continue  # neither has a mask for this tile — fine, nothing to compare
        mask_a = cv2.imread(path_a, cv2.IMREAD_GRAYSCALE)
        mask_b = cv2.imread(path_b, cv2.IMREAD_GRAYSCALE)
        if mask_a.shape != mask_b.shape or not np.array_equal(mask_a, mask_b):
            mismatches.append({"stem": stem, "reason": "pixel values differ",
                                "shape_a": mask_a.shape, "shape_b": mask_b.shape})
    return mismatches


def assert_stems_match(dirs: dict[str, str], stems: list[str]) -> None:
    """Every tile stem must have a matching processed file in each arm's output directory.

    Only checks the known per-tile stems — deliberately ignores whatever else
    a directory contains (stitched_slide.ome.tif, stitched_slide_inpaint_mask.tif,
    the inpaint_masks/ subdirectory), since those are stitching-level outputs,
    not per-tile ones, and legitimately differ between arms (e.g. only the
    treatment arm has an inpaint mask at all).
    """
    for label, d in dirs.items():
        for stem in stems:
            matches = glob.glob(os.path.join(d, stem + ".*"))
            if not matches:
                raise SystemExit(f"Tile stem '{stem}' missing from arm '{label}' ({d})")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--raw-dir", required=True, help="Directory of original raw acquisition tiles (whole acquisition).")
    parser.add_argument("--config", required=True, help="Path to the JSON config used for this acquisition.")
    parser.add_argument("--stage0-json", required=True, help="Stage 0's classification output.")
    parser.add_argument("--row-min", type=int, required=True)
    parser.add_argument("--row-max", type=int, required=True)
    parser.add_argument("--col-min", type=int, required=True)
    parser.add_argument("--col-max", type=int, required=True)
    parser.add_argument("--out-base", required=True, help="Base directory for control_a/control_b/treatment/raw_input.")
    args = parser.parse_args()

    args.raw_dir = os.path.abspath(args.raw_dir)
    args.config = os.path.abspath(args.config)
    args.stage0_json = os.path.abspath(args.stage0_json)
    args.out_base = os.path.abspath(args.out_base)
    chdir_to_repo_root()

    from main import run_pipeline  # after chdir — main.py's own module-level code assumes repo root

    with open(args.stage0_json) as f:
        stage0 = json.load(f)

    block_tiles = select_block_tiles(stage0, args.row_min, args.row_max, args.col_min, args.col_max)
    if not block_tiles:
        raise SystemExit(
            f"No tiles found in nominal row range [{args.row_min},{args.row_max}] "
            f"col range [{args.col_min},{args.col_max}] — check Stage 0's tile table."
        )
    print(f"Selected {len(block_tiles)} tiles for the block.")

    raw_input_dir = os.path.join(args.out_base, "raw_input")
    stems = copy_block_raw_input(args.raw_dir, block_tiles, raw_input_dir)
    print(f"Copied {len(stems)} raw files into {raw_input_dir}")

    control_a_dir = os.path.join(args.out_base, "control_a")
    control_b_dir = os.path.join(args.out_base, "control_b")
    treatment_dir = os.path.join(args.out_base, "treatment")

    print("Running control_a (--no-grid)...")
    ok_a = run_pipeline(args.config, no_grid=True, input_override=raw_input_dir, output_override=control_a_dir)
    print("Running control_b (--no-grid, independent)...")
    ok_b = run_pipeline(args.config, no_grid=True, input_override=raw_input_dir, output_override=control_b_dir)
    print("Running treatment (full pipeline)...")
    ok_t = run_pipeline(args.config, no_grid=False, input_override=raw_input_dir, output_override=treatment_dir)

    if not (ok_a and ok_b and ok_t):
        raise SystemExit(f"One or more pipeline runs failed: control_a={ok_a} control_b={ok_b} treatment={ok_t}")

    assert_stems_match({"control_a": control_a_dir, "control_b": control_b_dir, "treatment": treatment_dir}, stems)
    print("Filename stems match across all three arms.")

    # Hard gate (Decision 5): treatment's freshly-generated masks must match
    # the masks Stage 0 read from the whole-acquisition run, exactly.
    whole_acquisition_mask_dir = os.path.join(stage0["cleaned_dir"], "inpaint_masks")
    treatment_mask_dir = os.path.join(treatment_dir, "inpaint_masks")
    mismatches = compare_masks(whole_acquisition_mask_dir, treatment_mask_dir, stems)

    manifest = {
        "raw_dir": args.raw_dir,
        "config_path": args.config,
        "stage0_json": args.stage0_json,
        "row_range": [args.row_min, args.row_max],
        "col_range": [args.col_min, args.col_max],
        "num_tiles_in_block": len(block_tiles),
        "tile_stems": stems,
        "control_a_dir": control_a_dir,
        "control_b_dir": control_b_dir,
        "treatment_dir": treatment_dir,
        "mask_consistency_mismatches": mismatches,
        "mask_consistency_passed": len(mismatches) == 0,
    }
    manifest_path = os.path.join(args.out_base, "stage1_manifest.json")
    with open(manifest_path, "w") as f:
        json_utils.dump(manifest, f)
    print(f"Wrote {manifest_path}")

    if mismatches:
        print(f"\nMASK CONSISTENCY GATE FAILED: {len(mismatches)} tile(s) differ between the "
              "whole-acquisition masks Stage 0 used and the masks this treatment run just produced.")
        for m in mismatches[:20]:
            print(f"  - {m}")
        print("\nThis means grid detection is not deterministic on identical input. "
              "Resolve this before running Stage 2/3 — the stratification and the treatment "
              "arm currently describe two different detections.")
        sys.exit(1)

    print(f"\nMask consistency gate passed for all {len(stems)} tiles. Ready for Stage 2.")


if __name__ == "__main__":
    main()

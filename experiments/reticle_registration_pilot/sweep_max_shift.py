#!/usr/bin/env python
"""Diagnostic: sweep ASHLAR's max_shift over several values on a real tile block.

`stage2_capture_registration.py`'s hardcoded `max_shift=15` (microns) —
ashlar's own default, and the same value the production `ashlar` CLI call
uses implicitly — saturates for this acquisition: real stage/grid
calibration error pushes legitimate edges past that ceiling, so a
"discarded edge" count measured at 15 says more about the parameter than
about the reticle lines. This script sweeps `max_shift` over several values
on a real, contiguous tile block to choose it empirically, reporting —
separately for edges discarded because their shift exceeded
`max_shift_pixels`, edges discarded because their error exceeded
`max_error`, and edges kept — how each count moves as `max_shift` grows.

Reuses `run_registration`/`capture_run`/`load_stitching_config` directly
from `stage2_capture_registration.py` (same-directory sibling import) so the
per-edge `discard_reason` derivation is never duplicated. Runs on a block
cropped directly from `--cleaned-dir` (the output of one prior
whole-acquisition full-pipeline run) — it does NOT depend on
`stage1_prepare_block.py` or `main.run_pipeline()` at all; only `max_shift`
changes between sweep values, so the block's tiles are copied once and
registered five times.

Applies the same block-geometry correctness fix as `stage1_prepare_block.py`
and `stage2_capture_registration.py` (see `common/edge_geometry.py`'s module
docs): block width/height are always derived from the row/col range, never
passed by hand, the tile set is asserted to be a solid rectangle, and
ashlar's own tile_rc() ordering is verified against the block's 4 corners
before any registration runs.

Usage:
    python sweep_max_shift.py \\
        --stage0-json experiments/reticle_registration_pilot/data/stage0_classification.json \\
        --cleaned-dir /path/to/cleaned_686_tiles \\
        --config config/production.json \\
        --row-min 10 --row-max 14 --col-min 5 --col-max 9 \\
        --max-shift-values 15,25,30,40,60 \\
        --out experiments/reticle_registration_pilot/data/sweep_max_shift/report.json
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import shutil

from common.repo_path import ensure_repo_root_on_path, chdir_to_repo_root
from common.edge_geometry import (
    derive_block_dims, select_block_tiles, assert_block_is_solid_rectangle,
    with_block_dims, verify_block_corner_ordering, build_nominal_aligner, list_tiles,
)
from common import json_utils

ensure_repo_root_on_path()

from stage2_capture_registration import load_stitching_config, run_registration, capture_run  # noqa: E402


def find_cleaned_file_for_stem(cleaned_dir: str, stem: str) -> str | None:
    """The cleaned-dir file matching a tile's stem (same stem, whatever extension img_conversion wrote)."""
    matches = glob.glob(os.path.join(cleaned_dir, stem + ".*"))
    return matches[0] if matches else None


def copy_block_cleaned_input(cleaned_dir: str, block_tiles: list[dict], dest_dir: str) -> list[str]:
    """Mirrors stage1_prepare_block.py's copy_block_raw_input, sourcing from an
    already-cleaned directory instead of raw tiles — every channel file per
    block tile, verbatim (masks aren't consumed by registration, so not copied)."""
    os.makedirs(dest_dir, exist_ok=True)
    stems = []
    for tile in block_tiles:
        for fname in tile["filenames_by_channel"].values():
            stem = os.path.splitext(fname)[0]
            src_path = find_cleaned_file_for_stem(cleaned_dir, stem)
            if src_path is None:
                raise SystemExit(f"No cleaned file found for stem '{stem}' in {cleaned_dir}")
            shutil.copy2(src_path, os.path.join(dest_dir, os.path.basename(src_path)))
            stems.append(stem)
    return stems


def build_stem_to_local_index(block_aligner) -> dict[str, int]:
    mapping = {}
    for ti in list_tiles(block_aligner):
        for fname in ti.filenames_by_channel.values():
            mapping[os.path.splitext(fname)[0]] = ti.index
    return mapping


def build_local_edge_adjacency(stage0_edges: list[dict], stem_to_local: dict[str, int]) -> tuple[dict[str, str], int]:
    """local "i,j" -> adjacency, joined via filename stem from Stage 0's own
    edges (which already carry the correct adjacency, computed from the
    whole-acquisition aligner) — never recomputed from the block aligner's
    own (locally renumbered) tile_rc(), matching stage3_analyze.py's
    established stem-cross-reference pattern. Returns (mapping, num_unjoined).
    """
    mapping = {}
    unjoined = 0
    for e in stage0_edges:
        stem_i, stem_j = e.get("stem_i"), e.get("stem_j")
        if stem_i is None or stem_j is None or stem_i not in stem_to_local or stem_j not in stem_to_local:
            unjoined += 1
            continue
        li, lj = stem_to_local[stem_i], stem_to_local[stem_j]
        a, b = sorted((li, lj))
        mapping[f"{a},{b}"] = e["adjacency"]
    return mapping, unjoined


def summarize_group(edges: list[dict]) -> dict:
    kept = [e for e in edges if e["kept_by_threshold"]]
    return {
        "num_edges": len(edges),
        "kept": len(kept),
        "discarded_by_shift": sum(1 for e in edges if e["discard_reason"] in ("shift", "both")),
        "discarded_by_error": sum(1 for e in edges if e["discard_reason"] in ("error", "both")),
        "max_abs_kept_shift_px": (max(max(abs(s) for s in e["shift"]) for e in kept) if kept else None),
    }


def format_group(g: dict) -> str:
    m = g["max_abs_kept_shift_px"]
    m_str = f"{m:.2f}" if m is not None else "n/a"
    return (f"num_edges={g['num_edges']}  kept={g['kept']}  "
            f"discarded_by_shift={g['discarded_by_shift']}  discarded_by_error={g['discarded_by_error']}  "
            f"max_abs_kept_shift_px={m_str}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--stage0-json", required=True)
    parser.add_argument("--cleaned-dir", required=True,
                         help="Directory of already-processed tiles from the earlier whole-acquisition run.")
    parser.add_argument("--config", required=True)
    parser.add_argument("--row-min", type=int, required=True)
    parser.add_argument("--row-max", type=int, required=True)
    parser.add_argument("--col-min", type=int, required=True)
    parser.add_argument("--col-max", type=int, required=True)
    parser.add_argument("--max-shift-values", default="15,25,30,40,60",
                         help="Comma-separated max_shift values to sweep, in microns.")
    parser.add_argument("--work-dir", default="experiments/reticle_registration_pilot/data/sweep_max_shift/block_tiles",
                         help="Where to copy this block's cleaned tiles (reused across every swept value).")
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    args.stage0_json = os.path.abspath(args.stage0_json)
    args.cleaned_dir = os.path.abspath(args.cleaned_dir)
    args.config = os.path.abspath(args.config)
    args.work_dir = os.path.abspath(args.work_dir)
    args.out = os.path.abspath(args.out)
    chdir_to_repo_root()

    max_shift_values = [float(x) for x in args.max_shift_values.split(",")]

    with open(args.stage0_json) as f:
        stage0 = json.load(f)

    block_tiles = select_block_tiles(stage0["tiles"], args.row_min, args.row_max, args.col_min, args.col_max)
    if not block_tiles:
        raise SystemExit(
            f"No tiles found in nominal row range [{args.row_min},{args.row_max}] "
            f"col range [{args.col_min},{args.col_max}] — check Stage 0's tile table."
        )
    dims = derive_block_dims(args.row_min, args.row_max, args.col_min, args.col_max)
    assert_block_is_solid_rectangle(block_tiles, dims)
    print(f"Selected {len(block_tiles)} tiles for the block ({dims.width}x{dims.height}).")

    stems = copy_block_cleaned_input(args.cleaned_dir, block_tiles, args.work_dir)
    print(f"Copied {len(stems)} cleaned files into {args.work_dir}")

    stitching_config = with_block_dims(load_stitching_config(args.config, args.work_dir), dims)
    check_aligner = build_nominal_aligner(args.work_dir, stitching_config)
    verify_block_corner_ordering(check_aligner, dims, block_tiles)
    print("Block corner ordering check passed.")

    stem_to_local = build_stem_to_local_index(check_aligner)
    local_pair_to_adjacency, num_unjoined = build_local_edge_adjacency(stage0["edges"], stem_to_local)
    print(f"Joined {len(local_pair_to_adjacency)} edges to nominal adjacency "
          f"({num_unjoined} Stage 0 edges not in this block).")

    results = []
    for max_shift in max_shift_values:
        print(f"\nRunning max_shift={max_shift} microns...")
        aligner = run_registration(args.work_dir, stitching_config, max_shift=max_shift)
        run_data = capture_run(aligner)

        by_group = {"overall": [], "side_by_side": [], "stacked": []}
        for key, edge in run_data["edges"].items():
            by_group["overall"].append(edge)
            adjacency = local_pair_to_adjacency.get(key)
            if adjacency in ("side_by_side", "stacked"):
                by_group[adjacency].append(edge)

        result = {
            "max_shift_microns": max_shift,
            "max_shift_pixels": run_data["max_shift_pixels"],
            "run_max_error": run_data["max_error"],
            "overall": summarize_group(by_group["overall"]),
            "by_adjacency": {
                "side_by_side": summarize_group(by_group["side_by_side"]),
                "stacked": summarize_group(by_group["stacked"]),
            },
        }
        results.append(result)

        print(f"  max_shift_pixels={result['max_shift_pixels']:.2f}  run_max_error={result['run_max_error']:.4f}")
        print(f"  overall:      {format_group(result['overall'])}")
        print(f"  side_by_side: {format_group(result['by_adjacency']['side_by_side'])}")
        print(f"  stacked:      {format_group(result['by_adjacency']['stacked'])}")

    report = {
        "block": {
            "row_range": [args.row_min, args.row_max],
            "col_range": [args.col_min, args.col_max],
            "block_width": dims.width,
            "block_height": dims.height,
            "num_tiles": len(block_tiles),
        },
        "num_edges_unjoined": num_unjoined,
        "results": results,
    }

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w") as f:
        json_utils.dump(report, f)
    print(f"\nWrote {args.out}")


if __name__ == "__main__":
    main()

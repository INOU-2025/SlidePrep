#!/usr/bin/env python
"""Stage 0: screen the full acquisition's edges (no registration).

Classifies every geometrically-adjacent tile pair using nominal grid geometry
and the acquisition's *existing* per-tile inpaint masks (from one prior
full-pipeline run over the whole acquisition — this script does not run the
pipeline itself). Reports counts per category (see
``common.edge_classification.CATEGORIES``) to support choosing a contiguous
block with both line and no-line groups well represented, and verifies the
manuscript's "overlap holds at most one line, never an intersection"
assumption by flagging any edge classified as ``both_present_separate``,
``both_present_merged``, or ``ambiguous_multi`` — the categories that mean
more than one line is present in that overlap, whether touching or not.

Also reports the raw acquisition tiles' actual file format/extension — the
verification step for the JPEG-vs-TIFF confound (plan Decision 1): if the
raw tiles are already lossless, that confound doesn't apply, but this must be
checked, not assumed.

Usage:
    python stage0_screen_acquisition.py \\
        --raw-dir /path/to/raw_686_tiles \\
        --cleaned-dir /path/to/cleaned_686_tiles \\
        --config config/production.json \\
        --out experiments/reticle_registration_pilot/data/stage0_classification.json
"""

from __future__ import annotations

import argparse
import json
import os
from collections import Counter, defaultdict
from glob import glob

import cv2
import numpy as np

from common.repo_path import ensure_repo_root_on_path, chdir_to_repo_root
from common.edge_geometry import build_nominal_aligner, list_tiles, nominal_edges, overlap_rect_local, find_grid_cleaned_mask
from common.edge_classification import classify_overlap, find_components
from common import json_utils

ensure_repo_root_on_path()

from src.core.app_config_manager import AppConfigManager  # noqa: E402


def load_stitching_config(config_path: str, existing_dir_for_general_paths: str):
    """Load only the StitchingConfig section, decoupled from general.input_path/output_path.

    AppConfigManager validates general.input_path/output_path exist on disk;
    this pilot only ever needs stitching_config (pattern/overlap/width/height/
    layout/direction/pixel_size/align_channel), so those paths are overridden
    to a directory that's guaranteed to exist rather than requiring the
    acquisition's own config to be run from a specific CWD.
    """
    with open(config_path) as f:
        config_data = json.load(f)
    config_data.setdefault("general", {})
    config_data["general"]["input_path"] = existing_dir_for_general_paths
    config_data["general"]["output_path"] = existing_dir_for_general_paths
    return AppConfigManager.from_dict(config_data).stitching_config


def check_raw_format(raw_dir: str) -> dict:
    """Report the file extensions actually present in the raw tile directory."""
    exts = Counter()
    for path in glob(os.path.join(raw_dir, "*")):
        if os.path.isfile(path):
            exts[os.path.splitext(path)[1].lower()] += 1
    lossy = {".jpg", ".jpeg"}
    return {
        "extension_counts": dict(exts),
        "any_lossy_compressed": any(ext in lossy for ext in exts),
    }


def measure_pitch_px(tiles, aligner, get_mask, family: str, min_lines_for_estimate: int = 3):
    """Measure the reticle's real spacing for one line family, from full tile masks.

    Not derived from config or declared metadata — measured directly from
    the detected line positions, using the same reliability gate as
    ``classify_overlap`` (via ``find_components``).

    An 'H' line's position that matters is its Y (row) coordinate — it's
    grouped by nominal grid row, because the grid pitch exceeds a tile's own
    height (verified: pitch > max(tile_height, tile_width) whenever every
    tile shows at most one line per orientation — see the duplicate-family
    check), so every tile in the same row sees the same physical line. 'V'
    is the mirror image, grouped by nominal grid column. One representative
    global position per row/column (median across that row/column's tiles),
    then the median of consecutive differences between those — a simple,
    not exhaustive, period estimator; adequate for a pilot sanity check, not
    a precision metrology tool.

    Returns:
        (measured_pitch_px, num_distinct_lines_used) — pitch is ``None`` if
        fewer than ``min_lines_for_estimate`` distinct lines were found.
    """
    groups: dict[int, list[float]] = defaultdict(list)
    for t in tiles:
        found = get_mask(t.index)
        if found is None:
            continue
        mask = found[1]
        binary = (mask > 0).astype(np.uint8)
        pos = aligner.metadata.tile_position(t.index)  # (row, col) nominal top-left, float
        for c in find_components(binary):
            if c.family != family:
                continue
            if family == "H":
                global_pos = pos[0] + c.centroid_row
                key = t.nominal_row
            else:
                global_pos = pos[1] + c.centroid_col
                key = t.nominal_col
            groups[key].append(global_pos)

    representative = sorted(float(np.median(v)) for v in groups.values() if v)
    if len(representative) < min_lines_for_estimate:
        return None, len(representative)

    diffs = np.diff(representative)
    diffs = diffs[diffs > 1.0]  # defensive: drop near-zero noise, shouldn't occur after grouping
    if len(diffs) == 0:
        return None, len(representative)
    return float(np.median(diffs)), len(representative)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--raw-dir", required=True, help="Directory of original raw acquisition tiles.")
    parser.add_argument("--cleaned-dir", required=True, help="Directory of already-processed tiles + inpaint_masks/ from one prior full-pipeline run.")
    parser.add_argument("--config", required=True, help="Path to the JSON config used for that acquisition.")
    parser.add_argument("--out", required=True, help="Output classification JSON path.")
    parser.add_argument("--reticle-pitch-um", type=float, default=None,
                         help="Optional: the chamber's known real-world line spacing, in "
                              "micrometers (e.g. 1000 for a 1mm grid), from external metadata/"
                              "specs. If given, converted to pixels via the config's pixel_size "
                              "and compared against the pitch measured from the masks — a "
                              "mismatch means something needs checking before trusting anything "
                              "downstream. Purely a reporting/validation aid; not required.")
    args = parser.parse_args()

    # Resolve CLI paths against the original CWD before chdir_to_repo_root()
    # changes it — config files elsewhere resolve their own relative paths
    # (classifier.model_path, etc.) against repo root, matching production.
    args.raw_dir = os.path.abspath(args.raw_dir)
    args.cleaned_dir = os.path.abspath(args.cleaned_dir)
    args.config = os.path.abspath(args.config)
    args.out = os.path.abspath(args.out)
    chdir_to_repo_root()

    stitching_config = load_stitching_config(args.config, args.cleaned_dir)

    format_report = check_raw_format(args.raw_dir)

    mask_dir = os.path.join(args.cleaned_dir, "inpaint_masks")
    if not os.path.isdir(mask_dir):
        raise SystemExit(
            f"No inpaint_masks/ found at {mask_dir} — the cleaned-dir must come from a prior "
            "full-pipeline (non --no-grid) run before Stage 0 can classify anything."
        )

    aligner = build_nominal_aligner(args.cleaned_dir, stitching_config)
    tiles = list_tiles(aligner)
    tiles_by_index = {t.index: t for t in tiles}

    mask_cache: dict[int, tuple[str, "cv2.typing.MatLike"] | None] = {}

    def get_mask(tile_index: int):
        if tile_index not in mask_cache:
            tile = tiles_by_index[tile_index]
            found = find_grid_cleaned_mask(tile, mask_dir)
            if found is None:
                mask_cache[tile_index] = None
            else:
                stem, mask_path = found
                mask_cache[tile_index] = (stem, cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE))
        return mask_cache[tile_index]

    edges = nominal_edges(aligner)
    edge_records = []
    counts = Counter()
    # Categories meaning "more than one line present in this overlap" —
    # exactly what the manuscript's "at most one line, never an
    # intersection" assumption needs to be checked against.
    # unclear_single_line is excluded: that's one line at the wrong angle,
    # not more than one.
    MULTI_LINE_CATEGORIES = {"both_present_separate", "both_present_merged", "ambiguous_multi"}
    multi_line_edges = []
    duplicate_family_edges = []
    unclear_edges = []

    for i, j in edges:
        rect = overlap_rect_local(aligner, i, j)
        if rect is None:
            continue
        local_i, local_j = rect

        mi = get_mask(i)
        mj = get_mask(j)
        mask_i = mi[1] if mi is not None else None
        mask_j = mj[1] if mj is not None else None

        result = classify_overlap(mask_i, local_i, mask_j, local_j)
        counts[result.category] += 1
        # Validation signal (not a category): does the SAME family (H or V)
        # appear in more than one component? The chamber's grid pitch implies
        # each tile shows at most one line per orientation, so this shouldn't
        # happen — if it does, it's either a real anomaly (e.g. a second,
        # closer-spaced line near a sub-grid marking) or the classifier
        # fragmenting one real line into disconnected pieces (an inpainting
        # gap, JPEG noise) that happened to both still fit the same family.
        # Distinct from `category`, which only tracks the deduplicated set.
        family_counts = Counter(f for f in result.component_families if f in ("H", "V"))
        has_duplicate_family = any(c > 1 for c in family_counts.values())
        row_i, row_j = tiles_by_index[i].nominal_row, tiles_by_index[j].nominal_row
        # side_by_side: tiles differ in column, same row — the shared strip
        # is narrow (X-overlap) but spans the tile's full height, so it
        # catches a near-horizontal line almost whenever one is present, and
        # a near-vertical line only rarely (roughly overlap_width / pitch).
        # stacked: the reverse (wide strip, full width, catches near-vertical
        # lines almost always). Empirically confirmed against real data —
        # see the plan/session notes; this is not a code assumption, just a
        # label for the report below.
        adjacency = "side_by_side" if row_i == row_j else "stacked"
        record = {
            "tile_i": i,
            "tile_j": j,
            # Grid-cleaned-channel stems — the stable cross-reference key
            # into Stage 2's captures, whose local tile-index numbering is
            # scoped to just the chosen block and shares no relationship
            # with these whole-acquisition global indices. None if this tile
            # was never grid-cleaned (no mask at all).
            "stem_i": mi[0] if mi is not None else None,
            "stem_j": mj[0] if mj is not None else None,
            "nominal_row_i": row_i,
            "nominal_col_i": tiles_by_index[i].nominal_col,
            "nominal_row_j": row_j,
            "nominal_col_j": tiles_by_index[j].nominal_col,
            "adjacency": adjacency,
            "category": result.category,
            "component_angles": result.component_angles,
            "component_families": result.component_families,
            "has_duplicate_family": has_duplicate_family,
        }
        edge_records.append(record)
        if result.category in MULTI_LINE_CATEGORIES:
            multi_line_edges.append(record)
        if has_duplicate_family:
            duplicate_family_edges.append(record)
        if result.category == "unclear_single_line":
            unclear_edges.append(record)

    crosstab = Counter((r["adjacency"], r["category"]) for r in edge_records)
    adjacency_category_crosstab = {
        adj: {cat: crosstab[(adj, cat)] for cat in sorted({c for _, c in crosstab})}
        for adj in ("side_by_side", "stacked")
    }

    # Geometric magnitudes — these are the numbers that end up in the
    # manuscript, so report them directly rather than leaving them to be
    # recomputed by hand from config/metadata each time.
    tile_h_px, tile_w_px = (float(x) for x in aligner.metadata.tile_size(0))
    overlap_width_px_x = stitching_config.overlap * tile_w_px  # side_by_side strip width
    overlap_width_px_y = stitching_config.overlap * tile_h_px  # stacked strip height
    pitch_h_px, n_h_lines = measure_pitch_px(tiles, aligner, get_mask, "H")
    pitch_v_px, n_v_lines = measure_pitch_px(tiles, aligner, get_mask, "V")
    expected_pitch_px = (
        args.reticle_pitch_um / stitching_config.pixel_size if args.reticle_pitch_um is not None else None
    )
    geometry_report = {
        "tile_size_px": {"height": tile_h_px, "width": tile_w_px},
        "pixel_size_um": stitching_config.pixel_size,
        "overlap_fraction_config": stitching_config.overlap,
        "overlap_width_px_x_side_by_side": overlap_width_px_x,
        "overlap_width_px_y_stacked": overlap_width_px_y,
        # Measured directly from detected line positions in full tile masks
        # (not from declared/config metadata) — see measure_pitch_px().
        "measured_pitch_h_px": pitch_h_px,
        "measured_pitch_h_num_lines": n_h_lines,
        "measured_pitch_v_px": pitch_v_px,
        "measured_pitch_v_num_lines": n_v_lines,
        "expected_pitch_px_from_reticle_pitch_um": expected_pitch_px,
        # How many overlap-widths fit in one pitch — the inverse of the
        # "rare crossing" rate for the family/adjacency pairing where that
        # family is NOT the dominant one (matches the crosstab's off-diagonal
        # cells: V-in-side_by_side, H-in-stacked).
        "pitch_v_over_overlap_x": (pitch_v_px / overlap_width_px_x) if pitch_v_px else None,
        "pitch_h_over_overlap_y": (pitch_h_px / overlap_width_px_y) if pitch_h_px else None,
    }

    unclear_angles = [a for r in unclear_edges for a in r["component_angles"]]

    tile_records = [
        {
            "index": t.index,
            "nominal_row": t.nominal_row,
            "nominal_col": t.nominal_col,
            "filenames_by_channel": t.filenames_by_channel,
        }
        for t in tiles
    ]

    output = {
        "cleaned_dir": os.path.abspath(args.cleaned_dir),
        "raw_dir": os.path.abspath(args.raw_dir),
        "config_path": os.path.abspath(args.config),
        "raw_format_report": format_report,
        "num_tiles": len(tiles),
        "num_edges": len(edges),
        "category_counts": dict(counts),
        "num_multi_line_edges": len(multi_line_edges),
        "num_duplicate_family_edges": len(duplicate_family_edges),
        "num_unclear_single_line_edges": len(unclear_edges),
        "adjacency_category_crosstab": adjacency_category_crosstab,
        "geometry": geometry_report,
        "tiles": tile_records,
        "edges": edge_records,
    }

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w") as f:
        json_utils.dump(output, f)

    print(f"Tiles: {len(tiles)}  Edges: {len(edges)}")
    print(f"Category counts: {dict(counts)}")
    print(f"Multi-line edges found: {len(multi_line_edges)}"
          + (" — manuscript's 'at most one line' assumption may not hold; inspect these." if multi_line_edges else " — consistent with the manuscript's assumption."))
    print(f"Duplicate-same-family edges found: {len(duplicate_family_edges)}"
          + (" — same orientation appearing twice in one overlap; either a real anomaly or the classifier fragmenting one line — inspect these." if duplicate_family_edges else " — consistent with at most one line per orientation per tile."))
    print(f"Unclear_single_line edges found: {len(unclear_edges)}"
          + (f" — angles: min={min(unclear_angles):.1f} max={max(unclear_angles):.1f} "
             f"mean={sum(unclear_angles)/len(unclear_angles):.1f}. If this count is large, "
             "either the angle tolerance around 1.7/-88.3 is miscalibrated, or the lines are "
             "genuinely more tilted than declared — that would be a real finding about this data."
             if unclear_edges else " — none; angle tolerance looks consistent with the data."))
    print(f"\nGeometry (from config + measured directly from mask line positions):")
    print(f"  Tile size: {geometry_report['tile_size_px']['height']:.0f} x {geometry_report['tile_size_px']['width']:.0f} px"
          f"  pixel_size={geometry_report['pixel_size_um']} um/px  overlap_fraction(config)={geometry_report['overlap_fraction_config']}")
    print(f"  Overlap width: X (side_by_side strip) = {overlap_width_px_x:.1f} px, "
          f"Y (stacked strip) = {overlap_width_px_y:.1f} px")
    if pitch_h_px is not None:
        print(f"  Measured pitch, H family (Y-spacing): {pitch_h_px:.1f} px, from {n_h_lines} distinct lines "
              f"— pitch/overlap_y = {geometry_report['pitch_h_over_overlap_y']:.1f}x")
    else:
        print(f"  Measured pitch, H family: could not estimate (only {n_h_lines} distinct lines found, need >= 3)")
    if pitch_v_px is not None:
        print(f"  Measured pitch, V family (X-spacing): {pitch_v_px:.1f} px, from {n_v_lines} distinct lines "
              f"— pitch/overlap_x = {geometry_report['pitch_v_over_overlap_x']:.1f}x")
    else:
        print(f"  Measured pitch, V family: could not estimate (only {n_v_lines} distinct lines found, need >= 3)")
    if expected_pitch_px is not None:
        for label, measured in (("H", pitch_h_px), ("V", pitch_v_px)):
            if measured is None:
                continue
            rel_diff = abs(measured - expected_pitch_px) / expected_pitch_px
            flag = "OK" if rel_diff < 0.05 else "MISMATCH — check before proceeding"
            print(f"  {label} vs expected {expected_pitch_px:.1f} px (from --reticle-pitch-um): "
                  f"{rel_diff:.1%} difference [{flag}]")
    print("\nAdjacency x category crosstab (side_by_side = tall/narrow strip, "
          "expected to catch near-horizontal lines almost always and near-vertical rarely; "
          "stacked = wide/short strip, the reverse):")
    for adj in ("side_by_side", "stacked"):
        row = adjacency_category_crosstab[adj]
        total = sum(row.values())
        formatted = ", ".join(f"{cat}={n} ({n/total:.1%})" for cat, n in row.items() if n)
        print(f"  {adj} (n={total}): {formatted}")
    print(f"\nRaw tile format: {format_report}")
    if format_report["any_lossy_compressed"]:
        print("WARNING: raw tiles include lossy-compressed formats (JPEG) — "
              "the --no-grid control arm (Decision 1) is required, not optional.")
    else:
        print("Raw tiles are not lossy-compressed — the JPEG/TIFF confound doesn't apply here, "
              "though the --no-grid control arm design is still used as planned.")
    print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()

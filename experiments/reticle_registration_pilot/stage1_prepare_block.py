#!/usr/bin/env python
"""Stage 1: prepare the three registration arms for a chosen block.

Two modes:

  - Cropped block (default): selects a contiguous row/col range from Stage 0's
    classification, copies just those raw tiles into a working directory.
  - ``--whole-acquisition``: no cropping — the block is the acquisition's own
    full grid (``stitching.width``/``height`` from ``--config``), tile set is
    every tile in ``--stage0-json``. Removes block-selection entirely and the
    small-sample problem a crop introduces.

In either mode, prepares:

  - ``control_a/``: ``--no-grid`` (format-matched control, no reticle removal)
  - ``control_b/``: ``--no-grid`` again, independently (Decision 6 —
    preparation-level determinism control, not just registration-level)
  - ``treatment/``: full pipeline (reticle removed) — or, with
    ``--reuse-treatment-dir``, an existing processed directory (e.g. Stage 0's
    own ``cleaned_dir``) used directly instead of regenerating it.

Hard gate (Decision 5): the treatment arm's masks must match, pixel-for-pixel,
the masks Stage 0 read from the whole-acquisition run for the same tiles. This
always runs, even with ``--reuse-treatment-dir`` pointed at Stage 0's own
``cleaned_dir`` — comparing a directory to itself trivially passes, which is
the explicit, verified assertion that the masks really are the same files
Stage 0 read, not an assumption that goes unchecked. If it fails, grid
detection isn't deterministic and the stratification (Stage 0) and the
treatment arm (this run) are not describing the same thing — this stops here
rather than silently propagating a broken pairing into Stage 2/3.

``control_a``/``control_b`` are generated via ``run_no_grid_arm()`` below
rather than ``main.run_pipeline(no_grid=True, ...)`` directly: that function
unconditionally calls ``PipelineService.stitch()`` at the end, which reliably
fails in this environment (a ``tifffile``/``ashlar`` OME-TIFF-writer version
incompatibility, confirmed independently via the raw ``ashlar`` CLI, unrelated
to anything in this pilot) even though every per-tile write already succeeded
before that failure. Nothing in this pilot consumes the stitched file — Stage
2 builds its own ``EdgeAligner`` directly — so skipping that call is safe, and
since ``src/`` cannot be modified to fix it there, this stays local to this
script. Treatment regeneration (when not reusing) still calls
``main.run_pipeline(no_grid=False, ...)`` as before — see ``run_no_grid_arm``'s
docstring for why that asymmetry is deliberate, not an oversight.

Usage (cropped block):
    python stage1_prepare_block.py \\
        --raw-dir /path/to/raw_686_tiles \\
        --config config/production.json \\
        --stage0-json experiments/reticle_registration_pilot/data/stage0_classification.json \\
        --row-min 10 --row-max 14 --col-min 5 --col-max 9 \\
        --out-base experiments/reticle_registration_pilot/data/block

Usage (whole acquisition, reusing an existing cleaned directory for treatment):
    python stage1_prepare_block.py \\
        --raw-dir /path/to/raw_686_tiles \\
        --config config/production.json \\
        --stage0-json experiments/reticle_registration_pilot/data/stage0_classification.json \\
        --whole-acquisition \\
        --reuse-treatment-dir /path/to/cleaned_686_tiles \\
        --out-base experiments/reticle_registration_pilot/data/whole_acquisition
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
from common.edge_geometry import (
    derive_block_dims, select_block_tiles, assert_block_is_solid_rectangle,
    verify_block_corner_ordering, build_nominal_aligner,
)

ensure_repo_root_on_path()

from src.core.app_config_manager import AppConfigManager  # noqa: E402
from src.core.pipeline_service import PipelineService, build_passthrough_pipeline  # noqa: E402
from src.utils import get_supported_image_patterns, get_extension_for_format  # noqa: E402


def find_raw_file_for_stem(raw_dir: str, stem: str) -> str | None:
    """The raw file matching a cleaned-tile's stem (same stem, whatever the raw extension is)."""
    matches = glob.glob(os.path.join(raw_dir, stem + ".*"))
    return matches[0] if matches else None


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


def run_no_grid_arm(config_path: str, input_dir: str, output_dir: str) -> int:
    """Runs the passthrough (``--no-grid``) pipeline over every image in
    ``input_dir``, writing converted tiles + ``write_tile_mask()`` sidecars
    into ``output_dir`` — WITHOUT calling ``PipelineService.stitch()``, which
    reliably fails in this environment on any tile set (confirmed via the raw
    ``ashlar`` CLI, independent of Python) with an unrelated ``tifffile``/
    ``ashlar`` OME-TIFF-writer version incompatibility. No script in this
    pilot consumes the stitched file, so skipping it is safe.

    Mirrors ``main.run_pipeline()``'s per-tile loop for the ``no_grid=True``
    case only: in ``main.py``, ``run_via_pipeline = no_grid or image_path in
    matching_images`` is unconditionally ``True`` whenever ``no_grid=True``,
    so the suffix-filter carry-through ``else`` branch is dead code for this
    call shape and is deliberately not replicated here. That's *not* true in
    general for ``no_grid=False`` (it depends on ``suffix_filter`` and how
    many channels are actually present), so this helper is intentionally only
    used for the two ``--no-grid`` arms — treatment regeneration still goes
    through the real, unmodified ``main.run_pipeline(no_grid=False, ...)``.

    Returns the number of successfully processed images.
    """
    service = PipelineService(config_path, pipeline_factory=build_passthrough_pipeline)
    logger = service.logger
    output_suffix = service.config.general_config.output_suffix

    os.makedirs(output_dir, exist_ok=True)
    images = []
    for ext in get_supported_image_patterns():
        images.extend(glob.glob(os.path.join(input_dir, ext)))
        images.extend(glob.glob(os.path.join(input_dir, ext.upper())))
    if not images:
        raise SystemExit(f"No images found in {input_dir}")

    successful = 0
    for image_path in images:
        fname = os.path.basename(image_path)
        gray = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
        if gray is None:
            logger.error(f"Could not read {fname}")
            continue
        result = service.run(gray, image_path=image_path)
        output_image = result.image
        if output_image.ndim == 3:
            output_image = cv2.cvtColor(output_image, cv2.COLOR_RGB2GRAY)
        name, ext = os.path.splitext(fname)
        if result.metadata and "format" in result.metadata:
            ext = get_extension_for_format(result.metadata["format"])
        out_path = os.path.join(output_dir, f"{name}{output_suffix}{ext}")
        if not cv2.imwrite(out_path, output_image):
            logger.error(f"Failed to save result for {fname}")
            continue
        service.write_tile_mask(out_path)
        successful += 1

    logger.info(f"run_no_grid_arm: {successful}/{len(images)} images processed successfully")
    return successful


def assert_no_extra_tiles(dir_path: str, expected_stems: list[str], label: str) -> None:
    """The opposite failure mode from a cropped block's missing-tile check:
    when a directory is used as-is (no copy — whole-acquisition mode), nothing
    stops it from containing MORE files than Stage 0's tile table covers (e.g.
    ``--raw-dir`` doesn't actually match the acquisition ``--stage0-json`` was
    built from). Extra tiles would silently corrupt Stage 2's later
    ``FileSeriesReader``-based nominal geometry the same way missing ones do —
    just in the opposite direction — and ``assert_stems_match`` only checks
    presence, not absence of extras, so it wouldn't catch this."""
    expected = set(expected_stems)
    unexplained = [
        os.path.basename(p) for p in glob.glob(os.path.join(dir_path, "*"))
        if os.path.isfile(p) and not any(os.path.basename(p).startswith(s + ".") for s in expected)
    ]
    if unexplained:
        raise SystemExit(
            f"{label}: {dir_path} has {len(unexplained)} file(s) not matching any expected tile stem "
            f"(e.g. {unexplained[:5]}) — --raw-dir likely doesn't exactly match the acquisition "
            "--stage0-json was built from."
        )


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
    parser.add_argument("--row-min", type=int, default=None)
    parser.add_argument("--row-max", type=int, default=None)
    parser.add_argument("--col-min", type=int, default=None)
    parser.add_argument("--col-max", type=int, default=None)
    parser.add_argument("--whole-acquisition", action="store_true",
                         help="Use the full acquisition (config's own stitching.width/height) as the "
                              "block — no cropping. Mutually exclusive with --row-min/--row-max/--col-min/--col-max.")
    parser.add_argument("--reuse-treatment-dir", default=None,
                         help="Existing processed-tiles directory (with its own inpaint_masks/) to use "
                              "as the treatment arm directly, instead of regenerating it — e.g. Stage 0's "
                              "own cleaned_dir.")
    parser.add_argument("--out-base", required=True, help="Base directory for control_a/control_b/treatment/raw_input.")
    args = parser.parse_args()

    row_col_vals = (args.row_min, args.row_max, args.col_min, args.col_max)
    if args.whole_acquisition and any(v is not None for v in row_col_vals):
        parser.error("--whole-acquisition cannot be combined with --row-min/--row-max/--col-min/--col-max.")
    if not args.whole_acquisition and not all(v is not None for v in row_col_vals):
        parser.error("--row-min/--row-max/--col-min/--col-max are all required unless --whole-acquisition is set.")

    args.raw_dir = os.path.abspath(args.raw_dir)
    args.config = os.path.abspath(args.config)
    args.stage0_json = os.path.abspath(args.stage0_json)
    args.out_base = os.path.abspath(args.out_base)
    if args.reuse_treatment_dir:
        args.reuse_treatment_dir = os.path.abspath(args.reuse_treatment_dir)
        if not os.path.isdir(args.reuse_treatment_dir):
            raise SystemExit(f"--reuse-treatment-dir does not exist or is not a directory: {args.reuse_treatment_dir}")
    chdir_to_repo_root()

    from main import run_pipeline  # after chdir — main.py's own module-level code assumes repo root

    with open(args.stage0_json) as f:
        stage0 = json.load(f)

    # Loaded once, here — reused both for whole-acquisition dims (below) and
    # later for the block-scoped config write, instead of reading it twice.
    with open(args.config) as f:
        config_data = json.load(f)

    if args.whole_acquisition:
        stitching_cfg = config_data.get("stitching", {})
        if "width" not in stitching_cfg or "height" not in stitching_cfg:
            raise SystemExit(f"--whole-acquisition requires 'stitching.width' and 'stitching.height' in {args.config}")
        row_min, row_max = 0, stitching_cfg["height"] - 1
        col_min, col_max = 0, stitching_cfg["width"] - 1
    else:
        row_min, row_max, col_min, col_max = args.row_min, args.row_max, args.col_min, args.col_max

    block_tiles = select_block_tiles(stage0["tiles"], row_min, row_max, col_min, col_max)
    if not block_tiles:
        raise SystemExit(
            f"No tiles found in nominal row range [{row_min},{row_max}] "
            f"col range [{col_min},{col_max}] — check Stage 0's tile table."
        )
    print(f"Selected {len(block_tiles)} tiles for the block.")

    os.makedirs(args.out_base, exist_ok=True)

    # Block-geometry correctness (see common/edge_geometry.py's module docs):
    # width/height must be derived from the block's own row/col range and
    # the tile set verified solid BEFORE any expensive work runs, or ashlar's
    # tile_rc() silently scrambles relative nominal geometry for this subset.
    # In whole-acquisition mode this trivially passes (dims == config's own
    # width/height) — still run, as a real, cheap check that Stage 0's tile
    # table actually covers exactly width*height tiles.
    dims = derive_block_dims(row_min, row_max, col_min, col_max)
    assert_block_is_solid_rectangle(block_tiles, dims)

    # Whole-acquisition mode: the block IS the whole acquisition, so --raw-dir
    # already holds exactly what's needed — copying ~686 files would be pure
    # overhead with none of the isolation benefit a cropped block's copy
    # exists for (keeping FileSeriesReader/tile_rc() from seeing tiles outside
    # the block). Cropped mode keeps the copy as before.
    if args.whole_acquisition:
        control_source_dir = args.raw_dir
        stems = [
            os.path.splitext(fname)[0]
            for tile in block_tiles for fname in tile["filenames_by_channel"].values()
        ]
        print(f"Whole-acquisition mode: using {args.raw_dir} directly (no raw copy); "
              f"{len(stems)} tile files expected.")
    else:
        raw_input_dir = os.path.join(args.out_base, "raw_input")
        stems = copy_block_raw_input(args.raw_dir, block_tiles, raw_input_dir)
        control_source_dir = raw_input_dir
        print(f"Copied {len(stems)} raw files into {raw_input_dir}")

    # main.run_pipeline(config_path: str, ...) only accepts a config PATH —
    # there's no config= passthrough at that layer — so fixing the width/
    # height used by its own (unconditional) stitching subprocess call means
    # writing a patched config with the block's derived dims and passing
    # THAT path instead. Kept as a real artifact (not a deleted tempfile),
    # matching this pilot's habit of writing everything to inspectable
    # output dirs. Only stitching.width/height are touched.
    config_data.setdefault("stitching", {})
    config_data["stitching"]["width"] = dims.width
    config_data["stitching"]["height"] = dims.height
    block_config_path = os.path.join(args.out_base, "block_scoped_config.json")
    with open(block_config_path, "w") as f:
        json_utils.dump(config_data, f)
    print(f"Wrote block-scoped config (width={dims.width}, height={dims.height}) to {block_config_path}")

    control_a_dir = os.path.join(args.out_base, "control_a")
    control_b_dir = os.path.join(args.out_base, "control_b")

    print("Running control_a (--no-grid)...")
    n_a = run_no_grid_arm(block_config_path, control_source_dir, control_a_dir)
    if n_a == 0:
        raise SystemExit("control_a processed zero images")
    if args.whole_acquisition:
        assert_no_extra_tiles(control_a_dir, stems, "control_a")

    # Corner-ordering check, in-memory only (general paths overridden just
    # for this check, never written to disk) — confirms ashlar's own
    # tile_rc(), using the patched width/height, actually orders this
    # block's tiles the way its true global nominal geometry says it should.
    # Must run against control_a_dir, NOT control_source_dir (raw tiles):
    # stitching.pattern is written for the CONVERTED format's extension
    # (e.g. .tif), which raw tiles (e.g. .jpg) don't match at all — ashlar's
    # FileSeriesReader can't even enumerate them. control_a_dir is the
    # earliest point in the flow where a pattern-matching directory exists.
    check_config_data = {
        **config_data,
        "general": {**config_data.get("general", {}), "input_path": control_a_dir, "output_path": control_a_dir},
    }
    stitching_config_for_check = AppConfigManager.from_dict(check_config_data).stitching_config
    check_aligner = build_nominal_aligner(control_a_dir, stitching_config_for_check)
    verify_block_corner_ordering(check_aligner, dims, block_tiles)
    print("Block corner ordering check passed.")

    print("Running control_b (--no-grid, independent)...")
    n_b = run_no_grid_arm(block_config_path, control_source_dir, control_b_dir)
    if n_b == 0:
        raise SystemExit("control_b processed zero images")
    if args.whole_acquisition:
        assert_no_extra_tiles(control_b_dir, stems, "control_b")

    if args.reuse_treatment_dir:
        treatment_dir = args.reuse_treatment_dir
        print(f"Reusing existing treatment dir: {treatment_dir} (not regenerating)")
    else:
        treatment_dir = os.path.join(args.out_base, "treatment")
        print("Running treatment (full pipeline)...")
        ok_t = run_pipeline(block_config_path, no_grid=False, input_override=control_source_dir, output_override=treatment_dir)
        if not ok_t:
            raise SystemExit(f"Treatment pipeline run failed for {treatment_dir}")
        if args.whole_acquisition:
            assert_no_extra_tiles(treatment_dir, stems, "treatment")

    assert_stems_match({"control_a": control_a_dir, "control_b": control_b_dir, "treatment": treatment_dir}, stems)
    print("Filename stems match across all three arms.")

    # Hard gate (Decision 5): treatment's masks must match the masks Stage 0
    # read from the whole-acquisition run, exactly. With --reuse-treatment-dir
    # pointed at stage0["cleaned_dir"], these two paths are the SAME physical
    # directory — this trivially (and correctly) passes, comparing it to
    # itself, rather than being skipped: that trivial pass IS the explicit
    # assertion that the masks really are the same files Stage 0 read.
    whole_acquisition_mask_dir = os.path.join(stage0["cleaned_dir"], "inpaint_masks")
    treatment_mask_dir = os.path.join(treatment_dir, "inpaint_masks")
    mismatches = compare_masks(whole_acquisition_mask_dir, treatment_mask_dir, stems)

    manifest = {
        "raw_dir": args.raw_dir,
        "config_path": args.config,
        "stage0_json": args.stage0_json,
        "row_range": [row_min, row_max],
        "col_range": [col_min, col_max],
        "block_width": dims.width,
        "block_height": dims.height,
        "block_scoped_config_path": block_config_path,
        "whole_acquisition": bool(args.whole_acquisition),
        "treatment_reused_from": args.reuse_treatment_dir,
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

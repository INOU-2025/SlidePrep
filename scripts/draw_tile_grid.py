#!/usr/bin/env python3
"""
draw_tile_grid.py

QA figure tool: from the same crop of an assembled mosaic, renders three
pixel-aligned panels — clean, tile-seam boundaries, and inpainting-mask
overlay — using real per-tile registration positions. Useful for visually
verifying where Ashlar actually joined tiles and what LaMa reconstructed.

Boundaries are drawn as one dashed line per real seam (the midline of the
overlap band between two adjacent tiles), not each tile's full outline —
outlines double up inside every overlap band and look like leftover grid
artifact.

Runs the exact same registration pass StitchingStep/write_inpaint_mask
already use (same fileseries config, same EdgeAligner arguments) purely to
obtain aligner.positions — it does not re-derive tile placement from
width/height/overlap, and does not touch the OME-TIFF-producing subprocess
codepath. The mask panel is read from the same mask file
write_inpaint_mask() already produces (path auto-derived via
mosaic_mask_path()), and is skipped (not an error) if that file doesn't
exist — e.g. a --no-grid job that never ran grid removal.

Usage:
    # By pixel region — writes crop_with_grid_clean.png,
    # _boundaries.png, and (if a mask exists) _mask.png:
    python scripts/draw_tile_grid.py config/production.json \\
        /path/to/processed/tiles /path/to/stitched_slide.ome.tif \\
        --crop 2000 2000 3024 3024 --output crop_with_grid

    # By tile index — Ashlar's own per-tile index, the same i that indexes
    # aligner.positions[i] and reader.metadata.filename(i, c). To find a
    # tile's row/col in the declared grid: reader.metadata.tile_rc(i).
    # The crop is the bounding box covering exactly the listed tiles.
    python scripts/draw_tile_grid.py config/production.json \\
        /path/to/processed/tiles /path/to/stitched_slide.ome.tif \\
        --tiles 32 33 34 81 82 83 130 131 132 --padding 20 \\
        --output tiles_block
"""

import argparse
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ashlar import reg
from ashlar.fileseries import FileSeriesReader

from src.core.app_config_manager import AppConfigManager
from src.utils.stitching_utils import mosaic_mask_path
from src.utils.tile_grid_figure import bounding_box_for_tiles, render_tile_grid_panels


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("config", help="Path to the pipeline config JSON (its 'stitching' section is used)")
    parser.add_argument("tile_dir", help="Directory of processed tiles (same one StitchingStep stitched)")
    parser.add_argument("mosaic", help="Path to the assembled OME-TIFF to crop and annotate")

    region = parser.add_mutually_exclusive_group(required=True)
    region.add_argument("--crop", type=int, nargs=4, metavar=("X0", "Y0", "X1", "Y1"),
                         help="Crop region in absolute mosaic pixels")
    region.add_argument("--tiles", type=int, nargs="+", metavar="I",
                         help="Tile indices (Ashlar's own per-tile index) to cover — "
                              "the crop becomes the bounding box of exactly these tiles")

    parser.add_argument("--padding", type=int, default=0,
                         help="Extra pixels added on every side when using --tiles, "
                              "so boundary lines for the outermost tiles aren't flush "
                              "against the crop edge (default: 0, ignored with --crop)")
    parser.add_argument("--output", required=True,
                         help="Output prefix — three panels are written as "
                              "<prefix>_clean.png, _boundaries.png, and (if a mask "
                              "exists) _mask.png. A trailing .png/.tif(f) is stripped.")
    parser.add_argument("--mask", default=None,
                         help="Path to the composed inpainting mask TIFF (default: "
                              "auto-derived from <mosaic> via mosaic_mask_path())")
    parser.add_argument("--channel", type=int, default=0, help="Mosaic channel to render (default: 0)")
    parser.add_argument("--color", type=int, nargs=3, default=(0, 0, 255), metavar=("B", "G", "R"),
                         help="Boundary line color in BGR, boundaries panel only (default: red)")
    parser.add_argument("--thickness", type=int, default=1,
                         help="Seam line thickness in pixels, boundaries panel only (default: 1)")
    parser.add_argument("--dash-length", type=int, default=10,
                         help="Dash segment length in pixels, boundaries panel only (default: 10)")
    parser.add_argument("--gap-length", type=int, default=6,
                         help="Gap between dashes in pixels, boundaries panel only (default: 6)")
    parser.add_argument("--mask-color", type=int, nargs=3, default=(0, 255, 0), metavar=("B", "G", "R"),
                         help="Mask overlay color in BGR, mask panel only (default: green)")
    parser.add_argument("--mask-alpha", type=float, default=0.4,
                         help="Mask overlay opacity in [0, 1], mask panel only (default: 0.4)")
    args = parser.parse_args()

    config = AppConfigManager(args.config).stitching_config

    # Same registration pass as write_inpaint_mask() (src/utils/stitching_utils.py):
    # deterministic, built from the same fileseries config StitchingStep already
    # used for the OME-TIFF-producing ashlar CLI call. Positions are read off
    # this pass, never re-derived from width/height/overlap.
    reader = FileSeriesReader(
        args.tile_dir,
        pattern=config.pattern,
        overlap=config.overlap,
        width=config.width,
        height=config.height,
        layout=config.layout,
        direction=config.direction,
        pixel_size=config.pixel_size,
    )
    channel = config.align_channel if config.align_channel is not None else 0
    aligner = reg.EdgeAligner(
        reader,
        channel=channel,
        max_shift=config.max_shift,
        alpha=0.01,
        max_error=None,
        filter_sigma=0.0,
        do_make_thumbnail=False,
    )
    aligner.run()

    # Computed from nominal positions, doesn't depend on .run() having
    # completed — read here purely to sit alongside aligner.positions in
    # the flow below, not because of an ordering dependency. Diagonal/
    # corner-only tile pairs are already excluded by this graph.
    neighbor_edges = list(aligner.neighbors_graph.edges())
    tile_rc = [reader.metadata.tile_rc(i) for i in range(len(aligner.positions))]

    tile_size = reader.metadata.tile_size(0)
    if args.tiles is not None:
        crop_box = bounding_box_for_tiles(aligner.positions, tile_size, args.tiles, padding=args.padding)
        print(f"Tiles {args.tiles} -> crop {crop_box}")
    else:
        crop_box = tuple(args.crop)

    mask_path = args.mask if args.mask is not None else mosaic_mask_path(args.mosaic)
    output_prefix = re.sub(r"\.(png|tiff?)$", "", args.output, flags=re.IGNORECASE)

    paths = render_tile_grid_panels(
        mosaic_path=args.mosaic,
        crop_box=crop_box,
        positions=aligner.positions,
        tile_size=tile_size,
        neighbor_edges=neighbor_edges,
        tile_rc=tile_rc,
        output_prefix=output_prefix,
        mask_path=mask_path,
        channel=args.channel,
        boundary_color=tuple(args.color),
        thickness=args.thickness,
        dash_length=args.dash_length,
        gap_length=args.gap_length,
        mask_color=tuple(args.mask_color),
        mask_alpha=args.mask_alpha,
    )
    for name, path in paths.items():
        if path is not None:
            print(f"Wrote {name}: {path}")


if __name__ == "__main__":
    main()

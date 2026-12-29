#!/usr/bin/env python
"""Ad hoc visual spot-check: render a sample of one category's edges as PNGs.

For each sampled edge, crops the nominal overlap rectangle out of both
tiles' grid-cleaned images, overlays each tile's real persisted inpaint mask
in a distinct colour (tile i always red, tile j always cyan, on both
panels so the two crops are directly comparable), and annotates the image
with the edge's tile stems, adjacency, and each tile's real detected line
orientation/angle — from a fresh ``DetectionSource`` re-run on the raw
tiles, the same source Stage 0 classifies from, never re-fit from mask
pixels.

The overlap rectangle is always recomputed live via
``edge_geometry.overlap_rect_local`` for the sampled tile pair — never read
back from Stage 0's JSON — so this tool independently verifies the geometry
it renders rather than trusting a cached copy. (Stage 0's JSON separately
persists ``local_i``/``local_j`` per edge too, for other tooling or manual
inspection; this script just doesn't use that copy itself.)

Usage:
    python inspect_edges.py \\
        --stage0-json experiments/reticle_registration_pilot/data/stage0_classification.json \\
        --raw-dir /path/to/raw_686_tiles \\
        --cleaned-dir /path/to/cleaned_686_tiles \\
        --config config/production.json \\
        --category both_present_merged \\
        --sample-size 10 \\
        --out-dir experiments/reticle_registration_pilot/data/inspect
"""

from __future__ import annotations

import argparse
import glob
import json
import os

import cv2
import numpy as np

from common.repo_path import ensure_repo_root_on_path, chdir_to_repo_root
from common.edge_geometry import build_nominal_aligner, list_tiles, overlap_rect_local, find_grid_cleaned_mask
from common.edge_classification import CATEGORIES
from common.detection_source import DetectionSource

ensure_repo_root_on_path()

from src.core.app_config_manager import AppConfigManager  # noqa: E402
from src.utils.detection.models import Orientation  # noqa: E402

MASK_COLOR_I = (0, 0, 255)    # red (BGR) — tile i's mask, on both panels
MASK_COLOR_J = (255, 255, 0)  # cyan (BGR) — tile j's mask, on both panels
OVERLAY_ALPHA = 0.5
PANEL_GAP_PX = 10
PANEL_BG = 40
FOOTER_BG = 20
LINE_HEIGHT_PX = 24


def load_stitching_config(config_path: str, existing_dir_for_general_paths: str):
    """Same decoupling trick as stage0_screen_acquisition.py — see there for why."""
    with open(config_path) as f:
        config_data = json.load(f)
    config_data.setdefault("general", {})
    config_data["general"]["input_path"] = existing_dir_for_general_paths
    config_data["general"]["output_path"] = existing_dir_for_general_paths
    return AppConfigManager.from_dict(config_data).stitching_config


def find_raw_file_for_stem(raw_dir: str, stem: str) -> str | None:
    matches = glob.glob(os.path.join(raw_dir, stem + ".*"))
    return matches[0] if matches else None


def sample_edges(stage0: dict, category: str, sample_size: int) -> list[dict]:
    """Evenly spaced, not random — reproducible across runs, same convention as
    stage0's own mask-consistency spot-check."""
    candidates = [e for e in stage0["edges"] if e["category"] == category]
    if not candidates:
        return []
    step = max(1, len(candidates) // sample_size)
    return candidates[::step][:sample_size]


def component_summary(detections: dict | None) -> str:
    """"<orientation>@<angle>°" per accepted contour — real detected geometry,
    never a mask-pixel PCA re-fit."""
    if not detections:
        return "no detections (tile never grid-cleaned)"
    parts = []
    for orientation, label in ((Orientation.HORIZONTAL, "H"), (Orientation.VERTICAL, "V")):
        items = detections.get(orientation, [])
        if not items:
            continue
        angle = items[0]["analysis"]["long_side_angle"]
        parts.append(f"{label}@{angle:.1f}°")
    return ", ".join(parts) if parts else "none"


def load_crop(tile, local_rect: tuple[int, int, int, int], cleaned_dir: str, mask_dir: str):
    """This tile's grid-cleaned image + mask, cropped to local_rect. (None, None, None)
    if the tile has no grid-cleaned channel at all."""
    found = find_grid_cleaned_mask(tile, mask_dir)
    if found is None:
        return None, None, None
    stem, mask_path = found
    fname = next((f for f in tile.filenames_by_channel.values() if os.path.splitext(f)[0] == stem), None)
    gray = cv2.imread(os.path.join(cleaned_dir, fname), cv2.IMREAD_GRAYSCALE)
    mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
    y0, y1, x0, x1 = local_rect
    return stem, gray[y0:y1, x0:x1], mask[y0:y1, x0:x1]


def build_panel(gray_crop, own_mask, other_mask, own_color, other_color, shape_hw, upscale: int) -> np.ndarray:
    if gray_crop is None:
        blank = np.full((*shape_hw, 3), PANEL_BG, dtype=np.uint8)
        cv2.putText(blank, "no grid-cleaned channel", (4, max(shape_hw[0] // 2, 12)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, (200, 200, 200), 1, cv2.LINE_AA)
        return cv2.resize(blank, (blank.shape[1] * upscale, blank.shape[0] * upscale), interpolation=cv2.INTER_NEAREST) if upscale != 1 else blank

    bgr = cv2.cvtColor(gray_crop, cv2.COLOR_GRAY2BGR)
    overlay = bgr.copy()
    if other_mask is not None:
        overlay[other_mask > 0] = other_color
    if own_mask is not None:
        overlay[own_mask > 0] = own_color
    bgr = cv2.addWeighted(overlay, OVERLAY_ALPHA, bgr, 1 - OVERLAY_ALPHA, 0)
    if upscale != 1:
        bgr = cv2.resize(bgr, (bgr.shape[1] * upscale, bgr.shape[0] * upscale), interpolation=cv2.INTER_NEAREST)
    return bgr


def render_edge(
    tile_i, tile_j, local_i, local_j, cleaned_dir: str, mask_dir: str,
    detections_i: dict | None, detections_j: dict | None,
    adjacency: str, category: str, upscale: int,
) -> np.ndarray:
    """Two side-by-side panels (tile i's crop, tile j's crop) — each shows BOTH
    masks (tile i always red, tile j always cyan) so registration/touching is
    visible from either tile's own pixel content — plus a text footer."""
    stem_i, gray_crop_i, mask_crop_i = load_crop(tile_i, local_i, cleaned_dir, mask_dir)
    stem_j, gray_crop_j, mask_crop_j = load_crop(tile_j, local_j, cleaned_dir, mask_dir)

    shape_i = (local_i[1] - local_i[0], local_i[3] - local_i[2])
    shape_j = (local_j[1] - local_j[0], local_j[3] - local_j[2])

    panel_i = build_panel(gray_crop_i, mask_crop_i, mask_crop_j, MASK_COLOR_I, MASK_COLOR_J, shape_i, upscale)
    panel_j = build_panel(gray_crop_j, mask_crop_j, mask_crop_i, MASK_COLOR_J, MASK_COLOR_I, shape_j, upscale)

    h = max(panel_i.shape[0], panel_j.shape[0])
    panels_w = panel_i.shape[1] + PANEL_GAP_PX + panel_j.shape[1]
    panels = np.full((h, panels_w, 3), PANEL_BG, dtype=np.uint8)
    panels[:panel_i.shape[0], :panel_i.shape[1]] = panel_i
    panels[:panel_j.shape[0], panel_i.shape[1] + PANEL_GAP_PX:panel_i.shape[1] + PANEL_GAP_PX + panel_j.shape[1]] = panel_j

    lines = [
        f"tile_i={tile_i.index} ({stem_i or 'no mask'})   tile_j={tile_j.index} ({stem_j or 'no mask'})",
        f"adjacency={adjacency}   category={category}",
        f"tile i components: {component_summary(detections_i)}",
        f"tile j components: {component_summary(detections_j)}",
        "mask overlay: tile i = red, tile j = cyan (both shown on both panels)",
    ]
    footer_w = max(panels_w, 760)
    footer_h = LINE_HEIGHT_PX * len(lines) + 16
    footer = np.full((footer_h, footer_w, 3), FOOTER_BG, dtype=np.uint8)
    for idx, line in enumerate(lines):
        cv2.putText(footer, line, (8, 22 + idx * LINE_HEIGHT_PX), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)

    full_w = max(panels_w, footer_w)
    canvas = np.full((h + footer_h, full_w, 3), PANEL_BG, dtype=np.uint8)
    canvas[:h, :panels_w] = panels
    canvas[h:, :footer_w] = footer
    return canvas


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--stage0-json", required=True)
    parser.add_argument("--raw-dir", required=True, help="Directory of original raw acquisition tiles.")
    parser.add_argument("--cleaned-dir", required=True, help="Directory of processed tiles + inpaint_masks/, matching the stage0-json.")
    parser.add_argument("--config", required=True)
    parser.add_argument("--category", required=True, choices=CATEGORIES)
    parser.add_argument("--sample-size", type=int, default=10)
    parser.add_argument("--upscale", type=int, default=3,
                         help="Nearest-neighbor upscale factor — overlap crops are often very thin strips, hard to inspect at native size.")
    parser.add_argument("--out-dir", required=True)
    args = parser.parse_args()

    args.stage0_json = os.path.abspath(args.stage0_json)
    args.raw_dir = os.path.abspath(args.raw_dir)
    args.cleaned_dir = os.path.abspath(args.cleaned_dir)
    args.config = os.path.abspath(args.config)
    args.out_dir = os.path.abspath(args.out_dir)
    chdir_to_repo_root()

    with open(args.stage0_json) as f:
        stage0 = json.load(f)

    sampled = sample_edges(stage0, args.category, args.sample_size)
    if not sampled:
        raise SystemExit(f"No edges found with category={args.category!r} in {args.stage0_json}")

    stitching_config = load_stitching_config(args.config, args.cleaned_dir)
    aligner = build_nominal_aligner(args.cleaned_dir, stitching_config)
    tiles_by_index = {t.index: t for t in list_tiles(aligner)}
    mask_dir = os.path.join(args.cleaned_dir, "inpaint_masks")

    detection_source = DetectionSource(args.config)
    detections_cache: dict[int, dict | None] = {}

    def get_detections_for_tile(tile_index: int):
        if tile_index not in detections_cache:
            found = find_grid_cleaned_mask(tiles_by_index[tile_index], mask_dir)
            if found is None:
                detections_cache[tile_index] = None
            else:
                stem, _mask_path = found
                raw_path = find_raw_file_for_stem(args.raw_dir, stem)
                if raw_path is None:
                    raise SystemExit(f"No raw file found for stem '{stem}' in {args.raw_dir}")
                detections_cache[tile_index] = detection_source.get_detections(raw_path)
        return detections_cache[tile_index]

    os.makedirs(args.out_dir, exist_ok=True)
    written = 0
    for idx, edge in enumerate(sampled):
        i, j = edge["tile_i"], edge["tile_j"]
        tile_i, tile_j = tiles_by_index[i], tiles_by_index[j]

        rect = overlap_rect_local(aligner, i, j)
        if rect is None:
            print(f"WARNING: no nominal overlap between tiles {i} and {j} — skipping (geometry mismatch with Stage 0's own edge list).")
            continue
        local_i, local_j = rect
        adjacency = "side_by_side" if tile_i.nominal_row == tile_j.nominal_row else "stacked"

        canvas = render_edge(
            tile_i, tile_j, local_i, local_j, args.cleaned_dir, mask_dir,
            get_detections_for_tile(i), get_detections_for_tile(j),
            adjacency, args.category, args.upscale,
        )
        out_path = os.path.join(args.out_dir, f"{args.category}_{idx:02d}_{i}_{j}.png")
        cv2.imwrite(out_path, canvas)
        print(f"Wrote {out_path}")
        written += 1

    print(f"\n{written} PNGs written to {args.out_dir}")


if __name__ == "__main__":
    main()

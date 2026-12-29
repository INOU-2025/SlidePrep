#!/usr/bin/env python
"""Diagnostic: nominal-geometry offset between the same physical reticle line
as independently detected in each of an edge's two tiles.

For every edge where the SAME family (H or V) has an accepted, overlap-
reaching contour in BOTH tiles, this measures each contour's pixel centroid
along the axis perpendicular to its orientation (row for H, column for V),
computed entirely within the shared overlap crop's own local coordinate
frame — since ``local_i``/``local_j`` describe the identical nominal
rectangle, same shape, in each tile's own coordinates, this crop-relative
value is directly comparable between tile i and tile j without any further
transform. ``offset_px = centroid_i - centroid_j``: zero would mean the two
tiles' independent detections agree exactly on where this physical line
sits, using nominal grid geometry alone (no ASHLAR registration involved).
A nonzero, systematically-biased distribution is itself a finding about
stage/grid calibration, independent of anything ASHLAR does.

Uses ``analysis["expanded_rect"]`` (the original detected thickness),
never ``item["contour"]``/``thickness_adjusted_box`` — the latter is widened
by ``target_thickness`` asymmetrically (per ``thickness_bias``, biased
toward whichever tile edge is "outside"), which would inject a spurious,
tile-position-dependent bias into exactly the offset this diagnostic is
trying to measure. Same reasoning as ``common/edge_classification.py``'s
choice of geometry.

Every measurement is in original tile pixels — never anything from
``inspect_edges.py``'s rendered/upscaled PNGs, which this script has no
dependency on.

Reads ``local_i``/``local_j`` directly from Stage 0's JSON (added
specifically for this kind of reuse — see ``stage0_screen_acquisition.py``)
rather than rebuilding the nominal aligner; this script never needs
``--cleaned-dir`` at all; detections come from a fresh, independent
``DetectionSource`` re-run on the raw tiles.

Usage:
    python measure_line_offsets.py \\
        --stage0-json experiments/reticle_registration_pilot/data/stage0_classification.json \\
        --raw-dir /path/to/raw_686_tiles \\
        --config config/production.json \\
        --out experiments/reticle_registration_pilot/data/line_offsets.json
"""

from __future__ import annotations

import argparse
import glob
import json
import os

import cv2
import numpy as np

from common.repo_path import ensure_repo_root_on_path, chdir_to_repo_root
from common.detection_source import DetectionSource
from common import json_utils

ensure_repo_root_on_path()

from src.utils.detection.models import Orientation  # noqa: E402


def find_raw_file_for_stem(raw_dir: str, stem: str) -> str | None:
    matches = glob.glob(os.path.join(raw_dir, stem + ".*"))
    return matches[0] if matches else None


def crop_centroid_perpendicular(
    box_points: np.ndarray, local_rect: tuple[int, int, int, int], orientation: Orientation
) -> float | None:
    """This contour's pixel centroid along the axis perpendicular to its
    orientation, in the crop's OWN local coordinate frame (0-indexed from the
    crop's top-left corner) — not the tile's full-frame coordinates. Since
    local_i/local_j are the same-shaped nominal overlap rectangle in each
    tile's own frame, this value is directly comparable between tile i and
    tile j without further transform.

    Returns None if this contour's geometry doesn't actually reach into the
    crop (an accepted tile-level detection can still fall short of one
    specific overlap it's adjacent to but doesn't cross).
    """
    y0, y1, x0, x1 = local_rect
    shifted = box_points.copy()
    shifted[:, 0] -= x0
    shifted[:, 1] -= y0
    mask = np.zeros((y1 - y0, x1 - x0), dtype=np.uint8)
    cv2.fillPoly(mask, [shifted.astype(np.int32)], 255)
    if not mask.any():
        return None
    m = cv2.moments(mask, binaryImage=True)
    if m["m00"] == 0:
        return None
    cx = m["m10"] / m["m00"]
    cy = m["m01"] / m["m00"]
    return float(cy if orientation == Orientation.HORIZONTAL else cx)


def summarize(values: list[float]) -> dict:
    if not values:
        return {"n": 0}
    arr = np.asarray(values, dtype=np.float64)
    return {
        "n": int(arr.size),
        "mean": float(np.mean(arr)),
        "median": float(np.median(arr)),
        "std": float(np.std(arr)),
        "min": float(np.min(arr)),
        "max": float(np.max(arr)),
        "p5": float(np.percentile(arr, 5)),
        "p95": float(np.percentile(arr, 95)),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--stage0-json", required=True)
    parser.add_argument("--raw-dir", required=True, help="Directory of original raw acquisition tiles.")
    parser.add_argument("--config", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    args.stage0_json = os.path.abspath(args.stage0_json)
    args.raw_dir = os.path.abspath(args.raw_dir)
    args.config = os.path.abspath(args.config)
    args.out = os.path.abspath(args.out)
    chdir_to_repo_root()

    with open(args.stage0_json) as f:
        stage0 = json.load(f)

    detection_source = DetectionSource(args.config)
    detections_cache: dict[int, dict | None] = {}

    def get_detections(tile_index: int, stem: str | None):
        if tile_index not in detections_cache:
            if stem is None:
                detections_cache[tile_index] = None
            else:
                raw_path = find_raw_file_for_stem(args.raw_dir, stem)
                if raw_path is None:
                    raise SystemExit(f"No raw file found for stem '{stem}' in {args.raw_dir}")
                detections_cache[tile_index] = detection_source.get_detections(raw_path)
        return detections_cache[tile_index]

    measurements = []
    for edge in stage0["edges"]:
        stem_i, stem_j = edge.get("stem_i"), edge.get("stem_j")
        if stem_i is None or stem_j is None:
            continue  # one side was never grid-cleaned — nothing to compare

        local_i, local_j = edge.get("local_i"), edge.get("local_j")
        if local_i is None or local_j is None:
            raise SystemExit(
                "Edge record has no local_i/local_j — regenerate stage0_classification.json "
                "with the current stage0_screen_acquisition.py before running this diagnostic."
            )

        detections_i = get_detections(edge["tile_i"], stem_i)
        detections_j = get_detections(edge["tile_j"], stem_j)
        if not detections_i or not detections_j:
            continue

        for orientation, family in ((Orientation.HORIZONTAL, "H"), (Orientation.VERTICAL, "V")):
            items_i = detections_i.get(orientation, [])
            items_j = detections_j.get(orientation, [])
            assert len(items_i) <= 1 and len(items_j) <= 1, (
                "GridRefinementStep is documented to keep at most one contour per "
                f"orientation, but got {len(items_i)}/{len(items_j)} for {orientation} "
                f"on tiles {edge['tile_i']}/{edge['tile_j']} — investigate before trusting this."
            )
            if not items_i or not items_j:
                continue  # this family isn't present in BOTH tiles — nothing to compare

            box_i = cv2.boxPoints(items_i[0]["analysis"]["expanded_rect"]).astype(np.float64)
            box_j = cv2.boxPoints(items_j[0]["analysis"]["expanded_rect"]).astype(np.float64)

            centroid_i = crop_centroid_perpendicular(box_i, local_i, orientation)
            centroid_j = crop_centroid_perpendicular(box_j, local_j, orientation)
            if centroid_i is None or centroid_j is None:
                continue  # accepted at tile level, but doesn't actually reach this overlap

            measurements.append({
                "tile_i": edge["tile_i"], "tile_j": edge["tile_j"],
                "stem_i": stem_i, "stem_j": stem_j,
                "adjacency": edge["adjacency"], "family": family,
                "centroid_i_px": centroid_i, "centroid_j_px": centroid_j,
                "offset_px": centroid_i - centroid_j,
            })

    by_stratum = {
        adjacency: {
            family: summarize([m["offset_px"] for m in measurements if m["adjacency"] == adjacency and m["family"] == family])
            for family in ("H", "V")
        }
        for adjacency in ("side_by_side", "stacked")
    }

    report = {
        "num_edges_in_stage0": len(stage0["edges"]),
        "num_measurements": len(measurements),
        "by_stratum": by_stratum,
        "measurements": measurements,
    }

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w") as f:
        json_utils.dump(report, f)

    print(f"Measured {len(measurements)} same-family, both-tiles-present offsets across {len(stage0['edges'])} edges.")
    for adjacency in ("side_by_side", "stacked"):
        for family in ("H", "V"):
            s = by_stratum[adjacency][family]
            if s["n"] == 0:
                print(f"  {adjacency}/{family}: n=0")
                continue
            print(f"  {adjacency}/{family}: n={s['n']}  mean={s['mean']:.2f}px  median={s['median']:.2f}px  "
                  f"std={s['std']:.2f}px  [min={s['min']:.2f}, p5={s['p5']:.2f}, p95={s['p95']:.2f}, max={s['max']:.2f}]px")
    print(f"\nWrote {args.out}")


if __name__ == "__main__":
    main()

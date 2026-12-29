"""Classify a tile-pair overlap region against the chamber's physical line model.

Per tile, the chamber can show: (A) a single horizontal line, (B) a single
vertical line, (C) both — which may or may not actually touch within that
tile — or (D) none. This module classifies what an *overlap* (the narrow
strip shared between two adjacent tiles) shows, which is a stricter question
than what the whole tile shows: an overlap only reflects content whose
geometry actually reaches into that shared boundary band.

Unlike the first version of this module, orientation and geometry are not
re-derived from mask pixel shape (PCA/elongation on rasterized crops) — that
approach broke on real data (a strip crop foreshortens a genuine line just
enough to tank its elongation, which is indistinguishable from a genuinely
blob-shaped merged crossing using shape alone). Instead this uses
``GridRefinementStep``'s own real per-line detection: at most one accepted
contour per orientation per tile (enforced by
``_filter_out_border_detections``, asserted here rather than re-derived),
each with an ``expanded_rect`` — its actual detected thickness, long axis
extended to plausibly span the tile (see ``common/detection_source.py`` and
the plan's Decision 8). Real polygon-vs-polygon intersection
(``cv2.intersectConvexConvex``) decides both "does this line reach this
overlap" and "do these two lines actually touch," replacing the pixel-shape
heuristics entirely.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from common.repo_path import ensure_repo_root_on_path

ensure_repo_root_on_path()

from src.utils.detection.models import Orientation  # noqa: E402

# Every possible classify_overlap() category, in a stable order for reporting.
CATEGORIES = [
    "none",
    "horizontal_line",
    "vertical_line",
    "both_present_separate",   # one H, one V contour reach the overlap, but their real geometries don't intersect
    "both_present_merged",     # one H, one V contour reach the overlap, and their real geometries do intersect
]


@dataclass(frozen=True)
class EdgeClassification:
    category: str  # one of CATEGORIES
    num_h_boxes: int  # 0, 1, or 2 — how many tiles' H contour reaches this overlap
    num_v_boxes: int  # same, for V


def _boxpoints_for_orientation(detections: dict, orientation: Orientation) -> np.ndarray | None:
    """This tile's accepted contour geometry for one orientation, or ``None`` if absent.

    Uses ``analysis["expanded_rect"]`` — original detected thickness, long
    axis extended — never ``item["contour"]``/``thickness_adjusted_box``,
    which is widened by ``target_thickness`` for inpainting safety margin,
    not a measure of the line's actual geometry.
    """
    items = detections.get(orientation, [])
    assert len(items) <= 1, (
        f"GridRefinementStep._filter_out_border_detections is documented to keep at "
        f"most one contour per orientation, but got {len(items)} for {orientation} — "
        "investigate before trusting classification."
    )
    if not items:
        return None
    expanded_rect = items[0]["analysis"]["expanded_rect"]
    return cv2.boxPoints(expanded_rect).astype(np.float32)


def _crop_corners(local_rect: tuple[int, int, int, int]) -> np.ndarray:
    """Overlap rectangle corners as (x, y) points, matching cv2.boxPoints' convention."""
    y0, y1, x0, x1 = local_rect
    return np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], dtype=np.float32)


def _intersects(poly_a: np.ndarray, poly_b: np.ndarray) -> bool:
    area, _ = cv2.intersectConvexConvex(poly_a, poly_b)
    return area > 0


def classify_overlap(
    detections_i: dict,
    local_i: tuple[int, int, int, int],
    detections_j: dict,
    local_j: tuple[int, int, int, int],
) -> EdgeClassification:
    """Classify one edge's overlap region from both tiles' real detection data.

    Args:
        detections_i, detections_j: each tile's ``DetectionSource.get_detections()``
            result — ``{Orientation: [contour_item, ...]}``, in that tile's own
            full-frame local pixel coordinates (same frame ``local_i``/``local_j``
            already use, from ``edge_geometry.overlap_rect_local``) — no
            coordinate transform needed.
        local_i, local_j: ``(y0, y1, x0, x1)`` overlap rectangles in each
            tile's own local pixel coordinates.

    Returns:
        The overlap's classification plus how many tiles contributed a
        geometrically-intersecting contour per orientation, for spot-checking.
    """
    detections_i = detections_i or {}
    detections_j = detections_j or {}

    crop_i = _crop_corners(local_i)
    crop_j = _crop_corners(local_j)

    h_boxes = []
    v_boxes = []
    for detections, crop in ((detections_i, crop_i), (detections_j, crop_j)):
        h_box = _boxpoints_for_orientation(detections, Orientation.HORIZONTAL)
        if h_box is not None and _intersects(h_box, crop):
            h_boxes.append(h_box)
        v_box = _boxpoints_for_orientation(detections, Orientation.VERTICAL)
        if v_box is not None and _intersects(v_box, crop):
            v_boxes.append(v_box)

    has_h = bool(h_boxes)
    has_v = bool(v_boxes)

    if not has_h and not has_v:
        category = "none"
    elif has_h and not has_v:
        category = "horizontal_line"
    elif has_v and not has_h:
        category = "vertical_line"
    else:
        # Both orientations reach the overlap (possibly from different
        # tiles). Real geometric intersection between their expanded_rect
        # polygons — not proximity, not absence of shape reliability —
        # decides whether they actually touch.
        touching = any(_intersects(hb, vb) for hb in h_boxes for vb in v_boxes)
        category = "both_present_merged" if touching else "both_present_separate"

    return EdgeClassification(category=category, num_h_boxes=len(h_boxes), num_v_boxes=len(v_boxes))

"""Classify a tile-pair overlap region as no-line / horizontal-line / vertical-line / intersection.

New analysis code, not verified Ashlar behavior — the connected-component +
orientation-fit heuristic here has no ground truth beyond visual
spot-checking (flagged in the plan's Assumptions section). Treat its counts
as provisional until a sample is manually verified against real tile images.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

# Reticle line orientations, degrees from the image x-axis (per grid_refinement
# config: target_inclination_angles.horizontal=1.7, .vertical=-88.3).
DEFAULT_ANGLE_H = 1.7
DEFAULT_ANGLE_V = -88.3
DEFAULT_ANGLE_TOLERANCE = 15.0
# Ignore connected components this small — noise/fragment pixels, not a real line.
DEFAULT_MIN_COMPONENT_PIXELS = 15


@dataclass(frozen=True)
class EdgeClassification:
    category: str  # "none" | "horizontal_line" | "vertical_line" | "intersection"
    component_angles: list[float]  # fitted angle of every component considered, for spot-checking
    component_families: list[str]  # "H" | "V" | "unclear" per component, same order as component_angles —
    # lets a caller check for duplicate same-family components (e.g. two "H"
    # entries), which the tile's grid pitch says shouldn't happen if each
    # tile only ever shows one line per orientation — a validation signal
    # distinct from `category`, which only tracks the deduplicated family set.


def _fit_component_angle_deg(points_rc: np.ndarray) -> float:
    """Dominant orientation of a set of (row, col) pixel coordinates, via PCA.

    Returns an angle in (-90, 90], degrees from the x-axis (col-axis) — lines
    have no preferred direction, so this is folded into a half-circle range.
    """
    pts = points_rc.astype(np.float64)
    centered = pts - pts.mean(axis=0)
    cov = np.cov(centered.T)
    eigvals, eigvecs = np.linalg.eigh(cov)
    dy, dx = eigvecs[:, np.argmax(eigvals)]
    angle = np.degrees(np.arctan2(dy, dx))
    if angle <= -90:
        angle += 180
    if angle > 90:
        angle -= 180
    return float(angle)


def _angle_family(angle_deg: float, angle_h: float, angle_v: float, tolerance: float) -> str:
    def circular_distance(a: float, b: float) -> float:
        d = abs(a - b) % 180
        return min(d, 180 - d)

    dh = circular_distance(angle_deg, angle_h)
    dv = circular_distance(angle_deg, angle_v)
    if dh <= tolerance and dh <= dv:
        return "H"
    if dv <= tolerance and dv < dh:
        return "V"
    return "unclear"


def classify_overlap(
    mask_i: np.ndarray,
    local_i: tuple[int, int, int, int],
    mask_j: np.ndarray,
    local_j: tuple[int, int, int, int],
    angle_h: float = DEFAULT_ANGLE_H,
    angle_v: float = DEFAULT_ANGLE_V,
    angle_tolerance: float = DEFAULT_ANGLE_TOLERANCE,
    min_component_pixels: int = DEFAULT_MIN_COMPONENT_PIXELS,
) -> EdgeClassification:
    """Classify one edge's overlap region from both tiles' detection masks.

    Args:
        mask_i, mask_j: full per-tile masks (0=observed, nonzero=reconstructed),
            or ``None`` if this tile has no mask at all (never grid-cleaned).
        local_i, local_j: ``(y0, y1, x0, x1)`` overlap rectangles in each
            tile's own local pixel coordinates, from ``edge_geometry.overlap_rect_local``.

    Returns:
        The overlap's classification plus every considered component's fitted
        angle, for spot-checking.
    """
    def sub(mask, rect):
        if mask is None:
            return None
        y0, y1, x0, x1 = rect
        return mask[y0:y1, x0:x1]

    sub_i = sub(mask_i, local_i)
    sub_j = sub(mask_j, local_j)

    parts = [s for s in (sub_i, sub_j) if s is not None]
    if not parts:
        return EdgeClassification(category="none", component_angles=[], component_families=[])
    if len(parts) == 2 and parts[0].shape != parts[1].shape:
        raise ValueError(
            f"Overlap sub-region shape mismatch: {parts[0].shape} vs {parts[1].shape} "
            "— local_i/local_j rectangles should always match in size by construction."
        )
    combined = parts[0].copy() if len(parts) == 1 else np.maximum(parts[0], parts[1])

    binary = (combined > 0).astype(np.uint8)
    n_labels, labels, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)

    angles: list[float] = []
    per_component_families: list[str] = []
    for label in range(1, n_labels):  # label 0 is background
        if stats[label, cv2.CC_STAT_AREA] < min_component_pixels:
            continue
        ys, xs = np.where(labels == label)
        angle = _fit_component_angle_deg(np.column_stack([ys, xs]))
        angles.append(angle)
        per_component_families.append(_angle_family(angle, angle_h, angle_v, angle_tolerance))

    families = set(per_component_families)
    if not families:
        category = "none"
    elif families == {"H"}:
        category = "horizontal_line"
    elif families == {"V"}:
        category = "vertical_line"
    else:
        # Both families present, or an "unclear" fit alongside/alone — a
        # single line should fit cleanly into one family; anything else is
        # exactly the ambiguous case the manuscript's "at most one line, never
        # an intersection" assumption needs to be checked against.
        category = "intersection"

    return EdgeClassification(category=category, component_angles=angles, component_families=per_component_families)

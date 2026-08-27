"""Classify a tile-pair overlap region against the chamber's physical line model.

Per tile, the chamber can show: (A) a single horizontal line, (B) a single
vertical line, (C) both — which may or may not actually touch within that
tile — or (D) none. This module classifies what an *overlap* (the narrow
strip shared between two adjacent tiles) shows, which is a stricter question
than what the whole tile shows: an overlap only reflects content that
happens to fall within that shared boundary band.

Under 8-connectivity, two lines that actually touch/cross are the same
connected component; two lines that don't touch are always separate
components. That connectivity fact is used directly to distinguish
"both present, not touching" from "both present, touching" — no additional
geometry needed.

A short/blob-shaped component's fitted angle is not trustworthy: the grid
lines are ~22px thick, and a component whose extent isn't meaningfully
longer than that thickness (e.g. a corner sliver clipped by the overlap
boundary) doesn't have enough elongation for PCA to recover a real
direction. Such components are flagged "ambiguous_shape" rather than forced
into a family they don't reliably support.

New analysis code, not verified Ashlar behavior — the heuristics here have
no ground truth beyond visual spot-checking (flagged in the plan's
Assumptions section). Treat categories as provisional until a sample is
manually verified against real tile images.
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
# Grid line thickness, in pixels (given, not measured).
DEFAULT_LINE_THICKNESS_PX = 22
# A component's longer bounding-box dimension must be at least this many
# multiples of the line thickness before its angle fit is trusted.
DEFAULT_RELIABLE_LENGTH_FACTOR = 1.5
# A component's PCA elongation (sqrt(major_eigval / minor_eigval)) must be at
# least this before its angle fit is trusted — guards against blob-shaped
# components that happen to be long enough in bounding-box terms but aren't
# actually line-like (e.g. an L-shaped merged crossing).
DEFAULT_MIN_ELONGATION_RATIO = 1.5

# Every possible classify_overlap() category, in a stable order for reporting.
CATEGORIES = [
    "none",
    "horizontal_line",
    "vertical_line",
    "both_present_separate",   # two distinct components, one H one V — not touching (separate CCs)
    "both_present_merged",     # one component, shape too blob-like to be a simple line — likely a real touching crossing
    "unclear_single_line",     # one reliable, elongated component whose angle matches neither nominal family
    "ambiguous_multi",         # anything else: e.g. >2 components, or a mix including ambiguous/unclear alongside H or V
]


@dataclass(frozen=True)
class Component:
    angle_deg: float
    elongation: float
    family: str  # "H" | "V" | "unclear" | "ambiguous_shape"
    centroid_row: float
    centroid_col: float
    area: int


@dataclass(frozen=True)
class EdgeClassification:
    category: str  # one of CATEGORIES
    component_angles: list[float]  # fitted angle of every component considered, for spot-checking
    component_families: list[str]  # "H" | "V" | "unclear" | "ambiguous_shape" per component, same order
    # as component_angles. "ambiguous_shape" means the component failed the
    # length/elongation reliability check — its angle is reported for
    # spot-checking but was not trusted for classification. Lets a caller
    # check for duplicate same-family components (e.g. two "H" entries),
    # which the tile's grid pitch says shouldn't happen if each tile only
    # ever shows one line per orientation — a validation signal distinct
    # from `category`, which only tracks the deduplicated family set.


def _fit_angle_and_elongation_deg(points_rc: np.ndarray) -> tuple[float, float]:
    """Dominant orientation and elongation of a set of (row, col) pixel coordinates, via PCA.

    Returns:
        (angle_deg, elongation) — angle in (-90, 90] degrees from the x-axis
        (col-axis; lines have no preferred direction, so folded into a
        half-circle range), and elongation = sqrt(major_eigval / minor_eigval)
        — how stretched the point cloud is along its dominant axis vs its
        secondary axis. A true line segment has high elongation; a blob
        (a merged crossing, or a stub not much longer than the line
        thickness) has elongation close to 1. ``inf`` if points are exactly
        collinear (minor_eigval == 0).
    """
    pts = points_rc.astype(np.float64)
    centered = pts - pts.mean(axis=0)
    cov = np.cov(centered.T)
    eigvals, eigvecs = np.linalg.eigh(cov)  # ascending order
    minor_eigval, major_eigval = eigvals[0], eigvals[1]
    dy, dx = eigvecs[:, 1]
    angle = np.degrees(np.arctan2(dy, dx))
    if angle <= -90:
        angle += 180
    if angle > 90:
        angle -= 180
    elongation = float(np.sqrt(major_eigval / minor_eigval)) if minor_eigval > 1e-9 else float("inf")
    return float(angle), elongation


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


def find_components(
    binary_mask: np.ndarray,
    angle_h: float = DEFAULT_ANGLE_H,
    angle_v: float = DEFAULT_ANGLE_V,
    angle_tolerance: float = DEFAULT_ANGLE_TOLERANCE,
    min_component_pixels: int = DEFAULT_MIN_COMPONENT_PIXELS,
    line_thickness_px: float = DEFAULT_LINE_THICKNESS_PX,
    reliable_length_factor: float = DEFAULT_RELIABLE_LENGTH_FACTOR,
    min_elongation_ratio: float = DEFAULT_MIN_ELONGATION_RATIO,
) -> list[Component]:
    """Find every large-enough connected component in a binary mask and classify each.

    Shared core used both by ``classify_overlap`` (on overlap-region crops)
    and by pitch measurement (on full tile masks) — same reliability gate,
    same family assignment, so the two analyses can't silently disagree
    about what counts as a trustworthy line.
    """
    n_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(binary_mask, connectivity=8)

    components: list[Component] = []
    for label in range(1, n_labels):  # label 0 is background
        area = stats[label, cv2.CC_STAT_AREA]
        if area < min_component_pixels:
            continue
        ys, xs = np.where(labels == label)
        angle, elongation = _fit_angle_and_elongation_deg(np.column_stack([ys, xs]))

        longer_extent = max(stats[label, cv2.CC_STAT_WIDTH], stats[label, cv2.CC_STAT_HEIGHT])
        reliable = (
            longer_extent >= reliable_length_factor * line_thickness_px
            and elongation >= min_elongation_ratio
        )
        family = "ambiguous_shape" if not reliable else _angle_family(angle, angle_h, angle_v, angle_tolerance)
        cx, cy = centroids[label]  # cv2 centroids are (x, y) i.e. (col, row)
        components.append(Component(
            angle_deg=angle, elongation=elongation, family=family,
            centroid_row=float(cy), centroid_col=float(cx), area=int(area),
        ))
    return components


def classify_overlap(
    mask_i: np.ndarray,
    local_i: tuple[int, int, int, int],
    mask_j: np.ndarray,
    local_j: tuple[int, int, int, int],
    angle_h: float = DEFAULT_ANGLE_H,
    angle_v: float = DEFAULT_ANGLE_V,
    angle_tolerance: float = DEFAULT_ANGLE_TOLERANCE,
    min_component_pixels: int = DEFAULT_MIN_COMPONENT_PIXELS,
    line_thickness_px: float = DEFAULT_LINE_THICKNESS_PX,
    reliable_length_factor: float = DEFAULT_RELIABLE_LENGTH_FACTOR,
    min_elongation_ratio: float = DEFAULT_MIN_ELONGATION_RATIO,
) -> EdgeClassification:
    """Classify one edge's overlap region from both tiles' detection masks.

    Args:
        mask_i, mask_j: full per-tile masks (0=observed, nonzero=reconstructed),
            or ``None`` if this tile has no mask at all (never grid-cleaned).
        local_i, local_j: ``(y0, y1, x0, x1)`` overlap rectangles in each
            tile's own local pixel coordinates, from ``edge_geometry.overlap_rect_local``.

    Returns:
        The overlap's classification (one of ``CATEGORIES``) plus every
        considered component's fitted angle and family, for spot-checking.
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
    components = find_components(
        binary, angle_h, angle_v, angle_tolerance, min_component_pixels,
        line_thickness_px, reliable_length_factor, min_elongation_ratio,
    )
    angles = [c.angle_deg for c in components]
    per_component_families = [c.family for c in components]

    n = len(per_component_families)
    fam_set = set(per_component_families)

    if n == 0:
        category = "none"
    elif n == 1:
        family = per_component_families[0]
        if family == "H":
            category = "horizontal_line"
        elif family == "V":
            category = "vertical_line"
        elif family == "ambiguous_shape":
            # One blob-shaped component, not elongated enough to be a simple
            # line — the expected signature of a real touching/merged
            # crossing (an L/plus shape has no single dominant direction).
            category = "both_present_merged"
        else:  # "unclear": reliable, elongated, but doesn't match either nominal angle
            category = "unclear_single_line"
    else:
        if fam_set == {"H"}:
            category = "horizontal_line"
        elif fam_set == {"V"}:
            category = "vertical_line"
        elif fam_set == {"H", "V"}:
            # Two distinct components, different families. Under
            # 8-connectivity, components that touch are merged into one —
            # so two separate components can only mean these two lines
            # don't actually touch within this overlap.
            category = "both_present_separate"
        else:
            category = "ambiguous_multi"

    return EdgeClassification(category=category, component_angles=angles, component_families=per_component_families)

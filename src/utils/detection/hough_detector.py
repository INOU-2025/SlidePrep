"""Hough-transform grid-line detectors, used as baselines against template matching.

Research-only: these are not wired into the pipeline. They take the same
binarized tile as :class:`~src.utils.detection.adaptive_detector.AdaptiveLineDetector`
(foreground black on white) and apply the same preprocessing (inversion so
grid lines become white foreground), with no extra edge detection or thinning,
so any difference in results comes from the detector itself.
"""

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

from src.utils.detection.models import Orientation

Segment = Tuple[Tuple[int, int], Tuple[int, int]]


@dataclass(frozen=True)
class HoughParams:
    """Hough detector settings. Size-dependent values are fractions of the shorter image side.

    Attributes:
        rho: Distance resolution of the accumulator, in pixels.
        theta_deg: Angle resolution of the accumulator, in degrees. Finer than
            the usual 1° because the grid is tilted by only ~2°.
        max_angle_deviation_deg: Lines further than this from horizontal or
            vertical are discarded as non-grid.
        votes_fraction: Standard Hough accumulator threshold.
        merge_rho_px: Standard Hough lines of the same orientation that cross
            the image's central row/column less than this apart are treated as
            duplicates (a thick band produces many near-parallel lines; real
            grid lines are hundreds of pixels apart).
        votes_fraction_p: Probabilistic Hough accumulator threshold.
        min_length_fraction: Minimum probabilistic Hough segment length.
        max_line_gap_px: Maximum gap bridged within one probabilistic segment.
    """

    rho: float = 1.0
    theta_deg: float = 0.25
    max_angle_deviation_deg: float = 10.0
    votes_fraction: float = 0.5
    merge_rho_px: float = 30.0
    votes_fraction_p: float = 0.1
    min_length_fraction: float = 0.1
    max_line_gap_px: int = 10


DEFAULT_PARAMS = HoughParams()


def classify_orientation(angle_deg: float, max_deviation_deg: float) -> Optional[Orientation]:
    """Classify a line direction angle as horizontal, vertical or neither.

    Args:
        angle_deg: Line direction in degrees (any range; 0 is horizontal).
        max_deviation_deg: Maximum allowed deviation from the axis.

    Returns:
        The orientation, or None if the line is too far from both axes.
    """
    angle = (angle_deg + 90.0) % 180.0 - 90.0  # normalize to [-90, 90)
    if abs(angle) <= max_deviation_deg:
        return Orientation.HORIZONTAL
    if abs(angle) >= 90.0 - max_deviation_deg:
        return Orientation.VERTICAL
    return None


def _empty_result() -> Dict[Orientation, List[Segment]]:
    return {Orientation.HORIZONTAL: [], Orientation.VERTICAL: []}


def _foreground(binary: np.ndarray) -> np.ndarray:
    """Invert the binarized tile so grid lines are white, as the template detector does."""
    return cv2.bitwise_not(binary)


def _line_direction_deg(theta: float) -> float:
    """Direction of a (rho, theta) Hough line in degrees; theta is the normal's angle."""
    return np.degrees(theta) - 90.0


def _line_position(rho: float, theta: float, orientation: Orientation,
                   shape: Tuple[int, int]) -> float:
    """Where the line crosses the image's central column (horizontal) or row (vertical)."""
    height, width = shape
    cos_t, sin_t = np.cos(theta), np.sin(theta)
    if orientation == Orientation.HORIZONTAL:
        return (rho - (width / 2) * cos_t) / sin_t
    return (rho - (height / 2) * sin_t) / cos_t


def _line_to_segment(rho: float, theta: float, shape: Tuple[int, int]) -> Optional[Segment]:
    """Clip an infinite (rho, theta) line to the image rectangle."""
    height, width = shape
    cos_t, sin_t = np.cos(theta), np.sin(theta)
    x0, y0 = rho * cos_t, rho * sin_t
    span = 2 * (height + width)
    p1 = (int(round(x0 - span * sin_t)), int(round(y0 + span * cos_t)))
    p2 = (int(round(x0 + span * sin_t)), int(round(y0 - span * cos_t)))
    inside, p1, p2 = cv2.clipLine((0, 0, width, height), p1, p2)
    return (p1, p2) if inside else None


def detect_lines_standard(
    binary: np.ndarray, params: HoughParams = DEFAULT_PARAMS
) -> Dict[Orientation, List[Segment]]:
    """Detect grid lines with the standard Hough transform (``cv2.HoughLines``).

    Lines are classified by angle and duplicates crossing the same band are
    suppressed, keeping the line with the most votes (OpenCV returns lines
    sorted by votes). Each
    kept line is returned as a segment spanning the whole image.

    Args:
        binary: Binarized tile, foreground black (0) on white (255).
        params: Detector settings.

    Returns:
        Segments per orientation.
    """
    result = _empty_result()
    shape = binary.shape[:2]
    threshold = max(1, int(params.votes_fraction * min(shape)))
    lines = cv2.HoughLines(_foreground(binary), params.rho,
                           np.radians(params.theta_deg), threshold)
    if lines is None:
        return result

    kept_positions: Dict[Orientation, List[float]] = {
        Orientation.HORIZONTAL: [], Orientation.VERTICAL: []}
    for rho, theta in lines[:, 0]:
        orientation = classify_orientation(
            _line_direction_deg(theta), params.max_angle_deviation_deg)
        if orientation is None:
            continue

        position = _line_position(rho, theta, orientation, shape)
        if any(abs(position - kept) < params.merge_rho_px for kept in kept_positions[orientation]):
            continue

        segment = _line_to_segment(rho, theta, shape)
        if segment is not None:
            kept_positions[orientation].append(position)
            result[orientation].append(segment)
    return result


def detect_lines_probabilistic(
    binary: np.ndarray, params: HoughParams = DEFAULT_PARAMS
) -> Dict[Orientation, List[Segment]]:
    """Detect grid line segments with the probabilistic Hough transform (``cv2.HoughLinesP``).

    Segments are classified by angle but not merged, so fragmentation and the
    many parallel segments produced on thick lines remain visible.

    Args:
        binary: Binarized tile, foreground black (0) on white (255).
        params: Detector settings.

    Returns:
        Segments per orientation.
    """
    result = _empty_result()
    short_side = min(binary.shape[:2])
    segments = cv2.HoughLinesP(
        _foreground(binary),
        params.rho,
        np.radians(params.theta_deg),
        max(1, int(params.votes_fraction_p * short_side)),
        minLineLength=params.min_length_fraction * short_side,
        maxLineGap=params.max_line_gap_px,
    )
    if segments is None:
        return result

    for x1, y1, x2, y2 in segments[:, 0]:
        angle = np.degrees(np.arctan2(y2 - y1, x2 - x1))
        orientation = classify_orientation(angle, params.max_angle_deviation_deg)
        if orientation is not None:
            result[orientation].append(((int(x1), int(y1)), (int(x2), int(y2))))
    return result

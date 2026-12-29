"""Tests for the Hough-transform grid line baselines."""

import cv2
import numpy as np
import pytest

from src.utils.detection.hough_detector import (
    classify_orientation,
    detect_lines_probabilistic,
    detect_lines_standard,
)
from src.utils.detection.models import Orientation

H_LINE = ((0, 120), (399, 106))  # ~-2° tilted horizontal grid line
V_X = 250  # vertical grid line column


@pytest.fixture
def grid_binary():
    """400×300 binarized tile: black grid lines on white, plus non-grid distractors.

    The blob is small enough that no chord reaches the probabilistic
    min length (0.1 × 300 = 30 px); the diagonal is too short for the
    standard threshold and too steep for either orientation.
    """
    img = np.full((300, 400), 255, dtype=np.uint8)
    cv2.line(img, H_LINE[0], H_LINE[1], 0, 12)
    cv2.line(img, (V_X, 0), (V_X, 299), 0, 12)
    cv2.circle(img, (80, 60), 10, 0, -1)  # compact blob
    cv2.line(img, (20, 200), (110, 290), 0, 6)  # 45° diagonal
    return img


def _h_line_y(x: float) -> float:
    (x1, y1), (x2, y2) = H_LINE
    return y1 + (y2 - y1) * (x - x1) / (x2 - x1)


def _midpoint(segment):
    (x1, y1), (x2, y2) = segment
    return (x1 + x2) / 2, (y1 + y2) / 2


@pytest.mark.parametrize("angle, expected", [
    (0, Orientation.HORIZONTAL),
    (-2, Orientation.HORIZONTAL),
    (9.9, Orientation.HORIZONTAL),
    (178, Orientation.HORIZONTAL),  # same direction as -2°
    (90, Orientation.VERTICAL),
    (-89, Orientation.VERTICAL),
    (80, Orientation.VERTICAL),
    (45, None),
    (79.9, None),
])
def test_classify_orientation(angle, expected):
    assert classify_orientation(angle, max_deviation_deg=10) == expected


def test_standard_finds_one_line_per_grid_line(grid_binary):
    result = detect_lines_standard(grid_binary)

    assert len(result[Orientation.HORIZONTAL]) == 1
    assert len(result[Orientation.VERTICAL]) == 1

    (x1, y1), (x2, y2) = result[Orientation.HORIZONTAL][0]
    y_at_center = y1 + (y2 - y1) * (200 - x1) / (x2 - x1)
    assert abs(y_at_center - _h_line_y(200)) <= 8

    v_mid_x, _ = _midpoint(result[Orientation.VERTICAL][0])
    assert abs(v_mid_x - V_X) <= 8


def test_probabilistic_segments_lie_on_grid_lines(grid_binary):
    result = detect_lines_probabilistic(grid_binary)

    assert result[Orientation.HORIZONTAL], "expected horizontal segments"
    assert result[Orientation.VERTICAL], "expected vertical segments"
    for segment in result[Orientation.HORIZONTAL]:
        mx, my = _midpoint(segment)
        assert abs(my - _h_line_y(mx)) <= 8, segment
    for segment in result[Orientation.VERTICAL]:
        mx, _ = _midpoint(segment)
        assert abs(mx - V_X) <= 8, segment


@pytest.mark.parametrize("detect", [detect_lines_standard, detect_lines_probabilistic])
def test_blank_tile_has_no_detections(detect):
    blank = np.full((300, 400), 255, dtype=np.uint8)
    assert detect(blank) == {Orientation.HORIZONTAL: [], Orientation.VERTICAL: []}

"""Tests for the grid detection method comparison script."""

import json
import os
from pathlib import Path

import cv2
import numpy as np
import pytest

from src.config import BinarizationConfig, GridDetectionConfig
from src.core.logger import NoOpLogger
from src.steps import BinarizationStep, GridDetectionStep
from src.utils.detection.evaluate_detection_methods import (
    AVAILABLE_METHODS,
    parse_methods,
    run_evaluation,
)

GRID_CONFIG_PATH = Path(__file__).resolve().parents[1] / "config" / "test" / "grid_detection.json"


@pytest.fixture
def steps():
    grid_cfg = GridDetectionConfig(**json.loads(GRID_CONFIG_PATH.read_text())["grid_detection"])
    return BinarizationStep(BinarizationConfig()), GridDetectionStep(grid_cfg)


@pytest.fixture
def grid_tile(tmp_path):
    """600×400 grayscale tile with a dark grid line per orientation and a mid-gray patch.

    The lines are tilted 2° in the direction of the templates generated for
    ``angles: [-2.0]``: template matching only finds lines at that tilt.
    """
    drift = np.tan(np.radians(2))
    img = np.full((400, 600), 200, dtype=np.uint8)
    img[300:360, 40:120] = 140  # mid-gray patch so multi-Otsu sees 3 classes
    cv2.line(img, (0, 140), (599, 140 + int(599 * drift)), 30, 20)
    cv2.line(img, (430, 0), (430 - int(399 * drift), 399), 30, 20)
    path = tmp_path / "tile_ch00.png"
    cv2.imwrite(str(path), img)
    return str(path)


def test_parse_methods_defaults_to_all():
    assert parse_methods(None) == list(AVAILABLE_METHODS)


def test_parse_methods_normalizes_and_dedupes():
    assert parse_methods("HOUGH_standard, template_matching,hough_standard") == [
        "hough_standard", "template_matching"]


@pytest.mark.parametrize("spec", ["bogus", "hough_standard,bogus", " , "])
def test_parse_methods_rejects_invalid(spec):
    with pytest.raises(ValueError):
        parse_methods(spec)


def test_run_evaluation_all_methods(tmp_path, grid_tile, steps):
    output_base = str(tmp_path / "out")

    stats = run_evaluation([grid_tile], list(AVAILABLE_METHODS), *steps, output_base, NoOpLogger())

    assert stats["processed"] == 1
    for method in AVAILABLE_METHODS:
        method_stats = stats["methods"][method]
        assert method_stats["success"] == 1, method
        assert method_stats["failed"] == 0, method
        assert method_stats["both_found"] == 1, method

        output_path = os.path.join(output_base, method, "tile_ch00_detection.png")
        assert method_stats["files"] == [output_path]
        overlay = cv2.imread(output_path, cv2.IMREAD_UNCHANGED)
        assert overlay.shape == (400, 600, 3)


def test_run_evaluation_skips_unreadable_image(tmp_path, steps):
    bad_path = tmp_path / "broken_ch00.png"
    bad_path.write_bytes(b"not an image")

    stats = run_evaluation(
        [str(bad_path)], ["hough_standard"], *steps, str(tmp_path / "out"), NoOpLogger())

    assert stats["processed"] == 0
    assert stats["methods"]["hough_standard"]["success"] == 0

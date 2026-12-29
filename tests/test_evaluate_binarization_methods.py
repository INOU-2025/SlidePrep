"""Tests for the binarization method comparison script."""

import os

import cv2
import numpy as np
import pytest

from src.core.logger import NoOpLogger
from src.utils.binarization import ThresholdMethod
from src.utils.binarization.evaluate_binarization_methods import (
    method_output_dir,
    parse_methods,
    run_evaluation,
)
from src.utils.image_utils import find_images


def test_parse_methods_defaults_to_all():
    assert parse_methods(None) == list(ThresholdMethod)


def test_parse_methods_normalizes_and_dedupes():
    assert parse_methods("OTSU, adaptive,otsu") == [
        ThresholdMethod.OTSU, ThresholdMethod.ADAPTIVE]


@pytest.mark.parametrize("spec", ["bogus", "otsu,bogus", " , "])
def test_parse_methods_rejects_invalid(spec):
    with pytest.raises(ValueError):
        parse_methods(spec)


def test_find_images_applies_suffix_filter(tmp_path, multilevel_gray_image):
    for name in ("a_ch00.png", "a_ch01.png"):
        cv2.imwrite(str(tmp_path / name), multilevel_gray_image)
    (tmp_path / "notes_ch00.txt").write_text("x")
    images = find_images(str(tmp_path), "_ch00")
    assert [os.path.basename(p) for p in images] == ["a_ch00.png"]


def test_run_evaluation_all_methods(tmp_path, multilevel_gray_image):
    image_path = tmp_path / "tile_ch00.png"
    cv2.imwrite(str(image_path), multilevel_gray_image)
    output_base = str(tmp_path / "out")
    methods = list(ThresholdMethod)

    stats = run_evaluation([str(image_path)], methods, output_base, NoOpLogger())

    assert stats["processed"] == 1
    for method in methods:
        method_stats = stats["methods"][method.value]
        assert method_stats["success"] == 1, method.value
        assert method_stats["failed"] == 0, method.value

        output_path = os.path.join(
            method_output_dir(output_base, method), "tile_ch00_binarized.png")
        assert method_stats["files"] == [output_path]
        result = cv2.imread(output_path, cv2.IMREAD_GRAYSCALE)
        assert result.shape == multilevel_gray_image.shape
        assert set(result.flatten().tolist()).issubset({0, 255})


@pytest.mark.parametrize("method", list(ThresholdMethod), ids=lambda m: m.value)
def test_run_evaluation_marks_foreground_black(tmp_path, method):
    """Every method outputs a dark grid-like line as black on a white background.

    The line is 8 px thick: thinner than adaptive's 11 px block (a wider uniform
    region would have a white interior) and elongated, so combined_differential
    does not remove it as a compact "spurious" element.
    """
    img = np.full((96, 96), 220, dtype=np.uint8)
    img[60:80, 10:30] = 150  # mid-gray patch so multi-Otsu sees 3 classes
    img[40:48, :] = 20  # dark horizontal grid line
    image_path = tmp_path / "tile_ch00.png"
    cv2.imwrite(str(image_path), img)
    output_base = str(tmp_path / "out")

    run_evaluation([str(image_path)], [method], output_base, NoOpLogger())

    result = cv2.imread(os.path.join(
        method_output_dir(output_base, method), "tile_ch00_binarized.png"), cv2.IMREAD_GRAYSCALE)
    assert np.all(result[42:46, 20:76] == 0), "dark line should be black"
    assert result[2:20, 2:20].mean() > 127, "bright background should be mostly white"


def test_run_evaluation_skips_unreadable_image(tmp_path):
    bad_path = tmp_path / "broken_ch00.png"
    bad_path.write_bytes(b"not an image")

    stats = run_evaluation(
        [str(bad_path)], [ThresholdMethod.OTSU], str(tmp_path / "out"), NoOpLogger())

    assert stats["processed"] == 0
    assert stats["methods"]["otsu"] == {"success": 0, "failed": 0, "files": []}

"""Tests for per-stage detector intermediates and the stage figure tooling."""

import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from src.config import BinarizationConfig, GridDetectionConfig
from src.core.logger import NoOpLogger
from src.steps import BinarizationStep
from src.utils.debug.strategy_stage_drawer import StrategyStageDrawer
from src.utils.detection.adaptive_detector import AdaptiveLineDetector
from src.utils.detection.models import DetectionStrategy, Orientation
from src.utils.detection.visualize_detection_strategies import (
    STAGES,
    build_stage_info,
    pipeline_status,
    run_visualization,
    select_tiles,
)

GRID_CONFIG_PATH = Path(__file__).resolve().parents[1] / "config" / "test" / "grid_detection.json"


@pytest.fixture
def grid_cfg():
    return GridDetectionConfig(**json.loads(GRID_CONFIG_PATH.read_text())["grid_detection"])


@pytest.fixture
def stub_tile():
    """600×400 grayscale tile: a full vertical grid line and a short horizontal stub at the top edge.

    Both are tilted 2° like the templates for ``angles: [-2.0]``. The vertical
    line is found by the global stage; the stub (120 px long, 7 px thick, near
    the top border) is too small for the 300×20 global template and is found
    by the 30 px edge-strip stage.
    """
    drift = np.tan(np.radians(2))
    img = np.full((400, 600), 200, dtype=np.uint8)
    img[300:360, 40:120] = 140  # mid-gray patch so multi-Otsu sees 3 classes
    cv2.line(img, (430, 0), (430 - int(399 * drift), 399), 30, 20)
    cv2.line(img, (20, 10), (140, 10 + int(120 * drift)), 30, 7)
    return img


@pytest.fixture
def stub_binary(stub_tile):
    return BinarizationStep(BinarizationConfig()).run(stub_tile).to_array()


def _contours_equal(a, b):
    return len(a) == len(b) and all(
        np.array_equal(x["contour"], y["contour"]) and x["zone"] == y["zone"] for x, y in zip(a, b))


def test_detect_lines_uses_global_then_edge_strip(grid_cfg, stub_binary):
    strategies = AdaptiveLineDetector(grid_cfg).detect_lines(stub_binary)["strategies"]

    assert strategies[Orientation.VERTICAL] == DetectionStrategy.GENERAL
    assert strategies[Orientation.HORIZONTAL] == DetectionStrategy.THICK_BORDER


@pytest.mark.parametrize("strategy", list(DetectionStrategy), ids=lambda s: s.value)
@pytest.mark.parametrize("orientation", list(Orientation), ids=lambda o: o.value)
def test_stages_partition_candidates(grid_cfg, stub_binary, strategy, orientation):
    detector = AdaptiveLineDetector(grid_cfg)
    stages = detector.detect_single_orientation_stages(stub_binary, strategy, orientation)

    assert _contours_equal(stages.final,
                           detector._detect_single_orientation(stub_binary, strategy, orientation))
    assert (len(stages.rejected_area) + len(stages.rejected_zone) + len(stages.final)
            == len(stages.candidates))
    if strategy == DetectionStrategy.GENERAL:
        assert stages.rejected_zone == []
    assert stages.mask.shape == stub_binary.shape


def test_pipeline_status_follows_fallback_order():
    used = {Orientation.HORIZONTAL: DetectionStrategy.THICK_BORDER,
            Orientation.VERTICAL: DetectionStrategy.GENERAL}

    stage2 = pipeline_status(used, 2)
    assert stage2[Orientation.HORIZONTAL].ran and stage2[Orientation.HORIZONTAL].found_stage == 2
    assert not stage2[Orientation.VERTICAL].ran and stage2[Orientation.VERTICAL].found_stage == 1

    stage3 = pipeline_status({Orientation.HORIZONTAL: None, Orientation.VERTICAL: None}, 3)
    assert all(s.ran and s.found_stage is None for s in stage3.values())


def test_select_tiles_filters_by_fragment():
    images = ["/x/TileScan_001_s003_ch00.jpg", "/x/TileScan_001_s113_ch00.jpg"]
    assert select_tiles(images, None) == images
    assert select_tiles(images, "s113_, s999") == ["/x/TileScan_001_s113_ch00.jpg"]


def test_drawer_adds_header_above_tile(grid_cfg, stub_tile, stub_binary):
    detector = AdaptiveLineDetector(grid_cfg)
    number, strategy, title, _ = STAGES[1]
    info = build_stage_info(grid_cfg, detector, number, strategy, title)
    info.status = pipeline_status(detector.detect_lines(stub_binary)["strategies"], number)
    stages = {o: detector.detect_single_orientation_stages(stub_binary, strategy, o)
              for o in Orientation}

    figure = StrategyStageDrawer().draw(stub_tile, stages, info)

    assert figure.ndim == 3 and figure.shape[1] == stub_tile.shape[1]
    assert figure.shape[0] > stub_tile.shape[0]


def test_run_visualization_writes_three_stage_images(tmp_path, grid_cfg, stub_tile):
    path = tmp_path / "tile_ch00.png"
    cv2.imwrite(str(path), stub_tile)
    output_base = tmp_path / "out"

    stats = run_visualization([str(path)], BinarizationConfig(), grid_cfg, str(output_base), NoOpLogger())

    assert stats["processed"] == 1 and stats["failed"] == 0
    assert stats["stages"][1]["added"] == {"horizontal": 0, "vertical": 1}
    assert stats["stages"][2]["added"] == {"horizontal": 1, "vertical": 0}
    assert stats["stages"][3]["ran"] == {"horizontal": 0, "vertical": 0}
    written = sorted(p.relative_to(output_base).as_posix() for p in output_base.rglob("*.png"))
    assert written == [
        "1_global/tile_ch00_1_global.png",
        "2_edge_strip_30px/tile_ch00_2_edge_strip.png",
        "3_edge_strip_20px/tile_ch00_3_narrow_edge_strip.png",
    ]

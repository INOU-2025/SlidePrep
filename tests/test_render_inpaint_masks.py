"""Tests for the post-refinement mask rendering script."""

import json
from pathlib import Path

import cv2
import numpy as np

from src.core.pipeline_service import PipelineService
from src.utils.detection.render_inpaint_masks import (
    PIPELINE_STEPS,
    build_mask_pipeline,
    draw_overlay,
    record_step_outputs,
)

# Production-style config: has binarization, grid_detection and grid_refinement
# (its classifier model_path is relative to the repo root, where pytest runs).
CONFIG_PATH = Path(__file__).resolve().parents[1] / "config" / "benchmark_sample.json"


def _grid_tile():
    """600×400 grayscale tile with one dark grid line per orientation, tilted like the templates."""
    drift = np.tan(np.radians(2))
    img = np.full((400, 600), 200, dtype=np.uint8)
    img[300:360, 40:120] = 140  # mid-gray patch so multi-Otsu sees 3 classes
    cv2.line(img, (0, 140), (599, 140 + int(599 * drift)), 30, 20)
    cv2.line(img, (430, 0), (430 - int(399 * drift), 399), 30, 20)
    return img


def test_mask_pipeline_records_every_step_and_returns_mask(tmp_path):
    cfg = json.loads(CONFIG_PATH.read_text())
    cfg["general"]["output_path"] = str(tmp_path)
    cfg["log"]["log_to_file"] = False
    config_path = tmp_path / "config.json"
    config_path.write_text(json.dumps(cfg))

    service = PipelineService(str(config_path), pipeline_factory=build_mask_pipeline)
    outputs = record_step_outputs(service.pipeline)
    gray = _grid_tile()

    result = service.run(gray)

    assert [s.name for s in service.pipeline.steps] == list(PIPELINE_STEPS)
    assert list(outputs) == list(PIPELINE_STEPS)
    mask = result.to_array()
    assert mask.shape == gray.shape and mask.dtype == np.uint8
    assert set(np.unique(mask).tolist()) == {0, 255}
    assert np.array_equal(mask, service.context.inpaint_mask)

    overlay = draw_overlay(gray, mask, outputs["grid_detection"].data,
                           outputs["grid_refinement"].data, service.config.grid_refinement_config)
    assert overlay.ndim == 3 and overlay.shape[1] == gray.shape[1]
    assert overlay.shape[0] > gray.shape[0]

"""CLI script that renders the inpainting mask produced after grid refinement for each tile.

Runs the production pipeline up to mask creation (binarization → grid
detection → grid refinement → mask creation) through ``PipelineService``,
recording each step's output on the way, and writes per tile:

- ``masks/<tile>_mask.png``: the exact binary mask handed to inpainting;
- ``overlays/<tile>_mask_overlay.png``: the tile with the mask in red, the
  refined contours outlined, the raw detections (before refinement) as thin
  boxes, and a header with the refinement settings and counts.

Usage:
    python src/utils/detection/render_inpaint_masks.py <config> [--tiles s452_]
"""

import argparse
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

import cv2
import numpy as np

# Ensure project root is on path
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from src.core.pipeline import Pipeline
from src.utils.detection.models import Orientation
from src.utils.detection.visualize_detection_strategies import select_tiles
from src.utils.image_utils import find_images

PIPELINE_STEPS = ("binarization", "grid_detection", "grid_refinement", "mask_creation")

# BGR; detection colors match DetectionDrawer
ORIENTATION_COLORS = {Orientation.HORIZONTAL: (255, 0, 0), Orientation.VERTICAL: (0, 255, 0)}
MASK_COLOR = (0, 0, 255)
TEXT_COLOR = (20, 20, 20)
FONT = cv2.FONT_HERSHEY_SIMPLEX
LINE_HEIGHT = 28
HEADER_PAD = 12


def build_mask_pipeline(config: Any, container: Any) -> Pipeline:
    """The default pipeline's steps up to and including mask creation (no inpainting)."""
    from src.steps import BinarizationStep, GridDetectionStep, GridRefinementStep, MaskCreationStep
    steps = [
        BinarizationStep(config=config.binarization_config),
        GridDetectionStep(config=config.grid_detection_config),
        GridRefinementStep(config.grid_refinement_config),
        MaskCreationStep(),
    ]
    return Pipeline(steps, container)


def record_step_outputs(pipeline: Pipeline) -> Dict[str, Any]:
    """Wrap each step's run so its StepResult is stored by step name; returns the store."""
    outputs: Dict[str, Any] = {}
    for step in pipeline.steps:
        def recording_run(data: Any, _run=step.run, _name=step.name) -> Any:
            result = _run(data)
            outputs[_name] = result
            return result
        step.run = recording_run
    return outputs


def _box(contour: Any) -> np.ndarray:
    return cv2.boxPoints(cv2.minAreaRect(np.asarray(contour, dtype=np.float32))).astype(np.intp)


def _count(results: Optional[Dict[str, Any]]) -> Dict[Orientation, int]:
    detections = (results or {}).get("detections", {})
    return {o: len(detections.get(o, [])) for o in Orientation}


def draw_overlay(gray: np.ndarray, mask: np.ndarray, detected: Optional[Dict[str, Any]],
                 refined: Optional[Dict[str, Any]], refinement_cfg: Any) -> np.ndarray:
    """Tile with mask (red), refined outlines, raw detections and a settings/counts header."""
    base = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    on = mask > 0
    if on.any():
        base[on] = (0.45 * np.array(MASK_COLOR) + 0.55 * base[on]).astype(np.uint8)

    for orientation, items in (detected or {}).get("detections", {}).items():
        for item in items:
            cv2.drawContours(base, [_box(item["contour"])], 0, ORIENTATION_COLORS[orientation], 1)
    for items in (refined or {}).get("detections", {}).values():
        for item in items:
            cv2.drawContours(base, [_box(item["contour"])], 0, MASK_COLOR, 2)

    angles = refinement_cfg.target_inclination_angles
    strategies = (detected or {}).get("strategies", {})
    n_det, n_ref = _count(detected), _count(refined)
    lines = [
        ("Grid refinement + mask creation", 0.8, 2, TEXT_COLOR),
        (f"target thickness {refinement_cfg.target_thickness} px (bias {refinement_cfg.thickness_bias:g}) | "
         f"target angles H {angles.get('horizontal')} deg, V {angles.get('vertical')} deg "
         f"(tol {angles.get('tolerance')}) | classifier threshold {refinement_cfg.classifier.threshold}",
         0.55, 1, TEXT_COLOR),
    ]
    for o in Orientation:
        strategy = strategies.get(o)
        lines.append((f"{o.value.capitalize()}: {n_det[o]} detected "
                      f"({strategy.value if strategy else 'none'}) -> {n_ref[o]} after refinement",
                      0.55, 1, tuple(int(c * 0.75) for c in ORIENTATION_COLORS[o])))
    lines.append((f"mask: {100 * on.mean():.2f}% of tile | red fill = mask, red outline = refined contour, "
                  "thin blue/green = detection before refinement", 0.5, 1, (90, 90, 90)))

    header = np.full((HEADER_PAD * 2 + LINE_HEIGHT * len(lines), base.shape[1], 3), 255, np.uint8)
    for i, (text, scale, weight, color) in enumerate(lines):
        cv2.putText(header, text, (HEADER_PAD, HEADER_PAD + LINE_HEIGHT * (i + 1) - 8),
                    FONT, scale, color, weight, cv2.LINE_AA)
    return np.vstack([header, base])


def render_masks(config_path: str, tiles: Optional[str]) -> Optional[str]:
    """Run the pipeline up to mask creation on the configured tiles and write masks and overlays.

    Returns:
        The output folder, or None if the run could not start.
    """
    from src.core.pipeline_service import PipelineService

    service = PipelineService(config_path, pipeline_factory=build_mask_pipeline)
    cfg, logger = service.config, service.logger
    outputs = record_step_outputs(service.pipeline)

    input_folder = cfg.general_config.input_path
    if not input_folder or not os.path.exists(input_folder):
        logger.error(f"Input folder not found: {input_folder!r}")
        return None
    images = select_tiles(find_images(input_folder, cfg.general_config.suffix_filter), tiles)
    if not images:
        logger.error(f"No matching images in {input_folder} (tiles {tiles!r})")
        return None

    output_base = cfg.debug_config.path
    if not output_base:
        logger.error("debug_config.path must be specified in config")
        return None
    mask_dir, overlay_dir = os.path.join(output_base, "masks"), os.path.join(output_base, "overlays")
    os.makedirs(mask_dir, exist_ok=True)
    os.makedirs(overlay_dir, exist_ok=True)
    logger.info(f"Rendering masks for {len(images)} images from {input_folder} into {output_base}")

    done = failed = empty = 0
    coverage: List[float] = []
    for image_path in images:
        fname = os.path.basename(image_path)
        base_name = os.path.splitext(fname)[0]
        gray = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
        if gray is None:
            logger.warning(f"Could not load image: {fname}")
            continue

        outputs.clear()
        result = service.run(gray, image_path=image_path)
        mask = result.to_array() if result is not None else None
        if mask is None:
            failed += 1
            logger.error(f"{fname}: pipeline failed before mask creation "
                         f"(completed: {', '.join(outputs) or 'none'})")
            continue

        detected = outputs["grid_detection"].data
        refined = outputs["grid_refinement"].data
        cv2.imwrite(os.path.join(mask_dir, f"{base_name}_mask.png"), mask)
        cv2.imwrite(os.path.join(overlay_dir, f"{base_name}_mask_overlay.png"),
                    draw_overlay(gray, mask, detected, refined, cfg.grid_refinement_config))

        done += 1
        pct = 100 * float((mask > 0).mean())
        coverage.append(pct)
        empty += int(pct == 0)
        n_det, n_ref = _count(detected), _count(refined)
        logger.info(f"{fname}: detected H{n_det[Orientation.HORIZONTAL]}/V{n_det[Orientation.VERTICAL]} -> "
                    f"refined H{n_ref[Orientation.HORIZONTAL]}/V{n_ref[Orientation.VERTICAL]}, "
                    f"mask {pct:.2f}%")

    service.log_step_summaries()
    logger.info(f"\n{'='*60}\nMASK RENDERING SUMMARY\n{'='*60}")
    logger.info(f"Tiles rendered: {done}, failed: {failed}, empty masks: {empty}")
    if coverage:
        logger.info(f"Mask coverage: mean {np.mean(coverage):.2f}%, median {np.median(coverage):.2f}%, "
                    f"max {np.max(coverage):.2f}%")
    return output_base


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Render the post-refinement inpainting mask for each tile")
    parser.add_argument("config", help="Path to config file")
    parser.add_argument("--tiles", default=None,
                        help="Comma-separated filename fragments to select tiles (default: all)")
    args = parser.parse_args()

    output_dir = render_masks(args.config, args.tiles)
    if output_dir:
        print(f"Done. Results in {output_dir} (see the log for the summary)")
    else:
        print("Run did not start; see the log for details", file=sys.stderr)
        sys.exit(1)

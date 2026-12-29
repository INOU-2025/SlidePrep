"""CLI script that renders the three template-matching detection stages for each tile.

For every tile it writes one image per stage of ``AdaptiveLineDetector``:
global search (``general``), edge-strip search (``thick_border``) and narrower
edge-strip search (``thin_border``). Each image shows the stage's search
region, raw template matches, rejected candidates and kept detections, with
the stage's config values and what it added in the pipeline in a header.

Usage:
    python src/utils/detection/visualize_detection_strategies.py <config> [--tiles s003,s113]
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

from src.config import BinarizationConfig, GridDetectionConfig
from src.steps import BinarizationStep
from src.utils.debug.strategy_stage_drawer import OrientationStatus, StageInfo, StrategyStageDrawer
from src.utils.detection.adaptive_detector import AdaptiveLineDetector
from src.utils.detection.models import DetectionStrategy, Orientation
from src.utils.detection.template_utils import generate_blurred_template
from src.utils.image_utils import find_images, get_supported_image_patterns

# (stage number, strategy, title, file suffix)
STAGES = (
    (1, DetectionStrategy.GENERAL, "Global search", "1_global"),
    (2, DetectionStrategy.THICK_BORDER, "Edge-strip search", "2_edge_strip"),
    (3, DetectionStrategy.THIN_BORDER, "Narrower edge-strip search", "3_narrow_edge_strip"),
)
STAGE_NUMBER = {strategy: number for number, strategy, _, _ in STAGES}


def stage_folder(number: int, strategy_config: Dict[str, Any]) -> str:
    """Folder name for a stage, e.g. ``1_global`` or ``2_edge_strip_30px``."""
    if number == 1:
        return "1_global"
    return f"{number}_edge_strip_{strategy_config['border_thickness']}px"


def select_tiles(images: List[str], spec: Optional[str]) -> List[str]:
    """Keep images whose filename contains any comma-separated token in spec (all if None)."""
    if not spec:
        return images
    tokens = [t.strip() for t in spec.split(",") if t.strip()]
    return [p for p in images if any(t in os.path.basename(p) for t in tokens)]


def pipeline_status(strategies_used: Dict[Orientation, Optional[DetectionStrategy]],
                    stage_number: int) -> Dict[Orientation, OrientationStatus]:
    """Whether the pipeline ran stage_number for each orientation, given where it found it.

    A stage runs for an orientation only if no earlier stage found it.
    """
    status = {}
    for orientation in Orientation:
        strategy = strategies_used.get(orientation)
        found = STAGE_NUMBER[strategy] if strategy else None
        status[orientation] = OrientationStatus(ran=found is None or found >= stage_number,
                                                found_stage=found)
    return status


def build_stage_info(grid_cfg: GridDetectionConfig, detector: AdaptiveLineDetector,
                     number: int, strategy: DetectionStrategy, title: str) -> StageInfo:
    """Collect the stage's config values, templates and drawing offsets."""
    cfg = detector.configs[strategy]
    templates = {o: [generate_blurred_template(cfg["template_length"], cfg["thickness"], a, o.value)
                     for a in grid_cfg.angles]
                 for o in Orientation}
    offsets = {
        Orientation.HORIZONTAL: (cfg["template_length"] // 2, cfg["thickness"] // 2),
        Orientation.VERTICAL: (cfg["thickness"] // 2, cfg["template_length"] // 2),
    }
    return StageInfo(
        number=number, title=title, strategy=strategy.value,
        template_length=cfg["template_length"], thickness=cfg["thickness"],
        angles=list(grid_cfg.angles), match_threshold=grid_cfg.threshold,
        min_area=cfg["min_contour_area"],
        border_thickness=None if strategy == DetectionStrategy.GENERAL else cfg["border_thickness"],
        templates=templates, offsets=offsets,
    )


def run_visualization(images: List[str], binarization_cfg: BinarizationConfig,
                      grid_cfg: GridDetectionConfig, output_base: str, logger: Any,
                      container: Any = None) -> Dict[str, Any]:
    """Render the three stage images for every tile.

    Args:
        container: Optional app container; when given, the binarization
            step logs through it instead of printing to stdout.

    Returns:
        Dict with ``processed`` (tiles rendered), ``failed`` and per-stage
        ``stages`` stats: per-orientation ``ran``/``added`` tile counts, totals
        of ``candidates``/``rejected_area``/``rejected_zone``/``kept``, and
        ``missing`` (orientations not found by any stage).
    """
    binarizer = BinarizationStep(binarization_cfg)
    binarizer.container = container
    detector = AdaptiveLineDetector(grid_cfg)
    drawer = StrategyStageDrawer()
    infos = [build_stage_info(grid_cfg, detector, n, s, t) for n, s, t, _ in STAGES]

    folders = {}
    for (number, strategy, _, _), info in zip(STAGES, infos):
        folders[number] = os.path.join(output_base, stage_folder(number, detector.configs[strategy]))
        os.makedirs(folders[number], exist_ok=True)
        logger.info(f"Created output directory: {folders[number]}")

    stats: Dict[str, Any] = {
        "processed": 0, "failed": 0,
        "missing": {o.value: 0 for o in Orientation},
        "stages": {n: {"ran": {o.value: 0 for o in Orientation}, "added": {o.value: 0 for o in Orientation},
                       "candidates": 0, "rejected_area": 0, "rejected_zone": 0, "kept": 0}
                   for n, _, _, _ in STAGES},
    }

    for image_path in images:
        fname = os.path.basename(image_path)
        base_name = os.path.splitext(fname)[0]

        gray = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
        if gray is None:
            logger.warning(f"Could not load image: {fname}")
            continue

        try:
            binary = binarizer.run(gray).to_array()
            strategies_used = detector.detect_lines(binary)["strategies"]
            outcome = []
            for (number, strategy, _, suffix), info in zip(STAGES, infos):
                stages = {o: detector.detect_single_orientation_stages(binary, strategy, o)
                          for o in Orientation}
                info.status = pipeline_status(strategies_used, number)

                figure = drawer.draw(gray, stages, info)
                output_path = os.path.join(folders[number], f"{base_name}_{suffix}.png")
                if not cv2.imwrite(output_path, figure):
                    raise IOError(f"Could not write {output_path}")

                stage_stats = stats["stages"][number]
                for o, st in stages.items():
                    stage_stats["candidates"] += len(st.candidates)
                    stage_stats["rejected_area"] += len(st.rejected_area)
                    stage_stats["rejected_zone"] += len(st.rejected_zone)
                    stage_stats["kept"] += len(st.final)
                    if info.status[o].ran:
                        stage_stats["ran"][o.value] += 1
                    if info.status[o].found_stage == number:
                        stage_stats["added"][o.value] += 1

            for o in Orientation:
                strategy = strategies_used.get(o)
                outcome.append(f"{o.value}: {strategy.value if strategy else 'missing'}")
                if strategy is None:
                    stats["missing"][o.value] += 1
            stats["processed"] += 1
            logger.info(f"{fname}: {', '.join(outcome)}")
        except Exception as e:
            stats["failed"] += 1
            logger.error(f"{fname}: Error - {e}")

    return stats


def log_summary(stats: Dict[str, Any], output_base: str, logger: Any) -> None:
    """Log per-stage run/added counts and filter statistics."""
    n = stats["processed"]
    logger.info(f"\n{'='*60}")
    logger.info("DETECTION STAGE SUMMARY")
    logger.info(f"{'='*60}")
    logger.info(f"Output folder: {output_base}")
    logger.info(f"Tiles rendered: {n} (failed: {stats['failed']})")
    logger.info("")
    for number, strategy, title, _ in STAGES:
        s = stats["stages"][number]
        logger.info(f"Stage {number} - {title} ({strategy.value}):")
        for o in Orientation:
            logger.info(f"  {o.value}: ran on {s['ran'][o.value]}/{n} tiles, "
                        f"added detections on {s['added'][o.value]}")
        if n:
            logger.info(
                f"  per tile (both orientations, whether or not the pipeline ran it): "
                f"{s['candidates'] / n:.1f} match regions, {s['rejected_area'] / n:.1f} too small, "
                f"{s['rejected_zone'] / n:.1f} outside strip, {s['kept'] / n:.1f} kept")
        logger.info("")
    logger.info("Missing after all stages: " +
                ", ".join(f"{o}: {c}/{n}" for o, c in stats["missing"].items()))


def visualize_detection_strategies(config_path: str, tiles: Optional[str]) -> Optional[str]:
    """Render stage figures for the configured input folder.

    Args:
        config_path: Path to the JSON/YAML config (``general.input_path``,
            ``general.suffix_filter``, the debug output path and the
            ``binarization`` and ``grid_detection`` sections are used).
        tiles: Optional comma-separated filename fragments selecting tiles.

    Returns:
        The output folder, or None if the run could not start.
    """
    from src.core.bootstrap import bootstrap

    container = bootstrap(config_path)
    cfg = container.resolve("config")
    logger = container.resolve("logger")

    input_folder = cfg.general_config.input_path
    suffix_filter = cfg.general_config.suffix_filter

    if not input_folder or not os.path.exists(input_folder):
        logger.error(f"Input folder not found: {input_folder!r}")
        return None
    if cfg.grid_detection_config is None:
        logger.error("grid_detection section must be specified in config")
        return None

    images = select_tiles(find_images(input_folder, suffix_filter), tiles)
    if not images:
        logger.error(f"No matching images in {input_folder} "
                     f"(suffix '{suffix_filter}', tiles {tiles!r}; "
                     f"formats: {', '.join(get_supported_image_patterns())})")
        return None
    logger.info(f"Found {len(images)} images to process in {input_folder}")

    output_base = cfg.debug_config.path
    if not output_base:
        logger.error("debug_config.path must be specified in config")
        return None
    logger.info(f"Output will be saved to: {output_base}")

    stats = run_visualization(images, cfg.binarization_config, cfg.grid_detection_config,
                              output_base, logger, container=container)
    log_summary(stats, output_base, logger)
    return output_base


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Render the three grid detection stages for each tile")
    parser.add_argument("config", help="Path to config file")
    parser.add_argument("--tiles", default=None,
                        help="Comma-separated filename fragments to select tiles (default: all)")
    args = parser.parse_args()

    output_dir = visualize_detection_strategies(args.config, args.tiles)
    if output_dir:
        print(f"Done. Results in {output_dir} (see the log for the summary)")
    else:
        print("Run did not start; see the log for details", file=sys.stderr)
        sys.exit(1)

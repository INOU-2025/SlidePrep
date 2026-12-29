"""CLI script for comparing grid detection methods on a directory of images.

Runs the pipeline's template-matching detector (``GridDetectionStep``) and two
Hough-transform baselines (standard and probabilistic, see
:mod:`src.utils.detection.hough_detector`) on the same binarized tile, and
writes one overlay PNG per image into a folder per method for visual
side-by-side comparison.

Usage:
    python src/utils/detection/evaluate_detection_methods.py <config> [--methods hough_standard,hough_probabilistic]
"""

import argparse
import os
import sys
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import cv2
import numpy as np

# Ensure project root is on path
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from src.steps import BinarizationStep, GridDetectionStep
from src.utils.debug.detection_drawer import DetectionDrawer
from src.utils.debug.hough_drawer import HoughDrawer
from src.utils.detection.hough_detector import detect_lines_probabilistic, detect_lines_standard
from src.utils.detection.models import Orientation
from src.utils.image_utils import find_images, get_supported_image_patterns

TEMPLATE_MATCHING = "template_matching"
HOUGH_STANDARD = "hough_standard"
HOUGH_PROBABILISTIC = "hough_probabilistic"
AVAILABLE_METHODS = (TEMPLATE_MATCHING, HOUGH_STANDARD, HOUGH_PROBABILISTIC)

# Detection: (grayscale tile, binarized tile) -> (overlay image, {orientation: line count})
DetectFn = Callable[[np.ndarray, np.ndarray], Tuple[np.ndarray, Dict[Orientation, int]]]


def parse_methods(spec: Optional[str]) -> List[str]:
    """Parse a comma-separated list of method names.

    Args:
        spec: Comma-separated method names (case-insensitive), or None for all methods.

    Returns:
        Requested methods in order, without duplicates.

    Raises:
        ValueError: If a name is unknown or no name is given.
    """
    if spec is None:
        return list(AVAILABLE_METHODS)

    methods: List[str] = []
    for name in spec.split(","):
        name = name.strip().lower()
        if not name:
            continue
        if name not in AVAILABLE_METHODS:
            raise ValueError(
                f"Unknown detection method: '{name}'. Valid methods: {', '.join(AVAILABLE_METHODS)}"
            )
        if name not in methods:
            methods.append(name)

    if not methods:
        raise ValueError(f"No methods given. Valid methods: {', '.join(AVAILABLE_METHODS)}")
    return methods


def build_detectors(detection_step: GridDetectionStep) -> Dict[str, DetectFn]:
    """Return a detect-and-draw function for every available method."""
    detection_drawer = DetectionDrawer()
    hough_drawer = HoughDrawer()

    def template_matching(gray: np.ndarray, binary: np.ndarray):
        result = detection_step.run(binary)
        if result.data is None:
            raise RuntimeError("GridDetectionStep returned no data")
        detections = result.data["detections"]
        counts = {o: len(detections.get(o, [])) for o in Orientation}
        return detection_drawer.draw(gray, result.data, result.metadata), counts

    def hough(detect: Callable) -> DetectFn:
        def run(gray: np.ndarray, binary: np.ndarray):
            segments = detect(binary)
            return hough_drawer.draw(gray, segments), {o: len(segments[o]) for o in Orientation}
        return run

    return {
        TEMPLATE_MATCHING: template_matching,
        HOUGH_STANDARD: hough(detect_lines_standard),
        HOUGH_PROBABILISTIC: hough(detect_lines_probabilistic),
    }


def run_evaluation(
    images: List[str],
    methods: List[str],
    binarization_step: BinarizationStep,
    detection_step: GridDetectionStep,
    output_base: str,
    logger: Any,
) -> Dict[str, Any]:
    """Binarize every image once, run every method on it and save the overlays as PNGs.

    Args:
        images: Paths of the images to process.
        methods: Method names to run (see ``AVAILABLE_METHODS``).
        binarization_step: Pipeline binarization step producing the shared input.
        detection_step: Pipeline grid detection step used for template matching.
        output_base: Root folder; each method writes to ``<output_base>/<method>``.
        logger: Logger exposing info/warning/error/debug.

    Returns:
        Dict with ``processed`` (images binarized) and ``methods`` (per-method
        ``success``/``failed`` counts, ``both_found`` count, per-tile
        ``counts`` per orientation and ``ms`` timings, written ``files``).
    """
    detectors = build_detectors(detection_step)

    for method in methods:
        method_dir = os.path.join(output_base, method)
        os.makedirs(method_dir, exist_ok=True)
        logger.info(f"Created output directory: {method_dir}")

    stats: Dict[str, Any] = {
        "processed": 0,
        "methods": {m: {"success": 0, "failed": 0, "both_found": 0,
                        "horizontal": [], "vertical": [], "ms": [], "files": []}
                    for m in methods},
    }

    for image_path in images:
        fname = os.path.basename(image_path)
        base_name = os.path.splitext(fname)[0]

        gray = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
        if gray is None:
            logger.warning(f"Could not load image: {fname}")
            continue

        try:
            binary = binarization_step.run(gray).to_array()
        except Exception as e:
            logger.error(f"Binarization failed for {fname}: {e}")
            continue

        logger.info(f"\nProcessing {fname} ({gray.shape[1]}x{gray.shape[0]})")
        stats["processed"] += 1

        for method in methods:
            method_stats = stats["methods"][method]
            try:
                start = time.perf_counter()
                overlay, counts = detectors[method](gray, binary)
                elapsed_ms = (time.perf_counter() - start) * 1000

                output_path = os.path.join(output_base, method, f"{base_name}_detection.png")
                if not cv2.imwrite(output_path, overlay):
                    raise IOError(f"Could not write {output_path}")

                n_h, n_v = counts[Orientation.HORIZONTAL], counts[Orientation.VERTICAL]
                method_stats["success"] += 1
                method_stats["both_found"] += int(n_h > 0 and n_v > 0)
                method_stats["horizontal"].append(n_h)
                method_stats["vertical"].append(n_v)
                method_stats["ms"].append(elapsed_ms)
                method_stats["files"].append(output_path)
                logger.info(
                    f"  ✓ {method}: {n_h} horizontal, {n_v} vertical, {elapsed_ms:.0f} ms → {output_path}")
            except Exception as e:
                method_stats["failed"] += 1
                logger.error(f"  ✗ {method}: Error - {e}")

    return stats


def log_summary(stats: Dict[str, Any], input_folder: str, output_base: str, logger: Any) -> None:
    """Log the batch processing summary for all methods."""
    total_processed = stats["processed"]

    logger.info(f"\n{'='*60}")
    logger.info("GRID DETECTION COMPARISON SUMMARY")
    logger.info(f"{'='*60}")
    logger.info(f"Input folder: {input_folder}")
    logger.info(f"Output folder: {output_base}")
    logger.info(f"Images processed: {total_processed}")
    logger.info("")

    for method, method_stats in stats["methods"].items():
        success = method_stats["success"]
        success_rate = (success / total_processed * 100) if total_processed > 0 else 0
        logger.info(f"{method}:")
        logger.info(f"  Success: {success}/{total_processed} ({success_rate:.1f}%)")
        logger.info(f"  Failed: {method_stats['failed']}")
        if success:
            logger.info(f"  Both orientations found: {method_stats['both_found']}/{success}")
            logger.info(
                f"  Mean lines per tile: {np.mean(method_stats['horizontal']):.1f} horizontal, "
                f"{np.mean(method_stats['vertical']):.1f} vertical")
            logger.info(f"  Mean time per tile: {np.mean(method_stats['ms']):.0f} ms")
        logger.info(f"  Output folder: {os.path.join(output_base, method)}")
        logger.info("")


def evaluate_detection_methods(config_path: str, methods: List[str]) -> Optional[str]:
    """Run the given detection methods on all images in the configured input folder.

    Args:
        config_path: Path to the JSON/YAML config (``general.input_path``,
            ``general.suffix_filter``, the debug output path and the
            ``binarization`` and ``grid_detection`` sections are used).
        methods: Method names to compare.

    Returns:
        The output folder, or None if the run could not start.
    """
    from src.core.bootstrap import bootstrap

    container = bootstrap(config_path)
    cfg = container.resolve("config")
    logger = container.resolve("logger")

    input_folder = cfg.general_config.input_path
    suffix_filter = cfg.general_config.suffix_filter

    if not input_folder:
        logger.error("input_path must be specified in the general config section")
        return None

    if not os.path.exists(input_folder):
        logger.error(f"Input folder not found: {input_folder}")
        return None

    if cfg.grid_detection_config is None:
        logger.error("grid_detection section must be specified in config")
        return None

    images = find_images(input_folder, suffix_filter)
    if suffix_filter:
        logger.info(f"Applied suffix filter: '{suffix_filter}'")

    if not images:
        if suffix_filter:
            logger.error(
                f"No images found with suffix '{suffix_filter}' in {input_folder}")
        else:
            logger.error(f"No supported images found in {input_folder}")
        logger.error(f"Supported formats: {', '.join(get_supported_image_patterns())}")
        return None

    logger.info(f"Found {len(images)} images to process in {input_folder}")

    output_base = cfg.debug_config.path
    if not output_base:
        logger.error("debug_config.path must be specified in config")
        return None

    logger.info(f"Output will be saved to: {output_base}")
    logger.info(f"Methods: {', '.join(methods)}")

    binarization_step = BinarizationStep(config=cfg.binarization_config)
    detection_step = GridDetectionStep(config=cfg.grid_detection_config)
    # Route step messages to the run's logger instead of stdout
    binarization_step.container = container
    detection_step.container = container

    stats = run_evaluation(images, methods, binarization_step, detection_step, output_base, logger)
    log_summary(stats, input_folder, output_base, logger)
    return output_base


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Compare grid detection methods on a batch of images")
    parser.add_argument("config", help="Path to config file")
    parser.add_argument(
        "--methods",
        default=None,
        help=f"Comma-separated methods to run (default: all). Available: {', '.join(AVAILABLE_METHODS)}",
    )
    args = parser.parse_args()

    try:
        selected_methods = parse_methods(args.methods)
    except ValueError as e:
        parser.error(str(e))

    output_dir = evaluate_detection_methods(args.config, selected_methods)
    if output_dir:
        print(f"Done. Results in {output_dir} (see the log for the summary)")
    else:
        print("Run did not start; see the log for details", file=sys.stderr)
        sys.exit(1)

"""CLI script for batch-comparing binarization methods on a directory of images.

Calls :class:`~src.utils.binarization.BinarizationMethods` directly (not the
pipeline's ``BinarizationStep``, which only runs the production method) and
writes one binarized PNG per image into a folder per method for visual
side-by-side comparison. All outputs use the same polarity: foreground black
(0) on a white (255) background.

Usage:
    python src/utils/binarization/evaluate_binarization_methods.py <config> [--methods otsu,adaptive]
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

from src.utils.binarization import BinarizationMethods, ThresholdMethod
from src.utils.image_utils import find_images, get_supported_image_patterns

# Methods whose default output marks the dark (foreground) class white (255).
# Their results are inverted so every method shows black foreground on a
# white background. Inverting the output, rather than passing invert=True,
# keeps each method's behavior unchanged (e.g. morphological "close" still
# acts on the foreground).
WHITE_FOREGROUND_METHODS = frozenset({
    ThresholdMethod.GLOBAL,
    ThresholdMethod.OTSU,
    ThresholdMethod.LINE_ENHANCED,
    ThresholdMethod.MORPHOLOGICAL,
})


def to_black_foreground(binary: np.ndarray, method: ThresholdMethod) -> np.ndarray:
    """Return binary with foreground black (0) on white (255), whatever the method's convention."""
    if method in WHITE_FOREGROUND_METHODS:
        return cv2.bitwise_not(binary)
    return binary


def parse_methods(spec: Optional[str]) -> List[ThresholdMethod]:
    """Parse a comma-separated list of method names into ThresholdMethod values.

    Args:
        spec: Comma-separated method names (case-insensitive), or None for all methods.

    Returns:
        Requested methods in order, without duplicates.

    Raises:
        ValueError: If a name is not a known ThresholdMethod.
    """
    if spec is None:
        return list(ThresholdMethod)

    valid = BinarizationMethods().get_available_methods()
    methods: List[ThresholdMethod] = []
    for name in spec.split(","):
        name = name.strip().lower()
        if not name:
            continue
        if name not in valid:
            raise ValueError(
                f"Unknown binarization method: '{name}'. Valid methods: {', '.join(valid)}"
            )
        method = ThresholdMethod(name)
        if method not in methods:
            methods.append(method)

    if not methods:
        raise ValueError(f"No methods given. Valid methods: {', '.join(valid)}")
    return methods


def method_output_dir(output_base: str, method: ThresholdMethod) -> str:
    """Return the output folder for a method's binarized images."""
    return os.path.join(output_base, method.value)


def run_evaluation(
    images: List[str],
    methods: List[ThresholdMethod],
    output_base: str,
    logger: Any,
) -> Dict[str, Any]:
    """Binarize every image with every method and save the results as PNGs.

    Args:
        images: Paths of the images to process.
        methods: Methods to apply to each image.
        output_base: Root folder; each method writes to ``<output_base>/<method>``.
        logger: Logger exposing info/warning/error/debug.

    Returns:
        Dict with ``processed`` (number of images loaded) and ``methods``
        (per-method ``success``/``failed`` counts and written ``files``).
    """
    binarizer = BinarizationMethods(debug_callback=logger.debug)

    for method in methods:
        method_dir = method_output_dir(output_base, method)
        os.makedirs(method_dir, exist_ok=True)
        logger.info(f"Created output directory: {method_dir}")

    stats: Dict[str, Any] = {
        "processed": 0,
        "methods": {m.value: {"success": 0, "failed": 0, "files": []} for m in methods},
    }

    for image_path in images:
        fname = os.path.basename(image_path)
        base_name = os.path.splitext(fname)[0]

        gray = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
        if gray is None:
            logger.warning(f"Could not load image: {fname}")
            continue

        logger.info(f"\nProcessing {fname} ({gray.shape[1]}x{gray.shape[0]})")
        stats["processed"] += 1

        for method in methods:
            method_stats = stats["methods"][method.value]
            try:
                result_image = to_black_foreground(
                    binarizer.apply_method(method, gray.copy()), method)
                output_path = os.path.join(
                    method_output_dir(output_base, method), f"{base_name}_binarized.png")
                if not cv2.imwrite(output_path, result_image):
                    raise IOError(f"Could not write {output_path}")

                method_stats["success"] += 1
                method_stats["files"].append(output_path)

                foreground_percent = 100 * np.sum(result_image == 0) / result_image.size
                logger.info(
                    f"  ✓ {method.value}: {foreground_percent:.1f}% foreground (black) pixels → {output_path}")
            except Exception as e:
                method_stats["failed"] += 1
                logger.error(f"  ✗ {method.value}: Error - {e}")

    return stats


def log_summary(stats: Dict[str, Any], input_folder: str, output_base: str, logger: Any) -> None:
    """Log the batch processing summary for all methods."""
    total_processed = stats["processed"]

    logger.info(f"\n{'='*60}")
    logger.info("BATCH PROCESSING SUMMARY")
    logger.info(f"{'='*60}")
    logger.info(f"Input folder: {input_folder}")
    logger.info(f"Output folder: {output_base}")
    logger.info(f"Images processed: {total_processed}")
    logger.info("")

    for method_name, method_stats in stats["methods"].items():
        success_rate = (method_stats["success"] / total_processed *
                        100) if total_processed > 0 else 0
        logger.info(f"{method_name}:")
        logger.info(
            f"  Success: {method_stats['success']}/{total_processed} ({success_rate:.1f}%)")
        logger.info(f"  Failed: {method_stats['failed']}")
        logger.info(f"  Output folder: {os.path.join(output_base, method_name)}")
        logger.info(f"  Files generated: {len(method_stats['files'])}")
        logger.info("")


def evaluate_binarization_methods(
    config_path: str, methods: List[ThresholdMethod]
) -> Optional[str]:
    """Run the given binarization methods on all images in the configured input folder.

    Args:
        config_path: Path to the JSON/YAML config (``general.input_path``,
            ``general.suffix_filter`` and the debug output path are used).
        methods: Methods to compare.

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
    logger.info(f"Methods: {', '.join(m.value for m in methods)}")

    stats = run_evaluation(images, methods, output_base, logger)
    log_summary(stats, input_folder, output_base, logger)
    return output_base


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Compare binarization methods on a batch of images")
    parser.add_argument("config", help="Path to test config file")
    parser.add_argument(
        "--methods",
        default=None,
        help=("Comma-separated methods to run (default: all). "
              f"Available: {', '.join(m.value for m in ThresholdMethod)}"),
    )
    args = parser.parse_args()

    try:
        selected_methods = parse_methods(args.methods)
    except ValueError as e:
        parser.error(str(e))

    output_dir = evaluate_binarization_methods(args.config, selected_methods)
    if output_dir:
        print(f"Done. Results in {output_dir} (see the log for the summary)")
    else:
        print("Run did not start; see the log for details", file=sys.stderr)
        sys.exit(1)

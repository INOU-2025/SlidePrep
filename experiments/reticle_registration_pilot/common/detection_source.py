"""Real per-tile line-detection data, sourced from the production pipeline itself.

Runs the actual ``binarization -> grid_detection -> grid_refinement`` chain
in-process, per tile, via ``PipelineService``'s ``pipeline_factory`` extension
point (``src/core/pipeline_service.py`` — the same mechanism ``--no-grid``
already uses for ``build_passthrough_pipeline``). No ``src/`` code is
modified: this only supplies an alternate, shorter step list.

Truncated before ``MaskCreationStep``/``InpaintingStep`` — no LaMa model load,
no mask rasterization — this only needs ``GridRefinementStep``'s own
``{"detections": ...}`` output, which is not persisted anywhere by the
production pipeline (confirmed: no step calls ``debugger``/``save_results``).
"""

from __future__ import annotations

import cv2

from common.repo_path import ensure_repo_root_on_path

ensure_repo_root_on_path()

from src.core.app_config_manager import AppConfigManager  # noqa: E402
from src.core.container import Container  # noqa: E402
from src.core.pipeline import Pipeline  # noqa: E402
from src.core.pipeline_service import PipelineService  # noqa: E402


def detection_only_factory(config: AppConfigManager, container: Container) -> Pipeline:
    from src.steps import BinarizationStep, GridDetectionStep, GridRefinementStep
    steps = [
        BinarizationStep(config=config.binarization_config),
        GridDetectionStep(config=config.grid_detection_config),
        GridRefinementStep(config.grid_refinement_config),
    ]
    return Pipeline(steps, container)


class DetectionSource:
    """Per-tile cache of ``GridRefinementStep``'s real detection output.

    Operates on raw acquisition tiles (the same input the production
    full-pipeline run would have used), not already-cleaned/masked output —
    detection happens before masking, so there's nothing to clean yet.
    """

    def __init__(self, config_path: str) -> None:
        self._service = PipelineService(config_path, pipeline_factory=detection_only_factory)
        self._cache: dict[str, dict] = {}

    def get_detections(self, tile_path: str) -> dict:
        """This tile's ``{Orientation: [contour_item, ...]}`` detection dict, memoized."""
        if tile_path not in self._cache:
            gray = cv2.imread(tile_path, cv2.IMREAD_GRAYSCALE)
            if gray is None:
                raise FileNotFoundError(f"Could not read tile image: {tile_path}")
            result = self._service.run(gray, image_path=tile_path)
            self._cache[tile_path] = result.data["detections"]
        return self._cache[tile_path]

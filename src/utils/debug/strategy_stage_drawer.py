"""Drawer that depicts one template-matching detection stage (strategy) for one tile.

Shows the stage's search region, the raw template matches, the candidates its
filters reject and the detections it keeps, under a header listing the stage's
config values and what it added in the pipeline.
"""

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

from src.utils.debug.drawer import Drawer
from src.utils.detection.adaptive_detector import OrientationStages
from src.utils.detection.models import Orientation

# BGR colors; orientation colors match DetectionDrawer
ORIENTATION_COLORS = {Orientation.HORIZONTAL: (255, 0, 0), Orientation.VERTICAL: (0, 255, 0)}
REJECTED_AREA_COLOR = (0, 140, 255)  # orange
REJECTED_ZONE_COLOR = (70, 70, 70)  # dark gray
TEXT_COLOR = (20, 20, 20)
HEADER_BG = (255, 255, 255)

FONT = cv2.FONT_HERSHEY_SIMPLEX
LINE_HEIGHT = 28
HEADER_PAD = 12
INSET_WIDTH = 300


@dataclass
class OrientationStatus:
    """What the pipeline did with one orientation at this stage."""

    ran: bool  # the pipeline ran this stage for the orientation
    found_stage: Optional[int]  # stage that found the orientation, None if never found


@dataclass
class StageInfo:
    """Config values and pipeline outcome describing one stage."""

    number: int
    title: str
    strategy: str
    template_length: int
    thickness: int
    angles: List[float]
    match_threshold: float
    min_area: float
    border_thickness: Optional[int]  # None for the full-image (general) stage
    templates: Dict[Orientation, List[np.ndarray]] = field(default_factory=dict)
    status: Dict[Orientation, OrientationStatus] = field(default_factory=dict)
    offsets: Dict[Orientation, Tuple[int, int]] = field(default_factory=dict)


class StrategyStageDrawer(Drawer):
    """Debug drawer for one detection stage: search region, matches, rejections and kept lines."""

    def draw(self, image: np.ndarray, results: Optional[Dict[Orientation, OrientationStages]] = None,
             metadata: Optional[StageInfo] = None) -> Optional[np.ndarray]:
        """Return the stage figure: header band stacked above the annotated tile."""
        base = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR) if image.ndim == 2 else image.copy()
        if results is None or metadata is None:
            return base

        if metadata.border_thickness is not None:
            base = self._shade_strips(base, metadata.border_thickness)

        for orientation, stages in results.items():
            base = self._tint_mask(base, stages.mask, metadata.offsets.get(orientation, (0, 0)),
                                   ORIENTATION_COLORS[orientation])

        for orientation, stages in results.items():
            for cnt in stages.rejected_area:
                self._draw_box(base, cnt, REJECTED_AREA_COLOR, 2)
            for cnt in stages.rejected_zone:
                self._draw_box(base, cnt, REJECTED_ZONE_COLOR, 2)

            status = metadata.status.get(orientation)
            ran = status.ran if status else True
            color = ORIENTATION_COLORS[orientation]
            for item in stages.final:
                self._draw_box(base, item['contour'], color, 2, dashed=not ran)

        return np.vstack([self._header(base.shape[1], results, metadata), base])

    @staticmethod
    def _shade_strips(image: np.ndarray, strip: int, alpha: float = 0.22) -> np.ndarray:
        """Tint the border strips searched for each orientation."""
        overlay = image.copy()
        h, w = image.shape[:2]
        h_color, v_color = ORIENTATION_COLORS[Orientation.HORIZONTAL], ORIENTATION_COLORS[Orientation.VERTICAL]
        overlay[:strip, :] = h_color
        overlay[h - strip:, :] = h_color
        overlay[:, :strip] = v_color
        overlay[:, w - strip:] = v_color
        return cv2.addWeighted(overlay, alpha, image, 1 - alpha, 0)

    @staticmethod
    def _tint_mask(image: np.ndarray, mask: np.ndarray, offset: Tuple[int, int],
                   color: Tuple[int, int, int], alpha: float = 0.3) -> np.ndarray:
        """Tint raw template matches, shifted from template top-left to template center."""
        h, w = mask.shape[:2]
        shift = np.float32([[1, 0, offset[0]], [0, 1, offset[1]]])
        shifted = cv2.warpAffine(mask, shift, (w, h), flags=cv2.INTER_NEAREST, borderValue=0) > 0
        if not shifted.any():
            return image
        result = image.copy()
        result[shifted] = (alpha * np.array(color) + (1 - alpha) * image[shifted]).astype(np.uint8)
        return result

    @staticmethod
    def _draw_box(image: np.ndarray, contour: np.ndarray, color: Tuple[int, int, int],
                  thickness: int, dashed: bool = False) -> None:
        """Draw a contour's rotated bounding box, optionally dashed."""
        box = cv2.boxPoints(cv2.minAreaRect(contour)).astype(np.intp)
        if not dashed:
            cv2.drawContours(image, [box], 0, color, thickness)
            return
        dash, gap = 10, 7
        for i in range(4):
            p1, p2 = box[i].astype(float), box[(i + 1) % 4].astype(float)
            length = np.hypot(*(p2 - p1))
            for start in np.arange(0, length, dash + gap):
                a = p1 + (p2 - p1) * start / max(length, 1)
                b = p1 + (p2 - p1) * min(start + dash, length) / max(length, 1)
                cv2.line(image, tuple(a.astype(int)), tuple(b.astype(int)), color, thickness)

    def _header(self, width: int, results: Dict[Orientation, OrientationStages],
                info: StageInfo) -> np.ndarray:
        """Build the white header band with config values, outcomes, legend and template inset."""
        angles = ", ".join(f"{a:+.1f}" for a in info.angles)
        region = ("full image" if info.border_thickness is None
                  else f"{info.border_thickness} px strip along the borders "
                       "(horizontal: top/bottom, vertical: left/right)")
        lines: List[Tuple[str, Tuple[int, int, int], float, int]] = [
            (f"Stage {info.number} - {info.title} ({info.strategy})", TEXT_COLOR, 0.8, 2),
            (f"template {info.template_length}x{info.thickness} px @ {angles} deg | "
             f"match: TM_SQDIFF_NORMED < {info.match_threshold:g}", TEXT_COLOR, 0.55, 1),
            (f"min area {info.min_area:g} px^2 | search region: {region}", TEXT_COLOR, 0.55, 1),
        ]
        for orientation in (Orientation.HORIZONTAL, Orientation.VERTICAL):
            stages = results.get(orientation)
            if stages is None:
                continue
            lines.append((self._status_line(orientation, stages, info),
                          tuple(int(c * 0.75) for c in ORIENTATION_COLORS[orientation]), 0.55, 1))
        lines.append(("boxes: solid = kept | dashed = kept, but pipeline did not run this stage | "
                      "orange = too small | gray = outside strip", (90, 90, 90), 0.5, 1))

        height = HEADER_PAD * 2 + LINE_HEIGHT * len(lines)
        header = np.full((height, width, 3), HEADER_BG, dtype=np.uint8)
        for i, (text, color, scale, weight) in enumerate(lines):
            y = HEADER_PAD + LINE_HEIGHT * (i + 1) - 8
            cv2.putText(header, text, (HEADER_PAD, y), FONT, scale, color, weight, cv2.LINE_AA)

        self._draw_template_inset(header, info)
        cv2.line(header, (0, height - 1), (width, height - 1), (180, 180, 180), 1)
        return header

    @staticmethod
    def _status_line(orientation: Orientation, stages: OrientationStages, info: StageInfo) -> str:
        """One line: filter funnel counts and what the pipeline did at this stage."""
        n_cand = len(stages.candidates)
        funnel = f"{n_cand} match regions -> {len(stages.rejected_area)} too small"
        if info.border_thickness is not None:
            funnel += f", {len(stages.rejected_zone)} outside strip"
        funnel += f" -> {len(stages.final)} kept"

        status = info.status.get(orientation)
        if status is None:
            outcome = ""
        elif not status.ran:
            outcome = f"pipeline: not run (found in stage {status.found_stage})"
        elif status.found_stage == info.number:
            outcome = f"pipeline: ran, ADDED {len(stages.final)}"
        elif info.number < 3:
            outcome = "pipeline: ran, nothing found -> next stage"
        else:
            outcome = "pipeline: ran, nothing found -> orientation missing"
        return f"{orientation.value.capitalize()}: {funnel} | {outcome}"

    @staticmethod
    def _draw_template_inset(header: np.ndarray, info: StageInfo) -> None:
        """Draw the stage's templates (first angle per orientation) at the header's right."""
        height, width = header.shape[:2]
        y0 = HEADER_PAD + 20
        box_h = height - y0 - HEADER_PAD
        label_w = 40  # room for the "x2.0" scale label right of each template
        x = width - INSET_WIDTH
        cv2.putText(header, "templates", (x, HEADER_PAD + 12), FONT, 0.45, TEXT_COLOR, 1, cv2.LINE_AA)
        for orientation, max_w in ((Orientation.HORIZONTAL, INSET_WIDTH - 2 * label_w - 40),
                                   (Orientation.VERTICAL, box_h)):
            templates = info.templates.get(orientation)
            if not templates:
                continue
            tpl = templates[0]
            scale = min(max_w / tpl.shape[1], box_h / tpl.shape[0], 4.0)
            size = (max(1, int(tpl.shape[1] * scale)), max(1, int(tpl.shape[0] * scale)))
            big = cv2.cvtColor(cv2.resize(tpl, size, interpolation=cv2.INTER_NEAREST), cv2.COLOR_GRAY2BGR)
            h, w = big.shape[:2]
            header[y0:y0 + h, x:x + w] = big
            cv2.rectangle(header, (x - 1, y0 - 1), (x + w, y0 + h), (120, 120, 120), 1)
            cv2.putText(header, f"x{scale:.1f}", (x + w + 5, y0 + 12), FONT, 0.4,
                        (90, 90, 90), 1, cv2.LINE_AA)
            x += w + label_w

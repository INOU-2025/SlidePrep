"""Drawer subclass that overlays Hough-detected grid line segments onto images."""

from typing import Any, Dict, List, Optional

import cv2
import numpy as np

from src.utils.debug.drawer import Drawer
from src.utils.detection.hough_detector import Segment
from src.utils.detection.models import Orientation

# Same orientation colors (BGR) as DetectionDrawer's general strategy, so
# Hough and template-matching overlays can be compared directly.
ORIENTATION_COLORS = {
    Orientation.VERTICAL: (0, 255, 0),
    Orientation.HORIZONTAL: (255, 0, 0),
}


class HoughDrawer(Drawer):
    """Debug drawer for Hough line detection results."""

    def __init__(self, thickness: int = 2):
        self.thickness = thickness

    def draw(self, image: np.ndarray, results: Optional[Dict[Orientation, List[Segment]]] = None,
             metadata: Any = None) -> Optional[np.ndarray]:
        """Draw segments per orientation onto a BGR copy of image."""
        base = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR) if image.ndim == 2 else image.copy()
        if not results:
            return base

        for orientation, segments in results.items():
            color = ORIENTATION_COLORS[orientation]
            for p1, p2 in segments:
                cv2.line(base, p1, p2, color, self.thickness, cv2.LINE_AA)
        return base

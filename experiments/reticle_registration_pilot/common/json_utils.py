"""JSON serialization helper for numpy-derived values.

Ashlar's own attributes (tile_position/tile_size arrays, positions, shift,
error) are numpy scalars/arrays throughout. Every stage script writes JSON
output, so this converts them centrally instead of hand-casting at each call
site (error-prone — easy to miss one).
"""

from __future__ import annotations

import json

import numpy as np


def _default(obj):
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, np.bool_):
        return bool(obj)
    raise TypeError(f"Object of type {type(obj).__name__} is not JSON serializable")


def dump(obj, fp, **kwargs):
    kwargs.setdefault("indent", 2)
    kwargs.setdefault("default", _default)
    json.dump(obj, fp, **kwargs)

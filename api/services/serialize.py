"""Convert pipeline outputs (numpy scalars/arrays, Paths, NaN) into JSON-safe values."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np

MAX_ARRAY_ITEMS = 64  # large arrays (per-vertex data) are dropped, not inlined


def to_jsonable(value: Any) -> Any:
    if isinstance(value, dict):
        out = {}
        for k, v in value.items():
            converted = to_jsonable(v)
            if converted is not _DROP:
                out[str(k)] = converted
        return out
    if isinstance(value, (list, tuple)):
        if len(value) > MAX_ARRAY_ITEMS and all(isinstance(v, (int, float, np.number)) for v in value[:8]):
            return _DROP
        return [v for v in (to_jsonable(v) for v in value) if v is not _DROP]
    if isinstance(value, np.ndarray):
        if value.size > MAX_ARRAY_ITEMS:
            return _DROP
        return to_jsonable(value.tolist())
    if isinstance(value, (np.bool_, bool)):
        return bool(value)
    if isinstance(value, (np.integer, int)):
        return int(value)
    if isinstance(value, (np.floating, float)):
        f = float(value)
        return None if math.isnan(f) or math.isinf(f) else f
    if isinstance(value, Path):
        return value.name
    if value is None or isinstance(value, str):
        return value
    return str(value)


class _Drop:
    pass


_DROP = _Drop()

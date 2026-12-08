"""One JSON sanitiser for every experiment (numpy scalars/arrays, NaN/inf -> null, tuple keys -> str)."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np


def clean(obj):
    if isinstance(obj, dict):
        return {str(k): clean(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [clean(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return clean(obj.tolist())
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating, float)):
        x = float(obj)
        return None if (math.isnan(x) or math.isinf(x)) else x
    return obj


def dump_json(obj, path, indent: int = 2) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8", newline="\n") as fh:
        json.dump(clean(obj), fh, indent=indent)
        fh.write("\n")
    tmp.replace(path)
    return path


def load_json(path):
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)

"""Prepare the three additional RESPINOW SurvStat reporting triangles.

The pinned hub commit is the same one used for the influenza panel in ``data_prep.py``.  The CSV files are
byte-identical to the hub files at that commit; the SHA-256 checks make a newer vintage fail loudly.
"""

from __future__ import annotations

import hashlib
from pathlib import Path
import urllib.request

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
COMMIT = "d681dc2edc12d1c77d2f9048e21e6ef923879e24"
BASE = f"https://raw.githubusercontent.com/KITmetricslab/RESPINOW-Hub/{COMMIT}/data/survstat"

PANELS = {
    "covid19": {
        "url": f"{BASE}/covid19/reporting_triangle-survstat-covid19.csv",
        "sha256": "dceba1b72dc23643abed70c1aff23fead8622312ba6b7f529ef75424259146da",
    },
    "pneumococcal": {
        "url": f"{BASE}/pneumococcal/reporting_triangle-survstat-pneumococcal.csv",
        "sha256": "71ea9b1bcbe35d9a0d3f552687f3e645caeb0efc934447789557431ff4996a75",
    },
    "rsv": {
        "url": f"{BASE}/rsv/reporting_triangle-survstat-rsv.csv",
        "sha256": "d886b9a6049b3690fad5f4abc743aaed1969906a75a47508e56d2479fb016add",
    },
}


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def prepare(name: str, force_download: bool = False) -> dict:
    meta = PANELS[name]
    csv_path = DATA_DIR / f"reporting_triangle-survstat-{name}.csv"
    if force_download or not csv_path.exists():
        csv_path.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(meta["url"], csv_path)
    got = _sha256(csv_path)
    if got != meta["sha256"]:
        raise ValueError(f"{csv_path.name}: SHA-256 {got} differs from the pinned archive {meta['sha256']}")

    df = pd.read_csv(csv_path)
    df = df[(df["location"] != "DE") & (df["age_group"] == "00+")].copy()
    dates = np.array(sorted(df["date"].unique()))
    states = np.array(sorted(df["location"].unique()))
    inc_cols = ["value_-1w", "value_0w"] + [f"value_{w}w" for w in range(1, 11)]
    all_cols = inc_cols + ["value_>10w"]

    K, T, D = len(states), len(dates), len(inc_cols)
    Y = np.zeros((K, T, D), dtype=np.float64)
    final_counts = np.zeros((K, T), dtype=np.float64)
    for i, st in enumerate(states):
        sdf = df[df["location"] == st].set_index("date").reindex(dates).fillna(0.0)
        inc = sdf[inc_cols].to_numpy(dtype=np.float64)
        inc_all = sdf[all_cols].to_numpy(dtype=np.float64)
        Y[i] = np.maximum(0.0, np.cumsum(inc, axis=-1))
        final_counts[i] = np.maximum(0.0, inc_all.sum(axis=-1))

    out = DATA_DIR / f"survstat_{name}.npz"
    np.savez_compressed(out, Y=Y, final_counts=final_counts, dates=dates, states=states)
    return {
        "panel": name,
        "shape": Y.shape,
        "dates": (str(dates[0]), str(dates[-1])),
        "states": len(states),
        "csv_sha256": got,
        "npz": out.name,
    }


def prepare_all(force_download: bool = False) -> list[dict]:
    return [prepare(name, force_download=force_download) for name in PANELS]


if __name__ == "__main__":
    for row in prepare_all():
        print(row)

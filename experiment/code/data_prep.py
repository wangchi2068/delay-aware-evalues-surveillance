"""Data preparation for RKI COVID-19 hospitalisations and RESPINOW SurvStat Influenza."""

import hashlib
from pathlib import Path
import urllib.request
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"

# Commit-pinned URLs: the archived CSVs are byte-identical (git blob hash) to the hub files at these commits
# (RKI hub: last update 2024-12-20; RESPINOW hub: 2026-01-15).
RKI_COMMIT = "be7d729bb8effbc9e572b5c369a4dd5853482c73"
INFLUENZA_COMMIT = "d681dc2edc12d1c77d2f9048e21e6ef923879e24"
RKI_URL = (
    "https://raw.githubusercontent.com/KITmetricslab/"
    f"hospitalization-nowcast-hub/{RKI_COMMIT}/data-truth/COVID-19/"
    "COVID-19_hospitalizations.csv"
)
INFLUENZA_URL = (
    "https://raw.githubusercontent.com/KITmetricslab/"
    f"RESPINOW-Hub/{INFLUENZA_COMMIT}/data/survstat/influenza/"
    "reporting_triangle-survstat-influenza.csv"
)


# SHA-256 of the archived input files (experiment/data/data_provenance.md); checked on every use so that a
# file from another hub release cannot enter silently.
EXPECTED_SHA256 = {
    "COVID-19_hospitalizations.csv": "748d7a124216959725ff760b5d195846e14827d901f70ed59c4f0304a36057b0",
    "reporting_triangle-survstat-influenza.csv": "20e3084b39b582641b299209d4321fdfd9490e39d93042b17841fc69993d2a7a",
}


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _download_if_missing(url: str, dest: Path, force: bool = False, allow_new_vintage: bool = False) -> Path:
    """Return the local copy of ``url``; refuse a file whose checksum differs from the archived vintage
    unless ``allow_new_vintage`` is set (a newer hub file gives different reporting triangles)."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    if force or not dest.exists():
        urllib.request.urlretrieve(url, dest)
    expected = EXPECTED_SHA256.get(dest.name)
    if expected is not None and not allow_new_vintage:
        got = _sha256(dest)
        if got != expected:
            raise ValueError(
                f"{dest.name}: SHA-256 {got} differs from the archived vintage {expected} "
                "(experiment/data/data_provenance.md). Restore the archived file, or pass "
                "allow_new_vintage=True to analyse a newer hub release knowingly."
            )
    return dest


def prepare_rki(force_download: bool = False) -> dict:
    csv_path = _download_if_missing(
        RKI_URL, DATA_DIR / "COVID-19_hospitalizations.csv", force=force_download
    )
    df = pd.read_csv(csv_path)
    delay_cols = [f"value_{d}d" for d in range(81)]
    all_val_cols = delay_cols + ["value_>80d"]

    df = df[(df["date"] >= "2021-04-06") & (df["date"] <= "2024-12-20")].copy()
    dates = np.array(sorted(df["date"].unique()))
    states = np.array(sorted(loc for loc in df["location"].unique() if loc != "DE"))

    # 16-state all-ages panel
    sub = df[(df["location"] != "DE") & (df["age_group"] == "00+")]
    K, T, D = len(states), len(dates), len(delay_cols)
    Y = np.zeros((K, T, D), dtype=np.float64)
    final_counts = np.zeros((K, T), dtype=np.float64)

    for i, st in enumerate(states):
        sdf = sub[sub["location"] == st].set_index("date").reindex(dates).fillna(0.0)
        inc = sdf[delay_cols].to_numpy(dtype=np.float64)
        inc_all = sdf[all_val_cols].to_numpy(dtype=np.float64)
        Y[i] = np.maximum(0.0, np.cumsum(inc, axis=-1))
        final_counts[i] = np.maximum(0.0, inc_all.sum(axis=-1))

    out_states = DATA_DIR / "rki_states.npz"
    np.savez_compressed(
        out_states, Y=Y, final_counts=final_counts, dates=dates, states=states
    )

    # Expanded state x age panel: filter strictly using counts matured inside development (<= 2022-12-31)
    age_groups = sorted(ag for ag in df["age_group"].unique() if ag != "00+")
    dev_end_idx = int(np.searchsorted(dates, "2023-01-01"))
    exp_Y, exp_final, exp_names = [], [], []
    sub_age = df[(df["location"] != "DE") & (df["age_group"] != "00+")]
    for st in states:
        for ag in age_groups:
            sdf = (
                sub_age[(sub_age["location"] == st) & (sub_age["age_group"] == ag)]
                .set_index("date")
                .reindex(dates)
                .fillna(0.0)
            )
            inc = sdf[delay_cols].to_numpy(dtype=np.float64)
            inc_all = sdf[all_val_cols].to_numpy(dtype=np.float64)
            Y_st = np.maximum(0.0, np.cumsum(inc, axis=-1))
            fc = np.maximum(0.0, inc_all.sum(axis=-1))
            # Count observed on or before 2022-12-31 for each development reference day t
            obs_at_dev_end = [
                Y_st[t, min(dev_end_idx - 1 - t, D - 1)]
                for t in range(dev_end_idx)
            ]
            if np.median(obs_at_dev_end) >= 10.0:
                exp_Y.append(Y_st)
                exp_final.append(fc)
                exp_names.append(f"{st}:{ag}")

    out_age = DATA_DIR / "rki_state_age.npz"
    np.savez_compressed(
        out_age,
        Y=np.array(exp_Y, dtype=np.float64),
        final_counts=np.array(exp_final, dtype=np.float64),
        dates=dates,
        streams=np.array(exp_names),
    )
    return {
        "rki_states_shape": Y.shape,
        "rki_dates": (str(dates[0]), str(dates[-1])),
        "rki_age_streams": len(exp_names),
    }


def prepare_survstat_influenza(force_download: bool = False) -> dict:
    csv_path = _download_if_missing(
        INFLUENZA_URL,
        DATA_DIR / "reporting_triangle-survstat-influenza.csv",
        force=force_download,
    )
    df = pd.read_csv(csv_path)
    df = df[(df["location"] != "DE") & (df["age_group"] == "00+")].copy()
    dates = np.array(sorted(df["date"].unique()))
    states = np.array(sorted(df["location"].unique()))

    # In RESPINOW SurvStat reporting triangles, value_-1w is observed at week t (true lag-0),
    # value_0w arrives 1 week later (lag-1), and value_1w..value_10w arrive at lags 2..11.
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

    out_path = DATA_DIR / "survstat_influenza.npz"
    np.savez_compressed(
        out_path, Y=Y, final_counts=final_counts, dates=dates, states=states
    )
    mask = final_counts >= 10.0
    lag0_ratio = float(np.median(Y[:, :, 0][mask] / final_counts[mask]))
    return {
        "influenza_shape": Y.shape,
        "influenza_dates": (str(dates[0]), str(dates[-1])),
        "influenza_lag0_median_ratio": lag0_ratio,
        "influenza_states": list(states),
    }


def prepare_all(force_download: bool = False) -> dict:
    r1 = prepare_rki(force_download=force_download)
    r2 = prepare_survstat_influenza(force_download=force_download)
    return {**r1, **r2}


if __name__ == "__main__":
    info = prepare_all()
    for k, v in info.items():
        print(f"{k}: {v}")

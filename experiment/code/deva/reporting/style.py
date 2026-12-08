"""Publication style shared by every figure: Liberation Serif, >= 7 pt text, despined axes, muted palette,
PDF (fonts embedded as TrueType) plus a PNG sibling for visual inspection, and a text-collision check."""

from __future__ import annotations

import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import font_manager  # noqa: E402
from matplotlib.text import Text  # noqa: E402

FONT = "Liberation Serif"
MIN_PT = 7.0
COL1 = 89 / 25.4        # single column width (in)
COL2 = 183 / 25.4       # double column width (in)

# One fixed colour per method family; v2 (the proposed method) gets the single deep accent.
COLORS = {
    "SB-DEVA-R v2": "#2F5D9A",
    "SB-DEVA-R legacy": "#D99A9A",
    "B7_prov_bh": "#9BCB9F",
    "B8_bayes_nowcast": "#C9B48A",
    "B4_farrington": "#F3B083",
    "B4_relaxed": "#F3B083",
    "B5_nbexc": "#B7A6D6",
    "e-LOND": "#7EA6D9",
    "SR-e-detector": "#5E9C9F",
    "e-process-eBH": "#A0A0A0",
    "B3_cusum": "#8C6D5A",
    "B6_nowcast_cusum": "#B5835A",
    "B4_Agg": "#E8C3A0",
}
MARKERS = {"SB-DEVA-R v2": "o", "SB-DEVA-R legacy": "s", "B7_prov_bh": "^", "B8_bayes_nowcast": "D",
           "B4_farrington": "v", "B4_relaxed": "v", "B5_nbexc": "P", "e-LOND": "X", "SR-e-detector": "<",
           "e-process-eBH": ">", "B3_cusum": "h", "B6_nowcast_cusum": "*", "B4_Agg": "d"}
LABELS = {
    "SB-DEVA-R v2": "SB-DEVA-R v2",
    "SB-DEVA-R legacy": "SB-DEVA-R v1",
    "SB-DEVA-P v2": "SB-DEVA-P v2 (plug-in)",
    "Seq-DEVA-R v2": "Seq-DEVA-R v2 (unboosted)",
    "MS-DEVA-R": "MS-DEVA-R",
    "DEVA-1d-R": "DEVA-1d-R",
    "DEVA-1d-P": "DEVA-1d-P",
    "AVG-LAGS-R": "AVG-LAGS-R",
    "B1_naive": "B1 delay-naive",
    "B2_wait": "B2 wait-for-maturity",
    "B3_cusum": "B3 CUSUM",
    "B4_farrington": "B4 Farrington-type",
    "B4_strict": "B4 Farrington-type (dev FDP <= 5%)",
    "B4_relaxed": "B4 Farrington-type (dev FDP <= 7%)",
    "B4_Agg": "B4-Agg",
    "B4_Agg_relaxed": "B4-Agg (dev FDP <= 7%)",
    "B5_nbexc": "B5 NB-exceedance (2\u00d7 var)",
    "B6_nowcast_cusum": "B6 nowcast + CUSUM",
    "B7_prov_bh": "B7 provisional-ratio BH",
    "B8_bayes_nowcast": "B8 Bayesian nowcast + BH",
    "B8_bayes_nowcast_strict": "B8 Bayesian nowcast + BH (dev FDP <= 5%)",
    "e-LOND": "e-LOND",
    "SR-e-detector": "SR e-detector",
    "e-process-eBH": "e-process e-BH",
}


# Short labels for wide tables and dense figure panels (defined in the paper's notation table).
SHORT = {"SB-DEVA-R v2": "v2", "SB-DEVA-R legacy": "v1", "B7_prov_bh": "B7", "B8_bayes_nowcast": "B8",
         "B4_farrington": "B4", "B4_relaxed": "B4", "B5_nbexc": "B5", "e-LOND": "e-LOND", "SR-e-detector": "SR e-det.",
         "e-process-eBH": "e-proc. e-BH", "B3_cusum": "B3", "B4_Agg": "B4-Agg", "B6_nowcast_cusum": "B6"}


def short(m: str) -> str:
    return SHORT.get(m, m)


def label(m: str) -> str:
    return LABELS.get(m, m).replace("<=", "\u2264")


def color(m: str) -> str:
    return COLORS.get(m, "#888888")


def apply_style(font_size: float = 8.0) -> None:
    try:
        font_manager.findfont(font_manager.FontProperties(family=[FONT]), fallback_to_default=False)
        serif = [FONT]
    except Exception:  # pragma: no cover - font missing on the machine
        warnings.warn(f"{FONT} not found; falling back to the default serif font")
        serif = ["serif"]
    plt.rcParams.update({
        "font.family": "serif", "font.serif": serif, "mathtext.fontset": "stix",
        "font.size": font_size, "axes.labelsize": font_size, "axes.titlesize": font_size,
        "xtick.labelsize": max(font_size - 0.5, MIN_PT), "ytick.labelsize": max(font_size - 0.5, MIN_PT),
        "legend.fontsize": max(font_size - 0.5, MIN_PT),
        "axes.linewidth": 0.6, "axes.spines.top": False, "axes.spines.right": False,
        "xtick.direction": "out", "ytick.direction": "out", "xtick.major.size": 2.5, "ytick.major.size": 2.5,
        "xtick.major.width": 0.6, "ytick.major.width": 0.6, "lines.linewidth": 1.2, "lines.markersize": 3.8,
        "legend.frameon": False, "savefig.dpi": 300, "pdf.fonttype": 42, "ps.fonttype": 42,
        "svg.fonttype": "none", "axes.grid": False,
    })


def _visible_texts(fig):
    hidden = set()
    for ax in fig.axes:
        for axis in (ax.xaxis, ax.yaxis):
            lo, hi = sorted(axis.get_view_interval())
            tol = max(abs(hi - lo) * 1e-10, 1e-12)
            for tk in [*axis.get_major_ticks(), *axis.get_minor_ticks()]:
                if not (lo - tol <= tk.get_loc() <= hi + tol) or not axis.get_visible():
                    hidden.update((tk.label1, tk.label2))
    for t in fig.findobj(match=Text):
        if t in hidden or not t.get_visible() or not t.get_text().strip():
            continue
        yield t


def qa(fig, name: str, pad_px: float = 1.0) -> list[str]:
    """Return a list of problems: text below 7 pt, text outside the canvas, overlapping text boxes."""
    fig.canvas.draw()
    rend = fig.canvas.get_renderer()
    probs, boxes = [], []
    for t in _visible_texts(fig):
        if t.get_fontsize() < MIN_PT - 1e-9:
            probs.append(f"{name}: text below {MIN_PT} pt: {t.get_text()[:50]!r}")
        bb = t.get_window_extent(renderer=rend)
        if bb.width <= 0 or bb.height <= 0:
            continue
        fb = fig.bbox
        if bb.x0 < fb.x0 - 2 or bb.y0 < fb.y0 - 2 or bb.x1 > fb.x1 + 2 or bb.y1 > fb.y1 + 2:
            probs.append(f"{name}: text outside canvas: {t.get_text()[:50]!r}")
        boxes.append((t.get_text().replace("\n", " ")[:50], bb.expanded((bb.width + 2 * pad_px) / bb.width,
                                                                         (bb.height + 2 * pad_px) / bb.height)))
    for i, (la, ba) in enumerate(boxes):
        for lb, bb in boxes[i + 1:]:
            if ba.overlaps(bb):
                probs.append(f"{name}: text overlap {la!r} / {lb!r}")
    return probs


def save(fig, out_dir: Path, name: str, problems: list | None = None, png_dir: Path | None = None) -> Path:
    """Save <name>.pdf into out_dir and <name>.png (inspection copy) into png_dir (default: out_dir/png)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    p = qa(fig, name)
    if problems is not None:
        problems.extend(p)
    pdf = out_dir / f"{name}.pdf"
    fig.savefig(pdf, bbox_inches="tight", pad_inches=0.02, metadata={"CreationDate": None, "ModDate": None})
    png_dir = png_dir or (out_dir / "png")
    png_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(png_dir / f"{name}.png", dpi=200, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)
    return pdf


def panel(ax, letter: str, xlabel: str) -> None:
    """Panel letter at the start of the x-axis label (never inside the plotting area)."""
    ax.set_xlabel(f"({letter}) {xlabel}")

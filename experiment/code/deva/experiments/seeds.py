"""Shared seed blocks for the K = 50 mixed-panel experiments (revision r3, review item P2-3).

Before r3 the matched-FDR frontier (``factorial_frontier``) and the nine-cell mixed-panel table
(``mixed_panel_edbh``) drew *independent* panels for the same (r, K0/K = 0.80) cells
(62000 + 1000 ci + rep vs 30000 + rep + 1000 round(100 K0/K)), so the two tables quoted different numbers
for the same procedure and cell.  From r3 both experiments, and the reset x boost/discount ablation, use the
factorial-frontier block as the single main-comparison block:

* K0/K = 0.80 cells: ``62000 + 1000 ci + rep`` with ci = 0 (S10 closure, r = 5), 1 (r = 2), 2 (r = 5), 3 (r = 20)
  -- identical to the published factorial block, so the frontier panels are unchanged;
* K0/K in {0.50, 0.95} (mixed-panel table only): ``66000 + 500 j + rep`` with j = 0..5 over
  (r, K0/K) = (2, .50), (5, .50), (20, .50), (2, .95), (5, .95), (20, .95)  (rep < 500);
* the wave-carrying streams of every panel use ``seed + 500000``.

The blocks are disjoint from every other seed family in the repository (null grid 1000 + rep, legacy mixed
panel 30000-..., conditional audit 71200-76029, and the 700000/800000/860000/900000 blocks reserved by the
innovation pre-registration).
"""

from __future__ import annotations

FACTORIAL_BASE = 62000
EXTRA_BASE = 66000
WAVE_OFFSET = 500000
MAX_REPS = 500

FACTORIAL_CELLS = {"S10_closure_r5_k0_80": 0, "r2_k0_80": 1, "r5_k0_80": 2, "r20_k0_80": 3}
_EXTRA_CELLS = [(2, 50), (5, 50), (20, 50), (2, 95), (5, 95), (20, 95)]

SEED_FORMULA = ("main mixed-panel block: K0/K=0.80 -> 62000 + 1000*ci + rep (ci: S10=0, r2=1, r5=2, r20=3); "
                "K0/K in {0.50,0.95} -> 66000 + 500*j + rep (j over (2,.50),(5,.50),(20,.50),(2,.95),(5,.95),(20,.95)); "
                "wave streams seed + 500000")


def cell_name(r_true: float, k0_frac: float) -> str:
    return f"r{int(r_true)}_k0_{int(round(k0_frac * 100))}"


def factorial_seed(cell: str, rep: int) -> int:
    if not 0 <= rep < 1000:
        raise ValueError("rep out of block range")
    return FACTORIAL_BASE + 1000 * FACTORIAL_CELLS[cell] + rep


def mixed_seed(r_true: float, k0_frac: float, rep: int) -> int:
    """Seed of the null-stream generator for mixed-panel cell (r, K0/K) and replicate ``rep``."""
    pct = int(round(k0_frac * 100))
    if pct == 80:
        return factorial_seed(cell_name(r_true, 0.80), rep)
    key = (int(r_true), pct)
    if key not in _EXTRA_CELLS:
        raise KeyError(f"no seed block for cell {key}")
    if not 0 <= rep < MAX_REPS:
        raise ValueError("rep out of block range")
    return EXTRA_BASE + 500 * _EXTRA_CELLS.index(key) + rep

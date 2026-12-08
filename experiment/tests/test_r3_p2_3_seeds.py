"""Revision r3, P2-3: shared seed block."""

from deva.experiments import seeds


def test_mixed_seed_reuses_factorial_block_for_k0_80():
    for r, cell in ((2, "r2_k0_80"), (5, "r5_k0_80"), (20, "r20_k0_80")):
        for rep in (0, 17, 59):
            assert seeds.mixed_seed(r, 0.80, rep) == seeds.factorial_seed(cell, rep)
    assert seeds.factorial_seed("r2_k0_80", 0) == 63000          # published formula 62000 + 1000*ci + rep


def test_seed_blocks_disjoint():
    used = set()
    for r in (2, 5, 20):
        for f in (0.50, 0.80, 0.95):
            for rep in range(60):
                used.add(seeds.mixed_seed(r, f, rep))
    used |= {seeds.factorial_seed("S10_closure_r5_k0_80", rep) for rep in range(60)}
    assert len(used) == 10 * 60
    others = set(range(1000, 1200)) | set(range(71200, 76100)) | set(range(700000, 1000000))
    others |= {30000 + rep + 1000 * p for rep in range(60) for p in (50, 80, 95)}
    assert not (used & others)
    waves = {s + seeds.WAVE_OFFSET for s in used}
    assert not (waves & used) and not (waves & others)

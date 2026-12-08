"""Plumbing test of the simulation replicate runner used by E1-E3 (tiny panel)."""

from deva.config import V2_CANDIDATES
from deva.experiments.common import LEGACY_SIM
from deva.simulation.runner import aggregate_replicates, evaluate_replicate
from deva.simulation.scenarios import FIXED_NULL_THRESHOLDS, SCENARIOS, STRESS


def _task(sc, name, methods):
    return {"key": name, "seed": 5, "scenario": dict(sc, K=4), "scenario_name": name, "methods": methods,
            "sb_configs": {"SB-DEVA-R v2": V2_CANDIDATES["V2-UncondR1"].to_dict(), "SB-DEVA-R legacy": LEGACY_SIM.to_dict()},
            "thresholds": FIXED_NULL_THRESHOLDS, "online_source": "SB-DEVA-R v2"}


def test_runner_null_and_outbreak():
    methods = ["SB-DEVA-R v2", "SB-DEVA-R legacy", "B7_prov_bh", "B8_bayes_nowcast", "e-LOND", "SR-e-detector", "e-process-eBH"]
    rn = evaluate_replicate(_task(STRESS["S10_closure_null"], "null", methods))
    for m in methods:
        assert "panel_fwer" in rn["methods"][m] and "fa_per_year" in rn["methods"][m]
    assert rn["methods"]["SB-DEVA-R v2"]["alarms_on_closed_days"] == 0
    ro = evaluate_replicate(_task(SCENARIOS["S2"], "s2", methods))
    assert "det_14" in ro["methods"]["SB-DEVA-R v2"]
    agg = aggregate_replicates([rn])
    assert "null_arl" in agg["SB-DEVA-R v2"]

"""Revision r3, S-08: quiet windows on weekly panels."""

from deva.experiments.empirical import quiet_steps


def test_quiet_steps_weekly_conversion():
    assert quiet_steps(60, weekly=False) == 60
    assert quiet_steps(45, weekly=True) == 7 and quiet_steps(60, weekly=True) == 9
    assert quiet_steps(90, weekly=True) == 13

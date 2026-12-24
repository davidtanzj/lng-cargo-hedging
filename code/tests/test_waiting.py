"""Waiting minus committing, added up as cash, equals switching + futures - fees."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
from lnghedge import engine as E
from lnghedge.waiting import cash_both_ways
from test_engine import Flat


def test_cash_from_both_choices_gives_the_extra_result():
    M = Flat(45); rng = np.random.default_rng(2); d = np.arange(45)
    for start in (9., 11.2, 14.):
        j, e = start + .3 * rng.standard_normal(45).cumsum(), 10 + .3 * rng.standard_normal(45).cumsum()
        for freq in ("once", "weekly"):
            for lag in (0, 1):
                wait, commit = cash_both_ways(M, d, j, e, E.rule_two, freq, lag=lag)
                n = max(j[-1] - e[-1] - 1.2, 0) - max(j[0] - e[0] - 1.2, 0) + E.run_hedge(M, d, j, e, E.rule_two, freq, 1.2, .025, lag=lag)[0]
                assert np.isclose(wait - commit, n)


def test_a_worthless_option_still_pays_through_its_hedge():
    """Asia minus shipping equals Europe today and will end 2 above or 2 below: half the cargo hedged earns 1 either way."""
    half = lambda *a: (.5, .5)
    for end in (13.2, 9.2):
        wait, commit = cash_both_ways(Flat(2), np.arange(2), np.array([11.2, end]), np.array([10., 10.]), half, "once", fee=0, lag=0)
        assert np.isclose(wait - commit, 1)

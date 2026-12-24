"""The day-by-day engine, the fair-market simulator, and the invented markets."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import pandas as pd
from lnghedge import engine as E, worlds as W


class Flat:
    """A market with constant volatility, enough for one hedge."""
    def __init__(self, n):
        self.days = pd.bdate_range("2030-01-01", periods=n)
        self.v_gap, self.v_j, self.v_t, self.rho = np.full(n, 4.0), np.full(n, .5), np.full(n, .5), np.full(n, .8)


def test_lock_earns_the_change_in_the_gap():
    M = Flat(20); j, t = np.linspace(13, 15, 20), np.linspace(10, 9, 20)
    pnl, traded, _ = E.run_rule(M, np.arange(20), j, t, E.rule_lock, None, 1.2, 0.025)
    assert np.isclose(pnl, -((15 - 9) - (13 - 10)) - 0.10) and np.isclose(traded, 4)


def test_next_close_misses_the_first_day():
    M = Flat(20); j, t = np.full(20, 13.0), np.full(20, 10.0); j[1:] = 14
    now, late = (E.run_rule(M, np.arange(20), j, t, E.rule_lock, None, 1.2, 0, lag=k)[0] for k in (0, 1))
    assert np.isclose(now, -1) and np.isclose(late, 0)


def test_two_market_shares_and_expiry():
    M = Flat(5); a, b = E.rule_two(M, 0, 11.2, 10.0, 1.2, .25)
    assert 0 < b < .5 < a < 1
    assert np.allclose(E.rule_two(M, 0, 15.0, 10.0, 1.2, 1e-6), 1) and np.allclose(E.rule_gap(M, 0, 9.0, 10.0, 1.2, 1e-6), 0)


def test_hedges_collect_the_option_value_in_a_fair_market():
    """Known volatility, no fees: same average for all, and closer to it with more trading."""
    o = W.run(1, 400, known_vol=True, fee=0, sj=.5, st=.6, rules=("none", "once", "weekly")); tv = o["tv"]
    miss = {k: np.sqrt(((o[k] - tv) ** 2).mean()) for k in ("none", "once", "weekly")}
    assert abs(o["weekly"].mean() - tv.mean()) < .01 and abs(o["once"].mean() - tv.mean()) < .02
    assert miss["weekly"] < .4 * miss["once"] < .4 * miss["none"]


def test_swings_that_are_undone_have_the_requested_size():
    rng = np.random.default_rng(3); rj, rt, _ = W.history(rng, 400, 40, .5, .6, .8, undone=.5); x = np.cumsum(rj - rt, 1)
    v = lambda k: ((x[:, k:] - x[:, :-k]) ** 2).mean() / k
    assert abs(v(63) / v(5) - .5) < .05


def test_weekly_is_the_average_of_the_five_schedules():
    M = Flat(40); rng = np.random.default_rng(1); j, t = 11 + rng.standard_normal(40).cumsum() * .3, np.full(40, 10.0); d = np.arange(40)
    for lag in (0, 1):
        one = [E.run_rule(M, d, j, t, E.rule_gap, 5, 1.2, .025, lag=lag, start=s) for s in range(5)]
        got = E.run_hedge(M, d, j, t, E.rule_gap, "weekly", 1.2, .025, lag=lag)
        assert np.isclose(got[0], np.mean([x[0] for x in one])) and np.isclose(got[1], np.mean([x[1] for x in one]))
        assert np.isclose(E.run_hedge(M, d, j, t, E.rule_gap, "weekly, one day", 1.2, .025, lag=lag)[0], one[0][0])
        assert len({round(x[0], 6) for x in one}) == 5

"""Steps 5 to 8: one engine that runs any hedge through a cargo's life, day by day.

A hedge is a rule that, on each trading day it is allowed to trade, returns
    (JKM sold, TTF bought)   as shares of the cargo.
Positions set at a day's close earn the price change from that close to the next.
Nothing after that close is used. All money is USD per MMBtu of cargo.
"""
import numpy as np
import pandas as pd
from scipy.stats import norm

from .model import WEEK, WINDOW, MONTHS_AHEAD

# "weekly" hedges a fifth of the cargo on each of the five possible weekly schedules, so that no result
# depends on which day of the week the desk trades. "weekly, one day" trades the whole cargo every fifth
# day counted from day one, the schedule fixed before any result was seen.
STEP = {"once": None, "monthly": 21, "weekly": 5, "weekly, one day": 5, "daily": 1}
SPREAD = {"weekly"}


class Market:
    """Price tables by delivery month plus the volatility estimates each rule may use."""

    def __init__(self, panel, asia_lag=1, months_ahead=MONTHS_AHEAD, window=WINDOW, halflife=None):
        p = panel.copy()
        p["delivery"] = pd.PeriodIndex(p.delivery.astype(str), freq="M")
        tab = {c: p.pivot(index="date", columns="delivery", values=c) for c in ("jkm", "ttf", "eulng")}
        days = tab["jkm"].dropna(how="all").index.intersection(tab["ttf"].dropna(how="all").index)
        self.days = days
        self.jkm, self.ttf, self.eulng = (tab[c].reindex(days) for c in ("jkm", "ttf", "eulng"))
        self.asia_lag = asia_lag
        self._vols(months_ahead, window, halflife)

    def _vols(self, ahead, window, halflife):
        n, d = len(self.days), {k: np.full(len(self.days), np.nan) for k in ("gap", "j", "t", "rel")}
        for i in range(WEEK, n):
            e = self.days[i].to_period("M") + ahead
            a = e + self.asia_lag
            if e not in self.ttf or a not in self.jkm:
                continue
            j1, j0 = self.jkm[a].iat[i], self.jkm[a].iat[i - WEEK]
            t1, t0 = self.ttf[e].iat[i], self.ttf[e].iat[i - WEEK]
            d["gap"][i] = (j1 - t1) - (j0 - t0)
            d["rel"][i] = d["gap"][i] / t0
            d["j"][i], d["t"][i] = np.log(j1 / j0), np.log(t1 / t0)
        w = pd.DataFrame(d, index=self.days)
        self.weekly = w
        r = w.ewm(halflife=halflife, min_periods=60) if halflife else w.rolling(window, min_periods=120)
        k = np.sqrt(252 / WEEK)
        s = r.std() * k
        self.v_gap, self.v_rel, self.v_j, self.v_t = s.gap.values, s.rel.values, s.j.values, s.t.values
        pair = w[["j", "t"]].dropna()
        rr = pair.ewm(halflife=halflife, min_periods=60) if halflife else pair.rolling(window, min_periods=120)
        self.rho = rr.corr().xs("j", level=1)["t"].reindex(self.days).ffill().values


# ---- rules: each returns (JKM sold, TTF bought) -------------------------------------------------
def rule_none(M, i, j, t, ship, yrs):
    return 0.0, 0.0


def rule_lock(M, i, j, t, ship, yrs):
    on = float(j - t > ship)
    return on, on


def rule_gap(M, i, j, t, ship, yrs, scale=1.0):
    d = norm.cdf((j - t - ship) / max(scale * M.v_gap[i] * np.sqrt(yrs), 1e-9))
    return d, d


def rule_scaled(M, i, j, t, ship, yrs):
    """Gap model whose dollar volatility is a share of today's TTF price."""
    d = norm.cdf((j - t - ship) / max(M.v_rel[i] * t * np.sqrt(yrs), 1e-9))
    return d, d


def rule_two(M, i, j, t, ship, yrs):
    """Two markets with percentage volatilities (Kirk's formula): different share in each leg."""
    k = t + ship
    w = t / k
    v = np.sqrt(max(M.v_j[i] ** 2 + (w * M.v_t[i]) ** 2 - 2 * M.rho[i] * M.v_j[i] * w * M.v_t[i], 1e-8) * yrs)
    d1 = (np.log(j / k) + v * v / 2) / v
    return norm.cdf(d1), norm.cdf(d1 - v)


RULES = {"none": (rule_none, "once"), "lock": (rule_lock, "once"), "relock weekly": (rule_lock, "weekly"),
         "gap once": (rule_gap, "once"), "gap monthly": (rule_gap, "monthly"), "gap weekly": (rule_gap, "weekly"),
         "gap daily": (rule_gap, "daily"), "two once": (rule_two, "once"), "two monthly": (rule_two, "monthly"),
         "two weekly": (rule_two, "weekly"), "two daily": (rule_two, "daily"),
         "scaled once": (rule_scaled, "once"), "scaled weekly": (rule_scaled, "weekly"),
         "gap weekly, one day": (rule_gap, "weekly, one day"), "two weekly, one day": (rule_two, "weekly, one day")}


def run_rule(M, days, j, t, rule, step, ship, fee, trace=False, lag=0, start=0):
    """days: row numbers in M; j, t: that cargo's prices on those days. ship may vary by day.
    start (0 to step - 1) shifts every trade after the first by that many days.
    lag=1 trades at the next day's close instead of the close that produced the signal.
    Returns futures profit after fees, amount traded, worst running futures loss."""
    n = len(days)
    ship = np.broadcast_to(ship, n)
    end = M.days[days[-1]]
    a = b = pnl = traded = low = 0.0
    path = []
    for q in range(n - 1):
        k = q - lag  # day whose close gives the signal
        if k == 0 or (k > 0 and step and k % step == start):
            yrs = max((end - M.days[days[k]]).days, 1) / 365
            x, y = rule(M, days[k], j[k], t[k], ship[k], yrs)
            traded += abs(x - a) + abs(y - b)
            pnl -= fee * (abs(x - a) + abs(y - b))
            a, b = x, y
        pnl += -a * (j[q + 1] - j[q]) + b * (t[q + 1] - t[q])
        low = min(low, pnl)
        path.append((M.days[days[q]], a, b, pnl))
    traded += abs(a) + abs(b)
    pnl -= fee * (abs(a) + abs(b))
    return (pnl, traded, min(low, pnl)) + ((path,) if trace else ())


def run_hedge(M, days, j, t, rule, freq, ship, fee, trace=False, lag=0):
    """run_rule at a named frequency. "weekly" splits the cargo equally over the five weekly schedules."""
    step = STEP[freq]
    if freq not in SPREAD:
        return run_rule(M, days, j, t, rule, step, ship, fee, trace, lag)
    runs = [run_rule(M, days, j, t, rule, step, ship, fee, True, lag, s) for s in range(step)]
    path = [(p[0][0], *np.mean([x[1:] for x in p], 0)) for p in zip(*(r[3] for r in runs))]
    pnl, traded = np.mean([r[0] for r in runs]), np.mean([r[1] for r in runs])
    low = min(0.0, pnl, min(x[3] for x in path))
    return (pnl, traded, low) + ((path,) if trace else ())


def run_all(M, tl, rules=RULES, ship=1.20, fee=0.025, lag=0):
    """Every rule on every cargo. tl: timeline table with prices attached."""
    rows = []
    for c in tl.itertuples():
        A, E = pd.Period(c.asia_month), pd.Period(c.europe_month)
        s, e = M.days.get_loc(pd.Timestamp(c.hedge_start)), M.days.get_loc(pd.Timestamp(c.deadline))
        d = np.arange(s, e + 1)
        j, t = M.jkm[A].values[d], M.ttf[E].values[d]
        ok = ~np.isnan(j + t)
        d, j, t = d[ok], j[ok], t[ok]
        gap0, gap1 = j[0] - t[0], j[-1] - t[-1]
        base = {"cargo": c.cargo, "hedge_start": c.hedge_start, "deadline": c.deadline, "gap0": gap0, "gap1": gap1,
                "ttf0": t[0], "vol": M.v_gap[d[0]], "day1": max(gap0 - ship, 0), "choice": max(gap1 - ship, 0)}
        for name, (rule, freq) in rules.items():
            pnl, tr, low = run_hedge(M, d, j, t, rule, freq, ship, fee, lag=lag)
            base[name], base["T:" + name], base["L:" + name] = base["choice"] - base["day1"] + pnl, tr, low
        rows.append(base)
    return pd.DataFrame(rows)

"""The hedges, and the scorecard they all share.

All figures are USD per MMBtu. For each cargo:
    gap    = JKM (Asia month) - TTF (Europe month)
    choice = max(gap on the deadline - extra shipping, 0)    extra profit from being able to pick Asia
    day1   = max(gap at the start - extra shipping, 0)       profit that could be fixed on day one
    result = choice + futures profit - trading costs - day1

no hedge : no futures.
lock gap : if day1 > 0, sell one JKM and buy one TTF at the start, close both on the deadline.
           Otherwise there is nothing to lock, so do nothing.
model once: sell `delta` JKM and buy `delta` TTF at the start, whatever the gap, and leave it.
"""
import numpy as np
import pandas as pd

from .model import gap_option

SHIP = 1.20   # placeholder extra cost of sailing to Asia
FEE = 0.025   # assumed cost per leg each time it is traded


def score_cargoes(tl, ship=SHIP, fee=FEE):
    """tl: output of timeline.attach_prices. One row per cargo with both strategies' results."""
    out = tl[["cargo", "hedge_start", "deadline"]].copy()
    out["gap0"] = tl.jkm_hedge_start - tl.ttf_hedge_start
    out["gap1"] = tl.jkm_deadline - tl.ttf_deadline
    out["day1"] = (out.gap0 - ship).clip(lower=0)
    out["choice"] = (out.gap1 - ship).clip(lower=0)
    lock = out.day1 > 0
    futures = np.where(lock, -(out.gap1 - out.gap0) - 4 * fee, 0.0)  # two legs, opened and closed
    out["locked"] = lock
    out["none"] = out.choice - out.day1
    out["lock"] = out.choice + futures - out.day1
    return out


def add_model_once(out, vol, ship=SHIP, fee=FEE):
    """Add the one-time model hedge. vol: dollar volatility by date (Series)."""
    out = out.copy()
    start, end = pd.to_datetime(out.hedge_start), pd.to_datetime(out.deadline)
    out["vol"] = vol.reindex(start).values
    out["delta"], out["value0"] = gap_option(out.gap0, ship, out.vol, (end - start).dt.days / 365)
    out["model"] = out.choice - out.delta * (out.gap1 - out.gap0) - 4 * fee * out.delta - out.day1
    return out


def summary(x):
    """Average, spread, average of the worst 5%, and worst single cargo."""
    x = np.sort(np.asarray(x, float))
    k = max(1, round(0.05 * len(x)))
    return {"n": len(x), "average": x.mean(), "spread": x.std(ddof=1), "worst5": x[:k].mean(),
            "worst": x[0], "losers": int((x < -1e-9).sum())}


def bootstrap_diff(a, b, block=6, reps=5000, seed=1):
    """90% range for average(b) - average(a), resampling blocks of neighbouring cargoes."""
    d = np.asarray(b, float) - np.asarray(a, float)
    n, rng = len(d), np.random.default_rng(seed)
    starts = rng.integers(0, n, (reps, -(-n // block)))
    idx = ((starts[:, :, None] + np.arange(block)) % n).reshape(reps, -1)[:, :n]
    return np.percentile(d[idx].mean(1), [5, 95])

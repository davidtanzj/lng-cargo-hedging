"""A fair market built from the real one.

If futures prices are fair, no hedge can change the average result (before fees); it can only change
the risk. To see what luck alone could produce, take every real day's percentage moves in Asia and
Europe and flip both signs together at random. Sizes, crisis days, and the link between the two
markets stay as they were; any trend is removed. Overlapping cargoes share the same flips.
"""
import numpy as np
import pandas as pd
from scipy.stats import norm

from .engine import SPREAD, STEP


def _shares(kind, M, i, j, t, ship, yrs):
    if kind == "none":
        z = np.zeros_like(j); return z, z
    if kind == "lock":
        z = (j - t > ship).astype(float); return z, z
    if kind == "gap":
        d = norm.cdf((j - t - ship) / max(M.v_gap[i] * np.sqrt(yrs), 1e-9)); return d, d
    k = t + ship; w = t / k
    v = np.sqrt(np.maximum(M.v_j[i]**2 + (w*M.v_t[i])**2 - 2*M.rho[i]*M.v_j[i]*w*M.v_t[i], 1e-8) * yrs)
    d1 = (np.log(np.maximum(j, 1e-6) / k) + v*v/2) / v
    return norm.cdf(d1), norm.cdf(d1 - v)


KINDS = {"none": ("none", "once"), "lock": ("lock", "once"), "gap once": ("gap", "once"), "gap weekly": ("gap", "weekly"),
         "two once": ("two", "once"), "two weekly": ("two", "weekly"), "two daily": ("two", "daily"),
         "gap weekly, one day": ("gap", "weekly, one day"), "two weekly, one day": ("two", "weekly, one day")}


def simulate(M, tl, sims, seed=1, ship=1.20, fee=0.025, lag=0, kinds=KINDS, flips=None):
    """Returns {rule: array (sims, cargoes)}. Simulation 0 is the real history. flips: ready-made signs, one row per history."""
    if flips is None:
        flips = np.random.default_rng(seed).choice([-1.0, 1.0], (sims, len(M.days))).astype(np.float32); flips[0] = 1
    out = {k: np.empty((sims, len(tl)), np.float32) for k in kinds}
    for c, row in enumerate(tl.itertuples()):
        A, E = pd.Period(row.asia_month), pd.Period(row.europe_month)
        s, e = M.days.get_loc(pd.Timestamp(row.hedge_start)), M.days.get_loc(pd.Timestamp(row.deadline))
        d = np.arange(s, e + 1); j, t = M.jkm[A].values[d], M.ttf[E].values[d]
        ok = ~np.isnan(j + t); d, j, t = d[ok], j[ok], t[ok]; f = flips[:, d[1:]]
        J = np.c_[np.full(sims, j[0]), j[0] * np.cumprod(1 + f * (j[1:]/j[:-1] - 1), 1)]
        Tt = np.c_[np.full(sims, t[0]), t[0] * np.cumprod(1 + f * (t[1:]/t[:-1] - 1), 1)]
        base = np.maximum(J[:, -1] - Tt[:, -1] - ship, 0) - max(j[0] - t[0] - ship, 0)
        for name, (kind, freq) in kinds.items():
            step = STEP[freq]; starts = range(step) if freq in SPREAD else (0,); total = np.zeros(sims)
            for s0 in starts:
                a = b = np.zeros(sims); pnl = np.zeros(sims)
                for q in range(len(d) - 1):
                    k = q - lag
                    if k == 0 or (k > 0 and step and k % step == s0):
                        yrs = max((M.days[d[-1]] - M.days[d[k]]).days, 1) / 365
                        x, y = _shares(kind, M, d[k], J[:, k], Tt[:, k], ship, yrs)
                        pnl -= fee * (np.abs(x - a) + np.abs(y - b)); a, b = x, y
                    pnl += -a * (J[:, q+1] - J[:, q]) + b * (Tt[:, q+1] - Tt[:, q])
                total += pnl - fee * (np.abs(a) + np.abs(b))
            out[name][:, c] = base + total / len(starts)
    return out

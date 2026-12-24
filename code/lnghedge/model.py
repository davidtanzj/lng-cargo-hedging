"""Step 4: the one-market (gap) option model.

Treat the gap itself as one price that wanders with a steady dollar volatility (Bachelier model):
    z     = (gap - shipping) / (volatility * sqrt(years to the deadline))
    delta = N(z)      share of the cargo to hedge; also the model's chance that Asia wins
    value = (gap - shipping) * N(z) + volatility * sqrt(years) * n(z)
"""
import numpy as np
import pandas as pd
from scipy.stats import norm

WINDOW = 252       # trading days of history (one year)
WEEK = 5           # weekly moves blur the different closing times in Asia and Europe
MONTHS_AHEAD = 3   # TTF month tracked for volatility: about the middle of the contract's hedge life


def gap_history(panel, asia_lag=1, months_ahead=MONTHS_AHEAD):
    """Weekly change in the gap, always comparing the same two contracts at both ends."""
    p = panel.dropna(subset=["jkm", "ttf"], how="all").copy()
    p["delivery"] = pd.PeriodIndex(p.delivery.astype(str), freq="M")
    j = p.pivot(index="date", columns="delivery", values="jkm")
    t = p.pivot(index="date", columns="delivery", values="ttf")
    days = j.dropna(how="all").index.intersection(t.dropna(how="all").index)
    j, t = j.loc[days], t.loc[days]
    out = pd.Series(np.nan, index=days)
    for i in range(WEEK, len(days)):
        e = days[i].to_period("M") + months_ahead
        a = e + asia_lag
        if e in t and a in j:
            now = j[a].iat[i] - t[e].iat[i]
            out.iat[i] = now - (j[a].iat[i - WEEK] - t[e].iat[i - WEEK])
    return out


def gap_vol(weekly, window=WINDOW, halflife=None):
    """Volatility in dollars per year, known at each day's close (uses that day and earlier only)."""
    if halflife:
        s = weekly.ewm(halflife=halflife, min_periods=60).std()
    else:
        s = weekly.rolling(window, min_periods=120).std()
    return s * np.sqrt(252 / WEEK)


def gap_option(gap, ship, vol, years):
    """Delta and value of the right to pick Asia."""
    sd = np.maximum(vol * np.sqrt(years), 1e-9)
    z = (gap - ship) / sd
    return norm.cdf(z), (gap - ship) * norm.cdf(z) + sd * norm.pdf(z)

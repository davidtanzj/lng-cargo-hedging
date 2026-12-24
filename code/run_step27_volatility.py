"""Why waiting earned less than the model's value: day-one value with the volatility the prices really had during each hedge.

The model's volatility comes from the past year's weekly moves. Here the same formula is fed the moves of each cargo's own
two prices while the hedge ran, measured weekly and daily, plus the past year's daily moves. Written after the final review."""
import numpy as np, pandas as pd
from scipy.stats import norm
from run_step24_waiting import M, cargo_list, model_value, SHIP, boot


def value(j, e, vj, ve, r, y):
    k = e + SHIP; w = e / k; v = np.sqrt(max(vj**2 + (w * ve)**2 - 2 * r * w * vj * ve, 1e-10) * y); a = np.log(j / k) / v + v / 2
    return j * norm.cdf(a) - k * norm.cdf(a - v) - max(j - k, 0)


def realised(j, e, step):
    a, b = (np.log(x[step:] / x[:-step]) for x in (j, e)); s = np.sqrt(252 / step)
    return np.sqrt((a**2).mean()) * s, np.sqrt((b**2).mean()) * s, (a * b).mean() / np.sqrt((a**2).mean() * (b**2).mean())


def rows():
    o = []; days = M.days
    dj = np.full(len(days), np.nan); dt = dj.copy()
    for i in range(1, len(days)):
        e = days[i].to_period("M") + 3; a = e + M.asia_lag
        if e in M.ttf and a in M.jkm: dj[i], dt[i] = np.log(M.jkm[a].iat[i] / M.jkm[a].iat[i-1]), np.log(M.ttf[e].iat[i] / M.ttf[e].iat[i-1])
    past = pd.DataFrame(dict(j=dj, t=dt)); sd = past.rolling(252, min_periods=120).std() * np.sqrt(252); rho = past.rolling(252, min_periods=120).corr().xs("j", level=1)["t"]
    for g, n, d, j, e, t in cargo_list():
        y = max((days[d[-1]] - days[d[0]]).days, 1) / 365; i = d[0]
        o.append(dict(group=g, cargo=n, W=model_value(i, j[0], e[0], y), weekly=value(j[0], e[0], *realised(j, e, 5), y), daily=value(j[0], e[0], *realised(j, e, 1), y), pastdaily=value(j[0], e[0], sd.j[i], sd.t[i], rho[i], y)))
    return pd.DataFrame(o)


if __name__ == "__main__":
    pd.set_option("display.width", 200); R = rows(); print(R.groupby("group")[["W", "weekly", "daily", "pastdaily"]].mean().round(3).rename(columns=dict(weekly="weekly moves during hedge", daily="daily moves during hedge", pastdaily="past year, daily moves")).to_string())
    for g, b in (("calm", 6), ("crisis", 6), ("LNG", 3)): q = R[R.group == g]; print(g, "W minus value at realised weekly volatility", round((q.W - q.weekly).mean(), 3), boot(q.W - q.weekly, b).round(3), "share of cargoes where W was higher", round((q.W > q.weekly).mean(), 2))

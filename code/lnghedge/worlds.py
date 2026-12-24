"""Invented markets where the right answer is known (step 13).

A cargo is hedged every 21 trading days and each hedge runs 63 days, so three hedges overlap at any
time, as in the real sample. All cargoes in a history share the same daily shocks. Settings:
    sj, st, rho   yearly volatility of Asia and Europe and their correlation
    undone        long-run size of the gap's swings: 1 = fair market; 0.5 = three-month moves in the
                  gap have half the variance that its weekly moves imply
    crisis        multiple of volatility in a crisis (starts about every five years, lasts about a year)
    jumps         yearly number of sudden moves, each four normal days in size
    known_vol     True: the hedge is told the true volatility. False: it uses the past year, as in the report
"""
import numpy as np
from scipy.optimize import brentq
from scipy.stats import norm

GAPDAYS, LIFE, WARM, WEEK = 21, 63, 257, 5


def pull_speed(undone):
    """Daily pull-back speed that gives this ratio of three-month to weekly variance (per day)."""
    if undone >= 1: return 0.0
    f = lambda k: ((1 - np.exp(-k * LIFE)) / LIFE) / ((1 - np.exp(-k * WEEK)) / WEEK) - undone
    return brentq(f, 1e-6, 2)


def rolling_sd(x, w=252, minp=120):
    c = np.cumsum(np.insert(x, 0, 0, axis=1), 1); s = np.cumsum(np.insert(x * x, 0, 0, axis=1), 1)
    m = (c[:, w:] - c[:, :-w]) / w
    return np.sqrt(np.maximum((s[:, w:] - s[:, :-w]) / w - m * m, 1e-12))


def history(rng, S, n, sj, st, rho, undone=1.0, crisis=1.0, jumps=0.0):
    """Daily log moves of Asia and Europe (S histories), split into a shared part and the gap's part."""
    T = WARM + GAPDAYS * n + LIFE
    a, b = rng.standard_normal((2, S, T))
    if jumps:
        hit = rng.random((S, T)) < jumps / 252; size = rng.choice([-4.0, 4.0], (S, T)); a = a + hit * size
        hit = rng.random((S, T)) < jumps / 252; size = rng.choice([-4.0, 4.0], (S, T)); b = b + hit * size
    mult = np.ones((S, T))
    if crisis > 1:
        on = rng.random(S) < 1 / 6; u = rng.random((S, T))
        for i in range(T):
            on = np.where(on, u[:, i] > 1 / 252, u[:, i] < 1 / 1260); mult[:, i] = np.where(on, crisis, 1)
    rj = sj * mult * a / np.sqrt(252); rt = st * mult * (rho * a + np.sqrt(1 - rho**2) * b) / np.sqrt(252)
    x = rj - rt; k = pull_speed(undone)
    if k:
        X = np.zeros(S); y = np.empty_like(x)
        for i in range(T): d = -k * X + x[:, i]; X = X + d; y[:, i] = d
        rj, rt = rj + (y - x) / 2, rt - (y - x) / 2
    return rj, rt, mult


def kirk(j, t, ship, vj, vt, rho, yrs):
    k = t + ship; w = t / k; v = np.sqrt(np.maximum(vj**2 + (w*vt)**2 - 2*rho*vj*w*vt, 1e-8) * yrs)
    d1 = (np.log(np.maximum(j, 1e-6) / k) + v * v / 2) / v
    return norm.cdf(d1), norm.cdf(d1 - v), j * norm.cdf(d1) - k * norm.cdf(d1 - v)


def run(seed, S, n=94, sj=.5, st=.5, rho=.8, undone=1.0, crisis=1.0, jumps=0.0, known_vol=False, fee=.025, lag=0, t0=10.0, ship=1.2, gap_sd=1.5,
        rules=("none", "lock", "once", "weekly")):
    """Result of every rule on every cargo: {rule: (histories, cargoes)}, plus day-one time value ('tv')."""
    rng = np.random.default_rng(seed); rj, rt, mult = history(rng, S, n, sj, st, rho, undone, crisis, jumps)
    if not known_vol:
        w = lambda r: np.cumsum(np.insert(r, 0, 0, axis=1), 1); cj, ct = w(rj), w(rt)
        wj, wt = cj[:, WEEK:] - cj[:, :-WEEK], ct[:, WEEK:] - ct[:, :-WEEK]; q = np.sqrt(252 / WEEK)
        Vj, Vt, Vd = rolling_sd(wj) * q, rolling_sd(wt) * q, rolling_sd(wj - wt) * q; R = np.clip((Vj**2 + Vt**2 - Vd**2) / (2 * Vj * Vt), -.999, .9999); off = 252 + WEEK - 1
    # starting gaps persist from cargo to cargo, as in the real sample
    g = np.empty((S, n)); g[:, 0] = rng.standard_normal(S)
    for c in range(1, n): g[:, c] = .85 * g[:, c - 1] + np.sqrt(1 - .85**2) * rng.standard_normal(S)
    g = .3 + gap_sd * g; out = {k: np.empty((S, n)) for k in (*rules, "tv")}
    for c in range(n):
        s = WARM + GAPDAYS * c; J = np.exp(np.cumsum(np.c_[np.zeros(S), rj[:, s+1:s+LIFE+1]], 1)) * np.maximum(t0 + g[:, [c]], 1); T = np.exp(np.cumsum(np.c_[np.zeros(S), rt[:, s+1:s+LIFE+1]], 1)) * t0
        day1 = np.maximum(J[:, 0] - T[:, 0] - ship, 0); base = np.maximum(J[:, -1] - T[:, -1] - ship, 0) - day1; dJ, dT = np.diff(J, axis=1), np.diff(T, axis=1)
        def vols(i): return (sj * mult[:, s + i], st * mult[:, s + i], rho) if known_vol else (Vj[:, s + i - off], Vt[:, s + i - off], R[:, s + i - off])
        memo = {}
        def share(k):
            if k not in memo: memo[k] = kirk(J[:, k], T[:, k], ship, *vols(k), (LIFE - k) / 252)[:2]
            return memo[k]
        for r in rules:
            if r == "none": out[r][:, c] = base; continue
            step = {"weekly": 5, "daily": 1}.get(r, 10**6); starts = range(5) if r == "weekly" else (0,); out[r][:, c] = base   # weekly: a fifth on each schedule
            for s0 in starts:
                a = b = np.zeros(S); pnl = np.zeros(S)
                for q in range(LIFE):
                    k = q - lag
                    if k == 0 or (k > 0 and k % step == s0):
                        if r == "lock": x = y = (J[:, 0] - T[:, 0] > ship).astype(float)
                        else: x, y = share(k)
                        pnl -= fee * (np.abs(x - a) + np.abs(y - b)); a, b = x, y
                    pnl += -a * dJ[:, q] + b * dT[:, q]
                out[r][:, c] += (pnl - fee * (np.abs(a) + np.abs(b))) / len(starts)
        out["tv"][:, c] = kirk(J[:, 0], T[:, 0], ship, *vols(0), LIFE / 252)[2] - day1
    return out


def boot_weights(n, B=500, block=6, seed=3):
    """Each row: how often each cargo is drawn when blocks of consecutive cargoes are resampled."""
    rng = np.random.default_rng(seed); W = np.zeros((B, n))
    for b in range(B):
        i = (rng.integers(0, n, int(np.ceil(n / block)))[:, None] + np.arange(block)).ravel()[:n] % n; np.add.at(W[b], i, 1)
    return W / n


def detect(d, W):
    """Share of histories whose 90% resampling range lies wholly above, and wholly below, zero."""
    m = d @ W.T; lo, hi = np.percentile(m, [5, 95], axis=1); return np.mean(lo > 0), np.mean(hi < 0)

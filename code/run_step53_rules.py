"""Step 53: three candidate rules that combine Kirk and rolling intrinsic, in simulated markets and on the cargoes.
until: Kirk's shares until Asia pays, then the whole cargo. distance: Kirk if Asia starts a full swing behind, otherwise rolling intrinsic. split: half on each."""
import sys, numpy as np, pandas as pd
import run_step52_cutoff as R
from scipy.stats import norm
FEE, RT, SHIP = .025, .10, 1.2


def follow(g, p, r, dJ, dT, kind, lag=1, step=5):
    """Futures result after fees. g: gap after shipping, p and r: Kirk's two shares, one column per day; rows are histories."""
    m = dJ.shape[1]; tot = 0
    for s0 in range(step):
        a = u = v = pnl = np.zeros(len(g))
        for q in range(m):
            k = q - lag
            if k == 0 or (k > 0 and k % step == s0):
                a = np.where(g[:, k] > RT, 1., np.where(g[:, k] < -RT, 0., a))
                x, y = (a, a) if kind == "rolling" else (p[:, k], r[:, k]) if kind == "kirk" else (np.where(a > 0, 1., p[:, k]), np.where(a > 0, 1., r[:, k]))
                pnl = pnl - FEE * (abs(x - u) + abs(y - v)); u, v = x, y
            pnl = pnl + v * dT[:, q] - u * dJ[:, q]
        tot = tot + pnl - FEE * (u + v)
    return tot / step


def combine(o, far):
    o["distance"] = np.where(far, o["kirk"], o["rolling"]); o["split"] = (o["kirk"] + o["rolling"]) / 2; return o


def simulate(x, y, Z, t0=10., rho=.8):
    n = R.LIFE; j0 = t0 + SHIP + x; s = y / np.sqrt(.25 * (j0**2 + t0**2 - 2 * rho * j0 * t0)); A, B = Z; c, d = s * np.sqrt((1 + rho) / 2), s * np.sqrt((1 - rho) / 2); tm = np.arange(n + 1) / 252
    J, T = (p * np.exp(c * A + q * d * B - s * s * tm / 2) for p, q in ((j0, 1), (t0, -1))); g = J - T - SHIP; k = T[:, :-1] + SHIP; w = T[:, :-1] / k
    z = np.sqrt(s * s * (1 + w * w - 2 * rho * w) * (n - np.arange(n)) / 252); a = np.log(J[:, :-1] / k) / z + z / 2; p, r = norm.cdf(a), norm.cdf(a - z)
    b = np.maximum(g[:, -1], 0) - max(x, 0); return combine({h: b + follow(g, p, r, np.diff(J), np.diff(T), h) for h in ("rolling", "kirk", "until")}, x <= -y)


RULES = ("kirk", "until", "distance", "split")
if __name__ == "__main__" and sys.argv[1] == "sim":
    for u in (1, .5):
        Z = R.shocks(u, S=4000); allr = {h: [] for h in RULES}
        for y in (1, 2, 4):
            G = [(m, simulate(m * y, y, Z)) for m in np.arange(-2, 2.1, .5)]
            for h in RULES: allr[h].append(np.mean([(o[h] - o["rolling"]).mean() for _, o in G]))
            print(f"undone {u}, swing {y}: until less rolling by distance", {float(m): round(float((o['until'] - o['rolling']).mean()), 2) for m, o in G})
        print(f"undone {u}: average less rolling intrinsic", {h: (round(float(np.mean(v)), 3), np.round(v, 3).tolist()) for h, v in allr.items()})
elif __name__ == "__main__":
    from run_step46_which_formula import M, C, share, down, ci
    mean = lambda x, ax=0: x.mean(ax); rows = {0: [], 1: []}
    for g, n, d, j, e, t in C:
        G = j - e - SHIP; left = [max((M.days[d[-1]] - M.days[i]).days, 1) / 365 for i in d[:-1]]; P = np.array([share("kirk", M, d[q], j[q], e[q], left[q]) for q in range(len(d) - 1)], float).T
        b = max(G[-1], 0) - max(G[0], 0)
        for lag in rows: rows[lag].append(dict(group=g, cargo=str(n), far=G[0] <= -M.v_gap[d[0]] * .5, **{h: float(v) for h, v in combine({h: b + follow(G[None], P[:1], P[1:], np.diff(j)[None], np.diff(e)[None], h, lag)[0] for h in ("rolling", "kirk", "until")}, G[0] <= -M.v_gap[d[0]] * .5).items()}))
    for lag, w in rows.items():
        r = pd.DataFrame(w)
        for nm, z, b in (("other months", r[r.group == "calm"], 6), ("crisis", r[r.group == "crisis"], 6), ("2022", r[(r.group == "crisis") & r.cargo.between("2022-04", "2023-03")], 3), ("2026", r[(r.group == "calm") & (r.cargo >= "2026-04")], 3), ("LNG futures test", r[r.group == "LNG"], 3)):
            print(f"\ndelay {lag} | {nm} ({len(z)}), starts a swing behind on {z.far.sum()}; rolling {z['rolling'].mean():.3f} / {down(z['rolling'].values):.3f}")
            for h in RULES: print(f"  {h:9s} {z[h].mean():.3f} / {down(z[h].values):.3f}  less rolling: average {ci(z[h].values, z['rolling'].values, mean, b)}, downside {ci(z[h].values, z['rolling'].values, down, b)}")

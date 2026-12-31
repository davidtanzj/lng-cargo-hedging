"""Step 47: a hedge that expects the Asia-Europe gap to drift back to its usual level, against Kirk, Bachelier, and rolling intrinsic.
Modes: main | luck BLOCK N"""
import sys, numpy as np, pandas as pd
from scipy.stats import norm
from lnghedge import engine as E
import run_step46_which_formula as W
from run_step46_which_formula import M, P, C, GROUPS, pick, down, ci, signs, FEE, SHIP, KNOWN, NOW
from run_step38_rolling_intrinsic import RT
WEEK = 5
lev = np.full(len(M.days), np.nan)      # gap at the start of each week, same contract as that week's move
for i in range(WEEK, len(M.days)):
    e = M.days[i].to_period("M") + 3; a = e + 1
    if e in M.ttf and a in M.jkm: lev[i] = M.jkm[a].iat[i - WEEK] - M.ttf[e].iat[i - WEEK]


def fit(window):
    x, y = pd.Series(lev), pd.Series(M.weekly.gap.values); ok = (x + y).notna(); x, y = x.where(ok), y.where(ok); r = lambda z: z.rolling(window, min_periods=120).mean()
    mx, my = r(x), r(y); b = (r(x * y) - mx * my) / (r(x * x) - mx**2); a = my - b * mx; res = r(y * y) - my**2 - b**2 * (r(x * x) - mx**2)
    q = np.clip(-b.values, 0, .95); k = -np.log(1 - q) * 252 / WEEK; sd = np.sqrt(np.maximum(res.values, 1e-12))
    # weekly shock turned into a yearly rate, allowing for the pull inside the week
    s = np.where(k > 0, sd * np.sqrt(2 * np.maximum(k, 1e-12) / (1 - np.exp(-2 * np.maximum(k, 1e-12) * WEEK / 252))), M.v_gap); m = np.where(q > 0, (-a / b).values, 0.)
    return k, m, s


F1, F2 = fit(252), fit(504); HALF = (F1[0] / 2, F1[1], F1[2])
old = W.share


def share(kind, V, i, j, e, yrs):
    if kind != "pull": return old(kind, V, i, j, e, yrs)
    k, m, s = (z[i] for z in V); g = j - e
    if not k > 1e-6: return old("bach", M, i, j, e, yrs)
    f = np.exp(-k * yrs); x = f * norm.cdf((m + (g - m) * f - SHIP) / np.maximum(s * np.sqrt((1 - f * f) / (2 * k)), 1e-9)); return x, x


W.share = share
S = {"Kirk": ("kirk", M), "Bachelier": ("bach", M), "Pull-back": ("pull", F1)}; ALL = {**S, "Pull-back, two years": ("pull", F2), "Pull-back, half pull": ("pull", HALF)}
mean = lambda x, ax=0: x.mean(ax)


def roll(c, told):
    g, n, d, j, e, t = c; see = np.maximum(e - KNOWN[d], .5) if told else e; end = max(e[-1] - NOW[d[-1]], .5) if told else e[-1]; r = max(j[-1] - end - SHIP, 0) - max(j[0] - see[0] - SHIP, 0); h = j - see - SHIP
    for s0 in range(5):
        a = 0.
        for q in range(len(d) - 1):
            k = q - 1
            if k == 0 or (k > 0 and k % 5 == s0): x = 1. if h[k] > RT else 0. if h[k] < -RT else a; r -= 2 * FEE * abs(x - a) / 5; a = x
            r += a * ((e[q + 1] - e[q]) - (j[q + 1] - j[q])) / 5
        r -= 2 * FEE * a / 5
    return r


if __name__ == "__main__" and sys.argv[1] == "main":
    X = np.ones((1, len(M.days))); keep = {}
    for lab, (k, told, b) in GROUPS.items():
        cs = pick(k); r = pd.DataFrame([{**{n: v[0] for n, v in W.run(X, c, ALL, told).items()}, "Rolling intrinsic": roll(c, told), "k": F1[0][c[2][0]], "m": F1[1][c[2][0]], "start": c[2][0], "end": c[2][-1]} for c in cs], index=[c[1] for c in cs]); keep[lab] = r; print(f"\n{lab} ({len(r)}); day-one pull: median half-life {np.median(np.log(2) / np.maximum(r.k, 1e-9)) * 52:.1f} weeks, none on {(r.k < 1e-6).sum()}")
        H = ["Rolling intrinsic"] + list(ALL); print(pd.DataFrame({n: dict(average=r[n].mean(), downside=down(r[n].values), spread=r[n].std(), worst=r[n].min(), losers=(r[n] < 0).sum()) for n in H}).T.round(2).to_string())
        for n in list(ALL)[2:]:
            for o in ("Kirk", "Bachelier", "Rolling intrinsic"): print(f"  {n} - {o}: average {ci(r[n].values, r[o].values, mean, b)}, downside {ci(r[n].values, r[o].values, down, b)}, ahead on {(r[n] > r[o] + 1e-9).sum()}")
        D = r["Pull-back"] - r.Kirk; z = r.drop(D.nlargest(3).index); print(f"  without its three best against Kirk: average {ci(z['Pull-back'].values, z.Kirk.values, mean, b)}, downside {ci(z['Pull-back'].values, z.Kirk.values, down, b)}")
    # choosing in advance
    A = pd.concat([keep["outside crisis"], keep["crisis"]]).sort_values("start"); ch = []
    for x in A.itertuples():
        past = A[A.end < x.start].tail(12); ch.append(past[list(S)].mean().idxmax() if len(past) == 12 else "Kirk")
    A["choice"] = ch; A["chosen"] = [A.at[i, c] for i, c in zip(A.index, ch)]; A["best"] = A[list(S)].max(axis=1); cri = A.index.isin(keep["crisis"].index)
    print("\nchoosing by the last 12 finished cargoes:", pd.Series(ch).value_counts().to_dict())
    for t, z in (("all 94", A), ("crisis", A[cri]), ("outside", A[~cri])): print(f"  {t}: chosen {z.chosen.mean():.3f}, " + ", ".join(f"{s} {z[s].mean():.3f}" for s in S) + f", perfect hindsight {z.best.mean():.3f}; chosen - Kirk average {ci(z.chosen.values, z.Kirk.values, mean, 6)}, downside {ci(z.chosen.values, z.Kirk.values, down, 6)}; best one: {z[list(S)].idxmax(axis=1).value_counts().to_dict()}")
    print("correlation of results", A[list(S)].corr().round(2).to_dict())
elif __name__ == "__main__":
    blk, n = int(sys.argv[2]), int(sys.argv[3]); X = signs(np.random.default_rng(5), n + 1, len(M.days), blk)
    for lab, (k, told, b) in GROUPS.items():
        R = [W.run(X, c, S, told) for c in pick(k)]; Z = {z: np.array([x[z] for x in R]).T for z in S}
        for o in ("Kirk", "Bachelier"):
            a = (Z["Pull-back"] - Z[o]).mean(1); d = down(Z["Pull-back"], 1) - down(Z[o], 1); print(f"block {blk} | {lab} | pull-back - {o}: average {a[0]:+.2f}, random mean {a[1:].mean():+.2f}, as high {np.mean(a[1:] >= a[0]):.1%}; downside {d[0]:+.2f}, random mean {d[1:].mean():+.2f}, as low {np.mean(d[1:] <= d[0]):.1%}")

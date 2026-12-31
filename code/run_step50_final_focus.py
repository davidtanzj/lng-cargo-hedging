"""Step 50: the five hedges side by side. No hedge, rolling intrinsic, Kirk, Bachelier, and pull-back on the same cargoes:
average, downside, and each difference from rolling intrinsic; then the 2022 and 2026 crises, and the ACER LNG-price table: day-one and deadline values use that month's discount, and the hedge sees nothing or last month's."""
import numpy as np, pandas as pd
from run_step46_which_formula import M, C, share, down, ci, FEE, SHIP, KNOWN, NOW
from run_step47_pull_back import F1
from run_step38_rolling_intrinsic import RT
mean = lambda x, ax=0: x.mean(ax); H = ["No hedge", "Rolling intrinsic", "Bachelier", "Kirk", "Pull-back"]


def shares(h, i, j, s, d0, yrs, ship, disc):
    """Shares to sell in JKM and buy in Europe. s: the European price the hedge sees; disc moves the pull-back target when Europe is priced at LNG."""
    import run_step46_which_formula as W, run_step47_pull_back as P; W.SHIP = P.SHIP = ship
    if h == "Kirk": return P.old("kirk", M, i, j, s, yrs)
    if h == "Bachelier": return P.old("bach", M, i, j, s, yrs)
    return P.share("pull", (F1[0], F1[1] + disc, F1[2]), i, j, s, yrs)


def cargo(c, ship=SHIP, acer=False, told=0):
    g, n, d, j, e, t = c; b = NOW[d] if acer else 0 * NOW[d]; s = np.maximum(e - KNOWN[d], .5) if told else e; disc = (e - s) if told else (t - e)
    p = max(j[-1] - e[-1] + b[-1] - ship, 0) - max(j[0] - e[0] + b[0] - ship, 0); o = {"No hedge": p}; m = len(d) - 1
    for h in H[1:]:
        U = None if h == "Rolling intrinsic" else [shares(h, d[q], j[q], s[q], d[0], max((M.days[d[-1]] - M.days[d[q]]).days, 1) / 365, ship, disc[q]) for q in range(m)]; r = p
        for s0 in range(5):
            u = v = 0.
            for q in range(m):
                k = q - 1
                if k == 0 or (k > 0 and k % 5 == s0):
                    if U is None: z = j[k] - s[k] - ship; x = y = 1. if z > RT else 0. if z < -RT else u
                    else: x, y = map(float, U[k])
                    r -= FEE * (abs(x - u) + abs(y - v)) / 5; u, v = x, y
                r += (v * (e[q + 1] - e[q]) - u * (j[q + 1] - j[q])) / 5
            r -= FEE * (u + v) / 5
        o[h] = r
    return dict(group=g, cargo=n, start=str(M.days[d[0]].date()), end=str(M.days[d[-1]].date()), moved=int((j[0] - e[0] - ship > 0) != (j[-1] - e[-1] - ship > 0)), **o)


def show(lab, z, b):
    print(f"\n{lab} ({len(z)})")
    for h in H:
        x, r = z[h].values, z["Rolling intrinsic"].values
        print(f"  {h:18s} {x.mean():+.2f} / {down(x):.2f}  (${x.mean() * 3.66:+.1f}m / ${down(x) * 3.66:.1f}m)  worst {x.min():+.2f} losers {(x < -1e-9).sum()}" + ("" if h == "Rolling intrinsic" else f"  less rolling: average {ci(x, r, mean, b)}, downside {ci(x, r, down, b)}"))


if __name__ == "__main__":
    r = pd.DataFrame([cargo(c) for c in C]); T = r[r.group != "LNG"].sort_values("cargo"); L = r[r.group == "LNG"]
    show("other months", r[r.group == "calm"], 6); show("crisis", r[r.group == "crisis"], 6); show("all 94", T, 6); show("LNG futures", L, 3); show("LNG futures without May 2023", L[L.cargo != "2023-05"], 3)
    show("2022 crisis", T[(T.cargo >= "2022-04") & (T.cargo <= "2023-03")], 3); show("2026 crisis", T[(T.cargo >= "2026-04")], 3); show("2026 at LNG futures", L[L.cargo >= "2026-04"], 3)
    for a, b_, l in (("2022-04", "2023-03", "2022"), ("2026-04", "2027-01", "2026")): z = T[(T.cargo >= a) & (T.cargo <= b_)]; print(l, "starts", z.start.min(), z.start.max(), "ends", z.end.min(), z.end.max(), "moved", z.moved.sum())
    W = [c for c in C if c[0] == "crisis" and "2022-04" <= c[1] <= "2023-03"]
    for ship in (1.2, 3.62):
        for told in (0, 1): show(f"ACER, shipping {ship}, told {told}", pd.DataFrame([cargo(c, ship, True, told) for c in W]), 3)

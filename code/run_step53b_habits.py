"""Step 53b: how much trading speed and weekly adjusting matter for each hedge. Delay 0 trades at the price that gave the signal, which no desk can fully do."""
import numpy as np, pandas as pd
from run_step46_which_formula import M, C, share, down, ci
from run_step53_rules import follow, SHIP
mean = lambda x, ax=0: x.mean(ax); rows = []
for g, n, d, j, e, t in C:
    G = j - e - SHIP; left = [max((M.days[d[-1]] - M.days[i]).days, 1) / 365 for i in d[:-1]]; P = np.array([share("kirk", M, d[q], j[q], e[q], left[q]) for q in range(len(d) - 1)], float).T; b = max(G[-1], 0) - max(G[0], 0)
    f = lambda h, lag, step=5: float(b + follow(G[None], P[:1], P[1:], np.diff(j)[None], np.diff(e)[None], h, lag, step)[0])
    rows.append(dict(group=g, none=b, once=float(b + (P[1, 0] * (e[-1] - e[1]) - P[0, 0] * (j[-1] - j[1])) - .05 * (P[0, 0] + P[1, 0])), **{f"{h} {l}": f(h, l) for h in ("rolling", "kirk") for l in (0, 1, 2, 3)}))
r = pd.DataFrame(rows)
for nm, z, b in (("other months", r[r.group == "calm"], 6), ("crisis", r[r.group == "crisis"], 6), ("all 94", r[r.group != "LNG"], 6), ("LNG futures test", r[r.group == "LNG"], 3)):
    print(f"\n{nm} ({len(z)})")
    for h in ("rolling", "kirk"):
        print(f"  {h}: average / downside by days of delay", {l: (round(float(z[f'{h} {l}'].mean()), 2), round(float(down(z[f'{h} {l}'].values)), 2)) for l in (0, 1, 2, 3)}, "| delay 0 less delay 1: average", ci(z[f"{h} 0"].values, z[f"{h} 1"].values, mean, b), "downside", ci(z[f"{h} 0"].values, z[f"{h} 1"].values, down, b))
    print("  Kirk weekly less Kirk once: once", round(float(z.once.mean()), 2), "/", round(float(down(z.once.values)), 2), "| average", ci(z["kirk 1"].values, z.once.values, mean, b), "downside", ci(z["kirk 1"].values, z.once.values, down, b))
    print("  rolling less no hedge: average", ci(z["rolling 1"].values, z.none.values, mean, b), "downside", ci(z["rolling 1"].values, z.none.values, down, b))

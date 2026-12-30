"""Step 39: Kirk weekly against positions that never change."""
import numpy as np, pandas as pd
from lnghedge import engine as E
from run_step24_waiting import M, cargo_list, SHIP, FEE
from run_step38_rolling_intrinsic import ci, down, mean, rolling

C = cargo_list(); K = []
for g, n, d, j, e, t in C:
    x = E.run_hedge(M, d, j, e, E.rule_two, "weekly", SHIP, FEE, lag=1, trace=True); K.append((x, np.array([q[1:3] for q in x[3]])))
G = np.array([c[0] for c in C]); size = {g: np.concatenate([k[1] for k, h in zip(K, G) if h == g]).mean(0) for g in ("calm", "crisis", "LNG")}
size["94"] = np.concatenate([k[1] for k, h in zip(K, G) if h != "LNG"]).mean(0)
fixed = lambda a, b: (lambda M, i, j, t, ship, yrs: (a, b))
rows = []
for (g, n, d, j, e, t), (x, _) in zip(C, K):
    p = max(j[-1] - e[-1] - SHIP, 0) - max(j[0] - e[0] - SHIP, 0); r = dict(group=g, cargo=n, dgap=(j[-1] - e[-1]) - (j[1] - e[1]))
    L = {"Kirk": x, "half": E.run_hedge(M, d, j, e, fixed(.5, .5), "once", SHIP, FEE, lag=1), "same size": E.run_hedge(M, d, j, e, fixed(*size[g]), "once", SHIP, FEE, lag=1), "first day": E.run_hedge(M, d, j, e, E.rule_two, "once", SHIP, FEE, lag=1)}
    L["rolling"] = rolling(d, j, e)[:3]
    for k, (q, tr, lo) in ((k, v[:3]) for k, v in L.items()): r[k], r[k + "_low"], r[k + "_fut"] = p + q, lo, q
    rows.append(r)
R = pd.DataFrame(rows); H = ["rolling", "half", "same size", "first day", "Kirk"]
c = R[R.group == "crisis"]; big = (c.Kirk - c["rolling"]).nlargest(3).index
S = {"outside crisis": (R[R.group == "calm"], 6), "crisis": (c, 6), "crisis less three biggest for Kirk": (c.drop(big), 6), "later 45": (R[R.group == "LNG"], 3), "later less May 2023": (R[(R.group == "LNG") & (R.cargo != "2023-05")], 3)}
print("Kirk's average position (Asia sold, Europe bought):", {k: v.round(2) for k, v in size.items()})
if __name__ == "__main__":
    for g, (z, b) in S.items():
        print(f"\n{g} ({len(z)}), average change in the gap over the hedge {z.dgap.mean():+.2f}, fell on {(z.dgap < 0).sum()}")
        print(pd.DataFrame({h: dict(average=z[h].mean(), futures=z[h + '_fut'].mean(), downside=down(z[h].values), spread=z[h].std(), worst=z[h].min(), best=z[h].max(), cash=down(z[h + "_low"].values)) for h in H}).T.round(2).to_string())
        for a, o in (("Kirk", "same size"), ("Kirk", "half"), ("Kirk", "first day"), ("half", "rolling"), ("same size", "rolling")):
            print(f"  {a} minus {o}: average {ci(z, a, o, mean, b)} | downside {ci(z, a, o, down, b)} | cash {ci(z, a, o, down, b, s='_low')} | better on {(z[a] > z[o] + 1e-9).sum()} of {len(z)}, median {(z[a] - z[o]).median():+.2f}")

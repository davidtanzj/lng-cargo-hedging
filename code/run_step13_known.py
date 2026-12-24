"""Step 13: markets where the right answer is known. Settings written before looking at any output."""
import numpy as np, pandas as pd
from lnghedge import engine as E, worlds as W
from run_step3 import P
M = E.Market(P); q = pd.DataFrame({"asia": M.v_j, "europe": M.v_t, "rho": M.rho}).dropna(); print("real yearly volatility and correlation, quartiles:\n", q.quantile([.1, .25, .5, .75, .9]).round(2))
S = 2000; base = dict(sj=.5, st=.6, rho=.8)
sd = lambda x: x.std(1, ddof=1).mean(); w5 = lambda x: np.sort(x, 1)[:, :5].mean()
print("\nA. Bug check: constant, known volatility, no fees, fair market")
o = W.run(1, S, known_vol=True, fee=0, rules=("none", "lock", "once", "weekly", "daily"), **base); tv = o.pop("tv")
print("day-one time value %.3f" % tv.mean()); print(pd.DataFrame({k: dict(average=v.mean(), se=v.mean(1).std()/S**.5, spread=sd(v), miss=np.sqrt(((v - tv)**2).mean()), worst5=w5(v)) for k, v in o.items()}).T.round(3))
WORLDS = {"steady, true vol told": dict(known_vol=True), "steady, vol estimated": {}, "sudden crises": dict(crisis=3), "crises and jumps": dict(crisis=3, jumps=6),
          "swings 25% undone": dict(undone=.75, crisis=3, jumps=6), "swings 50% undone": dict(undone=.5, crisis=3, jumps=6), "swings 64% undone": dict(undone=.36, crisis=3, jumps=6)}
rows = []; w = W.boot_weights(94)
for lag in (0, 1):
    for i, (nm, kw) in enumerate(WORLDS.items()):
        o = W.run(20 + i, S, lag=lag, **base, **kw)
        for a, b in (("once", "weekly"), ("lock", "weekly")):
            d = o[b] - o[a]; up, dn = W.detect(d, w); r = dict(lag=lag, world=nm, pair=f"{b} - {a}", true_gain=d.mean(), spread_of_94=d.mean(1).std(), says_better=up, says_worse=dn, share_positive=(d.mean(1) > 0).mean(),
                smaller_spread=(o[b].std(1) < o[a].std(1)).mean(), smaller_loss=((np.minimum(o[b], 0)**2).mean(1) < (np.minimum(o[a], 0)**2).mean(1)).mean(), spread_a=sd(o[a]), spread_b=sd(o[b]), worst5_a=w5(o[a]), worst5_b=w5(o[b]), tv=o["tv"].mean())
            rows.append(r)
r = pd.DataFrame(rows); r.to_csv("../results/step13_known.csv", index=False); pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30); print("\nB. 94 cargoes, 2,000 histories per market\n", r.round(3).to_string())
print("\nC. How many cargoes would be enough? (crises and jumps, next close)"); rows = []
for und in (1, .75, .5, .36):
    for n in (47, 94, 188, 376):
        o = W.run(50, 600, n=n, lag=1, undone=und, crisis=3, jumps=6, **base); ww = W.boot_weights(n)
        for a in ("once", "lock"): d = o["weekly"] - o[a]; rows.append(dict(undone=und, n=n, against=a, gain=d.mean(), says_better=W.detect(d, ww)[0]))
p = pd.DataFrame(rows); p.to_csv("../results/step13_power.csv", index=False); print(p.pivot_table(index=["against", "undone"], columns="n", values="says_better").round(2)); print(p.pivot_table(index=["against", "undone"], columns="n", values="gain").round(3))

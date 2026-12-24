"""Step 26: how much of the crisis gain could direction explain? Fair histories (daily coin toss) of the 22 crisis cargoes.
Also saves the histories behind the report's chart (one-day and five-day flips). Chosen after seeing step 24."""
import numpy as np, pandas as pd
from lnghedge import fair as F, timeline as T
from run_step3 import P, D
from run_step24_waiting import M, table, signs, fair_waiting

if __name__ == "__main__":
    R = table(); A = R[R.group != "LNG"]; g = A.group.values; m = g == "crisis"; tl = T.attach_prices(T.all_cargoes(), P)
    X = signs(np.random.default_rng(5), 10000, len(M.days), 1); s = F.simulate(M, tl, 10000, lag=1, fee=0, kinds={"P": ("none", "once"), "once": ("two", "once"), "weekly": ("two", "weekly")}, flips=X)
    for nm, k in (("crisis", m), ("calm", ~m)):
        p, held, f = s["P"][:, k].mean(1), (s["once"] - s["P"])[:, k].mean(1), (s["weekly"] - s["P"])[:, k].mean(1); adj = f - held; low = p[1:] <= p[0] + .05
        print(f"{nm}: real P {p[0]:+.2f}, day-one position {held[0]:+.2f}, later changes {adj[0]:+.2f}")
        for q, v in (("P", p), ("day-one position", held), ("later changes", adj), ("F", f)): print(f"   {q}: fair mean {v[1:].mean():+.2f}, 90% {np.percentile(v[1:], [5, 95]).round(2)}, at least as high as real {np.mean(v[1:] >= v[0]):.3f}")
        print(f"   corr of average P with average F across histories {np.corrcoef(p[1:], f[1:])[0, 1]:.2f}, with day-one position {np.corrcoef(p[1:], held[1:])[0, 1]:.2f}")
        print(f"   histories where P was no higher than real + 0.05 ({low.mean():.1%}): day-one position {held[1:][low].mean():+.2f}, later changes {adj[1:][low].mean():+.2f}, N before fees {(p + f)[1:][low].mean():+.2f}, above zero {((p + f)[1:][low] > 0).mean():.0%}")
    o = {}
    for b in (1, 5):
        a, l = fair_waiting(10000, b)
        for k, x in (("calm", a["N"][:, ~m]), ("crisis", a["N"][:, m]), ("LNG", l["N"])): o[f"{k}_{b}"] = x.mean(1); print(b, k, "median %.2f, at or below real %.4f" % (np.median(o[f'{k}_{b}'][1:]), np.mean(o[f'{k}_{b}'][1:] <= o[f'{k}_{b}'][0])))
    np.savez_compressed(D + "step26_fair.npz", **o)

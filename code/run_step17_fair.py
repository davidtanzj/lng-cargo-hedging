"""How often would a fair market make the $1 rule look this good?"""
import numpy as np
from lnghedge import engine as E, fair as F, timeline as T
from run_step3 import P
from run_step5 import go
M = E.Market(P); tl = T.attach_prices(T.all_cargoes(), P)
K = {k: F.KINDS[k] for k in ("lock", "two weekly")}
def one(lag):
    r = go(lag=lag); m, sw = r.gap0 - 1.2, r.vol * .5; on = ((sw >= 1) & (m.abs() < sw)).values; calm = ~r.cargo.between("2021-10", "2023-06").values
    o = F.simulate(M, tl, 4000, seed=40 + lag, lag=lag, kinds=K); d = o["two weekly"] - o["lock"]; s = [f"lag {lag}"]
    for nm, k in (("rule on", on), ("rule on, outside crisis", on & calm), ("rule off", ~on)):
        a, b = d[:, k].mean(1), (d[:, k] > 0).mean(1); s.append(f"  {nm}: {k.sum()} cargoes, real gain {a[0]:.2f}, fair mean {a[1:].mean():.2f}, fair at least as high {np.mean(a[1:] >= a[0]):.3f}; share better real {b[0]:.2f}, fair mean {b[1:].mean():.2f}, at least as high {np.mean(b[1:] >= b[0]):.3f}")
    return "\n".join(s)
if __name__ == "__main__":
    from multiprocessing import Pool
    with Pool(2) as p: print("\n".join(p.map(one, (0, 1))))

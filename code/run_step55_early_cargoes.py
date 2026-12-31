"""Step 55: the 12 cargoes left out of the main sample (April 2018 to March 2019), Kirk against rolling intrinsic."""
import numpy as np
import run_step21_review as Z
from run_step38_rolling_intrinsic import rolling
from run_step24_waiting import M

if __name__ == "__main__":
    old = Z.T.attach_prices(Z.T.all_cargoes(first="2018-01"), Z.P)
    old = old[old.cargo < "2019-04"].dropna(subset=["jkm_hedge_start", "ttf_hedge_start", "jkm_deadline", "ttf_deadline"])
    r = Z.E.run_all(M, old, lag=1); r = r[r.vol.notna()]; o = []
    for c in old[old.cargo.isin(r.cargo)].itertuples():
        d, j, t = Z.legs(M, c); o.append(max(j[-1] - t[-1] - 1.2, 0) - max(j[0] - t[0] - 1.2, 0) + rolling(d, j, t)[0])
    k, o = r["two weekly"].values, np.array(o); x = k - o
    print(f"{len(o)} cargoes: rolling intrinsic {o.mean():.3f}, Kirk {k.mean():.3f}, lock {r['lock'].mean():.3f}; Kirk less rolling {x.mean():+.3f}, without the largest difference {np.delete(x, abs(x).argmax()).mean():+.3f}")

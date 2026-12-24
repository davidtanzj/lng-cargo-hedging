"""Step 19: right contract against better model, and what the choice earned at the European LNG price.
Suggested by a second review; chosen after seeing results. 45 cargoes, destination chosen on the European LNG price throughout."""
import numpy as np
from lnghedge import engine as E, hedges as H
from run_step3 import P
import run_step9_basis as B
f = lambda d: f"{d.mean():+.3f} {H.bootstrap_diff(0*d.values, d.values).round(3)} n={len(d)}"
if __name__ == "__main__":
    M = E.Market(P)
    # day-one time value at the LNG price: LNG future's own level, volatility and correlation as told to the hedge
    tv = {}
    for n, x in B.cargoes(M):
        i = x.index[0]; j, k = x.j.iloc[0], x.k.iloc[0]; y = (M.days[x.index[-1]] - M.days[i]).days / 365; K = k + 1.2; w = k / K
        v = np.sqrt((M.v_j[i]**2 + (w*M.v_t[i])**2 - 2*M.rho[i]*M.v_j[i]*w*M.v_t[i]) * y); d = (np.log(j/K) + v*v/2) / v; tv[n] = j*E.norm.cdf(d) - K*E.norm.cdf(d-v) - max(j-K, 0)
    for lag in (0, 1):
        r = B.run(M, lag=lag).set_index("cargo"); late = r.index >= "2024-01"; T = r.index.map(tv).values.astype(float); print(f"\nlag {lag}; mean day-one time value {T.mean():.3f}, from 2024 {T[late].mean():.3f}")
        for h in ("lock", "two weekly"):
            L = r[h + ", allows for it, LNG future"]; d = L - r[h + ", allows for it, TTF"]
            print(f"{h}: LNG future minus TTF {f(d)} | 2024 on {f(d[late])} | without May 2023 {f(d[r.index != '2023-05'])}")
            print(f"   collected {L.sum()/T.sum():.2f} of day-one value; 2024 on {L[late].sum()/T[late].sum():.2f}; no fee: ", end=""); z = B.run(M, lag=lag, fee=0)[h + ", allows for it, LNG future"]; print(f"{z.sum()/T.sum():.2f}")
        print("  best model with TTF minus lock with TTF", f(r["two weekly, allows for it, TTF"] - r["lock, allows for it, TTF"])); print("  lock with LNG future minus weekly with TTF", f(r["lock, allows for it, LNG future"] - r["two weekly, allows for it, TTF"]), "| 2024 on", f((r["lock, allows for it, LNG future"] - r["two weekly, allows for it, TTF"])[late]))

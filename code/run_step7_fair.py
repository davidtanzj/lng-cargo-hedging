"""What could luck alone produce? Real results against 10,000 sign-flipped (fair) histories."""
import sys, numpy as np, pandas as pd
from lnghedge import engine as E, fair as F, timeline as T
from run_step3 import P, D
from run_step5 import go, D
from run_step6_when import time_value


def stats(X, tv):
    s = np.sort(X, 1); k = max(1, round(.05 * X.shape[1]))
    return pd.DataFrame({"average": X.mean(1), "spread": X.std(1, ddof=1), "worst5": s[:, :k].mean(1),
                         "loss size": np.sqrt((np.minimum(X, 0)**2).mean(1)), "miss": np.sqrt(((X - tv)**2).mean(1))})


if __name__ == "__main__":
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 10000
    M = E.Market(P); tl = T.attach_prices(T.all_cargoes(), P); r = go()
    tv = time_value(M, r)
    for lag in (0, 1):
        o = F.simulate(M, tl, n, lag=lag, seed=10 + lag); chk = go(lag=lag)
        print(f"\nLAG {lag}. engines agree:", all(np.allclose(o[k][0], chk[k], atol=1e-4) for k in o))
        S = {k: stats(v, tv) for k, v in o.items()}
        print("mean time value", tv.mean().round(3))
        print("real:\n", pd.DataFrame({k: s.iloc[0] for k, s in S.items()}).T.round(2))
        print("fair market, mean over histories:\n", pd.DataFrame({k: s.iloc[1:].mean() for k, s in S.items()}).T.round(2))
        print("fair market, standard error of the average:", {k: round(s.average[1:].std() / np.sqrt(n), 3) for k, s in S.items()})
        for a, b in (("gap once", "gap weekly"), ("gap once", "gap weekly, one day"), ("lock", "gap weekly"), ("lock", "two weekly"), ("lock", "two weekly, one day"), ("two once", "two weekly"), ("gap weekly", "two weekly")):
            for m in ("average", "spread", "loss size", "worst5", "miss"):
                d = (S[b][m] - S[a][m]).values
                print(f"{b} - {a} | {m}: real {d[0]:.2f}; fair mean {d[1:].mean():.2f}, 90% {np.percentile(d[1:], [5, 95]).round(2)}, fair histories with a value at least as high {np.mean(d[1:] >= d[0]):.3f}")
        if lag == 0: np.savez_compressed(D + "fair_histories.npz", tv=tv, **{k.replace(", ", "_").replace(" ", "_"): v for k, v in o.items()})

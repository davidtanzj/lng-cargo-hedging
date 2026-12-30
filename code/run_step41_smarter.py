"""Step 41: Kirk minus rolling intrinsic in coin-toss histories, and the $1 rule against always rolling intrinsic."""
import numpy as np, pandas as pd
from run_step38_rolling_intrinsic import table, ci, mean, RT
from run_step24_waiting import M, signs, P, T, F, SHIP, FEE


def rolling_sim(tl, X):
    out = np.empty((len(X), len(tl)))
    for c, row in enumerate(tl.itertuples()):
        A, E = pd.Period(row.asia_month), pd.Period(row.europe_month); d = np.arange(M.days.get_loc(pd.Timestamp(row.hedge_start)), M.days.get_loc(pd.Timestamp(row.deadline)) + 1)
        j, t = M.jkm[A].values[d], M.ttf[E].values[d]; ok = ~np.isnan(j + t); d, j, t = d[ok], j[ok], t[ok]; f = X[:, d[1:]]; o = np.ones(len(X))
        J, Z = (np.c_[o * p[0], p[0] * np.cumprod(1 + f * (p[1:] / p[:-1] - 1), 1)] for p in (j, t)); g = J - Z - SHIP; tot = 0
        for s0 in range(5):
            a = 0 * o; pnl = 0 * o
            for q in range(len(d) - 1):
                k = q - 1
                if k == 0 or (k > 0 and k % 5 == s0):
                    x = np.where(g[:, k] > RT, 1., np.where(g[:, k] < -RT, 0., a)); pnl -= 2 * FEE * abs(x - a); a = x
                pnl -= a * (g[:, q + 1] - g[:, q])
            tot = tot + (pnl - 2 * FEE * a) / 5
        out[:, c] = tot + np.maximum(g[:, -1], 0) - max(g[0, 0], 0)
    return out


if __name__ == "__main__":
    r = table(); r = r[r.group != "LNG"].reset_index(drop=True); tl = T.attach_prices(T.all_cargoes(), P); cr = r.group.values == "crisis"
    for blk in (1, 5):
        X = signs(np.random.default_rng(5), 10001, len(M.days), blk); k = F.simulate(M, tl, len(X), lag=1, fee=FEE, kinds={"w": ("two", "weekly")}, flips=X)["w"]; s = rolling_sim(tl, X)
        print(blk, "real history matches:", np.allclose(s[0], r["rolling"]), np.allclose(k[0], r.Kirk, atol=1e-3))
        for n, m in (("crisis", cr), ("outside", ~cr)):
            D = (k - s)[:, m].mean(1); print(f"  {n}: real {D[0]:+.3f}, fair mean {D[1:].mean():+.3f} median {np.median(D[1:]):+.3f} 90% {np.percentile(D[1:], [5, 95]).round(2)}; as high {np.mean(D[1:] >= D[0]):.1%}, as low {np.mean(D[1:] <= D[0]):.1%}")
    c = r[cr]; z = c["rolling_fee"] == 0; print("no-trade cargoes", z.sum(), "Kirk there", c.Kirk[z].mean().round(2), "share of lead", ((c.Kirk - c["rolling"])[z].sum() / (c.Kirk - c["rolling"]).sum()).round(2))

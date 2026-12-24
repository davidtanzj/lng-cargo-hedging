"""When does the smarter hedge win? The option value on day one, and a closing-time check."""
import numpy as np, pandas as pd
from lnghedge import engine as E, hedges as H
from run_step3 import P, D
from run_step5 import go


def time_value(M, r, ship=H.SHIP):
    """Two-market option value on day one minus the profit that could be locked."""
    from scipy.stats import norm
    out = []
    for c in r.itertuples():
        i = M.days.get_loc(pd.Timestamp(c.hedge_start)); yrs = (pd.Timestamp(c.deadline) - pd.Timestamp(c.hedge_start)).days / 365
        t = c.ttf0; j = c.gap0 + t; k = t + ship; w = t / k
        v = np.sqrt((M.v_j[i]**2 + (w*M.v_t[i])**2 - 2*M.rho[i]*M.v_j[i]*w*M.v_t[i]) * yrs); d = (np.log(j/k) + v*v/2) / v
        out.append(j*norm.cdf(d) - k*norm.cdf(d-v) - c.day1)
    return np.array(out)


if __name__ == "__main__":
    M = E.Market(P)
    # closing-time check: same-contract daily moves
    J, Tt = [], []
    for i in range(1, len(M.days)):
        e = M.days[i].to_period("M") + 3
        J.append(M.jkm[e].iat[i] / M.jkm[e].iat[i-1] - 1 if e in M.jkm else np.nan); Tt.append(M.ttf[e].iat[i] / M.ttf[e].iat[i-1] - 1)
    J, Tt = pd.Series(J, M.days[1:]), pd.Series(Tt, M.days[1:]); k = J.index >= "2019-01-01"
    J, Tt = J[k], Tt[k]
    print("corr JKM today with TTF: same day %.2f, TTF yesterday %.2f; TTF today with JKM yesterday %.2f" % (J.corr(Tt), J.corr(Tt.shift(1)), Tt.corr(J.shift(1))))
    print("by year", {y: (round(a.corr(Tt[a.index]), 2), round(a.corr(Tt.shift(1)[a.index]), 2)) for y, a in J.groupby(J.index.year)})
    for lag in (0, 1):
        r = go(lag=lag); r["tv"] = time_value(M, r); r["adv"] = r["two weekly"] - r["lock"]
        r["fee"] = 0.025 * r["T:two weekly"]
        print(f"\nlag {lag}: mean time value {r.tv.mean():.2f}; two weekly result {r['two weekly'].mean():.2f}; share captured {r['two weekly'].sum()/r.tv.sum():.2f}")
        print("rank corr of advantage with time value %.2f, with TTF price %.2f, with gap vol %.2f" % (r.adv.corr(r.tv, method="spearman"), r.adv.corr(r.ttf0, method="spearman"), r.adv.corr(r.vol, method="spearman")))
        r["q"] = pd.qcut(r.tv, 4, labels=["lowest", "low", "high", "highest"])
        print(r.groupby("q", observed=True).agg(n=("tv", "size"), tv=("tv", "mean"), lo=("tv","min"), hi=("tv","max"), none=("none", "mean"), lock=("lock", "mean"), gapw=("gap weekly", "mean"), two=("two weekly", "mean"), adv=("adv", "mean"), wins=("adv", lambda x: (x > 0).mean()), fee=("fee", "mean")).round(2).to_string())
        for q, g in r.groupby("q", observed=True): print(q, H.bootstrap_diff(g["lock"], g["two weekly"]).round(2), end="; ")
        hi = r.tv > 0.25
        print("\nswitch at time value > $0.25 (ten times one fee):", hi.sum(), "smart cargoes")
        for th in (.1, .25, .5, 1.0):
            s = np.where(r.tv > th, r["two weekly"], r["lock"]); print(th, (r.tv > th).sum(), {k: round(v, 2) for k, v in H.summary(s).items()}, "minus always two weekly", round((s - r["two weekly"]).mean(), 3), H.bootstrap_diff(r["two weekly"], s).round(3))
        cri = r.cargo.between("2021-10", "2023-06")
        print("outside Oct21-Jun23: rank corr", round(r[~cri].adv.corr(r[~cri].tv, method="spearman"), 2)); print(r[~cri].groupby("q", observed=True).agg(n=("tv","size"), adv=("adv","mean")).round(2).T.to_string())
    r.to_csv(D + "step6_when.csv", index=False)

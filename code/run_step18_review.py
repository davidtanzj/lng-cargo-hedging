"""Step 18: checks suggested by a review after steps 1 to 17. All chosen after seeing results.
1 smart against lock when Europe is sold and hedged at the European LNG price; 2 without the twelve peak-crisis cargoes;
3 the $1 rule at the LNG price; 4 share of the option's day-one value collected; 5 fees as a share of price."""
import numpy as np, pandas as pd
from concurrent.futures import ProcessPoolExecutor
from lnghedge import engine as E, hedges as H, timeline as T
from run_step3 import P
from run_step5 import go
from run_step6_when import time_value
import run_step9_basis as B
f = lambda d: f"{np.mean(d):+.3f} {H.bootstrap_diff(0*np.asarray(d), np.asarray(d)).round(3)} n={len(d)}"
w5 = lambda v: np.sort(v)[:max(1, round(.05*len(v)))].mean()
def lng(lag):
    M = E.Market(P); r = B.run(M, lag=lag).set_index("cargo"); a, b = "lock, allows for it, LNG future", "two weekly, allows for it, LNG future"; d = r[b] - r[a]; late = d.index >= "2024-01"; o = [f"\nLNG price, lag {lag}: lock {r[a].mean():.3f} / {w5(r[a]):.2f}, weekly {r[b].mean():.3f} / {w5(r[b]):.2f}; none {r['none'].mean():.3f}", "  weekly - lock " + f(d), "  2023 " + f(d[~late]), "  2024 on " + f(d[late]), "  2024 on, worst5: lock %.2f weekly %.2f; spread lock %.2f weekly %.2f" % (w5(r[a][late]), w5(r[b][late]), r[a][late].std(), r[b][late].std())]
    on = []
    for n, x in B.cargoes(M):
        i = x.index[0]; m = x.j.iloc[0] - x.k.iloc[0] - 1.2; s = M.v_gap[i] * .5; on.append(s >= 1 and abs(m) < s)
    on = np.array(on); z = d.where(on, 0); o += [f"  rule on {on.sum()}: rule - lock " + f(z), "  on the cargoes it picks " + f(d[on]), "  2024 on, rule - lock " + f(z[late]) + f", on for {(on & late).sum()}"]; return "\n".join(o)
def ttf(lag):
    r = go(lag=lag); d = r["two weekly"] - r["lock"]; g = r["gap weekly"] - r["gap once"]; k = r.cargo.between("2022-04", "2023-03"); calm = ~r.cargo.between("2021-10", "2023-06"); M = E.Market(P); tv = np.asarray(time_value(M, r)); nf = go(lag=lag, fee=0)
    o = [f"\nTTF price, lag {lag}: two weekly - lock, without Apr 2022 to Mar 2023 " + f(d[~k]) + " | those twelve " + f(d[k]) + " | share of the total %.0f%%" % (100 * d[k].sum() / d.sum()), "  gap weekly - once without them " + f(g[~k])]
    rng = np.random.default_rng(1)
    for nm, q, res in (("all", np.ones(94, bool), r), ("outside Oct 2021 to Jun 2023", calm.values, r), ("outside, no fees", calm.values, nf), ("all, no fees", np.ones(94, bool), nf)):
        for h in ("two weekly", "lock"):
            x, v = res[h].values[q], tv[q]; n = len(x); st = rng.integers(0, n, (4000, -(-n // 6))); ix = ((st[:, :, None] + np.arange(6)) % n).reshape(4000, -1)[:, :n]; a = x[ix].sum(1) / v[ix].sum(1); o.append(f"  share of day-one value, {nm}, {h}: {x.sum()/v.sum():.2f} {np.percentile(a, [5, 95]).round(2)} (value {v.mean():.3f})")
    return "\n".join(o)
def prop(lag):
    M = E.Market(P); tl = T.attach_prices(T.all_cargoes(), P); o = [f"\nfees as a share of price, lag {lag}"]
    for fj, ft in ((0, 0), (.0025, .0025), (.005, .005), (.01, .005), (.01, .01)):
        v = {}
        for h, rule, step in (("lock", E.rule_lock, None), ("weekly", E.rule_two, 5)):
            starts = range(5) if step else (0,)
            out = []
            for c in tl.itertuples():
                d = np.arange(M.days.get_loc(pd.Timestamp(c.hedge_start)), M.days.get_loc(pd.Timestamp(c.deadline)) + 1); j, t = M.jkm[pd.Period(c.asia_month)].values[d], M.ttf[pd.Period(c.europe_month)].values[d]; ok = ~np.isnan(j + t); d, j, t = d[ok], j[ok], t[ok]; p = 0.
                for s0 in starts:
                    a = b = 0.
                    for q in range(len(d) - 1):
                        k = q - lag
                        if k == 0 or (k > 0 and step and k % step == s0):
                            x, y = rule(M, d[k], j[k], t[k], 1.2, max((M.days[d[-1]] - M.days[d[k]]).days, 1) / 365); p -= fj * j[q] * abs(x - a) + ft * t[q] * abs(y - b); a, b = x, y
                        p += -a * (j[q+1] - j[q]) + b * (t[q+1] - t[q])
                    p -= fj * j[-1] * a + ft * t[-1] * b
                p /= len(starts); out.append(max(j[-1] - t[-1] - 1.2, 0) - max(j[0] - t[0] - 1.2, 0) + p)
            v[h] = np.array(out)
        o.append(f"  JKM {fj:.2%}, TTF {ft:.2%}: weekly {v['weekly'].mean():.2f}, lock {v['lock'].mean():.2f}, difference " + f(v["weekly"] - v["lock"]))
    return "\n".join(o)
if __name__ == "__main__":
    with ProcessPoolExecutor(4) as ex: print("\n".join(x.result() for x in [ex.submit(g, l) for g in (lng, ttf, prop) for l in (0, 1)]))

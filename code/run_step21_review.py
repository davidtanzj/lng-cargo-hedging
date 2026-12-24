"""Step 21: checks suggested by a second review, all run after the main results were known.
1 each of the five weekly schedules on its own; 2 the crisis cargoes marked at the European LNG price;
3 a sliding scale with a fixed width instead of a model; 4 twelve earlier cargoes left out of the main sample; 5 pull-back over monthly moves.
Fixed before running: the four widths in 3, and the cargoes and rules in 4."""
import numpy as np, pandas as pd
from scipy.stats import norm
from lnghedge import engine as E, hedges as H, timeline as T
from lnghedge.data import MMBTU_PER_MWH
from run_step3 import P
from run_step5 import go
f = lambda d: f"{np.mean(d):+.3f} {H.bootstrap_diff(0*np.asarray(d), np.asarray(d)).round(2)}"
w5 = lambda v: np.sort(v)[:max(1, round(.05*len(v)))].mean()
# European LNG below TTF, month-ahead, EUR/MWh, monthly averages from January 2022. ACER, based on ICIS and GIE:
# https://aegis.acer.europa.eu/chest/dataitems/496/view
ACER = dict(zip(pd.period_range("2022-01", "2023-03", freq="M"), [5.64, 2.49, 8.60, 14.93, 22.17, 11.82, 32.89, 51.71, 59.73, 44.24, 32.94, 15.67, 5.76, 5.39, 4.26]))


def legs(M, c):
    d = np.arange(M.days.get_loc(pd.Timestamp(c.hedge_start)), M.days.get_loc(pd.Timestamp(c.deadline)) + 1)
    j, t = M.jkm[pd.Period(c.asia_month)].values[d], M.ttf[pd.Period(c.europe_month)].values[d]; ok = ~np.isnan(j + t); return d[ok], j[ok], t[ok]


if __name__ == "__main__":
    M = E.Market(P); tl = T.attach_prices(T.all_cargoes(), P); cri = tl.cargo.between("2022-04", "2023-03").values
    print("1. five weekly schedules")
    for lag in (0, 1):
        r = go(lag=lag)
        for nm, rule, base in (("two weekly - lock", E.rule_two, "lock"), ("gap weekly - once", E.rule_gap, "gap once")):
            v = [np.mean([E.run_rule(M, *legs(M, c), rule, 5, 1.2, .025, lag=lag, start=s)[0] for c in tl.itertuples()]) + (r.choice - r.day1).mean() - r[base].mean() for s in range(5)]
            print(f"  lag {lag} {nm}: {np.round(v, 3)} average {np.mean(v):.3f}")
    print("\n2. crisis cargoes at the European LNG price (ACER monthly discount, hedge told of it; it can trade only TTF)")
    fx = (P if "eurusd" in P else P.assign(eurusd=1.05)).drop_duplicates("date").set_index("date").eurusd.ffill(); disc, known = (np.array([ACER.get(d.to_period("M") - k, 0) * fx.asof(d) / MMBTU_PER_MWH for d in M.days]) for k in (0, 1)); print(f"  largest monthly discount {disc.max():.1f} $/MMBtu")
    for told_what, seen in (("this month's average", disc), ("last completed month", known), ("nothing", 0 * disc)):
      print(f"  hedge told: {told_what}")
      for ship in (1.2, 3.62):
        for lag in (0, 1):
            v = {}
            for h, rule, fr in (("none", E.rule_none, "once"), ("lock", E.rule_lock, "once"), ("weekly", E.rule_two, "weekly")):
                o = []
                for c in tl[cri].itertuples():
                    d, j, t = legs(M, c); b = dict(zip(d, disc[d])); z = dict(zip(d, seen[d])); told = lambda M_, i, x, y, s, yr: rule(M_, i, x, max(y - z[i], .5), s, yr)
                    o.append(max(j[-1] - t[-1] + b[d[-1]] - ship, 0) - max(j[0] - t[0] + b[d[0]] - ship, 0) + E.run_hedge(M, d, j, t, told, fr, ship, .025, lag=lag)[0])
                v[h] = np.array(o)
            x = v["weekly"] - v["lock"]; print(f"  shipping {ship}, lag {lag}: none {v['none'].mean():.2f}, lock {v['lock'].mean():.2f}, weekly {v['weekly'].mean():.2f}; weekly - lock {x.mean():+.2f}, better on {(x > 0).sum()} of {len(x)}, worst {x.min():.1f}, best {x.max():.1f}; worst weekly result {v['weekly'].min():.1f}, worst lock {v['lock'].min():.1f}")
    print("\n3. sliding scale: share = N((gap - shipping) / (width x TTF)), weekly")
    for lag in (0, 1):
        r = go(lag=lag); m = r["two weekly"].values; print(f"  lag {lag}: lock {r['lock'].mean():.3f}, model {m.mean():.3f}, worst five {w5(m):.2f}")
        for w in (.1, .2, .3, .4):
            q = lambda M_, i, x, y, s, yr: (norm.cdf((x - y - s) / (w * y)),) * 2
            s = np.array([E.run_hedge(M, *legs(M, c), q, "weekly", 1.2, .025, lag=lag)[0] for c in tl.itertuples()]) + (r.choice - r.day1).values
            print(f"    width {w:.0%}: average {s.mean():.3f}, worst five {w5(s):.2f}; model - scale {f(m - s)}, outside the twelve crisis cargoes {np.mean((m - s)[~cri]):+.3f}")
    old = T.attach_prices(T.all_cargoes(first="2018-01"), P); old = old[old.cargo < "2019-04"].dropna(subset=["jkm_hedge_start", "ttf_hedge_start", "jkm_deadline", "ttf_deadline"])
    print("\n4. earlier cargoes")
    for lag in (0, 1):
        r = E.run_all(M, old, lag=lag); r = r[r.vol.notna()]; on = (r.vol * .5 >= 1) & ((r.gap0 - 1.2).abs() < r.vol * .5); x = r["two weekly"] - r["lock"]; k = x.abs().idxmax()
        print(f"  lag {lag}: {len(r)} cargoes {r.cargo.min()} to {r.cargo.max()}; " + ", ".join(f"{n} {r[n].mean():.2f}" for n in ("none", "lock", "gap once", "gap weekly", "gap weekly, one day", "two once", "two weekly", "two weekly, one day")) + f"; rule picks weekly on {on.sum()}, rule average {r['two weekly'].where(on, r['lock']).mean():.2f}; without the largest difference: lock {r['lock'].drop(k).mean():.2f}, two weekly {r['two weekly'].drop(k).mean():.2f}")
    import run_step8_pullback as S
    C = S.pieces(3); X = [x.j.values - x.t.values for _, x in C]; a = S.ratio(X, 21); z = S.null(C, 21, 1000); print(f"\n5. three-month moves against monthly moves: ratio {a:.2f}; fair median {np.median(z):.2f}, fair at or below {np.mean(z <= a):.3f}")

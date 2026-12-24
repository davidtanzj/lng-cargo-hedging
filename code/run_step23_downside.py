"""Step 23: the earlier tests again, scored on downside after costs (see step 22). Next close unless stated."""
import numpy as np, pandas as pd
from scipy.stats import norm
from lnghedge import engine as E, timeline as T
from run_step3 import P
from run_step5 import go
from run_step22_one_change import down, boot
import run_step9_basis as B, run_step21_review as Q, run_step10_ship as S, run_step22_one_change as O

pack = lambda **k: pd.DataFrame({(n, "r"): np.asarray(v, float) for n, v in k.items()})
mean = lambda v, ax=0: v.mean(ax)
line = lambda q, a, b, bl=6: "downside %+.2f [%+.2f, %+.2f], average %+.2f [%+.2f, %+.2f]" % (*boot(q, a, b, bl), *boot(q, a, b, bl, mean))
one = lambda v: f"downside {down(np.asarray(v)):.2f}, average {np.mean(v):+.2f}"

if __name__ == "__main__":
    M = E.Market(P); tl = T.attach_prices(T.all_cargoes(), P); r = go(lag=1)
    print("1. $1 rule, 94 cargoes at TTF"); on = ((r.vol * .5 >= 1) & ((r.gap0 - 1.2).abs() < r.vol * .5)).values
    q = pack(lock=r["lock"], weekly=r["two weekly"], rule=np.where(on, r["two weekly"], r["lock"])); cri = r.cargo.between("2022-04", "2023-03").values
    for nm, m in (("all", on | True), ("without the crisis twelve", ~cri), ("where the rule says weekly", on), ("where it says lock", ~on), ("rule says weekly, outside the crisis", on & ~cri)):
        z = q[m]; print(f"  {nm} ({m.sum()}): " + "; ".join(f"{k} {one(z[k, 'r'])}" for k in ("lock", "weekly", "rule")) + " | rule - lock " + line(z, "rule", "lock") + " | weekly - lock " + line(z, "weekly", "lock"))
    C = list(B.cargoes(M)); b = O.panel(M, "B"); u = []
    for n, x in C: s = M.v_gap[x.index[0]] * np.sqrt((M.days[x.index[-1]] - M.days[x.index[0]]).days / 365); u.append(s >= 1 and abs(x.j.iloc[0] - x.k.iloc[0] - 1.2) < s)
    u = np.array(u); q = pack(lock=b["full lock LNG", "r"], weekly=b["two weekly LNG", "r"], rule=np.where(u, b["two weekly LNG", "r"], b["full lock LNG", "r"]))
    print(f"  45 cargoes, European LNG future, weekly on {u.sum()}: " + "; ".join(f"{k} {one(q[k, 'r'])}" for k in ("lock", "weekly", "rule")) + " | rule - lock " + line(q, "rule", "lock", 3))
    print("\n2. other assumptions, 94 cargoes: weekly model - lock, weekly - once, half lock - lock")
    for nm, k in {"main": {}, "same close": dict(lag=0), "two days later": dict(lag=2), "one month": dict(h=1), "two months": dict(h=2), "six months": dict(h=6), "Panama": dict(route="asia_panama"), "shipping 0.60": dict(ship=.6), "shipping 2.00": dict(ship=2.), "fee 0.10": dict(fee=.1), "half-year window": dict(window=126)}.items():
        g = go(**{"lag": 1, **k}); q = pack(lock=g["lock"], weekly=g["two weekly"], once=g["two once"], half=(g["lock"] + g["none"]) / 2)
        print(f"  {nm:16s} lock {down(g['lock']):.2f}, weekly {down(g['two weekly']):.2f} | {line(q, 'weekly', 'lock')} | {line(q, 'weekly', 'once')} | half {line(q, 'half', 'lock')}")
    print("\n3. sliding scale, 94 cargoes")
    for w in (.1, .2, .3, .4):
        f = lambda M_, i, x, y, s, yr: (norm.cdf((x - y - s) / (w * y)),) * 2
        s = np.array([E.run_hedge(M, *Q.legs(M, c), f, "weekly", 1.2, .025, lag=1)[0] for c in tl.itertuples()]) + (r.choice - r.day1).values; print(f"  width {w:.0%}: {one(s)}")
    print("\n4. crisis twelve at ACER prices"); fx = (P if "eurusd" in P else P.assign(eurusd=1.05)).drop_duplicates("date").set_index("date").eurusd.ffill()
    disc, known = (np.array([Q.ACER.get(d.to_period("M") - k, 0) * fx.asof(d) / Q.MMBTU_PER_MWH for d in M.days]) for k in (0, 1))
    for told_, seen in (("nothing", 0 * disc), ("last month", known), ("same month", disc)):
        for ship in (1.2, 3.62):
            v = {}
            for h, rule, fr in (("none", E.rule_none, "once"), ("lock", E.rule_lock, "once"), ("once", E.rule_two, "once"), ("weekly", E.rule_two, "weekly")):
                o = []
                for c in tl[cri].itertuples():
                    d, j, t = Q.legs(M, c); z = dict(zip(d, seen[d])); f = lambda M_, i, x, y, s, yr: rule(M_, i, x, max(y - z[i], .5), s, yr)
                    o.append(max(j[-1] - t[-1] + disc[d[-1]] - ship, 0) - max(j[0] - t[0] + disc[d[0]] - ship, 0) + E.run_hedge(M, d, j, t, f, fr, ship, .025, lag=1)[0])
                v[h] = np.array(o)
            v["half"] = (v["lock"] + v["none"]) / 2; print(f"  told {told_}, shipping {ship}: " + "; ".join(f"{k} {one(x)}" for k, x in v.items()))
    print("\n5. early 2023: gap model once, two-market once"); m = r.cargo.between("2023-01", "2023-04"); print("  ", {k: one(r[k][m]) for k in ("gap once", "two once", "two weekly")}, "| without the four:", {k: one(r[k][~m]) for k in ("gap once", "gap weekly", "two once", "two weekly", "lock")})
    print("\n6. May 2023 cargo"); x = b.loc["2023-05"]; X = dict(C)["2023-05"]; print("  TTF part of the change in the gap to European LNG:", (X.iloc[-1] - X.iloc[0]).round(2).to_dict(), {k: round(x[k, "r"], 2) for k in ("none", "full lock TTF", "full lock LNG", "two weekly TTF", "two weekly LNG")})
    g = np.array([[(x.j - x.t).iloc[-1] - (x.j - x.t).iloc[0], (x.j - x.k).iloc[-1] - (x.j - x.k).iloc[0]] for _, x in C]); nm = np.array([n for n, _ in C])
    for l, m in (("all 45", nm > ""), ("without May 2023", nm != "2023-05"), ("from 2024", nm >= "2024-01")): print(f"  {l}: share of variance of the LNG gap's three-month change removed by TTF one for one: {1 - np.var(g[m, 1] - g[m, 0]) / np.var(g[m, 1]):.2f}")

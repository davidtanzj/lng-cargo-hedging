"""Step 22: model, size, or contract? Change one feature of the hedge at a time and compare downside after costs.

Downside = root mean square of negative results after fees (zero for a positive result), against the day-one profit.
Beside it: average, spread (standard deviation), fees, and cash need (root mean square of the worst running futures loss).
Main case: trade at the next close, $1.20 shipping, $0.025 a leg, weekly = a fifth of the cargo on each weekly schedule.

Panel A: 94 cargoes sold in Europe at TTF. It can test size, trading, and model, but not the contract.
Panel B: 45 cargoes from May 2023 sold in Europe at the European LNG futures price. Every hedge sees that price when it
decides, so switching the contract changes only what is traded."""
import sys
import numpy as np, pandas as pd
from lnghedge import engine as E, timeline as T
from lnghedge.fair import _shares
from run_step3 import P
import run_step9_basis as B

SHIP, FEE = 1.2, .025
STRATS = {"full lock": (E.rule_lock, "once", 1.), "half lock": (E.rule_lock, "once", .5),
          "gap once": (E.rule_gap, "once", 1.), "gap weekly": (E.rule_gap, "weekly", 1.),
          "two once": (E.rule_two, "once", 1.), "two weekly": (E.rule_two, "weekly", 1.)}
SHARES = np.arange(0, 1.01, .1)
down = lambda x, ax=0: np.sqrt((np.minimum(x, 0)**2).mean(ax))


def _one(M, d, j, z, rule, freq, w, s, fee, lag):
    p, tr, low = E.run_hedge(M, d, j, z, rule, freq, s, fee, lag=lag)   # profit is linear in size for a fixed signal
    return w * p, w * tr * fee, w * low


def panel(M, which, lag=1, ship=SHIP, fee=FEE, extra=0., h=3):
    """result, fees, and worst running loss: tables of cargo x hedge. extra: added cost per LNG-future leg, European leg only."""
    rows, idx = [], []
    if which == "A":
        it = []
        for c in T.attach_prices(T.all_cargoes(h=h), P).itertuples():
            d = np.arange(M.days.get_loc(pd.Timestamp(c.hedge_start)), M.days.get_loc(pd.Timestamp(c.deadline)) + 1)
            j, t = M.jkm[pd.Period(c.asia_month)].values[d], M.ttf[pd.Period(c.europe_month)].values[d]
            ok = ~np.isnan(j + t); it.append((c.cargo, d[ok], j[ok], t[ok], t[ok]))
    else:
        it = [(n, x.index.values, x.j.values, x.t.values, x.k.values) for n, x in B.cargoes(M, h)]
    for n, d, j, t, k in it:
        base = max(j[-1] - k[-1] - ship, 0) - max(j[0] - k[0] - ship, 0); r = {("none", "r"): base, ("none", "f"): 0., ("none", "l"): 0.}
        for con, z, s in ((("TTF", t, ship + k - t), ("LNG", k, ship)) if which == "B" else (("TTF", t, ship),)):
            for nm, (rule, freq, w) in list(STRATS.items()) + [(f"lock {q:.0%}", (E.rule_lock, "once", q)) for q in SHARES]:
                f = fee + (extra / 2 if con == "LNG" else 0)   # spread over both legs, so the pair costs the same
                p, c, l = _one(M, d, j, z, rule, freq, w, s, f, lag); key = f"{nm} {con}"
                r[key, "r"], r[key, "f"], r[key, "l"] = base + p, c, l
        rows.append(r); idx.append(n)
    return pd.DataFrame(rows, index=idx)


def score(q):
    N = [a for a, b in q if b == "r"]; g = lambda z: np.array([q[n, z].values for n in N]).T; x = g("r")
    return pd.DataFrame(dict(downside=down(x), average=x.mean(0), spread=x.std(0, ddof=1), worst=x.min(0), fees=g("f").mean(0), cash=down(g("l")), below=(x < -1e-9).sum(0)), index=N)


def boot(q, a, b, block, stat=down, n=5000, seed=1):
    x, y = q[a, "r"].values, q[b, "r"].values; m = len(x); rng = np.random.default_rng(seed)
    i = ((rng.integers(0, m, (n, -(-m // block)))[:, :, None] + np.arange(block)) % m).reshape(n, -1)[:, :m]
    return stat(x) - stat(y), *np.percentile(stat(x[i], 1) - stat(y[i], 1), [5, 95])


PAIRS_B = [("size", "half lock", "full lock"), ("model sizing", "two once", "full lock"), ("trading", "two weekly", "two once"),
           ("trading, gap model", "gap weekly", "gap once"), ("model, once", "two once", "gap once"), ("model, weekly", "two weekly", "gap weekly"),
           ("whole package", "two weekly", "full lock"), ("model against half", "two weekly", "half lock"), ("model once against half", "two once", "half lock")]


def simulate(M, C, n=10000, seed=5, lag=1):
    """Fair histories for panel B, as in step 20: JKM and TTF moves share a coin toss each day, the LNG discount has its own."""
    rng = np.random.default_rng(seed); F, G = (rng.choice([-1., 1.], (n, len(M.days))) for _ in range(2)); F[0] = G[0] = 1
    K4 = {"full lock": ("lock", (0,), 0), "gap once": ("gap", (0,), 0), "gap weekly": ("gap", range(5), 1), "two once": ("two", (0,), 0), "two weekly": ("two", range(5), 1)}
    R = {}
    for c, (_, x) in enumerate(C):
        d = x.index.values; j, t, k = (x[q].values for q in "jtk"); f, g = F[:, d[1:]], G[:, d[1:]]; one = np.ones(n)
        J = np.c_[one * j[0], j[0] * np.cumprod(1 + f * (j[1:] / j[:-1] - 1), 1)]; T = np.c_[one * t[0], t[0] * np.cumprod(1 + f * (t[1:] / t[:-1] - 1), 1)]
        K = np.maximum(T + (k[0] - t[0]) + np.c_[0 * one, np.cumsum(g * np.diff(k - t), 1)], .2)
        base = np.maximum(J[:, -1] - K[:, -1] - SHIP, 0) - max(j[0] - k[0] - SHIP, 0); yrs = [max((M.days[d[-1]] - M.days[q]).days, 1) / 365 for q in d]
        R.setdefault("none", np.empty((n, len(C))))[:, c] = base
        for con, Z, s in (("TTF", T, SHIP + K - T), ("LNG", K, np.full_like(K, SHIP))):
            for h, (kind, starts, wk) in K4.items():
                memo, tot = {}, 0
                for s0 in starts:
                    a = b = np.zeros(n); pnl = np.zeros(n)
                    for q in range(len(d) - 1):
                        m = q - lag
                        if m == 0 or (m > 0 and wk and m % 5 == s0):
                            if m not in memo: memo[m] = _shares(kind, M, d[m], J[:, m], Z[:, m], s[:, m], yrs[m])
                            u, v = memo[m]; pnl -= FEE * (abs(u - a) + abs(v - b)); a, b = u, v
                        pnl += -a * (J[:, q+1] - J[:, q]) + b * (Z[:, q+1] - Z[:, q])
                    tot = tot + pnl - FEE * (abs(a) + abs(b))
                R.setdefault(f"{h} {con}", np.empty((n, len(C))))[:, c] = base + tot / len(starts)
            R.setdefault(f"half lock {con}", np.empty((n, len(C))))[:, c] = (base + R[f"full lock {con}"][:, c]) / 2
    return R


if __name__ == "__main__":
    pd.set_option("display.width", 200); M = E.Market(P); keep = ["none"] + [f"{s} {c}" for c in ("TTF", "LNG") for s in STRATS]
    for lag in (1, 0):
        a = panel(M, "A", lag); cr = (a.index >= "2022-04") & (a.index <= "2023-03")
        for l, m in (("A, all 94", cr | True), ("A, without the crisis twelve", ~cr), ("A, crisis twelve", cr)):
            q = a[m]; print(f"\nlag {lag} | {l}: {len(q)}"); print(score(q).loc[[k for k in keep if not k.endswith("LNG")]].round(2).to_string())
            for nm, x, y in PAIRS_B:
                if len(q) > 12: print("  %-24s downside %+.2f [%+.2f, %+.2f] | average %+.2f [%+.2f, %+.2f]" % (nm, *boot(q, x + " TTF", y + " TTF", 6), *boot(q, x + " TTF", y + " TTF", 6, lambda v, ax=0: v.mean(ax))))
        b = panel(M, "B", lag)
        for l, m in (("B, all 45", b.index > ""), ("B, without May 2023", b.index != "2023-05"), ("B, from 2024", b.index >= "2024-01")):
            q = b[m]; print(f"\nlag {lag} | {l}: {len(q)}"); print(score(q).loc[keep].round(2).to_string())
            for con in ("TTF", "LNG"):
                for nm, x, y in PAIRS_B: print("  %-4s %-24s downside %+.2f [%+.2f, %+.2f] | average %+.2f [%+.2f, %+.2f]" % (con, nm, *boot(q, f"{x} {con}", f"{y} {con}", 3), *boot(q, f"{x} {con}", f"{y} {con}", 3, lambda v, ax=0: v.mean(ax))))
                for x in ("full lock", "half lock", "two once", "two weekly"): print("  %-4s %-24s downside %+.2f [%+.2f, %+.2f]" % (con, x + " against none", *boot(q, f"{x} {con}", "none", 3)))
            for x in STRATS: print("  contract, %-14s downside %+.2f [%+.2f, %+.2f] | average %+.2f [%+.2f, %+.2f]" % (x, *boot(q, x + " LNG", x + " TTF", 3), *boot(q, x + " LNG", x + " TTF", 3, lambda v, ax=0: v.mean(ax))))
            print("  matching full lock against TTF weekly model, spread %+.2f [%+.2f, %+.2f]" % boot(q, "full lock LNG", "two weekly TTF", 3, lambda v, ax=0: v.std(ax)))
            print("  size curve", {c: [round(float(down(q[f"lock {s:.0%} {c}", "r"].values)), 2) for s in SHARES] for c in ("TTF", "LNG")})
    d1 = {n: x for n, x in B.cargoes(M)}; print("\nlocked on day one:", sum(x.j.iloc[0] - x.k.iloc[0] > SHIP for x in d1.values()), "of", len(d1), "| ended in Asia:", sum(x.j.iloc[-1] - x.k.iloc[-1] > SHIP for x in d1.values()))
    print("\nOther assumptions, next close: downside"); 
    for nm, kw in (("shipping 0.60", dict(ship=.6)), ("shipping 2.00", dict(ship=2.)), ("shipping 3.00", dict(ship=3.)), ("fee 0.10", dict(fee=.1)), ("two months", dict(h=2)), ("one month", dict(h=1))):
        q = panel(M, "B", **kw)
        for l, m in (("all", q.index > ""), ("no May 2023", q.index != "2023-05")): s = score(q[m]).downside; print("  %-14s %-12s %d" % (nm, l, m.sum()), {k: round(s[k], 2) for k in ("none", "full lock TTF", "half lock TTF", "two weekly TTF", "full lock LNG", "half lock LNG", "two weekly LNG")})
    print("\nExtra cost of the thin contract, $ per MMBtu for each trade of the European leg, full lock: downside")
    for e in (0, .025, .05, .1, .15, .2, .25, .3, .4, .5):
        q = panel(M, "B", extra=e); print("  %.3f" % e, {l: (round(score(q[m]).downside["full lock LNG"], 2), round(score(q[m]).downside["half lock TTF"], 2), round(score(q[m]).downside["two weekly TTF"], 2)) for l, m in (("all", q.index > ""), ("no May 2023", q.index != "2023-05"), ("2024", q.index >= "2024-01"))})
    C = list(B.cargoes(M)); nm = np.array([n for n, _ in C]); R = simulate(M, C); b = panel(M, "B")
    print("\nengines agree:", all(np.allclose(R[k][0], b[k, "r"], atol=1e-6) for k in R))
    for l, m in (("all 45", nm > ""), ("without May 2023", nm != "2023-05"), ("2024 on", nm >= "2024-01")):
        D = {k: down(v[:, m], 1) for k, v in R.items()}; S = {k: v[:, m].std(1) for k, v in R.items()}
        print(f"\nFair histories | {l}: share in which the first hedge has the lower downside, median gap, real gap, share of histories with a gap at least as favourable")
        for x, y in [(f"{p} {c}", f"{q} {c}") for c in ("TTF", "LNG") for p, q in (("half lock", "full lock"), ("two weekly", "full lock"), ("two weekly", "half lock"), ("two weekly", "two once"), ("two weekly", "gap weekly"))] + [(f"{p} {c}", "none") for c in ("TTF", "LNG") for p in ("full lock", "half lock", "two weekly")] + [(f"{s} LNG", f"{s} TTF") for s in STRATS] + [("full lock LNG", "two weekly TTF")]:
            z = D[x] - D[y]; u = S[x] - S[y]; print("  %-16s - %-16s lower in %3.0f%%, median %+.2f, real %+.2f, as favourable %3.0f%% | spread lower in %3.0f%%, real %+.2f" % (x, y, 100 * (z[1:] < 0).mean(), np.median(z[1:]), z[0], 100 * (z[1:] <= z[0]).mean(), 100 * (u[1:] < 0).mean(), u[0]))
        z = (D["two weekly TTF"] - D["full lock TTF"]) - (D["two weekly LNG"] - D["full lock LNG"]); print("  model helps more with TTF than with LNG: %3.0f%% of histories; real %+.2f" % (100 * (z[1:] < 0).mean(), z[0]))

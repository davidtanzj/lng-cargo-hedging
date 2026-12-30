"""Step 38: weekly Kirk and Bachelier hedges against rolling intrinsic."""
import numpy as np, pandas as pd
from lnghedge import engine as E
from run_step24_waiting import M, cargo_list, SHIP, FEE

RT = 4 * FEE   # both legs, in and out


def rolling(d, j, e, step=5, band=RT, ship=SHIP, fee=FEE, lag=1):
    """Futures profit, amount traded, worst running loss, share of days sold to Asia; averaged over the weekly schedules."""
    runs = []
    for s0 in range(step):
        a = pnl = tr = low = 0.; held = []; path = []
        for q in range(len(d) - 1):
            k = q - lag
            if k == 0 or (k > 0 and k % step == s0):
                g = j[k] - e[k] - ship; x = 1. if g > band else 0. if g < -band else a
                tr += 2 * abs(x - a); pnl -= 2 * fee * abs(x - a); a = x
            pnl += -a * (j[q + 1] - j[q]) + a * (e[q + 1] - e[q]); path.append(pnl); held.append(a)
        tr += 2 * a; pnl -= 2 * fee * a; runs.append((pnl, tr, np.mean(held), path))
    p = np.mean([r[0] for r in runs]); return p, np.mean([r[1] for r in runs]), min(0., p, np.mean([r[3] for r in runs], 0).min()), np.mean([r[2] for r in runs])


def table(fee=FEE, ship=SHIP, band=None, lag=1, step=5):
    o = []; band = 4 * fee if band is None else band
    for g, n, d, j, e, t in cargo_list():
        p = max(j[-1] - e[-1] - ship, 0) - max(j[0] - e[0] - ship, 0); r = dict(group=g, cargo=n, none=p); L = {}
        L["rolling"] = rolling(d, j, e, step, band, ship, fee, lag)[:3]; r["held"] = rolling(d, j, e, step, band, ship, fee, lag)[3]
        for nm, f in (("Kirk", E.rule_two), ("Bachelier", E.rule_gap)): L[nm] = E.run_hedge(M, d, j, e, f, "weekly", ship, fee, lag=lag)
        L["lock"] = E.run_hedge(M, d, j, e, E.rule_lock, "once", ship, fee, lag=lag)
        for nm, (x, tr, lo) in L.items(): r[nm], r[nm + "_fee"], r[nm + "_low"] = p + x, fee * tr, lo
        o.append(r)
    return pd.DataFrame(o)


down = lambda x, ax=0: np.sqrt((np.minimum(x, 0) ** 2).mean(ax))
mean = lambda x, ax=0: x.mean(ax)


def ci(z, a, b, f, block, n=5000, seed=1, s=""):
    x, y = z[a + s].values, z[b + s].values; m = len(x); rng = np.random.default_rng(seed)
    i = ((rng.integers(0, m, (n, -(-m // block)))[:, :, None] + np.arange(block)) % m).reshape(n, -1)[:, :m]
    return f"{f(x) - f(y):+.2f} [{np.percentile(f(x[i], 1) - f(y[i], 1), 5):+.2f}, {np.percentile(f(x[i], 1) - f(y[i], 1), 95):+.2f}]"


def samples(r):
    c = r[r.group == "crisis"]; big = (c.Kirk - c["rolling"]).abs().nlargest(3).index
    return {"outside crisis": (r[r.group == "calm"], 6), "crisis": (c, 6), "crisis less three biggest": (c.drop(big), 6), "all 94": (r[r.group != "LNG"], 6), "later 45": (r[r.group == "LNG"], 3), "later less May 2023": (r[(r.group == "LNG") & (r.cargo != "2023-05")], 3), "later, 2024 on": (r[(r.group == "LNG") & (r.cargo >= "2024-01")], 3)}


if __name__ == "__main__":
    pd.set_option("display.width", 200); r = table(); H = ["none", "lock", "rolling", "Kirk", "Bachelier"]
    for g, (z, b) in samples(r).items():
        print(f"\n{g} ({len(z)})"); print(pd.DataFrame({h: dict(average=z[h].mean(), downside=down(z[h].values), spread=z[h].std(), worst=z[h].min(), fees=z[h + "_fee"].mean() if h != "none" else 0, cash=down(z[h + "_low"].values) if h != "none" else 0) for h in H}).T.round(2).to_string())
        for m in ("Kirk", "Bachelier"):
            print(f"  {m} minus rolling: average {ci(z, m, 'rolling', mean, b)} | downside {ci(z, m, 'rolling', down, b)} | cash {ci(z, m, 'rolling', down, b, s='_low')} | better on {((z[m] - z['rolling']) > 1e-9).sum()}, worse on {((z[m] - z['rolling']) < -1e-9).sum()}, median {(z[m] - z['rolling']).median():+.2f}")
        print(f"  rolling minus lock: average {ci(z, 'rolling', 'lock', mean, b)} | downside {ci(z, 'rolling', 'lock', down, b)}; rolling never traded on {(z['rolling_fee'] < 1e-9).sum()}")
    c = samples(r)["crisis"][0]; d = (c["Kirk"] - c["rolling"]).sort_values(ascending=False); print("\nbiggest crisis differences", d[:5].round(2).tolist(), "share of best three %.0f%%" % (100 * d[:3].sum() / d.sum()))
    q = c["rolling_fee"] < 1e-9; print("crisis cargoes where rolling never traded: Kirk %.2f, where it did: Kirk %.2f rolling %.2f" % (c.Kirk[q].mean(), c.Kirk[~q].mean(), c["rolling"][~q].mean()))
    print("\nother settings: rolling, Kirk minus rolling, Bachelier minus rolling (average)")
    for nm, k in {"threshold 0": dict(band=0.), "threshold 0.05": dict(band=.05), "threshold 0.20": dict(band=.2), "rolling checked daily": dict(step=1), "same close": dict(lag=0), "two days late": dict(lag=2), "fee 0.05": dict(fee=.05), "no fee": dict(fee=0.), "shipping 0.60": dict(ship=.6), "shipping 2.00": dict(ship=2.)}.items():
        s = samples(table(**k)); print(f"{nm:22s}", {g: f"{z['rolling'].mean():+.2f} | {ci(z, 'Kirk', 'rolling', mean, b)} | {ci(z, 'Bachelier', 'rolling', mean, b)} | downs {down(z['rolling'].values):.2f} {down(z.Kirk.values):.2f}" for g, (z, b) in s.items() if g in ("outside crisis", "crisis", "later 45")})

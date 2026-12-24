"""Step 25: the extra result of waiting under other hedges, other assumptions, and invented markets with a known answer.
All run after the main results; the three planted errors in part 3 were fixed before running."""
import numpy as np, pandas as pd
from scipy.stats import norm
from lnghedge import engine as E, timeline as T
from run_step3 import P, D
from run_step24_waiting import M, cargo_list, model_value, boot, SHIP, FEE, B
from run_step22_one_change import STRATS, panel, score, down

GR = pd.Series({n: g for g, n, *_ in cargo_list() if g != "LNG"})


def groups(M_=M, h=3, route="asia_cape", ship=SHIP, fee=FEE, lag=1, rule=E.rule_two, freq="weekly"):
    """Average N of the main strategy with one assumption changed: calm, crisis, European LNG."""
    o = {"calm": [], "crisis": [], "LNG": []}
    for c in T.attach_prices(T.all_cargoes(h=h, route=route), P).itertuples():
        d = np.arange(M_.days.get_loc(pd.Timestamp(c.hedge_start)), M_.days.get_loc(pd.Timestamp(c.deadline)) + 1); j, t = M_.jkm[pd.Period(c.asia_month)].values[d], M_.ttf[pd.Period(c.europe_month)].values[d]; ok = ~np.isnan(j + t); d, j, t = d[ok], j[ok], t[ok]
        g = "crisis" if M_.days[d[-1]] >= pd.Timestamp("2021-09-01") and M_.days[d[0]] <= pd.Timestamp("2023-03-31") else "calm"
        o[g].append(max(j[-1] - t[-1] - ship, 0) - max(j[0] - t[0] - ship, 0) + E.run_hedge(M_, d, j, t, rule, freq, ship, fee, lag=lag)[0])
    if route == "asia_cape":
        for n, x in B.cargoes(M_, h):
            d, j, k = x.index.values, x.j.values, x.k.values; o["LNG"].append(max(j[-1] - k[-1] - ship, 0) - max(j[0] - k[0] - ship, 0) + E.run_hedge(M_, d, j, k, rule, freq, ship, fee, lag=lag)[0])
    return {k: (len(v), np.mean(v)) if v else (0, np.nan) for k, v in o.items()}


def invented(f=1., basis=0., drift=0., n=2000, seed=8):
    """The 45 later cargoes with their real overlaps, start prices, and volatility estimates, on invented lognormal prices.
    f: true volatility as a multiple of the model's; basis: extra weekly-size noise in the hedge contract, as a yearly share of Europe's price; drift: Asia's yearly rise."""
    rng = np.random.default_rng(seed); C = [(n_, d, j, e) for g, n_, d, j, e, _ in cargo_list() if g == "LNG"]; lo = min(d[0] for _, d, *_ in C); hi = max(d[-1] for _, d, *_ in C); z = rng.standard_normal((3, n, hi - lo + 1)).cumsum(2)
    W, true, un, N = [], [], [], []
    for _, d, j, e in C:
        y = (M.days[d[-1]] - M.days[d[0]]).days / 365; m = d[-1] - d[0]; q = np.arange(m + 1); dt = y / m; i = d[0]; w = z[:, :, d[0] - lo:d[-1] - lo + 1] - z[:, :, [d[0] - lo]]
        a, b, r = f * M.v_j[i], f * M.v_t[i], M.rho[i]; J = j[0] * np.exp(a * np.sqrt(dt) * w[0] + (drift - a * a / 2) * q * dt); Z = e[0] * np.exp(b * np.sqrt(dt) * (r * w[0] + np.sqrt(1 - r * r) * w[1]) - b * b / 2 * q * dt); H = Z + basis * e[0] * np.sqrt(dt) * w[2]
        W.append(model_value(i, j[0], e[0], y)); true.append(model_value(i, j[0], e[0], y, scale=f)); p = np.maximum(J[:, -1] - Z[:, -1] - SHIP, 0) - max(j[0] - e[0] - SHIP, 0); un.append(p); tot = 0
        K = Z + SHIP; wt = Z / K; left = np.maximum((m - q) * dt, 1e-6); v = np.sqrt(np.maximum(M.v_j[i]**2 + (wt * M.v_t[i])**2 - 2 * r * wt * M.v_j[i] * M.v_t[i], 1e-10) * left); x = np.log(J / K) / v + v / 2; u1, u2 = norm.cdf(x), norm.cdf(x - v)
        for s0 in range(5):
            at = np.array([max([0] + [k for k in range(1, g + 1) if k % 5 == s0]) for g in range(m)]); A, G = (np.c_[np.zeros(n), s[:, at[:-1]]] for s in (u1, u2)); fee = FEE * sum(np.abs(np.diff(np.c_[np.zeros(n), s, np.zeros(n)])).sum(1) for s in (A, G)); tot = tot + (p + (-A * np.diff(J) + G * np.diff(H)).sum(1) - fee) / 5
        N.append(tot)
    N, un = np.array(N).T, np.array(un).T; return dict(W=np.mean(W), true=np.mean(true), unhedged=un.mean(), N=N.mean(), spread=N.std(1, ddof=1).mean(), wait_spread=un.std(1, ddof=1).mean(), se=N.mean(1).std() / np.sqrt(n), avg45=N.mean(1).std())


if __name__ == "__main__":
    pd.set_option("display.width", 200); a = panel(M, "A"); b = panel(M, "B"); show = ["none"] + [f"{s} TTF" for s in STRATS]
    print("1. the same decision with other hedges, next close")
    for l, q, ks in (("calm 72, TTF", a[(GR.reindex(a.index) == "calm").values], show), ("crisis 22, TTF", a[(GR.reindex(a.index) == "crisis").values], show), ("45 later cargoes, European LNG price", b, show + [f"{s} LNG" for s in STRATS]), ("without May 2023", b[b.index != "2023-05"], show + [f"{s} LNG" for s in STRATS])):
        s = score(q).loc[ks]; r = [boot(q[k, "r"].values, 3 if "later" in l or "May" in l else 6) for k in ks]; s["low"], s["high"] = np.array(r).T; print(f"\n{l} ({len(q)})\n", s.round(2).to_string())
    print("\n2. other assumptions, average N of the main strategy")
    half = E.Market(P, window=126)
    for nm, k in {"main": {}, "same close": dict(lag=0), "two days later": dict(lag=2), "one month": dict(h=1), "two months": dict(h=2), "six months": dict(h=6), "Panama": dict(route="asia_panama", M_=E.Market(P, 0)), "shipping 0.60": dict(ship=.6), "shipping 2.00": dict(ship=2.), "shipping 3.00": dict(ship=3.), "fee 0.01": dict(fee=.01), "fee 0.05": dict(fee=.05), "fee 0.10": dict(fee=.1), "half-year window": dict(M_=half), "gap model": dict(rule=E.rule_gap)}.items(): print(f"  {nm:17s}", {g: f"{v[1]:+.2f} ({v[0]})" for g, v in groups(**k).items()})
    print("\n3. invented markets, 45 cargoes, 2,000 histories")
    for nm, k in (("model right", {}), ("true volatility 30% lower", dict(f=.7)), ("mismatched contract", dict(basis=.15)), ("Asia drifts up 30% a year", dict(drift=.3))): print(f"  {nm}", {x: round(float(v), 3) for x, v in invented(**k).items()})
    print("\n4. could a trader tell in advance? $1 rule"); R = pd.read_csv(D + "step24_waiting.csv")
    sw, gap = [], []
    for g, n, d, j, e, t in cargo_list(): sw.append(M.v_gap[d[0]] * np.sqrt((M.days[d[-1]] - M.days[d[0]]).days / 365)); gap.append(j[0] - e[0] - SHIP)
    on = (np.array(sw) >= 1) & (np.abs(gap) < np.array(sw))
    for g in ("calm", "crisis", "LNG"):
        m = (R.group == g).values; print(f"  {g}: rule on {(on & m).sum()} N {R.N[on & m].mean():+.2f} W {R.W[on & m].mean():.2f}; off {(~on & m).sum()} N {R.N[~on & m].mean():+.2f} W {R.W[~on & m].mean():.2f}")
    print("  funding the worst running loss for three months at 6%:", {g: round(-R.low[R.group == g].mean() * .015, 4) for g in ("calm", "crisis", "LNG")})

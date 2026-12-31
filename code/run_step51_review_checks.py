"""Step 51: further checks. The 45 cargoes at TTF, what the $1 rule picked in 2026, and whether the trading delay explains rolling intrinsic's losses."""
import numpy as np, pandas as pd
from run_step50_final_focus import cargo, C, down
from run_step46_which_formula import M, SHIP
r = pd.DataFrame([cargo(c) for c in C]); H = ["No hedge", "Rolling intrinsic", "Bachelier", "Kirk", "Pull-back"]
show = lambda t, z: print(t, len(z), {h: (round(float(z[h].mean()), 2), round(float(down(z[h].values)), 2)) for h in H})
t = r[r.group != "LNG"].copy(); l = r[r.group == "LNG"]; k = set(l.cargo.astype(str))
same = t[t.cargo.astype(str).isin(k)]; show("same cargoes at TTF", same); show("  at LNG", l); show("  TTF, no crisis cargoes", same[same.group != "crisis"])
W = []
for i, c in enumerate(C):
    g, n, d, j, e, x = c
    if g == "LNG": continue
    G0 = j[0] - e[0] - SHIP; s = M.v_gap[d[0]] * .5; W.append(dict(cargo=str(n), G0=G0, GD=j[-1] - e[-1] - SHIP, swing=s, rule="Kirk" if s >= 1 and abs(G0) <= s else "Rolling intrinsic"))
w = pd.DataFrame(W).set_index("cargo"); t.index = t.cargo.astype(str); t = t.join(w, rsuffix="_"); print("picks", t.rule.value_counts().to_dict())
z = t[(t.index >= "2026-04")]; z = z.assign(follow=[a[a["rule"]] for _, a in z.iterrows()]); print("2026 picks", z.rule.value_counts().to_dict(), "rule", round(z.follow.mean(), 2), "rolling", round(z["Rolling intrinsic"].mean(), 2), "Kirk", round(z.Kirk.mean(), 2))

# rolling intrinsic traded at the signal's own close: does the one-day delay cause its losses?
from run_step38_rolling_intrinsic import table, rolling
for lag in (0, 1):
    q = table(lag=lag)
    for g in ("calm", "crisis", "LNG"):
        z = q[q.group == g]; print("rolling, delay", lag, g, "average", round(z["rolling"].mean(), 2), "downside", round(down(z["rolling"].values), 2), "worst", round(z["rolling"].min(), 2), "losers beyond a cent", int((z["rolling"] < -.01).sum()), "| Kirk", round(z.Kirk.mean(), 2), round(down(z.Kirk.values), 2))
# Kirk less rolling intrinsic with one assumption changed
from run_step25_waiting_checks import T, P, B, E
FEE = .025
def lead(M_=M, h=3, route="asia_cape", ship=SHIP, fee=FEE, lag=1):
    o = {"calm": [], "crisis": [], "LNG": []}
    def one(g, d, j, e): p = max(j[-1] - e[-1] - ship, 0) - max(j[0] - e[0] - ship, 0); o[g].append((p + E.run_hedge(M_, d, j, e, E.rule_two, "weekly", ship, fee, lag=lag)[0], p + rolling(d, j, e, 5, 4 * fee, ship, fee, lag)[0]))
    for c in T.attach_prices(T.all_cargoes(h=h, route=route), P).itertuples():
        d = np.arange(M_.days.get_loc(pd.Timestamp(c.hedge_start)), M_.days.get_loc(pd.Timestamp(c.deadline)) + 1); j, t = M_.jkm[pd.Period(c.asia_month)].values[d], M_.ttf[pd.Period(c.europe_month)].values[d]; ok = ~np.isnan(j + t); d, j, t = d[ok], j[ok], t[ok]
        one("crisis" if M_.days[d[-1]] >= pd.Timestamp("2021-09-01") and M_.days[d[0]] <= pd.Timestamp("2023-03-31") else "calm", d, j, t)
    if route == "asia_cape":
        for n, x in B.cargoes(M_, h): one("LNG", x.index.values, x.j.values, x.k.values)
    return {g: np.round([np.mean([a for a, _ in v]), np.mean([a - b for a, b in v]), down(np.array([a for a, _ in v])) - down(np.array([b for _, b in v]))], 2).tolist() for g, v in o.items() if v}
print("Kirk average, less rolling average, less rolling downside")
for n, k in {"main": {}, "same close": dict(lag=0), "two days": dict(lag=2), "one month": dict(h=1), "two months": dict(h=2), "six months": dict(h=6), "Panama": dict(route="asia_panama", M_=E.Market(P, 0)), "ship .60": dict(ship=.6), "ship 2": dict(ship=2.), "ship 3": dict(ship=3.), "fee .01": dict(fee=.01), "fee .05": dict(fee=.05), "fee .10": dict(fee=.1), "half year": dict(M_=E.Market(P, window=126))}.items(): print(n, lead(**k))

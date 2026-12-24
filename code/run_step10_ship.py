"""Moving ship costs. Extra cost of Asia = extra ship days x daily hire + extra gas burned on the way.
Extra days: 34 - 12 = 22 each way (Cape). Gas burned: 0.085% of the cargo a day loaded, 0.04% empty (Platts' published assumption)."""
import os
DATA = os.environ.get("LNG_DATA", os.path.join(os.path.dirname(os.path.abspath(__file__)), "../data")) + "/"
import numpy as np, pandas as pd
from lnghedge import data, engine as E, hedges as H, timeline as T
from run_step3 import P, D
from run_step5 import card
X = pd.read_excel(DATA + "public/US_LNG_Exports_Details_Jan2016-Oct2026.xlsx", sheet_name=1)
X = X[(X["Mode of Transport"] == "Vessel") & (X.Activity == "Exports")]
load = X.groupby(["Arrival/Departure Date", "Tanker"])["Volume (MMCF)"].sum(); load = load[load > 2000]
MMBTU = 1037 * load.median()   # EIA heat content of US gas, about 1,037 Btu per cubic foot
DAYS, BURN = 22, 22 * (0.00085 + 0.0004)
hire = data.ship_rate(DATA)
S = {"none": E.RULES["none"], "lock": E.RULES["lock"], "gap once": E.RULES["gap once"], "gap weekly": E.RULES["gap weekly"], "two once": E.RULES["two once"], "two weekly": E.RULES["two weekly"]}


def cost_table(M, scale=1.0):
    return scale * hire.reindex(M.days.union(hire.index)).ffill().reindex(M.days).values * 2 * DAYS / MMBTU


def run(M, tl, mode, scale=1.0, fee=.025, lag=0):
    """mode: 'fixed' ship cost stays at day one; 'moving' it moves and the hedge sees it; 'blind' it moves, the hedge keeps day one's cost;
    'hire hedged' it moves, and the ship is hired on day one for the share of the cargo likely to go to Asia (two-market share)."""
    hc = cost_table(M, scale); out = []
    for c in tl.itertuples():
        A, En = pd.Period(c.asia_month), pd.Period(c.europe_month)
        d = np.arange(M.days.get_loc(pd.Timestamp(c.hedge_start)), M.days.get_loc(pd.Timestamp(c.deadline)) + 1)
        j, t = M.jkm[A].values[d], M.ttf[En].values[d]; ok = ~np.isnan(j + t) & ~np.isnan(hc[d]); d, j, t = d[ok], j[ok], t[ok]
        full = hc[d] + BURN * j
        real = np.full(len(d), full[0]) if mode == "fixed" else full
        seen = np.full(len(d), full[0]) if mode in ("fixed", "blind") else full
        r = {"cargo": c.cargo, "c0": full[0], "c1": full[-1], "hire0": hc[d[0]], "hire1": hc[d[-1]], "day1": max(j[0]-t[0]-full[0], 0), "choice": max(j[-1]-t[-1]-real[-1], 0)}
        for n, (rule, f) in S.items():
            p = E.run_hedge(M, d, j, t, rule, f, seen, fee, lag=lag, trace=True)
            r[n] = r["choice"] - r["day1"] + p[0]; r["T:" + n] = p[1]
            if mode == "hire hedged":   # share x change in hire, share reset with the gas hedge
                r[n] += sum(a * (hc[d[q+1]] - hc[d[q]]) for q, (_, a, b, _) in enumerate(p[3]))
        out.append(r)
    return pd.DataFrame(out)


if __name__ == "__main__":
    pd.set_option("display.width", 200); M = E.Market(P); tl = T.attach_prices(T.all_cargoes(), P)
    print(f"cargo size from {len(load)} US cargoes (2016 to Oct 2026): median {load.median():.0f} MMcf = {MMBTU/1e6:.2f} million MMBtu; gas burned {100*BURN:.2f}% of cargo")
    f = cost_table(M) + BURN * M.jkm.apply(lambda r: r.dropna().iloc[1] if r.notna().sum() > 1 else np.nan, axis=1).values
    f = pd.Series(f, M.days); print("extra cost by year\n", f.groupby(f.index.year).agg(["min", "mean", "max"]).round(2)); print("on 30 Sep 2022: %.2f (S&P published difference 3.62)" % f.asof(pd.Timestamp("2022-09-30")))
    for scale in (1.0, 2.0):
        for mode in ("fixed", "moving", "blind", "hire hedged"):
            r = run(M, tl, mode, scale); print(f"\nhire x{scale}, {mode}: Asia chosen {(r.choice>0).sum()}, lockable {(r.day1>0).sum()}, cost start {r.c0.mean():.2f}, change sd {(r.c1-r.c0).std():.2f}"); print(card(r, list(S)).to_string())
            for a, b in (("gap once", "gap weekly"), ("lock", "two weekly")): print(f"{b} - {a} {(r[b]-r[a]).mean():.2f} {H.bootstrap_diff(r[a], r[b]).round(2)}", end="; ")
            if scale == 1 and mode == "moving": r.to_csv(D + "step10_ship.csv", index=False)
    r = run(M, tl, "moving", lag=1); print("\n\nmoving, next close"); print(card(r, list(S)).to_string()); print([(b, (r[b]-r[a]).mean().round(2), H.bootstrap_diff(r[a], r[b]).round(2)) for a, b in (("gap once", "gap weekly"), ("lock", "two weekly"))])

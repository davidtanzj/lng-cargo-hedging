"""European LNG is not TTF. Sell Europe at the ICE European LNG futures price and hedge with TTF or with that future.
Deadline here = last day before the European LNG contract starts averaging (end of month E-2), so every price is live."""
import os
DATA = os.environ.get("LNG_DATA", os.path.join(os.path.dirname(os.path.abspath(__file__)), "../data")) + "/"
import numpy as np, pandas as pd
from lnghedge import engine as E, hedges as H, timeline as T
from lnghedge.calendar import ttf_last_trade, _bday
from run_step3 import P

BAD = pd.Timestamp("2026-11-04")


def cargoes(M, h=3):
    for e in pd.period_range("2023-03", "2027-03", freq="M"):
        D = ttf_last_trade(e - 1); S = _bday(D - pd.DateOffset(months=h), 0, "backward")
        if S < pd.Timestamp("2022-12-05") or D > M.days[-1]: continue
        d = np.where((M.days >= S) & (M.days <= D))[0]
        x = pd.DataFrame({"j": M.jkm[e + 1].values[d], "t": M.ttf[e].values[d], "k": M.eulng[e].values[d]}, index=d)
        x = x[M.days[d] != BAD].dropna()
        yield str(e), x


def run(M, h=3, ship=1.2, fee=.025, lag=0):
    out = []
    for name, x in cargoes(M, h):
        d, j, t, k = x.index.values, x.j.values, x.t.values, x.k.values
        aware = ship + (k - t)             # shipping plus today's LNG discount: same as choosing on LNG prices
        r = {"cargo": name, "n": len(d), "disc0": k[0]-t[0], "disc1": k[-1]-t[-1], "day1": max(j[0]-k[0]-ship, 0), "choice": max(j[-1]-k[-1]-ship, 0),
             "ttf_choice": max(j[-1]-t[-1]-ship, 0)}
        b = r["choice"] - r["day1"]; r["none"] = b
        for nm, rule in (("lock", E.rule_lock), ("two weekly", E.rule_two)):
            st = "once" if nm == "lock" else "weekly"
            r[nm + ", ignores discount, TTF"] = b + E.run_hedge(M, d, j, t, rule, st, ship, fee, lag=lag)[0]
            r[nm + ", allows for it, TTF"] = b + E.run_hedge(M, d, j, t, rule, st, aware, fee, lag=lag)[0]
            r[nm + ", allows for it, LNG future"] = b + E.run_hedge(M, d, j, k, rule, st, ship, fee, lag=lag)[0]
        out.append(r)
    return pd.DataFrame(out)


if __name__ == "__main__":
    M = E.Market(P); pd.set_option("display.width", 200)
    for lag in (0, 1):
        for h, c in ((3, 1.2), (3, .6), (3, 2.0), (2, 1.2), (1, 1.2)):
            r = run(M, h, c, lag=lag); N = [n for n in r if n == "none" or "," in n]
            print(f"\nlag {lag}, {h} months, shipping {c}: {len(r)} cargoes {r.cargo.iloc[0]} to {r.cargo.iloc[-1]}; Asia chosen on LNG price {(r.choice>0).sum()}, on TTF {(r.ttf_choice>0).sum()}; lockable {(r.day1>0).sum()}; discount start {r.disc0.mean():.2f}, change sd {(r.disc1-r.disc0).std():.2f}")
            print(pd.DataFrame({n: H.summary(r[n]) for n in N}).T.round(2).to_string())
            a, b = "two weekly, allows for it, TTF", "two weekly, allows for it, LNG future"
            print("LNG future minus TTF hedge", (r[b]-r[a]).mean().round(3), H.bootstrap_diff(r[a], r[b]).round(3), "sd of difference", (r[b]-r[a]).std().round(2))
            a = "two weekly, ignores discount, TTF"; b = "two weekly, allows for it, TTF"
            print("allowing minus ignoring", (r[b]-r[a]).mean().round(3), H.bootstrap_diff(r[a], r[b]).round(3))
    # daily basis risk by contract
    b = (M.eulng - M.ttf).copy(); b.loc[BAD] = np.nan
    w = b.diff(5).stack(); tt = M.ttf.diff(5).stack(); z = pd.concat([w, tt], axis=1).dropna(); z.columns = ["b", "t"]
    print("\nweekly discount change sd %.2f against weekly TTF change sd %.2f; corr of LNG future and TTF weekly moves %.3f" % (z.b.std(), z.t.std(), (z.b + z.t).corr(z.t)))
    # 2022: how big a European LNG discount would have sent each cargo to Asia?
    r = pd.read_csv(DATA + "clean/step5_per_cargo.csv"); q = r[r.cargo.between("2022-04", "2023-03")]
    for c in (1.2, 3.62): print("discount needed at shipping", c, dict(zip(q.cargo, (c - q.gap1).round(2))))

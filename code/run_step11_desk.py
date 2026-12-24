"""Real-desk limits: contracts per cargo against open contracts, cash calls, and currency."""
import os
DATA = os.environ.get("LNG_DATA", os.path.join(os.path.dirname(os.path.abspath(__file__)), "../data")) + "/"
import numpy as np, pandas as pd
from lnghedge import data, engine as E, hedges as H, timeline as T
from run_step3 import P
from run_step5 import go
from run_step9_basis import run as basis_run
CARGO = 3.66e6; JKM_LOT = 10_000          # MMBtu
pd.set_option("display.width", 200)
if __name__ == "__main__":
    M = E.Market(P); tl = T.attach_prices(T.all_cargoes(), P)
    ttf_lot = 24 * 30.4 * data.MMBTU_PER_MWH
    print(f"one cargo = {CARGO/JKM_LOT:.0f} JKM contracts, {CARGO/ttf_lot:.0f} TTF contracts of 1 MW for a month")
    g, oi = data.load_generics(DATA)
    for y, o in oi.groupby(oi.index.year):
        if y >= 2019: print(y, "median open contracts, month 4: JKM", o.ASIA4.median(), "TTF", o.EUGAS4.median(), "| one cargo as share: JKM %.0f%%, TTF %.1f%%" % (100*CARGO/JKM_LOT/o.ASIA4.median(), 100*CARGO/ttf_lot/o.EUGAS4.median()))
    r = go()
    print("\nworst running futures loss, $ million per cargo (cash to post before the cargo pays)")
    L = pd.DataFrame({k: r["L:" + k] * CARGO / 1e6 for k in ("lock", "relock weekly", "gap once", "gap weekly", "two once", "two weekly", "two daily")}); L.index = r.cargo
    print(pd.DataFrame({"average": L.mean(), "worst": L.min(), "worst cargo": L.idxmin(), "cargoes beyond $10m": (L < -10).sum()}).round(1).to_string())
    # what if the trader had hedged the cargo itself (sold the whole Europe price) as well: cash call on a full short TTF position
    w = []
    for c in tl.itertuples():
        d = (M.days >= pd.Timestamp(c.hedge_start)) & (M.days <= pd.Timestamp(c.deadline)); t = M.ttf[pd.Period(c.europe_month)][d].dropna()
        w.append(-(t.max() - t.iloc[0]) * CARGO / 1e6)
    w = pd.Series(w, tl.cargo); print("full Europe price sold: worst cash call $m", w.min().round(0), w.idxmin(), "average", w.mean().round(1), "beyond $50m:", (w < -50).sum())
    # currency: futures profit is in euros; compare fixed-rate hedge with converting each day's euro profit
    fx = P.drop_duplicates("date").set_index("date").eurusd.reindex(M.days)
    eur = P.pivot(index="date", columns="delivery", values="ttf_eur").reindex(M.days)
    diff = []
    for c in tl.itertuples():
        ix = np.where((M.days >= pd.Timestamp(c.hedge_start)) & (M.days <= pd.Timestamp(c.deadline)))[0]
        x = pd.DataFrame({"e": eur[c.europe_month].values[ix], "f": fx.values[ix]}).dropna()
        usd = (x.e * x.f).iloc[-1] - (x.e * x.f).iloc[0]; paid = (x.e.diff() * x.f).iloc[1:].sum(); diff.append((usd - paid) / data.MMBTU_PER_MWH)
    diff = pd.Series(diff, tl.cargo); print("\ncurrency left over on a full TTF position, $/MMBtu: sd %.2f, worst %.2f (%s), average size %.2f" % (diff.std(), diff.min(), diff.idxmin(), diff.abs().mean()))
    # break-even fee for the preset and the two-market comparison
    for a, b in (("gap once", "gap weekly"), ("lock", "two weekly")):
        gain = (r[b] - r[a]).mean(); extra = (r["T:" + b] - r["T:" + a]).mean(); print(f"{b} - {a}: gain {gain:.2f}, extra trading {extra:.2f} legs, break-even fee {0.025 + gain/extra:.3f} per leg")
    b = basis_run(M); q = (b["two weekly, allows for it, LNG future"] - b["two weekly, allows for it, TTF"]); q.index = b.cargo
    print("\nLNG-future gain by cargo, largest", q.sort_values().iloc[[0, 1, -4, -3, -2, -1]].round(2).to_dict(), "| without the largest three", np.sort(q)[:-3].mean().round(3), "| after 2023:", q[q.index >= "2024-01"].mean().round(3), "n", (q.index >= "2024-01").sum())
    b.index = b.cargo; z = b[b.index >= "2024-01"]; print("2024 on, worst5: TTF %.2f, LNG future %.2f; spread %.2f, %.2f" % tuple([H.summary(z[k])["worst5"] for k in ("two weekly, allows for it, TTF", "two weekly, allows for it, LNG future")] + [z[k].std() for k in ("two weekly, allows for it, TTF", "two weekly, allows for it, LNG future")]))
    # 2022 case: published European LNG prices against futures the same day
    print("\n2022 case (published S&P discount, freight difference 3.62 on 30 Sep only)")
    for day, En, disc in (("2022-07-27", "2022-09", 17.05), ("2022-09-30", "2022-11", 25.05)):
        d = pd.Timestamp(day); t, j = M.ttf[pd.Period(En)][d], M.jkm[pd.Period(En) + 1][d]
        print(day, f"TTF {t:.2f}, JKM next month {j:.2f}, gap on TTF {j-t:.2f}, gap on European LNG {j-t+disc:.2f}")

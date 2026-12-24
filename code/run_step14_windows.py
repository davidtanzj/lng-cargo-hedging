"""Step 14: is stale volatility why the model hedges lost on the January to April 2023 cargoes?
Windows fixed before this run, but after step 4 was seen: 3 months, 6 months, 1 year (main), 2 years,
a fading 30-day half-life, and volatility scaled by today's price level."""
import numpy as np, pandas as pd
from lnghedge import engine as E, hedges as H, timeline as T
from run_step3 import P
from run_step5 import go
W = {"3 months": dict(window=63), "6 months": dict(window=126), "1 year (main)": {}, "2 years": dict(window=504), "fading, 30-day half-life": dict(halflife=30)}
Q = ["2023-01", "2023-02", "2023-03", "2023-04"]
def fix(kw):
    if kw.get("window", 252) >= 120: return go(lag=1, **kw)
    # a 63-day window has fewer than the 120 observations the main rule asks for
    old = E.Market._vols
    def v(self, ahead, window, halflife):
        old(self, ahead, 252, None); w = self.weekly.rolling(window, min_periods=40); s = w.std() * np.sqrt(252 / 5)
        self.v_gap, self.v_rel, self.v_j, self.v_t = s.gap.values, s.rel.values, s.j.values, s.t.values
        self.rho = self.weekly[["j", "t"]].dropna().rolling(window, min_periods=40).corr().xs("j", level=1)["t"].reindex(self.days).ffill().values
    E.Market._vols = v
    try: return go(lag=1, **{k: x for k, x in kw.items() if k != "window"}, window=kw["window"])
    finally: E.Market._vols = old
rows = []
for nm, kw in W.items():
    r = fix(kw); four = r.cargo.isin(Q)
    for k in ("gap once", "gap weekly", "two once", "two weekly") + (("scaled once", "scaled weekly") if "main" in nm else ()):
        rows.append({"window": nm, "hedge": k, "average": r[k].mean(), "worst5": H.summary(r[k])["worst5"] if "worst5" in H.summary(r[k]) else np.sort(r[k])[:5].mean(), "four cargoes, average": r.loc[four, k].mean(), "average without them": r.loc[~four, k].mean(), "worst5 without them": np.sort(r.loc[~four, k])[:5].mean(), "vol told (four)": r.loc[four, "vol"].mean() if "gap" in k else np.nan})
    for a, b in (("gap once", "gap weekly"), ("lock", "two weekly")): print(nm, b, "-", a, round((r[b]-r[a]).mean(), 3), H.bootstrap_diff(r[a], r[b]).round(3), "| without the four", round((r[b]-r[a])[~four].mean(), 3), H.bootstrap_diff(r[a][~four], r[b][~four]).round(3))
pd.set_option("display.width", 220); print(pd.DataFrame(rows).round(2).to_string())

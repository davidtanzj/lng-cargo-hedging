"""Step 15: what if European LNG had traded far below TTF, as published for 27 July and 30 September 2022?
Desk sells TTF against the whole cargo on day one, then adds a hedge for the option to go to Asia.
The cargo is worth max(Asia - shipping, TTF - discount) at the deadline. Discount: a scenario, not data.
Result = final value plus futures profit, minus the best value lockable on day one with no discount."""
import numpy as np, pandas as pd
from lnghedge import engine as E, timeline as T
from run_step3 import P
M = E.Market(P); tl = T.attach_prices(T.all_cargoes(), P); tl["dl"] = pd.to_datetime(tl.deadline)
q = tl[(tl.dl >= "2022-07-01") & (tl.dl <= "2022-12-31")]; print("cargoes:", list(q.cargo)); PUB = {"none": 0, "5": 5, "10": 10, "17.05 (published gap, 27 Jul 2022)": 17.05, "25.05 (published gap, 30 Sep 2022)": 25.05}
def cargo(r, disc, rule, step, told, ship=3.62, fee=.025, lag=1):
    d = np.arange(M.days.get_loc(pd.Timestamp(r.hedge_start)), M.days.get_loc(pd.Timestamp(r.deadline)) + 1); j, t = M.jkm[pd.Period(r.asia_month)].values[d], M.ttf[pd.Period(r.europe_month)].values[d]
    ok = ~np.isnan(j + t); d, j, t = d[ok], j[ok], t[ok]; path = np.linspace(0, disc, len(d))   # opens steadily over the hedge
    s = ship - path if told else np.full(len(d), ship)   # a told desk treats a lower Europe price as cheaper Asia
    pnl = E.run_hedge(M, d, j, t, rule, step, s, fee, lag=lag)[0]
    return max(j[-1] - ship, t[-1] - disc) - (t[-1] - t[0]) - max(j[0] - ship, t[0]) + pnl, j[-1] - ship > t[-1] - disc
rows = []
if __name__ != "__main__": PUB = {}
for nm, D in PUB.items():
    for h, rule, step, told in (("TTF sold, no option hedge", E.rule_none, "once", 0), ("plus lock", E.rule_lock, "once", 0), ("plus two-market weekly, not told", E.rule_two, "weekly", 0), ("plus two-market weekly, told of the discount", E.rule_two, "weekly", 1)):
        x = [cargo(r, D, rule, step, told) for r in q.itertuples()]; v = np.array([a for a, _ in x]); rows.append(dict(discount=nm, hedge=h, average=v.mean(), worst=v.min(), best=v.max(), to_asia=sum(b for _, b in x), n=len(v), loss_if_stuck_in_europe=-D))
if __name__ == "__main__": pd.set_option("display.width", 220); r = pd.DataFrame(rows); print(r.round(2).to_string())

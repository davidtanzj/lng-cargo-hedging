"""Checks on step 5: later execution, starting weekday, horizon, route, costs, volatility, single cargoes."""
import numpy as np, pandas as pd
from run_step5 import go, card, H, E
S = ["none", "lock", "relock weekly", "gap once", "gap weekly", "two once", "two weekly", "two daily"]
PAIRS = (("gap once", "gap weekly"), ("lock", "gap weekly"), ("lock", "two weekly"), ("two once", "two weekly"))


def line(r, title):
    print(f"\n{title} ({len(r)})"); print(card(r, S)[["average", "worst5", "loss size", "traded"]].T.to_string())
    print("  ".join(f"{b} - {a}: {(r[b]-r[a]).mean():.2f} {H.bootstrap_diff(r[a], r[b]).round(2)}" for a, b in PAIRS))


if __name__ == "__main__":
    r = go(); line(r, "main")
    line(go(lag=1), "trade one day later"); line(go(lag=2), "trade two days later")
    for h in (1, 2, 6): line(go(h=h), f"{h} months")
    line(go(route="asia_panama"), "Panama")
    for c in (.6, 2.): line(go(ship=c), f"shipping {c}")
    for f in (.05, .1): line(go(fee=f), f"fee {f}")
    line(go(halflife=30), "fast volatility"); line(go(window=126), "half-year volatility"); line(go(months_ahead=2), "volatility two months ahead")
    print("\nlargest differences, two weekly - lock"); d = (r["two weekly"] - r["lock"]); print(r.assign(d=d)[["cargo", "gap0", "gap1", "ttf0", "d"]].sort_values("d").iloc[[0,1,2,3,-10,-9,-8,-7,-6,-5,-4,-3,-2,-1]].round(2).to_string())
    for k in (1, 3, 5, 10):
        for a, b in PAIRS:
            x = np.sort(r[b] - r[a]); print(f"drop best {k}: {b} - {a} {x[:-k].mean():.3f}", end=" | ")
        print()
    print("share of cargoes better:", {f"{b}>{a}": round(((r[b] - r[a]) > 0).mean(), 2) for a, b in PAIRS})
    for bl in (3, 12): print("block", bl, [H.bootstrap_diff(r[a], r[b], block=bl).round(2).tolist() for a, b in PAIRS])

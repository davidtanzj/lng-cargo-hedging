"""Adjusted and two-market hedges on all cargoes."""
import numpy as np, pandas as pd
from lnghedge import timeline as T, hedges as H, engine as E
from run_step3 import P, D
pd.set_option("display.width", 220)
R = list(E.RULES)


def go(h=3, route="asia_cape", ship=H.SHIP, fee=H.FEE, rules=E.RULES, lag=0, **mk):
    M = E.Market(P, 1 if route == "asia_cape" else 0, **mk)
    return E.run_all(M, T.attach_prices(T.all_cargoes(h=h, route=route), P), rules, ship, fee, lag)


def card(r, names=None):
    names = names or [n for n in R if n in r]
    t = pd.DataFrame({n: H.summary(r[n]) for n in names}).T
    t["loss size"] = [np.sqrt((np.minimum(r[n], 0) ** 2).mean()) for n in names]
    t["traded"] = [r["T:" + n].mean() for n in names]
    return t.drop(columns="n").round(2)


if __name__ == "__main__":
    r = go(); r.to_csv(D + "step5_per_cargo.csv", index=False)
    old = pd.read_csv(D + "step4_per_cargo.csv")
    print("matches step 4:", np.allclose(r["gap once"], old.model), np.allclose(r["lock"], old["lock"]), np.allclose(r["none"], old["none"]))
    print(card(r))
    for a, b in (("gap once", "gap weekly"), ("lock", "gap weekly"), ("lock", "two weekly"), ("gap weekly", "two weekly"), ("two once", "two weekly"), ("none", "two weekly"), ("gap weekly", "scaled weekly")):
        print(f"{b} minus {a}: {(r[b]-r[a]).mean():.2f}", H.bootstrap_diff(r[a], r[b]).round(2))
    for t, m in (("2021-22", r.cargo.between("2021-01", "2022-12")), ("Oct-Dec 2022", r.cargo.between("2022-10", "2022-12")), ("2026", r.cargo.between("2026-01", "2026-12")), ("outside 2021-22", ~r.cargo.between("2021-01", "2022-12")), ("outside 2021-22 and Jan-Jun 2023", ~r.cargo.between("2021-01", "2023-06"))):
        print("\n", t, m.sum()); print(card(r[m]))

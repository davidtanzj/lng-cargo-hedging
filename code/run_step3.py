import os
DATA = os.environ.get("LNG_DATA", os.path.join(os.path.dirname(os.path.abspath(__file__)), "../data")) + "/"
import pandas as pd
from lnghedge import timeline as T, hedges as H
D = DATA + "clean/"
P = pd.read_csv(D + "prices_by_delivery.csv", parse_dates=["date"])


def table(r, title):
    print(f"\n{title}: {len(r)} cargoes, lockable at start {r.locked.sum()}, Asia at deadline {(r.choice > 0).sum()}")
    print(pd.DataFrame({k: H.summary(r[k]) for k in ("none", "lock")}).T.round(2).to_string())


def get(h=3, route="asia_cape", **k):
    return H.score_cargoes(T.attach_prices(T.all_cargoes(h=h, route=route), P), **k)


if __name__ == "__main__":
    r = get(); r.to_csv(D + "step3_per_cargo.csv", index=False)
    table(r, "Main case")
    print("lock minus none, 90% range", H.bootstrap_diff(r.none, r.lock).round(2))
    L = r[r.locked]; table(L, "Lockable cargoes only")
    print(L.round(2).to_string())
    table(r[r.cargo.between("2021-01", "2022-12")], "2021-22")
    table(r[r.cargo.between("2022-10", "2022-12")], "Oct-Dec 2022")
    table(r[r.cargo.between("2026-01", "2026-12")], "2026")
    table(r[~r.cargo.between("2021-01", "2022-12")], "Outside 2021-22")
    table(get(route="asia_panama"), "Panama")
    for h in (1, 2, 6): table(get(h=h), f"{h} months")
    for c in (0.6, 2.0): table(get(ship=c), f"shipping {c}")
    table(get(fee=0.10), "fee 0.10 per leg")

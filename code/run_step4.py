import pandas as pd
from lnghedge import hedges as H, model as M
from run_step3 import P, D, get
N = ("none", "lock", "model")


def run(h=3, route="asia_cape", ship=H.SHIP, fee=H.FEE, scale=1.0, halflife=None, window=M.WINDOW, ahead=M.MONTHS_AHEAD):
    w = M.gap_history(P, 1 if route == "asia_cape" else 0, ahead)
    return H.add_model_once(get(h, route, ship=ship, fee=fee), scale * M.gap_vol(w, window, halflife), ship, fee)


def table(r, title):
    print(f"\n{title}: {len(r)} cargoes, vol missing {r.vol.isna().sum()}, mean delta {r.delta.mean():.2f}, Asia wins {(r.choice > 0).mean():.2f}")
    print(pd.DataFrame({k: H.summary(r[k]) for k in N}).T.round(2).to_string())


if __name__ == "__main__":
    r = run(); r.to_csv(D + "step4_per_cargo.csv", index=False)
    table(r, "Main case")
    for a, b in (("none", "model"), ("lock", "model")):
        print(f"{b} minus {a}: {(r[b] - r[a]).mean():.3f}, 90% range", H.bootstrap_diff(r[a], r[b]).round(3))
    print(f"value at start {r.value0.mean():.2f}, choice paid {r.choice.mean():.2f}")
    print(r.groupby(pd.cut(r.delta, [0, .1, .3, .5, 1])).agg(n=("delta", "size"), delta=("delta", "mean"), asia=("choice", lambda x: (x > 0).mean())).round(2))
    print(r.sort_values("model").iloc[[0, 1, 2, 3, 4, 5, -4, -3, -2, -1]].round(2).to_string())
    print(r[r.cargo.isin(["2021-12", "2022-01", "2026-03"])].round(3).T)
    table(r[r.cargo.between("2021-01", "2022-12")], "2021-22")
    table(r[r.cargo.between("2022-10", "2022-12")], "Oct-Dec 2022")
    table(r[r.cargo.between("2026-01", "2026-12")], "2026")
    table(r[~r.cargo.between("2021-01", "2022-12")], "Outside 2021-22")
    table(r[r.locked], "Lockable"); table(r[~r.locked], "Not lockable")
    table(run(route="asia_panama"), "Panama")
    for h in (1, 2, 6): table(run(h=h), f"{h} months")
    for c in (0.6, 2.0): table(run(ship=c), f"shipping {c}")
    for s in (0.5, 1.5): table(run(scale=s), f"vol x{s}")
    table(run(halflife=30), "fast vol"); table(run(ahead=2), "vol from contract 2 months ahead"); table(run(fee=.1), "fee 0.10")

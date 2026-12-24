"""Does the gap come back after it moves? Three-month moves against what weekly moves imply."""
import numpy as np, pandas as pd
from lnghedge import engine as E, timeline as T
from run_step3 import P
M = E.Market(P)


def pieces(h=3, route="asia_cape"):
    """Daily dollar changes over each cargo's hedge life, for the gap and for each market."""
    M_ = M; out = []
    for c in T.attach_prices(T.all_cargoes(h=h, route=route), P).itertuples():
        d = slice(M_.days.get_loc(pd.Timestamp(c.hedge_start)), M_.days.get_loc(pd.Timestamp(c.deadline)) + 1)
        j, t = M_.jkm[pd.Period(c.asia_month)].iloc[d], M_.ttf[pd.Period(c.europe_month)].iloc[d]
        x = pd.DataFrame({"j": j, "t": t}).dropna(); out.append((c.cargo, x))
    return out


def ratio(X, k):
    """Sum of squared whole-life moves over summed squared k-day moves. 1 = no tendency to come back."""
    whole = sum((x[-1] - x[0])**2 for x in X)
    small = sum(np.mean([np.sum(np.diff(np.r_[x[0], x[o:-1:k], x[-1]] if o else np.r_[x[0:-1:k], x[-1]])**2) for o in range(k)]) for x in X)
    return whole / small


def null(cargoes, k, n=4000, seed=3, series="gap"):
    """Same ratio when each day's moves have their signs flipped at random (shared across cargoes)."""
    rng = np.random.default_rng(seed); days = M.days; pos = {d: i for i, d in enumerate(days)}; out = []
    pre = [(x.j.values, x.t.values, [pos[d] for d in x.index[1:]]) for _, x in cargoes]
    for _ in range(n):
        f = rng.choice([-1., 1.], len(days)); X = []
        for j, t, ix in pre:
            g = f[ix]; J = np.r_[j[0], j[0]*np.cumprod(1+g*(j[1:]/j[:-1]-1))]; Y = np.r_[t[0], t[0]*np.cumprod(1+g*(t[1:]/t[:-1]-1))]
            X.append({"gap": J-Y, "jkm": J, "ttf": Y}[series])
        out.append(ratio(X, k))
    return np.array(out)


if __name__ == "__main__":
    for h in (3, 6):
        C = pieces(h)
        for nm, sel in (("all", lambda c: True), ("2021-10 to 2023-06", lambda c: "2021-10" <= c <= "2023-06"), ("other", lambda c: not "2021-10" <= c <= "2023-06")):
            CC = [(c, x) for c, x in C if sel(c)]
            for s in ("gap", "jkm", "ttf"):
                X = [{"gap": x.j.values - x.t.values, "jkm": x.j.values, "ttf": x.t.values}[s] for _, x in CC]
                r1, r5 = ratio(X, 1), ratio(X, 5); z = null(CC, 5, 1000, series=s)
                print(f"h={h} {nm} n={len(CC)} {s}: whole/daily {r1:.2f}, whole/weekly {r5:.2f}; fair median {np.median(z):.2f}, 90% {np.percentile(z,[5,95]).round(2)}, share of fair at or below real {np.mean(z<=r5):.3f}")

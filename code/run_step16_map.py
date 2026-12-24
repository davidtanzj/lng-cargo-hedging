"""Step 16: when is a weekly model hedge worth more than a lock? Simulated map plus the 94 real cargoes.
Gap model, weekly, next close. x = gap minus shipping on day one, y = size of the three-month swing the model expects."""
import numpy as np, pandas as pd
from scipy.stats import norm
from lnghedge import worlds as W
from run_step5 import go, D
LIFE = 63
def paths(undone, S=6000, seed=9):
    rng = np.random.default_rng(seed); e = rng.standard_normal((S // 2, LIFE)); e = np.r_[e, -e]; k = W.pull_speed(undone); X = np.zeros((S, LIFE + 1))
    for i in range(LIFE): X[:, i+1] = X[:, i] * (1 - k) + e[:, i]
    return X / np.sqrt(LIFE)          # 1 = swing the model expects over the hedge
def gain(m, sd, X, fee=.025, lag=1):
    """Weekly minus lock, all histories, for day-one distance m and expected swing sd ($)."""
    G = m + sd * X; lock = float(m > 0); total = 0
    shares = [norm.cdf(G[:, k] / (sd * np.sqrt((LIFE - k) / LIFE))) for k in range(LIFE)]
    for start in range(5):            # a fifth of the cargo on each weekly schedule
        a = pnl = np.zeros(len(X))
        for q in range(LIFE):
            k = q - lag
            if k == 0 or (k > 0 and k % 5 == start): x = shares[k]; pnl = pnl - 2 * fee * np.abs(x - a); a = x
            pnl = pnl - a * (G[:, q+1] - G[:, q])
        total = total + pnl - 2 * fee * np.abs(a)
    pnl = total / 5; lk = -lock * (G[:, -1] - G[:, lag]) - 4 * fee * lock
    return pnl - lk, np.maximum(G[:, -1], 0) - max(m, 0) + pnl, np.maximum(G[:, -1], 0) - max(m, 0) + lk
xs, ys = np.linspace(-9, 5, 57), np.geomspace(.25, 14, 40)
if __name__ == "__main__":
    Z = {}
    for u in (1, .5, .36):
        X = paths(u); Z[u] = np.array([[gain(x, y, X)[0].mean() for x in xs] for y in ys]); print(f"undone ratio {u}: smallest expected swing with a gain above 5 cents when the gap equals shipping:", ys[np.argmax(Z[u][:, np.argmin(abs(xs))] > .05)].round(2) if (Z[u][:, np.argmin(abs(xs))] > .05).any() else "never")
    r = go(lag=1); r["m"] = r.gap0 - 1.2; r["swing"] = r.vol * .5; r["d"] = r["two weekly"] - r["lock"]
    v = r.swing * norm.pdf(r.m / r.swing) + r.m * norm.cdf(r.m / r.swing) - r.m.clip(lower=0); r["tv"] = v; r["near"] = r.m.abs() < r.swing
    print(r.groupby([pd.cut(r.swing, [0, 1, 3, 30]), "near"], observed=True).d.agg(["size", "mean", "median", "min", "max", lambda x: (x > 0).mean()]).round(2))
    print(r.groupby(pd.cut(r.tv, [-1, .05, .25, 1, 9])).d.agg(["size", "mean", "median", lambda x: (x > 0).mean()]).round(2)); print(r[["m", "swing", "d", "tv"]].describe().round(2))
    x = pd.concat([pd.DataFrame(dict(undone=u, m=np.tile(xs, len(ys)), swing=np.repeat(ys, len(xs)), gain=Z[u].ravel())) for u in Z]); x.to_csv("../results/step16_map.csv", index=False, float_format="%.4f")
    r[["cargo", "m", "swing", "d", "tv"]].to_csv(D + "step16_dots.csv", index=False)
    u = pd.DataFrame({"z": np.repeat([-3, -2, -1, 0, 1, 2, 3], 1)}); print("gain in $ for a $3 expected swing by distance:", {float(z): round(gain(3 * z, 3, paths(.5))[0].mean(), 2) for z in u.z})

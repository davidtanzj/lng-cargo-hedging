"""Step 52: the swing at which Kirk beats rolling intrinsic in simulated markets, and the rule that follows on the real cargoes.
Same design as step 16, with the two hedges the rule chooses between. x = gap minus shipping on day one, y = three-month swing the model expects.
undone: 1 = fair market; 0.5 = three-month moves in the gap have half the variance that its weekly moves imply."""
import sys, numpy as np
from scipy.stats import norm
from lnghedge import worlds as W
LIFE, FEE, SHIP, RT = 63, .025, 1.2, .10
down = lambda x: np.sqrt((np.minimum(x, 0)**2).mean())


def shocks(undone, S=6000, seed=9):
    """Shared and gap shocks (unit yearly volatility), the gap's part pulled back towards its start."""
    rng = np.random.default_rng(seed); a, b = (np.r_[z, -z] for z in rng.standard_normal((2, S // 2, LIFE))); k = W.pull_speed(undone); X = np.zeros((len(b), LIFE + 1))
    for i in range(LIFE): X[:, i + 1] = X[:, i] * (1 - k) + b[:, i]
    return np.c_[np.zeros(len(a)), a.cumsum(1)] / np.sqrt(252), X / np.sqrt(252)


def results(x, y, Z, t0=10., rho=.8):
    """Extra result of Kirk, the gap model, rolling intrinsic, and no hedge on every history."""
    j0 = max(t0 + SHIP + x, .5); w = t0 / (t0 + SHIP)
    # equal yearly volatilities s, chosen so that the dollar swing of the gap over three months is y
    s = y / np.sqrt(.25 * (j0**2 + t0**2 - 2 * rho * j0 * t0)); A, B = Z; c, d = s * np.sqrt((1 + rho) / 2), s * np.sqrt((1 - rho) / 2); tm = np.arange(LIFE + 1) / 252
    J, T = (p * np.exp(c * A + q * d * B - s * s * tm / 2) for p, q in ((j0, 1), (t0, -1))); g = J - T - SHIP; v = s * np.sqrt(1 + w * w - 2 * rho * w); dJ, dT = np.diff(J), np.diff(T)
    left = np.sqrt((LIFE - np.arange(LIFE)) / 252); k = T + SHIP; q_ = lambda i: np.sqrt(s * s * (1 + (T[:, i] / k[:, i])**2 - 2 * rho * T[:, i] / k[:, i])) * left[i]
    K = [];  G = [norm.cdf(g[:, i] / (y * 2 * left[i])) for i in range(LIFE)]
    for i in range(LIFE): z = q_(i); a = np.log(np.maximum(J[:, i], 1e-6) / k[:, i]) / z + z / 2; K.append((norm.cdf(a), norm.cdf(a - z)))
    base = np.maximum(g[:, -1], 0) - max(x, 0); out = {"none": base}
    for n in ("kirk", "gap", "rolling"):
        tot = 0
        for s0 in range(5):
            u = v_ = pnl = np.zeros(len(J))
            for q in range(LIFE):
                i = q - 1
                if i == 0 or (i > 0 and i % 5 == s0):
                    if n == "rolling": p = r = np.where(g[:, i] > RT, 1., np.where(g[:, i] < -RT, 0., u))
                    else: p, r = K[i] if n == "kirk" else (G[i], G[i])
                    pnl = pnl - FEE * (abs(p - u) + abs(r - v_)); u, v_ = p, r
                pnl = pnl + v_ * dT[:, q] - u * dJ[:, q]
            tot = tot + pnl - FEE * (u + v_)
        out[n] = base + tot / 5
    return out


def cutoff(Z, x=0., a="kirk", b="rolling", ys=np.geomspace(.25, 14, 40), **k):
    """First swing on the grid whose average gain passes five cents."""
    ys = ys[ys <= .4 * k.get("t0", 10.)]; g = np.array([(lambda r: (r[a] - r[b]).mean())(results(x, y, Z, **k)) for y in ys]); on = np.flatnonzero(g > .05); return (ys[on[0]].round(2) if len(on) else "never"), g, ys


if __name__ == "__main__":
    for u in (1, .5, .36):
        Z = shocks(u); print(f"\nundone {u}")
        for lab, k in (("main", {}), ("Europe at $6", dict(t0=6.)), ("Europe at $30", dict(t0=30.)), ("correlation 0.95", dict(rho=.95))):
            c, g, ys = cutoff(Z, **k); print(f"  {lab}: gain above 5 cents from a swing of {c}; gain at swings", {float(y.round(2)): float(z.round(2)) for y, z in list(zip(ys, g))[::5]})
        c, g, ys = cutoff(Z, a="gap"); print("  gap model instead of Kirk:", c)
        for y in (.5, 1, 2, 3, 4): r = {m: results(m * y, y, Z) for m in (-3, -2, -1, -.5, 0, .5, 1, 2)}; print(f"  swing {y}: Kirk less rolling by distance in swings", {m: round(float((z["kirk"] - z["rolling"]).mean()), 2) for m, z in r.items()}, "| at zero: average, downside", {n: (round(float(v.mean()), 2), round(float(down(v)), 2)) for n, v in r[0].items()})

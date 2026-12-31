"""Step 46: weekly Bachelier against weekly Kirk. Does the downside gap rest on a few cargoes, is it luck, and is it the formula or the volatility?
Modes: main | luck BLOCK N"""
import sys, numpy as np, pandas as pd
from scipy.stats import norm
from lnghedge import engine as E
import run_step21_review as Q
from run_step24_waiting import M, P, cargo_list, signs, FEE, SHIP
fx = (P if "eurusd" in P else P.assign(eurusd=1.05)).drop_duplicates("date").set_index("date").eurusd.ffill()
NOW, KNOWN = (np.array([Q.ACER.get(d.to_period("M") - k, 0) * fx.asof(d) / Q.MMBTU_PER_MWH for d in M.days]) for k in (0, 1))
C = cargo_list()


def share(kind, V, i, j, e, yrs):
    g = j - e - SHIP
    if kind == "kirk":
        k = e + SHIP; w = e / k; v = np.sqrt(np.maximum(V.v_j[i]**2 + (w * V.v_t[i])**2 - 2 * V.rho[i] * V.v_j[i] * w * V.v_t[i], 1e-8) * yrs); a = np.log(np.maximum(j, 1e-6) / k) / v + v / 2; return norm.cdf(a), norm.cdf(a - v)
    s = V.v_gap[i] if kind == "bach" else V.v_rel[i] * e; x = norm.cdf(g / np.maximum(s * np.sqrt(yrs), 1e-9)); return x, x


def run(X, c, S, told=False):
    """Extra result on every history (rows of X) for each strategy in S = {name: (kind, market with the volatilities)}. told: LNG scenario with ACER's discount."""
    g, n, d, j, e, t = c; f = X[:, d[1:]]; o = np.ones((len(X), 1)); J, T = (np.c_[o * p[0], p[0] * np.cumprod(1 + f * (p[1:] / p[:-1] - 1), 1)] for p in (j, e))
    see = np.maximum(T - KNOWN[d], .5) if told else T; end = np.maximum(T[:, -1] - NOW[d[-1]], .5) if told else T[:, -1]; phys = np.maximum(J[:, -1] - end - SHIP, 0) - np.maximum(J[:, 0] - see[:, 0] - SHIP, 0)
    m = len(d) - 1; dJ, dT = np.diff(J), np.diff(T); left = np.array([max((M.days[d[-1]] - M.days[q]).days, 1) / 365 for q in d]); out = {}
    for nm, (kind, V) in S.items():
        U = [share(kind, V, d[q], J[:, q], see[:, q], left[q]) for q in range(m)]; r = phys.copy()
        for s0 in range(5):
            u = v = np.zeros(len(X))
            for q in range(m):
                k = q - 1
                if k == 0 or (k > 0 and k % 5 == s0): p, y = U[k]; r -= FEE * (abs(p - u) + abs(y - v)) / 5; u, v = p, y
                r += (v * dT[:, q] - u * dJ[:, q]) / 5
            r -= FEE * (u + v) / 5
        out[nm] = r
    return out


down = lambda x, ax=0: np.sqrt((np.minimum(x, 0)**2).mean(ax))


def ci(a, b, f, block, n=5000):
    m = len(a); r = np.random.default_rng(1); i = ((r.integers(0, m, (n, -(-m // block)))[:, :, None] + np.arange(block)) % m).reshape(n, -1)[:, :m]; z = f(a[i], 1) - f(b[i], 1); return f"{f(a) - f(b):+.2f} [{np.percentile(z, 5):+.2f}, {np.percentile(z, 95):+.2f}]"


GROUPS = {"outside crisis": ("calm", False, 6), "crisis": ("crisis", False, 6), "later 45, European LNG": ("LNG", False, 3), "central twelve, TTF": ("12", False, 3), "central twelve, LNG prices": ("12", True, 3)}
pick = lambda k: [c for c in C if (c[0] == "crisis" and "2022-04" <= c[1] <= "2023-03") if k == "12"] if k == "12" else [c for c in C if c[0] == k]
MAIN = {"Kirk": ("kirk", M), "Bachelier": ("bach", M)}

if __name__ == "__main__" and sys.argv[1] == "main":
    V63, V21 = (E.Market(P, halflife=h) for h in (63, 21)); S = {**MAIN, "Bachelier scaled": ("rel", M), "Kirk, half-life 63": ("kirk", V63), "Bachelier, half-life 63": ("bach", V63), "Kirk, half-life 21": ("kirk", V21), "Bachelier, half-life 21": ("bach", V21), "Bachelier scaled, half-life 63": ("rel", V63)}
    X = np.ones((1, len(M.days)))
    for lab, (k, told, b) in GROUPS.items():
        cs = pick(k); r = pd.DataFrame([{n: v[0] for n, v in run(X, c, S, told).items()} for c in cs], index=[c[1] for c in cs]); print(f"\n{lab} ({len(r)})")
        print(pd.DataFrame({n: dict(average=r[n].mean(), downside=down(r[n].values), spread=r[n].std(), worst=r[n].min(), losers=(r[n] < 0).sum()) for n in S}).T.round(2).to_string())
        K, B = r.Kirk, r.Bachelier; mean = lambda x, ax=0: x.mean(ax)
        def line(t, x): print(f"  {t} ({len(x)}): Bachelier - Kirk average {ci(x.Bachelier.values, x.Kirk.values, mean, b)}, downside {ci(x.Bachelier.values, x.Kirk.values, down, b)} | {down(x.Bachelier.values):.2f} against {down(x.Kirk.values):.2f} | Bachelier ahead on {(x.Bachelier > x.Kirk + 1e-9).sum()}")
        line("all", r); line("less three largest differences", r.drop((B - K).abs().nlargest(3).index)); line("less Bachelier's three worst", r.drop(B.nsmallest(3).index)); line("less each one's own three worst: Bachelier %.2f, Kirk %.2f; all" % (down(np.sort(B)[3:]), down(np.sort(K)[3:])), r)
        s = [x for x in r.index if "2023-03" <= x <= "2023-05"]
        if s and k != "12": line("less Mar-May 2023", r.drop(s))
        q = np.minimum(B, 0)**2; print("   share of Bachelier's squared downside from its worst cargoes", (q.nlargest(5) / max(q.sum(), 1e-12)).round(2).tolist())
        for n in ("Bachelier scaled", "Bachelier, half-life 63", "Bachelier, half-life 21"): print(f"   {n} - Bachelier: average {ci(r[n].values, B.values, mean, b)}, downside {ci(r[n].values, B.values, down, b)}; - Kirk: average {ci(r[n].values, K.values, mean, b)}, downside {ci(r[n].values, K.values, down, b)}")
elif __name__ == "__main__":
    blk, n = int(sys.argv[2]), int(sys.argv[3]); X = signs(np.random.default_rng(5), n + 1, len(M.days), blk)
    for lab, (k, told, b) in GROUPS.items():
        R = [run(X, c, MAIN, told) for c in pick(k)]; K, B = (np.array([x[z] for x in R]).T for z in MAIN); D = down(B, 1) - down(K, 1); A = (B - K).mean(1); Z = down(B, 1) / np.maximum(down(K, 1), 1e-9)
        print(f"block {blk} | {lab}: downside gap real {D[0]:+.2f}, random mean {D[1:].mean():+.2f}, 90% {np.percentile(D[1:], [5, 95]).round(2)}, above zero {np.mean(D[1:] > 0):.0%}, as high {np.mean(D[1:] >= D[0]):.1%}, ratio real {Z[0]:.1f}, as high {np.mean(Z[1:] >= Z[0]):.1%} | average gap real {A[0]:+.2f}, random mean {A[1:].mean():+.2f}, as low {np.mean(A[1:] <= A[0]):.0%}")

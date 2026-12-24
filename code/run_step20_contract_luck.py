"""Step 20: could the contract result be luck? Real gain against fair histories. Chosen after seeing step 19.
Fair history: every day's percentage moves in JKM and TTF have their signs flipped together at random, and every day's
change in the European LNG discount to TTF has its sign flipped separately. Destination chosen on the LNG price throughout."""
import numpy as np
from lnghedge import engine as E
from lnghedge.fair import _shares
from run_step3 import P
import run_step9_basis as B
SHIP, FEE = 1.2, .025


def simulate(M, C, n=10000, seed=5, lag=0):
    rng = np.random.default_rng(seed); F, G = (rng.choice([-1., 1.], (n, len(M.days))) for _ in range(2)); F[0] = G[0] = 1
    R = {(h, z): np.empty((n, len(C))) for h in ("lock", "weekly") for z in ("TTF", "LNG")}
    for c, (_, x) in enumerate(C):
        d = x.index.values; j, t, k = (x[q].values for q in "jtk"); f, g = F[:, d[1:]], G[:, d[1:]]; one = np.ones(n)
        J = np.c_[one * j[0], j[0] * np.cumprod(1 + f * (j[1:] / j[:-1] - 1), 1)]; T = np.c_[one * t[0], t[0] * np.cumprod(1 + f * (t[1:] / t[:-1] - 1), 1)]
        K = np.maximum(T + (k[0] - t[0]) + np.c_[0 * one, np.cumsum(g * np.diff(k - t), 1)], .2)
        base = np.maximum(J[:, -1] - K[:, -1] - SHIP, 0) - max(j[0] - k[0] - SHIP, 0); yrs = [max((M.days[d[-1]] - M.days[q]).days, 1) / 365 for q in d]
        for z, Z, s in (("TTF", T, SHIP + K - T), ("LNG", K, np.full_like(K, SHIP))):
            for h, kind, starts in (("lock", "lock", (0,)), ("weekly", "two", range(5))):
                memo, tot = {}, 0
                for s0 in starts:
                    a = b = np.zeros(n); pnl = np.zeros(n)
                    for q in range(len(d) - 1):
                        m = q - lag
                        if m == 0 or (m > 0 and h == "weekly" and m % 5 == s0):
                            if m not in memo: memo[m] = _shares(kind, M, d[m], J[:, m], Z[:, m], s[:, m], yrs[m])
                            u, v = memo[m]; pnl -= FEE * (abs(u - a) + abs(v - b)); a, b = u, v
                        pnl += -a * (J[:, q+1] - J[:, q]) + b * (Z[:, q+1] - Z[:, q])
                    tot = tot + pnl - FEE * (abs(a) + abs(b))
                R[h, z][:, c] = base + tot / len(starts)
    return R


def one(lag):
    M = E.Market(P); C = list(B.cargoes(M)); nm = np.array([n for n, _ in C]); R = simulate(M, C, lag=lag); r = B.run(M, lag=lag); o = [f"\nlag {lag}"]
    names = {("lock", "TTF"): "lock, allows for it, TTF", ("lock", "LNG"): "lock, allows for it, LNG future", ("weekly", "TTF"): "two weekly, allows for it, TTF", ("weekly", "LNG"): "two weekly, allows for it, LNG future"}
    o.append(f"engines agree: {all(np.allclose(R[k][0], r[v], atol=1e-6) for k, v in names.items())}")
    for g, m in (("all 45", nm > ""), ("without May 2023", nm != "2023-05"), ("2024 on", nm >= "2024-01")):
        for t, a, b in (("lock, LNG future - TTF", ("lock", "LNG"), ("lock", "TTF")), ("weekly, LNG future - TTF", ("weekly", "LNG"), ("weekly", "TTF")), ("lock with LNG future - weekly with TTF", ("lock", "LNG"), ("weekly", "TTF")), ("weekly - lock, both LNG future", ("weekly", "LNG"), ("lock", "LNG"))):
            z = (R[a] - R[b])[:, m].mean(1); s = R[a][:, m].std(1, ddof=1) / R[b][:, m].std(1, ddof=1); d = (R[a] - R[b])[0, m]
            o.append(f"  {g} | {t}: real {z[0]:+.3f}, fair mean {z[1:].mean():+.3f}, fair at least as high {np.mean(z[1:] >= z[0]):.3f}, as low {np.mean(z[1:] <= z[0]):.3f} | spread {R[a][0, m].std(ddof=1):.2f} against {R[b][0, m].std(ddof=1):.2f}, ratio {s[0]:.2f}, fair median {np.median(s[1:]):.2f}, fair at least as low {np.mean(s[1:] <= s[0]):.3f} | better on {(d > 1e-9).sum()} of {m.sum()}")
    return "\n".join(o)


if __name__ == "__main__":
    from multiprocessing import Pool
    with Pool(2) as p: print("\n".join(p.map(one, (0, 1))))

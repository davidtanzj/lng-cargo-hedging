"""Step 24: what did keeping the destination open earn?

Decision on day one, three months before the deadline.
  Commit: pick the better region now and sell that price forward.
  Wait:   sell Europe forward, keep the right to switch to Asia, and hedge that right with futures.
Extra result of waiting, per MMBtu:  N = P + F - C
  P = max(G at deadline, 0) - max(G on day one, 0), with G = Asia - Europe - shipping
  F = futures result of the hedge of the right,  C = fees.
Main strategy: two-market model, a fifth of the cargo on each weekly schedule, next close, $1.20 shipping, $0.025 a leg.
Crisis = any cargo whose hedge ran on a day from September 2021 to March 2023 (22 cargoes). Chosen after the main results."""
import numpy as np, pandas as pd
from scipy.stats import norm
from lnghedge import engine as E, timeline as T, fair as F
from run_step3 import P, D
from lnghedge.waiting import cash_both_ways
import run_step9_basis as B

SHIP, FEE = 1.2, .025
M = E.Market(P)


def cargo_list():
    """(group, cargo, day rows, Asia, Europe price earned, TTF)"""
    o = []
    for c in T.attach_prices(T.all_cargoes(), P).itertuples():
        d = np.arange(M.days.get_loc(pd.Timestamp(c.hedge_start)), M.days.get_loc(pd.Timestamp(c.deadline)) + 1)
        j, t = M.jkm[pd.Period(c.asia_month)].values[d], M.ttf[pd.Period(c.europe_month)].values[d]; ok = ~np.isnan(j + t); d, j, t = d[ok], j[ok], t[ok]
        cri = M.days[d[-1]] >= pd.Timestamp("2021-09-01") and M.days[d[0]] <= pd.Timestamp("2023-03-31")
        o.append(("crisis" if cri else "calm", c.cargo, d, j, t, t))
    return o + [("LNG", n, x.index.values, x.j.values, x.k.values, x.t.values) for n, x in B.cargoes(M)]


def model_value(i, j, e, yrs, ship=SHIP, scale=1.):
    """Two-market value on day one of the right to switch, less the profit that could be fixed now."""
    k = e + ship; w = e / k; v = scale * np.sqrt(max(M.v_j[i]**2 + (w * M.v_t[i])**2 - 2 * M.rho[i] * w * M.v_j[i] * M.v_t[i], 1e-10)) * np.sqrt(yrs)
    a = np.log(j / k) / v + v / 2; return j * norm.cdf(a) - k * norm.cdf(a - v) - max(j - k, 0)


def boot(x, block=6, n=5000, seed=1):
    x = np.asarray(x, float); m = len(x); rng = np.random.default_rng(seed)
    i = ((rng.integers(0, m, (n, -(-m // block)))[:, :, None] + np.arange(block)) % m).reshape(n, -1)[:, :m]; return np.percentile(x[i].mean(1), [5, 95])


def table():
    rows = []
    for g, n, d, j, e, t in cargo_list():
        y = max((M.days[d[-1]] - M.days[d[0]]).days, 1) / 365; p = max(j[-1] - e[-1] - SHIP, 0) - max(j[0] - e[0] - SHIP, 0)
        h = lambda f, fee, lag, r=E.rule_two: E.run_hedge(M, d, j, e, r, f, SHIP, fee, lag=lag)
        f0, _, _ = h("weekly", 0, 1); f1, tr, low = h("weekly", FEE, 1); w, c = cash_both_ways(M, d, j, e, E.rule_two, "weekly"); a0, b0 = E.rule_two(M, d[0], j[0], e[0], SHIP, y)
        o = dict(group=g, cargo=n, W=model_value(d[0], j[0], e[0], y), P=p, F=f0, C=f0 - f1, N=p + f1, cash=w - c, held=h("once", 0, 1)[0], daily=p + h("daily", 0, 0)[0], weekly=p + h("weekly", 0, 0)[0], late=p + f0, low=low, asia0=a0, europe0=b0, dj=j[-1] - j[0], de=e[-1] - e[0], asia=j[-1] - e[-1] > SHIP, wasasia=j[0] - e[0] > SHIP)
        if g == "LNG": o["N TTF"] = p + E.run_hedge(M, d, j, t, E.rule_two, "weekly", SHIP + e - t, FEE, lag=1)[0]
        rows.append(o)
    return pd.DataFrame(rows)


def signs(rng, n, days, block):
    """Random signs held for `block` days at a time, starting at a random day. Row 0 is the real history."""
    x = rng.choice([-1., 1.], (n, days // block + 2)).repeat(block, 1); s = rng.integers(0, block, n); x = x[np.arange(n)[:, None], np.arange(days) + s[:, None]]; x[0] = 1; return x


def fair_waiting(n=10000, block=1):
    """Sign-flip histories: P, N, and the daily-to-weekly step, by group. block > 1 flips that many days together, so shorter reversals survive."""
    tl = T.attach_prices(T.all_cargoes(), P); kinds = {"none": ("none", "once"), "two weekly": ("two", "weekly")}
    rng = np.random.default_rng(5); X, G = (signs(rng, n, len(M.days), block) for _ in range(2)); C = list(B.cargoes(M))
    a1 = F.simulate(M, tl, n, lag=1, kinds=kinds, flips=X); a0 = F.simulate(M, tl, n, lag=0, fee=0, kinds={"d": ("two", "daily"), "w": ("two", "weekly")}, flips=X); o = {k: np.zeros((n, len(C))) for k in ("P", "N", "d", "w")}
    for c, (_, x) in enumerate(C):
        d = x.index.values; j, t, k = (x[q].values for q in "jtk"); f, g = X[:, d[1:]], G[:, d[1:]]; one = np.ones((n, 1))
        J = np.c_[one * j[0], j[0] * np.cumprod(1 + f * (j[1:] / j[:-1] - 1), 1)]; Z = np.c_[one * t[0], t[0] * np.cumprod(1 + f * (t[1:] / t[:-1] - 1), 1)]
        Z = np.maximum(Z + (k[0] - t[0]) + np.c_[0 * one, np.cumsum(g * np.diff(k - t), 1)], .2); m = len(d) - 1; dJ, dZ = np.diff(J), np.diff(Z)
        S = [F._shares("two", M, d[q], J[:, q], Z[:, q], SHIP, max((M.days[d[-1]] - M.days[d[q]]).days, 1) / 365) for q in range(m)]; u, v = (np.array([s[z] for s in S]).T for z in (0, 1))
        p = np.maximum(J[:, -1] - Z[:, -1] - SHIP, 0) - max(j[0] - k[0] - SHIP, 0); o["P"][:, c] = p; o["d"][:, c] = p + (-u * dJ + v * dZ).sum(1)
        for s0 in range(5):
            at = np.array([max([0] + [r for r in range(1, q + 1) if r % 5 == s0]) for q in range(m)]); o["w"][:, c] += (p + (-u[:, at] * dJ + v[:, at] * dZ).sum(1)) / 5
            ul, vl = (np.c_[0 * one, z[:, at[:-1]]] for z in (u, v)); fee = FEE * sum(np.abs(np.diff(np.c_[0 * one, z, 0 * one])).sum(1) for z in (ul, vl)); o["N"][:, c] += (p + (-ul * dJ + vl * dZ).sum(1) - fee) / 5
    return dict(P=a1["none"], N=a1["two weekly"], d=a0["d"], w=a0["w"]), o


if __name__ == "__main__":
    R = table(); R.to_csv(D + "step24_waiting.csv", index=False); print("cash built both ways equals N, largest difference: %.1e" % (R.cash - R.N).abs().max())
    G = {"all 94": R.group != "LNG", "calm": R.group == "calm", "crisis": R.group == "crisis", "LNG 45": R.group == "LNG", "LNG without May 2023": (R.group == "LNG") & (R.cargo != "2023-05"), "LNG 2023-24": (R.group == "LNG") & (R.cargo < "2025-01"), "LNG from 2025": (R.group == "LNG") & (R.cargo >= "2025-01")}
    print("crisis cargoes", R[G["crisis"]].cargo.min(), "to", R[G["crisis"]].cargo.max())
    for k, m in G.items():
        z = R[m]; b = 3 if "LNG" in k else 6
        print(f"\n{k} ({m.sum()})\n  W {z.W.mean():.3f} | P {z.P.mean():+.3f} F {z.F.mean():+.3f} C {z.C.mean():.3f} N {z.N.mean():+.3f} range {boot(z.N, b).round(2)} P range {boot(z.P, b).round(2)} | median N {z.N.median():+.3f}, above zero {(z.N > 0).mean():.0%}, best {z.N.max():.2f}, worst {z.N.min():.2f}, five best cargoes give {z.N.nlargest(5).sum() / z.N.sum():.0%} of the total")
        print(f"  steps: W {z.W.mean():.2f}, daily same close {(z.daily - z.W).mean():+.2f}, weekly {(z.weekly - z.daily).mean():+.2f}, a day late {(z.late - z.weekly).mean():+.2f}, fees {-z.C.mean():+.2f}, N {z.N.mean():+.2f}")
        print(f"  tied to the option: corr(P, F) {z.P.corr(z.F):.2f} | spread P {z.P.std():.2f} F {z.F.std():.2f} N {z.N.std():.2f} | downside P {np.sqrt((z.P.clip(upper=0)**2).mean()):.2f} N {np.sqrt((z.N.clip(upper=0)**2).mean()):.2f} | F = day-one position {z.held.mean():+.2f} + later changes {(z.F - z.held).mean():+.2f} (corr with P {z.P.corr(z.held):.2f}, {z.P.corr(z.F - z.held):.2f}) | prices Asia {z.dj.mean():+.2f} Europe {z.de.mean():+.2f} | day-one shares {z.asia0.mean():.2f} {z.europe0.mean():.2f} | switched region {(z.asia != z.wasasia).sum()}, to Asia {(z.asia & ~z.wasasia).sum()} | cash {z.low.min():.2f}")
        if "LNG" in k: print(f"  hedged with TTF: N {z['N TTF'].mean():+.3f}, range {boot(z['N TTF'], 3).round(2)}, spread {z['N TTF'].std():.2f}")
    z = R[G["crisis"]]; print("\ncrisis cargoes\n", z[["cargo", "W", "P", "F", "held", "N"]].round(2).to_string()); q = R[G["crisis"] & R.cargo.between("2022-04", "2023-03")]; print("the twelve:", q[["W", "P", "F", "held", "N"]].mean().round(2).to_dict())
    A, L = fair_waiting(); g = R[R.group != "LNG"].group.values; print("\nfair engine matches:", np.allclose(A["N"][0], R[R.group != "LNG"].N, atol=1e-3), np.allclose(L["N"][0], R[R.group == "LNG"].N), np.allclose(L["d"][0], R[R.group == "LNG"].daily), np.allclose(L["w"][0], R[R.group == "LNG"].weekly))
    S = {}
    for k, o, m in (("all 94", A, g > ""), ("calm", A, g == "calm"), ("crisis", A, g == "crisis"), ("LNG", L, np.full(45, True)), ("LNG without May 2023", L, R[R.group == "LNG"].cargo.values != "2023-05"), ("LNG from 2025", L, R[R.group == "LNG"].cargo.values >= "2025-01")):
        x = {q: v[:, m].mean(1) for q, v in o.items()}; x["step"] = x["w"] - x["d"]; S[k] = x
        print(k, {q: f"real {v[0]:+.2f}, fair median {np.median(v[1:]):+.2f} [{np.percentile(v[1:], 5):+.2f}, {np.percentile(v[1:], 95):+.2f}], fair at or below {np.mean(v[1:] <= v[0]):.3f}" for q, v in x.items() if q in ("P", "N", "step")})
    for b in (5, 10, 21, 42):
        A, L = fair_waiting(4000, b); print(f"flipping {b} days together:", {k: f"fair median N {np.median(x[1:]):+.2f} [{np.percentile(x[1:], 5):+.2f}, {np.percentile(x[1:], 95):+.2f}], at or below real {np.mean(x[1:] <= x[0]):.3f}" for k, x in (("calm", A["N"][:, g == "calm"].mean(1)), ("crisis", A["N"][:, g == "crisis"].mean(1)), ("LNG", L["N"].mean(1)))})
    np.savez_compressed(D + "step24_fair.npz", **{f"{k.replace(' ', '_')}_{q}": S[k][q] for k in S for q in ("P", "N")})

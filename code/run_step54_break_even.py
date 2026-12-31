"""Step 54: how often would a crisis like 2021-23 have to come for Kirk to pay for itself against rolling intrinsic?
Share p of cargoes in a crisis that makes the average lead zero: p x crisis lead = (1 - p) x ordinary cost. Average profit only."""
import numpy as np, pandas as pd
from run_step50_final_focus import cargo, C, down
MM = 3.66; rng = np.random.default_rng(54)
share = lambda cost, gain: np.where(cost <= 0, 0., np.where(gain <= 0, 1., cost / (cost + np.where(gain <= 0, 1, gain))))
def draw(x, b, n=20000): m = len(x); i = (rng.integers(0, m, (n, -(-m // b)))[:, :, None] + np.arange(b)) % m; return x[i.reshape(n, -1)[:, :m]].mean(1)
def out(lab, o, g, bo=6, bg=6):
    c, k = -draw(o, bo), draw(g, bg); s = share(c, k); q = np.percentile(s, [5, 50, 95]); p = float(share(-o.mean(), g.mean()))
    print(f"{lab}: cost ${-o.mean() * MM:.2f}m {np.round(np.percentile(c, [5, 95]) * MM, 2)}, gain ${g.mean() * MM:.2f}m {np.round(np.percentile(k, [5, 95]) * MM, 2)}; break-even {p:.1%} (1 in {1 / p if p > 0 else np.inf:.0f}), range {q[0]:.1%} to {q[2]:.1%}; no cost in {np.mean(c <= 0):.0%} of samples, no gain in {np.mean(k <= 0):.1%}")

if __name__ == "__main__":
    r = pd.DataFrame([cargo(c) for c in C]); r["D"] = r["Kirk"] - r["Rolling intrinsic"]; T = r[r.group != "LNG"].sort_values("cargo"); L = r[r.group == "LNG"].sort_values("cargo")
    o, k = T[T.group == "calm"].D.values, T[T.group == "crisis"].D.values
    out("TTF, main", o, k)
    for n in (1, 3, 5): out(f"  without the best {n} crisis cargoes", o, np.array([x for x in k if x < np.sort(k)[-n]]))
    w = (T.cargo >= "2022-04") & (T.cargo <= "2023-03"); h = T.cargo >= "2026-04"
    out("  crisis = the 12 cargoes of 2022", o, T[w].D.values, bg=3); out("  crisis = the other ten crisis cargoes", o, T[(T.group == "crisis") & ~w].D.values, bg=3)
    out("  ordinary months without 2026", T[(T.group == "calm") & ~h].D.values, k); print("  2026 lead $m", round(T[h].D.mean() * MM, 2))
    print("  ordinary cost, median $m", round(-np.median(o) * MM, 3))
    lo = L[~L.cargo.astype(str).isin(set(T[T.group == "crisis"].cargo.astype(str)))].D.values
    for ship in (1.2, 3.62):
        for told in (0, 1):
            z = pd.DataFrame([cargo(c, ship, True, told) for c in C if c[0] == "crisis" and "2022-04" <= c[1] <= "2023-03"]); g = (z["Kirk"] - z["Rolling intrinsic"]).values
            out(f"LNG crisis gain, shipping {ship}, told {told}, ordinary cost at TTF", o, g, bg=3); out("    ordinary cost at LNG futures (42)", lo, g, 3, 3)
    print("the months one crisis pays for", round(k.sum() / -o.mean()), "| pooled downside at crisis share p, Kirk / rolling")
    for p in (0, .04, .1, .2, .23): print(f"  {p:.0%}", {n: round(float(np.sqrt((1 - p) * down(T[T.group == 'calm'][n].values) ** 2 + p * down(T[T.group == 'crisis'][n].values) ** 2)) * MM, 2) for n in ("Kirk", "Rolling intrinsic")})

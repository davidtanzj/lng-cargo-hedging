"""Step 46b: where the crisis difference between Kirk and Bachelier came from. Before fees.
Futures = -(average share) x move in the gap - (Asia share - Europe share) x move in the average price level. Bachelier's legs are always equal."""
import numpy as np, pandas as pd
from lnghedge import engine as E
from run_step24_waiting import M, cargo_list, SHIP
from run_step46_which_formula import down, ci
eq = lambda *a: (lambda z: (np.mean(z),) * 2)(E.rule_two(*a))
rows = []
for g, n, d, j, e, t in cargo_list():
    a, b = (np.array([q[1:3] for q in E.run_hedge(M, d, j, e, r, "weekly", SHIP, .025, lag=1, trace=True)[3]]) for r in (E.rule_two, E.rule_gap)); dj, de = np.diff(j), np.diff(e); dg, lv = dj - de, (dj + de) / 2
    p = max(j[-1] - e[-1] - SHIP, 0) - max(j[0] - e[0] - SHIP, 0); nn = lambda r: p + E.run_hedge(M, d, j, e, r, "weekly", SHIP, .025, lag=1)[0]
    rows.append(dict(group=g, cargo=n, kirk=nn(E.rule_two), bach=nn(E.rule_gap), kirk_equal=nn(eq), kshare=a.mean(), bshare=b.mean(), lean=(a[:, 0] - a[:, 1]).mean(), gap_part=-((a.mean(1) - b.mean(1)) * dg).sum(), level_part=-((a[:, 0] - a[:, 1]) * lv).sum(), fell=lv.sum() < 0, dgap_up=dg.sum() > 0, dollar_vs=M.v_gap[d[0]] / np.sqrt((M.v_j[d[0]] * j[0])**2 + (M.v_t[d[0]] * e[0])**2 - 2 * M.rho[d[0]] * M.v_j[d[0]] * j[0] * M.v_t[d[0]] * e[0])))
Q = pd.DataFrame(rows); mean = lambda x, ax=0: x.mean(ax)
for g, b in (("calm", 6), ("crisis", 6), ("LNG", 3)):
    z = Q[Q.group == g]; print(f"\n{g}: average Kirk {z.kirk.mean():.2f}, equal-leg Kirk {z.kirk_equal.mean():.2f}, Bachelier {z.bach.mean():.2f}; downside {down(z.kirk.values):.2f} {down(z.kirk_equal.values):.2f} {down(z.bach.values):.2f}; shares {z.kshare.mean():.2f} {z.bshare.mean():.2f}, Kirk's extra Asia leg {z.lean.mean():.2f}; Bachelier's day-one swing over Kirk's: median {z.dollar_vs.median():.2f}")
    print("  equal-leg Kirk - Bachelier downside", ci(z.kirk_equal.values, z.bach.values, down, b), "| Kirk - equal-leg Kirk downside", ci(z.kirk.values, z.kirk_equal.values, down, b))
z = Q[Q.cargo.isin(["2023-02", "2023-03", "2023-04"]) & (Q.group == "crisis")]; print(f"\nBachelier's three costly crisis cargoes together: Kirk less Bachelier {(z.kirk - z.bach).mean():.2f}, from unequal legs {z.level_part.mean():.2f}, from the size of the position {z.gap_part.mean():.2f}")

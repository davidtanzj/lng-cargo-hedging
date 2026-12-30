"""Step 41c: the $1 rule against always rolling intrinsic and always Kirk, on every group."""
from run_step38_rolling_intrinsic import *
r = table(); v = [(M.v_gap[d[0]] * .5, j[0] - e[0] - SHIP) for g, n, d, j, e, t in cargo_list()]
r["on"] = [s >= 1 and abs(g) < s for s, g in v]; r["rule"] = np.where(r.on, r.Kirk, r["rolling"])
for g, b in (("calm", 6), ("crisis", 6), ("LNG", 3)):
    z = r[r.group == g]; l = z.Kirk - z["rolling"]; print(g, "picks", z.on.sum(), z[["rolling", "Kirk", "rule"]].mean().round(3).to_dict(), "| rule-rolling", ci(z, "rule", "rolling", mean, b), "| rule-Kirk", ci(z, "rule", "Kirk", mean, b), "| lead on/off", l[z.on].mean().round(3), l[~z.on].mean().round(3), "| downside", {k: round(down(z[k].values), 2) for k in ("rolling", "Kirk", "rule")})

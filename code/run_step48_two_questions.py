"""Step 48: profit and downside side by side, on the same cargoes. Downside of every hedge against no hedge and against rolling intrinsic, how often each one lost, and the $1 rule's downside."""
from run_step38_rolling_intrinsic import *

if __name__ == "__main__":
    r = table(); v = [(M.v_gap[d[0]] * .5, j[0] - e[0] - SHIP) for g, n, d, j, e, t in cargo_list()]
    r["rule"] = np.where([s >= 1 and abs(g) < s for s, g in v], r.Kirk, r["rolling"]); H = ("none", "rolling", "Bachelier", "Kirk", "rule")
    for g, (z, b) in samples(r).items():
        if g not in ("outside crisis", "crisis", "all 94", "later 45", "later less May 2023"): continue
        print(f"\n{g} ({len(z)})")
        for h in H:
            x = z[h].values; print(f"  {h:10s} average {x.mean():+.3f} (${x.mean() * 3.66:+.2f}m)  downside {down(x):.3f} (${down(x) * 3.66:.2f}m)  losing cargoes {(x < -1e-9).sum()}  worst {x.min():+.2f}" + ("" if h == "none" else f"  downside less no hedge {ci(z, h, 'none', down, b)}") + ("" if h in ("none", "rolling") else f"  less rolling {ci(z, h, 'rolling', down, b)}"))
    c = r[r.group == "crisis"]; q = c["rolling_fee"] < 1e-9
    for n, z in (("rolling never traded", c[q]), ("rolling traded", c[~q])): print(n, len(z), {h: (round(float(z[h].mean()), 2), round(float(down(z[h].values)), 2), int((z[h] < -1e-9).sum())) for h in H[:4]})

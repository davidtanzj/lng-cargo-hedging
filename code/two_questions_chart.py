"""Step 50: average result against downside for the five hedges in the final comparison. Averages only, no prices."""
import sys, numpy as np, pandas as pd, matplotlib.pyplot as plt
from matplotlib.transforms import Bbox
from looks import use, BOLD
from run_step50_final_focus import cargo, C, down
out = sys.argv[1]; r = pd.DataFrame([cargo(c) for c in C]); c = use("page"); plt.rcParams["font.size"] = 11.5
K = [("No hedge", "No hedge", "#FFFFFF"), ("Rolling intrinsic", "Rolling\nintrinsic", "#9AA39E"), ("Bachelier", "Bachelier", c["simple"]), ("Kirk", "Kirk", c["smart"]), ("Pull-back", "Pull-back", c["europe"])]
R, L_, T, B = (9, 0, "left", "center"), (-9, 0, "right", "center"), (0, 9, "center", "bottom"), (0, -9, "center", "top")
P = [("crisis", "Crisis\n22 cargoes", (0, .8), (-.1, 1.25), [0, .4, .8], [0, .5, 1], {"No hedge": R, "Rolling intrinsic": (9, 3, "left", "bottom"), "Bachelier": T, "Kirk": R, "Pull-back": R}),
     ("calm", "All other months\n72 cargoes", (0, .2), (0, .16), [0, .1, .2], [0, .05, .1, .15], {"No hedge": T, "Rolling intrinsic": T, "Bachelier": B, "Kirk": (-2, 9, "center", "bottom"), "Pull-back": R}),
     ("LNG", "45 of the same cargoes\nat LNG prices", (0, .8), (-.12, .06), [0, .4, .8], [-.1, -.05, 0, .05], {"No hedge": T, "Rolling intrinsic": (-8, 9, "left", "bottom"), "Bachelier": T, "Kirk": R, "Pull-back": (-9, -3, "right", "center")})]
f, ax = plt.subplots(1, 3, figsize=(9.6, 3.6)); f.subplots_adjust(wspace=.36); p = ax[2].get_position(); ax[2].set_position([p.x0 + .035, p.y0, p.width, p.height])
for a, (g, t, xl, yl, xt, yt, L) in zip(ax, P):
    z = r[r.group == g]
    if yl[0] < 0: a.axhline(0, color=c["grid"], lw=.9, zorder=0)
    for n, l, col in K:
        x, y = down(z[n].values), z[n].mean(); dx, dy, ha, va = L[n]; print(g, n, round(y, 2), round(x, 2))
        a.scatter(x, y, s=75, color=col, edgecolor=c["mute"] if n == "No hedge" else col, lw=1.3, zorder=3, clip_on=False)
        a.annotate(l, (x, y), (dx, dy), textcoords="offset points", ha=ha, va=va, color=c["ink"], fontsize=11, linespacing=1)
    a.set_xlim(*xl); a.set_ylim(*yl); fm = lambda v: f"{v:.2f}".rstrip("0").rstrip(".").replace("-", "\u2212"); a.set_xticks(xt, [fm(v) for v in xt]); a.set_yticks(yt, [fm(v) for v in yt]); a.tick_params(length=0); a.set_title(t, fontsize=12.5, pad=10, **BOLD); a.set_xlabel("Downside, smaller is better", labelpad=8)
ax[0].set_ylabel("Average result")
f.canvas.draw(); w = f.get_size_inches()[0]; x0, x1 = ax[0].get_position().x0, ax[2].get_position().x1; q = (ax[1].get_position().x1 + ax[2].get_position().x0) / 2 - .02
f.add_artist(plt.Line2D([q, q], [0, 1.02], color=c["mute"], lw=.9, ls=(0, (4, 3)))); f.text((x0 + x1) / 2, 1.1, "Average result and downside of each hedge", ha="center", fontsize=17.5, **BOLD); f.canvas.draw(); b = f.get_tightbbox(); m = (x0 + x1) / 2 * w; h = max(m - b.x0, b.x1 - m) + .03
f.savefig(out, bbox_inches=Bbox([[m - h, b.y0 - .03], [m + h, b.y1 + .03]]), metadata={"CreationDate": None})

"""Step 50: running total of the four weekly hedges against committing on day one, Europe at TTF."""
import sys, pandas as pd, matplotlib.pyplot as plt
from matplotlib.transforms import Bbox
from looks import use, BOLD
from run_step50_final_focus import cargo, C
r = pd.DataFrame([cargo(c) for c in C]); r = r[r.group != "LNG"].sort_values("cargo"); x = pd.PeriodIndex(r.cargo.astype(str), freq="M"); x = x.year + (x.month - 1) / 12
c = use("page"); plt.rcParams["font.size"] = 12.5; f, a = plt.subplots(figsize=(8.6, 4.6), dpi=400)
cr = x[r.group.values == "crisis"]; a.axvspan(cr.min(), cr.max(), color="#EEF1EC", lw=0, zorder=0); a.text((cr.min() + cr.max()) / 2, 104, "Gas crisis", ha="center", color=c["mute"])
for n, col, dy in (("Kirk", c["smart"], 2), ("Bachelier", c["simple"], -2), ("Pull-back", c["europe"], 2), ("Rolling intrinsic", "#87918B", -2)):
    y = r[n].cumsum().values * 3.66; a.plot(x, y, color=col, lw=1.7, rasterized=True); a.text(x[-1] + .12, y[-1] + dy, f"{n}\n${y[-1]:.0f}m", color=col, va="center", **BOLD); print(n, y[-1].round(1), {g: (z[n].sum() * 3.66).round(1) for g, z in r.groupby("group")})
a.axhline(0, color=c["ink"], lw=.7); a.set_xlim(2019.15, 2027.15); a.set_ylim(-8, 112); a.set_yticks([0, 25, 50, 75, 100]); a.set_ylabel("$ million, Europe priced at TTF"); a.set_xlabel("Delivery month"); a.set_xticks(range(2020, 2028)); a.set_xlim(2019.15, 2027.15); a.tick_params(length=0)
a.set_title("Running total of each hedge over 94 cargoes", fontsize=16, pad=14, **BOLD)
f.canvas.draw(); b = f.get_tightbbox(); p = a.get_position(); w = f.get_size_inches()[0]; m = (p.x0 + p.x1) / 2 * w; h = max(m - b.x0, b.x1 - m) + .03
f.savefig(sys.argv[1], bbox_inches=Bbox([[m - h, b.y0 - .03], [m + h, b.y1 + .03]]), metadata={"CreationDate": None}, dpi=400)

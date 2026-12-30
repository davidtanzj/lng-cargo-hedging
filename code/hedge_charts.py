"""Three charts for the comparison of hedges: average result, running total, and the cover. No prices are drawn."""
import numpy as np, matplotlib.pyplot as plt, pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Rectangle
from lnghedge import engine as E
from run_step24_waiting import M, cargo_list, SHIP

# average result of each rule
import matplotlib.pyplot as plt, numpy as np
from matplotlib.transforms import Bbox
from looks import use, BOLD
from run_step38_rolling_intrinsic import table, samples, ci, mean, down
MM = 3.66
r = table(); S = samples(r); G = [("outside crisis", "Outside the crisis\n72 cargoes, TTF"), ("crisis", "Crisis\n22 cargoes, TTF"), ("later 45", "Later cargoes\n45, European LNG")]
c = use("page"); plt.rcParams["font.size"] = 11.5; f, a = plt.subplots(figsize=(8.8, 4.1)); K = [("rolling", "Rolling intrinsic", "#B9C0BC"), ("Bachelier", "Bachelier", c["simple"]), ("Kirk", "Kirk", c["smart"])]
for i, (g, _) in enumerate(G):
    z = S[g][0]
    for k, (n, l, col) in enumerate(K):
        v = round(z[n].mean(), 2) + 0.; x = i + (k - 1) * .27; a.bar(x, v, width=.24, color=col, label=l if i == 0 else None)
        a.text(x, v + .02 if v >= 0 else v - .02, f"{v:.2f}".replace("-", "\u2212"), ha="center", va="bottom" if v >= 0 else "top", fontsize=11, **BOLD)
    print(g, {n: (round(z[n].mean(), 3), round(z[n].mean() * MM, 2), round(down(z[n].values) * MM, 2)) for n, *_ in K}, "Kirk-Bach avg", ci(z, "Kirk", "Bachelier", mean, S[g][1]), "down", ci(z, "Kirk", "Bachelier", down, S[g][1]))
a.axhline(0, color=c["ink"], lw=.8); a.set_xticks(range(3), [t for _, t in G], color=c["ink"]); a.set_yticks([]); a.spines["left"].set_visible(False); a.spines["bottom"].set_visible(False); a.tick_params(length=0, pad=10); a.set_ylim(-.14, 1.14); a.legend(frameon=False, loc="upper left", fontsize=11.5)
f.canvas.draw(); w, H = f.get_size_inches(); b = f.get_tightbbox(); p = a.get_position(); m = (p.x0 + p.x1) / 2 * w; h = max(m - b.x0, b.x1 - m) + .03
t = f.text(m / w, (b.y1 + .1) / H, "Average result of each hedging rule", ha="center", va="bottom", fontsize=13 * 2 * h / 6.5, **BOLD); f.canvas.draw(); e = t.get_window_extent().transformed(f.dpi_scale_trans.inverted())
f.savefig("../report/figs/rolling.pdf", bbox_inches=Bbox([[m - h, b.y0 - .03], [m + h, e.y1 + .03]]), metadata={"CreationDate": None})

# running totals
import numpy as np, matplotlib.pyplot as plt, pandas as pd
from looks import use, BOLD
from run_step38_rolling_intrinsic import table
r = table(); r = r[r.group != "LNG"].sort_values("cargo"); x = pd.PeriodIndex(r.cargo.astype(str), freq="M"); x = x.year + (x.month - 1) / 12
c = use("page"); plt.rcParams["font.size"] = 12.5; f, a = plt.subplots(figsize=(8.6, 4.6), dpi=400)
cr = x[r.group.values == "crisis"]; a.axvspan(cr.min(), cr.max(), color="#EEF1EC", lw=0, zorder=0); a.text((cr.min() + cr.max()) / 2, 104, "Gas crisis", ha="center", color=c["mute"])
for n, l, col, dy in (("Kirk", "Kirk", c["smart"], 2), ("Bachelier", "Bachelier", c["simple"], -2), ("rolling", "Rolling intrinsic", c["europe"], 0)):
    y = r[n].cumsum().values * 3.66; a.plot(x, y, color=col, lw=1.7, rasterized=True); a.text(x[-1] + .12, y[-1] + dy, f"{l}\n${y[-1]:.0f}m", color=col, va="center", **BOLD); print(n, y[-1].round(1), y[r.group.values == "crisis"][[0, -1]].round(1))
a.axhline(0, color=c["ink"], lw=.7); a.set_xlim(2019.15, 2027.15); a.set_ylim(-8, 112); a.set_yticks([0, 25, 50, 75, 100], ["0", "25", "50", "75", "100"]); a.set_ylabel("$ million, Europe priced at TTF"); a.set_xlabel("Delivery month"); a.set_xticks(range(2020, 2028)); a.tick_params(length=0); a.grid(axis="y", color=c["grid"], lw=.7); a.set_axisbelow(True)
a.set_title("Running total of each hedge over 94 cargoes", fontsize=16, pad=14, **BOLD)
f.canvas.draw(); from matplotlib.transforms import Bbox
b = f.get_tightbbox(); p = a.get_position(); w = f.get_size_inches()[0]; m = (p.x0 + p.x1) / 2 * w; h = max(m - b.x0, b.x1 - m) + .03
f.savefig("../report/figs/smarter.pdf", bbox_inches=Bbox([[m - h, b.y0 - .03], [m + h, b.y1 + .03]]), metadata={"CreationDate": None}, dpi=400)

# cover: the 15 cargoes that switched from Europe to Asia, shaded by the share hedged for Asia
cm = LinearSegmentedColormap.from_list("ea", ["#C9922E", "#EBD9B0", "#F3F1E8", "#A9C9D2", "#0F5E7C"])
def share(d, j, e, n=13):
    q = np.linspace(0, len(d) - 2, n).round().astype(int); a = 0.; A, K = [], []
    w = {i for i in range(0, len(d), 5)}
    st = []; 
    for i in range(len(d)):
        if i % 5 == 0:
            g = j[i] - e[i] - SHIP; a = 1. if g > .1 else 0. if g < -.1 else a
            k = np.mean(E.rule_two(M, d[i], j[i], e[i], SHIP, max((M.days[d[-1]] - M.days[d[i]]).days, 1) / 365))
        st.append((a, k))
    st = np.array(st); return st[q, 0], st[q, 1]
def save(f, axs, name, title, y, size=16.5):
    f.canvas.draw(); w = f.get_size_inches()[0]; ps = [a.get_position() for a in axs]; x0, x1 = min(p.x0 for p in ps), max(p.x1 for p in ps); f.text((x0 + x1) / 2, y, title, ha="center", fontsize=size, **BOLD); f.canvas.draw()
    b = f.get_tightbbox(); m = (x0 + x1) / 2 * w; h = max(m - b.x0, b.x1 - m) + .03; bb = Bbox([[m - h, b.y0 - .03], [m + h, b.y1 + .03]])
    f.savefig(f"../report/figs/{name}.pdf", bbox_inches=bb, metadata={"CreationDate": None}, dpi=400)
EU, MID, AS = "#C9922E", "#E6E1D6", "#0F5E7C"; L = []
for g, n, d, j, e, t in cargo_list():
    if g == "LNG": continue
    G = j - e - SHIP
    if G[0] <= 0 < G[-1]: A, K = share(d, j, e); L.append((np.asarray(A)[::2], np.asarray(K)[::2]))
kind = lambda v: EU if v < 1 / 3 else AS if v > 2 / 3 else MID
L.sort(key=lambda z: (-(z[0] > .5).sum(), -z[1].sum())); n, m = len(L), len(L[0][0])
for k, s in ((0, "simple"), (1, "smart")): print(s, n, m, [[sum(kind(z[k][i]) == q for z in L) for q in (EU, MID, AS)] for i in range(m)])
f, ax = plt.subplots(1, 2, figsize=(8.6, 5.9)); f.subplots_adjust(wspace=.12, top=.80, bottom=.16)
for a, k, t in zip(ax, (0, 1), ("Simple hedge: all on one side", "Smart hedge: can split")):
    for r, z in enumerate(L):
        for i, v in enumerate(z[k]): a.add_patch(Rectangle((i + .05, r + .07), .9, .86, color=cm(float(v)), lw=0))
    a.set_xlim(0, m); a.set_ylim(n, 0); a.set_xticks([]); a.set_yticks([]); [s.set_visible(False) for s in a.spines.values()]; a.set_title(t, fontsize=12.5, pad=8, color=c["ink"], **BOLD)
    a.text(0, n + .35, "3 months before", va="top", fontsize=11, color=c["mute"]); a.text(m, n + .35, "Deadline", va="top", ha="right", fontsize=11, color=c["mute"])
b = f.add_axes([.402, .045, .22, .024]); b.imshow(np.linspace(0, 1, 256)[None], aspect="auto", cmap=cm); b.axis("off")
for x, t, h in ((.39, "Hedged for Europe", "right"), (.634, "Hedged for Asia", "left")): f.text(x, .057, t, ha=h, va="center", fontsize=12, color=c["ink"])
f.text(.512, .037, "Split", ha="center", va="top", fontsize=11.5, color=c["mute"])
save(f, ax, "squares", "Hedging 15 cargoes that switched from Europe to Asia", .885, 15.5)

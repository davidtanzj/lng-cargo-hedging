"""Every figure in the report, as vector PDFs in report/figs."""
import sys, numpy as np, pandas as pd, matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
from matplotlib.transforms import Bbox
from scipy.stats import norm
from looks import use, BOLD
import charts_core as C, story_charts as ST
from run_step5 import go, D
c = use("page"); plt.rcParams["font.size"] = 11.5; _new = plt.subplots; plt.subplots = lambda *a, figsize, **k: _new(*a, figsize=(.86 * figsize[0], .9 * figsize[1]), **k)  # larger text on a letter page
OUT = "../report/figs/"
TITLES = dict(gap="Gap between Asian and European gas prices over time", timeline="Key dates for a cargo delivered to Europe in June",
    rules=("Share hedged by price gap", "A weekly hedge over time"), cover="Where 94 cargoes were better off at the deadline",
    sources="Model value and actual result of waiting", bars="Model value and result of waiting, month by month", threads="Better destination on day one and at the deadline", ridges="Spread of results under each hedge", offset="Region choice and hedge result, by cargo", fair="Real results against markets where direction is a coin toss",
    contract="Downside of each hedge with TTF and with European LNG", size="Downside by share of the cargo locked", odds="How often each change lowers downside in coin-toss markets",
    map="Where weekly hedging earns more than the lock", stress="Average result if European LNG falls below European gas")
SPAN = dict(timeline=(1.5, 7.5), threads=(0, 1))  # plot area in data units where the axes also hold a colour key or margin
def save(f, n):
    """Centre the plot area in the image with its labels hanging outside, and add a centred title that prints at 13 pt (cover 15 pt)."""
    f.canvas.draw(); b = f.get_tightbbox(); w, H = f.get_size_inches()
    if n in SPAN: l, r_ = (f.axes[0].transData.transform((v, 0))[0] / f.dpi for v in SPAN[n])
    else: l, r_ = min(k.get_position().x0 for k in f.axes) * w, max(k.get_position().x1 for k in f.axes) * w
    m = (l + r_) / 2; h = max(m - b.x0, b.x1 - m) + .03; size = (15 if n == "cover" else 13) * 2 * h / 6.5; t = TITLES[n]
    at = [(m, t)] if isinstance(t, str) else [((k.get_position().x0 + k.get_position().x1) / 2 * w, v) for k, v in zip(f.axes, t)]
    ts = [f.text(x / w, (b.y1 + .17) / H, v, ha="center", va="bottom", fontsize=size, color=c["ink"], **BOLD) for x, v in at]
    f.canvas.draw(); e = [k.get_window_extent().transformed(f.dpi_scale_trans.inverted()) for k in ts]
    assert min(k.x0 for k in e) >= m - h and max(k.x1 for k in e) <= m + h and all(p.x1 + .15 < q.x0 for p, q in zip(e, e[1:])), n
    f.savefig(OUT + n + ".pdf", bbox_inches=Bbox([[m - h, b.y0 - .03], [m + h, max(k.y1 for k in e) + .03]]), dpi=300, metadata={"CreationDate": None}); plt.close(f)
def clean(a, g="y"): a.grid(axis=g, color=c["grid"], lw=.8); a.set_axisbelow(True)

f, a = plt.subplots(figsize=(10, 4)); C.draw_gap(a, c); save(f, "gap")

# one cargo's calendar, example Europe month = June
f, a = plt.subplots(figsize=(10, 3.7)); a.set_xlim(1.2, 7.6); a.set_ylim(-.25, 4.1); a.axis("off")
for m, nm in enumerate("Feb Mar Apr May Jun Jul".split()):
    x = m + 1.5; a.plot([x, x], [.35, 3.9], color=c["grid"], lw=1); a.text(x + .5, .12, nm, ha="center", color=c["mute"])
a.plot([7.5, 7.5], [.35, 3.9], color=c["grid"], lw=1)
a.barh(3.4, 3, left=2.0, height=.42, color=c["smart"], zorder=3); a.text(3.5, 3.4, "Hedge runs for three months", ha="center", va="center", color="white", zorder=4, **BOLD)
a.plot(5, 3.4, "o", ms=13, color=c["simple"], mec=c["bg"], mew=2, zorder=5); a.annotate("Deadline: 15 May\nchoose Europe or Asia", (5, 3.4), (5.25, 3.42), va="center", color=c["simple"], **BOLD)
def leg(y, x1, t, cc): a.annotate("", (x1, y), (5.53, y), arrowprops=dict(arrowstyle="-|>", lw=3, color=cc, shrinkA=0, shrinkB=0)); a.text(x1 + .07, y, t, va="center", color=cc, fontsize=11, **BOLD)
leg(2.35, 5.93, "Europe, 12 days: June TTF price", c["europe"]); leg(1.45, 6.65, "Asia, 34 days:\nJuly JKM price", c["asia"]); a.plot([5.53] * 2, [1.2, 2.6], color=c["ink"], lw=2); a.text(5.45, 1.9, "Loads on the first business\nday of June, US Gulf", ha="right", va="center"); save(f, "timeline")

# hedge share, made-up numbers
f, A = plt.subplots(1, 2, figsize=(10, 3.7), gridspec_kw=dict(wspace=.3)); g = np.linspace(-4, 6, 400)
a = A[0]; a.plot([-4, 1.3, 1.3], [0, 0, 100], color=c["simple"], lw=1.6); a.plot([1.1, 1.1, 6], [0, 100, 100], color=c["simple"], lw=1.6); a.text(.8, 88, "Rolling\nintrinsic", color=c["simple"], fontsize=13, ha="right", va="center", **BOLD)
for sd, cc in ((2, c["smart"]), (.7, c["steps"][1])): a.plot(g, 100 * norm.cdf((g - 1.2) / sd), color=cc, lw=1.6)
a.annotate("Bachelier,\n3 months left", (-1.2, 100 * norm.cdf(-1.2)), (-3.95, 48), color=c["smart"], arrowprops=dict(arrowstyle="-", color=c["mute"]), **BOLD); a.annotate("Bachelier, days left", (.65, 22), (1.9, 12), color=c["steps"][2], arrowprops=dict(arrowstyle="-", color=c["mute"]), **BOLD)
a.set_xlabel("Asia minus Europe, $ per MMBtu"); a.set_ylabel("Share of the cargo hedged, %"); clean(a)
a = A[1]; days = np.arange(64); rng = np.random.default_rng(4); path = .8 + np.r_[0, np.cumsum(rng.standard_normal(63) * .28)]; path = path + np.interp(days, [0, 25, 63], [0, 1.8 - path[25] + .9, 0.4 - path[-1] + .2]); step = days // 5 * 5; share = 100 * norm.cdf((path[step] - 1.2) / (2 * np.sqrt(np.maximum(63 - step, 1) / 63)))
a.step(days, share, where="post", color=c["smart"], lw=1.6); a.set_ylabel("Share hedged, %", color=c["smart"]); a.set_ylim(0, 100); a.set_xlabel("Trading days since the hedge began"); b = a.twinx(); b.spines["right"].set_visible(True); b.plot(days, path, color=c["europe"], lw=1.6); b.axhline(1.2, color=c["europe"], lw=1, ls=(0, (4, 3))); b.set_ylim(-3, 5); b.set_ylabel("Asia minus Europe, $", color=c["europe"]); b.text(63, 1.32, "shipping", color=c["europe"], ha="right", fontsize=10); clean(a); save(f, "rules")

W = pd.read_csv(D + "step24_waiting.csv"); TT = W[W.group != "LNG"]; Z = np.full((9, 12), np.nan)
for m, v in zip(TT.cargo, TT.N): Z[int(m[:4]) - 2019, int(m[5:]) - 1] = v
# cover: one line per cargo, from the US Gulf to its better region
f, a = plt.subplots(figsize=(11, 8)); print("VERIFY cover", ST.voyages(a, c, TT.wasasia, TT.asia)); save(f, "cover")

# where the result came from
GN = (("calm", "Outside the crisis\n72 cargoes, TTF"), ("crisis", "Gas crisis\n22 cargoes, TTF"), ("LNG", "Later cargoes\n45, European LNG price"))
f, a = plt.subplots(figsize=(9.6, 4.2))
for i, (g, nm) in enumerate(GN):
    q = W[W.group == g]
    for dx, k, cc, tc in ((-.21, "W", "#C9CDCA", c["mute"]), (.21, "N", c["smart"], c["smart"])):
        v = q[k].mean(); a.bar(i + dx, v, width=.38, color=cc, lw=0); a.text(i + dx, max(v, 0) + .025, f"{v:.2f}".replace("-", "\u2212"), ha="center", va="bottom", fontsize=14, color=tc, **BOLD)
        if g == "calm": a.text(i + dx, max(v, 0) + .125, {"W": "Model’s\nvalue", "N": "Actually\nearned"}[k], ha="center", va="bottom", fontsize=12, color=tc, **BOLD)
a.axhline(0, color=c["ink"], lw=1); a.set_xticks(range(3)); a.set_xticklabels([n for _, n in GN], fontsize=12.5, color=c["ink"]); a.tick_params(axis="x", length=0, pad=10); a.spines["bottom"].set_visible(False); a.set_ylim(-.04, 1.16); a.set_xlim(-.55, 2.55); a.set_yticks([0, .25, .5, .75, 1]); a.set_ylabel("Average, $ per MMBtu"); clean(a)
save(f, "sources"); print("VERIFY sources", W.groupby("group")[["P", "F", "C", "N", "W"]].mean().round(2).to_dict("index"))

# bars: extra result by delivery month, with the model's day-one value as a line
ts = TT.sort_values("cargo").reset_index(drop=True); x = np.arange(len(ts)); cr = np.flatnonzero(ts.group == "crisis"); f, a = plt.subplots(figsize=(9.6, 5.2))
a.bar(x, ts.N, width=.8, color=[c["smart"] if v >= 0 else c["simple"] for v in ts.N], lw=0, zorder=2, rasterized=True); a.plot(x, ts.W, color=c["ink"], lw=1.6, zorder=3, rasterized=True)
a.axvspan(cr[0] - .5, cr[-1] + .5, color="#F1F1EE", zorder=0, lw=0); a.text(cr.mean(), 4.75, "Gas crisis", ha="center", va="top", color=c["mute"]); a.axhline(0, color=c["ink"], lw=.8); clean(a)
k = [n for n, m in enumerate(ts.cargo) if m.endswith("-01")]; a.set_xticks(k); a.set_xticklabels([ts.cargo.iloc[n][:4] for n in k]); a.set_xlim(-1, len(ts)); a.set_ylim(-1.2, 4.9); a.set_ylabel("$ per MMBtu"); a.set_xlabel("Month the cargo reaches Europe")
a.text(1, 3.1, "Line: the model's\nvalue on day one", va="center", color=c["ink"], **BOLD); a.text(1, 2.05, "Bars: what waiting\ngained or lost", va="center", color=c["smart"], **BOLD); save(f, "bars")

# threads: one line per cargo
f, a = plt.subplots(figsize=(9.2, 6)); print("VERIFY threads", ST.threads(a, c, C.M, C.TL)); save(f, "threads")

# switching against the hedge, cargo by cargo
f, a = plt.subplots(figsize=(8.2, 5.8)); x = np.array([-4.4, 3.4]); a.fill_between(x, -x, 9, color="#EAF0EC", lw=0); a.plot(x, -x, color=c["ink"], lw=1.2); a.axhline(0, color=c["mute"], lw=.7); a.axvline(0, color=c["mute"], lw=.7)
mix = np.random.default_rng(11); look = {"calm": (c["mute"], "Outside the crisis, TTF", "o", 64), "LNG": (c["europe"], "Later cargoes, European LNG", "D", 42), "crisis": (c["smart"], "Gas crisis, TTF", "o", 64)}
for k in mix.permutation(len(W)): cc, _, mk, sz = look[W.group.iloc[k]]; a.scatter(round(W.P.iloc[k], 1), round(W.F.iloc[k], 1), s=sz, marker=mk, color=cc, ec=c["bg"], lw=.9, zorder=4, rasterized=True)  # shuffled, rounded, and saved as pixels, so no price move can be read back
for cc, nm, mk, sz in look.values(): a.plot([], [], mk, ms=sz**.5, color=cc, mec=c["bg"], label=nm, ls="none")
a.set_xlim(-4.4, 3.4); a.set_ylim(-3.4, 4.9); a.set_xlabel("What the choice of region paid, $ per MMBtu"); a.set_ylabel("What the hedge paid, $ per MMBtu"); a.text(3.25, 3.6, "Above the line:\nwaiting earned more\nthan committing,\nbefore fees", ha="right", va="center", color=c["ink"], fontsize=11, **BOLD)
a.legend(loc="lower left", frameon=False, fontsize=11, handletextpad=.2)
clean(a, "both"); save(f, "offset")

# 3A: averages in coin-toss markets, one-day and five-day tosses
z = np.load(D + "step26_fair.npz"); f, A = plt.subplots(1, 3, figsize=(10, 3.9), gridspec_kw=dict(wspace=.12))
for a, (g, nm), hi in zip(A, GN, (.32, 4.2, .42)):
    lo = {"calm": -.02, "crisis": 0, "LNG": -.08}[g]; e = np.linspace(lo, hi, 61); m = (e[1:] + e[:-1]) / 2
    for b, cc, al in ((1, c["mute"], .45), (5, c["smart"], .5)): h = np.histogram(z[f"{g}_{b}"][1:], e)[0].astype(float); h = np.convolve(np.pad(h, 3, "edge"), np.ones(5) / 5, "same")[3:-3]; h /= h.max(); a.fill_between(m, h, color=cc, alpha=al, lw=0); a.plot(m, h, color=cc, lw=1.5)
    r_ = z[f"{g}_1"][0]; a.plot([r_, r_], [0, 1.16], color=c["simple"], lw=1.6); a.plot(r_, 1.16, "o", ms=8, color=c["simple"], mec=c["bg"]); a.text(r_, 1.23, f"real {r_:+.2f}".replace("-", "\u2212"), ha="left" if g != "crisis" else "center", va="bottom", color=c["simple"], fontsize=11, **BOLD)
    a.set_xlim(lo, hi); a.set_ylim(0, 1.62); a.set_yticks([]); a.spines["left"].set_visible(False); a.set_xlabel(nm)
A[1].text(4.2, 1.0, "Each day's direction\na coin toss", ha="right", va="top", color=c["mute"], fontsize=10.5, **BOLD); A[1].text(4.2, .66, "Five days\nat a time", ha="right", va="top", color=c["smart"], fontsize=10.5, **BOLD); save(f, "fair")

# contract swap, hedge by hedge
import run_step22_one_change as O
bB = O.panel(O.E.Market(O.P), "B"); keep = [("full lock", "Full lock"), ("half lock", "Half lock"), ("gap once", "Gap model, once"), ("gap weekly", "Gap model, weekly"), ("two once", "Two-market, once"), ("two weekly", "Two-market, weekly")]
f, A = plt.subplots(1, 2, figsize=(10, 4.6), sharey=True, gridspec_kw=dict(wspace=.16))
for a, m, xm, pn in ((A[0], bB.index > "", .82, "All 45 cargoes"), (A[1], bB.index != "2023-05", .36, "Without May 2023")):
    s = O.score(bB[m]).downside; a.axvline(s["none"], color=c["mute"], lw=1.5, ls=(0, (4, 3)))
    for i, (k, nm) in enumerate(keep[::-1]): t, l = s[k + " TTF"], s[k + " LNG"]; a.annotate("", (l, i), (t, i), arrowprops=dict(arrowstyle="-|>", color=c["grid"], lw=5, shrinkA=0, shrinkB=9, mutation_scale=14), zorder=1); a.plot(t, i, "o", ms=12, color=c["simple"], mec=c["bg"], mew=1.5, zorder=5); a.plot(l, i, "o", ms=12, color=c["smart"], mec=c["bg"], mew=1.5, zorder=5)
    a.text(s["none"] - .012 * xm, -.5, "no hedge", ha="right", va="center", color=c["mute"], fontsize=12); a.set_xlim(0, xm); a.set_ylim(-.75, 6.2); a.tick_params(labelsize=12.5); a.xaxis.label.set_size(12.5); a.set_yticks(range(6)); a.set_yticklabels([n for _, n in keep[::-1]], color=c["ink"]); a.tick_params(axis="y", length=0); a.set_xlabel("Downside, $ per MMBtu", fontsize=12.5); a.text(.5, -.23, pn, transform=a.transAxes, ha="center", va="top", fontsize=12.5, **BOLD); clean(a, "x")
A[0].text(.02, 5.36, "European LNG", color=c["smart"], ha="left", va="bottom", fontsize=12.5, **BOLD); A[0].text(.75, 5.36, "TTF", color=c["simple"], ha="center", va="bottom", fontsize=12.5, **BOLD); save(f, "contract")

# spread of results, hedge by hedge
f, a = plt.subplots(figsize=(10, 6.4)); ST.ridges(a, c, [(n, k, bB[(h, "r")].values) for h, n, k in (("none", "No hedge", c["mute"]), ("full lock TTF", "TTF, full lock", c["simple"]), ("half lock TTF", "TTF, half lock", c["simple"]), ("two weekly TTF", "TTF, weekly model", c["simple"]),
    ("two weekly LNG", "European LNG, weekly model", c["smart"]), ("half lock LNG", "European LNG, half lock", c["smart"]), ("full lock LNG", "European LNG, full lock", c["smart"]))]); save(f, "ridges")

# how much to lock
f, A = plt.subplots(1, 2, figsize=(10, 3.7), gridspec_kw=dict(wspace=.24))
for a, m, top, pn in ((A[0], bB.index > "", .82, "All 45 cargoes"), (A[1], bB.index != "2023-05", .36, "Without May 2023")):
    for con, cc, nm in (("TTF", c["simple"], "Hedged with TTF"), ("LNG", c["smart"], "With European LNG")):
        y = [float(O.down(bB[m][f"lock {q:.0%} {con}", "r"].values)) for q in O.SHARES]; a.plot(100 * O.SHARES, y, color=cc, lw=1.7); a.text(97 if con == "TTF" else 3, y[-1] + .035 * top if con == "TTF" else .1 * top, nm, color=cc, ha="right" if con == "TTF" else "left", va="bottom", fontsize=11, **BOLD)
    a.set_ylim(0, top); a.set_xlim(0, 100); a.set_xlabel("Share of the cargo locked, %"); a.text(.5, -.26, pn, transform=a.transAxes, ha="center", va="top", fontsize=12.5, **BOLD); clean(a)
A[0].set_ylabel("Downside, $ per MMBtu"); save(f, "size")

# 4A: odds in coin-toss markets, 45 cargoes
odds = (("TTF to\nEuropean LNG,\nfull lock", 92), ("Full lock to\nweekly model,\nwith TTF", 83), ("Full lock to\nhalf lock,\nwith TTF", 67), ("Full lock to\nweekly model, with\nEuropean LNG", 91), ("Full lock to\nhalf lock, with\nEuropean LNG", 28))  # results/step22_one_change.txt
f, a = plt.subplots(figsize=(10, 3.4))
for i, (nm, p) in enumerate(odds): xx, yy = np.meshgrid(range(10), range(10)); a.scatter(xx.ravel() + 13 * i, yy.ravel(), s=36, marker="s", color=[c["smart"] if q < p else c["grid"] for q in range(100)], lw=0); a.text(13 * i + 4.5, 10.7, f"{p} in 100", ha="center", fontsize=14, color=c["smart"], **BOLD); a.text(13 * i + 4.5, -1.1, nm, ha="center", va="top", fontsize=10.5)
a.set_xlim(-1.5, 63); a.set_ylim(-5.6, 12.6); a.axis("off"); save(f, "odds")

# 3B with faint simulated contours
q = pd.read_csv("../results/step16_map.csv"); G = q[q.undone == .5].pivot(index="swing", columns="m", values="gain"); dots = pd.read_csv(D + "step16_dots.csv"); print("VERIFY off the map:", ((dots.m < -9) | (dots.m > 5) | (dots.swing > 14.5)).sum())
f, a = plt.subplots(figsize=(9.5, 5.4)); a.contourf(G.columns, G.index, G.values.clip(0), levels=[.05, .1, .25, .5, 1, 2], colors=["#EAF0EC", "#CFE0E1", "#A8CAD1", "#7FB0BD", "#5C99AB"], extend="max")
cs = a.contour(G.columns, G.index, G.values, levels=[.05, .25, .5, 1], colors=c["ink"], linewidths=.9); a.clabel(cs, fmt="$%.2f", fontsize=10.5, manual=[(3.3, 1.9), (3.3, 3.3), (3.3, 4.7), (3.3, 7.6)])
dots = dots[(dots.m >= -9) & (dots.m <= 5) & (dots.swing <= 14.5)].sample(frac=1, random_state=11)
for m, w, d in zip(dots.m, dots.swing, dots.d): a.scatter(round(m, 1), round(w) if w >= 3 else round(w, 1), s=round(25 + 90 * abs(d)**.7, -1), color=c["smart"] if d > 0 else c["simple"], ec=c["bg"], lw=.8, zorder=5, rasterized=True)  # shuffled, rounded, saved as pixels
a.set_yscale("log"); a.set_ylim(.33, 14.8); a.set_xlim(-9, 5); a.set_yticks([.5, 1, 2, 5, 10]); a.set_yticklabels(["0.5", "1", "2", "5", "10"]); a.minorticks_off(); a.set_xlabel("Asia minus Europe minus shipping on day one, $ per MMBtu"); a.set_ylabel("Three-month swing the model expects,\n$ per MMBtu")
a.text(-8.6, .55, "Blank area: the gain is\nunder 5 cents, or a loss", color=c["mute"], fontsize=11.5, **BOLD); save(f, "map")

# stress
import run_step15_stress as S
x = np.linspace(0, 25.05, 26); L = {n: np.array([np.mean([S.cargo(t, v, rule, st, told)[0] for t in S.q.itertuples()]) for v in x]) for n, rule, st, told in (("none", S.E.rule_none, "once", 0), ("told", S.E.rule_two, "weekly", 1))}
f, a = plt.subplots(figsize=(9, 4.2)); a.fill_between(x, -x, L["none"], color=c["europe"], alpha=.2, lw=0); a.plot(x, -x, color=c["europe"], lw=1.7); a.plot(x, L["none"], color=c["simple"], lw=1.7); a.plot(x, L["told"], color=c["smart"], lw=1.7)
a.text(16.6, -23.2, "No right\nto switch", color=c["europe"], ha="right", **BOLD); a.text(25.4, L["none"][-1] - .5, "Free to go\nto Asia", color=c["simple"], va="center", **BOLD); a.text(25.4, L["told"][-1] + 1.1, "Plus weekly\nTTF–JKM hedge", color=c["smart"], va="center", **BOLD)
for v, t in ((17.05, "27 Jul 2022"), (25.05, "30 Sep 2022")): a.axvline(v, color=c["mute"], lw=1, ls=(0, (4, 3))); a.text(v - .2, .8, t, ha="right", color=c["mute"], fontsize=10.5)
a.set_xlim(0, 30.5); a.set_xticks([0, 5, 10, 15, 20, 25]); a.set_ylim(-26, 2.5); a.set_xlabel("How far European LNG falls below TTF, $ per MMBtu"); a.set_ylabel("Average result, $ per MMBtu"); clean(a); save(f, "stress"); print("VERIFY stress ends", {k: v[[0, -1]].round(2) for k, v in L.items()})

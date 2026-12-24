"""Three charts in the report: the cover map, threads, and ridges."""
import json, numpy as np, pandas as pd
from matplotlib.collections import LineCollection
from matplotlib.colors import to_rgb
from matplotlib.patches import Polygon
from scipy.interpolate import PchipInterpolator
from scipy.ndimage import gaussian_filter1d
from looks import BOLD


def threads(a, c, M, TL, ship=1.2):
    """Asia minus Europe after shipping, from day one to the deadline. Distance from the line is on a log scale."""
    sg = lambda z: np.sign(z) * np.log1p(np.abs(z)); t = np.linspace(0, 1, 90); s = t * t * (3 - 2 * t); Z = []; n = dict(ea=0, ae=0, ee=0, aa=0)
    for r in TL.itertuples():
        i, k = (M.days.get_loc(pd.Timestamp(q)) for q in (r.hedge_start, r.deadline)); v = pd.Series(M.jkm[pd.Period(r.asia_month)].values - M.ttf[pd.Period(r.europe_month)].values).ffill().values; Z.append((v[i] - ship, v[k] - ship))
    for g0, g1 in Z:
        w = "ea"[int(g0 > 0)] + "ea"[int(g1 > 0)]; n[w] += 1; flip = w in ("ea", "ae"); y = sg(g0) + (sg(g1) - sg(g0)) * s; k = {"ea": c["asia"], "ae": c["europe"]}.get(w, "#C6CCCA")
        a.plot(t, y, color=k, lw=1.7 if flip else .9, zorder=3 if flip else 2, rasterized=True)
        if flip: a.plot([0, 1], [y[0], y[-1]], "o", color=k, ms=4.5, zorder=4, rasterized=True)
    z = sg(np.array(Z)); hi, lo = z.max(), z.min(); gold = "#8A6218"; a.axhline(0, color=c["ink"], lw=1.1, zorder=5)
    a.text(-.03, .75 * hi, "Asia\npays more", ha="right", va="center", color=c["asia"], **BOLD); a.text(-.03, .5 * lo, "Europe\npays more", ha="right", va="center", color=gold, **BOLD)
    a.text(0, hi + .2, "Day one", ha="center", **BOLD); a.text(1, hi + .2, "Deadline", ha="center", **BOLD)
    a.text(1.03, .75, f"{n['ea']} crossed\nto Asia", va="center", color=c["asia"], fontsize=13, **BOLD); a.text(1.03, -.75, f"{n['ae']} crossed\nto Europe", va="center", color=gold, fontsize=13, **BOLD)
    a.set_xlim(-.22, 1.22); a.set_ylim(lo - .1, hi + .45); a.axis("off"); return n


def ridges(a, c, R):
    """Smoothed spread of results for each hedge. R is a list of (label, colour, results). Heights are square roots, so single cargoes stay visible."""
    g = np.linspace(-5.2, 2.2, 1000)
    for i, (n, col, v) in enumerate(R):
        y = np.exp(-.5 * ((g[:, None] - v) / .11)**2).mean(1); y = np.sqrt(y / y.max()) * 1.5; o = len(R) - 1 - i; assert v.min() > -5 and v.max() < 2
        a.fill_between(g, o, o + y, where=y > .02, color=col, lw=0, zorder=2 * i); a.plot(g, np.where(y > .02, o + y, np.nan), color=c["bg"], lw=1.7, zorder=2 * i + 1); a.text(1.75, o + .1, n, ha="left", va="bottom", color=c["ink"] if col == c["mute"] else col, zorder=30, **BOLD)
    a.plot([0, 0], [-.05, len(R) + .5], color=c["ink"], lw=1, ls=(0, (3, 3)), zorder=40)
    for v in range(-5, 2): a.text(v, -.12, str(v).replace("-", "\u2212"), ha="center", va="top", color=c["mute"])
    a.text(-1.5, -.62, "Result against committing on day one, $ per MMBtu", ha="center", va="top"); a.set_xlim(-5.2, 5.2); a.set_ylim(-1, len(R) + .6); a.axis("off")


def voyages(a, c, day_one_asia, deadline_asia, geo="geo/countries-10m.json"):
    """World map with one line per cargo from the US Gulf to its better region at the deadline. Lines that change colour changed region after day one. Land outlines: Natural Earth, public domain."""
    G = json.load(open(geo)); s, t = G["transform"]["scale"], G["transform"]["translate"]; arcs = [np.cumsum(np.array(q), 0) * s + t for q in G["arcs"]]; a.set_facecolor("#E4EDF0")
    for g in G["objects"]["countries"]["geometries"]:
        for p in ([g["arcs"]] if g["type"] == "Polygon" else g.get("arcs", [])):
            q = np.vstack([arcs[i] if i >= 0 else arcs[~i][::-1] for i in p[0]])
            if np.ptp(q[:, 0]) > 300: q = np.c_[np.where(q[:, 0] < 0, q[:, 0] + 360, q[:, 0]), q[:, 1]]
            if np.ptp(q[:, 0]) + np.ptp(q[:, 1]) > .8: a.add_patch(Polygon(q, fc="#F3F0E8", ec="#D8D3C4", lw=.3, rasterized=True))
    def bundle(P, n, m, k, k0):  # P: longitude, latitude, half-width; n lines, of which m changed region
        P = np.array(P, float); u = np.r_[0, np.cumsum(np.hypot(*np.diff(P[:, :2], axis=0).T))]; v = np.linspace(0, u[-1], 1000); x, y, w = (gaussian_filter1d(PchipInterpolator(u, P[:, i])(v), sd, mode="nearest") for i, sd in ((0, 26), (1, 26), (2, 20)))
        w = w * np.clip(np.minimum(v, v[-1] - v) / 7, 0, 1); dx, dy = np.gradient(x), np.gradient(y); l = np.hypot(dx, dy); r = np.clip((np.linspace(0, 1, 999) - .25) / .4, 0, 1)[:, None]; r = r * r * (3 - 2 * r); col = np.array(to_rgb(k0)) * (1 - r) + np.array(to_rgb(k)) * r
        changed = set(np.round(np.linspace(0, n - 1, m + 2)[1:-1]).astype(int)); assert len(changed) == m
        for i, q in enumerate(np.linspace(-1, 1, n)):
            X = np.c_[x - dy / l * w * q, y + dx / l * w * q]
            if i in changed: a.add_collection(LineCollection(np.stack([X[:-1], X[1:]], 1), colors=col, lw=1.15, zorder=4, capstyle="round", rasterized=True))
            else: a.plot(*X.T, color=k, lw=.7, alpha=.75, zorder=3, rasterized=True)
        a.scatter([P[-1, 0]], [P[-1, 1]], s=130, color=k, ec="white", lw=1.4, zorder=6)
    d, z = np.asarray(day_one_asia, bool), np.asarray(deadline_asia, bool); ne, ce, na, ca = (~z).sum(), (d & ~z).sum(), z.sum(), (~d & z).sum(); O = (-93.5, 28.8); E, A = c["europe"], c["asia"]
    bundle([(*O, 0), (-88, 26.4, .8), (-83.8, 24.4, .45), (-80, 24.9, .45), (-77.5, 30, 1.8), (-58, 40, 7.5), (-32, 46.5, 8.2), (-10, 49, 2.6), (-2, 49.9, .6), (3.6, 51.8, 0)], ne, ce, E, A)
    bundle([(*O, 0), (-88, 25.8, .8), (-83.8, 23.7, .45), (-80, 23.6, .45), (-73, 24, 1.6), (-52, 15, 5), (-32, 0, 5), (-18, -17, 7), (4, -35, 6), (24, -41, 4.6), (50, -33, 7.5), (80, -18, 7), (100, -8.5, 2), (105.3, -5.9, .5), (108.5, 2, 1.8), (113.5, 13, 3), (121, 21.5, 1.1), (130, 27.5, 2), (139.9, 34.7, 0)], na, ca, A, E)
    a.scatter(*O, s=150, color=c["ink"], ec="white", lw=1.4, zorder=7); box = dict(boxstyle="round,pad=.45", fc="white", ec=c["ink"], lw=1)
    for n, p, q, k in (("US Gulf", O, (-100, 7), c["ink"]), (f"Europe: {ne} cargoes\n{ce} changed from Asia", (3.6, 51.8), (-42, 66), "#8A6218"), (f"Asia: {na} cargoes\n{ca} changed from Europe", (139.9, 34.7), (118, 64), A)): a.annotate(n, p, q, ha="center", va="center", color=k, fontsize=13, bbox=box, arrowprops=dict(arrowstyle="-", color=c["ink"]), zorder=8, **BOLD)
    a.text(23.5, -57, f"One line per cargo. Lines that change colour are the {ce + ca} cargoes whose better destination\nchanged after day one, before the ship loaded.", ha="center", va="top", fontsize=12.5)
    a.set_xlim(-125, 172); a.set_ylim(-52, 76); a.set_aspect(1.35); a.set_xticks([]); a.set_yticks([]); [b.set_visible(False) for b in a.spines.values()]; return int(ne), int(ce), int(na), int(ca)

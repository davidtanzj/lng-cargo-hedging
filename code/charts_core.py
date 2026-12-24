"""The four main charts. Each function draws on a given axis in a given look."""
import numpy as np, pandas as pd
from matplotlib.collections import LineCollection
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
from lnghedge import engine as E, timeline as T, hedges as H
from run_step3 import P, D
from looks import BOLD

M = E.Market(P); TL = T.attach_prices(T.all_cargoes(), P)
NAMES = [("none", "No hedge"), ("lock", "Lock the gap"), ("gap once", "Gap model, once"), ("two once", "Two-market, once"), ("gap weekly", "Gap model, weekly"), ("two weekly", "Two-market, weekly")]


def gap_line():
    """Gap for the pair whose Europe month is three ahead."""
    v = [M.jkm[d.to_period("M") + 4].iat[i] - M.ttf[d.to_period("M") + 3].iat[i] for i, d in enumerate(M.days)]
    s = pd.Series(v, M.days); return s[s.index >= "2019-01-01"].dropna()


def draw_gap(ax, c, events=True):
    s = gap_line(); x = s.index
    ax.fill_between(x, s, 0, where=s >= 0, color=c["asia"], alpha=.85, lw=0, interpolate=True, rasterized=True); ax.fill_between(x, s, 0, where=s < 0, color=c["europe"], alpha=.85, lw=0, interpolate=True, rasterized=True)
    ax.axhline(0, color=c["ink"], lw=1); ax.set_ylabel("Asia minus Europe, $ per MMBtu"); ax.yaxis.grid(True, color=c["grid"], lw=.8); ax.set_axisbelow(True)
    ax.set_ylim(-26, 15)
    ax.text(pd.Timestamp("2019-01-20"), 4.2, "Asia dearer", color=c["asia"], fontsize=13, **BOLD); ax.text(pd.Timestamp("2019-01-20"), -5.2, "Europe dearer", color=c["europe"], fontsize=13, va="top", **BOLD)
    if events:
        for d, y, ty, t, ha in (("2021-01-07", 1.5, 11, "Jan 2021: record cold\nin north-east Asia", "center"), ("2021-12-22", -6, -13, "Dec 2021: at least five cargoes\nturned from Asia to Europe", "right"),
                            ("2022-09-06", -20, -22.5, "Sep 2022: European\ncash-call crisis", "left"), ("2026-03-15", 3, 11, "Mar 2026: Strait of\nHormuz closes", "center")):
            d = pd.Timestamp(d); y = float(round(s.asof(d))); tx = d + pd.Timedelta(days=-60 if ha == "right" else 260 if ha == "left" else 0)
            ax.annotate(t, (d, y), (tx, ty), ha=ha, va="center", fontsize=10.5, color=c["ink"], arrowprops=dict(arrowstyle="-", color=c["mute"], lw=1)); ax.plot(d, y, "o", ms=5, color=c["ink"], mec=c["bg"])


def cones(n=1500, seed=5):
    """Gap moves since day one, divided by the size the model expected over the whole hedge."""
    rng = np.random.default_rng(seed); f = rng.choice([-1., 1.], (n, len(M.days))); real, fair = [], []; g = np.linspace(0, 1, 61)
    for r in TL.itertuples():
        d = np.arange(M.days.get_loc(pd.Timestamp(r.hedge_start)), M.days.get_loc(pd.Timestamp(r.deadline)) + 1); j, t = M.jkm[pd.Period(r.asia_month)].values[d], M.ttf[pd.Period(r.europe_month)].values[d]
        ok = ~np.isnan(j + t); d, j, t = d[ok], j[ok], t[ok]; days = (M.days[d] - M.days[d[0]]).days.values; u = days / days[-1]; sd = M.v_gap[d[0]] * np.sqrt(days[-1] / 365)
        real.append(np.interp(g, u, (j - t - j[0] + t[0]) / sd)); k = f[:, d[1:]]
        J = j[0] * np.cumprod(1 + k * (j[1:] / j[:-1] - 1), 1); Y = t[0] * np.cumprod(1 + k * (t[1:] / t[:-1] - 1), 1); z = np.c_[np.zeros(n), (J - Y - j[0] + t[0]) / sd]
        fair.append(np.sqrt((z**2).mean(0))[np.searchsorted(u, g).clip(0, len(u) - 1)])
    return g * 100, np.array(real), np.array(fair)


def draw_paths(ax, c, data):
    g, real, fair = data; rms = np.sqrt((real**2).mean(0)); fr = np.sqrt((fair**2).mean(0))
    ax.fill_between(g, -fr, fr, color=c["grid"], lw=0); ax.add_collection(LineCollection([np.c_[g, r] for r in real], colors=c["smart"], alpha=.28, lw=.9, rasterized=True))
    for k in (1, -1): ax.plot(g, k * rms, color=c["simple"], lw=3)
    ax.axhline(0, color=c["ink"], lw=.8); ax.set_xlim(0, 100); ax.set_ylim(-3.1, 3.1); ax.set_xlabel("Share of the hedge's life passed, %"); ax.set_ylabel("Move in the gap since day one\n(1 = size the model expected)")
    ax.text(3, 2.72, "Shaded: typical move in a fair market", color=c["mute"], fontsize=11, bbox=dict(fc=c["bg"], ec="none", alpha=.8, pad=1.5), **BOLD); ax.text(3, 2.36, "Thick line: typical move, real cargoes", color=c["simple"], fontsize=11, bbox=dict(fc=c["bg"], ec="none", alpha=.8, pad=1.5), **BOLD)
    print("VERIFY typical final move: real %.2f, fair %.2f" % (rms[-1], fr[-1]))


def draw_ridges(ax, c, fair):
    """fair: {rule: averages over fair histories, element 0 real}."""
    x = np.linspace(-.2, 1.6, 400)
    for i, (k, lab) in enumerate(NAMES[::-1]):
        a = fair[k]; bw = 1.06 * a[1:].std() * len(a)**-.2 + .012; h = np.histogram(a[1:], np.linspace(-.2, 1.6, 401))[0].astype(float); ker = np.exp(-.5 * ((np.arange(-60, 61) * (1.8 / 400)) / bw)**2); y = np.convolve(h, ker / ker.sum(), "same"); y = 1.55 * y / y.max()
        col = c["smart"] if "weekly" in k else c["simple"]; ax.fill_between(x, i, i + y, color=col, alpha=.55, lw=0, zorder=20 - 2 * i); ax.plot(x, i + y, color=col, lw=1.6, zorder=20 - 2 * i)
        ax.plot([a[0]] * 2, [i, i + .55], color=c["ink"], lw=2.4, zorder=30); ax.plot(a[0], i + .55, "o", ms=7, color=c["ink"], mec=c["bg"], zorder=31)
        ax.text(1.58, i + .24, "beats %.0f%% of them" % (100 * np.mean(a[1:] <= a[0])), ha="right", fontsize=10.5, color=c["ink"], zorder=32)
    ax.set_yticks(range(6)); ax.set_yticklabels([n for _, n in NAMES[::-1]], fontsize=12, color=c["ink"], va="bottom"); ax.tick_params(axis="y", length=0); ax.spines["left"].set_visible(False); ax.set_xlim(-.2, 1.6); ax.set_ylim(0, 7); ax.set_xlabel("Average result over 94 cargoes, $ per MMBtu")
    print("VERIFY share of fair histories at or below real:", {k: round(float(np.mean(v[1:] <= v[0])), 3) for k, v in fair.items()})


def draw_barcode(ax, c, r):
    cm = LinearSegmentedColormap.from_list("d", [c["simple"], c["neg"][0], c["bg"], c["steps"][1], c["smart"]]); Z = np.array([r[k] for k, _ in NAMES]); im = ax.imshow(np.sign(Z) * np.abs(Z)**.5, aspect="auto", cmap=cm, norm=TwoSlopeNorm(0, -1.5, 2), interpolation="nearest")
    ax.set_yticks(range(6)); ax.set_yticklabels([n for _, n in NAMES], fontsize=12, color=c["ink"]); yr = [i for i, m in enumerate(r.cargo) if m.endswith("-01")]; ax.set_xticks(yr); ax.set_xticklabels([r.cargo[i][:4] for i in yr]); ax.tick_params(length=0)
    for i in range(1, 6): ax.axhline(i - .5, color=c["bg"], lw=5)
    for s in ax.spines.values(): s.set_visible(False)
    ax.set_xlabel("Europe delivery month"); return im

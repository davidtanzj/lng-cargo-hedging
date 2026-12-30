"""Step 40: first-day position against later changes, by cargo, and what each part is. Before fees."""
from run_step39_fixed_position import *
from scipy.stats import norm
from run_step24_waiting import model_value, boot, signs, P, T, F
o = []
def rv(M, i): return M.v_j[i], M.v_t[i], M.rho[i]
for (g, n, d, j, e, t), (x, a) in zip(C, K):
    m = len(d) - 1; dj, de = np.diff(j), np.diff(e); s, u = a.mean(1), a[:, 0] - a[:, 1]; dg, lv = dj - de, (dj + de) / 2
    s1, u1 = s[1], u[1]; q = np.arange(m) >= 1; f = (-a[:, 0] * dj + a[:, 1] * de).sum()
    yrs = max((M.days[d[-1]] - M.days[d[0]]).days, 1) / 365; W = model_value(d[0], j[0], e[0], yrs); p = max(j[-1] - e[-1] - SHIP, 0) - max(j[0] - e[0] - SHIP, 0)
    # day-one volatility kept: hedge on five weekly schedules at the same close, and the half-gamma sum
    vj, vt, rho = rv(M, d[0]); left = np.array([(M.days[d[-1]] - M.days[z]).days for z in d]) / 365; k = e + SHIP; w = e / k
    sg = np.sqrt(vj**2 + (w * vt)**2 - 2 * rho * w * vj * vt); vv = np.maximum(sg * np.sqrt(np.maximum(left, 1e-9)), 1e-9); d1 = np.log(j / k) / vv + vv / 2; D1, D2 = norm.cdf(d1), norm.cdf(d1 - vv)
    hf = va = 0
    for s0 in range(5):
        at = np.unique(np.r_[0, np.arange(s0, m, 5), m]); 
        for b, c in zip(at[:-1], at[1:]):
            hf += (-D1[b] * (j[c] - j[b]) + D2[b] * (e[c] - e[b])) / 5
            r = np.log(j[c] / k[c]) - np.log(j[b] / k[b]); va += .5 * j[b] * norm.pdf(d1[b]) / vv[b] * (r * r - sg[b]**2 * (left[b] - left[c])) / 5
    G = j - e; sq = np.mean([sum((G[c] - G[b])**2 for b, c in zip(z[:-1], z[1:])) for z in (np.unique(np.r_[1, np.arange(1 + s0, m, 5), m]) for s0 in range(5))])
    o.append(dict(group=g, cargo=n, P=p, W=W, F=f, day1_gap=-s1 * dg[1:].sum(), day1_lvl=-u1 * lv[1:].sum(), later_gap=-((s - s1) * dg)[1:].sum(), later_lvl=-((u - u1) * lv)[1:].sum(), pre=(-a[0, 0] * dj[0] + a[0, 1] * de[0]), share=s1, net=G[-1] - G[1], sumsq=sq, netsq=(G[-1] - G[1])**2, Nfix=p + hf, theory=W + va, volterm=va))
Q = pd.DataFrame(o); Q["day1"] = Q.day1_gap + Q.day1_lvl; Q["later"] = Q.later_gap + Q.later_lvl; Q["back"] = Q.sumsq - Q.netsq
if __name__ == "__main__":
    print("largest gap in any cargo's sum: %.1e" % (Q.F - Q.day1 - Q.later - Q.pre).abs().max())
    for g, b in (("crisis", 6), ("calm", 6), ("LNG", 3)):
        z = Q[Q.group == g]; av = z.mean(numeric_only=True)
        print(f"\n{g}: futures {av.F:.2f} = first day {av.day1:+.2f} (gap {av.day1_gap:+.2f}, level {av.day1_lvl:+.2f}) + later {av.later:+.2f} (gap {av.later_gap:+.2f}, level {av.later_lvl:+.2f}); P {av.P:+.2f}")
        for c in ("day1", "later"):
            v = z[c]; print(f"  {c}: 90% {boot(v, b).round(2)}, above zero {(v > 0).sum()} of {len(v)}, median {v.median():+.2f}, best three give {v.nlargest(3).sum() / len(v):+.2f}, without them {v.drop(v.nlargest(3).index).mean():+.2f}")
        print(f"  gap fell on {(z.net < 0).sum()}, mean move {av.net:+.2f}; first-day share {z.share.min():.2f} to {z.share.max():.2f}")
        print(f"  sum of squared weekly moves {av.sumsq:.1f}, squared total move {av.netsq:.1f}; total smaller on {(z.back > 0).sum()}; ex largest {z.sumsq.drop(z.netsq.idxmax()).mean():.1f} / {z.netsq.drop(z.netsq.idxmax()).mean():.1f}")
        print(f"  later part against back-and-forth: rank {z.later.corr(z.back, method='spearman'):+.2f} (gap part {z.later_gap.corr(z.back, method='spearman'):+.2f}); against volatility alone (sumsq): {z.later.corr(z.sumsq, method='spearman'):+.2f}; against size of total move {z.later.corr(z.netsq, method='spearman'):+.2f}")
        print(f"  later part where total move smaller {z.later[z.back > 0].mean():+.2f}, larger {z.later[z.back <= 0].mean():+.2f}")
        print(f"  day-one vol kept, same close: result {av.Nfix:.2f}, model value {av.W:.2f} + half-gamma {av.volterm:+.2f} = {av.theory:.2f}; correlation of result with theory {z.Nfix.corr(z.theory):+.2f}, of (result - W) with vol term {(z.Nfix - z.W).corr(z.volterm):+.2f}; vol term range {boot(z.volterm, b).round(2)}, above zero {(z.volterm > 0).sum()}")
    tl = T.attach_prices(T.all_cargoes(), P); m = Q[Q.group != "LNG"].group.values == "crisis"
    for blk, n in ((1, 4000), (5, 4000), (21, 4000)):
        s = F.simulate(M, tl, n, lag=1, fee=0, kinds={"P": ("none", "once"), "once": ("two", "once"), "weekly": ("two", "weekly")}, flips=signs(np.random.default_rng(5), n, len(M.days), blk))
        h, l = (s["once"] - s["P"])[:, m].mean(1), (s["weekly"] - s["once"])[:, m].mean(1)
        print(f"fair, {blk} days together: real {h[0]:.2f} {l[0]:.2f}; first day as high {np.mean(h[1:] >= h[0]):.0%}, later as high {np.mean(l[1:] >= l[0]):.0%}, means {h[1:].mean():+.2f} {l[1:].mean():+.2f}")

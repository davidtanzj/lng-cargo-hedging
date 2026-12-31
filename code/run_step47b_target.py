"""Step 47b: at European LNG prices the usual gap must be moved by today's LNG discount to TTF, since the target is measured on TTF. Also positions held."""
from run_step47_pull_back import *
def one(c, told, fixed, hold=False):
    g, n, d, j, e, t = c; see = np.maximum(e - KNOWN[d], .5) if told else e; end = max(e[-1] - NOW[d[-1]], .5) if told else e[-1]; r = max(j[-1] - end - SHIP, 0) - max(j[0] - see[0] - SHIP, 0); u = []
    disc = (e - see) if told else (t - e)
    for q in range(len(d) - 1):
        i = d[q]; yrs = max((M.days[d[-1]] - M.days[i]).days, 1) / 365; u.append(float(share("pull", (F1[0], F1[1] + (disc[q] if fixed else 0), F1[2]), i, j[q], see[q], yrs)[0]))
    h = []
    for s0 in range(5):
        a = 0.
        for q in range(len(d) - 1):
            k = q - 1
            if k == 0 or (k > 0 and k % 5 == s0): r -= 2 * FEE * abs(u[k] - a) / 5; a = u[k]
            r += a * ((e[q + 1] - e[q]) - (j[q + 1] - j[q])) / 5; h.append(a)
        r -= 2 * FEE * a / 5
    return (r, np.mean(h)) if hold else r
X = np.ones((1, len(M.days)))
for lab, (k, told, b) in GROUPS.items():
    cs = pick(k); N = [c[1] for c in cs]; K = np.array([W.run(X, c, {"K": S["Kirk"]}, told)["K"][0] for c in cs]); o, hold = map(np.array, zip(*[one(c, told, False, True) for c in cs])); f, h2 = map(np.array, zip(*[one(c, told, True, True) for c in cs]))
    print(f"{lab}: Kirk {K.mean():.2f}/{down(K):.2f} | as run {o.mean():.2f}/{down(o):.2f}, held {hold.mean():.2f} | target moved {f.mean():.2f}/{down(f):.2f}, held {h2.mean():.2f} | moved - Kirk average {ci(f, K, mean, b)}, downside {ci(f, K, down, b)}")
    if k == "LNG": z = np.array(N) != "2023-05"; print(f"   less May 2023: Kirk {K[z].mean():.2f}/{down(K[z]):.2f}, pull-back {f[z].mean():.2f}/{down(f[z]):.2f}")

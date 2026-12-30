"""Step 41b, added after seeing 41: longer blocks of days, and the fair picture of what each side earned."""
import sys
from run_step41_smarter import *
if sys.argv[1] == "rule":
    from run_step5 import go
    r = table(); r = r[r.group != "LNG"].reset_index(drop=True); q = go(lag=1).set_index("cargo"); q.index = q.index.astype(str); q = q.loc[r.cargo.astype(str)]
    on = ((q.vol * .5 >= 1) & ((q.gap0 - 1.2).abs() < q.vol * .5)).values; print("rule on", on.sum(), "crisis", (on & (r.group == "crisis")).sum(), "check Kirk", np.allclose(q["two weekly"], r.Kirk, atol=.02))
    r["rule"] = np.where(on, r.Kirk, r["rolling"]); r["rulelock"] = np.where(on, r.Kirk, r["lock"])
    for n, z in (("all", r), ("calm", r[r.group == "calm"]), ("crisis", r[r.group == "crisis"])): print(n, "rule minus rolling", ci(z, "rule", "rolling", mean, 6), "| rule(lock) minus lock", ci(z, "rulelock", "lock", mean, 6))
    print(r.groupby("group")[["Kirk", "rolling"]].agg(["mean", "sum"]).round(3))
else:
    b = int(sys.argv[1]); r = table(); r = r[r.group != "LNG"].reset_index(drop=True); tl = T.attach_prices(T.all_cargoes(), P); cr = r.group.values == "crisis"
    X = signs(np.random.default_rng(5), 4001, len(M.days), b); k = F.simulate(M, tl, len(X), lag=1, fee=FEE, kinds={"w": ("two", "weekly")}, flips=X)["w"][:, cr].mean(1); s = rolling_sim(tl, X)[:, cr].mean(1); D = k - s
    print(b, "days: as high %.1f%%, 90%%" % (100 * np.mean(D[1:] >= D[0])), np.percentile(D[1:], [5, 95]).round(2), "median Kirk %.2f rolling %.2f" % (np.median(k[1:]), np.median(s[1:])), "rolling this low %.1f%%" % (100 * np.mean(s[1:] <= s[0])))
    lo = s[1:] <= s[0] + .1; print("   where rolling earned as little as it really did (+0.10): n", lo.sum(), "mean lead %.2f, as high %.0f%%" % (D[1:][lo].mean(), 100 * np.mean(D[1:][lo] >= D[0])))

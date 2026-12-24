"""Step 17: the $1 rule from the simulated map, tried on the real cargoes.
Rule: weekly two-market hedge if the expected three-month swing is at least X and the gap is within one swing of shipping; otherwise the lock.
X = $1 comes from step 16's simulation (break-even near $1), not from fitting these cargoes; the real cargoes were tabulated in the same run."""
import numpy as np, pandas as pd
from lnghedge import hedges as H
from run_step5 import go
from concurrent.futures import ThreadPoolExecutor
f = lambda d: f"{d.mean():.2f} {H.bootstrap_diff(0*d, d).round(2)}"
l5 = lambda v: np.sort(v)[:max(1, round(.05*len(v)))].mean()
for lag in (0, 1):
    r = go(lag=lag); m = r.gap0 - 1.2; sw = r.vol * .5; two, lock = r["two weekly"], r["lock"]; calm = ~r.cargo.between("2021-10", "2023-06")
    print("lag", lag, "| lock: avg %.2f worst5 %.2f | always weekly: avg %.2f worst5 %.2f" % (lock.mean(), l5(lock), two.mean(), l5(two)))
    for X in (.5, .75, 1, 1.5, 2, 3):
        on = (sw >= X) & (m.abs() < sw); s = two.where(on, lock)
        print(f"  X={X}: weekly on {on.sum()} cargoes ({(on & calm).sum()} outside Oct 2021 to Jun 2023); rule avg {s.mean():.2f}, worst5 {l5(s):.2f}; minus lock {f(s-lock)}; minus always weekly {f(s-two)}; outside crisis minus lock {f((s-lock)[calm])}, minus always weekly {f((s-two)[calm])}")
    on = (sw >= 1) & (m.abs() < sw); d = two - lock
    print("  gain where rule says weekly %.2f (%d better of %d), where it says lock %.2f (%d better of %d)" % (d[on].mean(), (d[on] > 0).sum(), on.sum(), d[~on].mean(), (d[~on] > 0).sum(), (~on).sum())); print("  outside crisis: on %.2f (%d of %d), off %.2f" % (d[on & calm].mean(), (d[on & calm] > 0).sum(), (on & calm).sum(), d[~on & calm].mean()), "| off, dropping the worst cargo %.2f" % np.sort(d[~on])[1:].mean())

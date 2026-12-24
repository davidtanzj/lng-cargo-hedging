"""Committing on day one against waiting, as total cash.

Commit: pick the better region now and sell that price forward.
Wait:   sell Europe forward, keep the right to switch to Asia, and hedge that right with futures.
Written from the sales and trades themselves, to check the shortcut N = P + F - C used everywhere else."""
import numpy as np


def cash_both_ways(M, d, j, e, rule, freq, ship=1.2, fee=.025, lag=1):
    """Cash per MMBtu from waiting and from committing. d: day rows; j, e: Asian and European prices."""
    steps = range(5) if freq == "weekly" else (0,); wait = []
    for s0 in steps:
        a = b = cash = 0.
        for q in range(len(d) - 1):
            k = q - lag
            if k == 0 or (k > 0 and freq == "weekly" and k % 5 == s0):
                y = max((M.days[d[-1]] - M.days[d[k]]).days, 1) / 365; x, z = rule(M, d[k], j[k], e[k], ship, y)
                cash += (x - a) * j[q] - (z - b) * e[q] - fee * (abs(x - a) + abs(z - b)); a, b = x, z     # sell JKM, buy Europe
        cash += -a * j[-1] + b * e[-1] - fee * (abs(a) + abs(b))                                         # close both
        cash += e[0] - e[-1] + max(j[-1] - ship, e[-1])                                                  # Europe sold forward, then the better sale
        wait.append(cash)
    return np.mean(wait), max(j[0] - ship, e[0])

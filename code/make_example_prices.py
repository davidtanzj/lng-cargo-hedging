"""Made-up prices in the format the code expects, so everything can be run without a Bloomberg licence.
They share nothing with real prices except the layout. Results from them mean nothing."""
import os
import numpy as np
import pandas as pd
from lnghedge.calendar import jkm_last_trade, ttf_last_trade

DATA = os.environ.get("LNG_DATA", os.path.join(os.path.dirname(os.path.abspath(__file__)), "../data")) + "/"
if __name__ == "__main__":
    out = DATA + "clean/prices_by_delivery.csv"
    if os.path.exists(out):
        raise SystemExit("A price file is already there. Nothing was written.")
    rng = np.random.default_rng(0); days = pd.bdate_range("2016-01-01", "2026-12-31"); z = rng.standard_normal((3, len(days)))
    gas = np.zeros(len(days)); gap = np.zeros(len(days))
    for i in range(1, len(days)):
        gas[i], gap[i] = .998 * gas[i-1] + .025 * z[0, i], .97 * gap[i-1] + .02 * z[1, i]
    rows = []
    for i, d in enumerate(days):
        for k in range(1, 9):
            m = d.to_period("M") + k
            t = 9 * np.exp(gas[i]); j = t * 1.08 * np.exp(gap[i])
            rows.append((d, str(m), j if d <= jkm_last_trade(m) else np.nan, t if d <= ttf_last_trade(m) else np.nan, t - .4 + .05 * z[2, i] if d >= pd.Timestamp("2022-12-05") and k < 7 else np.nan))
    os.makedirs(DATA + "clean", exist_ok=True)
    pd.DataFrame(rows, columns=["date", "delivery", "jkm", "ttf", "eulng"]).to_csv(out, index=False)
    print("Example prices written to", os.path.abspath(out))

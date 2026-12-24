"""Step 1: load the Bloomberg exports and rebuild prices by delivery month.

Bloomberg gives "generic" series: ASIA1 is always the nearest JKM contract, so on roll day it
jumps from one delivery month to the next. A cargo is priced on a fixed delivery month, so we
re-label every generic price with the month it actually belonged to on that day.

Output (one row per date and delivery month), all in USD per MMBtu except where named:
    jkm      NYMEX JKM futures (Asia)
    ttf_eur  ICE TTF futures in EUR per MWh, as exported
    ttf      TTF converted to USD per MMBtu with the ECB EUR/USD rate
    eulng      ICE NWE LNG futures (European LNG, from Dec 2022 only)
The raw files are private Bloomberg data and must never be committed to a public repository.
"""
import re
from pathlib import Path

import numpy as np
import openpyxl
import pandas as pd

from .calendar import front_month

MMBTU_PER_MWH = 3.412142
GENERICS = {"ASIA": 8, "EUGAS": 8, "EULNG": 6}


def read_export(path):
    """Read one Bloomberg history export: ticker in B1, headers in row 7, data from row 8."""
    rows = list(openpyxl.load_workbook(path, read_only=True, data_only=True).active.values)
    head = [str(h) for h in rows[6]]
    df = pd.DataFrame([r[: len(head)] for r in rows[7:]], columns=head)
    df.index = pd.to_datetime(df.iloc[:, 0], errors="coerce")
    df = df[df.index.notna()].sort_index()
    df = df[~df.index.duplicated(keep="last")]
    out = pd.DataFrame({"price": pd.to_numeric(df.iloc[:, 1], errors="coerce")})
    for col in ("OPEN_INT", "PX_VOLUME"):
        if col in head:
            out[col.lower()] = pd.to_numeric(df[col], errors="coerce")
    return rows[0][1], out


def file_index(folder):
    idx = {}
    for line in open(Path(folder) / "FILE_INDEX.md"):
        m = re.match(r"\| (\w+) \| (LNG_\w+)", line)
        if m and m[1] not in idx:
            idx[m[1]] = Path(folder) / f"{m[2]}.xlsx"
    return idx


def load_generics(folder):
    """All generic series by date (wide table), plus open interest where exported."""
    prices, oi = {}, {}
    for name, path in file_index(folder).items():
        _, df = read_export(path)
        prices[name] = df["price"].dropna()
        if "open_int" in df:
            oi[name] = df["open_int"]
    return pd.DataFrame(prices), pd.DataFrame(oi)


def load_eurusd(path):
    f = pd.read_csv(path, usecols=["TIME_PERIOD", "OBS_VALUE"])
    return pd.Series(f.OBS_VALUE.values, pd.to_datetime(f.TIME_PERIOD), name="eurusd").sort_index()


def by_delivery(generics, market):
    """Re-label generic prices for one market by delivery month (long format)."""
    n = GENERICS[market]
    cols = [f"{market}{i}" for i in range(1, n + 1)]
    wide = generics[cols].dropna(how="all")
    front = front_month(market, wide.index)
    parts = []
    for i, c in enumerate(cols):
        s = wide[c].dropna()
        parts.append(pd.DataFrame({"date": s.index, "delivery": front[wide.index.get_indexer(s.index)] + i,
                                   "price": s.values, "generic": i + 1}))
    return pd.concat(parts, ignore_index=True)


def build_panel(folder, eurusd_path):
    """Long table: date x delivery month with jkm, ttf (USD/MMBtu), ttf_eur, eulng, eurusd."""
    gen, _ = load_generics(folder)
    fx = load_eurusd(eurusd_path)
    out = None
    for market, name in (("ASIA", "jkm"), ("EUGAS", "ttf_eur"), ("EULNG", "eulng")):
        d = by_delivery(gen, market).rename(columns={"price": name, "generic": f"{name}_n"})
        out = d if out is None else out.merge(d, on=["date", "delivery"], how="outer")
    # ECB rate is fixed at 14:15 CET, a few hours before the TTF settlement; carry the last fix forward.
    fx_on = fx.reindex(fx.index.union(out.date.unique())).ffill()
    out["eurusd"] = fx_on.reindex(out.date).values
    out["ttf"] = out.ttf_eur * out.eurusd / MMBTU_PER_MWH
    return out.sort_values(["date", "delivery"]).reset_index(drop=True)


def roll_check(generics, market):
    """How well the calendar explains the roll: on each roll day predicted by the calendar,
    yesterday's generic-2 should continue into today's generic-1. Returns share of roll days
    where 'continue' beats 'no roll' (log-distance)."""
    from .calendar import front_month as fm
    cols = [f"{market}{i}" for i in range(1, GENERICS[market] + 1)]
    w = np.log(generics[cols].dropna())
    f = fm(market, w.index)
    roll = np.r_[False, f[1:] != f[:-1]]
    a = w.values
    t = np.where(roll)[0]
    cont = np.abs(a[t, :-1] - a[t - 1, 1:]).sum(1)
    stay = np.abs(a[t, :-1] - a[t - 1, :-1]).sum(1)
    return float((cont < stay).mean()), len(t)


def ship_rate(folder):
    """Weekly one-year LNG carrier hire (SHIPHIRE), USD per day."""
    _, df = read_export(file_index(folder)["SHIPHIRE"])
    return df["price"].dropna()

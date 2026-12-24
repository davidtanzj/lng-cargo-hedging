"""Step 2: one timeline per cargo.

A cargo is named by its Europe delivery month E. Working backwards from loading:

    hedge start S  = deadline minus h months (h = 1, 2, 3 or 6)
    deadline D     = the last trading day before JKM's price averaging starts for the Asian arrival
                     month A, i.e. the 15th of month A-2. The destination is fixed here. After D the
                     JKM contract is partly an average of past days, so it stops being a live price.
    loading L      = first business day of month E (US Gulf)
    Europe arrival = L + 12 days  -> month E          (Sabine Pass to NW Europe, distance-based estimate)
    Asia arrival   = L + 34 days  -> usually month E+1 (via the Cape of Good Hope, EIA)
                     L + 20 days via Panama (EIA) is the robustness case: month E, and so a
                     deadline one month earlier.

Every hedge closes on D. The Europe leg uses TTF (or EULNG) for month E, the Asia leg JKM for the
Asian arrival month, so the two legs can sit in different delivery months.
"""
import pandas as pd

from .calendar import jkm_last_trade, ttf_last_trade, _bday

VOYAGE_DAYS = {"europe": 12, "asia_cape": 34, "asia_panama": 20}


def cargo_timeline(E, h=3, route="asia_cape"):
    E = pd.Period(E, freq="M")
    L = _bday(E.to_timestamp(), 0, "forward")
    eu, asia = L + pd.Timedelta(days=VOYAGE_DAYS["europe"]), L + pd.Timedelta(days=VOYAGE_DAYS[route])
    A = asia.to_period("M")
    D = jkm_last_trade(A - 1)  # averaging for A opens the next business day
    S = _bday(D - pd.DateOffset(months=h), 0, "backward")
    return {"cargo": str(E), "hedge_start": S.date(), "deadline": D.date(), "loading": L.date(),
            "europe_arrival": eu.date(), "asia_arrival": asia.date(),
            "europe_month": str(E), "asia_month": str(A),
            "ttf_expiry": ttf_last_trade(E).date(), "jkm_expiry": jkm_last_trade(A).date(),
            "hedge_months": h, "route": route}


def all_cargoes(first="2019-04", last=None, h=3, route="asia_cape", data_end="2026-12-31"):
    """Every cargo whose deadline has passed by data_end."""
    last = last or pd.Timestamp(data_end).to_period("M") + 1
    rows = [cargo_timeline(E, h, route) for E in pd.period_range(first, last, freq="M")]
    df = pd.DataFrame(rows)
    return df[pd.to_datetime(df.deadline) <= pd.Timestamp(data_end)].reset_index(drop=True)


def attach_prices(tl, panel):
    """Add JKM (Asia month), TTF and EULNG (Europe month) on the hedge start and the deadline.

    NYMEX has no price on US holidays. If either date falls on one, use the last earlier day when
    both markets had prices, so no later information leaks in. The two dates are updated to match.
    EULNG for month E is already partly averaged on the deadline: don't read it as a live price there.
    """
    p = panel.copy()
    p["delivery"] = p.delivery.astype(str)
    both = pd.DatetimeIndex(sorted(p.dropna(subset=["jkm", "ttf"]).date.unique()))
    tl = tl.copy()
    for when in ("hedge_start", "deadline"):
        d = pd.to_datetime(tl[when])
        moved = both[both.searchsorted(d, side="right") - 1]
        assert (d.values - moved.values).max() <= pd.Timedelta(days=5)
        tl[when] = moved.date
    key = p.set_index(["date", "delivery"])
    out = tl.copy()
    for when in ("hedge_start", "deadline"):
        d = pd.to_datetime(out[when])
        j = key.reindex(list(zip(d, out.asia_month)))
        e = key.reindex(list(zip(d, out.europe_month)))
        out[f"jkm_{when}"] = j.jkm.values
        out[f"ttf_{when}"] = e.ttf.values
        out[f"eulng_{when}"] = e.eulng.values
    return out

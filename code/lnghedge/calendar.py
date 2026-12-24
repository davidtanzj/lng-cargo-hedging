"""Contract calendars: which delivery month a generic future (ASIA1, EUGAS1, ...) points at on a given day.

JKM (NYMEX ASIA): the contract for delivery month M stops trading on the 15th of month M-1
(previous business day if the 15th is a holiday or weekend). Checked in the data: the generic
series rolls on the first business day after the 15th in 94 of 108 months.

TTF (ICE EUGAS) and the ICE NWE LNG contract (EULNG): the contract for month M stops trading two
UK business days before the first day of M. This fits the data on average but less cleanly.
"""
import numpy as np
import pandas as pd
from pandas.tseries.holiday import AbstractHolidayCalendar, Holiday, GoodFriday, EasterMonday


class UKHolidays(AbstractHolidayCalendar):
    rules = [Holiday("NewYear", month=1, day=1), GoodFriday, EasterMonday,
             Holiday("Christmas", month=12, day=25), Holiday("BoxingDay", month=12, day=26)]


HOLIDAYS = UKHolidays().holidays("2014", "2030").values.astype("datetime64[D]")


def _bday(d, offset=0, roll="backward"):
    return pd.Timestamp(np.busday_offset(np.datetime64(d, "D"), offset, roll=roll, holidays=HOLIDAYS))


def jkm_last_trade(month: pd.Period) -> pd.Timestamp:
    """Last trading day of the JKM contract for delivery month `month`."""
    return _bday((month - 1).to_timestamp() + pd.Timedelta(days=14), 0, "backward")


def ttf_last_trade(month: pd.Period) -> pd.Timestamp:
    """Last trading day of the TTF (and EULNG) contract for delivery month `month`."""
    return _bday(month.to_timestamp(), -2, "forward")


LAST_TRADE = {"ASIA": jkm_last_trade, "EUGAS": ttf_last_trade, "EULNG": ttf_last_trade, "EULNGB": jkm_last_trade}


def front_month(market: str, dates: pd.DatetimeIndex) -> pd.PeriodIndex:
    """Delivery month of the generic-1 contract on each date (first contract not yet expired)."""
    months = pd.period_range("2015-01", "2029-12", freq="M")
    ltd = np.array([LAST_TRADE[market](m).to_datetime64() for m in months])
    i = np.searchsorted(ltd, dates.values, side="left")
    return pd.PeriodIndex(months[i], freq="M")

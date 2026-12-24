import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import os
DATA = os.environ.get("LNG_DATA", os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../data")) + "/"
import pandas as pd
from lnghedge import timeline as T
from lnghedge.calendar import jkm_last_trade

PANEL = DATA + "clean/prices_by_delivery.csv"


def test_timelines():
    P = pd.read_csv(PANEL, parse_dates=["date"])
    for route in ("asia_cape", "asia_panama"):
        for h in (1, 2, 3, 6):
            t = T.attach_prices(T.all_cargoes(h=h, route=route), P)
            assert (t.hedge_start < t.deadline).all() and (t.deadline < t.loading).all()
            assert (t.deadline <= t.ttf_expiry).all() and (t.deadline <= t.jkm_expiry).all()
            assert t.filter(regex="^(jkm|ttf)_(hedge|dead)").notna().all().all()
            opens = [jkm_last_trade(pd.Period(a) - 1).date() for a in t.asia_month]
            assert (t.deadline <= pd.Series(opens)).all()  # JKM averaging hasn't started

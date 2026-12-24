import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import pandas as pd
from lnghedge import hedges as H


def test_lock_is_a_floor():
    """When the gap is locked, the result must equal max(ship - final gap, 0) minus fees."""
    g1 = np.linspace(-5, 9, 57)
    tl = pd.DataFrame({"cargo": "x", "hedge_start": 0, "deadline": 0, "jkm_hedge_start": 12.4,
                       "ttf_hedge_start": 10.0, "jkm_deadline": 10 + g1, "ttf_deadline": 10.0})
    r = H.score_cargoes(tl)
    assert np.allclose(r["lock"], np.maximum(1.2 - g1, 0) - 0.10)
    assert np.allclose(r["none"], np.maximum(g1 - 1.2, 0) - 1.2)


def test_nothing_to_lock():
    tl = pd.DataFrame({"cargo": ["x"], "hedge_start": 0, "deadline": 0, "jkm_hedge_start": 11.0,
                       "ttf_hedge_start": 10.0, "jkm_deadline": 14.0, "ttf_deadline": 10.0})
    r = H.score_cargoes(tl)
    assert np.isclose(r["lock"][0], 2.8) and np.isclose(r["none"][0], 2.8)

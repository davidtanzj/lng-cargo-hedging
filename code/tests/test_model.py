import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import pandas as pd
from lnghedge import model as M


def test_known_values():
    d, v = M.gap_option(1.20, 1.20, 2.0, 0.25)      # at the money, $1 spread
    assert np.isclose(d, 0.5) and np.isclose(v, 1 / np.sqrt(2 * np.pi))
    assert np.isclose(M.gap_option(1.80, 1.20, 2.0, 0.25)[0], 0.7257, atol=1e-4)
    assert np.isclose(M.gap_option(3.0, 1.2, 0, 0.25)[1], 1.8)


def test_delta_is_slope_and_simulation_agrees():
    up, dn = M.gap_option(1.81, 1.2, 2, .25)[1], M.gap_option(1.79, 1.2, 2, .25)[1]
    assert np.isclose((up - dn) / .02, M.gap_option(1.8, 1.2, 2, .25)[0], atol=1e-4)
    x = 1.8 + np.random.default_rng(0).normal(size=1_000_000)
    assert np.isclose(np.maximum(x - 1.2, 0).mean(), M.gap_option(1.8, 1.2, 2, .25)[1], atol=.005)


def test_vol_uses_no_future_data():
    w = pd.Series(np.random.default_rng(1).normal(size=400))
    a = M.gap_vol(w); w2 = w.copy(); w2[300:] = 99
    assert np.allclose(a[:300].dropna(), M.gap_vol(w2)[:300].dropna())

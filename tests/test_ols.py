import sys
from pathlib import Path

import numpy as np
import statsmodels.api as sm

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from common import simulate_ols
from ols import add_intercept, ols


def test_ols_matches_statsmodels():
    X, y, _ = simulate_ols(seed=1)
    ours = ols(add_intercept(X), y)
    pkg = sm.OLS(y, sm.add_constant(X)).fit()
    np.testing.assert_allclose(ours["beta"], pkg.params, rtol=1e-10, atol=1e-10)


def test_ols_recovers_truth_approximately():
    X, y, beta_true = simulate_ols(n=2000, sigma=0.5, seed=2)
    ours = ols(add_intercept(X), y)
    np.testing.assert_allclose(ours["beta"], beta_true, rtol=0.05, atol=0.05)


def test_ols_r2_between_0_and_1():
    X, y, _ = simulate_ols(seed=3)
    ours = ols(add_intercept(X), y)
    assert 0.0 <= ours["r2"] <= 1.0

import sys
from pathlib import Path

import numpy as np
from sklearn.linear_model import Ridge

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from common import simulate_penalized
from ols import add_intercept, ols
from penalized import ridge


def test_ridge_matches_sklearn():
    lam = 10.0
    X, y, _ = simulate_penalized(seed=1)
    ours = ridge(add_intercept(X), y, lam=lam)
    model = Ridge(alpha=lam, fit_intercept=True).fit(X, y)
    pkg = np.r_[model.intercept_, model.coef_.ravel()]
    np.testing.assert_allclose(ours["beta"], pkg, rtol=1e-10, atol=1e-10)


def test_ridge_shrinks_slope_vs_ols():
    lam = 50.0
    X, y, _ = simulate_penalized(seed=2)
    ols_fit = ols(add_intercept(X), y)
    ridge_fit = ridge(add_intercept(X), y, lam=lam)
    # slope should be closer to 0 under stronger penalty
    assert abs(ridge_fit["beta"][1]) < abs(ols_fit["beta"][1])


def test_ridge_lambda_zero_matches_ols():
    X, y, _ = simulate_penalized(seed=3)
    ols_fit = ols(add_intercept(X), y)
    ridge_fit = ridge(add_intercept(X), y, lam=0.0)
    np.testing.assert_allclose(ridge_fit["beta"], ols_fit["beta"], rtol=1e-10, atol=1e-10)

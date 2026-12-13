import sys
from pathlib import Path

import numpy as np
import statsmodels.api as sm

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from common import simulate_poisson
from ols import add_intercept
from poisson import poisson


def test_poisson_matches_statsmodels():
    X, y, _ = simulate_poisson(seed=1)
    ours = poisson(add_intercept(X), y)
    pkg = sm.GLM(y, sm.add_constant(X), family=sm.families.Poisson()).fit()
    np.testing.assert_allclose(ours["beta"], pkg.params, rtol=1e-8, atol=1e-8)


def test_poisson_converges():
    X, y, _ = simulate_poisson(seed=2)
    ours = poisson(add_intercept(X), y)
    assert ours["converged"]
    assert ours["n_iter"] < 50


def test_poisson_fitted_positive():
    X, y, _ = simulate_poisson(seed=3)
    ours = poisson(add_intercept(X), y)
    assert np.all(ours["fitted"] > 0)

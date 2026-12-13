import sys
from pathlib import Path

import numpy as np
import statsmodels.api as sm

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from common import simulate_logistic
from ols import add_intercept
from logit import logit


def test_logit_matches_statsmodels():
    X, y, _ = simulate_logistic(seed=1)
    ours = logit(add_intercept(X), y)
    pkg = sm.Logit(y, sm.add_constant(X)).fit(disp=False)
    np.testing.assert_allclose(ours["beta"], pkg.params, rtol=1e-8, atol=1e-8)


def test_logit_converges():
    X, y, _ = simulate_logistic(seed=2)
    ours = logit(add_intercept(X), y)
    assert ours["converged"]
    assert ours["n_iter"] < 50


def test_logit_fitted_are_probabilities():
    X, y, _ = simulate_logistic(seed=3)
    ours = logit(add_intercept(X), y)
    assert np.all(ours["fitted"] > 0) and np.all(ours["fitted"] < 1)

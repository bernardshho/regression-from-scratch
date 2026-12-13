import numpy as np


def simulate_ols(n=100, beta=(1.5, 0.8), sigma=1.2, x_range=(0.0, 10.0), seed=0):
    """
    2D OLS data: one x, one y.

        y = beta0 + beta1 * x + epsilon
        epsilon ~ N(0, sigma^2)

    Returns:
        X: (n, 1) feature matrix (no intercept column)
        y: (n,) outcomes
        beta_true: (2,) = [beta0, beta1]
    """
    rng = np.random.default_rng(seed)
    beta_true = np.asarray(beta, dtype=float).ravel()
    assert beta_true.size == 2, "2D OLS expects beta = (intercept, slope)"

    x = rng.uniform(x_range[0], x_range[1], size=n)
    eps = rng.normal(0.0, sigma, size=n)
    y = beta_true[0] + beta_true[1] * x + eps

    X = x.reshape(-1, 1)
    return X, y, beta_true


def simulate_logistic(n=200, beta=(-2.0, 0.6), x_range=(0.0, 10.0), seed=0):
    """
    2D logistic data: one x, binary y.

        P(y=1|x) = sigmoid(beta0 + beta1 * x)
        y ~ Bernoulli(p)

    Returns:
        X: (n, 1) feature matrix (no intercept column)
        y: (n,) binary outcomes
        beta_true: (2,) = [beta0, beta1]
    """
    rng = np.random.default_rng(seed)
    beta_true = np.asarray(beta, dtype=float).ravel()
    assert beta_true.size == 2, "2D logit expects beta = (intercept, slope)"

    x = rng.uniform(x_range[0], x_range[1], size=n)
    eta = beta_true[0] + beta_true[1] * x
    # stable sigmoid
    p = np.where(eta >= 0, 1 / (1 + np.exp(-eta)), np.exp(eta) / (1 + np.exp(eta)))
    y = rng.binomial(1, p).astype(float)

    X = x.reshape(-1, 1)
    return X, y, beta_true


def simulate_poisson(n=200, beta=(0.5, 0.25), x_range=(0.0, 8.0), seed=0):
    """
    2D Poisson data: one x, count y.

        μ = exp(beta0 + beta1 * x)
        y ~ Poisson(μ)

    Returns:
        X: (n, 1), y: (n,) counts, beta_true: (2,)
    """
    rng = np.random.default_rng(seed)
    beta_true = np.asarray(beta, dtype=float).ravel()
    assert beta_true.size == 2, "2D Poisson expects beta = (intercept, slope)"

    x = rng.uniform(x_range[0], x_range[1], size=n)
    eta = np.clip(beta_true[0] + beta_true[1] * x, -20, 20)
    mu = np.exp(eta)
    y = rng.poisson(mu).astype(float)

    X = x.reshape(-1, 1)
    return X, y, beta_true


def simulate_penalized(n=100, beta=(1.5, 0.8), sigma=1.2, x_range=(0.0, 10.0), seed=0):
    """
    2D data for ridge (same Gaussian setup as OLS).

    Ridge changes the estimator, not the data-generating process.
    """
    return simulate_ols(n=n, beta=beta, sigma=sigma, x_range=x_range, seed=seed)

"""Cursor used to generate code and walk through - i manually understood each line and added comments to understand implementation"""

import numpy as np


def simulate_ols(n, beta, sigma, x_range, seed):
    """
    2D OLS data: one x, one y.

        y = beta0 + beta1 * x + epsilon
        epsilon ~ N(0, sigma^2)

    Returns:
        X: (n, 1) feature matrix (no intercept column)
        y: (n,) outcomes
        beta_true: (2,) = [beta0, beta1]
    """
    # randomize number
    rng = np.random.default_rng(seed)
    beta_true = np.asarray(beta, dtype=float).ravel()
    assert beta_true.size == 2, "2D OLS expects beta = (intercept, slope)"

    # draw values from a random uniform
    x = rng.uniform(x_range[0], x_range[1], size=n)
    # draw values from a normal distribution
    eps = rng.normal(0.0, sigma, size=n)
    # calculate y from the random x's
    y = beta_true[0] + beta_true[1] * x + eps

    X = x.reshape(-1, 1)
    return X, y, beta_true


def simulate_logistic(n, beta, x_range, seed):
    """
    2D logistic data: one x, binary y.

        P(y=1|x) = sigmoid(beta0 + beta1 * x)
        y ~ Bernoulli(p)

    Returns:
        X: (n, 1) feature matrix (no intercept column)
        y: (n,) binary outcomes
        beta_true: (2,) = [beta0, beta1]
    """
    # set the random number generator
    rng = np.random.default_rng(seed)
    beta_true = np.asarray(beta, dtype=float).ravel()
    assert beta_true.size == 2, "2D logit expects beta = (intercept, slope)"

    # draw x values from a uniform distribution
    x = rng.uniform(x_range[0], x_range[1], size=n)
    # calculate the log-odds from the true coefficients
    eta = beta_true[0] + beta_true[1] * x
    # transform the log-odds into probabilities with the sigmoid
    p = np.where(eta >= 0, 1 / (1 + np.exp(-eta)), np.exp(eta) / (1 + np.exp(eta)))
    # draw each binary y value from a Bernoulli distribution
    y = rng.binomial(1, p).astype(float)

    # reshape x into a one-column feature matrix
    X = x.reshape(-1, 1)
    return X, y, beta_true


def simulate_poisson(n, beta, x_range, seed):
    """
    2D Poisson data: one x, count y.

        μ = exp(beta0 + beta1 * x)
        y ~ Poisson(μ)

    Returns:
        X: (n, 1), y: (n,) counts, beta_true: (2,)
    """
    # set the random number generator
    rng = np.random.default_rng(seed)
    beta_true = np.asarray(beta, dtype=float).ravel()
    assert beta_true.size == 2, "2D Poisson expects beta = (intercept, slope)"

    # draw x values from a uniform distribution
    x = rng.uniform(x_range[0], x_range[1], size=n)
    # calculate the log of the expected count from the true coefficients
    eta = np.clip(beta_true[0] + beta_true[1] * x, -20, 20)
    # transform the log expected count into the expected count
    mu = np.exp(eta)
    # draw each y count from a Poisson distribution
    y = rng.poisson(mu).astype(float)

    # reshape x into a one-column feature matrix
    X = x.reshape(-1, 1)
    return X, y, beta_true


def simulate_penalized(n, beta, sigma, x_range, seed):
    """
    2D data for ridge (same Gaussian setup as OLS).

    Ridge changes the estimator, not the data-generating process.
    """
    return simulate_ols(n=n, beta=beta, sigma=sigma, x_range=x_range, seed=seed)

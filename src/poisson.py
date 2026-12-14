"""Cursor used to walk through code and get skeleton up, I manually filled in what was needed and commented per line to understand implementation"""

import numpy as np
from scipy import stats


def poisson(X, y, max_iter=50, tol=1e-8):
    """
    Poisson regression by hand (IRLS / Newton–Raphson).

    Not closed form. Log link:

        μ = E[y|x] = exp(X β)
        ℓ(β) = Σ [ y η - exp(η) - log(y!) ]   with η = X β

    Newton / IRLS update:

        η = X β
        μ = exp(η)
        W = diag(μ)
        Δβ = (Xᵀ W X)^{-1} Xᵀ (y - μ)
        β ← β + Δβ

    Stop when ||Δβ|| < tol.
    """
    # convert inputs to NumPy arrays and flatten y to one dimension
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float).ravel()

    n, p = X.shape

    # initialize the intercept at log(mean(y)) and the slopes at zero
    betas = np.zeros(p)
    betas[0] = np.log(y.mean())
    history = []

    # cap the iterations in case the algorithm does not converge
    for it in range(max_iter):
        # calculate the current log-mean and predicted mean count
        eta = X @ betas
        mu = np.exp(eta)

        # calculate one IRLS weight per observation
        W = np.diag(mu)
        resid = y - mu

        # calculate the log-likelihood gradient and Fisher information
        score = X.T @ resid
        XtWX = X.T @ W @ X

        # calculate the Newton step and update the coefficients
        XtWX_inv = np.linalg.inv(XtWX)
        delta_beta = XtWX_inv @ score
        betas = betas + delta_beta

        # stop when the coefficients stop changing
        step_norm = np.linalg.norm(delta_beta)
        history.append(step_norm)
        if step_norm < tol:
            break

    # use the final coefficients to calculate the fitted means and covariance
    eta = X @ betas
    mu = np.exp(eta)
    W = np.diag(mu)
    XtWX = X.T @ W @ X
    XtWX_inv = np.linalg.inv(XtWX)

    # asymptotic Cov(β) ≈ (Xᵀ W X)^{-1}
    cov = XtWX_inv
    se = np.sqrt(np.diag(cov))
    z_stats = betas / se
    p_values = 2 * (1 - stats.norm.cdf(np.abs(z_stats)))

    # log-likelihood up to constant (-log y!)
    loglik = np.sum(y * eta - mu)

    return {
        "beta": betas,
        "fitted": mu,
        "linear_predictor": eta,
        "cov": cov,
        "se": se,
        "z": z_stats,
        "p_values": p_values,
        "loglik": loglik,
        "n_iter": len(history),
        "converged": history[-1] < tol if history else False,
        "n": n,
        "n_features": p,
    }


def interpret_poisson(out, names=None):
    """Print interpretations: β on log-mean scale; exp(β) = rate ratio."""
    betas = np.asarray(out["beta"], dtype=float).ravel()
    se = np.asarray(out["se"], dtype=float).ravel()
    z = np.asarray(out["z"], dtype=float).ravel()
    p_values = np.asarray(out["p_values"], dtype=float).ravel()

    if names is None:
        names = ["intercept", "slope"] if len(betas) == 2 else (
            ["intercept"] + [f"x{j}" for j in range(1, len(betas))]
        )

    print("Poisson coefficient interpretations")
    print("(β = change in log-mean; exp(β) = multiplicative rate ratio)")
    print("-" * 72)

    for name, b, s, zz, pv in zip(names, betas, se, z, p_values):
        rate_ratio = np.exp(b)
        print(f"{name}:")
        print(f"  beta          = {b:.4f}")
        print(f"  SE            = {s:.4f}")
        print(f"  z             = {zz:.4f}")
        print(f"  p-value       = {pv:.4g}")
        print(f"  rate ratio    = exp(beta) = {rate_ratio:.4f}")

        if name == "intercept":
            print(
                f"  meaning       : when predictors are 0, log(E[y]) = {b:.4f}"
            )
            print(
                f"                 so baseline mean E[y] = exp(beta0) = {rate_ratio:.4f}"
            )
        else:
            direction = "raises" if b > 0 else "lowers"
            print(
                f"  meaning       : +1 unit in this x {direction} log(E[y]) by {abs(b):.4f}"
            )
            print(
                f"                 mean count is multiplied by {rate_ratio:.4f}"
            )
        print()

    print(f"log-likelihood (up to -log y!) = {out['loglik']:.4f}")
    print(f"IRLS iterations = {out['n_iter']}  (converged={out['converged']})")

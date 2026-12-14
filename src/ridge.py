"""Cursor used to walk through code and get skeleton up, I manually filled in what was needed and commented per line to understand implementation"""

import numpy as np


def ridge(X, y, lam=1.0):
    """
    Ridge regression by hand (closed form).

    Minimize:
        ||y - X β||² + λ Σ_{j=1}^{p-1} β_j²

    Intercept β_0 is NOT penalized. With design X = [1 | x's]:

        D = diag(0, 1, 1, ..., 1)
        β̂ = (Xᵀ X + λ D)^{-1} Xᵀ y

    """
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float).ravel()
    n, p = X.shape

    # penalty matrix: 0 for intercept, 1 for every slope
    D = np.eye(p)
    D[0, 0] = 0.0

    # β = (Xᵀ X + λ D)^{-1} Xᵀ y
    # closed form solution for ridge regression
    # WITH a penalization factor for overfitting
    XtX = X.T @ X
    betas = np.linalg.inv(XtX + lam * D) @ (X.T @ y)

    fitted = X @ betas
    residuals = y - fitted
    # residual variance uses effective df ≈ n - tr(H); simple n-p style for display
    df = max(n - p, 1)
    sigma2 = (residuals @ residuals) / df

    return {
        "beta": betas,
        "fitted": fitted,
        "residuals": residuals,
        "sigma2": sigma2,
        "lam": float(lam),
        "n": n,
        "n_features": p,
    }


def interpret_ridge(out, beta_ols, names=None):
    """Compare ridge coefficients with OLS and describe the shrinkage."""
    betas = np.asarray(out["beta"], dtype=float).ravel()
    beta_ols = np.asarray(beta_ols, dtype=float).ravel()

    if names is None:
        names = ["intercept", "slope"] if len(betas) == 2 else (
            ["intercept"] + [f"x{j}" for j in range(1, len(betas))]
        )

    print("Ridge coefficient interpretations")
    print(f"(λ = {out['lam']:.4g}; intercept unpenalized, slopes shrunk toward 0)")
    print("-" * 72)
    for name, b, b_ols in zip(names, betas, beta_ols):
        print(f"{name}:")
        print(f"  ridge beta = {b:.4f}")
        print(f"  OLS beta   = {b_ols:.4f}")
        if name == "intercept":
            print("  meaning    : not penalized, but it can move when the slopes change")
        else:
            shrinkage = abs(b_ols) - abs(b)
            percent = 100 * shrinkage / abs(b_ols) if b_ols != 0 else 0.0
            print(f"  shrinkage toward 0 = {shrinkage:.4f} ({percent:.2f}%)")
            print("  meaning    : the L2 penalty moved this slope toward zero")
        print()
    print(f"sigma2 (rough) = {out['sigma2']:.4f}")

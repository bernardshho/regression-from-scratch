import numpy as np


def ridge(X, y, lam=1.0):
    """
    Ridge regression by hand (closed form).

    Minimize:
        ||y - X β||² + λ Σ_{j=1}^{p-1} β_j²

    Intercept β_0 is NOT penalized. With design X = [1 | x's]:

        D = diag(0, 1, 1, ..., 1)
        β̂ = (Xᵀ X + λ D)^{-1} Xᵀ y

    Why ridge is easier than lasso: one matrix formula, no coordinate descent.
    """
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float).ravel()
    n, p = X.shape

    # penalty matrix: 0 for intercept, 1 for every slope
    D = np.eye(p)
    D[0, 0] = 0.0

    # β = (Xᵀ X + λ D)^{-1} Xᵀ y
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


def interpret_ridge(out, names=None):
    """Print ridge coefficients and the role of λ."""
    betas = np.asarray(out["beta"], dtype=float).ravel()
    if names is None:
        names = ["intercept", "slope"] if len(betas) == 2 else (
            ["intercept"] + [f"x{j}" for j in range(1, len(betas))]
        )

    print("Ridge coefficient interpretations")
    print(f"(λ = {out['lam']:.4g}; intercept unpenalized, slopes shrunk toward 0)")
    print("-" * 72)
    for name, b in zip(names, betas):
        print(f"{name}:")
        print(f"  beta    = {b:.4f}")
        if name == "intercept":
            print("  meaning : fitted mean when predictors are 0 (not shrunk by λ)")
        else:
            print(
                "  meaning : slope after L2 penalty; larger λ ⇒ closer to 0 "
                "(more shrinkage)"
            )
        print()
    print(f"sigma2 (rough) = {out['sigma2']:.4f}")

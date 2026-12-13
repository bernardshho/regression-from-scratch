import numpy as np


def sigmoid(eta):
    """μ = 1 / (1 + e^{-η}), stable for large |η|."""
    eta = np.asarray(eta, dtype=float)
    out = np.empty_like(eta, dtype=float)
    pos = eta >= 0
    out[pos] = 1.0 / (1.0 + np.exp(-eta[pos]))
    exp_eta = np.exp(eta[~pos])
    out[~pos] = exp_eta / (1.0 + exp_eta)
    return out


def logit(X, y, max_iter=50, tol=1e-8):
    """
    Logistic regression by hand (IRLS / Newton–Raphson).

    Not closed form. Maximize Bernoulli log-likelihood:

        P(y=1|x) = μ = sigmoid(X β)
        ℓ(β) = Σ [ y log μ + (1-y) log(1-μ) ]

    Newton update (same as IRLS):

        η = X β
        μ = sigmoid(η)
        W = diag( μ(1-μ) )
        β ← β + (Xᵀ W X)^{-1} Xᵀ (y - μ)

    Args:
        X: (n, p) design matrix (include intercept yourself)
        y: (n,) binary 0/1 outcomes

    Returns:
        dict with beta, fitted (probabilities), linear_predictor, etc.
    """
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float).ravel()
    assert set(np.unique(y)).issubset({0.0, 1.0}), "y must be 0/1"

    n, p = X.shape

    # β^{(0)} — start at zeros (intercept & slopes)
    # β = [β_0, β_1, ..., β_{p-1}]
    betas = np.zeros(p)
    history = []

    for it in range(max_iter):
        # ----------------------------------------------------------
        # Current linear predictor and mean under current β^{(t)}
        #
        #   η_i^{(t)} = x_i^T β^{(t)}
        #   μ_i^{(t)} = sigmoid(η_i^{(t)}) = P(y_i=1 | x_i, β^{(t)})
        # ----------------------------------------------------------
        eta = X @ betas
        mu = sigmoid(eta)
        mu = np.clip(mu, 1e-12, 1 - 1e-12)  # keep μ in (0,1) for logs/weights

        # ----------------------------------------------------------
        # IRLS weight for observation i:
        #
        #   w_i = μ_i (1 - μ_i)
        #
        # Score (gradient of log-likelihood) and Fisher info:
        #
        #   score = ∇ℓ(β)     = X^T (y - μ)
        #   X^T W X           ≈ -Hessian  (curvature)
        # ----------------------------------------------------------
        w = mu * (1.0 - mu)
        W = np.diag(w)                 # full diagonal weight matrix
        resid = y - mu
        score = X.T @ resid            # ∇ℓ(β) = X^T (y - μ)
        XtWX = X.T @ W @ X             # X^T W X written out fully

        # ----------------------------------------------------------
        # Newton / IRLS step for the betas (same style as OLS inv):
        #
        #   Δβ  = (X^T W X)^{-1} X^T (y - μ)
        #       = (X^T W X)^{-1} score
        #
        #   β^{(t+1)} = β^{(t)} + Δβ
        #
        # So each coefficient updates as:
        #   β_j^{(t+1)} = β_j^{(t)} + (Δβ)_j
        # ----------------------------------------------------------
        XtWX_inv = np.linalg.inv(XtWX)
        delta_beta = XtWX_inv @ score   # Δβ
        betas = betas + delta_beta      # β^{(t+1)}

        # ----------------------------------------------------------
        # Stop when betas stop moving:
        #
        #   || β^{(t+1)} - β^{(t)} || = || Δβ || < tol
        #
        # (same idea as |value_{t+1} - value_t| < tol, but on β)
        # ----------------------------------------------------------
        step_norm = np.linalg.norm(delta_beta)
        history.append(step_norm)
        if step_norm < tol:
            break

    eta = X @ betas
    mu = sigmoid(eta)
    mu = np.clip(mu, 1e-12, 1 - 1e-12)
    w = mu * (1.0 - mu)
    W = np.diag(w)
    XtWX = X.T @ W @ X
    XtWX_inv = np.linalg.inv(XtWX)

    # asymptotic Cov(β) ≈ (X'WX)^{-1}
    cov = XtWX_inv
    se = np.sqrt(np.diag(cov))
    z_stats = betas / se
    # normal approx (large-sample Wald)
    from scipy import stats
    p_values = 2 * (1 - stats.norm.cdf(np.abs(z_stats)))

    # log-likelihood
    loglik = np.sum(y * np.log(mu) + (1 - y) * np.log(1 - mu))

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


def interpret_logit(out, names=None):
    """
    Print plain-language interpretations of logit coefficients.

    β is on the log-odds scale; exp(β) is an odds ratio.
    """
    betas = np.asarray(out["beta"], dtype=float).ravel()
    se = np.asarray(out["se"], dtype=float).ravel()
    z = np.asarray(out["z"], dtype=float).ravel()
    p_values = np.asarray(out["p_values"], dtype=float).ravel()

    if names is None:
        names = ["intercept", "slope"] if len(betas) == 2 else (
            ["intercept"] + [f"x{j}" for j in range(1, len(betas))]
        )

    print("Logit coefficient interpretations")
    print("(β = change in log-odds; exp(β) = odds ratio)")
    print("-" * 72)

    for name, b, s, zz, pv in zip(names, betas, se, z, p_values):
        odds = np.exp(b)
        print(f"{name}:")
        print(f"  beta          = {b:.4f}")
        print(f"  SE            = {s:.4f}")
        print(f"  z             = {zz:.4f}")
        print(f"  p-value       = {pv:.4g}")
        print(f"  odds ratio    = exp(beta) = {odds:.4f}")

        if name == "intercept":
            p0 = sigmoid(b)
            print(
                "  meaning       : when predictors are 0, log-odds of y=1 are "
                f"{b:.4f}"
            )
            print(
                f"                 so baseline P(y=1) = sigmoid(beta0) = {p0:.4f}"
            )
        else:
            direction = "raises" if b > 0 else "lowers"
            print(
                f"  meaning       : +1 unit in this x {direction} log-odds of y=1 "
                f"by {abs(b):.4f}"
            )
            print(
                f"                 odds of y=1 are multiplied by {odds:.4f}"
            )
        print()

    print(f"log-likelihood = {out['loglik']:.4f}")
    print(f"IRLS iterations = {out['n_iter']}  (converged={out['converged']})")


def predict_proba(X, beta):
    """P(y=1|X) = sigmoid(X β)"""
    return sigmoid(np.asarray(X, dtype=float) @ np.asarray(beta, dtype=float))


def predict(X, beta, threshold=0.5):
    """Hard 0/1 prediction from probability threshold."""
    return (predict_proba(X, beta) >= threshold).astype(float)

"""Cursor used to walk through code and get skeleton up, I manually filled in what was needed and commented per line to understand implementation"""

import numpy as np
from scipy import stats


def add_intercept(X):
    """Append a column of ones: X -> [1 | X]."""
    X = np.asarray(X, dtype=float)
    ones = np.ones((X.shape[0], 1))
    return np.hstack([ones, X])


def ols(X, y):
    """
    OLS by hand (normal equations):

        y = X beta + epsilon
        beta_hat = (X^T X)^{-1} X^T y

        e = y - X beta_hat
        sigma^2 = ||e||^2 / (n - p)
        Var(beta_hat) = sigma^2 (X^T X)^{-1}
        SE_j = sqrt(Var(beta_hat)_{jj})
        t_j = beta_hat_j / SE_j
        p_j = 2 * P(T_{n-p} > |t_j|)

        R^2 = 1 - SS_res / SS_tot
        adj R^2 = 1 - (1 - R^2)(n - 1)/(n - p)

    Args:
        X: (n, p) design matrix (include intercept column yourself, or use add_intercept)
        y: (n,) outcomes

    Returns:
        dict with beta, residuals, sigma2, cov, se, t, p, r2, adj_r2, n, p, df
    """

    # turn this into an array
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float).ravel()

    n, p = X.shape
    # degrees of freedom
    degrees_of_freedom = n - p

    # beta = (X^T X)^{-1} X^T y
    # standard closed form solution for OLS
    XtX = X.T @ X # @ for matrix multiplication
    # use numpy's inverse function to invert the matrix
    # this has some built in safeguards for the matrix being singular or not invertible
    XtX_inv = np.linalg.inv(XtX)
    betas = XtX_inv @ (X.T @ y) # @ for matrix multiplication


    ## Below are standard calculations for OLS
    ## that other packages also provide.
    
    # residuals e = y - X beta
    # fitted values compared to actual values gives the errors
    fitted = X @ betas 
    errors = y - fitted

    # sigma^2 = e^T e / (n - p)
    sigma2 = (errors @ errors) / degrees_of_freedom

    # Cov(beta) = sigma^2 (X^T X)^{-1}
    cov = sigma2 * XtX_inv

    # SE, t, two-sided p-values
    se = np.sqrt(np.diag(cov))
    t_stats = betas / se
    p_values = 2 * (1 - stats.t.cdf(np.abs(t_stats), df=degrees_of_freedom))

    # R^2 and adjusted R^2
    y_bar = np.mean(y)
    ss_tot = np.sum((y - y_bar) ** 2)
    ss_res = np.sum(errors ** 2)
    r2 = 1 - ss_res / ss_tot
    adj_r2 = 1 - (1 - r2) * (n - 1) / degrees_of_freedom

    return {
        "beta": betas,
        "fitted": fitted,
        "residuals": errors,
        "sigma2": sigma2,
        "cov": cov,
        "se": se,
        "t": t_stats,
        "p_values": p_values,
        "r2": r2,
        "adj_r2": adj_r2,
        "n": n,
        "n_features": p,
        "df": degrees_of_freedom,
    }

if __name__ == "__main__":
    # toy design with intercept
    X = add_intercept(np.array([[2.0], [4.0], [6.0], [8.0]]))
    y = np.array([3.0, 5.0, 7.0, 10.0])

    out = ols(X, y)
    print("beta:", out["beta"])
    print("se:  ", out["se"])
    print("t:   ", out["t"])
    print("p:   ", out["p_values"])
    print("R^2: ", out["r2"])

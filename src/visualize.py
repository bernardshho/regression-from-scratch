"""Cursor used to generate code and walk through - i manually understood each line and added comments to understand implementation"""

import numpy as np
import matplotlib.pyplot as plt


def compare_estimates(beta_true, beta_ours, beta_pkg, names=None):
    """
    Show true / package / hand-written coefficients and absolute differences.

    Returns a dict; also prints a small table for notebook use.
    """
    beta_true = np.asarray(beta_true, dtype=float).ravel()
    beta_ours = np.asarray(beta_ours, dtype=float).ravel()
    beta_pkg = np.asarray(beta_pkg, dtype=float).ravel()
    assert beta_true.shape == beta_ours.shape == beta_pkg.shape

    if names is None:
        names = ["intercept"] + [f"x{j}" for j in range(1, len(beta_true))]
        if len(beta_true) == 2:
            names = ["intercept", "slope"]

    diff_ours_true = beta_ours - beta_true
    diff_pkg_true = beta_pkg - beta_true
    diff_ours_pkg = beta_ours - beta_pkg

    header = (
        f"{'name':<12} {'true':>10} {'pkg':>10} {'hand-written':>13} "
        f"{'hand-true':>12} {'pkg-true':>12} {'hand-pkg':>12}"
    )
    print(header)
    print("-" * len(header))
    for i, name in enumerate(names):
        print(
            f"{name:<12} "
            f"{beta_true[i]:10.6f} "
            f"{beta_pkg[i]:10.6f} "
            f"{beta_ours[i]:10.6f} "
            f"{diff_ours_true[i]:12.3e} "
            f"{diff_pkg_true[i]:12.3e} "
            f"{diff_ours_pkg[i]:12.3e}"
        )
    print("-" * len(header))
    print(
        f"{'max |·|':<12} "
        f"{'':>10} {'':>10} {'':>10} "
        f"{np.max(np.abs(diff_ours_true)):12.3e} "
        f"{np.max(np.abs(diff_pkg_true)):12.3e} "
        f"{np.max(np.abs(diff_ours_pkg)):12.3e}"
    )

    return {
        "names": names,
        "true": beta_true,
        "pkg": beta_pkg,
        "ours": beta_ours,
        "ours_minus_true": diff_ours_true,
        "pkg_minus_true": diff_pkg_true,
        "ours_minus_pkg": diff_ours_pkg,
    }


def plot_recovery(X, y, beta_true, beta_ours, beta_pkg=None, title="OLS recovery"):
    """
    Common recovery plot for well-behaved 2D regressions (one feature + intercept).

    Left:  simulated (x, y) with true / package / hand-written fitted lines
    Right: coefficient comparison (true vs package vs hand-written)
    """
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float).ravel()
    beta_true = np.asarray(beta_true, dtype=float).ravel()
    beta_ours = np.asarray(beta_ours, dtype=float).ravel()
    if beta_pkg is not None:
        beta_pkg = np.asarray(beta_pkg, dtype=float).ravel()

    assert X.ndim == 2 and X.shape[1] == 1, "plot_recovery expects 2D data: X shape (n, 1)"
    assert beta_true.size == 2 and beta_ours.size == 2

    x = X.ravel()
    xx = np.linspace(x.min(), x.max(), 200)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.8))

    # --- data + fitted lines ---
    ax = axes[0]
    ax.scatter(x, y, s=28, alpha=0.65, color="#2c3e50", label="simulated data")
    ax.plot(xx, beta_true[0] + beta_true[1] * xx, color="#27ae60", lw=2.2, label="true")
    if beta_pkg is not None:
        ax.plot(xx, beta_pkg[0] + beta_pkg[1] * xx, color="#2980b9", lw=2.0, ls="--", label="package")
    ax.plot(xx, beta_ours[0] + beta_ours[1] * xx, color="#c0392b", lw=2.0, ls=":", label="hand-written")
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.set_title(f"{title}: data + fits")
    ax.legend(
        fontsize=8,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.18),
        ncol=2,
        frameon=False,
    )

    # --- coefficient recovery (horizontal bars) ---
    ax = axes[1]
    names = ["intercept", "slope"]
    y_pos = np.arange(len(names))
    bar_h = 0.22

    series = [("true", beta_true, "#27ae60", -bar_h)]
    if beta_pkg is not None:
        series.append(("package", beta_pkg, "#2980b9", 0.0))
        series.append(("hand-written", beta_ours, "#c0392b", bar_h))
    else:
        series.append(("hand-written", beta_ours, "#c0392b", bar_h))

    for label, vals, color, offset in series:
        bars = ax.barh(y_pos + offset, vals, height=bar_h, color=color, label=label)
        for bar, val in zip(bars, vals):
            width = bar.get_width()
            ha = "left" if width >= 0 else "right"
            ax.annotate(
                f"{val:.3f}",
                xy=(width, bar.get_y() + bar.get_height() / 2),
                xytext=(4 if width >= 0 else -4, 0),
                textcoords="offset points",
                va="center",
                ha=ha,
                fontsize=8,
                color="#2c3e50",
            )

    ax.axvline(0, color="black", lw=0.8)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(names)
    ax.set_xlabel(r"$\beta$")
    ax.set_title(f"{title}: coefficients")
    ax.legend(
        fontsize=8,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.18),
        ncol=3,
        frameon=False,
    )

    # keep bottom spine only
    ax.spines["left"].set_visible(False)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # room for end-of-bar annotations
    xmin, xmax = ax.get_xlim()
    pad = 0.12 * (xmax - xmin if xmax != xmin else 1.0)
    ax.set_xlim(xmin - pad * 0.2, xmax + pad)

    fig.tight_layout()
    fig.subplots_adjust(bottom=0.22)
    plt.close(fig)  # avoid Jupyter double-display
    return fig


def plot_logit_recovery(X, y, beta_true, beta_ours, beta_pkg=None, title="Logit recovery"):
    """
    2D logistic recovery plot.

    Left: binary data + true/package/hand-written sigmoid curves P(y=1|x)
    Right: horizontal coefficient bars (same style as OLS recovery)
    """
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float).ravel()
    beta_true = np.asarray(beta_true, dtype=float).ravel()
    beta_ours = np.asarray(beta_ours, dtype=float).ravel()
    if beta_pkg is not None:
        beta_pkg = np.asarray(beta_pkg, dtype=float).ravel()

    assert X.ndim == 2 and X.shape[1] == 1

    def _sigmoid(eta):
        eta = np.asarray(eta, dtype=float)
        return np.where(eta >= 0, 1 / (1 + np.exp(-eta)), np.exp(eta) / (1 + np.exp(eta)))

    x = X.ravel()
    xx = np.linspace(x.min(), x.max(), 200)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.8))

    ax = axes[0]
    ax.scatter(x[y == 0], y[y == 0], s=28, alpha=0.55, color="#7f8c8d", label="y=0")
    ax.scatter(x[y == 1], y[y == 1], s=28, alpha=0.55, color="#2c3e50", label="y=1")
    ax.plot(xx, _sigmoid(beta_true[0] + beta_true[1] * xx), color="#27ae60", lw=2.2, label="true")
    if beta_pkg is not None:
        ax.plot(xx, _sigmoid(beta_pkg[0] + beta_pkg[1] * xx), color="#2980b9", lw=2.0, ls="--", label="package")
    ax.plot(xx, _sigmoid(beta_ours[0] + beta_ours[1] * xx), color="#c0392b", lw=2.0, ls=":", label="hand-written")
    ax.set_xlabel("x")
    ax.set_ylabel(r"$P(y=1\mid x)$")
    ax.set_ylim(-0.05, 1.05)
    ax.set_title(f"{title}: data + sigmoid")
    ax.legend(
        fontsize=8,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.18),
        ncol=3,
        frameon=False,
    )

    ax = axes[1]
    names = ["intercept", "slope"]
    y_pos = np.arange(len(names))
    bar_h = 0.22
    series = [("true", beta_true, "#27ae60", -bar_h)]
    if beta_pkg is not None:
        series.append(("package", beta_pkg, "#2980b9", 0.0))
        series.append(("hand-written", beta_ours, "#c0392b", bar_h))
    else:
        series.append(("hand-written", beta_ours, "#c0392b", bar_h))

    for label, vals, color, offset in series:
        bars = ax.barh(y_pos + offset, vals, height=bar_h, color=color, label=label)
        for bar, val in zip(bars, vals):
            width = bar.get_width()
            ha = "left" if width >= 0 else "right"
            ax.annotate(
                f"{val:.3f}",
                xy=(width, bar.get_y() + bar.get_height() / 2),
                xytext=(4 if width >= 0 else -4, 0),
                textcoords="offset points",
                va="center",
                ha=ha,
                fontsize=8,
                color="#2c3e50",
            )

    ax.axvline(0, color="black", lw=0.8)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(names)
    ax.set_xlabel(r"$\beta$")
    ax.set_title(f"{title}: coefficients")
    ax.legend(
        fontsize=8,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.18),
        ncol=3,
        frameon=False,
    )
    ax.spines["left"].set_visible(False)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    xmin, xmax = ax.get_xlim()
    pad = 0.12 * (xmax - xmin if xmax != xmin else 1.0)
    ax.set_xlim(xmin - pad * 0.2, xmax + pad)

    fig.tight_layout()
    fig.subplots_adjust(bottom=0.22)
    plt.close(fig)
    return fig


def _coef_hbar(ax, beta_true, beta_ours, beta_pkg=None, title="coefficients"):
    """Shared RHS: horizontal coefficient bars + annotations + legend below."""
    names = ["intercept", "slope"]
    y_pos = np.arange(len(names))
    bar_h = 0.22
    series = [("true", beta_true, "#27ae60", -bar_h)]
    if beta_pkg is not None:
        series.append(("package", beta_pkg, "#2980b9", 0.0))
        series.append(("hand-written", beta_ours, "#c0392b", bar_h))
    else:
        series.append(("hand-written", beta_ours, "#c0392b", bar_h))

    for label, vals, color, offset in series:
        bars = ax.barh(y_pos + offset, vals, height=bar_h, color=color, label=label)
        for bar, val in zip(bars, vals):
            width = bar.get_width()
            ha = "left" if width >= 0 else "right"
            ax.annotate(
                f"{val:.3f}",
                xy=(width, bar.get_y() + bar.get_height() / 2),
                xytext=(4 if width >= 0 else -4, 0),
                textcoords="offset points",
                va="center",
                ha=ha,
                fontsize=8,
                color="#2c3e50",
            )

    ax.axvline(0, color="black", lw=0.8)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(names)
    ax.set_xlabel(r"$\beta$")
    ax.set_title(title)
    ax.legend(
        fontsize=8,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.18),
        ncol=3,
        frameon=False,
    )
    ax.spines["left"].set_visible(False)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    xmin, xmax = ax.get_xlim()
    pad = 0.12 * (xmax - xmin if xmax != xmin else 1.0)
    ax.set_xlim(xmin - pad * 0.2, xmax + pad)


def plot_poisson_recovery(X, y, beta_true, beta_ours, beta_pkg=None, title="Poisson recovery"):
    """Left: counts + exp(Xβ) mean curves. Right: coefficient bars."""
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float).ravel()
    beta_true = np.asarray(beta_true, dtype=float).ravel()
    beta_ours = np.asarray(beta_ours, dtype=float).ravel()
    if beta_pkg is not None:
        beta_pkg = np.asarray(beta_pkg, dtype=float).ravel()

    x = X.ravel()
    xx = np.linspace(x.min(), x.max(), 200)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.8))
    ax = axes[0]
    ax.scatter(x, y, s=28, alpha=0.55, color="#2c3e50", label="counts")
    ax.plot(xx, np.exp(beta_true[0] + beta_true[1] * xx), color="#27ae60", lw=2.2, label="true mean")
    if beta_pkg is not None:
        ax.plot(xx, np.exp(beta_pkg[0] + beta_pkg[1] * xx), color="#2980b9", lw=2.0, ls="--", label="package")
    ax.plot(xx, np.exp(beta_ours[0] + beta_ours[1] * xx), color="#c0392b", lw=2.0, ls=":", label="hand-written")
    ax.set_xlabel("x")
    ax.set_ylabel(r"$E[y\mid x]=\exp(X\beta)$")
    ax.set_title(f"{title}: data + mean")
    ax.legend(
        fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=2, frameon=False,
    )
    _coef_hbar(axes[1], beta_true, beta_ours, beta_pkg, title=f"{title}: coefficients")
    fig.tight_layout()
    fig.subplots_adjust(bottom=0.22)
    plt.close(fig)
    return fig


def plot_ridge_recovery(X, y, beta_true, beta_ours, beta_pkg=None, beta_ols=None,
                        title="Ridge recovery"):
    """Left: data + fitted lines (true / OLS / ridge / package). Right: coef bars."""
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float).ravel()
    beta_true = np.asarray(beta_true, dtype=float).ravel()
    beta_ours = np.asarray(beta_ours, dtype=float).ravel()
    if beta_pkg is not None:
        beta_pkg = np.asarray(beta_pkg, dtype=float).ravel()
    if beta_ols is not None:
        beta_ols = np.asarray(beta_ols, dtype=float).ravel()

    x = X.ravel()
    xx = np.linspace(x.min(), x.max(), 200)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.8))
    ax = axes[0]
    ax.scatter(x, y, s=28, alpha=0.55, color="#2c3e50", label="data")
    ax.plot(xx, beta_true[0] + beta_true[1] * xx, color="#27ae60", lw=2.2, label="true")
    if beta_ols is not None:
        ax.plot(xx, beta_ols[0] + beta_ols[1] * xx, color="#8e44ad", lw=1.8, ls="-.", label="OLS")
    if beta_pkg is not None:
        ax.plot(xx, beta_pkg[0] + beta_pkg[1] * xx, color="#2980b9", lw=2.0, ls="--", label="package")
    ax.plot(xx, beta_ours[0] + beta_ours[1] * xx, color="#c0392b", lw=2.0, ls=":", label="ridge")
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.set_title(f"{title}: data + fits")
    ax.legend(
        fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=3, frameon=False,
    )
    _coef_hbar(axes[1], beta_true, beta_ours, beta_pkg, title=f"{title}: coefficients")
    fig.tight_layout()
    fig.subplots_adjust(bottom=0.22)
    plt.close(fig)
    return fig


def plot_ols_components(out, X, y, title="OLS explain — all 9 components"):
    """
    3x3 panel figure for classical OLS pieces:

      1 fitted line   2 residuals      3 sigma^2 scale
      4 SSE/SSR/SST   5 R^2 / adj R^2  6 cov matrix
      7 t / p-value   8 SE on the fit  9 cov diag ↔ SE
    """
    from scipy import stats

    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float).ravel()
    assert X.ndim == 2 and X.shape[1] == 1, "plot_ols_components expects 2D data: X shape (n, 1)"

    x = X.ravel()
    b0, b1 = out["beta"]
    fitted = out["fitted"]
    resid = out["residuals"]
    sigma2 = out["sigma2"]
    sigma = np.sqrt(sigma2)
    cov = out["cov"]
    se = out["se"]
    t1 = out["t"][1]
    p1 = out["p_values"][1]
    df = out["df"]
    r2 = out["r2"]
    adj = out["adj_r2"]

    ybar = y.mean()
    sst = np.sum((y - ybar) ** 2)
    sse = np.sum(resid ** 2)
    ssr = sst - sse

    xx = np.linspace(x.min(), x.max(), 200)
    mean = b0 + b1 * xx
    XtX_inv = cov / sigma2
    x0 = np.column_stack([np.ones_like(xx), xx])
    se_mean = np.sqrt(np.sum((x0 @ XtX_inv) * x0, axis=1) * sigma2)
    tcrit = stats.t.ppf(0.975, df)
    i = int(np.argmin(np.abs(x - np.quantile(x, 0.7))))

    fig, axes = plt.subplots(3, 3, figsize=(10, 8), dpi=80)
    fig.suptitle(title, fontsize=13, y=0.995)

    # 1. beta / fitted line
    ax = axes[0, 0]
    ax.scatter(x, y, color="#2c3e50", alpha=0.75, s=26)
    ax.plot(xx, mean, color="#c0392b", lw=2.2, label=rf"$\hat y={b0:.2f}+{b1:.2f}x$")
    ax.set_title(r"1. $\hat\beta$: fitted line")
    ax.set_xlabel("x"); ax.set_ylabel("y")
    ax.legend(fontsize=8, loc="upper left")

    # 2. residuals
    ax = axes[0, 1]
    ax.scatter(x, y, color="#2c3e50", alpha=0.55, s=22)
    ax.plot(xx, mean, color="#c0392b", lw=2)
    for xi, yi, fi in zip(x, y, fitted):
        ax.plot([xi, xi], [yi, fi], color="#2980b9", lw=1.0, alpha=0.7)
    ax.set_title(r"2. residuals $e=y-X\hat\beta$")
    ax.set_xlabel("x"); ax.set_ylabel("y")
    ax.text(0.02, 0.98, "blue = leftover", transform=ax.transAxes,
            va="top", fontsize=8, color="#2980b9")

    # 3. sigma^2
    ax = axes[0, 2]
    ax.axhline(0, color="black", lw=1)
    ax.scatter(fitted, resid, color="#2c3e50", s=26, alpha=0.85)
    ax.axhline(sigma, color="#c0392b", ls="--", lw=1.4, label=rf"$+\hat\sigma={sigma:.2f}$")
    ax.axhline(-sigma, color="#c0392b", ls="--", lw=1.4, label=r"$-\hat\sigma$")
    ax.fill_between([fitted.min(), fitted.max()], -sigma, sigma, color="#c0392b", alpha=0.12)
    ax.set_title(r"3. $\hat\sigma^2$: residual scale")
    ax.set_xlabel(r"fitted $\hat y$"); ax.set_ylabel("residual e")
    ax.legend(fontsize=8)
    ax.text(0.02, 0.02, rf"$\hat\sigma^2={sigma2:.2f}=SSE/(n-p)$",
            transform=ax.transAxes, fontsize=8, va="bottom")

    # 4. SSE / SSR / SST
    ax = axes[1, 0]
    ax.scatter(x, y, color="#2c3e50", alpha=0.45, s=20)
    ax.plot(xx, mean, color="#c0392b", lw=2, label="fitted")
    ax.axhline(ybar, color="#27ae60", ls="--", lw=1.6, label=r"$\bar y$")
    ax.plot([x[i], x[i]], [ybar, y[i]], color="#27ae60", lw=2.6, label="SST piece")
    ax.plot([x[i], x[i]], [ybar, fitted[i]], color="#8e44ad", lw=2.6, label="SSR piece")
    ax.plot([x[i], x[i]], [fitted[i], y[i]], color="#2980b9", lw=2.6, label="SSE piece")
    ax.scatter([x[i]], [y[i]], color="black", s=42, zorder=5)
    ax.set_title("4. SSE / SSR / SST")
    ax.set_xlabel("x"); ax.set_ylabel("y")
    ax.legend(fontsize=7, loc="upper left")
    ax.text(0.02, 0.02,
            f"SST={sst:.1f}\nSSR={ssr:.1f}\nSSE={sse:.1f}",
            transform=ax.transAxes, fontsize=8, va="bottom",
            bbox=dict(boxstyle="round", facecolor="white", alpha=0.9, edgecolor="#bbb"))

    # 5. R2 and adj R2
    ax = axes[1, 1]
    ax.bar([0], [ssr], width=0.55, color="#8e44ad", label=f"SSR={ssr:.1f}")
    ax.bar([0], [sse], width=0.55, bottom=[ssr], color="#2980b9", label=f"SSE={sse:.1f}")
    ax.set_xlim(-0.8, 1.5)
    ax.set_xticks([0]); ax.set_xticklabels(["SST"])
    ax.set_ylabel("sum of squares")
    ax.set_title(r"5. $R^2$ and adj $R^2$")
    ax.legend(fontsize=8, loc="upper right")
    ax.text(0.52, 0.5,
            rf"$R^2={r2:.3f}$" + "\n" + rf"adj $R^2={adj:.3f}$" + "\n\n" +
            r"$R^2=SSR/SST$" + "\n" + r"$=1-SSE/SST$",
            transform=ax.transAxes, fontsize=9, va="center",
            bbox=dict(boxstyle="round", facecolor="#f7f7f7", edgecolor="#bbb"))

    # 6. cov
    ax = axes[1, 2]
    ax.axis("off")
    ax.set_title(r"6. cov $= \hat\sigma^2(X^\top X)^{-1}$")
    ax.text(0.04, 0.9,
            rf"$\hat\sigma^2={sigma2:.3f}$" + "\n\n"
            "cov =\n"
            f"[[{cov[0,0]:.4f}, {cov[0,1]:.4f}],\n"
            f" [{cov[1,0]:.4f}, {cov[1,1]:.4f}]]\n\n"
            r"$SE_j=\sqrt{cov_{jj}}$" + "\n"
            f"SE(int)={se[0]:.4f}\n"
            f"SE(slope)={se[1]:.4f}",
            transform=ax.transAxes, fontsize=10, va="top", family="monospace",
            bbox=dict(boxstyle="round", facecolor="#fff8f0", edgecolor="#c0392b", lw=1.2))

    # 7. t / p
    ax = axes[2, 0]
    t_grid = np.linspace(-6, 6, 400)
    pdf = stats.t.pdf(t_grid, df=df)
    ax.plot(t_grid, pdf, color="#2c3e50", lw=2, label=rf"$t_{{df={df}}}$ under $H_0$")
    ax.fill_between(t_grid, 0, pdf, where=(np.abs(t_grid) >= min(abs(t1), 5.5)),
                     color="#c0392b", alpha=0.35, label="tail (p-value)")
    ax.axvline(min(t1, 5.8) if t1 > 0 else max(t1, -5.8), color="#c0392b", lw=2,
               label=rf"obs $t={t1:.2f}$")
    ax.set_title(r"7. $t=\hat\beta/\mathrm{SE}$ and p-value")
    ax.set_xlabel("t"); ax.set_ylabel("density")
    ax.legend(fontsize=7)
    ax.text(0.02, 0.98, f"slope SE={se[1]:.3f}\np={p1:.2e}",
            transform=ax.transAxes, va="top", fontsize=8)

    # 8. SE visual on fit
    ax = axes[2, 1]
    ax.scatter(x, y, color="#2c3e50", alpha=0.4, s=20)
    ax.plot(xx, mean, color="#c0392b", lw=2, label="fitted")
    ax.fill_between(xx, mean - tcrit * se_mean, mean + tcrit * se_mean,
                     color="#c0392b", alpha=0.2, label="95% CI from cov/SE")
    ax.plot(xx, b0 + (b1 - se[1]) * xx, "--", color="#2980b9", lw=1.2, label=r"slope ± 1 SE")
    ax.plot(xx, b0 + (b1 + se[1]) * xx, "--", color="#2980b9", lw=1.2)
    ax.set_title(r"8. SE($\hat\beta$): uncertainty of the fit")
    ax.set_xlabel("x"); ax.set_ylabel("y")
    ax.legend(fontsize=7, loc="upper left")

    # 9. cov diagonal ↔ SE
    ax = axes[2, 2]
    labels = ["intercept", "slope"]
    ax.bar(labels, np.diag(cov), color=["#7f8c8d", "#c0392b"], width=0.55)
    for j, v in enumerate(np.diag(cov)):
        ax.text(j, v + 0.002 * max(1.0, np.diag(cov).max() / 0.09),
                f"var={v:.4f}\nSE={np.sqrt(v):.4f}",
                ha="center", va="bottom", fontsize=8)
    ax.set_ylabel(r"diag(cov) = SE$^2$")
    ax.set_title(r"9. cov diagonal $\leftrightarrow$ SE")
    ax.set_ylim(0, max(np.diag(cov)) * 1.5)

    fig.tight_layout(rect=[0, 0, 1, 0.98])
    plt.close(fig)  # avoid Jupyter double-display
    return fig

# Presentation outline (~5 minutes)

## Slide 1 — Problem
- **Title:** Regression from Scratch
- **Question:** Can hand NumPy implementations of OLS, ridge, logit, and Poisson recover truth and match libraries?
- **Why:** See what the software is actually doing

## Slide 2 — Approach
- **Inputs:** Simulated data with known \(\beta\)
- **Closed form:** OLS, ridge \((X^\top X+\lambda D)^{-1}X^\top y\)
- **IRLS:** logit (sigmoid), Poisson (\(\exp\))
- **Check:** vs `statsmodels` / `sklearn`

## Slides 3–4 — Results
- Machine-precision match for OLS/ridge; near-exact for logit/Poisson
- Ridge shrinks slopes vs OLS as \(\lambda\) grows
- Show one recovery plot (e.g. logit sigmoid or Poisson mean curve)
- Show compare table (`ours` vs `pkg`)

## Slide 5 — Conclusion
- Closed form vs iterative likelihood is the main split
- Link function sets the mean scale
- Limitation: 2D well-behaved designs; no lasso/Cox
- Takeaway: transparent implementations demystify the toolkit

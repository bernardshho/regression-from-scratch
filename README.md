# Regression from Scratch

Hand implementations of classical regression estimators in NumPy:

| Model | Method | File |
|---|---|---|
| OLS | closed-form normal equations | `src/ols.py` |
| Ridge | closed-form with unpenalized intercept | `src/penalized.py` |
| Logistic | IRLS / Newton–Raphson | `src/logit.py` |
| Poisson | IRLS / Newton–Raphson (log link) | `src/poisson.py` |

Each estimator is checked two ways: recover known parameters on simulated data, and match `statsmodels` / `sklearn` to numerical tolerance.

## Setup

```bash
cd regression-from-scratch
python -m pip install -r requirements.txt
```

## Run the demo notebook

Open `run.ipynb` and run all cells (order: OLS → ridge → logit → Poisson).

Or from the project root:

```bash
jupyter notebook run.ipynb
```

## Run tests

```bash
cd regression-from-scratch
python -m pytest tests/ -q
```

## Project layout

```text
regression-from-scratch/
├── README.md
├── requirements.txt
├── run.ipynb                 # end-to-end demo
├── src/
│   ├── common.py             # data simulators
│   ├── ols.py
│   ├── penalized.py          # ridge
│   ├── logit.py
│   ├── poisson.py
│   └── visualize.py
├── tests/                    # recovery + package agreement
├── notebooks/
├── output/figures/
└── report/final_report.qmd
```

## Reproduce the main results

1. Install dependencies (`requirements.txt`).
2. Run `pytest tests/` — all estimators should pass recovery and package checks.
3. Run `run.ipynb` — prints coefficient comparisons and recovery plots.
4. Render the writeup: `quarto render report/final_report.qmd` (optional).

Simulated data use fixed seeds in `src/common.py`, so results are reproducible.

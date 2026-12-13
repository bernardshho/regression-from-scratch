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

## Run the project

Open `run.ipynb` and choose **Run All**. The notebook is the control panel: it runs OLS → ridge → logit → Poisson, saves the latest tables and figures, and renders both the report and the five-slide presentation.

Or from the project root:

```bash
jupyter notebook run.ipynb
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
├── tests/
├── notebooks/
├── output/
│   ├── figures/              # latest charts from run.ipynb
│   └── tables/               # latest coefficient tables from run.ipynb
└── report/
    ├── final_report.qmd
    └── presentation.qmd
```

## Reproduce the main results

1. Install dependencies (`requirements.txt`).
2. Run all cells in `run.ipynb`.
3. Open `report/final_report.html` and `report/presentation.html`.

Simulated data use fixed seeds in `src/common.py`, so results are reproducible.

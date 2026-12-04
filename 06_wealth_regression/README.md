# 06 · Household wealth — OLS, Ridge, LASSO, stepwise

Reproduces the UC San Diego econometrics project on a 1991 SIPP-style extract
(employed households, age 25–64).

## Design

- 20,000 households, wealth in $k as the outcome.
- Predictors: log income, age, dual-income flag, education level, marital
  status, children, log home value, home ownership, region dummies.
- Five specs: OLS on everything, RidgeCV, LassoCV, greedy forward selection
  (scored by cross-validated MSPE), all compared on the *same* 5-fold splits.

## Results

| Model | CV R² | CV MSPE |
| --- | --- | --- |
| OLS | 0.76 | ≈ 6,363 |
| Ridge | 0.76 | ≈ 6,360 |
| LASSO | 0.76 | ≈ 6,359 |
| Stepwise (9 features) | 0.76 | ≈ 6,354 |

The honest finding is that with 11 predictors and 20k rows, shrinkage changes
almost nothing — the model comparison chart makes that visible instead of
manufacturing a winner.

## Run

```bash
python 06_wealth_regression/run.py
```

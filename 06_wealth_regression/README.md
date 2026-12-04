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

## Notebook（逐步演示）

`notebook.ipynb` 把整条流程拆成可单独运行的步骤：数据 → 特征 / 清洗 → 建模 → 指标 → 图，
每个 cell 都保留了执行输出（表格、打印的指标、图片），点开即可按顺序看完整过程。

- 在 GitHub 上直接预览：本目录下的 `notebook.ipynb`
- 本地运行：`jupyter notebook notebook.ipynb`（需先 `pip install -r ../requirements.txt`）
- 图表文件保存在 `outputs/`，与网页作品集里展示的图完全一致

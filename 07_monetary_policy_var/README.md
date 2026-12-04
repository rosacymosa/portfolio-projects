# 07 · Monetary policy transmission — VAR, IRF, Granger

Reproduces the macro-econometrics project on Illinois-style quarterly data
(1997–2022): federal funds rate, real GDP growth, unemployment.

## Pipeline

1. **Data** — 104 quarters generated from a stable VAR(2) with a policy → real
   activity channel and a Taylor-rule feedback.
2. **Stationarity** — Augmented Dickey-Fuller on each series; the policy rate is
   non-stationary and is differenced in the robustness spec.
3. **Estimation** — lag order by AIC, VAR fit, impulse responses with 5 %
   Monte-Carlo error bands.
4. **Causality** — Granger tests for the policy rate against GDP growth and
   unemployment.

## Results

| Metric | Value |
| --- | --- |
| Observations | 104 quarters |
| GDP response peak | −0.32 pp, quarter 8 |
| Unemployment response peak | +0.68 pp, quarter 7 |
| Granger: unemployment | p < 0.05 at all lags |
| Granger: GDP growth | p ≈ 0.5 (weak) |

The GDP Granger result is *not* significant in this reproduction — the effect
runs through unemployment rather than directly. Keeping the weak result is
deliberate: a repo that only shows tidy p-values is not a repo you can trust.

## Run

```bash
python 07_monetary_policy_var/run.py
```

## Notebook（逐步演示）

`notebook.ipynb` 把整条流程拆成可单独运行的步骤：数据 → 特征 / 清洗 → 建模 → 指标 → 图，
每个 cell 都保留了执行输出（表格、打印的指标、图片），点开即可按顺序看完整过程。

- 在 GitHub 上直接预览：本目录下的 `notebook.ipynb`
- 本地运行：`jupyter notebook notebook.ipynb`（需先 `pip install -r ../requirements.txt`）
- 图表文件保存在 `outputs/`，与网页作品集里展示的图完全一致

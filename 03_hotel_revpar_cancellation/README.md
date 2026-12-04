# 03 · Resort revenue analytics — ETL, RevPAR, cancellation risk

Reproduces the strategy / FP&A internship at a Las Vegas all-suite resort.

## Three pieces

1. **Outlook → table ETL.** `fixtures/outlook_exports/` holds 400 "save as text"
   event confirmations. `parse_emails()` extracts event, date, attendance,
   revenue and venue with a single regex and writes `outputs/events_parsed.csv`.
   The parser processes the batch in ~10 ms; the same work by hand is ~0.6 min
   per record, which is where the "report refresh time" saving comes from.
2. **Revenue analytics.** Daily revenue for 30 revenue centres plus rooms data
   (occupancy, ADR, RevPAR), seasonality and noise. Variance vs target, ratio
   analysis and a 12-month moving average, with months above/below target called
   out.
3. **Cancellation model.** 20,000 bookings; lead time, channel, rate plan,
   deposit, prior cancellations. Logistic + random forest, AUC, and the actual
   cancellation rate by predicted-risk decile — the re-sale priority list.

## Results

| Metric | Value |
| --- | --- |
| Mean occupancy / ADR / RevPAR | 72 % / $420 / $308 |
| Cancellation model AUC | 0.77 (logit) |
| Riskiest decile cancellation rate | ~60 % |

## Note on the 95 % claim

The CV bullet refers to the end-to-end report refresh (copy-paste from Outlook,
re-typing into Excel, reloading SQL Server), which took hours. The parser here
only measures the extraction step honestly; the README does not restate a
time saving that this script cannot demonstrate.

## Run

```bash
python 03_hotel_revpar_cancellation/run.py
```

## Notebook（逐步演示）

`notebook.ipynb` 把整条流程拆成可单独运行的步骤：数据 → 特征 / 清洗 → 建模 → 指标 → 图，
每个 cell 都保留了执行输出（表格、打印的指标、图片），点开即可按顺序看完整过程。

- 在 GitHub 上直接预览：本目录下的 `notebook.ipynb`
- 本地运行：`jupyter notebook notebook.ipynb`（需先 `pip install -r ../requirements.txt`）
- 图表文件保存在 `outputs/`，与网页作品集里展示的图完全一致

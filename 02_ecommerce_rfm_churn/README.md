# 02 · Cross-border e-commerce — RFM, segmentation, churn

Reproduces the growth-analytics work for a K-beauty cross-border store.

## Pipeline

1. **Customer simulation** — 50,000 customers across five latent RFM segments
   (VIP, loyal, promising, at risk, dormant). Recency and frequency are then
   perturbed to mimic CRM export noise; churn is generated from a segment-level
   hazard plus label noise, not from a clean logistic rule.
2. **Segmentation** — KMeans (k=5) on standardised `log(frequency)`, `recency`,
   `log(monetary)`; silhouette reported.
3. **Churn models** — logistic regression, random forest, histogram gradient
   boosting; AUC and recall at a 0.5 threshold.
4. **Targeting economics** — rank customers by predicted risk, measure how much
   of the churn the top decile captures.

## Results

| Metric | Value |
| --- | --- |
| Customers | 50,000 |
| Silhouette (k=5) | ≈ 0.35 |
| Best AUC | ≈ 0.82 |
| Churn in top-risk decile | ≈ 92 % |

The AUC lands around 0.82 — enough to prioritise a retention budget, not enough
to promise precision marketing. That is the realistic range for RFM-only
features, which is the point.

## Run

```bash
python 02_ecommerce_rfm_churn/run.py
```

## Notebook（逐步演示）

`notebook.ipynb` 把整条流程拆成可单独运行的步骤：数据 → 特征 / 清洗 → 建模 → 指标 → 图，
每个 cell 都保留了执行输出（表格、打印的指标、图片），点开即可按顺序看完整过程。

- 在 GitHub 上直接预览：本目录下的 `notebook.ipynb`
- 本地运行：`jupyter notebook notebook.ipynb`（需先 `pip install -r ../requirements.txt`）
- 图表文件保存在 `outputs/`，与网页作品集里展示的图完全一致

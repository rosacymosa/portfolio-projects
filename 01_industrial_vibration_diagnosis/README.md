# 01 · Industrial vibration diagnosis

Reproduces the steel-mill online-monitoring work: 2 kHz vibration windows →
12 time/frequency features → fault classifier → recall and false-alarm plateaus.

## What happens in `run.py`

1. **Signal simulation** — six machine conditions (normal, imbalance, looseness,
   gear wear, bearing outer/inner race). Fault signatures scale with a severity
   factor drawn from 0.30–1.0, and sensor SNR varies from −2 to 14 dB, so a
   meaningful share of samples are *incipient* faults rather than textbook ones.
2. **Feature extraction** — RMS, kurtosis, crest factor, peak, shape, skew;
   four spectral band energies (Butterworth-filtered); envelope-spectrum peak
   ratio via the Hilbert transform; spectral centroid.
3. **Models** — RandomForest (300 trees) vs HistGradientBoosting, stratified
   70/30 split.
4. **Reporting** — macro recall / F1 / precision, per-class recall, and a
   *false-alarm rate* defined as normal windows flagged as any fault.

## Results (`outputs/metrics.json`)

| Metric | Random Forest |
| --- | --- |
| Macro recall | ≈ 0.80 |
| False-alarm rate (normal → fault) | ≈ 1.5 % |
| One-vs-rest AUC | ≈ 0.97 |

The reproduction is deliberately *not* a 0.99 benchmark: a model that separates
perfectly on synthetic data tells a hiring manager nothing. The interesting
part is which features survive the noise (`feature_importance.png`) and how
recall trades against false alarms in the incipient-fault regime.

## Run

```bash
python 01_industrial_vibration_diagnosis/run.py
```

## Notebook（逐步演示）

`notebook.ipynb` 把整条流程拆成可单独运行的步骤：数据 → 特征 / 清洗 → 建模 → 指标 → 图，
每个 cell 都保留了执行输出（表格、打印的指标、图片），点开即可按顺序看完整过程。

- 在 GitHub 上直接预览：本目录下的 `notebook.ipynb`
- 本地运行：`jupyter notebook notebook.ipynb`（需先 `pip install -r ../requirements.txt`）
- 图表文件保存在 `outputs/`，与网页作品集里展示的图完全一致

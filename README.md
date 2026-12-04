# 数据 / 算法作品集 · 可复现仓库

这是我个人作品集里出现的八个项目，每一个都能在这个仓库里跑出结果：合成数据 → 特征与建模 → 指标 JSON → 图表。仓库里的数字是我本机实测的输出，不是手写进 PPT 的估计值。

> **关于数据**：所有数据集都是程序合成的（原始业务数据受客户保密协议约束，不能公开）。合成过程按真实业务的分布与噪声水平设计 —— 例如工业振动信号带 SNR 波动与早期故障的弱特征，电商客户带 CRM 导出噪声 —— 目的是让**流程、代码结构和方法**可验证，而不是复刻具体客户数字。

## 项目索引

| # | 项目 | 场景 | 关键结果（本仓库实测） |
|---|------|------|------------------------|
| 01 | [工业设备振动诊断](01_industrial_vibration_diagnosis/) | 钢铁厂在线监测 | 6 类故障，随机森林 macro recall **0.80**，正常样本误报 **1.5%** |
| 02 | [电商 RFM 与流失预测](02_ecommerce_rfm_churn/) | 跨境 K-beauty 增长 | 5 万客户分层，流失模型 AUC **0.82**，风险前 10% 捕获 92% 流失 |
| 03 | [度假村收益与取消预测](03_hotel_revpar_cancellation/) | 酒店 FP&A | 30 个收入中心，RevPAR 12 个月移动均值；取消模型 AUC **0.77**，风险十分位单调递增 |
| 04 | [U-CART 收入模型与 DCF](04_kpmg_ucart_dcf/) | 医药商业化尽调 | 15 年收入曲线峰值 **$199M**（第 10 年），EV **$199M**，WACC × 渗透率敏感性 |
| 05 | [企业学习调研分析](05_mercer_ld_survey/) | Mercer 调研 | 400+ 样本 60 题，清洗后交叉分析，自动生成 Markdown 报告 |
| 06 | [家庭财富回归](06_wealth_regression/) | UCSD 计量经济 | OLS / Ridge / LASSO / 逐步回归，5 折 CV R² **0.76** |
| 07 | [货币政策 VAR](07_monetary_policy_var/) | UCSD 宏观计量 | 1997–2022 季度数据，VAR(2)、IRF 与 Granger 检验 |
| 08 | [实习项目运营](08_lumnus_program_ops/) | 社团领导力项目 | 8 周甘特图、32 人项目、转化漏斗 380 → 32 |

## 快速开始

```bash
git clone https://github.com/<your-name>/portfolio-projects.git
cd portfolio-projects
pip install -r requirements.txt

# 跑单个项目
python 01_industrial_vibration_diagnosis/run.py

# 全部跑一遍（约 30 秒）
for d in 0*/; do python "$d/run.py"; done
```

每个项目都会在自身目录下生成 `outputs/`：`metrics.json` 与若干 PNG 图表。网页作品集里展示的图，就是这些脚本真实跑出来的文件。

## 目录结构

```
portfolio-projects/
├── common/style.py          # 统一的图表视觉规范
├── 01…08_*/                 # 每个项目一个文件夹
│   ├── notebook.ipynb       # 逐步演示（已带执行输出，可直接浏览）
│   ├── run.py               # 一键复现：合成数据 → 分析 → 指标 → 图表
│   ├── README.md            # 方法、假设与结果说明
│   └── outputs/             # 运行产物（metrics.json、PNG）

## 逐步演示（Notebook）

每个项目目录下都有 `notebook.ipynb`，把流程拆成 Step 0–N：环境 → 数据 / 工具函数 →
分析或建模 → 指标 → 每张图单独一步。cell 里保留了执行输出，所以即使不运行也能顺着读完；
想自己跑一遍，`jupyter notebook notebook.ipynb` 即可（随机种子固定，结果一致）。
└── requirements.txt
```

## 技术栈

Python · pandas / NumPy · scikit-learn · statsmodels · SciPy · matplotlib。
刻意不依赖 XGBoost / PyWavelets 等需要编译的包：`HistGradientBoostingClassifier` 与 Butterworth 滤波器组足以覆盖同一套方法，保证 clone 之后一条 `pip install` 就能跑。

## 说明

- 代码按"可读、可改"写：每个脚本约 100 行，参数集中在文件顶部的字典里，改假设直接改数字。
- 指标全部来自 `outputs/metrics.json`，随机种子固定，可复现。
- 项目 03 的 Outlook 邮件解析在 `fixtures/` 里放了脱敏后的文本导出，可直接验证正则解析逻辑。

---

### English

Eight reproducible data / analytics projects behind my portfolio site: synthetic data → features → models → `metrics.json` → charts. Every number in the table above is produced by running the scripts, not written by hand.

All datasets are **synthetic**. Client data is under NDA; the generators mimic realistic distributions and noise (SNR drift in vibration signals, CRM export noise in RFM data) so the *methods* are verifiable even though the numbers are not the client's.

```bash
pip install -r requirements.txt
python 01_industrial_vibration_diagnosis/run.py    # or any other folder
```

Stack: pandas, scikit-learn, statsmodels, SciPy, matplotlib. No compiled extras — intentionally, so a fresh clone runs with one `pip install`.

---

MIT License · 郭静薇 / Jingwei Guo

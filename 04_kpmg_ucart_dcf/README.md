# 04 · Life-science diligence — U-CART revenue model + DCF

Reproduces the KPMG Corporate Advisory work on a solid-tumour U-CART pipeline
in a $30M financing round.

## Model structure

- **Patient engine**: 9,000 eligible 3L+ patients → 52 % diagnosed at specialist
  centres → logistic launch curve → peak penetration 22 % → 1.15 courses per
  patient → $185k list price per course.
- **Patent cliff**: 10 % annual erosion after year 10.
- **P&L**: COGS 28 %, S&M 22 % of revenue, R&D $62M in years 1–7, tax 21 %.
- **Valuation**: 15-year explicit forecast at 12 % WACC + 2.5 % terminal growth.
- **Stress tests**: WACC × penetration grid; tornado on price, penetration,
  diagnosis rate and WACC.

## Results

| Metric | Value |
| --- | --- |
| Peak annual revenue | ≈ $199M, year 10 |
| Enterprise value | ≈ $199M |
| Terminal value share | ≈ 47 % |
| Funding round modelled | $30M |

A terminal value near half of EV is a flag, not a feature: the sensitivity
heatmap and tornado show how quickly the case collapses if penetration or price
disappoints.

## Run

```bash
python 04_kpmg_ucart_dcf/run.py
```

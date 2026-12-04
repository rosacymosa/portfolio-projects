# 05 · Corporate L&D survey — 60-question instrument to report

Reproduces the Mercer survey-analytics internship.

## Pipeline

1. **Instrument** — 420 simulated respondents × 60 questions: 45 Likert items
   across five capability dimensions (formal learning, digital platforms, AI
   adoption, manager support, career mobility) plus 15 categorical/numeric items
   (training hours, budget per employee, LMS, board reporting, formats).
2. **Cleaning** — duplicate removal on the Likert block, attention-check
   filtering, straight-lining detection (≤3 distinct answers across 45 items).
   The clean log is written into `metrics.json`.
3. **Cross-analysis** — dimension scores by industry, AI adoption by industry,
   training hours and budget by company size, correlation between AI programmes
   and training intensity.
4. **Deliverables** — `cleaned_survey.csv`, `report.md` (auto-generated data
   report), two charts.

## Results

| Metric | Value |
| --- | --- |
| AI-programme adoption | Technology ≈ 55 %, Retail ≈ 30 % |
| Avg training hours | ≈ 28 h / employee / year |
| LMS penetration | ≈ 62 % |

## Run

```bash
python 05_mercer_ld_survey/run.py
```

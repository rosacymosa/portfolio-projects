# 08 · Programme operations — 8-week internship, 32 interns

Reproduces the Lumnus Consulting (UC San Diego) leadership project: designing and
running an 8-week internship programme across strategy, marketing and data
science tracks.

## What is in here

- `programme_plan.csv` — the Gantt data: task, start week, duration, track, owner.
- Gantt chart with track colour coding.
- Recruitment funnel: 380 applications → 190 screened → 96 interviews →
  44 offers → 32 joined → 31 retained → 22 club members.
- Weekly engagement simulation (attendance, deliverable completion,
  satisfaction) as the tracking metric a programme manager would report on.

## Results

| Metric | Value |
| --- | --- |
| Application → join conversion | 8.4 % |
| Offer acceptance | 72.7 % |
| Week-8 retention | 96.9 % |
| Club conversion | 68.8 % |

## Run

```bash
python 08_lumnus_program_ops/run.py
```

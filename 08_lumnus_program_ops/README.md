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

## Notebook（逐步演示）

`notebook.ipynb` 把整条流程拆成可单独运行的步骤：数据 → 特征 / 清洗 → 建模 → 指标 → 图，
每个 cell 都保留了执行输出（表格、打印的指标、图片），点开即可按顺序看完整过程。

- 在 GitHub 上直接预览：本目录下的 `notebook.ipynb`
- 本地运行：`jupyter notebook notebook.ipynb`（需先 `pip install -r ../requirements.txt`）
- 图表文件保存在 `outputs/`，与网页作品集里展示的图完全一致

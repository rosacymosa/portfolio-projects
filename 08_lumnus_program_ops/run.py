"""08 · Lumnus Consulting internship programme — timeline, funnel, engagement.

Reproduces the leadership project: an 8-week, 32-intern, three-track programme
planned with a Gantt chart, plus the recruitment funnel and engagement tracking
that made it repeatable.

Run:  python projects/08_lumnus_program_ops/run.py
"""
import json
import pathlib
import sys

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from common.style import setup, save, NAVY, BLUE, MUTED, GREEN, AMBER, RED  # noqa: E402

OUT = pathlib.Path(__file__).parent / "outputs"
OUT.mkdir(exist_ok=True)
RNG = np.random.default_rng(2022)

# task, start week, duration (weeks), track, owner
PLAN = [
    ("Applications & screening",   0, 2.0, "Programme", "Recruiting lead"),
    ("Interviews & offers",        1.5, 1.5, "Programme", "Recruiting lead"),
    ("Consulting fundamentals",    2, 2.0, "All tracks", "Training team"),
    ("Strategy track workshop",    3, 2.0, "Strategy", "Track lead"),
    ("Marketing track workshop",   3, 2.0, "Marketing", "Track lead"),
    ("Data science bootcamp",      3, 2.5, "Data science", "Track lead"),
    ("Live client project",        5, 2.5, "All tracks", "Mentors"),
    ("Mid-point review",           5, 0.5, "Programme", "Programme manager"),
    ("Final presentations",        7, 1.0, "All tracks", "Partners"),
    ("Feedback & conversion",      7.5, 0.5, "Programme", "Programme manager"),
]

FUNNEL = [("Applications", 380), ("Screened", 190), ("Interviewed", 96),
          ("Offers", 44), ("Joined", 32), ("Retained to week 8", 31),
          ("Joined the club", 22)]


def main():
    setup()
    df = pd.DataFrame(PLAN, columns=["task", "start", "duration", "track", "owner"])
    df["end"] = df.start + df.duration
    df.to_csv(OUT / "programme_plan.csv", index=False)

    # weekly engagement: attendance, deliverable completion, satisfaction
    weeks = np.arange(1, 9)
    attendance = np.clip(0.92 - 0.015 * weeks + RNG.normal(0, 0.02, 8), 0.6, 1)
    completion = np.clip(0.86 + 0.012 * weeks + RNG.normal(0, 0.025, 8), 0.6, 1)
    satisfaction = np.clip(4.1 + RNG.normal(0, 0.15, 8), 3, 5)

    metrics = {
        "interns": 32,
        "tracks": ["Strategy", "Marketing", "Data science"],
        "application_to_join_pct": round(32 / 380 * 100, 1),
        "interview_to_offer_pct": round(44 / 96 * 100, 1),
        "offer_acceptance_pct": round(32 / 44 * 100, 1),
        "week8_retention_pct": round(31 / 32 * 100, 1),
        "club_conversion_pct": round(22 / 32 * 100, 1),
        "mean_attendance": round(float(attendance.mean() * 100), 1),
        "mean_deliverable_completion": round(float(completion.mean() * 100), 1),
        "mean_satisfaction_5": round(float(satisfaction.mean()), 2),
    }
    (OUT / "metrics.json").write_text(json.dumps(metrics, indent=2, ensure_ascii=False))
    print(json.dumps(metrics, indent=2))

    # ---- figure 1: Gantt
    track_color = {"Programme": MUTED, "All tracks": NAVY, "Strategy": BLUE,
                   "Marketing": AMBER, "Data science": GREEN}
    fig, ax = plt.subplots(figsize=(7.6, 3.9))
    for i, row in df.iloc[::-1].reset_index(drop=True).iterrows():
        ax.broken_barh([(row.start, row.duration)], (i - 0.22, 0.44),
                       facecolors=track_color[row.track], edgecolor="white")
        ax.text(row.end + 0.06, i, row.owner, va="center", fontsize=7, color=MUTED)
    ax.set_yticks(range(len(df)), df.task[::-1].tolist(), fontsize=8)
    ax.set_xlim(0, 9.6)
    ax.set_xticks(range(0, 9))
    ax.set_xticklabels([f"W{w+1}" for w in range(0, 9)])
    ax.set_xlabel("programme week")
    ax.set_title("8-week programme plan, 32 interns across three tracks")
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in track_color.values()]
    ax.legend(handles, list(track_color), loc="lower right", ncol=5, fontsize=7)
    save(fig, OUT / "gantt.png")

    # ---- figure 2: funnel
    fig, ax = plt.subplots(figsize=(6.0, 3.4))
    labels = [f[0] for f in FUNNEL]
    values = [f[1] for f in FUNNEL]
    bars = ax.barh(range(len(labels))[::-1], values, color=[MUTED] * 2 + [BLUE] * 3 + [GREEN] * 2,
                   height=0.62)
    for i, (b, v) in enumerate(zip(bars, values)):
        ax.text(v + 6, b.get_y() + b.get_height() / 2, f"{v}", va="center", fontsize=8)
        if i:
            conv = v / values[i - 1] * 100
            ax.text(v + 34, b.get_y() + b.get_height() / 2, f"{conv:.0f}% of previous",
                    va="center", fontsize=7, color=MUTED)
    ax.set_yticks(range(len(labels))[::-1], labels, fontsize=8)
    ax.set_xlim(0, 480)
    ax.set_xlabel("candidates / interns")
    ax.set_title("Recruitment funnel: 380 applications to 32 interns")
    save(fig, OUT / "funnel.png")


if __name__ == "__main__":
    main()

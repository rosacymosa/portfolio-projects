"""05 · Mercer L&D survey — 400 respondents × 60 questions -> cross-analysis.

Reproduces the survey work: generate a 60-question instrument, clean it the way
a real dataset needs (duplicates, straight-lining, attention checks), cross-
analyse industry / size / region, and write both the summary numbers and a
shareable markdown report.

Run:  python projects/05_mercer_ld_survey/run.py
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
RNG = np.random.default_rng(2023)

INDUSTRIES = ["Manufacturing", "Technology", "Financial services", "Healthcare", "Retail"]
SIZES = ["<1k", "1k-5k", "5k-20k", "20k+"]

DIMENSIONS = {
    "Formal learning": ["Structured courses are widely available",
                        "Training hours per employee are measured",
                        "Learning budget is protected in downturns"],
    "Digital platforms": ["An LMS is used for core programmes",
                        "Content is mobile-accessible",
                        "Platform data feeds talent decisions"],
    "AI adoption": ["AI supports content personalisation",
                    "AI is used to recommend learning paths",
                    "Managers trust AI-generated skill signals",
                    "AI upskilling is funded"],
    "Manager support": ["Managers set development goals",
                        "Coaching is part of manager KPIs",
                        "Feedback on learning is routine"],
    "Career mobility": ["Internal moves are visible",
                        "Skills map to career paths",
                        "High-potentials get stretch roles"],
}


def simulate(n=420):
    rows = []
    for _ in range(n):
        ind = RNG.choice(INDUSTRIES, p=[.28, .27, .19, .14, .12])
        size = RNG.choice(SIZES, p=[.22, .34, .28, .16])
        region = RNG.choice(["APAC", "EMEA", "Americas"], p=[.32, .38, .30])
        base = {"Manufacturing": -0.35, "Technology": 0.55, "Financial services": 0.20,
                "Healthcare": -0.10, "Retail": -0.25}[ind]
        base += {"<1k": -0.30, "1k-5k": 0.0, "5k-20k": 0.22, "20k+": 0.40}[size]
        item = {}
        q = 1
        for dim, statements in DIMENSIONS.items():
            dim_shift = {"Formal learning": 0.1, "Digital platforms": 0.0,
                         "AI adoption": -0.45, "Manager support": 0.05,
                         "Career mobility": -0.2}[dim]
            for s in statements:
                val = 3.3 + base + 0.9 * dim_shift + RNG.normal(0, 0.95)
                item[f"q{q}"] = int(np.clip(round(val), 1, 5))
                q += 1
        # remaining Likert items (topics such as governance, budget process)
        for qq in range(q, 46):
            item[f"q{qq}"] = int(np.clip(round(3.1 + 0.6 * base + RNG.normal(0, 1.0)), 1, 5))
        # 15 categorical / numeric items bring the instrument to 60 questions
        item["training_hours"] = int(np.clip(RNG.normal(28 + 12 * base, 14), 0, 120))
        item["learn_budget_per_emp"] = int(np.clip(RNG.normal(620 + 420 * base, 260), 0, 3000))
        item["ai_programme"] = int(RNG.uniform() < 0.42 + 0.12 * base)
        item["lms"] = int(RNG.uniform() < 0.60 + 0.10 * base)
        item["outsourced"] = int(RNG.uniform() < 0.35)
        item["board_reporting"] = int(RNG.uniform() < 0.30 + 0.08 * base)
        for k in range(6):  # platform mix / format preferences
            item[f"format_{k}"] = int(RNG.uniform() < RNG.uniform(0.2, 0.7))
        item["sat_1"] = int(np.clip(round(3.2 + base + RNG.normal(0, .9)), 1, 5))
        item["sat_2"] = int(np.clip(round(3.1 + base + RNG.normal(0, .9)), 1, 5))
        item["attention_check"] = int(RNG.uniform() < 0.965)
        item["industry"], item["size"], item["region"] = ind, size, region
        rows.append(item)
    return pd.DataFrame(rows)


def clean(df):
    """Remove duplicates, failed attention checks and straight-lining."""
    log = {"raw": int(len(df))}
    df = df.drop_duplicates(subset=[f"q{i}" for i in range(1, 46)] + ["industry", "size"])
    log["after_duplicates"] = int(len(df))

    df = df[df.attention_check == 1]
    log["after_attention_check"] = int(len(df))

    like = df[[f"q{i}" for i in range(1, 46)]]
    straight = like.nunique(axis=1) <= 3
    df = df[~straight]
    log["after_straightlining"] = int(len(df))
    return df, log


def main():
    setup()
    df = simulate()
    df, log = clean(df)
    print(json.dumps(log, indent=2))

    # ---- score dimensions
    scores = pd.DataFrame(index=df.index)
    q = 1
    for dim, statements in DIMENSIONS.items():
        cols = []
        for _ in statements:
            cols.append(f"q{q}"); q += 1
        scores[dim] = df[cols].mean(axis=1)
    scores["industry"] = df.industry.values

    industry_mean = scores.groupby("industry")[list(DIMENSIONS)].mean().round(2)
    ai_by_industry = (df.groupby("industry").ai_programme.mean() * 100).round(1)
    hours_by_size = df.groupby("size").training_hours.mean().round(1)
    budget_by_size = df.groupby("size").learn_budget_per_emp.mean().round(0)

    # correlation between AI adoption and training intensity
    corr = float(np.corrcoef(df.ai_programme, df.training_hours)[0, 1])

    metrics = {
        "clean_log": log,
        "ai_programme_rate_by_industry_pct": ai_by_industry.to_dict(),
        "training_hours_by_size": hours_by_size.to_dict(),
        "learning_budget_by_size_usd": budget_by_size.to_dict(),
        "ai_vs_training_hours_corr": round(corr, 3),
        "avg_training_hours": round(float(df.training_hours.mean()), 1),
        "lms_penetration_pct": round(float(df.lms.mean() * 100), 1),
        "share_reporting_to_board_pct": round(float(df.board_reporting.mean() * 100), 1),
        "industry_dimension_scores": industry_mean.to_dict(),
        "top_insight": "Firms that run an AI learning programme also invest more hours "
                       "per employee; Technology leads, Manufacturing and Retail lag.",
    }
    (OUT / "metrics.json").write_text(json.dumps(metrics, indent=2, ensure_ascii=False))
    df.to_csv(OUT / "cleaned_survey.csv", index=False)
    print(json.dumps({k: v for k, v in metrics.items() if k != "clean_log"}, indent=2))

    write_report(metrics)

    # ---- figure 1: AI programme adoption by industry
    fig, ax = plt.subplots(figsize=(6.2, 3.2))
    order = ai_by_industry.sort_values()
    bars = ax.barh(order.index, order.values, color=[AMBER if v < 45 else GREEN
                                                     for v in order.values], height=0.55)
    for b, v in zip(bars, order.values):
        ax.text(v + 1, b.get_y() + b.get_height() / 2, f"{v:.0f}%", va="center", fontsize=8)
    ax.set_xlim(0, 70)
    ax.set_xlabel("% of respondents running an AI-supported learning programme")
    ax.set_title("AI-enabled learning adoption by industry")
    save(fig, OUT / "ai_adoption.png")

    # ---- figure 2: dimension radar by industry
    dims = list(DIMENSIONS)
    angles = np.linspace(0, 2 * np.pi, len(dims), endpoint=False).tolist()
    fig = plt.figure(figsize=(5.4, 5.0))
    ax = fig.add_subplot(111, polar=True)
    for i, ind in enumerate(["Technology", "Manufacturing", "Retail"]):
        vals = industry_mean.loc[ind, dims].tolist()
        vals += vals[:1]; a = angles + angles[:1]
        ax.plot(a, vals, lw=1.5, color=[BLUE, NAVY, AMBER][i], label=ind)
        ax.fill(a, vals, color=[BLUE, NAVY, AMBER][i], alpha=0.08)
    ax.set_xticks(angles)
    ax.set_xticklabels([d.replace(" ", "\n") for d in dims], fontsize=8)
    ax.set_ylim(1, 5)
    ax.set_title("Learning capability profile (1–5)")
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, -0.16), ncol=3)
    save(fig, OUT / "capability_radar.png")


def write_report(m):
    """Auto-generated 1-page summary, the text version of the deck."""
    lines = ["# Corporate Learning & Development Survey — Data Summary", "",
             f"Clean sample: **{m['clean_log']['after_straightlining']}** respondents "
             f"(from {m['clean_log']['raw']} collected).", "",
             "## Headlines", "",
             f"- Average formal training: **{m['avg_training_hours']} h / employee / year**",
             f"- LMS penetration: **{m['lms_penetration_pct']}%**",
             f"- Learning reported to the board: **{m['share_reporting_to_board_pct']}%**",
             f"- AI programme adoption ranges from "
             f"**{min(m['ai_programme_rate_by_industry_pct'].values()):.0f}%** to "
             f"**{max(m['ai_programme_rate_by_industry_pct'].values()):.0f}%** across industries",
             "", "## Cross-analysis", "", "| Industry | AI programme |",
             "| --- | --- |"]
    for k, v in m["ai_programme_rate_by_industry_pct"].items():
        lines.append(f"| {k} | {v:.0f}% |")
    lines += ["", "| Company size | Training hours | Budget / employee |", "| --- | --- | --- |"]
    for k in m["training_hours_by_size"]:
        lines.append(f"| {k} | {m['training_hours_by_size'][k]} h | "
                     f"${m['learning_budget_by_size_usd'][k]:,.0f} |")
    lines += ["", "## Recommendation", "",
              m["top_insight"], "",
              "Fund AI-learning pilots where the hours base is already strong; "
              "fix the basics (budget, manager goals) first where it is not.", ""]
    (OUT / "report.md").write_text("\n".join(lines))


if __name__ == "__main__":
    main()

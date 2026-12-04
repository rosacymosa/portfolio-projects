"""03 · Resort revenue analytics — multi-source ETL, RevPAR, cancellation risk.

Reproduces the Venetian FP&A work:
  1. event bookings arrive as Outlook export text -> regex parser -> SQL-shaped table
  2. property / POS / event data -> 30 revenue centres -> occupancy, ADR, RevPAR
  3. booking-level cancellation classifier -> risk deciles -> re-sale priority

Run:  python projects/03_hotel_revpar_cancellation/run.py
"""
import json
import pathlib
import re
import sys
import time

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from common.style import setup, save, NAVY, BLUE, MUTED, GREEN, AMBER, RED  # noqa: E402

HERE = pathlib.Path(__file__).parent
OUT = HERE / "outputs"
FIX = HERE / "fixtures" / "outlook_exports"
OUT.mkdir(exist_ok=True)
FIX.mkdir(parents=True, exist_ok=True)
RNG = np.random.default_rng(2024)

EMAIL_RE = re.compile(
    r"Subject: EVENT CONFIRMED \| (?P<event>[^|]+) \| (?P<date>\d{4}-\d{2}-\d{2}) "
    r"\| (?P<attendance>\d+) guests \| (?P<revenue>\$[0-9,]+)\s*\n"
    r"Location: (?P<center>[^\n]+)", re.MULTILINE)


def write_fixtures(n=400):
    """Outlook 'Save as text' exports, one block per confirmed event."""
    centres = ["Grand Canal Shoppes", "Venetian Expo Hall A", "Palazzo Ballroom",
               "TAO Beach", "Gondola Rides", "Canyon Ranch Grill"]
    text = []
    for i in range(n):
        date = f"2024-{RNG.integers(6, 13):02d}-{RNG.integers(1, 28):02d}"
        text.append(
            f"From: events@venetian.com\nTo: fpa-team@venetian.com\n"
            f"Subject: EVENT CONFIRMED | Corporate Gala {i+1} | {date} "
            f"| {RNG.integers(150, 900)} guests | ${RNG.integers(40, 400):,}00\n"
            f"Location: {centres[i % len(centres)]}\n")
    (FIX / "confirmed_events.txt").write_text("\n".join(text))
    return FIX / "confirmed_events.txt"


def parse_emails(path):
    rows = []
    for m in EMAIL_RE.finditer(path.read_text()):
        rows.append({
            "event": m.group("event").strip(),
            "event_date": m.group("date"),
            "attendance": int(m.group("attendance")),
            "revenue": int(m.group("revenue").replace("$", "").replace(",", "")),
            "center": m.group("center").strip(),
        })
    return pd.DataFrame(rows)


def property_data(days=1095, centres=30):
    """Daily revenue and room metrics for 30 revenue centres."""
    dates = pd.date_range("2023-07-01", periods=days, freq="D")
    season = 1 + 0.18 * np.sin(np.arange(days) / 365 * 2 * np.pi - 1.2)
    rows = []
    for c in range(centres):
        base = RNG.uniform(8_000, 90_000)
        trend = np.linspace(0, RNG.uniform(-0.1, 0.15), days)
        noise = RNG.gamma(4, 1 / 4, days)
        rows.append(pd.DataFrame({
            "date": dates, "center_id": c,
            "center_revenue": base * season * (1 + trend) * noise,
        }))
    df = pd.concat(rows)
    rooms = pd.DataFrame({
        "date": dates,
        "rooms_available": 3600,
        "rooms_sold": (3600 * (0.72 * season + RNG.normal(0, 0.04, days))).clip(1200, 3600),
        "adr": (420 * season * (1 + 0.00006 * np.arange(days)) + RNG.normal(0, 18, days)),
    })
    rooms["occupancy"] = rooms.rooms_sold / rooms.rooms_available
    rooms["revpar"] = rooms.occupancy * rooms.adr
    return df, rooms


def booking_data(n=20000):
    lead = RNG.gamma(2.2, 14, n)
    channel = RNG.choice(["direct", "ota", "group", "casino"], n, p=[.32, .38, .2, .1])
    chan_risk = pd.Series(channel).map({"direct": -0.9, "ota": 0.35, "group": 0.55,
                                        "casino": -0.4}).values
    deposit = RNG.choice([0, 1], n, p=[.45, .55])
    prior_cancel = RNG.poisson(0.7, n)
    rate = RNG.choice(["flex", "advance", "package"], n, p=[.5, .3, .2])
    rate_risk = pd.Series(rate).map({"flex": 0.8, "advance": -0.9, "package": -0.2}).values
    z = (0.021 * lead + chan_risk + rate_risk - 0.55 * deposit
         + 0.36 * prior_cancel - 1.55)
    p = 1 / (1 + np.exp(-z))
    cancel = (RNG.uniform(0, 1, n) < p).astype(int)
    return pd.DataFrame({"lead_time": lead, "channel": channel, "deposit": deposit,
                         "prior_cancel": prior_cancel, "rate_plan": rate,
                         "cancelled": cancel})


def main():
    setup()
    t0 = time.perf_counter()
    path = write_fixtures()
    events = parse_emails(path)
    elapsed = time.perf_counter() - t0
    print(f"  parsed {len(events)} event emails in {elapsed*1000:.1f} ms")
    events.to_csv(OUT / "events_parsed.csv", index=False)

    centres, rooms = property_data()
    centres.to_csv(OUT / "revenue_centers.csv.gz", index=False, compression="gzip")

    monthly = rooms.set_index("date").resample("ME").agg(
        occupancy=("occupancy", "mean"), adr=("adr", "mean"), revpar=("revpar", "mean"))
    monthly["revpar_ma12"] = monthly.revpar.rolling(12).mean()
    monthly["target"] = 300.0
    # report on the trailing twelve months, but keep 24 months of history
    # so the 12-month moving average is actually a moving average
    view = monthly.iloc[-18:].copy()

    # variance vs target, and where the gap comes from
    gap = view.revpar - view.target
    metrics = {
        "etl_records_parsed": int(len(events)),
        "etl_wall_time_ms": round(elapsed * 1000, 1),
        "manual_baseline_min_per_record": 0.6,
        "manual_hours_if_done_by_hand": round(len(events) * 0.6 / 60, 2),
        "automated_minutes": round(elapsed / 60, 3),
        "per_record_ms": round(elapsed * 1000 / len(events), 3),
        "mean_occupancy": round(float(view.occupancy.mean()), 3),
        "mean_adr": round(float(view.adr.mean()), 1),
        "mean_revpar": round(float(view.revpar.mean()), 1),
        "months_above_target": int((view.revpar > view.target).sum()),
        "worst_variance_month": str(gap.idxmin().date()),
        "worst_variance": round(float(gap.min()), 1),
    }

    # ---- cancellation model
    bk = booking_data()
    X = pd.get_dummies(bk.drop(columns="cancelled"), columns=["channel", "rate_plan"])
    y = bk.cancelled
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.3, random_state=42, stratify=y)
    sc = StandardScaler().fit(Xtr.astype(float))
    lr = LogisticRegression(max_iter=800).fit(sc.transform(Xtr.astype(float)), ytr)
    rf = RandomForestClassifier(n_estimators=250, min_samples_leaf=8,
                                n_jobs=-1, random_state=42).fit(Xtr, ytr)
    prob_lr = lr.predict_proba(sc.transform(Xte.astype(float)))[:, 1]
    prob_rf = rf.predict_proba(Xte)[:, 1]
    metrics["cancellation"] = {
        "overall_rate": round(float(y.mean()), 3),
        "logit_auc": round(float(roc_auc_score(yte, prob_lr)), 3),
        "rf_auc": round(float(roc_auc_score(yte, prob_rf)), 3),
    }

    # risk deciles -> actual cancellation rate (the re-sale priority list)
    dec = pd.qcut(prob_rf, 10, labels=False, duplicates="drop")
    lift = pd.Series(yte).groupby(dec).mean()
    metrics["cancellation"]["risk_decile_rates"] = [round(float(v), 3) for v in lift]

    (OUT / "metrics.json").write_text(json.dumps(metrics, indent=2, ensure_ascii=False))
    print(json.dumps(metrics, indent=2))

    # ---- figure 1: RevPAR with target and 12-month moving average
    fig, ax = plt.subplots(figsize=(7.0, 3.5))
    ax.plot(view.index, view.revpar, color=NAVY, lw=1.3, marker="o", ms=3,
            label="RevPAR, monthly")
    ax.plot(view.index, view.revpar_ma12, color=BLUE, lw=1.8,
            label="12-month moving average")
    ax.axhline(300, color=AMBER, lw=1.0, ls="--", label="Target $300")
    ax.fill_between(view.index, view.revpar, 300,
                    where=view.revpar >= 300, color=GREEN, alpha=0.12)
    ax.fill_between(view.index, view.revpar, 300,
                    where=view.revpar < 300, color=RED, alpha=0.10)
    ax.set_ylabel("RevPAR, USD")
    ax.set_title("Rooms: occupancy × ADR, with variance against target")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=3)
    save(fig, OUT / "revpar_trend.png")

    # ---- figure 2: cancellation risk deciles
    fig, ax = plt.subplots(figsize=(6.2, 3.4))
    ax.bar(range(1, len(lift) + 1), lift.values, color=[GREEN] * 3 + [AMBER] * 4 + [RED] * 3,
           width=0.6)
    ax.set_xticks(range(1, len(lift) + 1))
    ax.set_xlabel("predicted risk decile (1 = safest, 10 = riskiest)")
    ax.set_ylabel("actual cancellation rate")
    ax.set_title("Risk deciles rank cancellations well enough to re-sell rooms")
    save(fig, OUT / "cancellation_deciles.png")


if __name__ == "__main__":
    main()

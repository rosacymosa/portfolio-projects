"""04 · Life-science commercial due diligence — U-CART revenue model + DCF.

Reproduces the KPMG advisory work: build a 15-year revenue ramp for a solid
tumour U-CART pipeline, discount it, and stress the assumptions the investment
committee will actually argue about (price, penetration, WACC).

Run:  python projects/04_kpmg_ucart_dcf/run.py
"""
import json
import pathlib
import sys

import numpy as np
import matplotlib.pyplot as plt

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from common.style import setup, save, NAVY, BLUE, MUTED, GREEN, AMBER, RED  # noqa: E402

OUT = pathlib.Path(__file__).parent / "outputs"
OUT.mkdir(exist_ok=True)

YEARS = 15
BASE = dict(
    eligible_patients=9_000,     # 3L+ solid tumour, US
    diagnosis_rate=0.52,         # captured by specialist centres
    peak_penetration=0.22,       # share of diagnosed patients treated
    ramp_years=5.0,
    price_per_course=185_000,    # list price, per infusion course
    courses_per_patient=1.15,
    cogs_ratio=0.28,
    sm_ratio=0.22,
    rnd_fixed=62_000_000,        # annual R&D, years 1-7 only
    tax_rate=0.21,
    wacc=0.12,
    terminal_growth=0.025,
    launch_year=1,
    cliff_year=10,               # loss of exclusivity / biosimilar entry
    erosion=0.10,
)


def revenue_curve(p):
    """S-shaped launch curve: slow uptake, specialist-centre capacity cap."""
    t = np.arange(1, YEARS + 1)
    x = (t - 0.8) / max(p["ramp_years"], 1e-9)
    adoption = 1 / (1 + np.exp(-2.9 * (x - 0.5)))
    adoption /= adoption.max() * 1.08          # normalise to peak = 1
    erosion = np.where(t > p["cliff_year"], (1 - p["erosion"]) ** (t - p["cliff_year"]), 1.0)
    patients = p["eligible_patients"] * p["diagnosis_rate"] * adoption * p["peak_penetration"]
    courses = patients * p["courses_per_patient"] * erosion
    return courses * p["price_per_course"], patients


def cashflows(p):
    rev, patients = revenue_curve(p)
    gross = rev * (1 - p["cogs_ratio"])
    sm = rev * p["sm_ratio"]
    rnd = np.where(np.arange(1, YEARS + 1) <= 7, p["rnd_fixed"], 0.0)
    ebit = gross - sm - rnd
    nopat = np.where(ebit > 0, ebit * (1 - p["tax_rate"]), ebit)
    return nopat


def npv(p):
    cf = cashflows(p)
    t = np.arange(1, YEARS + 1)
    df = 1 / (1 + p["wacc"]) ** t
    pv_explicit = float((cf * df).sum())
    terminal = cf[-1] * (1 + p["terminal_growth"]) / (p["wacc"] - p["terminal_growth"])
    pv_terminal = terminal / (1 + p["wacc"]) ** YEARS
    return pv_explicit, pv_terminal


def main():
    setup()
    rev, patients = revenue_curve(BASE)
    pv_explicit, pv_terminal = npv(BASE)

    # risk-adjusted case: slower ramp, lower peak share
    risk = dict(BASE, peak_penetration=0.15, ramp_years=7.0)
    rev_risk, _ = revenue_curve(risk)

    metrics = {
        "peak_annual_revenue_musd": round(float(rev.max()) / 1e6, 1),
        "peak_year": int(np.argmax(rev) + 1),
        "patients_at_peak": int(patients.max()),
        "npv_explicit_musd": round(pv_explicit / 1e6, 1),
        "npv_terminal_musd": round(pv_terminal / 1e6, 1),
        "ev_musd": round((pv_explicit + pv_terminal) / 1e6, 1),
        "terminal_share_pct": round(pv_terminal / (pv_explicit + pv_terminal) * 100, 1),
        "funding_round_musd": 30,
    }

    # ---- sensitivity grid: WACC × peak penetration
    waccs = np.arange(0.08, 0.1701, 0.01)
    pens = np.arange(0.10, 0.3001, 0.02)
    grid = np.zeros((len(waccs), len(pens)))
    for i, w in enumerate(waccs):
        for j, pen in enumerate(pens):
            grid[i, j] = sum(npv(dict(BASE, wacc=float(w), peak_penetration=float(pen)))) / 1e6

    # ---- tornado: +/- moves on the four contested assumptions
    swings = []
    for key, delta in [("price_per_course", 0.2), ("peak_penetration", 0.3),
                       ("diagnosis_rate", 0.2), ("wacc", 0.02)]:
        up = npv(dict(BASE, **{key: BASE[key] * (1 + delta) if key != "wacc"
                               else BASE[key] + delta}))
        down = npv(dict(BASE, **{key: BASE[key] * (1 - delta) if key != "wacc"
                                 else BASE[key] - delta}))
        base_ev = sum((pv_explicit, pv_terminal)) / 1e6
        swings.append((key, sum(up) / 1e6 - base_ev, sum(down) / 1e6 - base_ev))

    metrics["base_ev_musd"] = round(sum((pv_explicit, pv_terminal)) / 1e6, 1)
    (OUT / "metrics.json").write_text(json.dumps(metrics, indent=2, ensure_ascii=False))
    print(json.dumps(metrics, indent=2))

    # ---- figure 1: revenue ramp, base vs risk-adjusted
    years = np.arange(1, YEARS + 1)
    fig, ax = plt.subplots(figsize=(7.0, 3.4))
    ax.bar(years, rev / 1e6, color=NAVY, width=0.62, label="Base case")
    ax.plot(years, rev_risk / 1e6, color=AMBER, lw=1.8, marker="o", ms=3,
            label="Risk-adjusted (slower ramp, 15% peak share)")
    ax.set_xlabel("year from launch")
    ax.set_ylabel("revenue, USD m")
    ax.set_title("U-CART revenue ramp: specialist-centre capacity sets the ceiling")
    ax.legend(loc="upper left")
    save(fig, OUT / "revenue_ramp.png")

    # ---- figure 2: WACC × penetration heatmap
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    im = ax.imshow(grid, origin="lower", aspect="auto", cmap="RdYlGn",
                   extent=[pens.min() * 100, pens.max() * 100, waccs.min() * 100,
                           waccs.max() * 100], vmin=-500, vmax=3000)
    ax.grid(False)
    ax.contour(pens * 100, waccs * 100, grid, levels=[0], colors="black", linewidths=0.8)
    ax.set_xlabel("peak penetration of diagnosed patients, %")
    ax.set_ylabel("WACC, %")
    ax.set_title("Enterprise value sensitivity, USD m (black line = break-even)")
    fig.colorbar(im, ax=ax, fraction=0.038, pad=0.03, label="EV, USD m")
    save(fig, OUT / "dcf_sensitivity.png")

    # ---- figure 3: tornado
    names = [s[0].replace("_", " ") for s in swings]
    fig, ax = plt.subplots(figsize=(6.2, 3.0))
    for i, (_, up, down) in enumerate(swings):
        ax.barh(i, up, color=GREEN, height=0.5)
        ax.barh(i, down, color=RED, height=0.5)
        ax.text(up + 30, i, f"{up:+.0f}", va="center", fontsize=7, color=GREEN)
        ax.text(down - 30, i, f"{down:+.0f}", va="center", ha="right", fontsize=7, color=RED)
    ax.set_yticks(range(len(names)), names)
    ax.axvline(0, color=NAVY, lw=1)
    ax.set_xlabel("change in enterprise value, USD m")
    ax.set_title("What moves the valuation most")
    save(fig, OUT / "tornado.png")


if __name__ == "__main__":
    main()

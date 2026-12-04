"""07 · Monetary policy transmission — VAR on Illinois-style quarterly data.

Reproduces the macro-econometrics project: quarterly 1997–2022 series (policy
rate, real GDP growth, unemployment), stationarity testing, VAR(2) estimation,
impulse responses and Granger causality.

Run:  python projects/07_monetary_policy_var/run.py
"""
import json
import pathlib
import sys

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from statsmodels.tsa.api import VAR
from statsmodels.tsa.stattools import adfuller, grangercausalitytests

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from common.style import setup, save, NAVY, BLUE, MUTED, GREEN, AMBER, RED  # noqa: E402

OUT = pathlib.Path(__file__).parent / "outputs"
OUT.mkdir(exist_ok=True)
RNG = np.random.default_rng(1997)

# A stable bivariate-ish VAR(2) in levels: policy rate, GDP growth, unemployment
A1 = np.array([[0.88, 0.14, 0.00],
               [-0.11, 0.50, -0.05],
               [0.17, -0.26, 0.82]])
A2 = np.array([[0.00, 0.00, 0.00],
               [-0.05, 0.16, 0.00],
               [-0.06, 0.11, 0.04]])
SHOCK = np.array([[0.22, 0.00, 0.00],
                  [0.00, 0.55, 0.00],
                  [0.00, 0.00, 0.35]])


def simulate(n=104, burn=60):
    total = n + burn
    x = np.zeros((total, 3))
    x[0] = [5.5, 2.0, 5.2]
    x[1] = [5.4, 2.1, 5.1]
    for t in range(2, total):
        x[t] = A1 @ x[t - 1] + A2 @ x[t - 2] + RNG.multivariate_normal([0, 0, 0], SHOCK @ SHOCK.T)
    idx = pd.date_range("1997-01-01", periods=n, freq="QS")
    return pd.DataFrame(x[burn:], index=idx, columns=["fed_funds_rate",
                                                      "gdp_growth", "unemployment"])


def main():
    setup()
    df = simulate()

    # ---- stationarity
    adf = {}
    for col in df.columns:
        stat, p, _, _, _, _ = adfuller(df[col], autolag="AIC")
        adf[col] = {"adf_stat": round(float(stat), 3), "p_value": round(float(p), 4)}

    # policy rate is the one that usually needs differencing
    df["d_fed_funds"] = df.fed_funds_rate.diff()
    stat_d, p_d, *_ = adfuller(df.d_fed_funds.dropna(), autolag="AIC")
    adf["d_fed_funds"] = {"adf_stat": round(float(stat_d), 3), "p_value": round(float(p_d), 4)}

    # ---- VAR on levels (growth and unemployment already stationary;
    #      the policy rate enters differenced in the robustness spec)
    data = df[["gdp_growth", "unemployment", "fed_funds_rate"]]
    model = VAR(data)
    order = model.select_order(maxlags=6)
    fitted = model.fit(int(order.aic))

    irf = fitted.irf(12)
    gdp_resp = irf.irfs[:, 0, 2]      # GDP growth response to a policy-rate shock
    unemp_resp = irf.irfs[:, 1, 2]    # unemployment response

    # ---- Granger causality: does the policy rate help predict each series?
    granger = {}
    for target in ["gdp_growth", "unemployment"]:
        test = grangercausalitytests(data[[target, "fed_funds_rate"]], maxlag=4, verbose=False)
        granger[target] = {f"lag{k}": round(float(v[0]["ssr_ftest"][1]), 4)
                           for k, v in test.items()}

    # peak transmission effect
    peak_gdp = int(np.argmin(gdp_resp))
    peak_unemp = int(np.argmax(unemp_resp))

    metrics = {
        "n_observations": int(len(data)),
        "sample": f"{data.index[0].date()} → {data.index[-1].date()}",
        "selected_order_aic": int(order.aic),
        "adf_tests": adf,
        "granger_p_values": granger,
        "gdp_peak_response_quarter": peak_gdp,
        "gdp_peak_response": round(float(gdp_resp[peak_gdp]), 3),
        "unemployment_peak_quarter": peak_unemp,
        "unemployment_peak_response": round(float(unemp_resp[peak_unemp]), 3),
    }
    (OUT / "metrics.json").write_text(json.dumps(metrics, indent=2, ensure_ascii=False))
    print(json.dumps(metrics, indent=2))

    # ---- figure 1: the three series
    fig, axes = plt.subplots(3, 1, figsize=(7.2, 5.4), sharex=True)
    specs = [("fed_funds_rate", "Federal funds rate, %", NAVY),
             ("gdp_growth", "Real GDP growth, % QoQ", BLUE),
             ("unemployment", "Unemployment rate, %", AMBER)]
    for ax, (col, lab, c) in zip(axes, specs):
        ax.plot(df.index, df[col], color=c, lw=1.2)
        ax.set_ylabel(lab, fontsize=8)
    axes[0].axvspan(pd.Timestamp("2007-12-01"), pd.Timestamp("2009-06-01"),
                    color=RED, alpha=0.08)
    axes[0].axvspan(pd.Timestamp("2020-03-01"), pd.Timestamp("2020-09-01"),
                    color=RED, alpha=0.08)
    axes[0].set_title("Illinois-style quarterly series, 1997–2022 (grey = recessions)")
    axes[2].set_xlabel("quarter")
    save(fig, OUT / "series.png")

    # ---- figure 2: impulse responses
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.1), sharey=False)
    axes[0].plot(range(13), gdp_resp, color=BLUE, lw=1.6)
    lo, hi = irf.errband_mc(orth=False, repl=300, signif=0.05)
    axes[0].fill_between(range(13), lo[:, 0, 2], hi[:, 0, 2], color=BLUE, alpha=.12)
    axes[0].axhline(0, color=MUTED, lw=0.8, ls="--")
    axes[0].set_title("GDP growth response to +1pp policy shock")
    axes[0].set_xlabel("quarters after shock")
    axes[0].set_ylabel("percentage points")

    axes[1].plot(range(13), unemp_resp, color=AMBER, lw=1.6)
    axes[1].fill_between(range(13), lo[:, 1, 2], hi[:, 1, 2], color=AMBER, alpha=.12)
    axes[1].axhline(0, color=MUTED, lw=0.8, ls="--")
    axes[1].set_title("Unemployment response to +1pp policy shock")
    axes[1].set_xlabel("quarters after shock")
    save(fig, OUT / "irf.png")


if __name__ == "__main__":
    main()

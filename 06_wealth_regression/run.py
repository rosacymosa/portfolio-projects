"""06 · Household wealth modelling — OLS / Ridge / LASSO / stepwise on SIPP-like data.

Reproduces the UC San Diego econometrics project: a 1991 SIPP-style household
extract, log-transformed predictors, five linear model families, and model
selection by cross-validated error (MSPE) rather than in-sample R².

Run:  python projects/06_wealth_regression/run.py
"""
import json
import pathlib
import sys

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression, RidgeCV, LassoCV
from sklearn.model_selection import KFold, cross_val_predict
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import mean_squared_error, r2_score

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from common.style import setup, save, NAVY, BLUE, MUTED, GREEN, AMBER, RED  # noqa: E402

OUT = pathlib.Path(__file__).parent / "outputs"
OUT.mkdir(exist_ok=True)
RNG = np.random.default_rng(1991)


def simulate(n=20000):
    """Employed households, age 25–64; wealth in thousands of 1991 dollars."""
    age = RNG.integers(25, 65, n)
    income = np.exp(RNG.normal(np.log(38 + 0.9 * (age - 25) + 18), 0.55, n))
    dual = (RNG.uniform(0, 1, n) < 0.42).astype(int)
    edu = RNG.choice([0, 1, 2, 3], n, p=[0.16, 0.34, 0.32, 0.18])  # <HS..BA+
    married = (RNG.uniform(0, 1, n) < 0.62).astype(int)
    kids = RNG.poisson(0.9, n)
    region = RNG.choice(["NE", "MW", "S", "W"], n, p=[.2, .24, .34, .22])
    home = np.exp(RNG.normal(np.log(income * 2.4), 0.5, n)) * (RNG.uniform(0, 1, n) < 0.68)

    # wealth engine: savings from income, home equity, age profile, education
    wealth = (0.55 * income * (1 + 0.4 * dual) * (1 + 0.22 * edu)
              + 0.35 * home
              + 1.9 * (age - 25) ** 1.25
              + 6 * married * income * 0.2
              - 4.2 * kids * income * 0.1
              + RNG.normal(0, 55, n))
    wealth = np.clip(wealth, -60, None)

    df = pd.DataFrame({
        "age": age, "log_income": np.log(income), "dual_income": dual,
        "education": edu, "married": married, "kids": kids,
        "log_home_value": np.log(home + 1), "owns_home": (home > 0).astype(int),
        "region": region, "wealth_k": wealth,
    })
    return pd.get_dummies(df, columns=["region"], drop_first=True)


def forward_select(X, y, max_features=9, cv=5):
    """Greedy forward selection scored by cross-validated MSPE."""
    kf = KFold(cv, shuffle=True, random_state=42)
    chosen, remaining = [], list(X.columns)
    best = np.inf
    while remaining and len(chosen) < max_features:
        scores = []
        for c in remaining:
            trial = chosen + [c]
            pred = cross_val_predict(LinearRegression(), X[trial], y, cv=kf)
            scores.append((mean_squared_error(y, pred), c))
        mse, c = min(scores)
        if mse >= best - 1e-4:
            break
        best = mse
        chosen.append(c)
        remaining.remove(c)
    return chosen, best


def main():
    setup()
    df = simulate()
    y = df.pop("wealth_k").values
    X = df

    kf = KFold(5, shuffle=True, random_state=42)
    models = {}
    preds = {}

    # OLS on everything
    ols = LinearRegression().fit(X, y)
    preds["OLS"] = cross_val_predict(LinearRegression(), X, y, cv=kf)

    # Ridge / LASSO with internal CV on the training folds
    ridge = make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-2, 3, 40)))
    lasso = make_pipeline(StandardScaler(), LassoCV(alphas=np.logspace(-2, 2, 40),
                                                    cv=5, max_iter=5000))
    preds["Ridge"] = cross_val_predict(ridge, X, y, cv=kf)
    preds["LASSO"] = cross_val_predict(lasso, X, y, cv=kf)

    # stepwise (forward) selection
    cols, _ = forward_select(X, y)
    preds["Stepwise"] = cross_val_predict(LinearRegression(), X[cols], y, cv=kf)

    metrics = {}
    for name, pred in preds.items():
        metrics[name] = {
            "cv_mse": round(float(mean_squared_error(y, pred)), 1),
            "cv_r2": round(float(r2_score(y, pred)), 3),
            "n_features": len(cols) if name == "Stepwise" else int(X.shape[1]),
        }

    lasso.fit(X, y)
    coefs = pd.Series(lasso.named_steps["lassocv"].coef_, index=X.columns)
    metrics["lasso_nonzero_features"] = int((np.abs(coefs) > 1e-8).sum())
    metrics["stepwise_selected"] = cols
    metrics["ols_r2_full_sample"] = round(float(ols.score(X, y)), 3)
    metrics["best_model"] = min(metrics, key=lambda k: metrics[k].get("cv_mse", np.inf)
                                if isinstance(metrics[k], dict) else np.inf)

    (OUT / "metrics.json").write_text(json.dumps(metrics, indent=2, ensure_ascii=False))
    print(json.dumps(metrics, indent=2))
    df.assign(wealth_k=y).to_csv(OUT / "households.csv.gz", index=False, compression="gzip")

    # ---- figure 1: cross-validated MSPE by model
    names = ["OLS", "Ridge", "LASSO", "Stepwise"]
    mses = [metrics[n]["cv_mse"] for n in names]
    fig, ax = plt.subplots(figsize=(6.0, 3.1))
    bars = ax.bar(names, mses, color=[MUTED, BLUE, NAVY, GREEN], width=0.55)
    for b, v in zip(bars, mses):
        ax.text(b.get_x() + b.get_width() / 2, v + 40, f"{v:,.0f}", ha="center", fontsize=8)
    ax.set_ylabel("cross-validated MSPE (USD k²)")
    ax.set_title("Shrinkage buys stability, not magic: MSPE by model")
    save(fig, OUT / "model_comparison.png")

    # ---- figure 2: predicted vs actual (LASSO)
    fig, ax = plt.subplots(figsize=(4.9, 4.4))
    ax.scatter(y, preds["LASSO"], s=3, alpha=0.35, color=NAVY, linewidths=0)
    lim = [y.min(), np.percentile(y, 99.5)]
    ax.plot(lim, lim, color=RED, lw=1, ls="--", label="45° line")
    ax.set_xlim(lim); ax.set_ylim(lim)
    ax.set_xlabel("actual wealth, USD k")
    ax.set_ylabel("predicted wealth, USD k")
    ax.set_title(f"LASSO: R² = {metrics['LASSO']['cv_r2']:.2f} (5-fold CV)")
    ax.legend(loc="upper left")
    save(fig, OUT / "pred_vs_actual.png")

    # ---- figure 3: coefficients
    top = coefs.reindex(coefs.abs().sort_values(ascending=False).index)[:9][::-1]
    fig, ax = plt.subplots(figsize=(6.0, 3.4))
    colors = [GREEN if v > 0 else RED for v in top.values]
    ax.barh(top.index, top.values, color=colors, height=0.55)
    ax.axvline(0, color=NAVY, lw=1)
    ax.set_xlabel("LASSO coefficient (standardised)")
    ax.set_title("What predicts household wealth")
    save(fig, OUT / "coefficients.png")


if __name__ == "__main__":
    main()

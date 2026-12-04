"""02 · Cross-border K-beauty e-commerce — RFM segmentation, churn model, ROC.

Reproduces the retention work: 50k-customer RFM table -> KMeans segmentation
-> churn classifier -> campaign targeting logic, with the usual metrics
(silhouette, recall, AUC) written to outputs/metrics.json.

Run:  python projects/02_ecommerce_rfm_churn/run.py
"""
import json
import pathlib
import sys

import numpy as np
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (roc_auc_score, roc_curve, recall_score,
                             silhouette_score)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from common.style import setup, save, NAVY, BLUE, MUTED, GREEN, AMBER, RED  # noqa: E402

OUT = pathlib.Path(__file__).parent / "outputs"
OUT.mkdir(exist_ok=True)
RNG = np.random.default_rng(7)

SEGMENTS = [
    # name, weight, recency days, frequency /yr, avg order value
    ("VIP loyal",   0.09, (10, 25),  (14, 22), (260, 380)),
    ("Loyal",       0.22, (30, 55),  (7, 12),  (150, 220)),
    ("Promising",   0.26, (45, 80),  (3, 6),   (90, 150)),
    ("At risk",     0.27, (110, 175),(2, 4),   (70, 110)),
    ("Dormant",     0.16, (220, 320),(0.6, 1.5),(40, 70)),
]


def simulate_customers(n=50000):
    weights = np.array([s[1] for s in SEGMENTS]); weights /= weights.sum()
    seg_idx = RNG.choice(len(SEGMENTS), size=n, p=weights)

    recency, frequency, monetary, seg_name = [], [], [], []
    for i, (name, _, r_rng, f_rng, m_rng) in enumerate(SEGMENTS):
        k = int((seg_idx == i).sum())
        recency.append(RNG.uniform(*r_rng, k))
        frequency.append(RNG.uniform(*f_rng, k))
        monetary.append(RNG.lognormal(np.log(np.mean(m_rng)), 0.35, k))
        seg_name += [name] * k

    r = np.concatenate(recency)
    f = np.concatenate(frequency)
    m = np.concatenate(monetary)

    # churn = no purchase in the next 90 days.
    # Base hazard per segment, plus a mild recency drift and label noise so the
    # problem stays realistically hard (AUC ≈ 0.8 rather than 0.95+).
    base = {name: rate for name, rate in
            zip([s[0] for s in SEGMENTS], [0.04, 0.08, 0.22, 0.48, 0.65])}
    p_churn = np.array([base[s] for s in seg_name])
    p_churn += 0.0006 * (r - 110) + RNG.normal(0, 0.10, n)
    p_churn = np.clip(p_churn, 0.02, 0.95)
    churn = (RNG.uniform(0, 1, n) < p_churn).astype(int)

    # CRM export noise: recency buckets and frequency counts are never exact
    r_obs = np.clip(r + RNG.normal(0, 14, n), 0, 365)
    f_obs = np.clip(f + RNG.normal(0, 0.9, n), 0, 30)

    return dict(recency=r_obs, frequency=f_obs, monetary=m,
                segment=np.array(seg_name), churn=churn)


def main():
    setup()
    print("simulating 50,000 customer RFM records ...")
    df = simulate_customers()
    r, f, m, churn = df["recency"], df["frequency"], df["monetary"], df["churn"]
    X = np.column_stack([np.log1p(f), r, np.log1p(m)])

    # ---- segmentation
    Xs = StandardScaler().fit_transform(X)
    km = KMeans(n_clusters=5, n_init=20, random_state=42).fit(Xs)
    sil = float(silhouette_score(Xs, km.labels_, sample_size=8000, random_state=42))
    print(f"  k=5 silhouette = {sil:.3f}")

    # ---- churn models
    Xtr, Xte, ytr, yte, itr, ite = train_test_split(
        Xs, churn, np.arange(len(churn)), test_size=0.3, random_state=42, stratify=churn)

    models = {
        "LogisticRegression": LogisticRegression(max_iter=1000, class_weight="balanced"),
        "RandomForest": RandomForestClassifier(n_estimators=300, min_samples_leaf=4,
                                               class_weight="balanced", n_jobs=-1,
                                               random_state=42),
        "HistGradientBoosting": HistGradientBoostingClassifier(max_iter=250,
                                                               random_state=42),
    }
    metrics, roc = {}, {}
    for name, mdl in models.items():
        mdl.fit(Xtr, ytr)
        prob = mdl.predict_proba(Xte)[:, 1]
        auc = roc_auc_score(yte, prob)
        rec = recall_score(yte, (prob >= 0.5).astype(int))
        metrics[name] = {"auc": round(float(auc), 3), "recall@0.5": round(float(rec), 3)}
        roc[name] = roc_curve(yte, prob)
        print(f"  {name:<22} AUC={auc:.3f}  recall={rec:.3f}")

    best = max(metrics, key=lambda k: metrics[k]["auc"])
    metrics["best_model"] = best
    metrics["silhouette_k5"] = round(sil, 3)
    metrics["overall_churn_rate"] = round(float(churn.mean()), 3)

    # campaign sizing: target the top-decile risk group
    prob_best = models[best].predict_proba(Xte)[:, 1]
    top10 = prob_best >= np.quantile(prob_best, 0.90)
    metrics["top_decile_capture_rate"] = round(float(yte[top10].mean()), 3)

    # segment-level churn to prioritise retention budget
    seg_rate = {}
    for s in df["segment"]:
        pass
    for s in np.unique(df["segment"]):
        seg_rate[s] = round(float(churn[df["segment"] == s].mean()), 3)
    metrics["churn_rate_by_segment"] = seg_rate

    (OUT / "metrics.json").write_text(json.dumps(metrics, indent=2, ensure_ascii=False))
    print(json.dumps(metrics, indent=2))

    # ---- figure 1: RFM landscape
    sub = RNG.choice(len(r), 6000, replace=False)
    palette = [NAVY, BLUE, GREEN, AMBER, RED]
    fig, ax = plt.subplots(figsize=(6.4, 4.4))
    for i in range(5):
        lab = km.labels_[sub] == i
        ax.scatter(r[sub][lab], f[sub][lab], s=7, alpha=0.55, linewidths=0,
                   color=palette[i], label=f"cluster {i}")
    ax.set_yscale("log")
    ax.set_xlabel("recency (days since last order)")
    ax.set_ylabel("frequency (orders / 12m, log)")
    ax.set_title("Customer segmentation on recency × frequency")
    ax.legend(markerscale=2, loc="upper right", ncol=2)
    save(fig, OUT / "rfm_segments.png")

    # ---- figure 2: churn rate by RFM segment
    names = [s[0] for s in SEGMENTS]
    rates = [seg_rate[n] for n in names]
    fig, ax = plt.subplots(figsize=(6.0, 3.4))
    bars = ax.bar(names, rates, color=[GREEN, GREEN, AMBER, AMBER, RED], width=0.55)
    for b, v in zip(bars, rates):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.015, f"{v*100:.0f}%",
                ha="center", fontsize=8, color=NAVY)
    ax.set_ylim(0, max(rates) * 1.25)
    ax.set_ylabel("observed churn rate")
    ax.set_title("Churn concentrates in the at-risk and dormant segments")
    save(fig, OUT / "churn_by_segment.png")

    # ---- figure 3: ROC
    fig, ax = plt.subplots(figsize=(4.8, 4.4))
    for i, (name, (fpr, tpr, _)) in enumerate(roc.items()):
        ax.plot(fpr, tpr, lw=1.6, color=[NAVY, BLUE, GREEN][i],
                label=f"{name}  AUC={metrics[name]['auc']:.2f}")
    ax.plot([0, 1], [0, 1], ls="--", lw=0.8, color=MUTED)
    ax.set_xlabel("false positive rate")
    ax.set_ylabel("true positive rate")
    ax.set_title("Churn model comparison")
    ax.legend(loc="lower right")
    save(fig, OUT / "roc_curves.png")


if __name__ == "__main__":
    main()

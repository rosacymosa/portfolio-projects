"""01 · Industrial equipment diagnosis — vibration features + fault classifier.

Reproduces the steel-mill online monitoring work:
  raw vibration windows -> time/frequency features -> band-energy decomposition
  -> RandomForest / HistGradientBoosting -> recall & false-alarm reporting.

Run:  python projects/01_industrial_vibration_diagnosis/run.py
"""
import json
import pathlib
import sys

import numpy as np
import matplotlib.pyplot as plt
from scipy import signal, stats
from sklearn.ensemble import (RandomForestClassifier,
                              HistGradientBoostingClassifier)
from sklearn.model_selection import train_test_split
from sklearn.metrics import (confusion_matrix, recall_score, f1_score,
                             precision_score, roc_auc_score)
from sklearn.preprocessing import label_binarize

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from common.style import setup, save, NAVY, BLUE, MUTED, GREEN, AMBER, RED  # noqa: E402

OUT = pathlib.Path(__file__).parent / "outputs"
OUT.mkdir(exist_ok=True)
RNG = np.random.default_rng(42)

FS = 2000            # sampling rate, Hz
N = 2000             # 1-second window
F0 = 29.8            # shaft rotation frequency, Hz
CLASSES = ["normal", "imbalance", "looseness", "gear_wear",
           "bearing_outer", "bearing_inner"]
BANDS = [(0, 250), (250, 500), (500, 750), (750, 1000)]


def simulate(cond, snr_db, amp=1.0):
    """Physics-flavoured synthetic vibration: harmonics + condition signature."""
    t = np.arange(N) / FS
    x = (0.60 * np.sin(2 * np.pi * F0 * t)
         + 0.25 * np.sin(2 * np.pi * 2 * F0 * t + 1.1)
         + 0.14 * np.sin(2 * np.pi * 3 * F0 * t + 0.4))
    x *= amp * RNG.uniform(0.60, 1.45)
    sev = RNG.uniform(0.30, 1.0)   # incipient faults are weak, not textbook

    if cond == "imbalance":
        x += 1.15 * sev * amp * np.sin(2 * np.pi * F0 * t + 0.3)
    elif cond == "looseness":
        x += 0.85 * sev * amp * np.tanh(3 * np.sin(2 * np.pi * F0 * t))  # clipped impacts
    elif cond == "gear_wear":
        fm = 5 * F0
        x += sev * amp * (0.70 * np.sin(2 * np.pi * fm * t)
                    + 0.40 * np.sin(2 * np.pi * (fm - F0) * t)
                    + 0.30 * np.sin(2 * np.pi * (fm + F0) * t))
    elif cond.startswith("bearing"):
        fc = 3.58 * F0 if cond.endswith("outer") else 5.42 * F0
        spike = np.zeros(N)
        spike[np.arange(0, N, max(1, int(FS / fc)))] = 1.0
        kernel = np.exp(-np.arange(48) / 11.0)
        spike = np.convolve(spike, kernel, mode="same")
        x += 1.30 * sev * amp * spike * np.sign(np.sin(2 * np.pi * 0.7 * t))

    noise_sigma = np.std(x) / (10 ** (snr_db / 20))
    x = x + 0.05 * np.std(x) * RNG.normal(0, 1, N)  # broadband floor
    return x + RNG.normal(0, noise_sigma, N)


def features(x):
    """12 features: 6 time-domain + 4 band energies + 2 envelope descriptors."""
    absx = np.abs(x)
    f, pxx = signal.welch(x, FS, nperseg=512, scaling="density")

    feats = {
        "rms": np.sqrt(np.mean(x ** 2)),
        "kurtosis": stats.kurtosis(x),
        "crest": absx.max() / (np.sqrt(np.mean(x ** 2)) + 1e-9),
        "peak": absx.max(),
        "shape": np.sqrt(np.mean(x ** 2)) / (absx.mean() + 1e-9),
        "skew": stats.skew(x),
    }

    total = pxx.sum() + 1e-12
    for lo, hi in BANDS:
        mask = (f >= lo) & (f < hi)
        feats[f"band_{lo}_{hi}"] = pxx[mask].sum() / total

    env = np.abs(signal.hilbert(x))
    env = env - env.mean()
    env_spec = np.abs(np.fft.rfft(env)) ** 2
    feats["env_peak_ratio"] = env_spec[8:].max() / (env_spec.sum() + 1e-12)
    feats["spectral_centroid"] = (f * pxx).sum() / total
    return feats


def build_dataset(n_per_class=220):
    rows, labels = [], []
    for cond in CLASSES:
        for _ in range(n_per_class):
            snr = RNG.uniform(-2, 14)         # sensor noise varies on site
            rows.append(features(simulate(cond, snr)))
            labels.append(cond)
    cols = [c for c in rows[0]]
    return np.array([[r[c] for c in cols] for r in rows]), np.array(labels), cols


def main():
    setup()
    print("building synthetic condition dataset ...")
    X, y, cols = build_dataset()

    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.3,
                                          random_state=42, stratify=y)

    rf = RandomForestClassifier(n_estimators=300, min_samples_leaf=2,
                                random_state=42, n_jobs=-1).fit(Xtr, ytr)
    hgb = HistGradientBoostingClassifier(max_depth=6, max_iter=300,
                                         random_state=42).fit(Xtr, ytr)

    pred_rf, pred_hgb = rf.predict(Xte), hgb.predict(Xte)
    m = {}
    for name, pred in (("random_forest", pred_rf), ("hgb", pred_hgb)):
        m[name] = {
            "macro_recall": round(float(recall_score(yte, pred, average="macro")), 3),
            "macro_f1": round(float(f1_score(yte, pred, average="macro")), 3),
            "macro_precision": round(float(precision_score(yte, pred, average="macro")), 3),
            "auc_ovr": round(float(roc_auc_score(
                label_binarize(yte, classes=list(rf.classes_)),
                rf.predict_proba(Xte), multi_class="ovr", average="macro")), 3)
            if name == "random_forest" else None
        }

    # false-alarm rate: normal windows flagged as any fault
    normal_idx = yte == "normal"
    fa_rf = float((pred_rf[normal_idx] != "normal").mean())
    fa_hgb = float((pred_hgb[normal_idx] != "normal").mean())
    m["false_alarm_rate"] = {"random_forest": round(fa_rf, 3),
                             "hgb": round(fa_hgb, 3)}
    m["n_train"], m["n_test"] = int(len(Xtr)), int(len(Xte))

    # per-class recall (the number operations actually cares about)
    per_class = {}
    for c in CLASSES:
        mask = yte == c
        per_class[c] = round(float((pred_rf[mask] == c).mean()), 3)
    m["per_class_recall"] = per_class

    (OUT / "metrics.json").write_text(json.dumps(m, indent=2, ensure_ascii=False))
    print(json.dumps(m, indent=2))

    # ---- figure 1: waveform signature, normal vs bearing outer race fault
    fig, axes = plt.subplots(2, 1, figsize=(7.2, 3.9), sharex=True)
    t = np.arange(N) / FS * 1000
    for ax, cond, color, lab in (
            (axes[0], "normal", GREEN, "Normal baseline"),
            (axes[1], "bearing_outer", RED, "Bearing outer-race fault")):
        ax.plot(t, simulate(cond, 12), lw=0.8, color=color)
        ax.set_title(lab, fontsize=9)
        ax.set_ylabel("acceleration (g)")
    axes[1].set_xlabel("time (ms)")
    save(fig, OUT / "waveform.png")

    # ---- figure 2: confusion matrix
    cm = confusion_matrix(yte, pred_rf, labels=CLASSES, normalize="true")
    fig, ax = plt.subplots(figsize=(5.6, 4.6))
    im = ax.imshow(cm, cmap="Blues", vmin=0, vmax=1)
    ax.grid(False)
    ax.set_xticks(range(len(CLASSES)), [c.replace("_", "\n") for c in CLASSES],
                  rotation=0, fontsize=7)
    ax.set_yticks(range(len(CLASSES)), [c.replace("_", " ").title() for c in CLASSES],
                  fontsize=7)
    for i in range(len(CLASSES)):
        for j in range(len(CLASSES)):
            ax.text(j, i, f"{cm[i, j]:.2f}", ha="center", va="center", fontsize=7,
                    color="white" if cm[i, j] > 0.55 else MUTED)
    ax.set_title("Random Forest · normalised confusion matrix")
    ax.set_xlabel("predicted")
    ax.set_ylabel("actual")
    fig.colorbar(im, ax=ax, fraction=0.035, pad=0.03)
    save(fig, OUT / "confusion_matrix.png")

    # ---- figure 3: which features carry the signal
    fi = np.array(rf.feature_importances_)
    order = np.argsort(fi)
    fig, ax = plt.subplots(figsize=(5.4, 4.0))
    ax.barh([cols[i] for i in order], fi[order], color=NAVY, height=0.55)
    ax.set_title("Feature importance")
    ax.set_xlabel("mean decrease in impurity")
    save(fig, OUT / "feature_importance.png")


if __name__ == "__main__":
    main()

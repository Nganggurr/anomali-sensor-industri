"""Logika deteksi anomali sensor industri (Isolation Forest & One-Class SVM)."""
import json
import urllib.request

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.metrics import average_precision_score, precision_recall_curve
from sklearn.preprocessing import StandardScaler
from sklearn.svm import OneClassSVM

NAB = "https://raw.githubusercontent.com/numenta/NAB/master"
DATASETS = {
    "Suhu mesin (NAB: machine_temperature_system_failure)": "realKnownCause/machine_temperature_system_failure.csv",
    "Latensi request AWS (NAB: ec2_request_latency_system_failure)": "realKnownCause/ec2_request_latency_system_failure.csv",
}


def load_nab(key: str):
    """Ambil data + label window anomali dari repo NAB (GitHub)."""
    df = pd.read_csv(f"{NAB}/data/{key}", parse_dates=["timestamp"])
    with urllib.request.urlopen(f"{NAB}/labels/combined_windows.json", timeout=30) as r:
        windows = json.load(r).get(key, [])
    y = np.zeros(len(df), dtype=int)
    for s, e in windows:
        y[(df["timestamp"] >= pd.Timestamp(s)) & (df["timestamp"] <= pd.Timestamp(e))] = 1
    return df, y


def make_synthetic(n=3000, seed=42):
    """Data sensor sintetis dengan anomali yang disisipkan (cadangan jika offline)."""
    rng = np.random.default_rng(seed)
    t = pd.date_range("2024-01-01", periods=n, freq="5min")
    v = 70 + 5 * np.sin(np.arange(n) / 60) + rng.normal(0, 0.8, n)
    y = np.zeros(n, dtype=int)
    for _ in range(8):
        i = rng.integers(100, n - 60)
        v[i:i + 25] += rng.choice([-1, 1]) * rng.uniform(8, 15)
        y[i:i + 25] = 1
    return pd.DataFrame({"timestamp": t, "value": v}), y


def build_features(values: pd.Series, window: int) -> pd.DataFrame:
    s = values.astype(float)
    f = pd.DataFrame({"value": s})
    f["roll_mean"] = s.rolling(window, min_periods=1).mean()
    f["roll_std"] = s.rolling(window, min_periods=1).std().fillna(0)
    f["diff1"] = s.diff().fillna(0)
    f["dev_from_mean"] = s - f["roll_mean"]
    return f


def score_anomaly(features: pd.DataFrame, model_name: str, contamination: float,
                  max_fit=4000, seed=42) -> np.ndarray:
    """Skor anomali: makin tinggi = makin anomali."""
    X = StandardScaler().fit_transform(features.values)
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(X), size=min(len(X), max_fit), replace=False)
    if model_name == "Isolation Forest":
        m = IsolationForest(n_estimators=200, contamination=contamination, random_state=seed)
    else:
        m = OneClassSVM(kernel="rbf", gamma="scale", nu=max(contamination, 0.001))
    m.fit(X[idx])
    return -m.decision_function(X)


def evaluate(y_true, scores, threshold):
    pred = (scores >= threshold).astype(int)
    tp = int(((pred == 1) & (y_true == 1)).sum())
    fp = int(((pred == 1) & (y_true == 0)).sum())
    fn = int(((pred == 0) & (y_true == 1)).sum())
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    return {"PR-AUC": float(average_precision_score(y_true, scores)),
            "Precision": prec, "Recall": rec, "F1": f1,
            "TP": tp, "FP (false alarm)": fp, "FN": fn}, pred


def best_f1_threshold(y_true, scores):
    p, r, th = precision_recall_curve(y_true, scores)
    f1 = 2 * p[:-1] * r[:-1] / np.clip(p[:-1] + r[:-1], 1e-9, None)
    return float(th[int(np.argmax(f1))])

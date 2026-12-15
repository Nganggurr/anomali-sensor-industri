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


def evaluate(y_true, scores, threshold, pred=None):
    if pred is None:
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


# ---------- Kejadian anomali ----------
FEATURE_CAUSE = {
    "value": "Nilai sensor ekstrem",
    "roll_mean": "Rata-rata bergeser",
    "roll_std": "Fluktuasi tidak stabil",
    "diff1": "Perubahan mendadak",
    "dev_from_mean": "Menyimpang dari pola lokal",
}
EVENT_COLS = ["ID", "Mulai", "Selesai", "Durasi", "Titik", "Tingkat", "Penyebab utama",
              "Skor puncak", "Nilai di puncak", "_s", "_e"]


def segments(labels):
    """Daftar (awal, akhir) indeks untuk setiap blok 1 berurutan."""
    d = np.diff(np.r_[0, np.asarray(labels).astype(int), 0])
    return list(zip(np.where(d == 1)[0], np.where(d == -1)[0] - 1))


def clean_predictions(pred, min_len=1, max_gap=0):
    """Gabungkan blok yang jedanya <= max_gap, lalu buang blok yang lebih pendek dari min_len."""
    pred = np.asarray(pred).astype(int).copy()
    if max_gap > 0:
        segs = segments(pred)
        for (_, e1), (s2, _) in zip(segs, segs[1:]):
            if s2 - e1 - 1 <= max_gap:
                pred[e1 + 1:s2] = 1
    if min_len > 1:
        for s, e in segments(pred):
            if e - s + 1 < min_len:
                pred[s:e + 1] = 0
    return pred


def build_events(pred, scores, thr, df, feats) -> pd.DataFrame:
    """Ubah titik anomali menjadi daftar kejadian lengkap dengan tingkat dan penyebab utama."""
    segs = segments(pred)
    if not segs:
        return pd.DataFrame(columns=EVENT_COLS)
    z = ((feats - feats.mean()) / feats.std().replace(0, 1)).abs().fillna(0)
    ts = df["timestamp"]
    step = ts.diff().median()
    step = step if pd.notna(step) else pd.Timedelta(0)
    span = max(float(np.max(scores)) - thr, 1e-9)
    rows = []
    for i, (s, e) in enumerate(segs, 1):
        sc = scores[s:e + 1]
        ratio = (sc.max() - thr) / span
        level = "Kritis" if ratio >= 0.66 else "Tinggi" if ratio >= 0.33 else "Waspada"
        rows.append({
            "ID": i, "Mulai": ts.iloc[s], "Selesai": ts.iloc[e],
            "Durasi": ts.iloc[e] - ts.iloc[s] + step, "Titik": e - s + 1, "Tingkat": level,
            "Penyebab utama": FEATURE_CAUSE[z.iloc[s:e + 1].mean().idxmax()],
            "Skor puncak": float(sc.max()),
            "Nilai di puncak": float(df["value"].iloc[s + int(np.argmax(sc))]),
            "_s": s, "_e": e,
        })
    return pd.DataFrame(rows, columns=EVENT_COLS)


def event_metrics(y_true, pred, ts):
    """Evaluasi per kejadian: berapa window label yang tertangkap dan seberapa cepat."""
    y_true = np.asarray(y_true).astype(int)
    wins, evs = segments(y_true), segments(pred)
    hit, delays = 0, []
    for s, e in wins:
        idx = np.where(np.asarray(pred)[s:e + 1] == 1)[0]
        if len(idx):
            hit += 1
            delays.append(ts.iloc[s + int(idx[0])] - ts.iloc[s])
    return {
        "windows": len(wins), "hit": hit,
        "false_events": sum(1 for s, e in evs if not y_true[s:e + 1].any()),
        "mean_delay": sum(delays, pd.Timedelta(0)) / len(delays) if delays else None,
    }

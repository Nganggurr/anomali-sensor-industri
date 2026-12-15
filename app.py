import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import anomaly as A

st.set_page_config(page_title="Deteksi Anomali Sensor Industri", page_icon="🏭", layout="wide")
st.title("🏭 Deteksi Anomali Sensor Industri")
st.caption("Proyek Akhir Machine Learning No. 22 · Maulana Yoga Syahputra · "
           "Isolation Forest vs One-Class SVM · Metrik: PR-AUC, Recall, F1")

# ---------- Sidebar ----------
st.sidebar.header("1. Data")
src = st.sidebar.radio("Sumber data", ["NAB (GitHub)", "Unggah CSV", "Data sintetis"])
y = None
try:
    if src == "NAB (GitHub)":
        name = st.sidebar.selectbox("Dataset", list(A.DATASETS))
        df, y = st.cache_data(A.load_nab)(A.DATASETS[name])
    elif src == "Unggah CSV":
        up = st.sidebar.file_uploader("CSV: kolom timestamp, value (opsional: label 0/1)", type="csv")
        if up is None:
            st.info("Unggah CSV dengan kolom `timestamp` dan `value` (kolom `label` opsional).")
            st.stop()
        df = pd.read_csv(up, parse_dates=["timestamp"])
        y = df["label"].to_numpy() if "label" in df else None
    else:
        df, y = A.make_synthetic()
except Exception as e:  # jaringan gagal dsb.
    st.warning(f"Gagal memuat data ({e}). Memakai data sintetis.")
    df, y = A.make_synthetic()

st.sidebar.header("2. Model")
model = st.sidebar.selectbox("Algoritma", ["Isolation Forest", "One-Class SVM"])
window = st.sidebar.slider("Jendela rolling (titik data)", 5, 100, 24)
cont = st.sidebar.slider("Perkiraan proporsi anomali", 0.005, 0.20, 0.05, 0.005)

with st.spinner("Melatih model..."):
    feats = A.build_features(df["value"], window)
    scores = A.score_anomaly(feats, model, cont)

st.sidebar.header("3. Threshold")
pct = st.sidebar.slider("Persentil skor sebagai threshold", 80.0, 99.9, 95.0, 0.1)
thr = float(np.percentile(scores, pct))
if y is not None and y.sum() > 0 and st.sidebar.button("Pakai threshold F1 terbaik"):
    thr = A.best_f1_threshold(y, scores)
    st.sidebar.success(f"Threshold F1 terbaik: {thr:.4f}")
pred = (scores >= thr).astype(int)

# ---------- Metrik ----------
c = st.columns(4)
c[0].metric("Jumlah titik data", f"{len(df):,}")
c[1].metric("Titik ditandai anomali", f"{int(pred.sum()):,}")
if y is not None and y.sum() > 0:
    m, pred = A.evaluate(y, scores, thr)
    c[2].metric("PR-AUC", f"{m['PR-AUC']:.3f}")
    c[3].metric("Recall / F1", f"{m['Recall']:.2f} / {m['F1']:.2f}")
else:
    c[2].metric("Threshold", f"{thr:.3f}")
    c[3].metric("Label", "tidak ada")

# ---------- Grafik ----------
tab1, tab2, tab3 = st.tabs(["📈 Deret waktu", "📊 Skor anomali", "🔍 Analisis false alarm"])
with tab1:
    fig = go.Figure()
    fig.add_scatter(x=df["timestamp"], y=df["value"], mode="lines", name="Sensor", line=dict(width=1))
    a = pred == 1
    fig.add_scatter(x=df["timestamp"][a], y=df["value"][a], mode="markers", name="Terdeteksi",
                    marker=dict(color="red", size=5))
    if y is not None and y.sum() > 0:
        g = y == 1
        fig.add_scatter(x=df["timestamp"][g], y=df["value"][g], mode="markers", name="Window anomali (label)",
                        marker=dict(color="orange", size=4, symbol="x"))
    fig.update_layout(height=450, margin=dict(l=10, r=10, t=30, b=10))
    st.plotly_chart(fig, use_container_width=True)
with tab2:
    fig2 = go.Figure()
    fig2.add_scatter(x=df["timestamp"], y=scores, mode="lines", name="Skor", line=dict(width=1))
    fig2.add_hline(y=thr, line_dash="dash", line_color="red", annotation_text="threshold")
    fig2.update_layout(height=400, margin=dict(l=10, r=10, t=30, b=10))
    st.plotly_chart(fig2, use_container_width=True)
with tab3:
    if y is not None and y.sum() > 0:
        st.dataframe(pd.DataFrame([m]).T.rename(columns={0: "Nilai"}))
        fa = df[(pred == 1) & (y == 0)].assign(skor=scores[(pred == 1) & (y == 0)])
        st.write(f"**{len(fa)} false alarm** (ditandai anomali, tetapi di luar window label). "
                 "Naikkan threshold untuk menurunkan false alarm, dengan konsekuensi recall turun.")
        st.dataframe(fa.sort_values("skor", ascending=False).head(200), use_container_width=True)
    else:
        st.info("Analisis false alarm memerlukan label. Gunakan dataset NAB, data sintetis, atau CSV berkolom `label`.")

st.download_button("⬇️ Unduh hasil (CSV)",
                   df.assign(skor_anomali=scores, anomali=pred).to_csv(index=False),
                   "hasil_deteksi_anomali.csv", "text/csv")

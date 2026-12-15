import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import anomaly as A

st.set_page_config(page_title="Deteksi Anomali Sensor Industri", page_icon="🏭", layout="wide")

# ---------- Gaya (CSS) ----------
INK, STEEL, ALARM, AMBER = "#16222E", "#3F5B73", "#D7263D", "#F2A100"
st.markdown(f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Sans:wght@400;500;600&family=IBM+Plex+Mono:wght@500&display=swap');
html, body, [class*="css"] {{ font-family: 'IBM Plex Sans', sans-serif; }}
.block-container {{ padding-top: 1.5rem; max-width: 1280px; }}
header[data-testid="stHeader"] {{ background: transparent; }}

.hero {{ background: {INK}; border-left: 6px solid {ALARM}; border-radius: 6px;
         padding: 1.3rem 1.6rem; margin-bottom: 1.2rem; }}
.hero h1 {{ margin: 0; padding: 0; color: #EDF0F3; font-size: 1.7rem; font-weight: 600; }}
.hero p {{ margin: .4rem 0 0; color: #A9B7C4; font-size: .92rem; }}

div[data-testid="stMetric"] {{ background: #fff; border: 1px solid #D5DCE3;
         border-left: 4px solid {STEEL}; border-radius: 4px; padding: .8rem 1rem; }}
div[data-testid="stMetricValue"] {{ font-family: 'IBM Plex Mono', monospace; font-weight: 500; }}
div[data-testid="column"]:nth-child(2) div[data-testid="stMetric"],
div[data-testid="stColumn"]:nth-child(2) div[data-testid="stMetric"] {{ border-left-color: {ALARM}; }}

div[data-testid="stPlotlyChart"] {{ background: #fff; border: 1px solid #D5DCE3;
         border-radius: 4px; padding: .4rem; }}
section[data-testid="stSidebar"] {{ border-right: 1px solid #CBD5DE; }}
section[data-testid="stSidebar"] h2 {{ font-size: 1.05rem; font-weight: 600; }}
button[data-baseweb="tab"] {{ font-weight: 500; }}
</style>
""", unsafe_allow_html=True)

st.markdown("""
<div class="hero">
  <h1>🏭 Deteksi Anomali Sensor Industri</h1>
  <p>Proyek Akhir Machine Learning No. 22 · Maulana Yoga Syahputra ·
     Isolation Forest vs One-Class SVM · Metrik: PR-AUC, Recall, F1</p>
</div>
""", unsafe_allow_html=True)


def segments(labels):
    """Daftar (awal, akhir) indeks untuk setiap blok label anomali berurutan."""
    d = np.diff(np.r_[0, np.asarray(labels).astype(int), 0])
    return list(zip(np.where(d == 1)[0], np.where(d == -1)[0] - 1))


def style(fig, height):
    fig.update_layout(
        height=height, margin=dict(l=10, r=10, t=10, b=10),
        paper_bgcolor="#fff", plot_bgcolor="#fff", hovermode="x unified",
        font=dict(family="IBM Plex Sans, sans-serif", color=INK),
        legend=dict(orientation="h", y=1.1, x=0),
    )
    fig.update_xaxes(gridcolor="#E6EBF0", showline=True, linecolor="#C4CED8")
    fig.update_yaxes(gridcolor="#E6EBF0")
    return fig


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
window = st.sidebar.slider("Jendela rolling (titik data)", 5, 100, 24,
                           help="Makin besar, fitur rata-rata dan simpangan makin halus.")
cont = st.sidebar.slider("Perkiraan proporsi anomali", 0.005, 0.20, 0.05, 0.005,
                         help="Perkiraan porsi data yang berupa anomali.")

with st.spinner("Melatih model..."):
    feats = A.build_features(df["value"], window)
    scores = A.score_anomaly(feats, model, cont)

st.sidebar.header("3. Threshold")
pct = st.sidebar.slider("Persentil skor sebagai threshold", 80.0, 99.9, 95.0, 0.1,
                        help="Titik dengan skor di atas threshold ditandai anomali.")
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

st.write("")

# ---------- Grafik ----------
tab1, tab2, tab3 = st.tabs(["📈 Deret waktu", "📊 Skor anomali", "🔍 Analisis false alarm"])
with tab1:
    fig = go.Figure()
    has_labels = y is not None and y.sum() > 0
    if has_labels:
        for s, e in segments(y)[:60]:
            fig.add_vrect(x0=df["timestamp"].iloc[s], x1=df["timestamp"].iloc[e],
                          fillcolor=AMBER, opacity=0.2, line_width=0, layer="below")
        fig.add_scatter(x=[None], y=[None], mode="markers", name="Window anomali (label)",
                        marker=dict(color=AMBER, symbol="square", size=11))
    fig.add_scatter(x=df["timestamp"], y=df["value"], mode="lines", name="Sensor",
                    line=dict(width=1.2, color=STEEL))
    a = pred == 1
    fig.add_scatter(x=df["timestamp"][a], y=df["value"][a], mode="markers", name="Terdeteksi",
                    marker=dict(color=ALARM, size=5))
    st.plotly_chart(style(fig, 460), use_container_width=True)
with tab2:
    fig2 = go.Figure()
    fig2.add_scatter(x=df["timestamp"], y=scores, mode="lines", name="Skor anomali",
                     line=dict(width=1.2, color=STEEL), fill="tozeroy",
                     fillcolor="rgba(63,91,115,0.10)")
    fig2.add_hline(y=thr, line_dash="dash", line_color=ALARM, annotation_text="threshold",
                   annotation_font_color=ALARM)
    st.plotly_chart(style(fig2, 400), use_container_width=True)
with tab3:
    if y is not None and y.sum() > 0:
        tabel = pd.Series(m).map(lambda v: f"{v:.3f}" if isinstance(v, float) else f"{v:,}")
        st.dataframe(tabel.to_frame("Nilai"), use_container_width=True)
        fa = df[(pred == 1) & (y == 0)].assign(skor=scores[(pred == 1) & (y == 0)])
        st.write(f"**{len(fa)} false alarm** (ditandai anomali, tetapi di luar window label). "
                 "Naikkan threshold untuk menurunkan false alarm, dengan konsekuensi recall turun.")
        st.dataframe(fa.sort_values("skor", ascending=False).head(200), use_container_width=True)
    else:
        st.info("Analisis false alarm memerlukan label. Gunakan dataset NAB, data sintetis, atau CSV berkolom `label`.")

st.write("")
st.download_button("⬇️ Unduh hasil (CSV)",
                   df.assign(skor_anomali=scores, anomali=pred).to_csv(index=False),
                   "hasil_deteksi_anomali.csv", "text/csv")

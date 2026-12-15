import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import anomaly as A

st.set_page_config(page_title="Deteksi Anomali Sensor Industri", page_icon="🏭", layout="wide")

# Palet: setiap panel membawa warna latar dan teksnya sendiri, jadi tetap terbaca di tema apa pun.
BG, PANEL, LINE = "#0E1621", "#16212F", "#26364A"
TEXT, MUTED = "#E6EDF5", "#8FA3B8"
SENSOR, ALARM, AMBER = "#6CB4EE", "#FF5A5F", "#F2B134"

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Sans:wght@400;500;600&family=IBM+Plex+Mono:wght@500&display=swap');
.stApp, .stMarkdown, button, input, textarea, .hero, .kpi { font-family: 'IBM Plex Sans', sans-serif; }
.block-container { padding-top: 1.6rem; max-width: 1280px; }
section[data-testid="stSidebar"] { background: #0B121B; border-right: 1px solid #26364A; }
section[data-testid="stSidebar"] h2 { font-size: 1.05rem; font-weight: 600; }

.hero { background: #16212F; border: 1px solid #26364A; border-left: 6px solid #FF5A5F;
        border-radius: 6px; padding: 1.3rem 1.6rem; margin-bottom: 1.1rem; }
.hero-t { color: #E6EDF5; font-size: 1.75rem; font-weight: 600; line-height: 1.2; }
.hero-s { color: #8FA3B8; font-size: .92rem; margin-top: .4rem; }
.chip { display: inline-block; border: 1px solid #26364A; border-radius: 999px; padding: .15rem .75rem;
        margin: .7rem .4rem 0 0; color: #B9C8D8; font-size: .8rem; background: #0E1621; }

.kpi { background: #16212F; border: 1px solid #26364A; border-top: 3px solid #6CB4EE;
       border-radius: 6px; padding: .9rem 1.1rem; }
.kpi-l { color: #8FA3B8; font-size: .85rem; margin-bottom: .3rem; }
.kpi-v { color: #E6EDF5; font-family: 'IBM Plex Mono', monospace; font-size: 1.9rem;
         font-weight: 500; line-height: 1.15; }

div[data-testid="stPlotlyChart"] { background: #16212F; border: 1px solid #26364A;
        border-radius: 6px; padding: .4rem; }
button[data-baseweb="tab"] { font-weight: 500; }
</style>
""", unsafe_allow_html=True)

hero_slot = st.empty()  # diisi setelah pilihan sidebar diketahui


def fmt_int(n):
    return f"{int(n):,}".replace(",", ".")


def kpi(col, label, value, color=SENSOR):
    col.markdown(f'<div class="kpi" style="border-top-color:{color}">'
                 f'<div class="kpi-l">{label}</div><div class="kpi-v">{value}</div></div>',
                 unsafe_allow_html=True)


def segments(labels):
    """Daftar (awal, akhir) indeks untuk setiap blok label anomali berurutan."""
    d = np.diff(np.r_[0, np.asarray(labels).astype(int), 0])
    return list(zip(np.where(d == 1)[0], np.where(d == -1)[0] - 1))


def style(fig, height):
    fig.update_layout(
        height=height, margin=dict(l=10, r=10, t=10, b=10),
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", hovermode="x unified",
        font=dict(family="IBM Plex Sans, sans-serif", color=TEXT),
        legend=dict(orientation="h", y=1.1, x=0, font=dict(color=TEXT)),
        hoverlabel=dict(bgcolor=BG, font_color=TEXT),
        modebar=dict(bgcolor="rgba(0,0,0,0)", color=MUTED, activecolor=TEXT),
    )
    fig.update_xaxes(gridcolor=LINE, linecolor=LINE, zerolinecolor=LINE, tickfont=dict(color=MUTED))
    fig.update_yaxes(gridcolor=LINE, linecolor=LINE, zerolinecolor=LINE, tickfont=dict(color=MUTED))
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

# ---------- Header ----------
hero_slot.markdown(f"""
<div class="hero">
  <div class="hero-t">🏭 Deteksi Anomali Sensor Industri</div>
  <div class="hero-s">Proyek Akhir Machine Learning No. 22 · Maulana Yoga Syahputra</div>
  <span class="chip">{src}</span><span class="chip">{model}</span>
  <span class="chip">jendela {window} titik</span><span class="chip">threshold persentil {pct:g}</span>
</div>
""", unsafe_allow_html=True)

# ---------- Metrik ----------
has_labels = y is not None and y.sum() > 0
if has_labels:
    m, pred = A.evaluate(y, scores, thr)
    c = st.columns(5)
    kpi(c[0], "Jumlah titik data", fmt_int(len(df)))
    kpi(c[1], "Ditandai anomali", fmt_int(pred.sum()), ALARM)
    kpi(c[2], "PR-AUC", f"{m['PR-AUC']:.3f}", AMBER)
    kpi(c[3], "Recall", f"{m['Recall']:.2f}", AMBER)
    kpi(c[4], "F1", f"{m['F1']:.2f}", AMBER)
else:
    c = st.columns(4)
    kpi(c[0], "Jumlah titik data", fmt_int(len(df)))
    kpi(c[1], "Ditandai anomali", fmt_int(pred.sum()), ALARM)
    kpi(c[2], "Threshold", f"{thr:.3f}", AMBER)
    kpi(c[3], "Label", "tidak ada", MUTED)

st.write("")

# ---------- Grafik ----------
tab1, tab2, tab3 = st.tabs(["📈 Deret waktu", "📊 Skor anomali", "🔍 Analisis false alarm"])
with tab1:
    fig = go.Figure()
    if has_labels:
        for s, e in segments(y)[:60]:
            fig.add_vrect(x0=df["timestamp"].iloc[s], x1=df["timestamp"].iloc[e],
                          fillcolor=AMBER, opacity=0.22, line_width=0, layer="below")
        fig.add_scatter(x=[None], y=[None], mode="markers", name="Window anomali (label)",
                        marker=dict(color=AMBER, symbol="square", size=11))
    fig.add_scatter(x=df["timestamp"], y=df["value"], mode="lines", name="Sensor",
                    line=dict(width=1.2, color=SENSOR))
    a = pred == 1
    fig.add_scatter(x=df["timestamp"][a], y=df["value"][a], mode="markers", name="Terdeteksi",
                    marker=dict(color=ALARM, size=5))
    st.plotly_chart(style(fig, 460), use_container_width=True, theme=None)
with tab2:
    fig2 = go.Figure()
    fig2.add_scatter(x=df["timestamp"], y=scores, mode="lines", name="Skor anomali",
                     line=dict(width=1.2, color=SENSOR), fill="tozeroy",
                     fillcolor="rgba(108,180,238,0.12)")
    fig2.add_hline(y=thr, line_dash="dash", line_color=ALARM, annotation_text="threshold",
                   annotation_font_color=ALARM)
    st.plotly_chart(style(fig2, 400), use_container_width=True, theme=None)
with tab3:
    if has_labels:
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

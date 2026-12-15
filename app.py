import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import anomaly as A

st.set_page_config(page_title="Deteksi Anomali Sensor Industri", page_icon="📟", layout="wide")

# Palet terang: satu aksen biru yang tenang, merah hanya untuk alarm, kuning hanya untuk window label.
BG, SURFACE, LINE = "#FFFFFF", "#F6F8FA", "#E3E8EE"
TEXT, MUTED = "#1F2933", "#6B7785"
ACCENT, ALARM, AMBER = "#2F6FDE", "#D93B4A", "#E0A526"

st.markdown(f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Sans:wght@400;500;600&display=swap');

html, body, .stApp, .stMarkdown, button, input, textarea, label {{
    font-family: 'IBM Plex Sans', sans-serif;
}}
.stApp {{ background: {BG}; color: {TEXT}; }}
.stApp p, .stApp label, .stApp h1, .stApp h2, .stApp h3 {{ color: {TEXT}; }}
header[data-testid="stHeader"] {{ background: {BG}; }}
.block-container {{ padding-top: 2.2rem; padding-bottom: 3rem; max-width: 1200px; }}
footer {{ visibility: hidden; }}

/* Sidebar */
section[data-testid="stSidebar"] {{ background: {SURFACE}; border-right: 1px solid {LINE}; }}
section[data-testid="stSidebar"] h2 {{
    font-size: .95rem; font-weight: 600; color: {TEXT}; margin-top: 1.2rem;
    padding-bottom: .4rem; border-bottom: 1px solid {LINE};
}}

/* Header */
.title {{ color: {TEXT}; font-size: 1.6rem; font-weight: 600; letter-spacing: -.01em; line-height: 1.25; }}
.sub {{ color: {MUTED}; font-size: .9rem; margin-top: .3rem; }}
.meta {{ display: flex; flex-wrap: wrap; gap: .4rem 1.8rem; margin: 1.1rem 0 1.6rem 0;
         padding: .8rem 0; border-top: 1px solid {LINE}; border-bottom: 1px solid {LINE}; }}
.meta span {{ color: {MUTED}; font-size: .82rem; }}
.meta b {{ color: {TEXT}; font-weight: 500; margin-left: .35rem; }}

/* Ringkasan angka */
.kpi {{ padding: .2rem 0 .2rem 1.1rem; border-left: 1px solid {LINE}; }}
.kpi-l {{ color: {MUTED}; font-size: .82rem; margin-bottom: .25rem; }}
.kpi-v {{ color: {TEXT}; font-size: 1.85rem; font-weight: 500; line-height: 1.15;
          font-variant-numeric: tabular-nums; letter-spacing: -.01em; }}

/* Tab */
button[data-baseweb="tab"] {{ font-weight: 500; font-size: .92rem; }}
div[data-baseweb="tab-border"] {{ background-color: {LINE}; }}
div[data-baseweb="tab-highlight"] {{ background-color: {ACCENT}; }}
button[data-baseweb="tab"][aria-selected="true"] {{ color: {ACCENT}; }}

/* Grafik: tanpa kotak, menyatu dengan latar */
div[data-testid="stPlotlyChart"] {{ padding: 0; }}

/* Tombol */
.stButton > button, .stDownloadButton > button {{
    border-radius: 6px; border: 1px solid {LINE}; background: {BG}; color: {TEXT}; font-weight: 500;
}}
.stButton > button:hover, .stDownloadButton > button:hover {{ border-color: {ACCENT}; color: {ACCENT}; }}
</style>
""", unsafe_allow_html=True)

head_slot = st.empty()  # diisi setelah pilihan sidebar diketahui


def fmt_int(n):
    return f"{int(n):,}".replace(",", ".")


def kpi(col, label, value, color=TEXT):
    col.markdown(f'<div class="kpi"><div class="kpi-l">{label}</div>'
                 f'<div class="kpi-v" style="color:{color}">{value}</div></div>',
                 unsafe_allow_html=True)


def fmt_dur(td):
    if pd.isna(td):
        return "-"
    d, rem = divmod(int(td.total_seconds() // 60), 1440)
    h, mn = divmod(rem, 60)
    parts = ([f"{d} hari"] if d else []) + ([f"{h} jam"] if h else [])
    if mn or not parts:
        parts.append(f"{mn} mnt")
    return " ".join(parts)


def style(fig, height):
    fig.update_layout(
        height=height, margin=dict(l=10, r=10, t=8, b=10),
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", hovermode="x unified",
        font=dict(family="IBM Plex Sans, sans-serif", color=TEXT, size=12),
        legend=dict(orientation="h", y=1.08, x=0, font=dict(color=MUTED, size=12)),
        hoverlabel=dict(bgcolor=SURFACE, bordercolor=LINE, font_color=TEXT),
        modebar=dict(bgcolor="rgba(0,0,0,0)", color=MUTED, activecolor=TEXT),
    )
    fig.update_xaxes(showgrid=False, linecolor=LINE, tickfont=dict(color=MUTED), zeroline=False, automargin=True)
    fig.update_yaxes(gridcolor=LINE, gridwidth=1, linecolor="rgba(0,0,0,0)",
                     tickfont=dict(color=MUTED), zeroline=False, automargin=True)
    return fig


# ---------- Sidebar ----------
st.sidebar.header("Data")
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
        df = pd.read_csv(up)
        if not {"timestamp", "value"} <= set(df.columns):
            st.error("CSV harus memiliki kolom `timestamp` dan `value`.")
            st.stop()
        df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")
        df["value"] = pd.to_numeric(df["value"], errors="coerce")
        y = df["label"].fillna(0).astype(int).to_numpy() if "label" in df else None
        ok = (df["timestamp"].notna() & df["value"].notna()).to_numpy()
        if not ok.all():
            st.sidebar.warning(f"{int((~ok).sum())} baris dibuang karena timestamp atau value tidak valid.")
        df = df[ok].reset_index(drop=True)
        y = y[ok] if y is not None else None
        if df.empty:
            st.error("Tidak ada baris valid. Periksa format kolom `timestamp` (contoh: 2024-01-01 00:05:00) dan `value` (angka).")
            st.stop()
    else:
        df, y = A.make_synthetic()
except Exception as e:  # jaringan gagal dsb.
    st.warning(f"Gagal memuat data ({e}). Memakai data sintetis.")
    df, y = A.make_synthetic()

st.sidebar.header("Model")
model = st.sidebar.selectbox("Algoritma", ["Isolation Forest", "One-Class SVM"])
window = st.sidebar.slider("Jendela rolling (titik data)", 5, 100, 24,
                           help="Makin besar, fitur rata-rata dan simpangan makin halus.")
cont = st.sidebar.slider("Perkiraan proporsi anomali", 0.005, 0.20, 0.05, 0.005,
                         help="Perkiraan porsi data yang berupa anomali.")

with st.spinner("Melatih model..."):
    feats = A.build_features(df["value"], window)
    scores = A.score_anomaly(feats, model, cont)

st.sidebar.header("Threshold")
pct = st.sidebar.slider("Persentil skor sebagai threshold", 80.0, 99.9, 95.0, 0.1,
                        help="Titik dengan skor di atas threshold ditandai anomali.")
thr = float(np.percentile(scores, pct))
if y is not None and y.sum() > 0 and st.sidebar.button("Pakai threshold F1 terbaik"):
    thr = A.best_f1_threshold(y, scores)
    st.sidebar.success(f"Threshold F1 terbaik: {thr:.4f}")

st.sidebar.header("Kejadian")
min_len = st.sidebar.slider("Durasi minimum (titik)", 1, 20, 1,
                            help="Lonjakan yang lebih pendek dari ini diabaikan. Cara cepat mengurangi false alarm.")
max_gap = st.sidebar.slider("Gabungkan jika jeda (titik)", 0, 20, 0,
                            help="Dua anomali yang berdekatan dianggap satu kejadian.")
pred = A.clean_predictions((scores >= thr).astype(int), min_len, max_gap)
events = A.build_events(pred, scores, thr, df, feats)

# ---------- Header ----------
head_slot.markdown(f"""
<div class="title">Deteksi Anomali Sensor Industri</div>
<div class="sub">Proyek Akhir Machine Learning No. 22 · Maulana Yoga Syahputra</div>
<div class="meta">
  <span>Sumber<b>{src}</b></span>
  <span>Model<b>{model}</b></span>
  <span>Jendela<b>{window} titik</b></span>
  <span>Threshold<b>persentil {pct:g}</b></span>
  <span>Kejadian<b>{len(events)}</b></span>
</div>
""", unsafe_allow_html=True)

# ---------- Metrik ----------
has_labels = y is not None and y.sum() > 0
if has_labels:
    m, _ = A.evaluate(y, scores, thr, pred)
    c = st.columns(5)
    kpi(c[0], "Jumlah titik data", fmt_int(len(df)))
    kpi(c[1], "Ditandai anomali", fmt_int(pred.sum()), ALARM)
    kpi(c[2], "PR-AUC", f"{m['PR-AUC']:.3f}")
    kpi(c[3], "Recall", f"{m['Recall']:.2f}")
    kpi(c[4], "F1", f"{m['F1']:.2f}")
else:
    c = st.columns(4)
    kpi(c[0], "Jumlah titik data", fmt_int(len(df)))
    kpi(c[1], "Ditandai anomali", fmt_int(pred.sum()), ALARM)
    kpi(c[2], "Threshold", f"{thr:.3f}")
    kpi(c[3], "Label", "tidak ada", MUTED)

st.write("")

# ---------- Grafik ----------
tab1, tab2, tab_ev, tab3 = st.tabs(["Deret waktu", "Skor anomali", "Kejadian anomali", "Analisis false alarm"])
with tab1:
    fig = go.Figure()
    if has_labels:
        for s, e in A.segments(y)[:60]:
            fig.add_vrect(x0=df["timestamp"].iloc[s], x1=df["timestamp"].iloc[e],
                          fillcolor=AMBER, opacity=0.20, line_width=0, layer="below")
        fig.add_scatter(x=[df["timestamp"].iloc[0]], y=[None], mode="markers", name="Window anomali (label)",
                        marker=dict(color=AMBER, symbol="square", size=10, opacity=0.6))
    fig.add_scatter(x=df["timestamp"], y=df["value"], mode="lines", name="Sensor",
                    line=dict(width=1.3, color=ACCENT))
    a = pred == 1
    fig.add_scatter(x=df["timestamp"][a], y=df["value"][a], mode="markers", name="Terdeteksi",
                    marker=dict(color=ALARM, size=5, opacity=0.9))
    fig.update_xaxes(type="date")
    st.plotly_chart(style(fig, 460), use_container_width=True, theme=None)
with tab2:
    fig2 = go.Figure()
    fig2.add_scatter(x=df["timestamp"], y=scores, mode="lines", name="Skor anomali",
                     line=dict(width=1.3, color=ACCENT), fill="tozeroy",
                     fillcolor="rgba(47,111,222,0.08)")
    fig2.add_hline(y=thr, line_dash="dash", line_width=1, line_color=ALARM,
                   annotation_text="threshold", annotation_font_color=ALARM)
    fig2.update_xaxes(type="date")
    st.plotly_chart(style(fig2, 400), use_container_width=True, theme=None)
with tab_ev:
    k = st.columns(3)
    kpi(k[0], "Kejadian anomali", fmt_int(len(events)))
    kpi(k[1], "Tingkat kritis", fmt_int((events["Tingkat"] == "Kritis").sum()), ALARM)
    kpi(k[2], "Durasi terlama", fmt_dur(events["Durasi"].max() if len(events) else pd.NaT))
    if has_labels:
        em = A.event_metrics(y, pred, df["timestamp"])
        st.write("")
        k2 = st.columns(3)
        kpi(k2[0], "Window label tertangkap", f"{em['hit']}/{em['windows']}")
        kpi(k2[1], "Rata-rata keterlambatan", fmt_dur(em["mean_delay"]) if em["mean_delay"] is not None else "-")
        kpi(k2[2], "Kejadian di luar label", fmt_int(em["false_events"]), ALARM)
    st.write("")
    if events.empty:
        st.info("Tidak ada kejadian pada pengaturan saat ini. Turunkan persentil threshold atau durasi minimum.")
    else:
        st.dataframe(events.drop(columns=["_s", "_e"]).assign(Durasi=events["Durasi"].map(fmt_dur)),
                     use_container_width=True, hide_index=True,
                     column_config={"Skor puncak": st.column_config.NumberColumn(format="%.3f"),
                                    "Nilai di puncak": st.column_config.NumberColumn(format="%.2f")})
        st.caption("Tingkat ditentukan dari seberapa jauh skor puncak melewati threshold. "
                   "Penyebab utama adalah fitur yang paling menyimpang selama kejadian berlangsung.")
        lab = {r.ID: f"Kejadian {r.ID}, {r.Mulai:%d/%m/%Y %H:%M}, {r.Tingkat}" for r in events.itertuples()}
        pick = st.selectbox("Telusuri kejadian", list(lab), format_func=lab.get)
        r = events[events["ID"] == pick].iloc[0]
        s0, e0 = int(r["_s"]), int(r["_e"])
        pad = max(int(r["Titik"]) * 2, 60)
        lo, hi = max(s0 - pad, 0), min(e0 + pad, len(df) - 1)
        seg = df.iloc[lo:hi + 1]
        fz = go.Figure()
        fz.add_vrect(x0=df["timestamp"].iloc[s0], x1=df["timestamp"].iloc[e0],
                     fillcolor=ALARM, opacity=0.12, line_width=0, layer="below")
        fz.add_scatter(x=seg["timestamp"], y=seg["value"], mode="lines", name="Sensor",
                       line=dict(width=1.5, color=ACCENT))
        inside = pred[lo:hi + 1] == 1
        fz.add_scatter(x=seg["timestamp"][inside], y=seg["value"][inside], mode="markers",
                       name="Terdeteksi", marker=dict(color=ALARM, size=6))
        fz.update_xaxes(type="date")
        st.markdown(f"**{r['Penyebab utama']}.** Skor puncak {r['Skor puncak']:.3f}, "
                    f"nilai sensor {r['Nilai di puncak']:.2f}, durasi {fmt_dur(r['Durasi'])}.")
        st.plotly_chart(style(fz, 320), use_container_width=True, theme=None)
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
d1, d2, _ = st.columns([1, 1, 3])
d1.download_button("Unduh hasil (CSV)",
                   df.assign(skor_anomali=scores, anomali=pred).to_csv(index=False),
                   "hasil_deteksi_anomali.csv", "text/csv")
d2.download_button("Unduh daftar kejadian (CSV)",
                   events.drop(columns=["_s", "_e"]).to_csv(index=False),
                   "kejadian_anomali.csv", "text/csv", disabled=events.empty)

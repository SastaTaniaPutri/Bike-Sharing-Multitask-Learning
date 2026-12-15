import os
import json
import base64
import joblib
import numpy as np
import pandas as pd
import streamlit as st
import tensorflow as tf

# =====================================================
# 1. KONFIGURASI HALAMAN DAN LOKASI FILE
# =====================================================
st.set_page_config(
    page_title="BIKEFLOW | Bike Sharing Prediction",
    page_icon="🚲",
    layout="wide",
    initial_sidebar_state="expanded",
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
ASSET_DIR = os.path.join(BASE_DIR, "assets")
HERO_IMAGE = os.path.join(ASSET_DIR, "bike_hero.png")
SIDEBAR_IMAGE = os.path.join(ASSET_DIR, "bike_background.png")
DETAIL_IMAGE = os.path.join(ASSET_DIR, "bike_detail.png")

MODEL_PATH = os.path.join(BASE_DIR, "model_multitask_bike_sharing.keras")
SCALER_X_PATH = os.path.join(BASE_DIR, "scaler_X.pkl")
SCALER_Y_PATH = os.path.join(BASE_DIR, "scaler_y.pkl")
FEATURE_PATH = os.path.join(BASE_DIR, "fitur_model.json")

# Dataset bersifat opsional untuk menampilkan ringkasan grafik.
# Prediksi tetap bisa berjalan walaupun file CSV tidak tersedia.
CANDIDATE_DATASETS = [
    os.path.join(BASE_DIR, "hour_cleaned.csv"),
    os.path.join(BASE_DIR, "hour.csv"),
]

EXPECTED_FEATURES = [
    "season", "yr", "mnth", "hr", "holiday", "weekday",
    "workingday", "weathersit", "temp", "atemp", "hum", "windspeed"
]

def image_to_data_uri(path):
    """Ubah gambar lokal menjadi data URI agar bisa dipakai sebagai CSS background."""
    if not os.path.exists(path):
        return ""
    try:
        with open(path, "rb") as image_file:
            encoded = base64.b64encode(image_file.read()).decode("ascii")
        return f"data:image/png;base64,{encoded}"
    except OSError:
        return ""


# =====================================================
# 2. DESAIN BIKEFLOW: EDITORIAL VINTAGE / SAGE & CREAM
# =====================================================
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Bodoni+Moda:wght@700;800;900&family=Cormorant+Garamond:wght@400;500;600;700&family=DM+Sans:wght@400;500;600;700&display=swap');

    :root {
        --sage-dark: #667C70;
        --sage: #8FA395;
        --sage-light: #E6ECE5;
        --cream: #F5F1E9;
        --paper: #FFFDF8;
        --ink: #354B40;
        --muted: #85847D;
        --line: #E4DED3;
        --blue-soft: #DCE6E8;
        --orange-soft: #F0E2D4;
    }

    html, body, [class*="css"] {
        font-family: 'DM Sans', sans-serif;
    }

    .stApp {
        background: var(--cream);
        color: var(--ink);
    }

    [data-testid="stHeader"] {
        background: rgba(245, 241, 233, 0.88);
    }

    [data-testid="stToolbar"] { right: 1rem; }

    .main .block-container {
        max-width: 1480px;
        padding-top: 1.5rem;
        padding-bottom: 2.7rem;
    }

    /* Sidebar */
    [data-testid="stSidebar"] {
        background: var(--sage-dark);
        border-right: 1px solid rgba(255,255,255,0.12);
    }

    [data-testid="stSidebar"] > div:first-child {
        background: var(--sage-dark);
    }

    [data-testid="stSidebar"] * {
        color: #FFFDF8;
    }

    [data-testid="stSidebar"] [data-testid="stRadio"] > label {
        color: #F7F4ED !important;
        font-size: 12px;
        font-weight: 700;
        letter-spacing: 1.4px;
        text-transform: uppercase;
        margin-bottom: 8px;
    }

    [data-testid="stSidebar"] [data-testid="stRadio"] label {
        border-radius: 28px;
        padding: 10px 13px;
        margin: 4px 0;
        transition: all .2s ease;
    }

    [data-testid="stSidebar"] [data-testid="stRadio"] label:hover {
        background: rgba(255,255,255,0.14);
    }

    [data-testid="stSidebar"] [data-testid="stRadio"] label p {
        color: #FFFDF8 !important;
        font-weight: 500;
    }

    [data-testid="stSidebar"] hr {
        border-color: rgba(255,255,255,0.25);
        margin: 1.25rem 0;
    }

    [data-testid="stSidebar"] [data-testid="stCaptionContainer"] {
        color: #E1E7DF !important;
    }

    .sidebar-brand {
        text-align: center;
        padding: 22px 8px 12px;
    }

    .sidebar-bicycle {
        font-size: 43px;
        line-height: 1.2;
        margin-bottom: 3px;
    }

    .sidebar-title {
        font-family: 'Cormorant Garamond', Georgia, serif;
        font-size: 35px;
        line-height: 1;
        font-weight: 700;
        letter-spacing: 1px;
        color: #FFFDF8;
    }

    .sidebar-subtitle {
        color: #E3E8DF;
        font-family: 'Cormorant Garamond', Georgia, serif;
        font-size: 16px;
        font-style: italic;
        margin-top: 6px;
    }

    .sidebar-method {
        background: rgba(255,253,248,0.12);
        border: 1px solid rgba(255,253,248,0.18);
        border-radius: 16px;
        padding: 15px;
        margin-top: 13px;
    }

    .sidebar-method-label {
        color: #E2E8DF;
        font-size: 10px;
        font-weight: 700;
        letter-spacing: 1.4px;
    }

    .sidebar-method-name {
        color: white;
        font-family: 'Cormorant Garamond', Georgia, serif;
        font-size: 23px;
        font-weight: 700;
        margin-top: 3px;
    }

    .sidebar-method-note {
        color: #E3E8DF;
        font-size: 11px;
        margin-top: 2px;
    }

    /* Hero */
    .hero-copy {
        padding: 15px 5px 14px 2px;
        min-height: 230px;
        display: flex;
        flex-direction: column;
        justify-content: center;
    }

    .hero-eyebrow {
        color: var(--sage-dark);
        font-size: 11px;
        font-weight: 700;
        letter-spacing: 2.4px;
        text-transform: uppercase;
        margin-bottom: 8px;
    }

    .hero-title {
        color: var(--ink);
        font-family: 'Bodoni Moda', 'Cormorant Garamond', Georgia, serif;
        font-size: clamp(58px, 5.2vw, 72px) !important;
        font-weight: 900;
        letter-spacing: -2.5px;
        line-height: .94;
        margin: 0;
        text-transform: uppercase;
        overflow-wrap: anywhere;
    }

    /* Judul BIKEFLOW di halaman utama dibuat jauh lebih besar seperti poster referensi. */
    .hero-title-home {
        font-size: clamp(76px, 8vw, 108px) !important;
        letter-spacing: -5px;
        line-height: .84;
        max-width: 100%;
    }

    .hero-description {
        color: #6F756D;
        font-family: 'Cormorant Garamond', Georgia, serif;
        font-size: 20px;
        font-style: italic;
        line-height: 1.35;
        margin-top: 13px;
        max-width: 550px;
    }

    .hero-tag {
        display: inline-block;
        color: var(--sage-dark);
        background: #E8ECE5;
        border: 1px solid #DDE4DA;
        border-radius: 25px;
        padding: 7px 13px;
        font-size: 11px;
        font-weight: 600;
        margin-top: 15px;
        width: fit-content;
    }

    .hero-sparkle {
        color: #8F8A7E;
        font-size: 20px;
        margin-left: 7px;
    }

    .stImage img {
        border-radius: 28px 86px 28px 86px;
        border: 1px solid rgba(92,111,97,0.16);
        box-shadow: 0 12px 28px rgba(53,75,64,0.09);
        object-fit: cover;
    }

    /* Section heading and panels */
    .section-heading {
        color: var(--ink);
        font-family: 'Cormorant Garamond', Georgia, serif;
        font-size: 27px;
        font-weight: 700;
        line-height: 1.1;
        margin: 21px 0 4px;
    }

    .section-description {
        color: var(--muted);
        font-size: 12px;
        line-height: 1.6;
        margin-bottom: 15px;
    }

    .paper-panel {
        background: var(--paper);
        border: 1px solid var(--line);
        border-radius: 23px;
        padding: 21px;
        box-shadow: 0 5px 18px rgba(53,75,64,0.035);
        margin-bottom: 14px;
    }

    .panel-title {
        color: var(--ink);
        font-family: 'Cormorant Garamond', Georgia, serif;
        font-size: 23px;
        font-weight: 700;
        margin-bottom: 7px;
    }

    .panel-copy {
        color: #73766F;
        font-size: 13px;
        line-height: 1.8;
    }

    /* Statistik */
    .stat-card {
        background: var(--paper);
        border: 1px solid var(--line);
        border-radius: 22px;
        padding: 18px 20px;
        min-height: 135px;
        box-shadow: 0 5px 18px rgba(53,75,64,0.035);
    }

    .stat-top {
        display: flex;
        align-items: center;
        gap: 12px;
        margin-bottom: 10px;
    }

    .stat-icon {
        width: 48px;
        height: 48px;
        min-width: 48px;
        border-radius: 50%;
        background: var(--sage-dark);
        color: #FFFDF8;
        display: flex;
        align-items: center;
        justify-content: center;
        font-size: 22px;
    }

    .stat-label {
        color: #74776F;
        font-size: 12px;
        font-weight: 600;
    }

    .stat-number {
        color: var(--ink);
        font-family: 'Cormorant Garamond', Georgia, serif;
        font-size: 36px;
        font-weight: 700;
        line-height: 1;
    }

    .stat-note {
        color: #8C8B83;
        font-size: 11px;
        margin-top: 5px;
    }

    /* Result cards */
    .result-card {
        border: 1px solid var(--line);
        border-radius: 22px;
        padding: 21px;
        min-height: 152px;
        background: var(--paper);
    }

    .result-card.casual { background: #E8EEE6; }
    .result-card.registered { background: #E5ECEE; }
    .result-card.total { background: #F0E6DA; }

    .result-icon { font-size: 22px; margin-bottom: 9px; }
    .result-label { color: #6F776F; font-size: 12px; font-weight: 700; }
    .result-number {
        color: var(--ink);
        font-family: 'Cormorant Garamond', Georgia, serif;
        font-size: 39px;
        font-weight: 700;
        line-height: 1.1;
        margin: 6px 0;
    }
    .result-caption { color: #81847C; font-size: 11px; }

    /* Form controls */
    .stTextInput input, .stNumberInput input, .stSelectbox div[data-baseweb="select"] > div {
        background: #FFFDF8;
        border-radius: 12px;
    }

    div[data-baseweb="select"] > div,
    div[data-baseweb="input"] > div {
        border-color: #D8DCCF;
        border-radius: 12px;
    }

    .stSlider [data-baseweb="slider"] { padding-top: 8px; }
    .stSlider [data-testid="stTickBar"] { background: #D7DFD5; }

    div.stButton > button,
    div[data-testid="stFormSubmitButton"] button {
        background: var(--ink);
        color: #FFFDF8;
        border: 1px solid var(--ink);
        border-radius: 28px;
        font-weight: 700;
        padding: 10px 20px;
        transition: all .2s ease;
    }

    div.stButton > button:hover,
    div[data-testid="stFormSubmitButton"] button:hover {
        background: var(--sage-dark);
        border-color: var(--sage-dark);
        color: white;
        transform: translateY(-1px);
    }

    div[data-testid="stMetric"] {
        background: var(--paper);
        border: 1px solid var(--line);
        border-radius: 17px;
        padding: 15px;
    }

    div[data-testid="stMetricLabel"] { color: #74776F; }
    div[data-testid="stMetricValue"] { color: var(--ink); }

    div[data-testid="stDataFrame"] {
        border: 1px solid var(--line);
        border-radius: 15px;
        overflow: hidden;
    }

    div[data-testid="stAlert"] { border-radius: 14px; }
    hr { border-color: var(--line); }

    .quote-note {
        color: #7D8178;
        font-family: 'Cormorant Garamond', Georgia, serif;
        font-size: 20px;
        font-style: italic;
        line-height: 1.3;
    }

    .footer {
        text-align: center;
        color: #8D8C83;
        font-size: 11px;
        padding: 25px 0 7px;
        letter-spacing: .4px;
    }

    @media (max-width: 1100px) {
        .hero-title-home { font-size: clamp(64px, 7vw, 86px) !important; }
    }

    @media (max-width: 900px) {
        .hero-copy { min-height: auto; padding-top: 10px; }
        .hero-title { font-size: 54px !important; }
        .hero-title-home { font-size: clamp(62px, 9vw, 82px) !important; letter-spacing: -3.5px; }
        .hero-description { font-size: 17px; }
        .main .block-container { padding-top: 1rem; }
    }

    @media (max-width: 600px) {
        .hero-title { font-size: 44px !important; letter-spacing: -1.5px; }
        .hero-title-home { font-size: 58px !important; letter-spacing: -2.5px; }
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# Foto vertikal digunakan sebagai latar sidebar dengan overlay sage agar menu tetap terbaca.
_sidebar_image_uri = image_to_data_uri(SIDEBAR_IMAGE)
if _sidebar_image_uri:
    st.markdown(
        f"""
        <style>
        [data-testid="stSidebar"] {{
            background-color: #667C70 !important;
            background-image:
                linear-gradient(rgba(54, 75, 63, 0.76), rgba(54, 75, 63, 0.84)),
                url("{_sidebar_image_uri}") !important;
            background-size: cover !important;
            background-position: center center !important;
            background-repeat: no-repeat !important;
        }}
        [data-testid="stSidebar"] > div:first-child {{
            background: transparent !important;
        }}
        </style>
        """,
        unsafe_allow_html=True,
    )

# =====================================================
# 3. FUNGSI PEMBANTU
# =====================================================
def format_number(value):
    """Format angka dengan pemisah ribuan Indonesia."""
    return f"{int(value):,}".replace(",", ".")


def heading(title, description=None):
    st.markdown(f"<div class='section-heading'>{title}</div>", unsafe_allow_html=True)
    if description:
        st.markdown(f"<div class='section-description'>{description}</div>", unsafe_allow_html=True)


def hero(title, description, label="BIKE SHARING PREDICTION", show_image=True):
    left, right = st.columns([1.05, 1.0], gap="large", vertical_alignment="center")
    title_class = "hero-title hero-title-home" if title.strip().upper() == "BIKEFLOW" else "hero-title"
    with left:
        st.markdown(
            f"""
            <div class="hero-copy">
                <div class="hero-eyebrow">{label}<span class="hero-sparkle">✦</span></div>
                <h1 class="{title_class}">{title}</h1>
                <div class="hero-description">{description}</div>
                <div class="hero-tag">✦ Multitask Learning &nbsp;·&nbsp; Two Prediction Targets</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with right:
        if show_image and os.path.exists(HERO_IMAGE):
            st.image(HERO_IMAGE, use_container_width=True)
        else:
            st.markdown(
                "<div class='paper-panel quote-note'>Ride today, plan tomorrow ✦</div>",
                unsafe_allow_html=True,
            )


def stat_card(icon, number, label, note):
    st.markdown(
        f"""
        <div class="stat-card">
            <div class="stat-top">
                <div class="stat-icon">{icon}</div>
                <div class="stat-label">{label}</div>
            </div>
            <div class="stat-number">{number}</div>
            <div class="stat-note">{note}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def result_card(label, number, color, icon, note="Prediksi jumlah penyewaan"):
    st.markdown(
        f"""
        <div class="result-card {color}">
            <div class="result-icon">{icon}</div>
            <div class="result-label">{label}</div>
            <div class="result-number">{format_number(number)}</div>
            <div class="result-caption">{note}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


# =====================================================
# 4. LOAD MODEL DAN SCALER
# =====================================================
@st.cache_resource
def load_assets():
    required_files = [MODEL_PATH, SCALER_X_PATH, SCALER_Y_PATH, FEATURE_PATH]
    missing = [os.path.basename(path) for path in required_files if not os.path.exists(path)]
    if missing:
        raise FileNotFoundError("File berikut belum ditemukan: " + ", ".join(missing))

    model = tf.keras.models.load_model(MODEL_PATH, compile=False)
    scaler_X = joblib.load(SCALER_X_PATH)
    scaler_y = joblib.load(SCALER_Y_PATH)

    with open(FEATURE_PATH, "r", encoding="utf-8") as file:
        features = json.load(file)

    if isinstance(features, dict):
        features = features.get("features", features.get("fitur", []))

    if not features:
        raise ValueError("Daftar fitur pada fitur_model.json kosong.")

    return model, scaler_X, scaler_y, features


@st.cache_data
def load_optional_dataset():
    for path in CANDIDATE_DATASETS:
        if os.path.exists(path):
            try:
                data = pd.read_csv(path)
                if "dteday" in data.columns:
                    data["dteday"] = pd.to_datetime(data["dteday"], errors="coerce")
                return data, os.path.basename(path)
            except Exception:
                continue
    return None, None


try:
    model, scaler_X, scaler_y, features = load_assets()
except Exception as error:
    st.error("File model belum berhasil dimuat. Pastikan model, scaler, dan JSON fitur berada satu folder dengan app.py.")
    st.code(str(error))
    st.stop()

optional_data, optional_data_name = load_optional_dataset()

# =====================================================
# 5. SIDEBAR
# =====================================================
with st.sidebar:
    st.markdown(
        """
        <div class="sidebar-brand">
            <div class="sidebar-bicycle">🚲</div>
            <div class="sidebar-title">BIKEFLOW</div>
            <div class="sidebar-subtitle">Bike Sharing Prediction</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.divider()
    page = st.radio(
        "NAVIGATION",
        ["Beranda", "Prediksi", "Evaluasi Model", "Tentang"],
        label_visibility="visible",
    )

    st.divider()
    st.markdown(
        """
        <div class="sidebar-method">
            <div class="sidebar-method-label">METODE PEMBELAJARAN</div>
            <div class="sidebar-method-name">Multitask Learning</div>
            <div class="sidebar-method-note">Hard Parameter Sharing · ANN</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.write("")
    st.caption("Project Mata Kuliah Pembelajaran Mesin")
    st.caption("Ride more, predict better ✦")

# =====================================================
# 6. BERANDA
# =====================================================
if page == "Beranda":
    hero(
        "BIKEFLOW",
        "Prediksi jumlah penyewaan sepeda menggunakan Multitask Learning.",
        label="A LITTLE INSIGHT FOR EVERY RIDE",
    )

    heading("Ringkasan Proyek", "Kenali dataset dan model yang digunakan dalam aplikasi.")
    c1, c2, c3 = st.columns(3, gap="medium")
    with c1:
        stat_card("🚲", "17.379", "Total Data", "Catatan penyewaan sepeda per jam")
    with c2:
        stat_card("✦", "12", "Jumlah Fitur", "Fitur masukan yang digunakan model")
    with c3:
        stat_card("◎", "2", "Target Prediksi", "Casual dan Registered")

    st.write("")
    left, right = st.columns([1.35, 0.85], gap="large")

    with left:
        heading("Tren Penyewaan Sepeda", "Ringkasan jumlah penyewaan berdasarkan bulan, jika dataset tersedia di folder aplikasi.")
        if optional_data is not None and {"casual", "registered"}.issubset(optional_data.columns):
            trend = optional_data.copy()
            if "dteday" in trend.columns:
                trend = trend.dropna(subset=["dteday"])
                trend["month_num"] = trend["dteday"].dt.month
                daily = trend.groupby("dteday", as_index=False)[["casual", "registered"]].sum()
                daily["month_num"] = daily["dteday"].dt.month
                monthly = daily.groupby("month_num")[["casual", "registered"]].mean()
                month_names = ["Jan", "Feb", "Mar", "Apr", "Mei", "Jun", "Jul", "Agu", "Sep", "Okt", "Nov", "Des"]
                monthly.index = [month_names[int(i)-1] for i in monthly.index]
                st.markdown("<div class='paper-panel'>", unsafe_allow_html=True)
                st.line_chart(monthly, use_container_width=True)
                st.markdown("</div>", unsafe_allow_html=True)
            else:
                st.info("Dataset ditemukan, tetapi kolom tanggal dteday tidak tersedia untuk membuat grafik bulanan.")
        else:
            st.markdown(
                """
                <div class="paper-panel">
                    <div class="panel-title">A little note ✦</div>
                    <div class="panel-copy">Tambahkan file <b>hour_cleaned.csv</b> atau <b>hour.csv</b> ke folder aplikasi untuk menampilkan ringkasan tren penyewaan dari data asli. Fitur prediksi tetap dapat digunakan tanpa file CSV.</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    with right:
        heading("Metode yang Digunakan", "Satu model untuk dua target yang saling berkaitan.")
        st.markdown(
            """
            <div class="paper-panel">
                <div class="panel-title">Multitask Learning</div>
                <div class="panel-copy">Model mempelajari dua tugas prediksi dalam satu proses pembelajaran, yaitu memperkirakan jumlah pengguna kasual dan pengguna terdaftar.</div>
                <hr>
                <div class="panel-title">Hard Parameter Sharing</div>
                <div class="panel-copy">Kedua tugas menggunakan shared layer yang sama, kemudian menghasilkan prediksi melalui dua output yang berbeda.</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    if optional_data is not None and "weathersit" in optional_data.columns:
        heading("Kondisi Cuaca pada Dataset", f"Sumber ringkasan: {optional_data_name}")
        weather_labels = {
            1: "Cerah / Berawan",
            2: "Kabut / Berawan",
            3: "Hujan Ringan / Salju Ringan",
            4: "Hujan Lebat / Salju Lebat",
        }
        weather_counts = optional_data["weathersit"].map(weather_labels).fillna("Tidak diketahui").value_counts()
        st.bar_chart(weather_counts, horizontal=True, color="#829889")

    st.write("")
    heading("Arsitektur Model", "Dua lapisan tersembunyi digunakan bersama sebelum menghasilkan dua keluaran prediksi.")
    diagram = r"""
    digraph Multitask {
        graph [rankdir=LR, bgcolor="transparent", pad="0.25", nodesep="0.50", ranksep="0.65", splines=ortho];
        node [shape=box, style="rounded,filled", fontname="Arial", fontsize=12, margin="0.20,0.14", penwidth=1.3, color="#D7DED5", fontcolor="#354B40"];
        edge [color="#8FA395", penwidth=1.7, arrowsize=0.75];
        input [label="INPUT\n12 FEATURES", fillcolor="#E5ECE6"];
        shared1 [label="SHARED LAYER 1\n128 NEURONS", fillcolor="#DCE7DE"];
        shared2 [label="SHARED LAYER 2\n64 NEURONS", fillcolor="#DCE7DE"];
        casual [label="OUTPUT CASUAL\n1 NEURON", fillcolor="#E8EEE6"];
        registered [label="OUTPUT REGISTERED\n1 NEURON", fillcolor="#E5ECEE"];
        input -> shared1 -> shared2;
        shared2 -> casual;
        shared2 -> registered;
        {rank=same; casual; registered;}
    }
    """
    st.graphviz_chart(diagram, use_container_width=True)
    st.caption("Arsitektur ANN dengan pendekatan Hard Parameter Sharing.")

    st.markdown(
        "<div class='quote-note'>Ride today, plan tomorrow ✦</div>",
        unsafe_allow_html=True,
    )

# =====================================================
# 7. PREDIKSI
# =====================================================
elif page == "Prediksi":
    hero(
        "Prediksi",
        "Masukkan kondisi waktu dan lingkungan untuk memperkirakan jumlah penyewaan sepeda.",
        label="LET'S PLAN THE NEXT RIDE",
    )

    heading("Input Prediksi", "Lengkapi seluruh informasi berikut sebelum menjalankan model.")

    with st.form("form_prediksi"):
        st.markdown("#### ✦ Informasi Waktu")
        col1, col2, col3, col4 = st.columns(4)
        with col1:
            season_name = st.selectbox("Musim", ["Spring", "Summer", "Fall", "Winter"])
        with col2:
            year = st.selectbox("Tahun", [2011, 2012])
        with col3:
            month = st.selectbox("Bulan", list(range(1, 13)), index=5)
        with col4:
            hour = st.selectbox("Jam", list(range(24)), index=12)

        st.write("")
        st.markdown("#### ✦ Informasi Hari")
        col1, col2, col3, col4 = st.columns(4)
        with col1:
            weekday_name = st.selectbox(
                "Hari",
                ["Minggu", "Senin", "Selasa", "Rabu", "Kamis", "Jumat", "Sabtu"],
            )
        with col2:
            holiday_name = st.selectbox("Hari Libur", ["Tidak", "Ya"])
        with col3:
            workingday_name = st.selectbox("Hari Kerja", ["Ya", "Tidak"])
        with col4:
            weather_name = st.selectbox(
                "Kondisi Cuaca",
                [
                    "Cerah / Berawan",
                    "Kabut / Berawan",
                    "Hujan Ringan / Salju Ringan",
                    "Hujan Lebat / Salju Lebat",
                ],
            )

        st.write("")
        st.markdown("#### ✦ Kondisi Lingkungan")
        col1, col2 = st.columns(2)
        with col1:
            temp = st.slider("Suhu (°C)", 0.0, 41.0, 25.0, 0.5)
            humidity = st.slider("Kelembapan (%)", 0, 100, 60)
        with col2:
            atemp = st.slider("Suhu Terasa (°C)", 0.0, 50.0, 27.0, 0.5)
            windspeed = st.slider("Kecepatan Angin (nilai normalisasi)", 0.0, 1.0, 0.20, 0.01)

        st.write("")
        submitted = st.form_submit_button("🚲  Jalankan Prediksi", use_container_width=True)

    if submitted:
        season_map = {"Spring": 1, "Summer": 2, "Fall": 3, "Winter": 4}
        weather_map = {
            "Cerah / Berawan": 1,
            "Kabut / Berawan": 2,
            "Hujan Ringan / Salju Ringan": 3,
            "Hujan Lebat / Salju Lebat": 4,
        }
        input_data = {
            "season": season_map[season_name],
            "yr": 0 if year == 2011 else 1,
            "mnth": month,
            "hr": hour,
            "holiday": 1 if holiday_name == "Ya" else 0,
            "weekday": ["Minggu", "Senin", "Selasa", "Rabu", "Kamis", "Jumat", "Sabtu"].index(weekday_name),
            "workingday": 1 if workingday_name == "Ya" else 0,
            "weathersit": weather_map[weather_name],
            "temp": temp / 41.0,
            "atemp": atemp / 50.0,
            "hum": humidity / 100.0,
            "windspeed": windspeed,
        }

        try:
            # Menyusun data sesuai urutan fitur yang tersimpan saat training.
            missing_features = [feature for feature in features if feature not in input_data]
            if missing_features:
                raise ValueError("Fitur model tidak ditemukan pada input: " + ", ".join(missing_features))

            input_df = pd.DataFrame([[input_data[feature] for feature in features]], columns=features)
            input_scaled = scaler_X.transform(input_df)
            prediction = model.predict(input_scaled, verbose=0)

            if isinstance(prediction, dict):
                casual_scaled = np.asarray(prediction["output_casual"]).reshape(-1)[0]
                registered_scaled = np.asarray(prediction["output_registered"]).reshape(-1)[0]
            elif isinstance(prediction, (list, tuple)):
                if len(prediction) < 2:
                    raise ValueError("Model tidak menghasilkan dua output prediksi.")
                casual_scaled = np.asarray(prediction[0]).reshape(-1)[0]
                registered_scaled = np.asarray(prediction[1]).reshape(-1)[0]
            else:
                prediction_array = np.asarray(prediction)
                if prediction_array.ndim != 2 or prediction_array.shape[1] < 2:
                    raise ValueError("Format output model tidak sesuai dengan dua target.")
                casual_scaled = prediction_array[0, 0]
                registered_scaled = prediction_array[0, 1]

            prediction_scaled = np.array([[casual_scaled, registered_scaled]])
            prediction_original = scaler_y.inverse_transform(prediction_scaled)
            casual_result = max(0, int(round(float(prediction_original[0][0]))))
            registered_result = max(0, int(round(float(prediction_original[0][1]))))
            total_result = casual_result + registered_result

            st.write("")
            heading("Hasil Prediksi", "Model menghasilkan prediksi untuk kedua kelompok pengguna.")
            st.markdown(
                "<div class='paper-panel'><div class='panel-title'>Your prediction is ready ✦</div><div class='panel-copy'>Berikut perkiraan jumlah penyewaan berdasarkan kondisi yang dimasukkan.</div></div>",
                unsafe_allow_html=True,
            )
            r1, r2, r3 = st.columns(3, gap="medium")
            with r1:
                result_card("Pengguna Kasual", casual_result, "casual", "🌿")
            with r2:
                result_card("Pengguna Terdaftar", registered_result, "registered", "🚲")
            with r3:
                result_card("Total Penyewaan", total_result, "total", "✦")

            st.write("")
            heading("Perbandingan Hasil", "Perbandingan nilai prediksi untuk masing-masing target.")
            chart_data = pd.DataFrame(
                {"Jumlah Prediksi": [casual_result, registered_result]},
                index=["Casual", "Registered"],
            )
            st.bar_chart(chart_data, color="#829889", use_container_width=True)
            st.caption("Total penyewaan merupakan penjumlahan hasil prediksi Casual dan Registered.")

        except Exception as error:
            st.error("Terjadi kesalahan saat melakukan prediksi.")
            st.code(str(error))

# =====================================================
# 8. EVALUASI MODEL
# =====================================================
elif page == "Evaluasi Model":
    hero(
        "Evaluasi Model",
        "Melihat performa model Multitask Learning berdasarkan pengujian pada data testing.",
        label="MODEL PERFORMANCE",
        show_image=True,
    )

    heading("Hasil Evaluasi", "Evaluasi menggunakan MAE, RMSE, dan R² Score.")
    evaluation = pd.DataFrame(
        {
            "Target": ["Casual", "Registered"],
            "MAE": [29.5435, 57.6160],
            "RMSE": [48.4388, 82.8323],
            "R² Score": [0.2503, 0.8065],
        }
    )
    st.dataframe(evaluation, use_container_width=True, hide_index=True)

    st.write("")
    c1, c2 = st.columns(2, gap="large")
    with c1:
        st.markdown(
            "<div class='paper-panel'><div class='panel-title'>Target 01 · Casual</div><div class='panel-copy'>Hasil evaluasi untuk jumlah penyewaan pengguna kasual.</div></div>",
            unsafe_allow_html=True,
        )
        st.metric("MAE", "29.5435")
        st.metric("RMSE", "48.4388")
        st.metric("R² Score", "0.2503")
        st.caption("Model menjelaskan sekitar 25,03% variasi jumlah penyewaan pengguna kasual.")

    with c2:
        st.markdown(
            "<div class='paper-panel'><div class='panel-title'>Target 02 · Registered</div><div class='panel-copy'>Hasil evaluasi untuk jumlah penyewaan pengguna terdaftar.</div></div>",
            unsafe_allow_html=True,
        )
        st.metric("MAE", "57.6160")
        st.metric("RMSE", "82.8323")
        st.metric("R² Score", "0.8065")
        st.caption("Model menjelaskan sekitar 80,65% variasi jumlah penyewaan pengguna terdaftar.")

    heading("Perbandingan R² Score")
    r2_data = pd.DataFrame(
        {"R² Score": [0.2503, 0.8065]},
        index=["Casual", "Registered"],
    )
    st.bar_chart(r2_data, color="#829889", use_container_width=True)
    st.info(
        "Model memberikan performa lebih baik pada target Registered dibandingkan Casual. "
        "Hasil ini menunjukkan bahwa kemampuan prediksi kedua target belum sama."
    )

    heading("Keterangan Metrik")
    st.markdown(
        """
        <div class="paper-panel">
            <div class="panel-copy">
                <b>MAE</b> mengukur rata-rata selisih absolut antara nilai prediksi dan nilai aktual.<br><br>
                <b>RMSE</b> mengukur kesalahan prediksi dengan memberikan penalti lebih besar pada kesalahan yang besar.<br><br>
                <b>R² Score</b> menunjukkan proporsi variasi target yang dapat dijelaskan oleh model.
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

# =====================================================
# 9. TENTANG
# =====================================================
elif page == "Tentang":
    hero(
        "Tentang BIKEFLOW",
        "Mengenal proyek, metode pembelajaran, dataset, dan arsitektur model di balik prediksi penyewaan sepeda.",
        label="THE STORY BEHIND THE MODEL",
        show_image=True,
    )

    heading("Deskripsi Proyek")
    about_text, about_photo = st.columns([1.25, 0.75], gap="large", vertical_alignment="center")
    with about_text:
        st.markdown(
            """
            <div class="paper-panel">
                <div class="panel-copy">
                    BIKEFLOW merupakan aplikasi prediksi jumlah penyewaan sepeda berdasarkan informasi waktu dan kondisi lingkungan. Sistem ini memprediksi dua kelompok pengguna, yaitu pengguna kasual dan pengguna terdaftar secara bersamaan menggunakan pendekatan <i>Multitask Learning</i>.
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with about_photo:
        if os.path.exists(DETAIL_IMAGE):
            st.image(DETAIL_IMAGE, use_container_width=True)
            st.caption("A little detail from every ride ✦")

    heading("Metode yang Digunakan")
    c1, c2, c3 = st.columns(3, gap="medium")
    method_cards = [
        ("✦", "Multitask Learning", "Pendekatan pembelajaran yang menangani beberapa tugas dalam satu model."),
        ("↗", "Hard Parameter Sharing", "Dua tugas berbagi lapisan tersembunyi yang sama sebelum menghasilkan output."),
        ("◎", "Artificial Neural Network", "Arsitektur jaringan saraf yang digunakan untuk mengimplementasikan model."),
    ]
    for col, (icon, title, description) in zip([c1, c2, c3], method_cards):
        with col:
            st.markdown(
                f"<div class='paper-panel'><div class='panel-title'>{icon} {title}</div><div class='panel-copy'>{description}</div></div>",
                unsafe_allow_html=True,
            )

    heading("Informasi Dataset")
    dataset_info = pd.DataFrame(
        {
            "Informasi": [
                "Sumber",
                "Jumlah Data",
                "Jumlah Fitur Input",
                "Target 1",
                "Target 2",
                "Jenis Permasalahan",
            ],
            "Keterangan": [
                "UCI Bike Sharing Dataset",
                "17.379 baris",
                "12 fitur",
                "Casual",
                "Registered",
                "Regresi dengan dua target",
            ],
        }
    )
    st.dataframe(dataset_info, use_container_width=True, hide_index=True)

    heading("Arsitektur Model")
    architecture = pd.DataFrame(
        {
            "Bagian Model": ["Input Layer", "Shared Layer 1", "Shared Layer 2", "Output Casual", "Output Registered"],
            "Konfigurasi": ["12 fitur", "128 neuron · ReLU", "64 neuron · ReLU", "1 neuron", "1 neuron"],
        }
    )
    st.dataframe(architecture, use_container_width=True, hide_index=True)

    if optional_data_name:
        st.caption(f"Dataset tambahan yang terdeteksi pada folder aplikasi: {optional_data_name}")
    else:
        st.caption("File dataset CSV tidak wajib untuk menjalankan prediksi karena model dan scaler sudah tersimpan terpisah.")

# =====================================================
# 10. FOOTER
# =====================================================
st.markdown(
    """
    <div class="footer">
        BIKEFLOW &nbsp;✦&nbsp; BIKE SHARING PREDICTION &nbsp;✦&nbsp; MULTITASK LEARNING
    </div>
    """,
    unsafe_allow_html=True,
)

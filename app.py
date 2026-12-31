import base64
import os
from datetime import datetime
import joblib
import numpy as np
import pandas as pd
import streamlit as st
import tensorflow as tf
from pytorch_tabnet.tab_model import TabNetClassifier
import base64
import os
from datetime import datetime
import joblib
import numpy as np
import pandas as pd
import streamlit as st
import tensorflow as tf
from pytorch_tabnet.tab_model import TabNetClassifier

st.set_page_config(
    page_title="StayGuard AI — Prediksi Pembatalan & Proteksi Pendapatan Hotel",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODELS_DIR = os.path.join(BASE_DIR, "models")
RESULTS_DIR = os.path.join(BASE_DIR, "results")
ASSETS_DIR = os.path.join(BASE_DIR, "assets")
MAX_BATCH_ROWS = 5000

# Kurs referensi konversi akumulasi USD -> IDR (ubah sesuai kebutuhan presentasi)
USD_TO_IDR = 16_000.0

# Foto pemandangan & villa natural resolusi tinggi (fallback jika folder assets/ belum diisi)
NATURAL_PHOTOS = {
    "bg_app": "https://images.unsplash.com/photo-1507525428034-b723cf961d3e?auto=format&fit=crop&w=1920&q=85",
    "villa_hero": "https://images.unsplash.com/photo-1582719478250-c89cae4dc85b?auto=format&fit=crop&w=1600&q=85",
    "villa_pool": "https://images.unsplash.com/photo-1566073771259-6a8506099945?auto=format&fit=crop&w=1600&q=85",
    "landscape_valley": "https://images.unsplash.com/photo-1506744038136-46273834b3fb?auto=format&fit=crop&w=1600&q=85",
    "luxury_suite": "https://images.unsplash.com/photo-1571896349842-33c89424de2d?auto=format&fit=crop&w=1400&q=85",
}

DEFAULT_LOGO_SVG = (
    '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 120 120">'
    '<defs><linearGradient id="bg" x1="0%" y1="0%" x2="100%" y2="100%">'
    '<stop offset="0%" stop-color="#0f766e"/><stop offset="55%" stop-color="#0d9488"/>'
    '<stop offset="100%" stop-color="#0369a1"/></linearGradient>'
    '<linearGradient id="gold" x1="0%" y1="0%" x2="100%" y2="100%">'
    '<stop offset="0%" stop-color="#fde68a"/><stop offset="100%" stop-color="#d97706"/></linearGradient></defs>'
    '<rect width="120" height="120" rx="26" fill="url(#bg)"/>'
    '<path d="M60 14 L98 28 V60 C98 84 80 100 60 108 C40 100 22 84 22 60 V28 Z" '
    'fill="rgba(7,34,42,0.55)" stroke="url(#gold)" stroke-width="3.5"/>'
    '<path d="M38 46 L60 30 L82 46" fill="none" stroke="url(#gold)" stroke-width="3.5" stroke-linecap="round" stroke-linejoin="round"/>'
    '<text x="60" y="79" text-anchor="middle" fill="#ffffff" '
    'font-family="Plus Jakarta Sans, Arial, sans-serif" font-size="34" font-weight="800" letter-spacing="1">SG</text>'
    "</svg>"
)

DEFAULT_LOGO_URI = (
    "data:image/svg+xml;base64,"
    + base64.b64encode(DEFAULT_LOGO_SVG.encode("utf-8")).decode("ascii")
)

SAFE_DEFAULT = {
    "hotel": "Resort Hotel",
    "lead_time": 14,
    "adr": 95.0,
    "adults": 2,
    "children": 0,
    "babies": 0,
    "previous_cancellations": 0,
    "total_of_special_requests": 2,
    "deposit_type": "Non Refund",
}

PRESETS = {
    "positif": SAFE_DEFAULT.copy(),
    "negatif": {
        "hotel": "City Hotel",
        "lead_time": 320,
        "adr": 240.0,
        "adults": 2,
        "children": 2,
        "babies": 0,
        "previous_cancellations": 4,
        "total_of_special_requests": 0,
        "deposit_type": "No Deposit",
    },
}

OOD_THRESHOLDS = {
    "lead_time": (0, 500),
    "adr": (0.0, 500.0),
    "adults": (1, 10),
    "children": (0, 6),
    "babies": (0, 4),
    "previous_cancellations": (0, 15),
    "total_of_special_requests": (0, 5),
}

REQUIRED_INPUT_COLS = [
    "hotel",
    "lead_time",
    "adr",
    "adults",
    "children",
    "babies",
    "previous_cancellations",
    "total_of_special_requests",
    "deposit_type",
]


def to_idr(usd_val):
    return float(usd_val) * USD_TO_IDR


def format_idr(idr_val):
    val = float(idr_val)
    if np.isnan(val) or np.isinf(val):
        return "Rp 0"
    formatted = f"{val:,.0f}".replace(",", ".")
    return f"Rp {formatted}"


def format_idr_compact(idr_val):
    val = float(idr_val)
    if np.isnan(val) or np.isinf(val):
        return "Rp 0"
    abs_val = abs(val)
    if abs_val >= 1_000_000_000_000:
        return f"Rp {val / 1_000_000_000_000:.2f} T".replace(".", ",")
    if abs_val >= 1_000_000_000:
        return f"Rp {val / 1_000_000_000:.2f} M".replace(".", ",")
    if abs_val >= 1_000_000:
        return f"Rp {val / 1_000_000:.1f} jt".replace(".", ",")
    return format_idr(val)


def load_media_uri(candidates, fallback_url):
    for filename in candidates:
        path = os.path.join(ASSETS_DIR, filename)
        if os.path.exists(path):
            ext = os.path.splitext(filename)[1].lower().lstrip(".")
            mime = "image/svg+xml" if ext == "svg" else f"image/{'jpeg' if ext == 'jpg' else ext}"
            with open(path, "rb") as f:
                b64 = base64.b64encode(f.read()).decode("ascii")
            return f"data:{mime};base64,{b64}"
    return fallback_url


LOGO_SG_URI = load_media_uri(
    ["logo_sg.png", "logo_sg.jpg", "logo_sg.jpeg", "logo_sg.webp", "logo_sg.svg", "logo.png", "logo.svg"],
    DEFAULT_LOGO_URI,
)
BG_APP_URI = load_media_uri(
    ["bg_villa.jpg", "bg_villa.jpeg", "bg_landscape.jpg", "bg_app.png"],
    NATURAL_PHOTOS["bg_app"],
)
VILLA_HERO_URI = load_media_uri(
    ["villa_hero.jpg", "villa_hero.jpeg", "villa_hero.png", "villa_hero.svg"],
    NATURAL_PHOTOS["villa_hero"],
)
VILLA_POOL_URI = load_media_uri(
    ["villa_pool.jpg", "villa_pool.jpeg", "villa_pool.png"],
    NATURAL_PHOTOS["villa_pool"],
)
LANDSCAPE_URI = load_media_uri(
    ["landscape_valley.jpg", "landscape_valley.jpeg", "landscape_valley.png"],
    NATURAL_PHOTOS["landscape_valley"],
)
LUXURY_SUITE_URI = load_media_uri(
    ["luxury_suite.jpg", "luxury_suite.jpeg", "luxury_suite.png"],
    NATURAL_PHOTOS["luxury_suite"],
)

# =========================
# ENTERPRISE LUXURY CSS
# =========================
st.markdown(
    f"""
    <style>
      @import url('https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@500;700&family=Plus+Jakarta+Sans:wght@400;500;600;700;800&display=swap');

      :root {{
        --font-sans: 'Plus Jakarta Sans', -apple-system, BlinkMacSystemFont, sans-serif;
        --font-mono: 'JetBrains Mono', monospace;
        --spring: cubic-bezier(0.22, 1, 0.36, 1);

        --bg-deep: #061c21;
        --glass-surface: rgba(8, 40, 49, 0.80);
        --input-obsidian: #0f1516;

        --teal-primary: #14b8a6;
        --teal-bright: #2dd4bf;
        --cyan-glow: #38bdf8;
        --gold-accent: #f5c97a;
        --danger: #fb7185;
        --warning: #fbbf24;
        --success: #34d399;

        --border-subtle: rgba(153, 246, 228, 0.22);
        --border-active: rgba(45, 212, 191, 0.60);
        --text-primary: #f8fafc;
        --text-secondary: #c4e4e0;
        --text-muted: #8fbab5;
      }}

      #MainMenu, footer, [data-testid="stDecoration"] {{
        visibility: hidden !important;
        height: 0 !important;
      }}

      html, body, [class*="css"] {{
        font-family: var(--font-sans) !important;
      }}

      html, body, .stApp, [data-testid="stAppViewContainer"] {{
        background:
          radial-gradient(circle at 12% 10%, rgba(20, 184, 166, 0.22) 0%, transparent 42%),
          radial-gradient(circle at 88% 82%, rgba(56, 189, 248, 0.16) 0%, transparent 45%),
          linear-gradient(180deg, rgba(6, 34, 42, 0.58) 0%, rgba(7, 42, 52, 0.66) 52%, rgba(5, 26, 33, 0.80) 100%),
          url('{BG_APP_URI}') center/cover fixed no-repeat !important;
        color: var(--text-primary) !important;
      }}

      [data-testid="stHeader"] {{
        background: rgba(6, 30, 38, 0.60) !important;
        backdrop-filter: blur(12px);
        border-bottom: 1px solid var(--border-subtle);
      }}

      .block-container {{
        padding-top: 1.4rem !important;
        padding-bottom: 3rem !important;
        max-width: 1380px !important;
      }}

      [data-testid="stSidebar"], [data-testid="stSidebar"] > div {{
        background: linear-gradient(180deg, rgba(6, 32, 40, 0.95) 0%, rgba(5, 23, 29, 0.98) 100%) !important;
        backdrop-filter: blur(18px);
        border-right: 1px solid var(--border-subtle) !important;
      }}

      .stApp p, .stApp span, .stApp label, .stApp li, .stApp div,
      [data-testid="stSidebar"] p, [data-testid="stSidebar"] span, [data-testid="stSidebar"] label {{
        color: var(--text-primary);
      }}

      [data-testid="stWidgetLabel"] p {{
        font-size: 12.5px !important;
        line-height: 1.25 !important;
        white-space: nowrap !important;
        overflow: hidden !important;
        text-overflow: ellipsis !important;
      }}

      [data-testid="stCaptionContainer"], [data-testid="stCaptionContainer"] * {{
        color: var(--text-secondary) !important;
      }}

      .stSelectbox div[data-baseweb="select"] > div,
      .stNumberInput div[data-baseweb="input"] > div,
      .stTextInput input,
      [data-baseweb="input"],
      [data-baseweb="select"] > div {{
        background-color: var(--input-obsidian) !important;
        color: #ffffff !important;
        border: 1px solid rgba(153, 246, 228, 0.30) !important;
        border-radius: 11px !important;
        box-shadow: inset 0 1px 2px rgba(0, 0, 0, 0.45) !important;
        transition: border-color 180ms ease, box-shadow 180ms ease !important;
      }}

      .stSelectbox div[data-baseweb="select"] > div:focus-within,
      .stNumberInput div[data-baseweb="input"] > div:focus-within {{
        border-color: var(--teal-bright) !important;
        box-shadow: 0 0 0 3px rgba(45, 212, 191, 0.22) !important;
      }}

      .stSelectbox span, .stSelectbox div,
      .stNumberInput input, .stNumberInput div,
      [data-baseweb="select"] *, [data-baseweb="popover"] * {{
        color: #ffffff !important;
      }}

      .stNumberInput input {{
        font-family: var(--font-mono) !important;
        font-weight: 600 !important;
      }}

      [data-baseweb="popover"] ul, [data-baseweb="menu"] {{
        background-color: #0b262e !important;
        border: 1px solid var(--border-active) !important;
        border-radius: 12px !important;
      }}

      .stNumberInput button {{
        background-color: #16282c !important;
        color: #ffffff !important;
        border-left: 1px solid var(--border-subtle) !important;
      }}

      .stNumberInput button:hover {{
        background-color: #0f766e !important;
      }}

      .stNumberInput button svg, .stSelectbox svg {{
        fill: #ffffff !important;
        color: #ffffff !important;
      }}

      .stRadio > div {{
        background: rgba(7, 34, 42, 0.78);
        border: 1px solid var(--border-subtle);
        padding: 6px 14px;
        border-radius: 999px;
        display: inline-flex;
        gap: 14px;
      }}

      [data-testid="stMetric"] {{
        background: rgba(7, 34, 42, 0.80);
        border: 1px solid var(--border-subtle);
        border-radius: 16px;
        padding: 14px 16px !important;
        box-shadow: inset 0 1px 0 rgba(255, 255, 255, 0.05);
      }}

      [data-testid="stMetricLabel"] * {{
        color: var(--text-secondary) !important;
        font-size: 11.5px !important;
        font-weight: 600 !important;
        text-transform: uppercase;
        letter-spacing: 0.05em;
      }}

      [data-testid="stMetricValue"], [data-testid="stMetricValue"] > div {{
        font-family: var(--font-mono) !important;
        font-size: clamp(1.15rem, 1.75vw, 1.6rem) !important;
        color: #ffffff !important;
        font-weight: 700 !important;
        white-space: nowrap !important;
        overflow: visible !important;
        text-overflow: clip !important;
      }}

      [data-testid="stMetricDelta"], [data-testid="stMetricDelta"] * {{
        color: #ecfdf5 !important;
        background: rgba(20, 184, 166, 0.28) !important;
        border: 1px solid rgba(94, 234, 212, 0.50) !important;
        border-radius: 999px !important;
        padding: 2px 10px !important;
        font-weight: 700 !important;
      }}

      [data-testid="stAlert"] {{
        background: linear-gradient(90deg, rgba(20, 184, 166, 0.22), rgba(8, 40, 49, 0.92)) !important;
        color: #ffffff !important;
        border: 1px solid var(--border-subtle) !important;
        border-left: 4px solid var(--teal-bright) !important;
        border-radius: 14px !important;
      }}
      [data-testid="stAlert"] * {{
        color: #ffffff !important;
      }}

      @keyframes pulseDot {{
        0%, 100% {{ transform: scale(1); opacity: 1; }}
        50% {{ transform: scale(1.35); opacity: 0.55; }}
      }}

      .sg-topbar {{
        display: flex;
        align-items: center;
        justify-content: space-between;
        flex-wrap: wrap;
        gap: 12px;
        background: linear-gradient(120deg, rgba(8, 42, 52, 0.90), rgba(12, 78, 92, 0.80));
        backdrop-filter: blur(16px);
        border: 1px solid var(--border-subtle);
        box-shadow: 0 18px 40px rgba(3, 18, 24, 0.40), inset 0 1px 0 rgba(255, 255, 255, 0.10);
        border-radius: 20px;
        padding: 16px 24px;
        margin-bottom: 18px;
      }}

      .sg-brand {{
        display: flex;
        align-items: center;
        gap: 14px;
      }}

      .sg-logo {{
        width: 48px;
        height: 48px;
        border-radius: 14px;
        overflow: hidden;
        flex-shrink: 0;
        border: 1.5px solid rgba(245, 201, 122, 0.65);
        box-shadow: 0 8px 20px rgba(20, 184, 166, 0.35);
        background: #061c21;
      }}

      .sg-logo.sm {{
        width: 40px;
        height: 40px;
        border-radius: 12px;
      }}

      .sg-logo img {{
        width: 100%;
        height: 100%;
        object-fit: cover;
        display: block;
      }}

      .sg-live-dot {{
        width: 8px;
        height: 8px;
        border-radius: 50%;
        background: #34d399;
        display: inline-block;
        animation: pulseDot 2s infinite ease-in-out;
      }}

      .sg-pill {{
        display: inline-flex;
        align-items: center;
        gap: 7px;
        padding: 6px 13px;
        border-radius: 999px;
        font-size: 12px;
        font-weight: 700;
        letter-spacing: 0.02em;
        background: rgba(14, 62, 74, 0.78) !important;
        color: #e6fffb !important;
        border: 1px solid var(--border-subtle);
      }}

      .sg-pill.gold {{
        background: rgba(245, 201, 122, 0.14) !important;
        color: var(--gold-accent) !important;
        border-color: rgba(245, 201, 122, 0.42);
      }}

      .sg-hero {{
        display: grid;
        grid-template-columns: 1.25fr 1.15fr;
        gap: 22px;
        align-items: stretch;
        background: linear-gradient(125deg, rgba(6, 32, 40, 0.90) 0%, rgba(10, 62, 74, 0.80) 100%);
        backdrop-filter: blur(16px);
        border: 1px solid var(--border-subtle);
        box-shadow: 0 20px 44px rgba(3, 18, 24, 0.36), inset 0 1px 0 rgba(255, 255, 255, 0.08);
        border-radius: 22px;
        padding: 22px 24px;
        margin-bottom: 18px;
      }}

      .sg-eyebrow {{
        font-size: 11px;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.11em;
        color: var(--gold-accent) !important;
        margin-bottom: 6px;
      }}

      .sg-hero-title {{
        font-size: 25px;
        font-weight: 800;
        line-height: 1.22;
        color: #ffffff !important;
        margin-bottom: 8px;
      }}

      .sg-hero-sub {{
        font-size: 13.5px;
        line-height: 1.55;
        color: var(--text-secondary) !important;
        margin-bottom: 14px;
      }}

      .sg-hero-stats {{
        display: grid;
        grid-template-columns: repeat(3, 1fr);
        gap: 10px;
      }}

      .sg-mini-stat {{
        background: rgba(5, 24, 30, 0.72);
        border: 1px solid var(--border-subtle);
        border-radius: 12px;
        padding: 9px 12px;
        cursor: help;
      }}

      .sg-mini-stat .lbl {{
        font-size: 10px;
        text-transform: uppercase;
        letter-spacing: 0.07em;
        color: var(--text-muted) !important;
      }}

      .sg-mini-stat .val {{
        font-family: var(--font-mono);
        font-size: 14px;
        font-weight: 700;
        color: #ffffff !important;
        margin-top: 2px;
      }}

      .sg-mini-stat .sub {{
        font-size: 10.5px;
        color: #8fbab5 !important;
        margin-top: 2px;
      }}

      .sg-hero-media {{
        display: flex;
        flex-direction: column;
        gap: 8px;
      }}

      .sg-hero-art {{
        flex: 1;
        min-height: 175px;
        border-radius: 16px;
        background: url('{VILLA_HERO_URI}') center/cover no-repeat;
        border: 1px solid var(--border-subtle);
      }}

      .sg-media-caption {{
        display: flex;
        justify-content: space-between;
        align-items: center;
        font-size: 11.5px;
        color: var(--text-secondary) !important;
        padding: 2px 4px;
      }}

      .bento-card {{
        position: relative;
        overflow: hidden;
        background: var(--glass-surface);
        backdrop-filter: blur(14px);
        border: 1px solid var(--border-subtle);
        box-shadow: 0 14px 32px rgba(3, 18, 24, 0.30), inset 0 1px 0 rgba(255, 255, 255, 0.07);
        border-radius: 20px;
        padding: 20px 22px;
        margin-bottom: 16px;
        transition: border-color 220ms ease;
      }}

      .bento-card:hover {{
        border-color: var(--border-active);
      }}

      .bento-card.photo-banner {{
        background-size: cover;
        background-position: center;
      }}

      .bento-card.photo-banner::before {{
        content: "";
        position: absolute;
        inset: 0;
        background: linear-gradient(90deg, rgba(6, 28, 33, 0.90) 0%, rgba(6, 28, 33, 0.62) 55%, rgba(6, 28, 33, 0.18) 100%);
        z-index: 0;
      }}

      .bento-card.photo-banner > * {{
        position: relative;
        z-index: 1;
      }}

      .bento-card.villa-bg {{
        background-image: url('{VILLA_POOL_URI}');
      }}

      .bento-card.landscape-bg {{
        background-image: url('{LANDSCAPE_URI}');
      }}

      .bento-card.suite-bg {{
        background-image: url('{LUXURY_SUITE_URI}');
      }}

      .bento-header {{
        display: flex;
        align-items: center;
        justify-content: space-between;
        margin-bottom: 14px;
        padding-bottom: 10px;
        border-bottom: 1px solid var(--border-subtle);
      }}

      .bento-title {{
        font-size: 15px;
        font-weight: 700;
        color: #ffffff !important;
        letter-spacing: 0.01em;
      }}

      .bento-tag {{
        font-size: 11px;
        font-weight: 700;
        color: #99f6e4 !important;
        background: rgba(20, 184, 166, 0.18);
        border: 1px solid var(--border-subtle);
        padding: 3px 10px;
        border-radius: 999px;
      }}

      .micro-summary {{
        display: grid;
        grid-template-columns: repeat(3, 1fr);
        gap: 12px;
        margin-bottom: 16px;
      }}

      .micro-box {{
        background: rgba(6, 28, 35, 0.78);
        border: 1px solid var(--border-subtle);
        border-radius: 14px;
        padding: 12px 16px;
      }}

      .micro-box .k {{
        font-size: 10.5px;
        text-transform: uppercase;
        letter-spacing: 0.07em;
        color: var(--text-muted) !important;
      }}

      .micro-box .v {{
        font-family: var(--font-mono);
        font-size: 15px;
        font-weight: 700;
        color: #ffffff !important;
        margin-top: 3px;
      }}

      .micro-box .s {{
        font-size: 11.5px;
        color: var(--text-secondary) !important;
        margin-top: 2px;
      }}

      .scenic-strip {{
        display: grid;
        grid-template-columns: repeat(3, 1fr);
        gap: 14px;
        margin-bottom: 16px;
      }}

      .scenic-card {{
        display: flex;
        flex-direction: column;
        background: rgba(6, 28, 35, 0.82);
        border: 1px solid var(--border-subtle);
        border-radius: 16px;
        overflow: hidden;
        transition: transform 280ms var(--spring), border-color 220ms ease;
      }}

      .scenic-card:hover {{
        transform: translateY(-3px);
        border-color: var(--border-active);
      }}

      .scenic-img {{
        height: 142px;
        width: 100%;
        background-size: cover;
        background-position: center;
      }}

      .scenic-cap {{
        padding: 9px 12px;
        font-size: 12px;
        font-weight: 600;
        color: #e6fffb !important;
        border-top: 1px solid var(--border-subtle);
      }}

      .driver-row {{
        margin-bottom: 10px;
      }}
      .driver-meta {{
        display: flex;
        justify-content: space-between;
        font-size: 12px;
        font-weight: 600;
        margin-bottom: 4px;
        color: #e2f5f3 !important;
      }}
      .driver-track {{
        height: 7px;
        border-radius: 999px;
        background: rgba(255, 255, 255, 0.10);
        overflow: hidden;
      }}
      .driver-fill {{
        height: 100%;
        border-radius: 999px;
      }}

      .advice-item {{
        display: flex;
        gap: 10px;
        align-items: flex-start;
        background: rgba(5, 24, 30, 0.68);
        border: 1px solid var(--border-subtle);
        border-radius: 12px;
        padding: 10px 12px;
        margin-bottom: 8px;
        font-size: 12.5px;
        line-height: 1.45;
        color: #f1f5f9 !important;
      }}

      .rev-box {{
        display: grid;
        grid-template-columns: 1fr 1fr;
        gap: 10px;
        margin: 12px 0 14px 0;
      }}
      .rev-tile {{
        background: rgba(5, 24, 30, 0.76);
        border: 1px solid var(--border-subtle);
        border-radius: 12px;
        padding: 10px 12px;
      }}
      .rev-tile .k {{
        font-size: 10.5px;
        text-transform: uppercase;
        letter-spacing: 0.06em;
        color: var(--text-muted) !important;
      }}
      .rev-tile .v {{
        font-family: var(--font-mono);
        font-size: 15px;
        font-weight: 700;
        color: #ffffff !important;
        margin-top: 2px;
      }}

      .hotel-chip {{
        display: flex;
        justify-content: space-between;
        align-items: center;
        gap: 8px;
        background: rgba(6, 28, 35, 0.86);
        border: 1px solid var(--border-subtle);
        border-radius: 12px;
        padding: 9px 12px;
        margin-bottom: 7px;
        font-size: 12.5px;
        font-weight: 600;
        color: #f8fafc !important;
      }}
      .hotel-chip small {{
        font-family: var(--font-mono);
        color: var(--gold-accent) !important;
        white-space: nowrap;
      }}

      .dist-bar {{
        display: flex;
        height: 14px;
        border-radius: 999px;
        overflow: hidden;
        background: rgba(255, 255, 255, 0.08);
        border: 1px solid var(--border-subtle);
        margin: 10px 0 8px 0;
      }}

      .audit-grid {{
        display: grid;
        grid-template-columns: repeat(2, 1fr);
        gap: 12px;
        margin-top: 14px;
      }}
      .audit-card {{
        background: rgba(6, 28, 35, 0.84);
        border: 1px solid var(--border-subtle);
        border-radius: 14px;
        padding: 14px 16px;
      }}
      .audit-card .t {{
        font-size: 13px;
        font-weight: 700;
        color: #5eead4 !important;
        margin-bottom: 4px;
      }}
      .audit-card .d {{
        font-size: 12.5px;
        color: var(--text-secondary) !important;
        line-height: 1.45;
      }}

      .stButton > button, .stDownloadButton > button {{
        background: rgba(10, 52, 64, 0.88) !important;
        color: #ffffff !important;
        border: 1px solid rgba(153, 246, 228, 0.35) !important;
        border-radius: 12px !important;
        font-weight: 600 !important;
        padding: 0.55rem 1rem !important;
        transition: all 220ms var(--spring) !important;
      }}

      .stButton > button:hover, .stDownloadButton > button:hover {{
        background: rgba(20, 184, 166, 0.32) !important;
        border-color: #99f6e4 !important;
        transform: translateY(-2px) !important;
      }}

      .stButton > button[kind="primary"] {{
        background: linear-gradient(135deg, #0d9488 0%, #0284c7 100%) !important;
        color: #ffffff !important;
        border: 1px solid rgba(153, 246, 228, 0.65) !important;
        box-shadow: 0 10px 24px rgba(13, 148, 136, 0.32) !important;
      }}

      .stTabs [data-baseweb="tab-list"] {{
        gap: 8px;
        background: rgba(6, 30, 38, 0.72);
        padding: 6px;
        border-radius: 999px;
        border: 1px solid var(--border-subtle);
        width: fit-content;
        margin-bottom: 16px;
      }}

      .stTabs [data-baseweb="tab"] {{
        background: transparent !important;
        color: var(--text-secondary) !important;
        border: 1px solid transparent !important;
        border-radius: 999px !important;
        padding: 8px 18px !important;
        font-weight: 600 !important;
      }}

      .stTabs [aria-selected="true"] {{
        background: linear-gradient(135deg, #0d9488 0%, #0284c7 100%) !important;
        color: #ffffff !important;
        border-color: rgba(153, 246, 228, 0.50) !important;
      }}

      .stTabs [data-baseweb="tab-highlight"] {{
        display: none !important;
      }}

      [data-testid="stExpander"] {{
        background: rgba(7, 34, 42, 0.84) !important;
        border: 1px solid var(--border-subtle) !important;
        border-radius: 16px !important;
      }}

      [data-testid="stExpander"] summary, [data-testid="stExpander"] summary * {{
        background: transparent !important;
        color: #ffffff !important;
        font-weight: 700 !important;
      }}
    </style>
    """,
    unsafe_allow_html=True,
)

# CSS bertarget khusus tombol yang diawali marker .sg-action-btn (Pengunjung & Investor)
st.markdown(
    """
    <style>
    [data-testid="stVerticalBlock"]:has(.sg-action-btn) button {
        height: 44px !important;
        min-height: 44px !important;
        white-space: nowrap !important;
        padding: 0 16px !important;
        margin-top: 0 !important;
    }
    [data-testid="stVerticalBlock"]:has(.sg-action-btn) [data-testid="stMarkdownContainer"] {
        display: none;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


def build_sample_hotels(count=50):
    rng = np.random.default_rng(42)
    prefixes = [
        "Grand", "Royal", "Atlas", "Merdeka", "Nusantara", "Surya", "Cendana", "Bumi",
        "Kencana", "Samudra", "Arjuna", "Kartika", "Tirta", "Mahkota", "Purnama", "Sentosa",
        "Citra", "Rimba", "Pantai", "Angkasa", "Lestari", "Wijaya", "Dwipa", "Buana", "Mulia",
    ]
    suffixes = ["Hotel", "Suites", "Inn", "Plaza", "Resort", "Residence", "Lodge", "Tower"]
    cities = ["Jakarta", "Surabaya", "Bandung", "Yogyakarta", "Bali", "Malang", "Medan", "Makassar"]
    deposits = ["No Deposit", "Non Refund", "Refundable"]

    hotels = {}
    for i in range(1, count + 1):
        hotel_type = "City Hotel" if i % 2 == 1 else "Resort Hotel"
        name = f"{prefixes[i % len(prefixes)]} {suffixes[i % len(suffixes)]} {cities[i % len(cities)]} #{i:02d}"
        is_high = (i % 3 == 0)
        hotels[name] = {
            "hotel": hotel_type,
            "lead_time": int(rng.integers(160, 420) if is_high else rng.integers(1, 90)),
            "adr": float(np.round(rng.uniform(140, 350) if is_high else rng.uniform(55, 160), 2)),
            "adults": int(rng.integers(1, 5)),
            "children": int(rng.integers(0, 3)),
            "babies": int(rng.integers(0, 2)),
            "previous_cancellations": int(rng.integers(2, 7) if is_high else rng.integers(0, 2)),
            "total_of_special_requests": int(rng.integers(0, 2) if is_high else rng.integers(1, 5)),
            "deposit_type": "No Deposit" if is_high else str(rng.choice(deposits)),
        }
    return hotels


SAMPLE_HOTELS = build_sample_hotels(50)


@st.cache_resource
def load_preprocessor():
    return joblib.load(os.path.join(MODELS_DIR, "preprocessor.pkl")), datetime.now().strftime("%Y-%m-%d %H:%M:%S")


@st.cache_resource
def load_mlp():
    return tf.keras.models.load_model(os.path.join(MODELS_DIR, "mlp_model.keras")), datetime.now().strftime("%Y-%m-%d %H:%M:%S")


@st.cache_resource
def load_tabnet():
    model = TabNetClassifier()
    model.load_model(os.path.join(MODELS_DIR, "tabnet_model.zip"))
    return model, datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def build_default_row(overrides):
    row = {
        "hotel": "City Hotel",
        "lead_time": 45,
        "arrival_date_year": 2017,
        "arrival_date_month": "July",
        "arrival_date_week_number": 27,
        "arrival_date_day_of_month": 1,
        "stays_in_weekend_nights": 1,
        "stays_in_week_nights": 2,
        "adults": 2,
        "children": 0,
        "babies": 0,
        "meal": "BB",
        "country": "PRT",
        "market_segment": "Online TA",
        "distribution_channel": "TA/TO",
        "is_repeated_guest": 0,
        "previous_cancellations": 0,
        "previous_bookings_not_canceled": 0,
        "reserved_room_type": "A",
        "assigned_room_type": "A",
        "booking_changes": 0,
        "deposit_type": "No Deposit",
        "agent": np.nan,
        "company": np.nan,
        "days_in_waiting_list": 0,
        "customer_type": "Transient",
        "adr": 100.0,
        "required_car_parking_spaces": 0,
        "total_of_special_requests": 1,
    }
    row.update(overrides)
    return row


def check_ood(row):
    flags = []
    for col, (lo, hi) in OOD_THRESHOLDS.items():
        val = row.get(col)
        if val is None or pd.isna(val):
            continue
        if val < lo or val > hi:
            flags.append(f"{col}={val} (wajar {lo}..{hi})")
    return flags


def format_prob(prob):
    p = float(np.clip(prob, 0.0, 1.0))
    if p >= 0.9995:
        return ">99.9%"
    if p <= 0.0005:
        return "<0.1%"
    return f"{p * 100:.1f}%"


def risk_category(prob):
    if prob >= 0.7:
        return "Tinggi"
    if prob >= 0.4:
        return "Sedang"
    return "Rendah"


def risk_color(level):
    if level == "Tinggi":
        return "#fb7185"
    if level == "Sedang":
        return "#fbbf24"
    return "#34d399"


def render_risk_gauge(prob, level, model_name):
    p = float(np.clip(prob, 0.0, 1.0))
    color = risk_color(level)
    arc_len = 251.2
    offset = arc_len * (1.0 - p)
    return (
        '<div style="text-align:center;padding:6px 0 2px 0;">'
        '<svg viewBox="0 0 200 118" style="width:100%;max-width:240px;height:auto;overflow:visible;">'
        '<defs><filter id="glow" x="-20%" y="-20%" width="140%" height="140%">'
        '<feGaussianBlur stdDeviation="3.5" result="blur"/>'
        '<feComposite in="SourceGraphic" in2="blur" operator="over"/></filter></defs>'
        '<path d="M 20 102 A 80 80 0 0 1 180 102" fill="none" stroke="rgba(255,255,255,0.12)" stroke-width="14" stroke-linecap="round"/>'
        f'<path d="M 20 102 A 80 80 0 0 1 180 102" fill="none" stroke="{color}" stroke-width="14" stroke-linecap="round" '
        f'stroke-dasharray="{arc_len}" stroke-dashoffset="{offset:.1f}" filter="url(#glow)"/>'
        f'<text x="100" y="84" text-anchor="middle" fill="#ffffff" font-family="JetBrains Mono, monospace" font-size="30" font-weight="800">{format_prob(p)}</text>'
        f'<text x="100" y="106" text-anchor="middle" fill="{color}" font-family="Plus Jakarta Sans, sans-serif" font-size="12" font-weight="700" letter-spacing="1.2">RISIKO {level.upper()}</text>'
        "</svg>"
        f'<div style="font-size:11.5px;color:#99c7c2;margin-top:-4px;">Model Aktif: {model_name}</div>'
        "</div>"
    )


def render_risk_drivers(lead_time, deposit_type, prev_cancel, special_req):
    lt_score = min(100, int((lead_time / 365.0) * 100))
    dep_score = 88 if deposit_type == "No Deposit" else (55 if deposit_type == "Refundable" else 18)
    prev_score = min(100, int(prev_cancel * 25))
    req_score = max(10, 90 - int(special_req * 22))

    drivers = [
        ("Tekanan Lead Time", f"{lead_time} hari", lt_score, "#fbbf24" if lt_score >= 50 else "#2dd4bf"),
        ("Eksposur Deposit", deposit_type, dep_score, "#fb7185" if dep_score >= 70 else "#34d399"),
        ("Riwayat Pembatalan", f"{prev_cancel}x batal", prev_score, "#fb7185" if prev_score >= 40 else "#34d399"),
        ("Permintaan Khusus (Rendah)", f"{special_req} permintaan", req_score, "#38bdf8"),
    ]
    rows = [
        f'<div class="driver-row">'
        f'<div class="driver-meta"><span>{label}</span>'
        f'<span style="font-family:var(--font-mono);color:#99f6e4;">{val_txt}</span></div>'
        f'<div class="driver-track"><div class="driver-fill" style="width:{pct}%;background:{col};"></div></div>'
        f'</div>'
        for label, val_txt, pct, col in drivers
    ]
    return f'<div style="margin-top:12px;">{"".join(rows)}</div>'


def operational_advice(level, deposit_type, lead_time, prev_cancel):
    items = []
    if prev_cancel > 0:
        items.append(("🔎", "Periksa histori pembatalan tamu ini sebelum mengunci alokasi kamar prioritas."))
    if lead_time >= 120:
        items.append(("📅", "Jadwalkan konfirmasi berkala (H-30, H-7, H-2) karena lead time panjang."))
    if level == "Tinggi":
        if deposit_type == "No Deposit":
            items.append(("💳", "Pertimbangkan deposit sebagian atau batas pembatalan gratis yang lebih ketat."))
        elif deposit_type == "Refundable":
            items.append(("⚖️", "Tinjau ketentuan refund dan siapkan cadangan kapasitas secara terukur (bukan overbooking otomatis)."))
        else:
            items.append(("🛡️", "Skema sudah Non Refund; fokus pada verifikasi identitas dan kelancaran pra-check-in."))
    elif level == "Sedang":
        items.append(("✉️", "Kirim pengingat jadwal disertai opsi ubah tanggal terukur untuk menekan pembatalan."))
    else:
        items.append(("✨", "Risiko relatif rendah; pertahankan kualitas layanan dan pemenuhan permintaan khusus."))
    return items


def generate_dummy_csv(rows=1000, seed=123):
    rng = np.random.default_rng(seed)
    records = []
    for idx in range(rows):
        hotel_type = str(rng.choice(["City Hotel", "Resort Hotel"]))
        rec = build_default_row({
            "hotel": hotel_type,
            "lead_time": int(rng.integers(0, 365)),
            "adr": float(np.round(rng.uniform(40.0, 280.0), 2)),
            "adults": int(rng.integers(1, 5)),
            "children": int(rng.integers(0, 3)),
            "babies": int(rng.integers(0, 2)),
            "previous_cancellations": int(rng.integers(0, 5)),
            "total_of_special_requests": int(rng.integers(0, 4)),
            "deposit_type": str(rng.choice(["No Deposit", "Non Refund", "Refundable"])),
        })
        rec["reservation_id"] = f"RES-{idx + 1:05d}"
        records.append(rec)
    return pd.DataFrame(records)


def validate_and_prepare_batch(df_raw):
    df = df_raw.copy()
    df = df.drop(columns=["is_canceled", "reservation_status", "reservation_status_date"], errors="ignore")
    missing_cols = [c for c in REQUIRED_INPUT_COLS if c not in df.columns]
    if missing_cols:
        return None, missing_cols, None

    if "reservation_id" not in df.columns:
        df["reservation_id"] = [f"ROW-{i + 1}" for i in range(len(df))]

    valid_mask = pd.Series(True, index=df.index)
    imputed_count = 0
    ood_count = 0

    for col in ["lead_time", "adr", "adults", "children", "babies", "previous_cancellations", "total_of_special_requests"]:
        coerced = pd.to_numeric(df[col], errors="coerce")
        bad = coerced.isna() | (coerced < 0)
        valid_mask &= ~bad
        df[col] = coerced

    df["hotel"] = df["hotel"].astype(str).str.strip()
    df["deposit_type"] = df["deposit_type"].astype(str).str.strip()
    valid_mask &= df["hotel"].isin(["City Hotel", "Resort Hotel"])
    valid_mask &= df["deposit_type"].isin(["No Deposit", "Non Refund", "Refundable"])

    for _, row in df[valid_mask].iterrows():
        if check_ood(row):
            ood_count += 1

    df_valid = df[valid_mask].copy()
    for col, default_val in SAFE_DEFAULT.items():
        if col in df_valid.columns and df_valid[col].isna().any():
            imputed_count += int(df_valid[col].isna().sum())
            df_valid[col] = df_valid[col].fillna(default_val)

    summary = {
        "total_rows": len(df),
        "valid_rows": len(df_valid),
        "invalid_rows": int((~valid_mask).sum()),
        "imputed_cells": imputed_count,
        "ood_rows": ood_count,
    }
    return df_valid, [], summary


def predict_probability(df_raw, preprocessor, mlp_model, tabnet_model, model_choice):
    if hasattr(preprocessor, "feature_names_in_"):
        expected_cols = list(preprocessor.feature_names_in_)
        aligned = pd.DataFrame([
            {c: row.get(c, np.nan) for c in expected_cols}
            for row in df_raw.to_dict("records")
        ])
    else:
        aligned = df_raw.copy()
    X_proc = preprocessor.transform(aligned).astype(np.float32)
    if model_choice.startswith("MLP"):
        probs = mlp_model.predict(X_proc, verbose=0).ravel()
    else:
        probs = tabnet_model.predict_proba(X_proc)[:, 1]
    return np.clip(probs, 0.0, 1.0)


def apply_preset(key):
    p = PRESETS[key]
    for k, v in p.items():
        st.session_state[k] = v
    st.toast(f"Preset '{key}' diterapkan ke form.", icon="✨")


def render_scenic_strip():
    st.markdown(
        f"""
        <div class="scenic-strip">
          <div class="scenic-card">
            <div class="scenic-img" style="background-image:url('{VILLA_HERO_URI}');"></div>
            <div class="scenic-cap">Villa Privat &amp; Resor Tropis</div>
          </div>
          <div class="scenic-card">
            <div class="scenic-img" style="background-image:url('{VILLA_POOL_URI}');"></div>
            <div class="scenic-cap">Kolam Renang &amp; Area Santai</div>
          </div>
          <div class="scenic-card">
            <div class="scenic-img" style="background-image:url('{LANDSCAPE_URI}');"></div>
            <div class="scenic-cap">Panorama Lembah &amp; Alam</div>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


for k, v in SAFE_DEFAULT.items():
    if k not in st.session_state:
        st.session_state[k] = v

preprocessor, prep_loaded_at = load_preprocessor()
mlp_model, mlp_loaded_at = load_mlp()
tabnet_model, tabnet_loaded_at = load_tabnet()

catalog_df = pd.DataFrame(SAMPLE_HOTELS.values())
n_city = int((catalog_df["hotel"] == "City Hotel").sum())
n_resort = int((catalog_df["hotel"] == "Resort Hotel").sum())
median_adr_idr = to_idr(float(catalog_df["adr"].median()))
total_catalog_adr_idr = to_idr(float(catalog_df["adr"].sum()))
pct_nodep = float((catalog_df["deposit_type"] == "No Deposit").mean() * 100)

# =========================
# SIDEBAR KONTROL SISTEM
# =========================
st.sidebar.markdown(
    f"""
    <div style="display:flex;align-items:center;gap:10px;margin-bottom:14px;">
      <div class="sg-logo sm"><img src="{LOGO_SG_URI}" alt="Logo StayGuard AI" /></div>
      <div>
        <div style="font-size:16px;font-weight:800;color:#ffffff;">StayGuard AI</div>
        <div style="font-size:11px;color:#8fbab5;">Edisi Operasional v2.5</div>
      </div>
    </div>
    """,
    unsafe_allow_html=True,
)

model_choice = st.sidebar.selectbox("Model Prediksi Aktif", ["MLP (Rekomendasi)", "TabNet"])
active_loaded_at = mlp_loaded_at if model_choice.startswith("MLP") else tabnet_loaded_at
metric_badge = "ROC-AUC 0.949" if model_choice.startswith("MLP") else "ROC-AUC 0.940"
auc_short = "94.9%" if model_choice.startswith("MLP") else "94.0%"

st.sidebar.markdown(
    f"""
    <div class="bento-card photo-banner villa-bg" style="padding:16px;">
      <div style="font-size:11px;font-weight:700;text-transform:uppercase;letter-spacing:0.08em;color:#f5c97a;margin-bottom:8px;">Status Sistem</div>
      <div style="font-size:12.5px;line-height:1.7;color:#e6fffb;">
        <div><strong>Model:</strong> {model_choice}</div>
        <div><strong>Uji Test Set:</strong> {metric_badge}</div>
        <div><strong>Kurs Acuan:</strong> Rp {int(USD_TO_IDR):,}/USD</div>
        <div><strong>Preproses:</strong> sklearn 1.6.1</div>
        <div><strong>Dimuat:</strong> <span style="font-family:var(--font-mono);font-size:11px;">{active_loaded_at}</span></div>
      </div>
      <div style="margin-top:12px;">
        <span class="sg-pill"><span class="sg-live-dot"></span> Sistem Aktif</span>
      </div>
    </div>
    """,
    unsafe_allow_html=True,
)

# =========================
# TOP COMMAND BAR
# =========================
st.markdown(
    f"""
    <div class="sg-topbar">
      <div class="sg-brand">
        <div class="sg-logo"><img src="{LOGO_SG_URI}" alt="Logo StayGuard AI" /></div>
        <div>
          <div style="font-size:21px;font-weight:800;color:#ffffff;letter-spacing:-0.02em;">StayGuard AI</div>
          <div style="font-size:12.5px;color:#c4e4e0;">Prediksi Pembatalan Reservasi &amp; Proteksi Pendapatan Hotel</div>
        </div>
      </div>
      <div style="display:flex;gap:8px;align-items:center;flex-wrap:wrap;">
        <span class="sg-pill"><span class="sg-live-dot"></span> {model_choice}</span>
        <span class="sg-pill gold" title="Dievaluasi pada 20% test set dataset hotel_bookings.csv">★ {metric_badge}</span>
        <span class="sg-pill">Kurs Rp {int(USD_TO_IDR):,}</span>
      </div>
    </div>
    """,
    unsafe_allow_html=True,
)

tab_owner, tab_guest, tab_buyer = st.tabs([
    "Pemilik Hotel · Evaluasi & Batch CSV",
    "Calon Pengunjung · Katalog Properti",
    "Investor · Skrining & Audit Awal",
])

# =========================
# TAB 1: PEMILIK HOTEL
# =========================
with tab_owner:
    st.markdown(
        f"""
        <div class="sg-hero">
          <div style="display:flex;flex-direction:column;justify-content:space-between;">
            <div>
              <div class="sg-eyebrow">Proteksi Pendapatan Operasional</div>
              <div class="sg-hero-title">Prediksi Risiko Pembatalan Reservasi Secara Real-Time</div>
              <div class="sg-hero-sub">Estimasi probabilitas pembatalan berbasis histori transaksi <em>hotel_bookings.csv</em> dengan akumulasi nilai dan eksposur pendapatan dalam Rupiah.</div>
            </div>
            <div class="sg-hero-stats">
              <div class="sg-mini-stat" title="Skor ROC-AUC pada 20% data uji (test set) historis.">
                <div class="lbl">ROC-AUC (Test Set)</div>
                <div class="val">{auc_short}</div>
                <div class="sub">Validasi 20% data uji</div>
              </div>
              <div class="sg-mini-stat" title="Dibatasi maksimal 5.000 baris per unggahan.">
                <div class="lbl">Kapasitas Batch CSV</div>
                <div class="val">5.000 / proses</div>
                <div class="sub">Batas aman RAM</div>
              </div>
              <div class="sg-mini-stat" title="Mendeteksi otomatis nilai fitur di luar rentang wajar.">
                <div class="lbl">Validasi Input</div>
                <div class="val">Auto OOD</div>
                <div class="sub">Cek rentang wajar</div>
              </div>
            </div>
          </div>
          <div class="sg-hero-media">
            <div class="sg-hero-art"></div>
            <div class="sg-media-caption">
              <span>Ilustrasi Properti Villa &amp; Resor</span>
              <span style="color:#f5c97a;">● Skor Aktif: {model_choice}</span>
            </div>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    input_mode = st.radio("Mode Analisis", ["Satu Reservasi (Mode Cepat)", "Batch CSV (Hotel Besar)"], horizontal=True)

    if input_mode == "Satu Reservasi (Mode Cepat)":
        p1, p2, p3 = st.columns(3, vertical_alignment="center")
        p1.button("✦ Simulasi Tamu Aman", on_click=apply_preset, args=("positif",), use_container_width=True)
        p2.button("⚡ Simulasi Tamu Berisiko", on_click=apply_preset, args=("negatif",), use_container_width=True)
        p3.button("↺ Reset Nilai Wajar", on_click=apply_preset, args=("positif",), use_container_width=True)

        left_bento, right_bento = st.columns([1.55, 1.05], gap="large")
        with left_bento:
            st.markdown(
                """
                <div class="bento-card">
                  <div class="bento-header">
                    <div class="bento-title">01 · Informasi Hotel &amp; Struktur Tarif</div>
                    <span class="bento-tag">Data Reservasi</span>
                  </div>
                """,
                unsafe_allow_html=True,
            )
            c1, c2 = st.columns(2, vertical_alignment="bottom")
            with c1:
                hotel = st.selectbox("Jenis Hotel", ["City Hotel", "Resort Hotel"], key="hotel")
                adr = st.number_input("Tarif / Malam (USD -> Rp)", step=1.0, key="adr")
            with c2:
                lead_time = st.number_input("Lead Time (Hari)", step=1, key="lead_time")
                deposit_type = st.selectbox("Skema Deposit", ["No Deposit", "Non Refund", "Refundable"], key="deposit_type")
            st.markdown("</div>", unsafe_allow_html=True)

            st.markdown(
                """
                <div class="bento-card">
                  <div class="bento-header">
                    <div class="bento-title">02 · Profil Tamu &amp; Riwayat</div>
                    <span class="bento-tag">Sinyal Tamu</span>
                  </div>
                """,
                unsafe_allow_html=True,
            )
            t1, t2, t3 = st.columns(3, vertical_alignment="bottom")
            with t1:
                adults = st.number_input("Dewasa", step=1, key="adults")
                total_of_special_requests = st.number_input("Permintaan Khusus", step=1, key="total_of_special_requests")
            with t2:
                children = st.number_input("Anak-anak", step=1, key="children")
                previous_cancellations = st.number_input("Batal Sebelumnya", step=1, key="previous_cancellations")
            with t3:
                babies = st.number_input("Bayi", step=1, key="babies")
                st.empty()
            st.markdown("</div>", unsafe_allow_html=True)

            st.markdown(
                """
                <div class="bento-card photo-banner landscape-bg">
                  <div class="bento-title">Catatan Musiman &amp; Karakteristik Resor</div>
                  <div style="font-size:13px;line-height:1.55;color:#eefbf9;max-width:76%;">
                    Properti berbasis alam dan villa umumnya memiliki lead time lebih panjang pada musim liburan. Kombinasi deposit terstruktur dan konfirmasi H-7 membantu menekan pembatalan mendadak.
                  </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

        with right_bento:
            st.markdown(
                """
                <div class="bento-card">
                  <div class="bento-header">
                    <div class="bento-title">Skor Risiko &amp; Akumulasi Pendapatan</div>
                    <span class="bento-tag">Prediksi Instan</span>
                  </div>
                """,
                unsafe_allow_html=True,
            )
            run_pred = st.button("Jalankan Prediksi Reservasi →", type="primary", use_container_width=True)
            if run_pred:
                payload = {
                    "hotel": hotel,
                    "lead_time": lead_time,
                    "adr": adr,
                    "adults": adults,
                    "children": children,
                    "babies": babies,
                    "previous_cancellations": previous_cancellations,
                    "total_of_special_requests": total_of_special_requests,
                    "deposit_type": deposit_type,
                }
                ood_flags = check_ood(payload)
                if ood_flags:
                    st.warning("Input di luar rentang wajar: " + ", ".join(ood_flags))

                df_in = pd.DataFrame([build_default_row(payload)])
                prob = float(predict_probability(df_in, preprocessor, mlp_model, tabnet_model, model_choice)[0])
                level = risk_category(prob)

                est_stay_idr = max(0.0, to_idr(float(adr) * 3.0))
                rev_at_risk_idr = est_stay_idr * prob

                st.markdown(render_risk_gauge(prob, level, model_choice), unsafe_allow_html=True)
                st.markdown(
                    f"""
                    <div class="rev-box">
                      <div class="rev-tile" title="Nilai penuh: {format_idr(est_stay_idr)} (3 malam × kurs Rp {int(USD_TO_IDR):,})">
                        <div class="k">Akumulasi Nilai (3 Malam)</div>
                        <div class="v">{format_idr_compact(est_stay_idr)}</div>
                      </div>
                      <div class="rev-tile" title="Nilai penuh: {format_idr(rev_at_risk_idr)} (akumulasi × probabilitas batal)">
                        <div class="k">Akumulasi Berisiko</div>
                        <div class="v" style="color:{risk_color(level)};">{format_idr_compact(rev_at_risk_idr)}</div>
                      </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
                st.markdown(
                    render_risk_drivers(lead_time, deposit_type, previous_cancellations, total_of_special_requests),
                    unsafe_allow_html=True,
                )

                st.markdown(
                    '<div style="font-size:11.5px;font-weight:700;color:#99f6e4;margin:14px 0 8px 0;text-transform:uppercase;letter-spacing:0.06em;">Saran Operasional</div>',
                    unsafe_allow_html=True,
                )
                advice_html = "".join(
                    f'<div class="advice-item"><span>{ico}</span><span>{txt}</span></div>'
                    for ico, txt in operational_advice(level, deposit_type, lead_time, previous_cancellations)
                )
                st.markdown(advice_html, unsafe_allow_html=True)
                st.toast(f"Prediksi selesai: Risiko {level} ({format_prob(prob)}).", icon="✅")
            else:
                st.markdown(
                    """
                    <div style="text-align:center;padding:24px 12px;color:#c4e4e0;font-size:13px;line-height:1.6;">
                      Klik <strong>Jalankan Prediksi Reservasi</strong> untuk melihat meteran risiko, akumulasi pendapatan berisiko (Rp), dan saran operasional.
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
            st.markdown("</div>", unsafe_allow_html=True)

            chips_html = "".join(
                f'<div class="hotel-chip"><span>{nm}</span><small>{format_idr_compact(to_idr(SAMPLE_HOTELS[nm]["adr"]))}</small></div>'
                for nm in list(SAMPLE_HOTELS.keys())[:4]
            )
            st.markdown(
                f"""
                <div class="bento-card photo-banner villa-bg">
                  <div class="bento-header">
                    <div class="bento-title">Daftar Hotel Cepat</div>
                    <span class="bento-tag">4 Sampel</span>
                  </div>
                  {chips_html}
                </div>
                """,
                unsafe_allow_html=True,
            )
    else:
        st.markdown(
            """
            <div class="bento-card photo-banner villa-bg">
              <div class="bento-header">
                <div class="bento-title">Pemrosesan Batch CSV (Maks. 5.000 Baris)</div>
                <span class="bento-tag">Akumulasi Portofolio</span>
              </div>
              <div style="font-size:13px;color:#d6f5f1;margin-bottom:12px;">
                Unggah file CSV reservasi atau buat data simulasi untuk mengakumulasi nilai reservasi dan eksposur pembatalan dalam Rupiah.
              </div>
            """,
            unsafe_allow_html=True,
        )
        g1, g2, g3 = st.columns([1, 1, 1])
        if g1.button("Buat Simulasi (1.000 baris)", use_container_width=True):
            st.session_state["batch_df"] = generate_dummy_csv(1000, seed=123)
            st.toast("Data simulasi 1.000 baris berhasil dibuat.", icon="📄")
        if g2.button("Buat Simulasi (5.000 baris)", use_container_width=True):
            st.session_state["batch_df"] = generate_dummy_csv(5000, seed=456)
            st.toast("Data simulasi 5.000 baris berhasil dibuat.", icon="📄")
        if g3.button("Bersihkan Batch", use_container_width=True):
            st.session_state.pop("batch_df", None)
            st.rerun()

        uploaded = st.file_uploader("Unggah CSV Reservasi", type=["csv"])
        if uploaded is not None:
            try:
                st.session_state["batch_df"] = pd.read_csv(uploaded)
            except Exception as exc:
                st.error(f"Gagal membaca CSV: {exc}")

        if "batch_df" in st.session_state:
            df_raw_batch = st.session_state["batch_df"]
            if df_raw_batch.empty:
                st.error("File CSV kosong.")
            else:
                if len(df_raw_batch) > MAX_BATCH_ROWS:
                    df_raw_batch = df_raw_batch.head(MAX_BATCH_ROWS)
                df_valid, missing_cols, summary = validate_and_prepare_batch(df_raw_batch)
                if missing_cols:
                    st.error("Kolom wajib hilang: " + ", ".join(missing_cols))
                elif df_valid.empty:
                    st.error("Tidak ada baris valid setelah validasi.")
                else:
                    probs = predict_probability(df_valid, preprocessor, mlp_model, tabnet_model, model_choice)
                    out_df = df_valid.copy()
                    out_df["adr_idr"] = np.round(out_df["adr"] * USD_TO_IDR, 0)
                    out_df["est_stay_value_idr"] = np.round(out_df["adr"] * 3.0 * USD_TO_IDR, 0)
                    out_df["cancel_probability"] = np.round(probs, 4)
                    out_df["risk_level"] = [risk_category(p) for p in probs]
                    out_df["est_rev_at_risk_idr"] = np.round(out_df["est_stay_value_idr"] * probs, 0)
                    out_df["model_used"] = model_choice
                    out_df["predicted_at"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

                    n_total = len(out_df)
                    n_low = int((out_df["risk_level"] == "Rendah").sum())
                    n_med = int((out_df["risk_level"] == "Sedang").sum())
                    n_high = int((out_df["risk_level"] == "Tinggi").sum())
                    total_stay_idr = float(out_df["est_stay_value_idr"].sum())
                    total_rar_idr = float(out_df["est_rev_at_risk_idr"].sum())

                    m1, m2, m3, m4 = st.columns(4)
                    m1.metric("Baris Valid", f"{summary['valid_rows']:,}/{summary['total_rows']:,}")
                    m2.metric(
                        "Akumulasi Nilai (3 Malam)",
                        format_idr_compact(total_stay_idr),
                        help=f"Nilai penuh: {format_idr(total_stay_idr)}",
                    )
                    m3.metric("Risiko Tinggi", f"{n_high:,}", f"{(n_high / n_total) * 100:.1f}%")
                    m4.metric(
                        "Akumulasi Berisiko",
                        format_idr_compact(total_rar_idr),
                        help=f"Nilai penuh: {format_idr(total_rar_idr)}",
                    )

                    p_low = (n_low / n_total) * 100
                    p_med = (n_med / n_total) * 100
                    p_high = (n_high / n_total) * 100
                    st.markdown(
                        f"""
                        <div style="margin:12px 0 16px 0;">
                          <div style="display:flex;justify-content:space-between;font-size:12px;color:#c4e4e0;font-weight:600;">
                            <span>🟢 Rendah: {n_low:,} ({p_low:.1f}%)</span>
                            <span>🟡 Sedang: {n_med:,} ({p_med:.1f}%)</span>
                            <span>🔴 Tinggi: {n_high:,} ({p_high:.1f}%)</span>
                          </div>
                          <div class="dist-bar">
                            <div style="width:{p_low:.2f}%;background:#34d399;"></div>
                            <div style="width:{p_med:.2f}%;background:#fbbf24;"></div>
                            <div style="width:{p_high:.2f}%;background:#fb7185;"></div>
                          </div>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )

                    display_df = out_df[[
                        "reservation_id", "hotel", "lead_time", "adr_idr",
                        "deposit_type", "cancel_probability", "risk_level", "est_rev_at_risk_idr"
                    ]].head(100).copy()
                    display_df["ADR (Rp)"] = display_df["adr_idr"].map(format_idr)
                    display_df["Akumulasi Berisiko (Rp)"] = display_df["est_rev_at_risk_idr"].map(format_idr)
                    cols_show = [
                        "reservation_id", "hotel", "lead_time", "ADR (Rp)",
                        "deposit_type", "cancel_probability", "risk_level", "Akumulasi Berisiko (Rp)"
                    ]
                    st.dataframe(display_df[cols_show], use_container_width=True)
                    st.download_button(
                        "⬇ Unduh Hasil Prediksi Lengkap (CSV)",
                        data=out_df.to_csv(index=False).encode("utf-8"),
                        file_name="stayguard_batch_predictions_idr.csv",
                        mime="text/csv",
                        type="primary",
                    )
        st.markdown("</div>", unsafe_allow_html=True)

# =========================
# TAB 2: CALON PENGUNJUNG
# =========================
with tab_guest:
    st.markdown(
        """
        <div class="bento-card photo-banner landscape-bg">
          <div class="sg-eyebrow">Indeks Katalog Referensi</div>
          <div style="font-size:22px;font-weight:800;color:#ffffff;margin-bottom:6px;">Indikator Stabilitas Pemesanan (Katalog Hotel)</div>
          <div style="font-size:13.5px;color:#e6fffb;max-width:740px;">
            Bandingkan profil risiko pembatalan historis dari 50 properti referensi beserta akumulasi tarif katalog dalam Rupiah.
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown(
        f"""
        <div class="micro-summary">
          <div class="micro-box">
            <div class="k">Komposisi Katalog</div>
            <div class="v">{n_city} City · {n_resort} Resort</div>
            <div class="s">Total {len(SAMPLE_HOTELS)} properti referensi</div>
          </div>
          <div class="micro-box" title="Median: {format_idr(median_adr_idr)} | Akumulasi: {format_idr(total_catalog_adr_idr)}">
            <div class="k">Median &amp; Akumulasi ADR</div>
            <div class="v">{format_idr_compact(median_adr_idr)}</div>
            <div class="s">Akumulasi 50 properti: {format_idr_compact(total_catalog_adr_idr)}</div>
          </div>
          <div class="micro-box">
            <div class="k">Porsi Tanpa Deposit</div>
            <div class="v">{pct_nodep:.0f}%</div>
            <div class="s">Cenderung lebih sensitif pembatalan</div>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    render_scenic_strip()

    g_sel, g_btn = st.columns([2.8, 1.4], vertical_alignment="bottom")
    with g_sel:
        selected_hotel = st.selectbox(
            "Pilih Properti Referensi",
            list(SAMPLE_HOTELS.keys()),
            key="visitor_asset_select",
        )
    with g_btn:
        st.markdown('<div class="sg-action-btn"></div>', unsafe_allow_html=True)
        clicked_guest = st.button(
            "Cek Indikator",
            type="primary",
            use_container_width=True,
            key="visitor_run_btn",
        )

    if clicked_guest:
        rows = []
        for name, props in SAMPLE_HOTELS.items():
            df_in = pd.DataFrame([build_default_row(props)])
            p = float(predict_probability(df_in, preprocessor, mlp_model, tabnet_model, model_choice)[0])
            adr_idr = to_idr(props["adr"])
            rows.append({
                "Hotel": name,
                "Kategori": props["hotel"],
                "ADR (Rp)": format_idr(adr_idr),
                "Skema Deposit": props["deposit_type"],
                "Risiko Batal": round(p, 4),
                "Akumulasi Berisiko (3 Malam)": format_idr(adr_idr * 3.0 * p),
            })
        res_df = pd.DataFrame(rows).sort_values("Risiko Batal").reset_index(drop=True)
        chosen_idx = res_df.index[res_df["Hotel"] == selected_hotel][0]
        chosen = res_df.iloc[chosen_idx]
        p_chosen = float(chosen["Risiko Batal"])
        level = risk_category(p_chosen)
        accum_catalog_rar_idr = to_idr(
            sum(SAMPLE_HOTELS[n]["adr"] * 3.0 * float(r["Risiko Batal"]) for n, r in zip(SAMPLE_HOTELS.keys(), rows))
        )

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Indikator Risiko", format_prob(p_chosen), f"Risiko {level}")
        c2.metric("Peringkat Stabilitas", f"#{chosen_idx + 1} / {len(SAMPLE_HOTELS)}")
        c3.metric("ADR Referensi", format_idr_compact(to_idr(SAMPLE_HOTELS[selected_hotel]["adr"])), help=f"Nilai penuh: {chosen['ADR (Rp)']}")
        c4.metric("Akumulasi Risiko Katalog", format_idr_compact(accum_catalog_rar_idr), help=f"Nilai penuh: {format_idr(accum_catalog_rar_idr)}")

        st.markdown(
            '<div class="bento-card"><div class="bento-header"><div class="bento-title">10 Properti dengan Risiko Pembatalan Terendah</div><span class="bento-tag">Urutan Stabilitas</span></div>',
            unsafe_allow_html=True,
        )
        st.dataframe(res_df.head(10), use_container_width=True)
        st.markdown("</div>", unsafe_allow_html=True)
        st.toast(f"Indikator katalog diperbarui untuk {selected_hotel}.", icon="✨")
    else:
        st.markdown(
            """
            <div class="bento-card photo-banner suite-bg">
              <div class="bento-title">Pratinjau Katalog 50 Properti</div>
              <div style="font-size:13.5px;color:#e6fffb;max-width:700px;">
                Pilih nama properti di atas lalu klik <strong>Cek Indikator</strong> untuk melihat peringkat stabilitas dan akumulasi risiko katalog dalam Rupiah.
              </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

# =========================
# TAB 3: INVESTOR / PEMBELI
# =========================
with tab_buyer:
    st.markdown(
        """
        <div class="bento-card photo-banner suite-bg">
          <div class="sg-eyebrow">Skrining &amp; Pemeriksaan Awal Aset</div>
          <div style="font-size:22px;font-weight:800;color:#ffffff;margin-bottom:6px;">Risiko Operasional &amp; Indikator Pemeriksaan Investasi</div>
          <div style="font-size:13.5px;color:#e6fffb;max-width:740px;">
            Alat bantu skrining awal stabilitas pemesanan dengan akumulasi proyeksi eksposur tahunan dalam Rupiah. Gunakan bersama audit keuangan independen.
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown(
        """
        <div class="micro-summary">
          <div class="micro-box">
            <div class="k">Asumsi Okupansi Benchmark</div>
            <div class="v">68% / tahun</div>
            <div class="s">Basis akumulasi eksposur per kamar</div>
          </div>
          <div class="micro-box">
            <div class="k">Cakupan Audit Lanjutan</div>
            <div class="v">4 Pilar Utama</div>
            <div class="s">RevPAR, kanal OTA, deposit, liabilitas</div>
          </div>
          <div class="micro-box">
            <div class="k">Status Indikator</div>
            <div class="v">Skrining Awal</div>
            <div class="s">Bukan valuasi atau rekomendasi resmi</div>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    render_scenic_strip()

    b_sel, b_btn = st.columns([2.8, 1.4], vertical_alignment="bottom")
    with b_sel:
        buyer_hotel = st.selectbox(
            "Pilih Aset Target",
            list(SAMPLE_HOTELS.keys()),
            key="investor_asset_select",
        )
    with b_btn:
        st.markdown('<div class="sg-action-btn"></div>', unsafe_allow_html=True)
        clicked_buyer = st.button(
            "Jalankan Skrining",
            type="primary",
            use_container_width=True,
            key="investor_run_btn",
        )

    if clicked_buyer:
        props = SAMPLE_HOTELS[buyer_hotel]
        df_in = pd.DataFrame([build_default_row(props)])
        p = float(predict_probability(df_in, preprocessor, mlp_model, tabnet_model, model_choice)[0])
        level = risk_category(p)
        adr_idr = to_idr(props["adr"])
        annual_est_rev_idr = adr_idr * 30 * 12 * 0.68
        annual_rar_idr = annual_est_rev_idr * p

        col_g, col_m = st.columns([1, 2.2], gap="large")
        with col_g:
            st.markdown('<div class="bento-card">', unsafe_allow_html=True)
            st.markdown(render_risk_gauge(p, level, model_choice), unsafe_allow_html=True)
            st.markdown("</div>", unsafe_allow_html=True)
        with col_m:
            b1, b2, b3 = st.columns(3)
            b1.metric("Segmen Aset", props["hotel"])
            b2.metric("ADR Referensi", format_idr_compact(adr_idr), help=f"Nilai penuh: {format_idr(adr_idr)}")
            b3.metric(
                "Akumulasi Eksposur / Tahun",
                format_idr_compact(annual_rar_idr),
                f"Risiko {level}",
                help=f"Nilai penuh: {format_idr(annual_rar_idr)}",
            )

            st.markdown(
                f"""
                <div class="audit-grid">
                  <div class="audit-card">
                    <div class="t">01 · Akumulasi Pendapatan Benchmark</div>
                    <div class="d">Estimasi akumulasi kotor per kamar/tahun: <strong>{format_idr(annual_est_rev_idr)}</strong> (okupansi 68%).</div>
                  </div>
                  <div class="audit-card">
                    <div class="t">02 · Ketergantungan Kanal OTA</div>
                    <div class="d">Evaluasi porsi pemesanan OTA berbiaya komisi dibanding pemesanan langsung dan kontrak korporat.</div>
                  </div>
                  <div class="audit-card">
                    <div class="t">03 · Struktur Deposit &amp; Refund</div>
                    <div class="d">Tinjau efektivitas kebijakan Non Refund untuk melindungi arus kas pada periode musim ramai.</div>
                  </div>
                  <div class="audit-card">
                    <div class="t">04 · Biaya Tetap &amp; Liabilitas</div>
                    <div class="d">Cocokkan potensi volatilitas pembatalan terhadap rasio utang, gaji staf, dan biaya perawatan aset.</div>
                  </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        st.toast(f"Skrining aset selesai untuk {buyer_hotel}.", icon="💼")

# =========================
# EVALUASI & PERBANDINGAN MODEL
# =========================
st.markdown("<div style='height:8px;'></div>", unsafe_allow_html=True)
with st.expander("Evaluasi & Perbandingan Model (UAP — Test Set)"):
    comp_path = os.path.join(RESULTS_DIR, "model_comparison.csv")
    if os.path.exists(comp_path):
        st.dataframe(pd.read_csv(comp_path), use_container_width=True)
    g1, g2 = st.columns(2)
    cm_path = os.path.join(RESULTS_DIR, "confusion_matrix.png")
    roc_path = os.path.join(RESULTS_DIR, "roc_curve.png")
    if os.path.exists(cm_path):
        g1.image(cm_path, caption="Confusion Matrix (Test Set)")
    if os.path.exists(roc_path):
        g2.image(roc_path, caption="Kurva ROC (Test Set)")

st.set_page_config(
    page_title="StayGuard AI — Prediksi Pembatalan & Proteksi Pendapatan Hotel",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODELS_DIR = os.path.join(BASE_DIR, "models")
RESULTS_DIR = os.path.join(BASE_DIR, "results")
ASSETS_DIR = os.path.join(BASE_DIR, "assets")
MAX_BATCH_ROWS = 5000

# Kurs referensi konversi akumulasi USD -> IDR (ubah sesuai kebutuhan presentasi)
USD_TO_IDR = 16_000.0

# Foto pemandangan & villa natural resolusi tinggi (fallback jika folder assets/ belum diisi)
NATURAL_PHOTOS = {
    "bg_app": "https://images.unsplash.com/photo-1507525428034-b723cf961d3e?auto=format&fit=crop&w=1920&q=85",
    "villa_hero": "https://images.unsplash.com/photo-1582719478250-c89cae4dc85b?auto=format&fit=crop&w=1600&q=85",
    "villa_pool": "https://images.unsplash.com/photo-1566073771259-6a8506099945?auto=format&fit=crop&w=1600&q=85",
    "landscape_valley": "https://images.unsplash.com/photo-1506744038136-46273834b3fb?auto=format&fit=crop&w=1600&q=85",
    "luxury_suite": "https://images.unsplash.com/photo-1571896349842-33c89424de2d?auto=format&fit=crop&w=1400&q=85",
}

DEFAULT_LOGO_SVG = (
    '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 120 120">'
    '<defs><linearGradient id="bg" x1="0%" y1="0%" x2="100%" y2="100%">'
    '<stop offset="0%" stop-color="#0f766e"/><stop offset="55%" stop-color="#0d9488"/>'
    '<stop offset="100%" stop-color="#0369a1"/></linearGradient>'
    '<linearGradient id="gold" x1="0%" y1="0%" x2="100%" y2="100%">'
    '<stop offset="0%" stop-color="#fde68a"/><stop offset="100%" stop-color="#d97706"/></linearGradient></defs>'
    '<rect width="120" height="120" rx="26" fill="url(#bg)"/>'
    '<path d="M60 14 L98 28 V60 C98 84 80 100 60 108 C40 100 22 84 22 60 V28 Z" '
    'fill="rgba(7,34,42,0.55)" stroke="url(#gold)" stroke-width="3.5"/>'
    '<path d="M38 46 L60 30 L82 46" fill="none" stroke="url(#gold)" stroke-width="3.5" stroke-linecap="round" stroke-linejoin="round"/>'
    '<text x="60" y="79" text-anchor="middle" fill="#ffffff" '
    'font-family="Plus Jakarta Sans, Arial, sans-serif" font-size="34" font-weight="800" letter-spacing="1">SG</text>'
    "</svg>"
)

DEFAULT_LOGO_URI = (
    "data:image/svg+xml;base64,"
    + base64.b64encode(DEFAULT_LOGO_SVG.encode("utf-8")).decode("ascii")
)

SAFE_DEFAULT = {
    "hotel": "Resort Hotel",
    "lead_time": 14,
    "adr": 95.0,
    "adults": 2,
    "children": 0,
    "babies": 0,
    "previous_cancellations": 0,
    "total_of_special_requests": 2,
    "deposit_type": "Non Refund",
}

PRESETS = {
    "positif": SAFE_DEFAULT.copy(),
    "negatif": {
        "hotel": "City Hotel",
        "lead_time": 320,
        "adr": 240.0,
        "adults": 2,
        "children": 2,
        "babies": 0,
        "previous_cancellations": 4,
        "total_of_special_requests": 0,
        "deposit_type": "No Deposit",
    },
}

OOD_THRESHOLDS = {
    "lead_time": (0, 500),
    "adr": (0.0, 500.0),
    "adults": (1, 10),
    "children": (0, 6),
    "babies": (0, 4),
    "previous_cancellations": (0, 15),
    "total_of_special_requests": (0, 5),
}

REQUIRED_INPUT_COLS = [
    "hotel",
    "lead_time",
    "adr",
    "adults",
    "children",
    "babies",
    "previous_cancellations",
    "total_of_special_requests",
    "deposit_type",
]


def to_idr(usd_val):
    return float(usd_val) * USD_TO_IDR


def format_idr(idr_val):
    val = float(idr_val)
    if np.isnan(val) or np.isinf(val):
        return "Rp 0"
    formatted = f"{val:,.0f}".replace(",", ".")
    return f"Rp {formatted}"


def format_idr_compact(idr_val):
    val = float(idr_val)
    if np.isnan(val) or np.isinf(val):
        return "Rp 0"
    abs_val = abs(val)
    if abs_val >= 1_000_000_000_000:
        return f"Rp {val / 1_000_000_000_000:.2f} T".replace(".", ",")
    if abs_val >= 1_000_000_000:
        return f"Rp {val / 1_000_000_000:.2f} M".replace(".", ",")
    if abs_val >= 1_000_000:
        return f"Rp {val / 1_000_000:.1f} jt".replace(".", ",")
    return format_idr(val)


def load_media_uri(candidates, fallback_url):
    for filename in candidates:
        path = os.path.join(ASSETS_DIR, filename)
        if os.path.exists(path):
            ext = os.path.splitext(filename)[1].lower().lstrip(".")
            mime = "image/svg+xml" if ext == "svg" else f"image/{'jpeg' if ext == 'jpg' else ext}"
            with open(path, "rb") as f:
                b64 = base64.b64encode(f.read()).decode("ascii")
            return f"data:{mime};base64,{b64}"
    return fallback_url


LOGO_SG_URI = load_media_uri(
    ["logo_sg.png", "logo_sg.jpg", "logo_sg.jpeg", "logo_sg.webp", "logo_sg.svg", "logo.png", "logo.svg"],
    DEFAULT_LOGO_URI,
)
BG_APP_URI = load_media_uri(
    ["bg_villa.jpg", "bg_villa.jpeg", "bg_landscape.jpg", "bg_app.png"],
    NATURAL_PHOTOS["bg_app"],
)
VILLA_HERO_URI = load_media_uri(
    ["villa_hero.jpg", "villa_hero.jpeg", "villa_hero.png", "villa_hero.svg"],
    NATURAL_PHOTOS["villa_hero"],
)
VILLA_POOL_URI = load_media_uri(
    ["villa_pool.jpg", "villa_pool.jpeg", "villa_pool.png"],
    NATURAL_PHOTOS["villa_pool"],
)
LANDSCAPE_URI = load_media_uri(
    ["landscape_valley.jpg", "landscape_valley.jpeg", "landscape_valley.png"],
    NATURAL_PHOTOS["landscape_valley"],
)
LUXURY_SUITE_URI = load_media_uri(
    ["luxury_suite.jpg", "luxury_suite.jpeg", "luxury_suite.png"],
    NATURAL_PHOTOS["luxury_suite"],
)

# =========================
# ENTERPRISE LUXURY CSS
# =========================
st.markdown(
    f"""
    <style>
      @import url('https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@500;700&family=Plus+Jakarta+Sans:wght@400;500;600;700;800&display=swap');

      :root {{
        --font-sans: 'Plus Jakarta Sans', -apple-system, BlinkMacSystemFont, sans-serif;
        --font-mono: 'JetBrains Mono', monospace;
        --spring: cubic-bezier(0.22, 1, 0.36, 1);

        --bg-deep: #061c21;
        --glass-surface: rgba(8, 40, 49, 0.80);
        --input-obsidian: #0f1516;

        --teal-primary: #14b8a6;
        --teal-bright: #2dd4bf;
        --cyan-glow: #38bdf8;
        --gold-accent: #f5c97a;
        --danger: #fb7185;
        --warning: #fbbf24;
        --success: #34d399;

        --border-subtle: rgba(153, 246, 228, 0.22);
        --border-active: rgba(45, 212, 191, 0.60);
        --text-primary: #f8fafc;
        --text-secondary: #c4e4e0;
        --text-muted: #8fbab5;
      }}

      #MainMenu, footer, [data-testid="stDecoration"] {{
        visibility: hidden !important;
        height: 0 !important;
      }}

      html, body, [class*="css"] {{
        font-family: var(--font-sans) !important;
      }}

      html, body, .stApp, [data-testid="stAppViewContainer"] {{
        background:
          radial-gradient(circle at 12% 10%, rgba(20, 184, 166, 0.22) 0%, transparent 42%),
          radial-gradient(circle at 88% 82%, rgba(56, 189, 248, 0.16) 0%, transparent 45%),
          linear-gradient(180deg, rgba(6, 34, 42, 0.58) 0%, rgba(7, 42, 52, 0.66) 52%, rgba(5, 26, 33, 0.80) 100%),
          url('{BG_APP_URI}') center/cover fixed no-repeat !important;
        color: var(--text-primary) !important;
      }}

      [data-testid="stHeader"] {{
        background: rgba(6, 30, 38, 0.60) !important;
        backdrop-filter: blur(12px);
        border-bottom: 1px solid var(--border-subtle);
      }}

      .block-container {{
        padding-top: 1.4rem !important;
        padding-bottom: 3rem !important;
        max-width: 1380px !important;
      }}

      [data-testid="stSidebar"], [data-testid="stSidebar"] > div {{
        background: linear-gradient(180deg, rgba(6, 32, 40, 0.95) 0%, rgba(5, 23, 29, 0.98) 100%) !important;
        backdrop-filter: blur(18px);
        border-right: 1px solid var(--border-subtle) !important;
      }}

      .stApp p, .stApp span, .stApp label, .stApp li, .stApp div,
      [data-testid="stSidebar"] p, [data-testid="stSidebar"] span, [data-testid="stSidebar"] label {{
        color: var(--text-primary);
      }}

      [data-testid="stCaptionContainer"], [data-testid="stCaptionContainer"] * {{
        color: var(--text-secondary) !important;
      }}

      .stSelectbox div[data-baseweb="select"] > div,
      .stNumberInput div[data-baseweb="input"] > div,
      .stTextInput input,
      [data-baseweb="input"],
      [data-baseweb="select"] > div {{
        background-color: var(--input-obsidian) !important;
        color: #ffffff !important;
        border: 1px solid rgba(153, 246, 228, 0.30) !important;
        border-radius: 11px !important;
        box-shadow: inset 0 1px 2px rgba(0, 0, 0, 0.45) !important;
        transition: border-color 180ms ease, box-shadow 180ms ease !important;
      }}

      .stSelectbox div[data-baseweb="select"] > div:focus-within,
      .stNumberInput div[data-baseweb="input"] > div:focus-within {{
        border-color: var(--teal-bright) !important;
        box-shadow: 0 0 0 3px rgba(45, 212, 191, 0.22) !important;
      }}

      .stSelectbox span, .stSelectbox div,
      .stNumberInput input, .stNumberInput div,
      [data-baseweb="select"] *, [data-baseweb="popover"] * {{
        color: #ffffff !important;
      }}

      .stNumberInput input {{
        font-family: var(--font-mono) !important;
        font-weight: 600 !important;
      }}

      [data-baseweb="popover"] ul, [data-baseweb="menu"] {{
        background-color: #0b262e !important;
        border: 1px solid var(--border-active) !important;
        border-radius: 12px !important;
      }}

      .stNumberInput button {{
        background-color: #16282c !important;
        color: #ffffff !important;
        border-left: 1px solid var(--border-subtle) !important;
      }}

      .stNumberInput button:hover {{
        background-color: #0f766e !important;
      }}

      .stNumberInput button svg, .stSelectbox svg {{
        fill: #ffffff !important;
        color: #ffffff !important;
      }}

      .stRadio > div {{
        background: rgba(7, 34, 42, 0.78);
        border: 1px solid var(--border-subtle);
        padding: 6px 14px;
        border-radius: 999px;
        display: inline-flex;
        gap: 14px;
      }}

      [data-testid="stMetric"] {{
        background: rgba(7, 34, 42, 0.80);
        border: 1px solid var(--border-subtle);
        border-radius: 16px;
        padding: 14px 16px !important;
        box-shadow: inset 0 1px 0 rgba(255, 255, 255, 0.05);
      }}

      [data-testid="stMetricLabel"] * {{
        color: var(--text-secondary) !important;
        font-size: 11.5px !important;
        font-weight: 600 !important;
        text-transform: uppercase;
        letter-spacing: 0.05em;
      }}

      [data-testid="stMetricValue"], [data-testid="stMetricValue"] > div {{
        font-family: var(--font-mono) !important;
        font-size: clamp(1.15rem, 1.75vw, 1.6rem) !important;
        color: #ffffff !important;
        font-weight: 700 !important;
        white-space: nowrap !important;
        overflow: visible !important;
        text-overflow: clip !important;
      }}

      [data-testid="stMetricDelta"], [data-testid="stMetricDelta"] * {{
        color: #ecfdf5 !important;
        background: rgba(20, 184, 166, 0.28) !important;
        border: 1px solid rgba(94, 234, 212, 0.50) !important;
        border-radius: 999px !important;
        padding: 2px 10px !important;
        font-weight: 700 !important;
      }}

      [data-testid="stAlert"] {{
        background: linear-gradient(90deg, rgba(20, 184, 166, 0.22), rgba(8, 40, 49, 0.92)) !important;
        color: #ffffff !important;
        border: 1px solid var(--border-subtle) !important;
        border-left: 4px solid var(--teal-bright) !important;
        border-radius: 14px !important;
      }}
      [data-testid="stAlert"] * {{
        color: #ffffff !important;
      }}

      @keyframes pulseDot {{
        0%, 100% {{ transform: scale(1); opacity: 1; }}
        50% {{ transform: scale(1.35); opacity: 0.55; }}
      }}

      .sg-topbar {{
        display: flex;
        align-items: center;
        justify-content: space-between;
        flex-wrap: wrap;
        gap: 12px;
        background: linear-gradient(120deg, rgba(8, 42, 52, 0.90), rgba(12, 78, 92, 0.80));
        backdrop-filter: blur(16px);
        border: 1px solid var(--border-subtle);
        box-shadow: 0 18px 40px rgba(3, 18, 24, 0.40), inset 0 1px 0 rgba(255, 255, 255, 0.10);
        border-radius: 20px;
        padding: 16px 24px;
        margin-bottom: 18px;
      }}

      .sg-brand {{
        display: flex;
        align-items: center;
        gap: 14px;
      }}

      .sg-logo {{
        width: 48px;
        height: 48px;
        border-radius: 14px;
        overflow: hidden;
        flex-shrink: 0;
        border: 1.5px solid rgba(245, 201, 122, 0.65);
        box-shadow: 0 8px 20px rgba(20, 184, 166, 0.35);
        background: #061c21;
      }}

      .sg-logo.sm {{
        width: 40px;
        height: 40px;
        border-radius: 12px;
      }}

      .sg-logo img {{
        width: 100%;
        height: 100%;
        object-fit: cover;
        display: block;
      }}

      .sg-live-dot {{
        width: 8px;
        height: 8px;
        border-radius: 50%;
        background: #34d399;
        display: inline-block;
        animation: pulseDot 2s infinite ease-in-out;
      }}

      .sg-pill {{
        display: inline-flex;
        align-items: center;
        gap: 7px;
        padding: 6px 13px;
        border-radius: 999px;
        font-size: 12px;
        font-weight: 700;
        letter-spacing: 0.02em;
        background: rgba(14, 62, 74, 0.78) !important;
        color: #e6fffb !important;
        border: 1px solid var(--border-subtle);
      }}

      .sg-pill.gold {{
        background: rgba(245, 201, 122, 0.14) !important;
        color: var(--gold-accent) !important;
        border-color: rgba(245, 201, 122, 0.42);
      }}

      .sg-hero {{
        display: grid;
        grid-template-columns: 1.25fr 1.15fr;
        gap: 22px;
        align-items: stretch;
        background: linear-gradient(125deg, rgba(6, 32, 40, 0.90) 0%, rgba(10, 62, 74, 0.80) 100%);
        backdrop-filter: blur(16px);
        border: 1px solid var(--border-subtle);
        box-shadow: 0 20px 44px rgba(3, 18, 24, 0.36), inset 0 1px 0 rgba(255, 255, 255, 0.08);
        border-radius: 22px;
        padding: 22px 24px;
        margin-bottom: 18px;
      }}

      .sg-eyebrow {{
        font-size: 11px;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.11em;
        color: var(--gold-accent) !important;
        margin-bottom: 6px;
      }}

      .sg-hero-title {{
        font-size: 25px;
        font-weight: 800;
        line-height: 1.22;
        color: #ffffff !important;
        margin-bottom: 8px;
      }}

      .sg-hero-sub {{
        font-size: 13.5px;
        line-height: 1.55;
        color: var(--text-secondary) !important;
        margin-bottom: 14px;
      }}

      .sg-hero-stats {{
        display: grid;
        grid-template-columns: repeat(3, 1fr);
        gap: 10px;
      }}

      .sg-mini-stat {{
        background: rgba(5, 24, 30, 0.72);
        border: 1px solid var(--border-subtle);
        border-radius: 12px;
        padding: 9px 12px;
        cursor: help;
      }}

      .sg-mini-stat .lbl {{
        font-size: 10px;
        text-transform: uppercase;
        letter-spacing: 0.07em;
        color: var(--text-muted) !important;
      }}

      .sg-mini-stat .val {{
        font-family: var(--font-mono);
        font-size: 14px;
        font-weight: 700;
        color: #ffffff !important;
        margin-top: 2px;
      }}

      .sg-mini-stat .sub {{
        font-size: 10.5px;
        color: #8fbab5 !important;
        margin-top: 2px;
      }}

      .sg-hero-media {{
        display: flex;
        flex-direction: column;
        gap: 8px;
      }}

      .sg-hero-art {{
        flex: 1;
        min-height: 175px;
        border-radius: 16px;
        background: url('{VILLA_HERO_URI}') center/cover no-repeat;
        border: 1px solid var(--border-subtle);
      }}

      .sg-media-caption {{
        display: flex;
        justify-content: space-between;
        align-items: center;
        font-size: 11.5px;
        color: var(--text-secondary) !important;
        padding: 2px 4px;
      }}

      .bento-card {{
        position: relative;
        overflow: hidden;
        background: var(--glass-surface);
        backdrop-filter: blur(14px);
        border: 1px solid var(--border-subtle);
        box-shadow: 0 14px 32px rgba(3, 18, 24, 0.30), inset 0 1px 0 rgba(255, 255, 255, 0.07);
        border-radius: 20px;
        padding: 20px 22px;
        margin-bottom: 16px;
        transition: border-color 220ms ease;
      }}

      .bento-card:hover {{
        border-color: var(--border-active);
      }}

      .bento-card.photo-banner {{
        background-size: cover;
        background-position: center;
      }}

      .bento-card.photo-banner::before {{
        content: "";
        position: absolute;
        inset: 0;
        background: linear-gradient(90deg, rgba(6, 28, 33, 0.90) 0%, rgba(6, 28, 33, 0.62) 55%, rgba(6, 28, 33, 0.18) 100%);
        z-index: 0;
      }}

      .bento-card.photo-banner > * {{
        position: relative;
        z-index: 1;
      }}

      .bento-card.villa-bg {{
        background-image: url('{VILLA_POOL_URI}');
      }}

      .bento-card.landscape-bg {{
        background-image: url('{LANDSCAPE_URI}');
      }}

      .bento-card.suite-bg {{
        background-image: url('{LUXURY_SUITE_URI}');
      }}

      .bento-header {{
        display: flex;
        align-items: center;
        justify-content: space-between;
        margin-bottom: 14px;
        padding-bottom: 10px;
        border-bottom: 1px solid var(--border-subtle);
      }}

      .bento-title {{
        font-size: 15px;
        font-weight: 700;
        color: #ffffff !important;
        letter-spacing: 0.01em;
      }}

      .bento-tag {{
        font-size: 11px;
        font-weight: 700;
        color: #99f6e4 !important;
        background: rgba(20, 184, 166, 0.18);
        border: 1px solid var(--border-subtle);
        padding: 3px 10px;
        border-radius: 999px;
      }}

      .micro-summary {{
        display: grid;
        grid-template-columns: repeat(3, 1fr);
        gap: 12px;
        margin-bottom: 16px;
      }}

      .micro-box {{
        background: rgba(6, 28, 35, 0.78);
        border: 1px solid var(--border-subtle);
        border-radius: 14px;
        padding: 12px 16px;
      }}

      .micro-box .k {{
        font-size: 10.5px;
        text-transform: uppercase;
        letter-spacing: 0.07em;
        color: var(--text-muted) !important;
      }}

      .micro-box .v {{
        font-family: var(--font-mono);
        font-size: 15px;
        font-weight: 700;
        color: #ffffff !important;
        margin-top: 3px;
      }}

      .micro-box .s {{
        font-size: 11.5px;
        color: var(--text-secondary) !important;
        margin-top: 2px;
      }}

      .scenic-strip {{
        display: grid;
        grid-template-columns: repeat(3, 1fr);
        gap: 14px;
        margin-bottom: 16px;
      }}

      .scenic-card {{
        display: flex;
        flex-direction: column;
        background: rgba(6, 28, 35, 0.82);
        border: 1px solid var(--border-subtle);
        border-radius: 16px;
        overflow: hidden;
        transition: transform 280ms var(--spring), border-color 220ms ease;
      }}

      .scenic-card:hover {{
        transform: translateY(-3px);
        border-color: var(--border-active);
      }}

      .scenic-img {{
        height: 142px;
        width: 100%;
        background-size: cover;
        background-position: center;
      }}

      .scenic-cap {{
        padding: 9px 12px;
        font-size: 12px;
        font-weight: 600;
        color: #e6fffb !important;
        border-top: 1px solid var(--border-subtle);
      }}

      .driver-row {{
        margin-bottom: 10px;
      }}
      .driver-meta {{
        display: flex;
        justify-content: space-between;
        font-size: 12px;
        font-weight: 600;
        margin-bottom: 4px;
        color: #e2f5f3 !important;
      }}
      .driver-track {{
        height: 7px;
        border-radius: 999px;
        background: rgba(255, 255, 255, 0.10);
        overflow: hidden;
      }}
      .driver-fill {{
        height: 100%;
        border-radius: 999px;
      }}

      .advice-item {{
        display: flex;
        gap: 10px;
        align-items: flex-start;
        background: rgba(5, 24, 30, 0.68);
        border: 1px solid var(--border-subtle);
        border-radius: 12px;
        padding: 10px 12px;
        margin-bottom: 8px;
        font-size: 12.5px;
        line-height: 1.45;
        color: #f1f5f9 !important;
      }}

      .rev-box {{
        display: grid;
        grid-template-columns: 1fr 1fr;
        gap: 10px;
        margin: 12px 0 14px 0;
      }}
      .rev-tile {{
        background: rgba(5, 24, 30, 0.76);
        border: 1px solid var(--border-subtle);
        border-radius: 12px;
        padding: 10px 12px;
      }}
      .rev-tile .k {{
        font-size: 10.5px;
        text-transform: uppercase;
        letter-spacing: 0.06em;
        color: var(--text-muted) !important;
      }}
      .rev-tile .v {{
        font-family: var(--font-mono);
        font-size: 15px;
        font-weight: 700;
        color: #ffffff !important;
        margin-top: 2px;
      }}

      .hotel-chip {{
        display: flex;
        justify-content: space-between;
        align-items: center;
        gap: 8px;
        background: rgba(6, 28, 35, 0.86);
        border: 1px solid var(--border-subtle);
        border-radius: 12px;
        padding: 9px 12px;
        margin-bottom: 7px;
        font-size: 12.5px;
        font-weight: 600;
        color: #f8fafc !important;
      }}
      .hotel-chip small {{
        font-family: var(--font-mono);
        color: var(--gold-accent) !important;
        white-space: nowrap;
      }}

      .dist-bar {{
        display: flex;
        height: 14px;
        border-radius: 999px;
        overflow: hidden;
        background: rgba(255, 255, 255, 0.08);
        border: 1px solid var(--border-subtle);
        margin: 10px 0 8px 0;
      }}

      .audit-grid {{
        display: grid;
        grid-template-columns: repeat(2, 1fr);
        gap: 12px;
        margin-top: 14px;
      }}
      .audit-card {{
        background: rgba(6, 28, 35, 0.84);
        border: 1px solid var(--border-subtle);
        border-radius: 14px;
        padding: 14px 16px;
      }}
      .audit-card .t {{
        font-size: 13px;
        font-weight: 700;
        color: #5eead4 !important;
        margin-bottom: 4px;
      }}
      .audit-card .d {{
        font-size: 12.5px;
        color: var(--text-secondary) !important;
        line-height: 1.45;
      }}

      .stButton > button, .stDownloadButton > button {{
        background: rgba(10, 52, 64, 0.88) !important;
        color: #ffffff !important;
        border: 1px solid rgba(153, 246, 228, 0.35) !important;
        border-radius: 12px !important;
        font-weight: 600 !important;
        padding: 0.55rem 1rem !important;
        transition: all 220ms var(--spring) !important;
      }}

      .stButton > button:hover, .stDownloadButton > button:hover {{
        background: rgba(20, 184, 166, 0.32) !important;
        border-color: #99f6e4 !important;
        transform: translateY(-2px) !important;
      }}

      .stButton > button[kind="primary"] {{
        background: linear-gradient(135deg, #0d9488 0%, #0284c7 100%) !important;
        color: #ffffff !important;
        border: 1px solid rgba(153, 246, 228, 0.65) !important;
        box-shadow: 0 10px 24px rgba(13, 148, 136, 0.32) !important;
      }}

      .stTabs [data-baseweb="tab-list"] {{
        gap: 8px;
        background: rgba(6, 30, 38, 0.72);
        padding: 6px;
        border-radius: 999px;
        border: 1px solid var(--border-subtle);
        width: fit-content;
        margin-bottom: 16px;
      }}

      .stTabs [data-baseweb="tab"] {{
        background: transparent !important;
        color: var(--text-secondary) !important;
        border: 1px solid transparent !important;
        border-radius: 999px !important;
        padding: 8px 18px !important;
        font-weight: 600 !important;
      }}

      .stTabs [aria-selected="true"] {{
        background: linear-gradient(135deg, #0d9488 0%, #0284c7 100%) !important;
        color: #ffffff !important;
        border-color: rgba(153, 246, 228, 0.50) !important;
      }}

      .stTabs [data-baseweb="tab-highlight"] {{
        display: none !important;
      }}

      [data-testid="stExpander"] {{
        background: rgba(7, 34, 42, 0.84) !important;
        border: 1px solid var(--border-subtle) !important;
        border-radius: 16px !important;
      }}

      [data-testid="stExpander"] summary, [data-testid="stExpander"] summary * {{
        background: transparent !important;
        color: #ffffff !important;
        font-weight: 700 !important;
      }}
    </style>
    """,
    unsafe_allow_html=True,
)

# CSS bertarget khusus tombol yang diawali marker .sg-action-btn (Pengunjung & Investor)
st.markdown(
    """
    <style>
    div[data-testid="stVerticalBlock"]:has(> div > div > div > .sg-action-btn)
        button[kind="secondary"],
    div[data-testid="stVerticalBlock"]:has(> div > div > div > .sg-action-btn)
        button[kind="primary"] {
        height: 44px;
        min-height: 44px;
        white-space: nowrap;
        padding-left: 16px;
        padding-right: 16px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


def build_sample_hotels(count=50):
    rng = np.random.default_rng(42)
    prefixes = [
        "Grand", "Royal", "Atlas", "Merdeka", "Nusantara", "Surya", "Cendana", "Bumi",
        "Kencana", "Samudra", "Arjuna", "Kartika", "Tirta", "Mahkota", "Purnama", "Sentosa",
        "Citra", "Rimba", "Pantai", "Angkasa", "Lestari", "Wijaya", "Dwipa", "Buana", "Mulia",
    ]
    suffixes = ["Hotel", "Suites", "Inn", "Plaza", "Resort", "Residence", "Lodge", "Tower"]
    cities = ["Jakarta", "Surabaya", "Bandung", "Yogyakarta", "Bali", "Malang", "Medan", "Makassar"]
    deposits = ["No Deposit", "Non Refund", "Refundable"]

    hotels = {}
    for i in range(1, count + 1):
        hotel_type = "City Hotel" if i % 2 == 1 else "Resort Hotel"
        name = f"{prefixes[i % len(prefixes)]} {suffixes[i % len(suffixes)]} {cities[i % len(cities)]} #{i:02d}"
        is_high = (i % 3 == 0)
        hotels[name] = {
            "hotel": hotel_type,
            "lead_time": int(rng.integers(160, 420) if is_high else rng.integers(1, 90)),
            "adr": float(np.round(rng.uniform(140, 350) if is_high else rng.uniform(55, 160), 2)),
            "adults": int(rng.integers(1, 5)),
            "children": int(rng.integers(0, 3)),
            "babies": int(rng.integers(0, 2)),
            "previous_cancellations": int(rng.integers(2, 7) if is_high else rng.integers(0, 2)),
            "total_of_special_requests": int(rng.integers(0, 2) if is_high else rng.integers(1, 5)),
            "deposit_type": "No Deposit" if is_high else str(rng.choice(deposits)),
        }
    return hotels


SAMPLE_HOTELS = build_sample_hotels(50)


@st.cache_resource
def load_preprocessor():
    return joblib.load(os.path.join(MODELS_DIR, "preprocessor.pkl")), datetime.now().strftime("%Y-%m-%d %H:%M:%S")


@st.cache_resource
def load_mlp():
    return tf.keras.models.load_model(os.path.join(MODELS_DIR, "mlp_model.keras")), datetime.now().strftime("%Y-%m-%d %H:%M:%S")


@st.cache_resource
def load_tabnet():
    model = TabNetClassifier()
    model.load_model(os.path.join(MODELS_DIR, "tabnet_model.zip"))
    return model, datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def build_default_row(overrides):
    row = {
        "hotel": "City Hotel",
        "lead_time": 45,
        "arrival_date_year": 2017,
        "arrival_date_month": "July",
        "arrival_date_week_number": 27,
        "arrival_date_day_of_month": 1,
        "stays_in_weekend_nights": 1,
        "stays_in_week_nights": 2,
        "adults": 2,
        "children": 0,
        "babies": 0,
        "meal": "BB",
        "country": "PRT",
        "market_segment": "Online TA",
        "distribution_channel": "TA/TO",
        "is_repeated_guest": 0,
        "previous_cancellations": 0,
        "previous_bookings_not_canceled": 0,
        "reserved_room_type": "A",
        "assigned_room_type": "A",
        "booking_changes": 0,
        "deposit_type": "No Deposit",
        "agent": np.nan,
        "company": np.nan,
        "days_in_waiting_list": 0,
        "customer_type": "Transient",
        "adr": 100.0,
        "required_car_parking_spaces": 0,
        "total_of_special_requests": 1,
    }
    row.update(overrides)
    return row


def check_ood(row):
    flags = []
    for col, (lo, hi) in OOD_THRESHOLDS.items():
        val = row.get(col)
        if val is None or pd.isna(val):
            continue
        if val < lo or val > hi:
            flags.append(f"{col}={val} (wajar {lo}..{hi})")
    return flags


def format_prob(prob):
    p = float(np.clip(prob, 0.0, 1.0))
    if p >= 0.9995:
        return ">99.9%"
    if p <= 0.0005:
        return "<0.1%"
    return f"{p * 100:.1f}%"


def risk_category(prob):
    if prob >= 0.7:
        return "Tinggi"
    if prob >= 0.4:
        return "Sedang"
    return "Rendah"


def risk_color(level):
    if level == "Tinggi":
        return "#fb7185"
    if level == "Sedang":
        return "#fbbf24"
    return "#34d399"


def render_risk_gauge(prob, level, model_name):
    p = float(np.clip(prob, 0.0, 1.0))
    color = risk_color(level)
    arc_len = 251.2
    offset = arc_len * (1.0 - p)
    return (
        '<div style="text-align:center;padding:6px 0 2px 0;">'
        '<svg viewBox="0 0 200 118" style="width:100%;max-width:240px;height:auto;overflow:visible;">'
        '<defs><filter id="glow" x="-20%" y="-20%" width="140%" height="140%">'
        '<feGaussianBlur stdDeviation="3.5" result="blur"/>'
        '<feComposite in="SourceGraphic" in2="blur" operator="over"/></filter></defs>'
        '<path d="M 20 102 A 80 80 0 0 1 180 102" fill="none" stroke="rgba(255,255,255,0.12)" stroke-width="14" stroke-linecap="round"/>'
        f'<path d="M 20 102 A 80 80 0 0 1 180 102" fill="none" stroke="{color}" stroke-width="14" stroke-linecap="round" '
        f'stroke-dasharray="{arc_len}" stroke-dashoffset="{offset:.1f}" filter="url(#glow)"/>'
        f'<text x="100" y="84" text-anchor="middle" fill="#ffffff" font-family="JetBrains Mono, monospace" font-size="30" font-weight="800">{format_prob(p)}</text>'
        f'<text x="100" y="106" text-anchor="middle" fill="{color}" font-family="Plus Jakarta Sans, sans-serif" font-size="12" font-weight="700" letter-spacing="1.2">RISIKO {level.upper()}</text>'
        "</svg>"
        f'<div style="font-size:11.5px;color:#99c7c2;margin-top:-4px;">Model Aktif: {model_name}</div>'
        "</div>"
    )


def render_risk_drivers(lead_time, deposit_type, prev_cancel, special_req):
    lt_score = min(100, int((lead_time / 365.0) * 100))
    dep_score = 88 if deposit_type == "No Deposit" else (55 if deposit_type == "Refundable" else 18)
    prev_score = min(100, int(prev_cancel * 25))
    req_score = max(10, 90 - int(special_req * 22))

    drivers = [
        ("Tekanan Lead Time", f"{lead_time} hari", lt_score, "#fbbf24" if lt_score >= 50 else "#2dd4bf"),
        ("Eksposur Deposit", deposit_type, dep_score, "#fb7185" if dep_score >= 70 else "#34d399"),
        ("Riwayat Pembatalan", f"{prev_cancel}x batal", prev_score, "#fb7185" if prev_score >= 40 else "#34d399"),
        ("Permintaan Khusus (Rendah)", f"{special_req} permintaan", req_score, "#38bdf8"),
    ]
    rows = [
        f'<div class="driver-row">'
        f'<div class="driver-meta"><span>{label}</span>'
        f'<span style="font-family:var(--font-mono);color:#99f6e4;">{val_txt}</span></div>'
        f'<div class="driver-track"><div class="driver-fill" style="width:{pct}%;background:{col};"></div></div>'
        f'</div>'
        for label, val_txt, pct, col in drivers
    ]
    return f'<div style="margin-top:12px;">{"".join(rows)}</div>'


def operational_advice(level, deposit_type, lead_time, prev_cancel):
    items = []
    if prev_cancel > 0:
        items.append(("🔎", "Periksa histori pembatalan tamu ini sebelum mengunci alokasi kamar prioritas."))
    if lead_time >= 120:
        items.append(("📅", "Jadwalkan konfirmasi berkala (H-30, H-7, H-2) karena lead time panjang."))
    if level == "Tinggi":
        if deposit_type == "No Deposit":
            items.append(("💳", "Pertimbangkan deposit sebagian atau batas pembatalan gratis yang lebih ketat."))
        elif deposit_type == "Refundable":
            items.append(("⚖️", "Tinjau ketentuan refund dan siapkan cadangan kapasitas secara terukur (bukan overbooking otomatis)."))
        else:
            items.append(("🛡️", "Skema sudah Non Refund; fokus pada verifikasi identitas dan kelancaran pra-check-in."))
    elif level == "Sedang":
        items.append(("✉️", "Kirim pengingat jadwal disertai opsi ubah tanggal terukur untuk menekan pembatalan."))
    else:
        items.append(("✨", "Risiko relatif rendah; pertahankan kualitas layanan dan pemenuhan permintaan khusus."))
    return items


def generate_dummy_csv(rows=1000, seed=123):
    rng = np.random.default_rng(seed)
    records = []
    for idx in range(rows):
        hotel_type = str(rng.choice(["City Hotel", "Resort Hotel"]))
        rec = build_default_row({
            "hotel": hotel_type,
            "lead_time": int(rng.integers(0, 365)),
            "adr": float(np.round(rng.uniform(40.0, 280.0), 2)),
            "adults": int(rng.integers(1, 5)),
            "children": int(rng.integers(0, 3)),
            "babies": int(rng.integers(0, 2)),
            "previous_cancellations": int(rng.integers(0, 5)),
            "total_of_special_requests": int(rng.integers(0, 4)),
            "deposit_type": str(rng.choice(["No Deposit", "Non Refund", "Refundable"])),
        })
        rec["reservation_id"] = f"RES-{idx + 1:05d}"
        records.append(rec)
    return pd.DataFrame(records)


def validate_and_prepare_batch(df_raw):
    df = df_raw.copy()
    df = df.drop(columns=["is_canceled", "reservation_status", "reservation_status_date"], errors="ignore")
    missing_cols = [c for c in REQUIRED_INPUT_COLS if c not in df.columns]
    if missing_cols:
        return None, missing_cols, None

    if "reservation_id" not in df.columns:
        df["reservation_id"] = [f"ROW-{i + 1}" for i in range(len(df))]

    valid_mask = pd.Series(True, index=df.index)
    imputed_count = 0
    ood_count = 0

    for col in ["lead_time", "adr", "adults", "children", "babies", "previous_cancellations", "total_of_special_requests"]:
        coerced = pd.to_numeric(df[col], errors="coerce")
        bad = coerced.isna() | (coerced < 0)
        valid_mask &= ~bad
        df[col] = coerced

    df["hotel"] = df["hotel"].astype(str).str.strip()
    df["deposit_type"] = df["deposit_type"].astype(str).str.strip()
    valid_mask &= df["hotel"].isin(["City Hotel", "Resort Hotel"])
    valid_mask &= df["deposit_type"].isin(["No Deposit", "Non Refund", "Refundable"])

    for _, row in df[valid_mask].iterrows():
        if check_ood(row):
            ood_count += 1

    df_valid = df[valid_mask].copy()
    for col, default_val in SAFE_DEFAULT.items():
        if col in df_valid.columns and df_valid[col].isna().any():
            imputed_count += int(df_valid[col].isna().sum())
            df_valid[col] = df_valid[col].fillna(default_val)

    summary = {
        "total_rows": len(df),
        "valid_rows": len(df_valid),
        "invalid_rows": int((~valid_mask).sum()),
        "imputed_cells": imputed_count,
        "ood_rows": ood_count,
    }
    return df_valid, [], summary


def predict_probability(df_raw, preprocessor, mlp_model, tabnet_model, model_choice):
    if hasattr(preprocessor, "feature_names_in_"):
        expected_cols = list(preprocessor.feature_names_in_)
        aligned = pd.DataFrame([
            {c: row.get(c, np.nan) for c in expected_cols}
            for row in df_raw.to_dict("records")
        ])
    else:
        aligned = df_raw.copy()
    X_proc = preprocessor.transform(aligned).astype(np.float32)
    if model_choice.startswith("MLP"):
        probs = mlp_model.predict(X_proc, verbose=0).ravel()
    else:
        probs = tabnet_model.predict_proba(X_proc)[:, 1]
    return np.clip(probs, 0.0, 1.0)


def apply_preset(key):
    p = PRESETS[key]
    for k, v in p.items():
        st.session_state[k] = v
    st.toast(f"Preset '{key}' diterapkan ke form.", icon="✨")


def render_scenic_strip():
    st.markdown(
        f"""
        <div class="scenic-strip">
          <div class="scenic-card">
            <div class="scenic-img" style="background-image:url('{VILLA_HERO_URI}');"></div>
            <div class="scenic-cap">Villa Privat &amp; Resor Tropis</div>
          </div>
          <div class="scenic-card">
            <div class="scenic-img" style="background-image:url('{VILLA_POOL_URI}');"></div>
            <div class="scenic-cap">Kolam Renang &amp; Area Santai</div>
          </div>
          <div class="scenic-card">
            <div class="scenic-img" style="background-image:url('{LANDSCAPE_URI}');"></div>
            <div class="scenic-cap">Panorama Lembah &amp; Alam</div>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


for k, v in SAFE_DEFAULT.items():
    if k not in st.session_state:
        st.session_state[k] = v

preprocessor, prep_loaded_at = load_preprocessor()
mlp_model, mlp_loaded_at = load_mlp()
tabnet_model, tabnet_loaded_at = load_tabnet()

catalog_df = pd.DataFrame(SAMPLE_HOTELS.values())
n_city = int((catalog_df["hotel"] == "City Hotel").sum())
n_resort = int((catalog_df["hotel"] == "Resort Hotel").sum())
median_adr_idr = to_idr(float(catalog_df["adr"].median()))
total_catalog_adr_idr = to_idr(float(catalog_df["adr"].sum()))
pct_nodep = float((catalog_df["deposit_type"] == "No Deposit").mean() * 100)

# =========================
# SIDEBAR KONTROL SISTEM
# =========================
st.sidebar.markdown(
    f"""
    <div style="display:flex;align-items:center;gap:10px;margin-bottom:14px;">
      <div class="sg-logo sm"><img src="{LOGO_SG_URI}" alt="Logo StayGuard AI" /></div>
      <div>
        <div style="font-size:16px;font-weight:800;color:#ffffff;">StayGuard AI</div>
        <div style="font-size:11px;color:#8fbab5;">Edisi Operasional v2.5</div>
      </div>
    </div>
    """,
    unsafe_allow_html=True,
)

model_choice = st.sidebar.selectbox("Model Prediksi Aktif", ["MLP (Rekomendasi)", "TabNet"])
active_loaded_at = mlp_loaded_at if model_choice.startswith("MLP") else tabnet_loaded_at
metric_badge = "ROC-AUC 0.949" if model_choice.startswith("MLP") else "ROC-AUC 0.940"
auc_short = "94.9%" if model_choice.startswith("MLP") else "94.0%"

st.sidebar.markdown(
    f"""
    <div class="bento-card photo-banner villa-bg" style="padding:16px;">
      <div style="font-size:11px;font-weight:700;text-transform:uppercase;letter-spacing:0.08em;color:#f5c97a;margin-bottom:8px;">Status Sistem</div>
      <div style="font-size:12.5px;line-height:1.7;color:#e6fffb;">
        <div><strong>Model:</strong> {model_choice}</div>
        <div><strong>Uji Test Set:</strong> {metric_badge}</div>
        <div><strong>Kurs Acuan:</strong> Rp {int(USD_TO_IDR):,}/USD</div>
        <div><strong>Preproses:</strong> sklearn 1.6.1</div>
        <div><strong>Dimuat:</strong> <span style="font-family:var(--font-mono);font-size:11px;">{active_loaded_at}</span></div>
      </div>
      <div style="margin-top:12px;">
        <span class="sg-pill"><span class="sg-live-dot"></span> Sistem Aktif</span>
      </div>
    </div>
    """,
    unsafe_allow_html=True,
)

# =========================
# TOP COMMAND BAR
# =========================
st.markdown(
    f"""
    <div class="sg-topbar">
      <div class="sg-brand">
        <div class="sg-logo"><img src="{LOGO_SG_URI}" alt="Logo StayGuard AI" /></div>
        <div>
          <div style="font-size:21px;font-weight:800;color:#ffffff;letter-spacing:-0.02em;">StayGuard AI</div>
          <div style="font-size:12.5px;color:#c4e4e0;">Prediksi Pembatalan Reservasi &amp; Proteksi Pendapatan Hotel</div>
        </div>
      </div>
      <div style="display:flex;gap:8px;align-items:center;flex-wrap:wrap;">
        <span class="sg-pill"><span class="sg-live-dot"></span> {model_choice}</span>
        <span class="sg-pill gold" title="Dievaluasi pada 20% test set dataset hotel_bookings.csv">★ {metric_badge}</span>
        <span class="sg-pill">Kurs Rp {int(USD_TO_IDR):,}</span>
      </div>
    </div>
    """,
    unsafe_allow_html=True,
)

tab_owner, tab_guest, tab_buyer = st.tabs([
    "Pemilik Hotel · Evaluasi & Batch CSV",
    "Calon Pengunjung · Katalog Properti",
    "Investor · Skrining & Audit Awal",
])

# =========================
# TAB 1: PEMILIK HOTEL
# =========================
with tab_owner:
    st.markdown(
        f"""
        <div class="sg-hero">
          <div style="display:flex;flex-direction:column;justify-content:space-between;">
            <div>
              <div class="sg-eyebrow">Proteksi Pendapatan Operasional</div>
              <div class="sg-hero-title">Prediksi Risiko Pembatalan Reservasi Secara Real-Time</div>
              <div class="sg-hero-sub">Estimasi probabilitas pembatalan berbasis histori transaksi <em>hotel_bookings.csv</em> dengan akumulasi nilai dan eksposur pendapatan dalam Rupiah.</div>
            </div>
            <div class="sg-hero-stats">
              <div class="sg-mini-stat" title="Skor ROC-AUC pada 20% data uji (test set) historis.">
                <div class="lbl">ROC-AUC (Test Set)</div>
                <div class="val">{auc_short}</div>
                <div class="sub">Validasi 20% data uji</div>
              </div>
              <div class="sg-mini-stat" title="Dibatasi maksimal 5.000 baris per unggahan.">
                <div class="lbl">Kapasitas Batch CSV</div>
                <div class="val">5.000 / proses</div>
                <div class="sub">Batas aman RAM</div>
              </div>
              <div class="sg-mini-stat" title="Mendeteksi otomatis nilai fitur di luar rentang wajar.">
                <div class="lbl">Validasi Input</div>
                <div class="val">Auto OOD</div>
                <div class="sub">Cek rentang wajar</div>
              </div>
            </div>
          </div>
          <div class="sg-hero-media">
            <div class="sg-hero-art"></div>
            <div class="sg-media-caption">
              <span>Ilustrasi Properti Villa &amp; Resor</span>
              <span style="color:#f5c97a;">● Skor Aktif: {model_choice}</span>
            </div>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    input_mode = st.radio("Mode Analisis", ["Satu Reservasi (Mode Cepat)", "Batch CSV (Hotel Besar)"], horizontal=True)

    if input_mode == "Satu Reservasi (Mode Cepat)":
        p1, p2, p3 = st.columns(3)
        p1.button("✦ Simulasi Tamu Aman", on_click=apply_preset, args=("positif",), use_container_width=True)
        p2.button("⚡ Simulasi Tamu Berisiko", on_click=apply_preset, args=("negatif",), use_container_width=True)
        p3.button("↺ Reset Nilai Wajar", on_click=apply_preset, args=("positif",), use_container_width=True)

        left_bento, right_bento = st.columns([1.55, 1.05], gap="large")
        with left_bento:
            st.markdown(
                """
                <div class="bento-card">
                  <div class="bento-header">
                    <div class="bento-title">01 · Informasi Hotel &amp; Struktur Tarif</div>
                    <span class="bento-tag">Data Reservasi</span>
                  </div>
                """,
                unsafe_allow_html=True,
            )
            c1, c2 = st.columns(2)
            with c1:
                hotel = st.selectbox("Jenis Hotel", ["City Hotel", "Resort Hotel"], key="hotel")
                adr = st.number_input("ADR (Rata-rata Tarif / Malam USD, dikonversi ke Rp)", step=1.0, key="adr")
            with c2:
                lead_time = st.number_input("Lead Time (Hari Sebelum Check-in)", step=1, key="lead_time")
                deposit_type = st.selectbox("Skema Deposit", ["No Deposit", "Non Refund", "Refundable"], key="deposit_type")
            st.markdown("</div>", unsafe_allow_html=True)

            st.markdown(
                """
                <div class="bento-card">
                  <div class="bento-header">
                    <div class="bento-title">02 · Profil Tamu &amp; Riwayat</div>
                    <span class="bento-tag">Sinyal Tamu</span>
                  </div>
                """,
                unsafe_allow_html=True,
            )
            t1, t2, t3 = st.columns(3)
            with t1:
                adults = st.number_input("Dewasa", step=1, key="adults")
                total_of_special_requests = st.number_input("Permintaan Khusus", step=1, key="total_of_special_requests")
            with t2:
                children = st.number_input("Anak-anak", step=1, key="children")
                previous_cancellations = st.number_input("Riwayat Batal Sebelumnya", step=1, key="previous_cancellations")
            with t3:
                babies = st.number_input("Bayi", step=1, key="babies")
            st.markdown("</div>", unsafe_allow_html=True)

            st.markdown(
                """
                <div class="bento-card photo-banner landscape-bg">
                  <div class="bento-title">Catatan Musiman &amp; Karakteristik Resor</div>
                  <div style="font-size:13px;line-height:1.55;color:#eefbf9;max-width:76%;">
                    Properti berbasis alam dan villa umumnya memiliki lead time lebih panjang pada musim liburan. Kombinasi deposit terstruktur dan konfirmasi H-7 membantu menekan pembatalan mendadak.
                  </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

        with right_bento:
            st.markdown(
                """
                <div class="bento-card">
                  <div class="bento-header">
                    <div class="bento-title">Skor Risiko &amp; Akumulasi Pendapatan</div>
                    <span class="bento-tag">Prediksi Instan</span>
                  </div>
                """,
                unsafe_allow_html=True,
            )
            run_pred = st.button("Jalankan Prediksi Reservasi →", type="primary", use_container_width=True)
            if run_pred:
                payload = {
                    "hotel": hotel,
                    "lead_time": lead_time,
                    "adr": adr,
                    "adults": adults,
                    "children": children,
                    "babies": babies,
                    "previous_cancellations": previous_cancellations,
                    "total_of_special_requests": total_of_special_requests,
                    "deposit_type": deposit_type,
                }
                ood_flags = check_ood(payload)
                if ood_flags:
                    st.warning("Input di luar rentang wajar: " + ", ".join(ood_flags))

                df_in = pd.DataFrame([build_default_row(payload)])
                prob = float(predict_probability(df_in, preprocessor, mlp_model, tabnet_model, model_choice)[0])
                level = risk_category(prob)

                est_stay_idr = max(0.0, to_idr(float(adr) * 3.0))
                rev_at_risk_idr = est_stay_idr * prob

                st.markdown(render_risk_gauge(prob, level, model_choice), unsafe_allow_html=True)
                st.markdown(
                    f"""
                    <div class="rev-box">
                      <div class="rev-tile" title="Nilai penuh: {format_idr(est_stay_idr)} (3 malam × kurs Rp {int(USD_TO_IDR):,})">
                        <div class="k">Akumulasi Nilai (3 Malam)</div>
                        <div class="v">{format_idr_compact(est_stay_idr)}</div>
                      </div>
                      <div class="rev-tile" title="Nilai penuh: {format_idr(rev_at_risk_idr)} (akumulasi × probabilitas batal)">
                        <div class="k">Akumulasi Berisiko</div>
                        <div class="v" style="color:{risk_color(level)};">{format_idr_compact(rev_at_risk_idr)}</div>
                      </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
                st.markdown(
                    render_risk_drivers(lead_time, deposit_type, previous_cancellations, total_of_special_requests),
                    unsafe_allow_html=True,
                )

                st.markdown(
                    '<div style="font-size:11.5px;font-weight:700;color:#99f6e4;margin:14px 0 8px 0;text-transform:uppercase;letter-spacing:0.06em;">Saran Operasional</div>',
                    unsafe_allow_html=True,
                )
                advice_html = "".join(
                    f'<div class="advice-item"><span>{ico}</span><span>{txt}</span></div>'
                    for ico, txt in operational_advice(level, deposit_type, lead_time, previous_cancellations)
                )
                st.markdown(advice_html, unsafe_allow_html=True)
                st.toast(f"Prediksi selesai: Risiko {level} ({format_prob(prob)}).", icon="✅")
            else:
                st.markdown(
                    """
                    <div style="text-align:center;padding:24px 12px;color:#c4e4e0;font-size:13px;line-height:1.6;">
                      Klik <strong>Jalankan Prediksi Reservasi</strong> untuk melihat meteran risiko, akumulasi pendapatan berisiko (Rp), dan saran operasional.
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
            st.markdown("</div>", unsafe_allow_html=True)

            chips_html = "".join(
                f'<div class="hotel-chip"><span>{nm}</span><small>{format_idr_compact(to_idr(SAMPLE_HOTELS[nm]["adr"]))}</small></div>'
                for nm in list(SAMPLE_HOTELS.keys())[:4]
            )
            st.markdown(
                f"""
                <div class="bento-card photo-banner villa-bg">
                  <div class="bento-header">
                    <div class="bento-title">Daftar Hotel Cepat</div>
                    <span class="bento-tag">4 Sampel</span>
                  </div>
                  {chips_html}
                </div>
                """,
                unsafe_allow_html=True,
            )
    else:
        st.markdown(
            """
            <div class="bento-card photo-banner villa-bg">
              <div class="bento-header">
                <div class="bento-title">Pemrosesan Batch CSV (Maks. 5.000 Baris)</div>
                <span class="bento-tag">Akumulasi Portofolio</span>
              </div>
              <div style="font-size:13px;color:#d6f5f1;margin-bottom:12px;">
                Unggah file CSV reservasi atau buat data simulasi untuk mengakumulasi nilai reservasi dan eksposur pembatalan dalam Rupiah.
              </div>
            """,
            unsafe_allow_html=True,
        )
        g1, g2, g3 = st.columns([1, 1, 1])
        if g1.button("Buat Simulasi (1.000 baris)", use_container_width=True):
            st.session_state["batch_df"] = generate_dummy_csv(1000, seed=123)
            st.toast("Data simulasi 1.000 baris berhasil dibuat.", icon="📄")
        if g2.button("Buat Simulasi (5.000 baris)", use_container_width=True):
            st.session_state["batch_df"] = generate_dummy_csv(5000, seed=456)
            st.toast("Data simulasi 5.000 baris berhasil dibuat.", icon="📄")
        if g3.button("Bersihkan Batch", use_container_width=True):
            st.session_state.pop("batch_df", None)
            st.rerun()

        uploaded = st.file_uploader("Unggah CSV Reservasi", type=["csv"])
        if uploaded is not None:
            try:
                st.session_state["batch_df"] = pd.read_csv(uploaded)
            except Exception as exc:
                st.error(f"Gagal membaca CSV: {exc}")

        if "batch_df" in st.session_state:
            df_raw_batch = st.session_state["batch_df"]
            if df_raw_batch.empty:
                st.error("File CSV kosong.")
            else:
                if len(df_raw_batch) > MAX_BATCH_ROWS:
                    df_raw_batch = df_raw_batch.head(MAX_BATCH_ROWS)
                df_valid, missing_cols, summary = validate_and_prepare_batch(df_raw_batch)
                if missing_cols:
                    st.error("Kolom wajib hilang: " + ", ".join(missing_cols))
                elif df_valid.empty:
                    st.error("Tidak ada baris valid setelah validasi.")
                else:
                    probs = predict_probability(df_valid, preprocessor, mlp_model, tabnet_model, model_choice)
                    out_df = df_valid.copy()
                    out_df["adr_idr"] = np.round(out_df["adr"] * USD_TO_IDR, 0)
                    out_df["est_stay_value_idr"] = np.round(out_df["adr"] * 3.0 * USD_TO_IDR, 0)
                    out_df["cancel_probability"] = np.round(probs, 4)
                    out_df["risk_level"] = [risk_category(p) for p in probs]
                    out_df["est_rev_at_risk_idr"] = np.round(out_df["est_stay_value_idr"] * probs, 0)
                    out_df["model_used"] = model_choice
                    out_df["predicted_at"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

                    n_total = len(out_df)
                    n_low = int((out_df["risk_level"] == "Rendah").sum())
                    n_med = int((out_df["risk_level"] == "Sedang").sum())
                    n_high = int((out_df["risk_level"] == "Tinggi").sum())
                    total_stay_idr = float(out_df["est_stay_value_idr"].sum())
                    total_rar_idr = float(out_df["est_rev_at_risk_idr"].sum())

                    m1, m2, m3, m4 = st.columns(4)
                    m1.metric("Baris Valid", f"{summary['valid_rows']:,}/{summary['total_rows']:,}")
                    m2.metric(
                        "Akumulasi Nilai (3 Malam)",
                        format_idr_compact(total_stay_idr),
                        help=f"Nilai penuh: {format_idr(total_stay_idr)}",
                    )
                    m3.metric("Risiko Tinggi", f"{n_high:,}", f"{(n_high / n_total) * 100:.1f}%")
                    m4.metric(
                        "Akumulasi Berisiko",
                        format_idr_compact(total_rar_idr),
                        help=f"Nilai penuh: {format_idr(total_rar_idr)}",
                    )

                    p_low = (n_low / n_total) * 100
                    p_med = (n_med / n_total) * 100
                    p_high = (n_high / n_total) * 100
                    st.markdown(
                        f"""
                        <div style="margin:12px 0 16px 0;">
                          <div style="display:flex;justify-content:space-between;font-size:12px;color:#c4e4e0;font-weight:600;">
                            <span>🟢 Rendah: {n_low:,} ({p_low:.1f}%)</span>
                            <span>🟡 Sedang: {n_med:,} ({p_med:.1f}%)</span>
                            <span>🔴 Tinggi: {n_high:,} ({p_high:.1f}%)</span>
                          </div>
                          <div class="dist-bar">
                            <div style="width:{p_low:.2f}%;background:#34d399;"></div>
                            <div style="width:{p_med:.2f}%;background:#fbbf24;"></div>
                            <div style="width:{p_high:.2f}%;background:#fb7185;"></div>
                          </div>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )

                    display_df = out_df[[
                        "reservation_id", "hotel", "lead_time", "adr_idr",
                        "deposit_type", "cancel_probability", "risk_level", "est_rev_at_risk_idr"
                    ]].head(100).copy()
                    display_df["ADR (Rp)"] = display_df["adr_idr"].map(format_idr)
                    display_df["Akumulasi Berisiko (Rp)"] = display_df["est_rev_at_risk_idr"].map(format_idr)
                    cols_show = [
                        "reservation_id", "hotel", "lead_time", "ADR (Rp)",
                        "deposit_type", "cancel_probability", "risk_level", "Akumulasi Berisiko (Rp)"
                    ]
                    st.dataframe(display_df[cols_show], use_container_width=True)
                    st.download_button(
                        "⬇ Unduh Hasil Prediksi Lengkap (CSV)",
                        data=out_df.to_csv(index=False).encode("utf-8"),
                        file_name="stayguard_batch_predictions_idr.csv",
                        mime="text/csv",
                        type="primary",
                    )
        st.markdown("</div>", unsafe_allow_html=True)

# =========================
# TAB 2: CALON PENGUNJUNG
# =========================
with tab_guest:
    st.markdown(
        """
        <div class="bento-card photo-banner landscape-bg">
          <div class="sg-eyebrow">Indeks Katalog Referensi</div>
          <div style="font-size:22px;font-weight:800;color:#ffffff;margin-bottom:6px;">Indikator Stabilitas Pemesanan (Katalog Hotel)</div>
          <div style="font-size:13.5px;color:#e6fffb;max-width:740px;">
            Bandingkan profil risiko pembatalan historis dari 50 properti referensi beserta akumulasi tarif katalog dalam Rupiah.
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown(
        f"""
        <div class="micro-summary">
          <div class="micro-box">
            <div class="k">Komposisi Katalog</div>
            <div class="v">{n_city} City · {n_resort} Resort</div>
            <div class="s">Total {len(SAMPLE_HOTELS)} properti referensi</div>
          </div>
          <div class="micro-box" title="Median: {format_idr(median_adr_idr)} | Akumulasi: {format_idr(total_catalog_adr_idr)}">
            <div class="k">Median &amp; Akumulasi ADR</div>
            <div class="v">{format_idr_compact(median_adr_idr)}</div>
            <div class="s">Akumulasi 50 properti: {format_idr_compact(total_catalog_adr_idr)}</div>
          </div>
          <div class="micro-box">
            <div class="k">Porsi Tanpa Deposit</div>
            <div class="v">{pct_nodep:.0f}%</div>
            <div class="s">Cenderung lebih sensitif pembatalan</div>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    render_scenic_strip()

    g_sel, g_btn = st.columns([2.8, 1.4], vertical_alignment="bottom")
    with g_sel:
        selected_hotel = st.selectbox(
            "Pilih Properti Referensi",
            list(SAMPLE_HOTELS.keys()),
            key="visitor_asset_select",
        )
    with g_btn:
        st.markdown('<div class="sg-action-btn"></div>', unsafe_allow_html=True)
        clicked_guest = st.button(
            "Cek Indikator",
            type="primary",
            use_container_width=True,
            key="visitor_run_btn",
        )

    if clicked_guest:
        rows = []
        for name, props in SAMPLE_HOTELS.items():
            df_in = pd.DataFrame([build_default_row(props)])
            p = float(predict_probability(df_in, preprocessor, mlp_model, tabnet_model, model_choice)[0])
            adr_idr = to_idr(props["adr"])
            rows.append({
                "Hotel": name,
                "Kategori": props["hotel"],
                "ADR (Rp)": format_idr(adr_idr),
                "Skema Deposit": props["deposit_type"],
                "Risiko Batal": round(p, 4),
                "Akumulasi Berisiko (3 Malam)": format_idr(adr_idr * 3.0 * p),
            })
        res_df = pd.DataFrame(rows).sort_values("Risiko Batal").reset_index(drop=True)
        chosen_idx = res_df.index[res_df["Hotel"] == selected_hotel][0]
        chosen = res_df.iloc[chosen_idx]
        p_chosen = float(chosen["Risiko Batal"])
        level = risk_category(p_chosen)
        accum_catalog_rar_idr = to_idr(
            sum(SAMPLE_HOTELS[n]["adr"] * 3.0 * float(r["Risiko Batal"]) for n, r in zip(SAMPLE_HOTELS.keys(), rows))
        )

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Indikator Risiko", format_prob(p_chosen), f"Risiko {level}")
        c2.metric("Peringkat Stabilitas", f"#{chosen_idx + 1} / {len(SAMPLE_HOTELS)}")
        c3.metric("ADR Referensi", format_idr_compact(to_idr(SAMPLE_HOTELS[selected_hotel]["adr"])), help=f"Nilai penuh: {chosen['ADR (Rp)']}")
        c4.metric("Akumulasi Risiko Katalog", format_idr_compact(accum_catalog_rar_idr), help=f"Nilai penuh: {format_idr(accum_catalog_rar_idr)}")

        st.markdown(
            '<div class="bento-card"><div class="bento-header"><div class="bento-title">10 Properti dengan Risiko Pembatalan Terendah</div><span class="bento-tag">Urutan Stabilitas</span></div>',
            unsafe_allow_html=True,
        )
        st.dataframe(res_df.head(10), use_container_width=True)
        st.markdown("</div>", unsafe_allow_html=True)
        st.toast(f"Indikator katalog diperbarui untuk {selected_hotel}.", icon="✨")
    else:
        st.markdown(
            """
            <div class="bento-card photo-banner suite-bg">
              <div class="bento-title">Pratinjau Katalog 50 Properti</div>
              <div style="font-size:13.5px;color:#e6fffb;max-width:700px;">
                Pilih nama properti di atas lalu klik <strong>Cek Indikator</strong> untuk melihat peringkat stabilitas dan akumulasi risiko katalog dalam Rupiah.
              </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

# =========================
# TAB 3: INVESTOR / PEMBELI
# =========================
with tab_buyer:
    st.markdown(
        """
        <div class="bento-card photo-banner suite-bg">
          <div class="sg-eyebrow">Skrining &amp; Pemeriksaan Awal Aset</div>
          <div style="font-size:22px;font-weight:800;color:#ffffff;margin-bottom:6px;">Risiko Operasional &amp; Indikator Pemeriksaan Investasi</div>
          <div style="font-size:13.5px;color:#e6fffb;max-width:740px;">
            Alat bantu skrining awal stabilitas pemesanan dengan akumulasi proyeksi eksposur tahunan dalam Rupiah. Gunakan bersama audit keuangan independen.
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown(
        """
        <div class="micro-summary">
          <div class="micro-box">
            <div class="k">Asumsi Okupansi Benchmark</div>
            <div class="v">68% / tahun</div>
            <div class="s">Basis akumulasi eksposur per kamar</div>
          </div>
          <div class="micro-box">
            <div class="k">Cakupan Audit Lanjutan</div>
            <div class="v">4 Pilar Utama</div>
            <div class="s">RevPAR, kanal OTA, deposit, liabilitas</div>
          </div>
          <div class="micro-box">
            <div class="k">Status Indikator</div>
            <div class="v">Skrining Awal</div>
            <div class="s">Bukan valuasi atau rekomendasi resmi</div>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    render_scenic_strip()

    b_sel, b_btn = st.columns([2.8, 1.4], vertical_alignment="bottom")
    with b_sel:
        buyer_hotel = st.selectbox(
            "Pilih Aset Target",
            list(SAMPLE_HOTELS.keys()),
            key="investor_asset_select",
        )
    with b_btn:
        st.markdown('<div class="sg-action-btn"></div>', unsafe_allow_html=True)
        clicked_buyer = st.button(
            "Jalankan Skrining",
            type="primary",
            use_container_width=True,
            key="investor_run_btn",
        )

    if clicked_buyer:
        props = SAMPLE_HOTELS[buyer_hotel]
        df_in = pd.DataFrame([build_default_row(props)])
        p = float(predict_probability(df_in, preprocessor, mlp_model, tabnet_model, model_choice)[0])
        level = risk_category(p)
        adr_idr = to_idr(props["adr"])
        annual_est_rev_idr = adr_idr * 30 * 12 * 0.68
        annual_rar_idr = annual_est_rev_idr * p

        col_g, col_m = st.columns([1, 2.2], gap="large")
        with col_g:
            st.markdown('<div class="bento-card">', unsafe_allow_html=True)
            st.markdown(render_risk_gauge(p, level, model_choice), unsafe_allow_html=True)
            st.markdown("</div>", unsafe_allow_html=True)
        with col_m:
            b1, b2, b3 = st.columns(3)
            b1.metric("Segmen Aset", props["hotel"])
            b2.metric("ADR Referensi", format_idr_compact(adr_idr), help=f"Nilai penuh: {format_idr(adr_idr)}")
            b3.metric(
                "Akumulasi Eksposur / Tahun",
                format_idr_compact(annual_rar_idr),
                f"Risiko {level}",
                help=f"Nilai penuh: {format_idr(annual_rar_idr)}",
            )

            st.markdown(
                f"""
                <div class="audit-grid">
                  <div class="audit-card">
                    <div class="t">01 · Akumulasi Pendapatan Benchmark</div>
                    <div class="d">Estimasi akumulasi kotor per kamar/tahun: <strong>{format_idr(annual_est_rev_idr)}</strong> (okupansi 68%).</div>
                  </div>
                  <div class="audit-card">
                    <div class="t">02 · Ketergantungan Kanal OTA</div>
                    <div class="d">Evaluasi porsi pemesanan OTA berbiaya komisi dibanding pemesanan langsung dan kontrak korporat.</div>
                  </div>
                  <div class="audit-card">
                    <div class="t">03 · Struktur Deposit &amp; Refund</div>
                    <div class="d">Tinjau efektivitas kebijakan Non Refund untuk melindungi arus kas pada periode musim ramai.</div>
                  </div>
                  <div class="audit-card">
                    <div class="t">04 · Biaya Tetap &amp; Liabilitas</div>
                    <div class="d">Cocokkan potensi volatilitas pembatalan terhadap rasio utang, gaji staf, dan biaya perawatan aset.</div>
                  </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        st.toast(f"Skrining aset selesai untuk {buyer_hotel}.", icon="💼")

# =========================
# EVALUASI & PERBANDINGAN MODEL
# =========================
st.markdown("<div style='height:8px;'></div>", unsafe_allow_html=True)
with st.expander("Evaluasi & Perbandingan Model (UAP — Test Set)"):
    comp_path = os.path.join(RESULTS_DIR, "model_comparison.csv")
    if os.path.exists(comp_path):
        st.dataframe(pd.read_csv(comp_path), use_container_width=True)
    g1, g2 = st.columns(2)
    cm_path = os.path.join(RESULTS_DIR, "confusion_matrix.png")
    roc_path = os.path.join(RESULTS_DIR, "roc_curve.png")
    if os.path.exists(cm_path):
        g1.image(cm_path, caption="Confusion Matrix (Test Set)")
    if os.path.exists(roc_path):
        g2.image(roc_path, caption="Kurva ROC (Test Set)")

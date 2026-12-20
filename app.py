import html
import json
import os
import re
import string

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

try:
    import joblib
    import nltk
    from nltk.corpus import stopwords
    from nltk.stem import WordNetLemmatizer
    from nltk.tokenize import word_tokenize
except ModuleNotFoundError as e:
    st.error(f"Missing dependency: `{e.name}`. Add it to requirements.txt and reboot the app.")
    st.stop()

st.set_page_config(
    page_title="Online Product Reviews - Data Mining",
    layout="wide",
    initial_sidebar_state="collapsed",
)

PALETTES = {
    "dark": {
        "bg": "#28060E",
        "card": "#300A14",
        "card_hover": "#3B0E1A",
        "border": "#6E3542",
        "divider": "rgba(110, 53, 66, 0.55)",
        "accent": "#F5D6B8",
        "accent_text": "#28060E",
        "text": "#EAD7D1",
        "muted": "#BC969D",
        "track": "#52232F",
        "chart_primary": "#F5D6B8",
        "chart_secondary": "#BC969D",
        "chart_tertiary": "#8E4A5A",
        "chart_quaternary": "#D9A79C",
        "chart_fill": "rgba(245, 214, 184, 0.14)",
        "heatmap_scale": [[0.0, "#300A14"], [0.45, "#7A3646"], [1.0, "#F5D6B8"]],
    },
    "light": {
        "bg": "#FAF1E8",
        "card": "#FFF9F3",
        "card_hover": "#F3E4D7",
        "border": "#B8848F",
        "divider": "rgba(184, 132, 143, 0.45)",
        "accent": "#28060E",
        "accent_text": "#FAF1E8",
        "text": "#3A121C",
        "muted": "#7A4853",
        "track": "#E4CEC7",
        "chart_primary": "#28060E",
        "chart_secondary": "#9A5564",
        "chart_tertiary": "#CFA6AE",
        "chart_quaternary": "#6E3542",
        "chart_fill": "rgba(40, 6, 14, 0.10)",
        "heatmap_scale": [[0.0, "#FFF9F3"], [0.5, "#CFA6AE"], [1.0, "#28060E"]],
    },
}

if "theme" not in st.session_state:
    st.session_state["theme"] = "dark"
if "nav_view" not in st.session_state:
    st.session_state["nav_view"] = "Model & Predictor"
if "preset_key" not in st.session_state:
    st.session_state["preset_key"] = "Positive detailed"
if "pred_title" not in st.session_state:
    st.session_state["pred_title"] = "Love the scent and quality, works great every day"
if "pred_text" not in st.session_state:
    st.session_state["pred_text"] = (
        "This product is amazing and smells great! Gentle on skin, easy to apply, "
        "and a bottle lasts for months. Definitely worth the price and I will buy again."
    )
if "pred_helpful" not in st.session_state:
    st.session_state["pred_helpful"] = 2
if "pred_verified" not in st.session_state:
    st.session_state["pred_verified"] = True
if "pred_image" not in st.session_state:
    st.session_state["pred_image"] = False
if "cm_model_name" not in st.session_state:
    st.session_state["cm_model_name"] = "Stacking Classifier"

PRESETS = {
    "Positive detailed": {
        "helpful": 2,
        "verified": True,
        "image": False,
        "title": "Love the scent and quality, works great every day",
        "text": (
            "This product is amazing and smells great! Gentle on skin, easy to apply, "
            "and a bottle lasts for months. Definitely worth the price and I will buy again."
        ),
    },
    "Critical complaint": {
        "helpful": 1,
        "verified": True,
        "image": True,
        "title": "Waste of money, leaked and broke immediately",
        "text": (
            "Very disappointed with this purchase. The pump broke on the first day, the formula "
            "smells terrible, and it irritated my skin. Not worth the money at all."
        ),
    },
    "Short praise": {
        "helpful": 0,
        "verified": True,
        "image": False,
        "title": "Great",
        "text": "Good product works fine and arrived quickly.",
    },
}


def apply_preset(pname: str):
    preset = PRESETS[pname]
    st.session_state["preset_key"] = pname
    st.session_state["pred_helpful"] = preset["helpful"]
    st.session_state["slider_helpful"] = preset["helpful"]
    st.session_state["pred_verified"] = preset["verified"]
    st.session_state["w_pred_verified"] = preset["verified"]
    st.session_state["pred_image"] = preset["image"]
    st.session_state["w_pred_image"] = preset["image"]
    st.session_state["pred_title"] = preset["title"]
    st.session_state["w_pred_title"] = preset["title"]
    st.session_state["pred_text"] = preset["text"]
    st.session_state["w_pred_text"] = preset["text"]


def sync_state(state_key: str, widget_key: str):
    st.session_state[state_key] = st.session_state[widget_key]


def toggle_theme():
    st.session_state["theme"] = "light" if st.session_state["theme"] == "dark" else "dark"


def set_nav_view(view_name: str):
    st.session_state["nav_view"] = view_name

p = PALETTES[st.session_state["theme"]]


def inject_theme_css(palette: dict, is_light: bool, slider_css_extra: str = ""):
    base_slider_light = ""
    if is_light:
        base_slider_light = f"""
        div[data-testid="stSlider"] div:has(> [data-testid="stSliderThumbValue"]) {{
            background-color: {palette["accent"]} !important;
        }}
        div[data-testid="stSlider"] [data-testid="stSliderThumbValue"] {{
            color: {palette["accent"]} !important;
        }}
        {slider_css_extra}
        """

    st.markdown(
        f"""
        <style>
            @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Playfair+Display:wght@600;700;800&display=swap');

            html, body, .stApp, [data-testid="stAppViewContainer"] {{
                background-color: {palette["bg"]} !important;
                color: {palette["text"]} !important;
                font-family: 'DM Sans', sans-serif !important;
            }}

            header[data-testid="stHeader"],
            #MainMenu,
            footer,
            section[data-testid="stSidebar"],
            div[data-testid="collapsedControl"] {{
                display: none !important;
            }}

            .block-container {{
                max-width: 1260px !important;
                padding-top: 2.1rem !important;
                padding-bottom: 3rem !important;
                padding-left: 2rem !important;
                padding-right: 2rem !important;
            }}

            .hero-title {{
                font-family: 'Playfair Display', Georgia, serif !important;
                font-size: clamp(2.1rem, 3.8vw, 3.15rem) !important;
                font-weight: 700 !important;
                line-height: 1.08 !important;
                color: {palette["accent"]} !important;
                margin: 0 0 0.45rem 0 !important;
                letter-spacing: -0.02em !important;
            }}

            .hero-subtitle {{
                font-family: 'DM Sans', sans-serif !important;
                font-size: 0.96rem !important;
                line-height: 1.5 !important;
                color: {palette["muted"]} !important;
                max-width: 650px;
                margin: 0 !important;
            }}

            .card-title {{
                font-family: 'Playfair Display', Georgia, serif !important;
                font-size: 1.45rem !important;
                font-weight: 700 !important;
                color: {palette["accent"]} !important;
                margin: 0 0 0.25rem 0 !important;
                line-height: 1.2 !important;
            }}

            .card-subtitle {{
                font-family: 'DM Sans', sans-serif !important;
                font-size: 0.85rem !important;
                color: {palette["muted"]} !important;
                margin: 0 0 0.85rem 0 !important;
            }}

            .section-label {{
                font-family: 'DM Sans', sans-serif !important;
                font-size: 0.86rem !important;
                font-weight: 600 !important;
                color: {palette["accent"]} !important;
                margin: 0.85rem 0 0.4rem 0 !important;
            }}

            .slider-caption {{
                font-family: 'DM Sans', sans-serif !important;
                font-size: 0.84rem !important;
                color: {palette["muted"]} !important;
                margin: 0.35rem 0 0.1rem 0 !important;
            }}

            .slider-readout {{
                font-family: 'Playfair Display', Georgia, serif !important;
                font-size: 2.15rem !important;
                font-weight: 700 !important;
                color: {palette["accent"]} !important;
                line-height: 1.08 !important;
                margin: 0.1rem 0 0.25rem 0 !important;
                font-variant-numeric: tabular-nums;
            }}

            /* Bordered Streamlit containers -> elevated editorial cards */
            div[class*="st-key-card_"] {{
                background-color: {palette["card"]} !important;
                border: 1px solid {palette["border"]} !important;
                border-radius: 18px !important;
                padding: 1.25rem 1.35rem !important;
            }}

            /* Pill Buttons */
            div[data-testid="stButton"] button,
            button[data-testid="stBaseButton-primary"],
            button[data-testid="stBaseButton-secondary"] {{
                border-radius: 999px !important;
                padding: 0.44rem 0.85rem !important;
                min-height: 2.35rem !important;
                white-space: nowrap !important;
                font-family: 'DM Sans', sans-serif !important;
                font-size: 0.82rem !important;
                font-weight: 600 !important;
                transition: all 0.15s ease !important;
                box-shadow: none !important;
            }}

            button[data-testid="stBaseButton-primary"],
            div[data-testid="stButton"] button[kind="primary"] {{
                background-color: {palette["accent"]} !important;
                border: 1px solid {palette["accent"]} !important;
                color: {palette["accent_text"]} !important;
            }}
            button[data-testid="stBaseButton-primary"] p,
            button[data-testid="stBaseButton-primary"] span,
            div[data-testid="stButton"] button[kind="primary"] p {{
                color: {palette["accent_text"]} !important;
                font-weight: 700 !important;
            }}

            button[data-testid="stBaseButton-secondary"],
            div[data-testid="stButton"] button[kind="secondary"] {{
                background-color: transparent !important;
                border: 1px solid {palette["border"]} !important;
                color: {palette["text"]} !important;
            }}
            button[data-testid="stBaseButton-secondary"] p,
            div[data-testid="stButton"] button[kind="secondary"] p {{
                color: {palette["text"]} !important;
                font-weight: 500 !important;
            }}
            button[data-testid="stBaseButton-secondary"]:hover,
            div[data-testid="stButton"] button[kind="secondary"]:hover {{
                background-color: {palette["card_hover"]} !important;
                border-color: {palette["accent"]} !important;
            }}

            /* Sliders */
            div[data-testid="stSlider"] label p {{
                color: {palette["muted"]} !important;
                font-size: 0.82rem !important;
            }}
            div[data-testid="stSlider"] [data-testid="stSliderTickBar"],
            div[data-testid="stSlider"] [data-testid="stSliderThumbValue"] {{
                color: {palette["accent"]} !important;
            }}
            {base_slider_light}

            /* Full-width bordered checkbox rows */
            div.stElementContainer:has(div[data-testid="stCheckbox"]),
            div[data-testid="stCheckbox"] {{
                width: 100% !important;
                display: block !important;
            }}
            div[data-testid="stCheckbox"] {{
                border: 1px solid {palette["border"]} !important;
                border-radius: 12px !important;
                padding: 0.65rem 0.9rem !important;
                background-color: transparent !important;
                margin-bottom: 0.35rem !important;
                box-sizing: border-box !important;
            }}
            div[data-testid="stCheckbox"] label {{
                width: 100% !important;
                display: flex !important;
                align-items: center !important;
                margin: 0 !important;
                cursor: pointer !important;
            }}
            div[data-testid="stCheckbox"] label > div:first-of-type {{
                background-color: transparent !important;
                border: 1.5px solid {palette["border"]} !important;
                border-radius: 5px !important;
                box-shadow: none !important;
            }}
            div[data-testid="stCheckbox"] label:has(input:checked) > div:first-of-type,
            div[data-testid="stCheckbox"] label[data-selected="true"] > div:first-of-type {{
                background-color: {palette["accent"]} !important;
                border-color: {palette["accent"]} !important;
            }}
            div[data-testid="stCheckbox"] label:has(input:checked) > div:first-of-type svg,
            div[data-testid="stCheckbox"] label:has(input:checked) > div:first-of-type polyline,
            div[data-testid="stCheckbox"] label[data-selected="true"] > div:first-of-type svg,
            div[data-testid="stCheckbox"] label[data-selected="true"] > div:first-of-type polyline {{
                stroke: {palette["accent_text"]} !important;
                color: {palette["accent_text"]} !important;
            }}
            div[data-testid="stCheckbox"] label p {{
                color: {palette["text"]} !important;
                font-size: 0.88rem !important;
                font-weight: 500 !important;
            }}

            /* Text inputs, text areas, and Selectbox */
            div[data-testid="stTextInput"] label p,
            div[data-testid="stTextArea"] label p,
            div[data-testid="stSelectbox"] label p {{
                color: {palette["muted"]} !important;
                font-size: 0.82rem !important;
                font-weight: 500 !important;
            }}

            div[data-testid="stTextInput"] div[data-baseweb="input"],
            div[data-testid="stTextInput"] div[data-baseweb="base-input"],
            div[data-testid="stTextArea"] div[data-baseweb="textarea"],
            div[data-testid="stTextArea"] div[data-baseweb="base-input"] {{
                background-color: {palette["bg"]} !important;
                border: 1px solid {palette["border"]} !important;
                border-radius: 12px !important;
                color: {palette["text"]} !important;
            }}

            div[data-testid="stTextInput"] div[data-baseweb="base-input"] > div,
            div[data-testid="stTextArea"] div[data-baseweb="base-input"] > div {{
                background-color: transparent !important;
                color: {palette["text"]} !important;
            }}

            div[data-testid="stTextInput"] input,
            div[data-testid="stTextArea"] textarea {{
                background-color: {palette["bg"]} !important;
                color: {palette["text"]} !important;
                -webkit-text-fill-color: {palette["text"]} !important;
                caret-color: {palette["accent"]} !important;
                font-family: 'DM Sans', sans-serif !important;
                font-size: 0.88rem !important;
                line-height: 1.45 !important;
            }}

            div[data-testid="stSelectbox"] > div > div {{
                background-color: {palette["bg"]} !important;
                border: 1px solid {palette["border"]} !important;
                border-radius: 12px !important;
                color: {palette["text"]} !important;
            }}
            div[data-testid="stSelectbox"] input {{
                background-color: transparent !important;
                color: {palette["text"]} !important;
                -webkit-text-fill-color: {palette["text"]} !important;
                font-family: 'DM Sans', sans-serif !important;
                font-size: 0.88rem !important;
            }}
            div[data-testid="stSelectbox"] svg {{
                color: {palette["muted"]} !important;
                fill: {palette["muted"]} !important;
            }}

            div[data-testid="stSelectboxVirtualDropdown"] {{
                background-color: {palette["card"]} !important;
                border: 1px solid {palette["border"]} !important;
                border-radius: 12px !important;
            }}
            div[data-testid="stSelectboxVirtualDropdown"] div[role="option"],
            div[data-testid="stSelectboxVirtualDropdown"] span {{
                color: {palette["text"]} !important;
            }}
            div[data-testid="stSelectboxVirtualDropdown"] div[role="option"]:hover,
            div[data-testid="stSelectboxVirtualDropdown"] div[data-focused="true"] {{
                background-color: {palette["card_hover"]} !important;
            }}

            /* KPI Cards */
            .kpi-card {{
                background-color: {palette["card"]};
                border: 1px solid {palette["border"]};
                border-radius: 18px;
                padding: 1.15rem 1.25rem 1.1rem 1.25rem;
                min-height: 118px;
                display: flex;
                flex-direction: column;
                justify-content: space-between;
            }}
            .kpi-value {{
                font-family: 'Playfair Display', Georgia, serif;
                font-size: 2.05rem;
                font-weight: 700;
                line-height: 1.05;
                color: {palette["accent"]};
                font-variant-numeric: tabular-nums;
                margin-bottom: 0.35rem;
            }}
            .kpi-label {{
                font-family: 'DM Sans', sans-serif;
                font-size: 0.82rem;
                color: {palette["muted"]};
                line-height: 1.3;
            }}
            .kpi-track {{
                width: 100%;
                height: 5px;
                background-color: {palette["track"]};
                border-radius: 999px;
                margin-top: 0.7rem;
                overflow: hidden;
            }}
            .kpi-fill {{
                height: 100%;
                background-color: {palette["accent"]};
                border-radius: 999px;
            }}

            /* Editorial Table */
            .ed-table-card {{
                background-color: {palette["card"]};
                border: 1px solid {palette["border"]};
                border-radius: 18px;
                padding: 1.3rem 1.45rem;
                margin-top: 1rem;
                margin-bottom: 1rem;
            }}
            .ed-table {{
                width: 100%;
                border-collapse: collapse;
                margin-top: 0.65rem;
            }}
            .ed-table th {{
                text-align: left;
                font-family: 'DM Sans', sans-serif;
                font-size: 0.82rem;
                font-weight: 500;
                color: {palette["muted"]};
                padding: 0.55rem 0.65rem 0.7rem 0.25rem;
                border-bottom: 1px solid {palette["divider"]};
            }}
            .ed-table td {{
                font-family: 'DM Sans', sans-serif;
                font-size: 0.9rem;
                color: {palette["text"]};
                padding: 0.82rem 0.65rem 0.82rem 0.25rem;
                border-bottom: 1px solid {palette["divider"]};
                font-variant-numeric: tabular-nums;
                vertical-align: middle;
            }}
            .ed-table tr:last-child td {{
                border-bottom: none;
            }}
            .ed-pill {{
                display: inline-block;
                background-color: {palette["accent"]};
                color: {palette["accent_text"]};
                font-size: 0.76rem;
                font-weight: 700;
                padding: 0.24rem 0.78rem;
                border-radius: 999px;
                letter-spacing: 0.01em;
                white-space: nowrap;
            }}
            .ed-pill-outline {{
                display: inline-block;
                background-color: transparent;
                color: {palette["text"]};
                border: 1px solid {palette["border"]};
                font-size: 0.76rem;
                font-weight: 600;
                padding: 0.22rem 0.75rem;
                border-radius: 999px;
                white-space: nowrap;
            }}

            /* Review comparison cards */
            .review-card {{
                background-color: {palette["bg"]};
                border: 1px solid {palette["border"]};
                border-radius: 14px;
                padding: 1rem 1.1rem;
                margin-bottom: 0.75rem;
            }}
            .review-meta {{
                font-size: 0.79rem;
                color: {palette["muted"]};
                margin-bottom: 0.55rem;
                line-height: 1.55;
            }}
            .review-body {{
                font-size: 0.89rem;
                color: {palette["text"]};
                line-height: 1.52;
                white-space: pre-wrap;
            }}
            .editorial-note {{
                background-color: {palette["card"]};
                border: 1px solid {palette["border"]};
                border-radius: 14px;
                padding: 0.9rem 1.15rem;
                font-size: 0.85rem;
                color: {palette["muted"]};
                line-height: 1.48;
                margin-top: 0.75rem;
            }}
        </style>
        """,
        unsafe_allow_html=True,
    )


def slider_track_rule(key_name: str, pct_start: float, pct_end: float, palette: dict) -> str:
    return (
        f'div[class*="st-key-{key_name}"] div:has(> [data-testid="stSliderTickBar"]) > div:first-child {{'
        f' background: linear-gradient(to right, {palette["track"]} {pct_start:.1f}%, '
        f'{palette["accent"]} {pct_start:.1f}%, {palette["accent"]} {pct_end:.1f}%, '
        f'{palette["track"]} {pct_end:.1f}%) !important; }}'
    )


@st.cache_data
def load_summary():
    with open("artifacts/summary_metrics.json", "r", encoding="utf-8") as f:
        return json.load(f)


@st.cache_data
def load_model_comparison():
    return pd.read_csv("artifacts/model_comparison.csv")


@st.cache_data
def load_overfitting_curve():
    return pd.read_csv("artifacts/overfitting_curve.csv")


@st.cache_data
def load_bagging_vs_boosting():
    return pd.read_csv("artifacts/bagging_vs_boosting.csv")


@st.cache_data
def load_feature_importances():
    return pd.read_csv("artifacts/feature_importances.csv")


@st.cache_data
def load_lsh_tuning():
    return pd.read_csv("artifacts/lsh_tuning.csv")


@st.cache_data
def load_lsh_groups():
    return pd.read_csv("artifacts/lsh_groups.csv")


@st.cache_data
def load_isomap_2d():
    return pd.read_csv("artifacts/isomap_2d.csv")


@st.cache_resource
def load_nlp_tools():
    for res in ["punkt", "punkt_tab", "stopwords", "wordnet", "omw-1.4"]:
        nltk.download(res, quiet=True)
    return set(stopwords.words("english")), WordNetLemmatizer(), str.maketrans("", "", string.punctuation)


@st.cache_resource
def load_inference_pipeline():
    model = joblib.load("artifacts/best_model.joblib")
    tfidf = joblib.load("artifacts/tfidf_vectorizer.joblib")
    scaler = joblib.load("artifacts/scaler.joblib")
    return model, tfidf, scaler


def preprocess_review_text(text: str) -> str:
    stop_words, lemmatizer, punct_table = load_nlp_tools()
    text_clean = str(text).lower().translate(punct_table)
    tokens = word_tokenize(text_clean)
    lemmas = [lemmatizer.lemmatize(w) for w in tokens if w.isalpha() and w not in stop_words]
    return " ".join(lemmas)


def build_feature_matrix(
    title_text: str,
    review_text: str,
    helpful_votes: int,
    verified_purchase: bool,
    has_image: bool,
    defaults: dict,
    numeric_cols: list,
    feature_names: list,
    tfidf,
) -> tuple:
    raw_txt = review_text or ""
    raw_ttl = title_text or ""
    review_len = len(raw_txt)
    word_count = len(raw_txt.split())
    title_word_count = len(raw_ttl.split())
    exclamation_count = raw_txt.count("!")
    avg_word_len = (review_len / word_count) if word_count > 0 else 0.0

    clean_txt = preprocess_review_text(raw_txt)
    tfidf_vec = tfidf.transform([clean_txt]).toarray().astype(np.float32)

    num_map = {
        "review_len": float(review_len),
        "word_count": float(word_count),
        "title_word_count": float(title_word_count),
        "exclamation_count": float(exclamation_count),
        "avg_word_len": float(avg_word_len),
        "verified_purchase": float(int(verified_purchase)),
        "has_image": float(int(has_image)),
        "helpful_vote": float(helpful_votes),
        "review_year": float(defaults["review_year"]),
    }
    num_arr = np.array([[num_map[c] for c in numeric_cols]], dtype=np.float32)
    X_df = pd.DataFrame(np.hstack([num_arr, tfidf_vec]), columns=feature_names, dtype=np.float32)
    return X_df, word_count, clean_txt


def render_kpi_card(value: str, label: str, progress: float = None):
    bar_html = ""
    if progress is not None:
        pct = max(0.0, min(100.0, float(progress) * 100.0))
        bar_html = f'<div class="kpi-track"><div class="kpi-fill" style="width: {pct:.1f}%;"></div></div>'
    val_style = ' style="font-size: 1.24rem; line-height: 1.4; white-space: nowrap;"' if len(value) > 10 else ""
    html_str = (
        f'<div class="kpi-card">'
        f'<div><div class="kpi-value"{val_style}>{html.escape(value)}</div>'
        f'<div class="kpi-label">{html.escape(label)}</div></div>'
        f'{bar_html}</div>'
    )
    st.markdown(html_str, unsafe_allow_html=True)


def render_editorial_table(
    title: str,
    headers: list,
    rows: list,
    badge_col_idx: int = None,
    highlight_badge_values: set = None,
    subtitle: str = None,
):
    sub_html = f'<div class="card-subtitle">{html.escape(subtitle)}</div>' if subtitle else ""
    th_html = "".join(f"<th>{html.escape(str(h))}</th>" for h in headers)
    body_rows = []
    for r in rows:
        tds = []
        for idx, val in enumerate(r):
            val_str = html.escape(str(val))
            if badge_col_idx is not None and idx == badge_col_idx:
                if highlight_badge_values is None or str(val) in highlight_badge_values:
                    tds.append(f'<td><span class="ed-pill">{val_str}</span></td>')
                else:
                    tds.append(f'<td><span class="ed-pill-outline">{val_str}</span></td>')
            else:
                tds.append(f"<td>{val_str}</td>")
        body_rows.append(f"<tr>{''.join(tds)}</tr>")

    html_str = (
        f'<div class="ed-table-card">'
        f'<div class="card-title">{html.escape(title)}</div>'
        f'{sub_html}'
        f'<table class="ed-table">'
        f'<thead><tr>{th_html}</tr></thead>'
        f'<tbody>{"".join(body_rows)}</tbody>'
        f'</table></div>'
    )
    st.markdown(html_str, unsafe_allow_html=True)


def apply_plotly_theme(fig, palette: dict, height: int = 340):
    fig.update_layout(
        height=height,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="DM Sans, sans-serif", color=palette["text"], size=12),
        title=dict(
            y=0.96,
            yanchor="top",
            font=dict(family="Playfair Display, Georgia, serif", color=palette["accent"], size=16),
        ),
        margin=dict(l=16, r=24, t=78, b=20),
        legend=dict(
            title_text="",
            bgcolor="rgba(0,0,0,0)",
            font=dict(color=palette["muted"], size=11),
            orientation="h",
            yanchor="bottom",
            y=1.01,
            xanchor="left",
            x=0.0,
        ),
        hoverlabel=dict(
            bgcolor=palette["card"],
            bordercolor=palette["border"],
            font=dict(family="DM Sans, sans-serif", color=palette["text"], size=12),
        ),
    )
    fig.update_xaxes(
        gridcolor=palette["divider"],
        zerolinecolor=palette["divider"],
        tickfont=dict(color=palette["muted"]),
        title_font=dict(color=palette["muted"]),
    )
    fig.update_yaxes(
        gridcolor=palette["divider"],
        zerolinecolor=palette["divider"],
        tickfont=dict(color=palette["muted"]),
        title_font=dict(color=palette["muted"]),
    )
    return fig


if not os.path.exists("artifacts/summary_metrics.json"):
    st.error("Artifacts not found. Execute data_mining_project.ipynb first.")
    st.stop()

summary = load_summary()
ds = summary["dataset"]
lsh_meta = summary["lsh"]
mod_meta = summary["modeling"]
is_light = st.session_state["theme"] == "light"

# Dynamic light-mode slider track fills aligned with current widget positions
slider_rules = []
if is_light:
    h_val = float(st.session_state.get("slider_helpful", st.session_state["pred_helpful"]))
    slider_rules.append(slider_track_rule("slider_helpful", 0.0, h_val / 25.0 * 100.0, p))

    j_val = float(st.session_state.get("slider_jaccard_thresh", lsh_meta["threshold"]))
    slider_rules.append(slider_track_rule("slider_jaccard_thresh", 0.0, (j_val - 0.30) / 0.60 * 100.0, p))

    d_val = float(st.session_state.get("slider_ref_depth", mod_meta["best_depth"]))
    slider_rules.append(slider_track_rule("slider_ref_depth", 0.0, (d_val - 2.0) / 28.0 * 100.0, p))

inject_theme_css(p, is_light=is_light, slider_css_extra="\n".join(slider_rules))

# ==============================================================================
# TOP HEADER & THEME TOGGLE
# ==============================================================================
hdr_left, hdr_right = st.columns([4.4, 1.1], vertical_alignment="top")
with hdr_left:
    st.markdown('<h1 class="hero-title">Online product reviews</h1>', unsafe_allow_html=True)
    st.markdown(
        '<p class="hero-subtitle">How do text patterns and review metadata predict customer sentiment, '
        'surface near-duplicate reviews, and balance overfitting across ensemble models?</p>',
        unsafe_allow_html=True,
    )
with hdr_right:
    toggle_label = "Switch to light" if st.session_state["theme"] == "dark" else "Switch to dark"
    st.button(
        toggle_label,
        key="theme_toggle_btn",
        type="secondary",
        width="stretch",
        on_click=toggle_theme,
    )

st.markdown("<div style='height: 0.75rem;'></div>", unsafe_allow_html=True)

# Top pill navigation bar
nav_items = ["Model & Predictor", "Dataset Overview", "Similar Reviews", "Overfitting & Ensembles"]
nav_cols = st.columns([1.25, 1.2, 1.15, 1.45, 1.95])
for col_obj, view_name in zip(nav_cols[:4], nav_items):
    with col_obj:
        btn_type = "primary" if st.session_state["nav_view"] == view_name else "secondary"
        st.button(
            view_name,
            key=f"nav_{view_name}",
            type=btn_type,
            width="stretch",
            on_click=set_nav_view,
            args=(view_name,),
        )

st.markdown("<div style='height: 0.9rem;'></div>", unsafe_allow_html=True)
active_view = st.session_state["nav_view"]


# ==============================================================================
# VIEW 1: MODEL & PREDICTOR
# ==============================================================================
if active_view == "Model & Predictor":
    comp_df = load_model_comparison()
    imp_df = load_feature_importances()
    best_model, tfidf, scaler = load_inference_pipeline()

    left_col, right_col = st.columns([1.05, 2.35], gap="large")

    with left_col:
        with st.container(border=True, key="card_decision_inputs"):
            st.markdown('<div class="card-title">Decision inputs</div>', unsafe_allow_html=True)
            st.markdown('<div class="slider-caption">Observed helpful votes</div>', unsafe_allow_html=True)
            hv = int(st.session_state["pred_helpful"])
            vote_unit = "vote" if hv == 1 else "votes"
            st.markdown(f'<div class="slider-readout">{hv} {vote_unit}</div>', unsafe_allow_html=True)

            if "slider_helpful" not in st.session_state:
                st.session_state["slider_helpful"] = hv
            st.slider(
                "Helpful votes",
                min_value=0,
                max_value=25,
                label_visibility="collapsed",
                key="slider_helpful",
                on_change=sync_state,
                args=("pred_helpful", "slider_helpful"),
            )

            st.markdown('<div class="section-label">Review presets</div>', unsafe_allow_html=True)
            p_row1 = st.columns(2)
            for idx, pname in enumerate(list(PRESETS.keys())[:2]):
                with p_row1[idx]:
                    ptype = "primary" if st.session_state["preset_key"] == pname else "secondary"
                    st.button(
                        pname,
                        key=f"preset_{pname}",
                        type=ptype,
                        width="stretch",
                        on_click=apply_preset,
                        args=(pname,),
                    )

            pname3 = list(PRESETS.keys())[2]
            ptype3 = "primary" if st.session_state["preset_key"] == pname3 else "secondary"
            st.button(
                pname3,
                key=f"preset_{pname3}",
                type=ptype3,
                on_click=apply_preset,
                args=(pname3,),
            )

            st.markdown('<div class="section-label">Review attributes</div>', unsafe_allow_html=True)
            if "w_pred_verified" not in st.session_state:
                st.session_state["w_pred_verified"] = bool(st.session_state["pred_verified"])
            if "w_pred_image" not in st.session_state:
                st.session_state["w_pred_image"] = bool(st.session_state["pred_image"])
            if "w_pred_title" not in st.session_state:
                st.session_state["w_pred_title"] = str(st.session_state["pred_title"])
            if "w_pred_text" not in st.session_state:
                st.session_state["w_pred_text"] = str(st.session_state["pred_text"])

            sample_verified = st.checkbox(
                "Verified purchase",
                key="w_pred_verified",
                on_change=sync_state,
                args=("pred_verified", "w_pred_verified"),
            )
            sample_image = st.checkbox(
                "Includes customer image",
                key="w_pred_image",
                on_change=sync_state,
                args=("pred_image", "w_pred_image"),
            )

            st.markdown('<div class="section-label">Review copy</div>', unsafe_allow_html=True)
            sample_title = st.text_input(
                "Review title",
                key="w_pred_title",
                on_change=sync_state,
                args=("pred_title", "w_pred_title"),
            )
            sample_text = st.text_area(
                "Review text",
                height=150,
                key="w_pred_text",
                on_change=sync_state,
                args=("pred_text", "w_pred_text"),
            )

            st.markdown('<div class="section-label">Confusion matrix model</div>', unsafe_allow_html=True)
            model_list = comp_df["Model"].tolist()
            cm_idx = model_list.index(st.session_state["cm_model_name"]) if st.session_state["cm_model_name"] in model_list else 0
            selected_cm_model = st.selectbox(
                "Confusion Matrix Model",
                model_list,
                index=cm_idx,
                label_visibility="collapsed",
            )
            st.session_state["cm_model_name"] = selected_cm_model

    X_live, live_wc, _ = build_feature_matrix(
        sample_title,
        sample_text,
        st.session_state["pred_helpful"],
        sample_verified,
        sample_image,
        mod_meta["live_defaults"],
        mod_meta["numeric_cols"],
        mod_meta["feature_names"],
        tfidf,
    )
    X_infer = scaler.transform(X_live) if mod_meta["uses_scaled_features"] else X_live
    prob_pos = float(best_model.predict_proba(X_infer)[0, 1])
    pred_badge = "Positive" if prob_pos >= 0.5 else "Negative/Neutral"

    with right_col:
        k1, k2, k3, k4 = st.columns(4)
        with k1:
            render_kpi_card(f"{prob_pos:.0%}", "Positive probability", progress=prob_pos)
        with k2:
            render_kpi_card(pred_badge, f"{live_wc} words analyzed")
        with k3:
            render_kpi_card(f"{mod_meta['best_test_f1']:.4f}", "Best test F1-score", progress=mod_meta["best_test_f1"])
        with k4:
            render_kpi_card(f"{mod_meta['best_test_accuracy']:.4f}", "Best test accuracy", progress=mod_meta["best_test_accuracy"])

        table_rows = []
        best_m = mod_meta["best_model_name"]
        for _, row in comp_df.iterrows():
            status = "Selected" if row["Model"] == best_m else "Benchmarked"
            table_rows.append([
                row["Model"],
                f"{row['Accuracy']:.4f}",
                f"{row['Precision']:.4f}",
                f"{row['Recall']:.4f}",
                f"{row['F1-Score']:.4f}",
                status,
            ])

        render_editorial_table(
            title="Classification model comparison",
            subtitle=f"Evaluated on the untouched 15% test set ({mod_meta['split_sizes']['test']:,} reviews). Live predictor uses {best_m}.",
            headers=["Model", "Accuracy", "Precision", "Recall", "F1-Score", "Status"],
            rows=table_rows,
            badge_col_idx=5,
            highlight_badge_values={"Selected"},
        )

        with st.container(border=True, key="card_charts"):
            c_left, c_right = st.columns(2)
            with c_left:
                mrow = comp_df[comp_df["Model"] == selected_cm_model].iloc[0]
                cm_vals = np.array([[int(mrow["tn"]), int(mrow["fp"])], [int(mrow["fn"]), int(mrow["tp"])]])
                cm_pct = cm_vals / cm_vals.sum(axis=1, keepdims=True)
                text_labels = [[f"{cm_vals[i, j]:,}<br>({cm_pct[i, j]:.1%})" for j in range(2)] for i in range(2)]
                fig_cm = go.Figure(
                    data=go.Heatmap(
                        z=cm_pct,
                        x=["Pred Neg/Neutral", "Pred Positive"],
                        y=["Actual Neg/Neutral", "Actual Positive"],
                        text=text_labels,
                        texttemplate="%{text}",
                        textfont=dict(size=12),
                        colorscale=p["heatmap_scale"],
                        showscale=False,
                    )
                )
                fig_cm.update_yaxes(autorange="reversed")
                fig_cm.update_layout(title=f"Confusion matrix ({selected_cm_model})")
                st.plotly_chart(
                    apply_plotly_theme(fig_cm, p, height=340),
                    width="stretch",
                    config={"displayModeBar": False},
                )

            with c_right:
                top_imp = imp_df.head(12).iloc[::-1].copy()
                top_imp["label"] = top_imp["feature"].str.replace("tfidf_", "term: ", regex=False)
                fig_imp = go.Figure(
                    go.Bar(
                        x=top_imp["rf_importance"],
                        y=top_imp["label"],
                        orientation="h",
                        marker_color=p["chart_primary"],
                    )
                )
                fig_imp.update_layout(
                    title="Top Random Forest importances",
                    xaxis_title="Gini importance",
                )
                st.plotly_chart(
                    apply_plotly_theme(fig_imp, p, height=340),
                    width="stretch",
                    config={"displayModeBar": False},
                )


# ==============================================================================
# VIEW 2: DATASET OVERVIEW
# ==============================================================================
elif active_view == "Dataset Overview":
    rating_df = pd.DataFrame(summary["rating_breakdown"])
    sent_rates_df = pd.DataFrame(summary["sentiment_rates"])

    if "ov_rating_preset" not in st.session_state:
        st.session_state["ov_rating_preset"] = "All ratings"

    left_col, right_col = st.columns([1.05, 2.35], gap="large")

    with left_col:
        with st.container(border=True, key="card_overview_filters"):
            st.markdown('<div class="card-title">Overview filters</div>', unsafe_allow_html=True)
            st.markdown('<div class="slider-caption">Deduplicated review corpus</div>', unsafe_allow_html=True)
            st.markdown(f'<div class="slider-readout">{ds["clean_rows"]:,}</div>', unsafe_allow_html=True)
            st.markdown(
                f'<div class="card-subtitle">{ds["exact_duplicates_removed"]:,} exact duplicate rows removed from {ds["raw_rows"]:,} raw records.</div>',
                unsafe_allow_html=True,
            )

            st.markdown('<div class="section-label">Sentiment focus</div>', unsafe_allow_html=True)
            for opt in ["All ratings", "Positive (4-5 stars)", "Negative/Neutral (1-3 stars)"]:
                btype = "primary" if st.session_state["ov_rating_preset"] == opt else "secondary"
                st.button(
                    opt,
                    key=f"ov_{opt}",
                    type=btype,
                    width="stretch",
                    on_click=lambda val: st.session_state.update({"ov_rating_preset": val}),
                    args=(opt,),
                )

            st.markdown('<div class="section-label">Chart layers</div>', unsafe_allow_html=True)
            show_rating_chart = st.checkbox("Show star rating vs sentiment", value=True)
            show_attr_chart = st.checkbox("Show attribute rates by sentiment", value=True)
            show_isomap_chart = st.checkbox("Show Isomap 2D manifold", value=True)

    focus = st.session_state["ov_rating_preset"]
    if focus == "Positive (4-5 stars)":
        r_filtered = rating_df[rating_df["rating"].isin([4, 5])].copy()
    elif focus == "Negative/Neutral (1-3 stars)":
        r_filtered = rating_df[rating_df["rating"].isin([1, 2, 3])].copy()
    else:
        r_filtered = rating_df.copy()

    with right_col:
        k1, k2, k3, k4 = st.columns(4)
        with k1:
            render_kpi_card(f"{ds['clean_rows'] / 1000:.1f}k", "Cleaned reviews")
        with k2:
            render_kpi_card(f"{ds['positive_rate']:.1%}", "Positive (4-5 stars)", progress=ds["positive_rate"])
        with k3:
            render_kpi_card(f"{ds['verified_rate']:.1%}", "Verified purchases", progress=ds["verified_rate"])
        with k4:
            render_kpi_card(f"{ds['sample_rows']:,}", "Stratified ML sample")

        r_rows = []
        for _, rr in r_filtered.iterrows():
            r_num = int(rr["rating"])
            r_rows.append([
                f"{r_num} {'star' if r_num == 1 else 'stars'}",
                f"{int(rr['total_reviews']):,}",
                f"{rr['share']:.1%}",
                rr["sentiment"],
            ])

        render_editorial_table(
            title="Star rating and sentiment breakdown",
            subtitle=f"Binary target maps 4-5 stars to Positive ({ds['positive_count']:,}) and 1-3 stars to Negative/Neutral ({ds['negative_count']:,}).",
            headers=["Rating", "Total reviews", "Corpus share", "Sentiment class"],
            rows=r_rows,
            badge_col_idx=3,
            highlight_badge_values={"Positive"},
        )

        if show_rating_chart or show_attr_chart:
            with st.container(border=True, key="card_overview_charts"):
                c1, c2 = st.columns(2) if (show_rating_chart and show_attr_chart) else (st.container(), None)
                if show_rating_chart:
                    with c1:
                        bar_colors = [
                            p["chart_primary"] if s == "Positive" else p["chart_secondary"]
                            for s in r_filtered["sentiment"]
                        ]
                        fig_r = go.Figure(
                            go.Bar(
                                x=[f"{int(r)} {'Star' if int(r) == 1 else 'Stars'}" for r in r_filtered["rating"]],
                                y=r_filtered["total_reviews"],
                                marker_color=bar_colors,
                                text=[f"{v:,}" for v in r_filtered["total_reviews"]],
                                textposition="outside",
                            )
                        )
                        fig_r.update_yaxes(range=[0, max(r_filtered["total_reviews"]) * 1.16])
                        fig_r.update_layout(title="Star rating distribution", yaxis_title="Reviews")
                        st.plotly_chart(apply_plotly_theme(fig_r, p, height=320), width="stretch", config={"displayModeBar": False})

                if show_attr_chart:
                    target_col = c2 if c2 is not None else c1
                    with target_col:
                        sent_labels = sent_rates_df["is_positive"].map({0: "Negative/Neutral (0)", 1: "Positive (1)"})
                        fig_attr = go.Figure()
                        fig_attr.add_trace(
                            go.Bar(
                                x=sent_labels,
                                y=sent_rates_df["verified_rate"],
                                name="Verified purchase rate",
                                marker_color=p["chart_primary"],
                            )
                        )
                        fig_attr.add_trace(
                            go.Bar(
                                x=sent_labels,
                                y=sent_rates_df["has_image_rate"],
                                name="Image attachment rate",
                                marker_color=p["chart_secondary"],
                            )
                        )
                        fig_attr.update_layout(barmode="group", title="Attribute rates by sentiment", yaxis_tickformat=".0%")
                        st.plotly_chart(apply_plotly_theme(fig_attr, p, height=320), width="stretch", config={"displayModeBar": False})

        if show_isomap_chart and os.path.exists("artifacts/isomap_2d.csv"):
            iso_df = load_isomap_2d()
            iso_meta = summary.get("isomap", {})
            if focus == "Positive (4-5 stars)":
                iso_view = iso_df[iso_df["is_positive"] == 1].copy()
            elif focus == "Negative/Neutral (1-3 stars)":
                iso_view = iso_df[iso_df["is_positive"] == 0].copy()
            else:
                iso_view = iso_df.copy()

            iso_view["Verified"] = iso_view["verified_purchase"].map({0: "Unverified", 1: "Verified"})
            with st.container(border=True, key="card_overview_isomap"):
                fig_iso = go.Figure()
                iso_traces = (
                    [
                        (1, "Positive (4-5)", dict(size=5.5, color="#28060E", opacity=0.45, symbol="circle")),
                        (0, "Negative/Neutral (1-3)", dict(size=7, color="#B84A62", opacity=0.85, symbol="diamond", line=dict(width=0.5, color="#FFF9F3"))),
                    ]
                    if is_light
                    else [
                        (1, "Positive (4-5)", dict(size=5.5, color="#F5D6B8", opacity=0.45, symbol="circle")),
                        (0, "Negative/Neutral (1-3)", dict(size=7, color="#E56B84", opacity=0.88, symbol="diamond", line=dict(width=0.6, color="#28060E"))),
                    ]
                )
                for cls_val, label_txt, marker_cfg in iso_traces:
                    sub_iso = iso_view[iso_view["is_positive"] == cls_val]
                    if sub_iso.empty:
                        continue
                    custom = np.stack([sub_iso["rating"], sub_iso["word_count"], sub_iso["Verified"]], axis=-1)
                    fig_iso.add_trace(
                        go.Scatter(
                            x=sub_iso["comp_1"],
                            y=sub_iso["comp_2"],
                            mode="markers",
                            name=label_txt,
                            marker=marker_cfg,
                            customdata=custom,
                            hovertemplate=(
                                f"<b>{label_txt}</b><br>"
                                "Component 1: %{x:.2f}<br>"
                                "Component 2: %{y:.2f}<br>"
                                "Rating: %{customdata[0]} stars<br>"
                                "Words: %{customdata[1]}<br>"
                                "Status: %{customdata[2]}<extra></extra>"
                            ),
                        )
                    )
                fig_iso.update_layout(
                    title="Isomap 2D manifold visualization (9 numerical features)",
                    xaxis_title="Component 1",
                    yaxis_title="Component 2",
                )
                st.plotly_chart(apply_plotly_theme(fig_iso, p, height=390), width="stretch", config={"displayModeBar": False})

                st.markdown(
                    f'<div class="editorial-note">Isomap is applied strictly for 2D nonlinear visualization, not classification '
                    f'(n = {iso_meta.get("n_samples", len(iso_df)):,}, k = {iso_meta.get("n_neighbors", 15)}, '
                    f'reconstruction error = {iso_meta.get("reconstruction_error", 0):.4f}). '
                    f'Heavy overlap between Positive and Negative/Neutral reviews shows why numerical metadata alone '
                    f'is insufficient and confirms why TF-IDF text features were essential for classification.</div>',
                    unsafe_allow_html=True,
                )


# ==============================================================================
# VIEW 3: SIMILAR REVIEWS (MINHASH & LSH)
# ==============================================================================
elif active_view == "Similar Reviews":
    tuning_df = load_lsh_tuning()
    groups_df = load_lsh_groups()

    left_col, right_col = st.columns([1.05, 2.35], gap="large")

    with left_col:
        with st.container(border=True, key="card_lsh_filters"):
            st.markdown('<div class="card-title">LSH explorer controls</div>', unsafe_allow_html=True)
            thresh_val = st.slider(
                "Jaccard threshold",
                0.30,
                0.90,
                float(lsh_meta["threshold"]),
                0.05,
                label_visibility="collapsed",
                key="slider_jaccard_thresh",
            )
            st.markdown('<div class="slider-caption">Reference Jaccard similarity threshold</div>', unsafe_allow_html=True)
            st.markdown(f'<div class="slider-readout">{thresh_val:.2f}</div>', unsafe_allow_html=True)

            st.markdown('<div class="section-label">Probability curves (b, r)</div>', unsafe_allow_html=True)
            show_50_2 = st.checkbox("50 bands x 2 rows", value=True)
            show_25_4 = st.checkbox("25 bands x 4 rows", value=True)
            show_20_5 = st.checkbox("20 bands x 5 rows (selected)", value=True)
            show_10_10 = st.checkbox("10 bands x 10 rows", value=True)

            st.markdown('<div class="section-label">Duplicate cluster</div>', unsafe_allow_html=True)
            group_meta = (
                groups_df.groupby("group_id", as_index=False)
                .agg(group_size=("group_size", "first"), min_j=("jaccard", "min"))
                .sort_values(["group_size", "group_id"], ascending=[False, True])
            )
            g_ids = group_meta["group_id"].tolist()
            g_labels = {
                int(r.group_id): f"Group #{int(r.group_id)} | size={int(r.group_size)} | min J={r.min_j:.2f}"
                for _, r in group_meta.iterrows()
            }
            selected_gid = st.selectbox(
                "Select cluster",
                options=g_ids,
                format_func=lambda g: g_labels[g],
                label_visibility="collapsed",
            )

    with right_col:
        k1, k2, k3, k4 = st.columns(4)
        with k1:
            render_kpi_card(f"{lsh_meta['brute_force_time_s']:.2f}s", "Brute-force time")
        with k2:
            render_kpi_card(f"{lsh_meta['lsh_total_time_s']:.2f}s", "MinHash + LSH (20x5)")
        with k3:
            render_kpi_card(f"{lsh_meta['speedup_x']:.1f}x", "Runtime speedup")
        with k4:
            recall_ratio = lsh_meta["confirmed_pairs"] / max(1, lsh_meta["true_similar_pairs"])
            render_kpi_card(
                f"{lsh_meta['duplicate_groups']}",
                f"Duplicate groups ({lsh_meta['confirmed_pairs']}/{lsh_meta['true_similar_pairs']} pairs)",
                progress=recall_ratio,
            )

        t_rows = []
        for _, tr in tuning_df.iterrows():
            r_badge = f"{tr['recall']:.3f}"
            t_rows.append([
                int(tr["bands"]),
                int(tr["rows"]),
                f"{int(tr['candidates']):,}",
                int(tr["TP"]),
                f"{int(tr['FP']):,}",
                int(tr["FN"]),
                f"{tr['precision']:.3f}",
                r_badge,
            ])

        render_editorial_table(
            title="LSH banding evaluation (T = 100)",
            subtitle=f"Evaluated over {lsh_meta['total_pairs']:,} pairs across {lsh_meta['subset_size']:,} repeat-reviewer reviews (2-word shingles).",
            headers=["Bands (b)", "Rows (r)", "Candidates", "TP", "FP", "FN", "Precision", "Recall"],
            rows=t_rows,
            badge_col_idx=7,
            highlight_badge_values={"1.000"},
        )

        with st.container(border=True, key="card_lsh_curves"):
            s_vals = np.linspace(0, 1, 200)
            curve_specs = [
                (show_50_2, 50, 2, p["chart_tertiary"]),
                (show_25_4, 25, 4, p["chart_quaternary"]),
                (show_20_5, 20, 5, p["chart_primary"]),
                (show_10_10, 10, 10, p["chart_secondary"]),
            ]
            fig_lsh = go.Figure()
            for enabled, b, r, col_hex in curve_specs:
                if not enabled:
                    continue
                probs = 1.0 - (1.0 - s_vals ** r) ** b
                fig_lsh.add_trace(
                    go.Scatter(
                        x=s_vals,
                        y=probs,
                        mode="lines",
                        name=f"b={b}, r={r}",
                        line=dict(color=col_hex, width=2.8 if b == 20 else 2.0),
                    )
                )
            fig_lsh.add_vline(
                x=thresh_val,
                line_dash="dot",
                line_color=p["accent"],
                annotation_text=f"Threshold = {thresh_val:.2f}",
                annotation_position="bottom right",
                annotation_font_color=p["accent"],
            )
            fig_lsh.update_layout(
                title="LSH candidate probability curves: 1 - (1 - s^r)^b",
                xaxis_title="True Jaccard similarity (s)",
                yaxis_title="Candidate probability",
            )
            st.plotly_chart(apply_plotly_theme(fig_lsh, p, height=340), width="stretch", config={"displayModeBar": False})

        with st.container(border=True, key="card_lsh_reviews"):
            st.markdown('<div class="card-title">BFS duplicate group inspector</div>', unsafe_allow_html=True)
            members = groups_df[groups_df["group_id"] == selected_gid].reset_index(drop=True).head(6)
            st.markdown(
                f'<div class="card-subtitle">Showing {len(members)} of {int(members["group_size"].iloc[0])} reviews in Group #{selected_gid}.</div>',
                unsafe_allow_html=True,
            )
            for row_start in range(0, len(members), 2):
                rcols = st.columns(2)
                for offset in range(2):
                    pos = row_start + offset
                    if pos >= len(members):
                        break
                    r = members.iloc[pos]
                    clean_body = re.sub(r"<br\s*/?>", "\n", str(r["text"])).strip()
                    display_body = clean_body[:480] + ("..." if len(clean_body) > 480 else "")
                    r_num = int(r["rating"])
                    with rcols[offset]:
                        card_html = (
                            f'<div class="review-card">'
                            f'<div class="review-meta">'
                            f'<span class="ed-pill">Jaccard {r["jaccard"]:.2f}</span> '
                            f'<span class="ed-pill-outline">{r_num} {"star" if r_num == 1 else "stars"}</span><br/>'
                            f'User {html.escape(str(r["user_id"]))} &middot; ASIN {html.escape(str(r["parent_asin"]))}'
                            f'</div>'
                            f'<div class="review-body">{html.escape(display_body)}</div>'
                            f'</div>'
                        )
                        st.markdown(card_html, unsafe_allow_html=True)


# ==============================================================================
# VIEW 4: OVERFITTING & ENSEMBLES
# ==============================================================================
elif active_view == "Overfitting & Ensembles":
    ov_df = load_overfitting_curve()
    bb_df = load_bagging_vs_boosting()

    if "ens_split_mode" not in st.session_state:
        st.session_state["ens_split_mode"] = "All splits"

    left_col, right_col = st.columns([1.05, 2.35], gap="large")

    with left_col:
        with st.container(border=True, key="card_overfit_controls"):
            st.markdown('<div class="card-title">Analysis controls</div>', unsafe_allow_html=True)
            ref_depth = st.slider(
                "Reference max_depth",
                min_value=2,
                max_value=30,
                value=int(mod_meta["best_depth"]),
                step=1,
                label_visibility="collapsed",
                key="slider_ref_depth",
            )
            st.markdown('<div class="slider-caption">Selected Random Forest depth</div>', unsafe_allow_html=True)
            st.markdown(f'<div class="slider-readout">Depth {ref_depth}</div>', unsafe_allow_html=True)

            st.markdown('<div class="section-label">Accuracy split focus</div>', unsafe_allow_html=True)
            for opt in ["All splits", "Train vs Validation", "Test focus"]:
                btype = "primary" if st.session_state["ens_split_mode"] == opt else "secondary"
                if st.button(opt, key=f"ens_{opt}", type=btype, width="stretch"):
                    st.session_state["ens_split_mode"] = opt
                    st.rerun()

            st.markdown('<div class="section-label">Curve annotations</div>', unsafe_allow_html=True)
            show_zones = st.checkbox("Annotate underfitting & overfitting", value=True)
            show_gap = st.checkbox("Show train-validation gap line", value=True)

    rf_row = bb_df[bb_df["model"].str.contains("Random Forest")].iloc[0]
    ada_row = bb_df[bb_df["model"].str.contains("AdaBoost")].iloc[0]

    with right_col:
        k1, k2, k3, k4 = st.columns(4)
        with k1:
            render_kpi_card(f"Depth {mod_meta['best_depth']}", "Optimal val depth")
        with k2:
            render_kpi_card(f"{mod_meta['lowest_val_error']:.4f}", "Lowest val error", progress=1.0 - mod_meta["lowest_val_error"])
        with k3:
            render_kpi_card(f"{rf_row['test_acc']:.1%}", "RF (Bagging) test acc", progress=float(rf_row["test_acc"]))
        with k4:
            render_kpi_card(f"{ada_row['test_acc']:.1%}", "AdaBoost test acc", progress=float(ada_row["test_acc"]))

        with st.container(border=True, key="card_overfit_curve"):
            fig_ov = go.Figure()
            fig_ov.add_trace(
                go.Scatter(
                    x=ov_df["max_depth"],
                    y=ov_df["train_error"],
                    mode="lines+markers",
                    name="Train error",
                    line=dict(color=p["chart_primary"], width=2.5),
                    marker=dict(size=7),
                )
            )
            fig_ov.add_trace(
                go.Scatter(
                    x=ov_df["max_depth"],
                    y=ov_df["val_error"],
                    mode="lines+markers",
                    name="Validation error",
                    line=dict(color=p["chart_secondary"], width=2.5),
                    marker=dict(size=7),
                )
            )
            if show_gap:
                fig_ov.add_trace(
                    go.Scatter(
                        x=ov_df["max_depth"],
                        y=ov_df["val_error"] - ov_df["train_error"],
                        mode="lines+markers",
                        name="Generalization gap (Val - Train)",
                        line=dict(color=p["chart_tertiary"], width=1.8, dash="dash"),
                        marker=dict(size=5),
                    )
                )

            fig_ov.add_vline(
                x=ref_depth,
                line_dash="dot",
                line_color=p["accent"],
                annotation_text=f"Selected depth = {ref_depth}",
                annotation_font_color=p["accent"],
            )
            if show_zones:
                fig_ov.add_annotation(
                    x=5.0,
                    y=float(ov_df["val_error"].max()) + 0.032,
                    text="High bias / Underfitting",
                    showarrow=False,
                    font=dict(color=p["muted"], size=11),
                )
                fig_ov.add_annotation(
                    x=24.5,
                    y=max(0.02, float(ov_df["train_error"].min()) - 0.035),
                    text="Widening train-val gap",
                    showarrow=False,
                    font=dict(color=p["muted"], size=11),
                )

            fig_ov.update_yaxes(range=[0.01, float(ov_df["val_error"].max()) + 0.065])
            fig_ov.update_layout(
                title="Random Forest: Train vs Validation error across max_depth",
                xaxis_title="max_depth",
                yaxis_title="Error rate (1 - accuracy)",
            )
            st.plotly_chart(apply_plotly_theme(fig_ov, p, height=360), width="stretch", config={"displayModeBar": False})

        with st.container(border=True, key="card_bag_boost"):
            mode = st.session_state["ens_split_mode"]
            fig_bb = go.Figure()
            if mode in {"All splits", "Train vs Validation"}:
                fig_bb.add_trace(
                    go.Bar(x=bb_df["model"], y=bb_df["train_acc"], name="Train", marker_color=p["chart_tertiary"])
                )
                fig_bb.add_trace(
                    go.Bar(x=bb_df["model"], y=bb_df["val_acc"], name="Validation", marker_color=p["chart_secondary"])
                )
            if mode in {"All splits", "Test focus"}:
                fig_bb.add_trace(
                    go.Bar(x=bb_df["model"], y=bb_df["test_acc"], name="Test", marker_color=p["chart_primary"])
                )

            fig_bb.update_layout(
                barmode="group",
                title="Bagging (Random Forest) vs Boosting (AdaBoost)",
                yaxis_title="Accuracy",
            )
            fig_bb.update_yaxes(range=[0.5, 1.0])
            st.plotly_chart(apply_plotly_theme(fig_bb, p, height=310), width="stretch", config={"displayModeBar": False})

        bb_rows = []
        for _, br in bb_df.iterrows():
            gap = float(br["train_acc"]) - float(br["test_acc"])
            winner = "Higher test acc" if float(br["test_acc"]) == float(bb_df["test_acc"].max()) else "Lower variance gap"
            bb_rows.append([
                br["model"],
                f"{br['train_acc']:.4f}",
                f"{br['val_acc']:.4f}",
                f"{br['test_acc']:.4f}",
                f"{gap:+.4f}",
                winner,
            ])

        render_editorial_table(
            title="Bagging vs Boosting summary",
            headers=["Ensemble", "Train acc", "Val acc", "Test acc", "Train-Test gap", "Takeaway"],
            rows=bb_rows,
            badge_col_idx=5,
            highlight_badge_values={"Higher test acc"},
        )

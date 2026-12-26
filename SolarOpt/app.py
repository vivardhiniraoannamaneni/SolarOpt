"""
app.py
------
SolarOpt Dashboard – Smart Solar Energy Optimization System
A clean, colourful, interactive Streamlit dashboard for solar energy
estimation, panel optimization, polynomial modelling, and Linear Algebra.

Run using:
    streamlit run app.py
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

from calculations import (
    analyze_quadratic_polynomial,
    calculate_cost_and_savings,
    calculate_solar_energy,
    fit_quadratic_least_squares,
    format_hour,
    format_inr,
    optimize_solar_panels,
    transform_polynomial_roots,
    validate_and_clean_csv,
    validate_inputs,
)

# ---------------------------------------------------------------------------
# Page Configuration & Defaults
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="SolarOpt Dashboard",
    page_icon="☀️",
    layout="wide",
    initial_sidebar_state="expanded",
)

DEFAULTS = {
    "num_panels": 10,
    "panel_wattage": 500,
    "peak_sun_hours": 5.0,
    "performance_ratio": 0.80,
    "daily_consumption": 25.0,
    "electricity_tariff": 8.0,
    "installation_cost": 250000,
    "rooftop_area": 50.0,
    "area_per_panel": 2.5,
    "poly_a": -0.10,
    "poly_b": 2.40,
    "poly_c": -9.90,
}

# Custom colour palette (Black Cherry & Cream Vanilla)
BLACK_CHERRY = "#5D0703"
CREAM_VANILLA = "#EEDCC8"


def initialize_session_state() -> None:
    """Initialize all parameter keys once with default values."""
    for key, value in DEFAULTS.items():
        if key not in st.session_state:
            st.session_state[key] = value


def reset_to_defaults() -> None:
    """Reset every sidebar and polynomial parameter back to defaults."""
    for key, value in DEFAULTS.items():
        st.session_state[key] = value


def format_number(value: float, unit: str = "") -> str:
    """Format clean integers without trailing .0, otherwise up to 2 decimals."""
    if abs(value - round(value)) < 1e-6:
        num_str = f"{int(round(value)):,}"
    else:
        num_str = f"{value:,.2f}".rstrip("0").rstrip(".")
    return f"{num_str} {unit}".strip()


def format_latex_polynomial(
    coeffs: np.ndarray | list[float],
    var: str = "t",
    decimals: int = 3,
) -> str:
    """Format polynomial coefficients (highest degree first) as valid LaTeX."""
    arr = np.asarray(coeffs, dtype=float)
    degree = len(arr) - 1
    terms = []

    for idx, coef in enumerate(arr):
        power = degree - idx
        if abs(coef) < 1e-10:
            continue

        coef_str = f"{abs(coef):.{decimals}f}".rstrip("0").rstrip(".")
        if coef_str == "":
            coef_str = "0"

        if power == 0:
            term = coef_str
        elif power == 1:
            term = f"{var}" if coef_str == "1" else f"{coef_str}{var}"
        else:
            term = f"{var}^{{{power}}}" if coef_str == "1" else f"{coef_str}{var}^{{{power}}}"

        if not terms:
            terms.append(f"-{term}" if coef < 0 else term)
        else:
            terms.append(f" - {term}" if coef < 0 else f" + {term}")

    return "".join(terms) if terms else "0"


def apply_custom_css() -> None:
    """Inject editorial Didone serif typography, Black Cherry & Cream Vanilla palette, and smooth hover transitions."""
    font_import = "@import url('https://fonts.googleapis.com/css2?family=Bodoni+Moda:opsz,wght@6..96,400;6..96,600;6..96,700&display=swap');"
    serif_stack = '"Bodoni Moda", "Didot", "Bodoni MT", "Georgia", "Times New Roman", serif'
    css = f"""<style>
{font_import}
:root {{ color-scheme: light; --solar-serif: {serif_stack}; }}
.stApp, [data-testid="stAppViewContainer"], [data-testid="stMain"] {{ background-color: {CREAM_VANILLA} !important; color: {BLACK_CHERRY} !important; font-family: {serif_stack} !important; }}
[data-testid="stAppViewContainer"] h1, [data-testid="stAppViewContainer"] h2, [data-testid="stAppViewContainer"] h3, [data-testid="stAppViewContainer"] h4, [data-testid="stAppViewContainer"] p, [data-testid="stAppViewContainer"] label, [data-testid="stAppViewContainer"] button, [data-testid="stAppViewContainer"] input {{ font-family: {serif_stack}; }}
header[data-testid="stHeader"] {{ background-color: {CREAM_VANILLA} !important; border-bottom: 1px solid rgba(93, 7, 3, 0.2); }}
header[data-testid="stHeader"] button, header[data-testid="stHeader"] span, header[data-testid="stHeader"] svg {{ color: {BLACK_CHERRY} !important; fill: {BLACK_CHERRY} !important; transition: all 0.25s ease !important; }}
header[data-testid="stHeader"] button:hover {{ background-color: rgba(93, 7, 3, 0.08) !important; border-radius: 8px !important; }}
section[data-testid="stSidebar"] {{ background-color: {BLACK_CHERRY} !important; border-right: 1px solid rgba(238, 220, 200, 0.22); }}
section[data-testid="stSidebar"] h1, section[data-testid="stSidebar"] h2, section[data-testid="stSidebar"] h3, section[data-testid="stSidebar"] h4, section[data-testid="stSidebar"] p, section[data-testid="stSidebar"] span, section[data-testid="stSidebar"] label, section[data-testid="stSidebar"] [data-testid="stWidgetLabel"] p {{ color: {CREAM_VANILLA} !important; }}
section[data-testid="stSidebar"] [data-testid="stCaptionContainer"] p {{ color: {CREAM_VANILLA} !important; opacity: 0.85; font-size: 0.86rem !important; }}
section[data-testid="stSidebar"] [data-testid="stSliderTickBarMin"], section[data-testid="stSidebar"] [data-testid="stSliderTickBarMax"], section[data-testid="stSidebar"] [data-testid="stTickBarMin"], section[data-testid="stSidebar"] [data-testid="stTickBarMax"], section[data-testid="stSidebar"] [data-testid="stSlider"] small {{ color: {CREAM_VANILLA} !important; }}
section[data-testid="stSidebar"] [data-testid="stSlider"] [role="slider"] {{ background-color: {CREAM_VANILLA} !important; border-color: {CREAM_VANILLA} !important; transition: transform 0.22s ease, box-shadow 0.22s ease !important; }}
section[data-testid="stSidebar"] [data-testid="stSlider"] [role="slider"]:hover {{ transform: scale(1.22); box-shadow: 0 0 0 5px rgba(238, 220, 200, 0.28) !important; }}
section[data-testid="stSidebar"] [data-testid="stSlider"] [data-baseweb="slider"] > div > div:first-child {{ background-color: rgba(238, 220, 200, 0.35) !important; }}
section[data-testid="stSidebar"] [data-testid="stSlider"] [data-testid="stThumbValue"] {{ color: {CREAM_VANILLA} !important; font-weight: 700 !important; }}
section[data-testid="stSidebar"] [data-testid="stNumberInputContainer"], section[data-testid="stSidebar"] [data-testid="stNumberInput"] > div > div {{ background-color: {CREAM_VANILLA} !important; border: 1px solid rgba(238, 220, 200, 0.6) !important; border-radius: 8px !important; transition: box-shadow 0.25s ease, border-color 0.25s ease !important; }}
section[data-testid="stSidebar"] [data-testid="stNumberInput"] input {{ color: {BLACK_CHERRY} !important; background-color: {CREAM_VANILLA} !important; -webkit-text-fill-color: {BLACK_CHERRY} !important; font-family: {serif_stack} !important; }}
section[data-testid="stSidebar"] [data-testid="stNumberInput"] button {{ background-color: rgba(93, 7, 3, 0.12) !important; color: {BLACK_CHERRY} !important; border-color: rgba(93, 7, 3, 0.25) !important; transition: background-color 0.25s ease, transform 0.2s ease !important; }}
section[data-testid="stSidebar"] [data-testid="stNumberInput"] button:hover {{ background-color: {BLACK_CHERRY} !important; }}
section[data-testid="stSidebar"] [data-testid="stNumberInput"] button:hover svg {{ fill: {CREAM_VANILLA} !important; }}
section[data-testid="stSidebar"] [data-testid="stNumberInput"] button svg {{ fill: {BLACK_CHERRY} !important; transition: fill 0.25s ease !important; }}
section[data-testid="stSidebar"] [data-testid="stButton"] button {{ background-color: {CREAM_VANILLA} !important; color: {BLACK_CHERRY} !important; border: 1px solid {CREAM_VANILLA} !important; font-weight: 700 !important; letter-spacing: 0.04em !important; border-radius: 10px !important; padding: 0.55rem 1rem !important; box-shadow: 0 2px 6px rgba(0, 0, 0, 0.16) !important; transition: transform 0.28s cubic-bezier(0.22, 1, 0.36, 1), background-color 0.28s ease, color 0.28s ease, box-shadow 0.28s ease, border-color 0.28s ease !important; }}
section[data-testid="stSidebar"] [data-testid="stButton"] button p {{ color: {BLACK_CHERRY} !important; font-family: {serif_stack} !important; transition: color 0.28s ease !important; }}
section[data-testid="stSidebar"] [data-testid="stButton"] button:hover {{ background-color: {BLACK_CHERRY} !important; color: {CREAM_VANILLA} !important; border-color: {CREAM_VANILLA} !important; transform: translateY(-2px) !important; box-shadow: 0 8px 18px rgba(0, 0, 0, 0.28) !important; }}
section[data-testid="stSidebar"] [data-testid="stButton"] button:hover p {{ color: {CREAM_VANILLA} !important; }}
section[data-testid="stSidebar"] [data-testid="stButton"] button:active {{ transform: translateY(0px) !important; box-shadow: 0 2px 6px rgba(0, 0, 0, 0.18) !important; }}
section[data-testid="stSidebar"] hr {{ border-color: rgba(238, 220, 200, 0.28) !important; }}
[data-testid="stMain"] [data-testid="stButton"] button {{ background-color: {BLACK_CHERRY} !important; color: {CREAM_VANILLA} !important; border: 1px solid {BLACK_CHERRY} !important; border-radius: 10px !important; letter-spacing: 0.04em !important; transition: transform 0.28s cubic-bezier(0.22, 1, 0.36, 1), background-color 0.28s ease, color 0.28s ease, box-shadow 0.28s ease !important; }}
[data-testid="stMain"] [data-testid="stButton"] button p {{ color: {CREAM_VANILLA} !important; transition: color 0.28s ease !important; }}
[data-testid="stMain"] [data-testid="stButton"] button:hover {{ background-color: transparent !important; color: {BLACK_CHERRY} !important; transform: translateY(-2px) !important; box-shadow: 0 6px 14px rgba(93, 7, 3, 0.18) !important; }}
[data-testid="stMain"] [data-testid="stButton"] button:hover p {{ color: {BLACK_CHERRY} !important; }}
[data-testid="stMain"] [data-testid="stButton"] button:active {{ transform: translateY(0px) !important; }}
[data-testid="stMain"] h1, [data-testid="stMain"] h2, [data-testid="stMain"] h3, [data-testid="stMain"] h4, [data-testid="stMain"] p, [data-testid="stMain"] li, [data-testid="stMain"] label, [data-testid="stMain"] [data-testid="stWidgetLabel"] p {{ color: {BLACK_CHERRY} !important; }}
[data-testid="stMain"] [data-testid="stCaptionContainer"] p {{ color: {BLACK_CHERRY} !important; opacity: 0.78; font-size: 0.86rem !important; }}
[data-testid="stMain"] [data-testid="stSliderTickBarMin"], [data-testid="stMain"] [data-testid="stSliderTickBarMax"], [data-testid="stMain"] [data-testid="stTickBarMin"], [data-testid="stMain"] [data-testid="stTickBarMax"], [data-testid="stMain"] [data-testid="stSlider"] small {{ color: {BLACK_CHERRY} !important; }}
[data-testid="stMain"] [data-testid="stSlider"] [role="slider"] {{ background-color: {BLACK_CHERRY} !important; border-color: {BLACK_CHERRY} !important; transition: transform 0.22s ease, box-shadow 0.22s ease !important; }}
[data-testid="stMain"] [data-testid="stSlider"] [role="slider"]:hover {{ transform: scale(1.22); box-shadow: 0 0 0 5px rgba(93, 7, 3, 0.18) !important; }}
[data-testid="stMain"] [data-testid="stSlider"] [data-baseweb="slider"] > div > div:first-child {{ background-color: rgba(93, 7, 3, 0.28) !important; }}
[data-testid="stMain"] [data-testid="stSlider"] [data-testid="stThumbValue"] {{ color: {BLACK_CHERRY} !important; font-weight: 700 !important; }}
div[data-testid="stProgress"] > div > div > div > div {{ background-color: {BLACK_CHERRY} !important; transition: width 0.35s ease !important; }}
div[data-testid="stProgress"] > div > div > div {{ background-color: rgba(93, 7, 3, 0.2) !important; }}
[data-testid="stMetric"] {{ background: rgba(255, 255, 255, 0.38); border: 1px solid rgba(93, 7, 3, 0.22); border-radius: 10px; padding: 0.65rem 0.8rem; transition: transform 0.26s cubic-bezier(0.22, 1, 0.36, 1), box-shadow 0.26s ease, background-color 0.26s ease !important; }}
[data-testid="stMetric"]:hover {{ transform: translateY(-2px); background: rgba(255, 255, 255, 0.56); box-shadow: 0 6px 14px rgba(93, 7, 3, 0.1); }}
[data-testid="stMetricLabel"], [data-testid="stMetricLabel"] p, [data-testid="stMetricLabel"] div {{ color: {BLACK_CHERRY} !important; opacity: 0.8; font-weight: 700 !important; letter-spacing: 0.02em; }}
[data-testid="stMetricValue"], [data-testid="stMetricValue"] div {{ color: {BLACK_CHERRY} !important; font-size: 1.32rem !important; font-weight: 700 !important; }}
div[data-baseweb="select"] > div {{ background-color: {CREAM_VANILLA} !important; color: {BLACK_CHERRY} !important; border: 1px solid rgba(93, 7, 3, 0.38) !important; transition: border-color 0.25s ease, box-shadow 0.25s ease !important; }}
div[data-baseweb="select"] > div:hover {{ border-color: {BLACK_CHERRY} !important; box-shadow: 0 3px 10px rgba(93, 7, 3, 0.12) !important; }}
div[data-baseweb="select"] span, div[data-baseweb="select"] svg {{ color: {BLACK_CHERRY} !important; fill: {BLACK_CHERRY} !important; }}
[data-testid="stFileUploader"] section {{ background-color: rgba(255, 255, 255, 0.32) !important; border: 1px dashed rgba(93, 7, 3, 0.4) !important; color: {BLACK_CHERRY} !important; transition: background-color 0.25s ease, border-color 0.25s ease !important; }}
[data-testid="stFileUploader"] section:hover {{ background-color: rgba(255, 255, 255, 0.55) !important; border-color: {BLACK_CHERRY} !important; }}
[data-testid="stFileUploader"] small, [data-testid="stFileUploader"] span {{ color: {BLACK_CHERRY} !important; }}
code {{ background-color: rgba(93, 7, 3, 0.1) !important; color: {BLACK_CHERRY} !important; padding: 0.1rem 0.35rem !important; border-radius: 4px !important; }}
[data-testid="stAlert"] {{ border-radius: 10px !important; background-color: rgba(255, 255, 255, 0.45) !important; border: 1px solid rgba(93, 7, 3, 0.28) !important; }}
[data-testid="stAlert"] p, [data-testid="stAlert"] strong {{ color: {BLACK_CHERRY} !important; }}
[data-testid="stCodeBlock"] pre, [data-testid="stCodeBlock"] code {{ background-color: rgba(255, 255, 255, 0.42) !important; color: {BLACK_CHERRY} !important; border: 1px solid rgba(93, 7, 3, 0.22) !important; }}
.block-container {{ padding: 4.8rem 3.2rem 4rem 3.2rem !important; max-width: 1400px !important; }}
.solar-header {{ display: flex; align-items: center; gap: 1.2rem; padding: 1.55rem 2rem; margin: 0 0 2.1rem 0; background: {BLACK_CHERRY}; border: 1px solid {BLACK_CHERRY}; border-radius: 16px; box-shadow: 0 4px 16px rgba(93, 7, 3, 0.16); transition: transform 0.28s cubic-bezier(0.22, 1, 0.36, 1), box-shadow 0.28s ease; }}
.solar-header:hover {{ box-shadow: 0 10px 26px rgba(93, 7, 3, 0.22); }}
.solar-icon-box {{ width: 54px; height: 54px; border-radius: 13px; background: {CREAM_VANILLA}; display: flex; align-items: center; justify-content: center; flex-shrink: 0; transition: transform 0.28s ease; }}
.solar-header:hover .solar-icon-box {{ transform: rotate(12deg) scale(1.04); }}
.solar-title {{ margin: 0; font-family: {serif_stack}; font-size: 2.05rem; font-weight: 700; letter-spacing: 0.05em; color: {CREAM_VANILLA}; line-height: 1.15; }}
.solar-subtitle {{ margin: 0.3rem 0 0 0; font-family: {serif_stack}; font-size: 0.96rem; letter-spacing: 0.04em; color: {CREAM_VANILLA}; opacity: 0.88; font-weight: 400; }}
.section-label {{ font-family: {serif_stack}; font-size: 1.3rem; font-weight: 700; letter-spacing: 0.03em; color: {BLACK_CHERRY}; margin: 2.3rem 0 1.05rem 0; display: flex; align-items: center; gap: 0.6rem; }}
.section-dot {{ display: inline-block; width: 10px; height: 10px; border-radius: 50%; }}
.kpi-card {{ background: rgba(255, 255, 255, 0.48); border: 1px solid rgba(93, 7, 3, 0.2); border-radius: 16px; padding: 1.35rem 1.4rem; min-height: 158px; display: flex; flex-direction: column; justify-content: space-between; box-shadow: 0 3px 10px rgba(93, 7, 3, 0.06); transition: transform 0.28s cubic-bezier(0.22, 1, 0.36, 1), box-shadow 0.28s ease, background-color 0.28s ease; }}
.kpi-card:hover {{ transform: translateY(-3px); background: rgba(255, 255, 255, 0.68); box-shadow: 0 12px 24px rgba(93, 7, 3, 0.14); }}
.kpi-solid {{ background: {BLACK_CHERRY}; border-color: {BLACK_CHERRY}; }}
.kpi-solid:hover {{ background: #4A0502; box-shadow: 0 12px 24px rgba(93, 7, 3, 0.28); }}
.kpi-solid .kpi-label, .kpi-solid .kpi-value, .kpi-solid .kpi-sub {{ color: {CREAM_VANILLA} !important; }}
.kpi-cherry {{ border-top: 4px solid {BLACK_CHERRY}; }}
.kpi-soft {{ border-top: 4px solid rgba(93, 7, 3, 0.55); }}
.kpi-label {{ font-family: {serif_stack}; font-size: 0.76rem; font-weight: 700; text-transform: uppercase; letter-spacing: 0.08em; color: {BLACK_CHERRY}; opacity: 0.78; line-height: 1.35; }}
.kpi-value {{ font-family: {serif_stack}; font-size: 1.72rem; font-weight: 700; color: {BLACK_CHERRY}; line-height: 1.2; margin: 0.55rem 0 0.35rem 0; }}
.kpi-sub {{ font-family: {serif_stack}; font-size: 0.84rem; color: {BLACK_CHERRY}; opacity: 0.78; line-height: 1.3; }}
.info-panel {{ background: rgba(255, 255, 255, 0.42); border: 1px solid rgba(93, 7, 3, 0.18); border-radius: 14px; padding: 1.35rem 1.55rem; margin: 0.6rem 0 1.1rem 0; box-shadow: 0 2px 8px rgba(93, 7, 3, 0.05); }}
.info-grid {{ display: grid; grid-template-columns: 1fr 1fr; gap: 0.85rem 1.2rem; }}
.info-stat-label {{ font-size: 0.74rem; text-transform: uppercase; letter-spacing: 0.07em; color: {BLACK_CHERRY}; opacity: 0.72; font-weight: 700; }}
.info-stat-val {{ font-size: 1.12rem; font-weight: 700; color: {BLACK_CHERRY}; margin-top: 0.15rem; }}
.info-caption {{ font-size: 0.84rem; color: {BLACK_CHERRY}; opacity: 0.74; margin-top: 0.85rem; line-height: 1.45; }}
[data-testid="stAlert"] {{ border-radius: 12px !important; background-color: rgba(255, 255, 255, 0.48) !important; border: 1px solid rgba(93, 7, 3, 0.25) !important; padding: 1.05rem 1.35rem !important; margin: 1.45rem 0 1.65rem 0 !important; }}
[data-testid="stMetric"] {{ background: rgba(255, 255, 255, 0.44); border: 1px solid rgba(93, 7, 3, 0.2); border-radius: 12px; padding: 1.05rem 1.15rem; margin: 0.5rem 0 1rem 0; transition: transform 0.26s cubic-bezier(0.22, 1, 0.36, 1), box-shadow 0.26s ease, background-color 0.26s ease !important; }}
[data-testid="stMetricValue"], [data-testid="stMetricValue"] div {{ color: {BLACK_CHERRY} !important; font-size: 1.45rem !important; font-weight: 700 !important; }}
section[data-testid="stSidebar"] > div:first-child {{ padding-top: 1.6rem !important; padding-left: 1.35rem !important; padding-right: 1.35rem !important; }}
section[data-testid="stSidebar"] [data-testid="stSlider"] {{ margin-bottom: 0.9rem !important; }}
section[data-testid="stSidebar"] [data-testid="stNumberInput"] {{ margin-bottom: 0.75rem !important; }}
section[data-testid="stSidebar"] [data-testid="stSlider"] [role="slider"] {{ width: 15px !important; height: 15px !important; background-color: {CREAM_VANILLA} !important; border: 2px solid {CREAM_VANILLA} !important; box-shadow: 0 1px 4px rgba(0, 0, 0, 0.28) !important; }}
div[data-testid="stExpander"] {{ background: rgba(255, 255, 255, 0.4) !important; border: 1px solid rgba(93, 7, 3, 0.22) !important; border-radius: 14px; margin-top: 1rem; margin-bottom: 0.6rem; box-shadow: 0 2px 6px rgba(93, 7, 3, 0.05); transition: box-shadow 0.25s ease, background-color 0.25s ease !important; }}
div[data-testid="stExpander"] summary {{ padding: 0.45rem 0.6rem !important; transition: background-color 0.25s ease !important; border-radius: 14px; }}
div[data-testid="stExpander"] summary:hover {{ background-color: rgba(93, 7, 3, 0.06) !important; }}
div[data-testid="stExpander"] summary, div[data-testid="stExpander"] summary p, div[data-testid="stExpander"] summary svg {{ font-family: {serif_stack} !important; font-weight: 700; letter-spacing: 0.02em; color: {BLACK_CHERRY} !important; fill: {BLACK_CHERRY} !important; }}
div[data-testid="stExpander"] [data-testid="stExpanderDetails"] {{ background: transparent !important; color: {BLACK_CHERRY} !important; padding: 1.2rem 1.4rem 1.4rem 1.4rem !important; }}
.katex {{ color: {BLACK_CHERRY} !important; }}
</style>"""
    st.markdown(css, unsafe_allow_html=True)


def render_header() -> None:
    """Render a compact Black Cherry header with a Cream Vanilla solar icon badge."""
    html = (
        '<div class="solar-header">'
        '<div class="solar-icon-box">'
        '<svg width="24" height="24" viewBox="0 0 24 24" fill="none" xmlns="http://www.w3.org/2000/svg" aria-label="Sun icon">'
        f'<circle cx="12" cy="12" r="4.5" fill="{BLACK_CHERRY}"/>'
        f'<path d="M12 2.2V4.5M12 19.5V21.8M5.07 5.07L6.7 6.7M17.3 17.3L18.93 18.93M2.2 12H4.5M19.5 12H21.8M5.07 18.93L6.7 17.3M17.3 6.7L18.93 5.07" stroke="{BLACK_CHERRY}" stroke-width="1.8" stroke-linecap="round"/>'
        '</svg>'
        '</div>'
        '<div>'
        '<div class="solar-title">SolarOpt Dashboard</div>'
        '<div class="solar-subtitle">Smart Solar Energy Optimization System · Linear Algebra Project</div>'
        '</div>'
        '</div>'
    )
    st.markdown(html, unsafe_allow_html=True)


def render_section_label(title: str, color: str = BLACK_CHERRY) -> None:
    """Render a compact section title with a small Black Cherry dot."""
    html = (
        f'<div class="section-label">'
        f'<span class="section-dot" style="background:{color};"></span>'
        f'<span>{title}</span>'
        f'</div>'
    )
    st.markdown(html, unsafe_allow_html=True)


def render_kpi_card(
    label: str,
    value: str,
    subtitle: str = "",
    tone: str = "cherry",
) -> None:
    """Render a rounded metric card using Black Cherry & Cream Vanilla."""
    sub_html = f'<div class="kpi-sub">{subtitle}</div>' if subtitle else ""
    html = (
        f'<div class="kpi-card kpi-{tone}">'
        f'<div class="kpi-label">{label}</div>'
        f'<div class="kpi-value">{value}</div>'
        f'{sub_html}'
        f'</div>'
    )
    st.markdown(html, unsafe_allow_html=True)


def render_sidebar() -> dict:
    """Sidebar with sliders and number inputs that update everything instantly."""
    with st.sidebar:
        st.markdown("### System Parameters")
        st.caption("Changes update all results and graphs instantly.")

        num_panels = st.slider(
            "Number of solar panels",
            min_value=1,
            max_value=60,
            step=1,
            key="num_panels",
        )
        panel_wattage = st.slider(
            "Individual panel wattage (W)",
            min_value=100,
            max_value=1000,
            step=25,
            key="panel_wattage",
        )
        peak_sun_hours = st.slider(
            "Peak sun hours per day",
            min_value=1.0,
            max_value=12.0,
            step=0.25,
            key="peak_sun_hours",
        )
        performance_ratio = st.slider(
            "Performance ratio",
            min_value=0.40,
            max_value=1.00,
            step=0.01,
            key="performance_ratio",
        )

        st.markdown("### Usage & Rooftop")
        daily_consumption = st.number_input(
            "Daily electricity consumption (kWh)",
            min_value=0.0,
            max_value=100000.0,
            step=1.0,
            format="%.2f",
            key="daily_consumption",
        )
        electricity_tariff = st.number_input(
            "Electricity tariff (₹/kWh)",
            min_value=0.0,
            max_value=200.0,
            step=0.5,
            format="%.2f",
            key="electricity_tariff",
        )
        installation_cost = st.number_input(
            "Installation cost (₹)",
            min_value=0,
            max_value=100000000,
            step=5000,
            key="installation_cost",
        )
        rooftop_area = st.number_input(
            "Available rooftop area (m²)",
            min_value=0.0,
            max_value=10000.0,
            step=1.0,
            format="%.2f",
            key="rooftop_area",
        )
        area_per_panel = st.number_input(
            "Area required per panel (m²)",
            min_value=0.0,
            max_value=50.0,
            step=0.1,
            format="%.2f",
            key="area_per_panel",
        )

        st.markdown("---")
        st.button("Reset to Defaults", on_click=reset_to_defaults, width="stretch")

    return {
        "num_panels": int(num_panels),
        "panel_wattage": float(panel_wattage),
        "peak_sun_hours": float(peak_sun_hours),
        "performance_ratio": float(performance_ratio),
        "daily_consumption": float(daily_consumption),
        "electricity_tariff": float(electricity_tariff),
        "installation_cost": float(installation_cost),
        "rooftop_area": float(rooftop_area),
        "area_per_panel": float(area_per_panel),
    }


def _clean_axes(ax: plt.Axes) -> None:
    """Apply clean, borderless chart styling in Black Cherry, Cream Vanilla, and serif fonts."""
    plt.rcParams["font.family"] = "serif"
    ax.set_facecolor(CREAM_VANILLA)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_visible(False)
    ax.spines["bottom"].set_color((93 / 255, 7 / 255, 3 / 255, 0.35))
    ax.tick_params(axis="both", colors=BLACK_CHERRY, labelsize=9)
    ax.tick_params(axis="y", length=0)
    ax.grid(axis="y", linestyle="--", linewidth=0.8, alpha=0.22, color=BLACK_CHERRY, zorder=0)


def make_solar_curve_figure(poly_result: dict) -> plt.Figure:
    """Hourly solar power generation curve in Black Cherry & Cream Vanilla."""
    fig, ax = plt.subplots(figsize=(9.2, 3.6), dpi=150)
    fig.patch.set_facecolor(CREAM_VANILLA)
    _clean_axes(ax)

    t_curve = poly_result["t_curve"]
    p_curve = poly_result["p_curve"]
    peak_t = poly_result["peak_time"]
    peak_p = poly_result["peak_power_kw"]

    ax.plot(t_curve, p_curve, color=BLACK_CHERRY, linewidth=2.8, label="Power P(t)", zorder=3)
    ax.fill_between(t_curve, p_curve, color=BLACK_CHERRY, alpha=0.14, zorder=2)

    # Peak point
    if poly_result["daylight_start"] <= peak_t <= poly_result["daylight_end"]:
        ax.scatter([peak_t], [peak_p], color=BLACK_CHERRY, edgecolor=CREAM_VANILLA, linewidth=1.8, s=82, zorder=5)
        ax.annotate(
            f"Peak: {peak_p:.2f} kW\n({format_hour(peak_t)})",
            xy=(peak_t, peak_p),
            xytext=(0, 12),
            textcoords="offset points",
            ha="center",
            fontsize=8.5,
            fontweight="bold",
            color=BLACK_CHERRY,
        )

    # Zero-power roots inside [0, 24]
    visible_roots = [r for r in poly_result["real_roots"] if 0.0 <= r <= 24.0]
    if visible_roots:
        ax.scatter(
            visible_roots,
            [0.0] * len(visible_roots),
            color=BLACK_CHERRY,
            alpha=0.72,
            edgecolor=CREAM_VANILLA,
            linewidth=1.6,
            s=70,
            zorder=5,
            label="Roots (P = 0)",
        )
        for idx, r in enumerate(visible_roots):
            x_offset = 22 if idx == 0 else -22
            ax.annotate(
                f"{format_hour(r)}\n({r:.2f} h)",
                xy=(r, 0.0),
                xytext=(x_offset, 12),
                textcoords="offset points",
                ha="center",
                fontsize=8,
                fontweight="bold",
                color=BLACK_CHERRY,
            )

    ax.set_title("Hourly Solar Generation Curve", fontsize=11.5, fontweight="bold", color=BLACK_CHERRY, pad=10, loc="left")
    ax.set_xlabel("Time of Day (hours)", fontsize=9.5, color=BLACK_CHERRY, labelpad=6)
    ax.set_ylabel("Power (kW)", fontsize=9.5, color=BLACK_CHERRY)
    ax.set_xlim(max(0.0, float(t_curve.min()) - 0.8), min(24.0, float(t_curve.max()) + 0.8))
    ax.set_ylim(0, max(float(p_curve.max()) * 1.32, 1.0))
    ax.legend(frameon=False, fontsize=8.5, loc="upper right", labelcolor=BLACK_CHERRY)
    fig.tight_layout()
    return fig


def make_demand_vs_generation_figure(daily_demand: float, daily_generation: float) -> plt.Figure:
    """Energy demand vs generation bar chart in Black Cherry tonal pair."""
    fig, ax = plt.subplots(figsize=(5.6, 3.5), dpi=150)
    fig.patch.set_facecolor(CREAM_VANILLA)
    _clean_axes(ax)

    labels = ["Daily Demand", "Daily Generation"]
    values = [daily_demand, daily_generation]
    colors = [(93 / 255, 7 / 255, 3 / 255, 0.45), BLACK_CHERRY]

    bars = ax.bar(labels, values, color=colors, width=0.5, zorder=3)
    max_val = max(values) if values else 1.0
    ax.set_ylim(0, max(max_val * 1.28, 1.0))

    for bar, val in zip(bars, values):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            val + max(max_val * 0.035, 0.3),
            f"{val:.1f} kWh",
            ha="center",
            va="bottom",
            fontsize=9.2,
            fontweight="bold",
            color=BLACK_CHERRY,
        )

    ax.set_title("Daily Demand vs Generation", fontsize=11, fontweight="bold", color=BLACK_CHERRY, pad=10, loc="left")
    ax.set_ylabel("Energy (kWh/day)", fontsize=9.2, color=BLACK_CHERRY)
    fig.tight_layout()
    return fig


def make_monthly_savings_figure(monthly_savings: float, annual_savings: float) -> plt.Figure:
    """Estimated savings growth chart in progressive Black Cherry shades."""
    fig, ax = plt.subplots(figsize=(5.6, 3.5), dpi=150)
    fig.patch.set_facecolor(CREAM_VANILLA)
    _clean_axes(ax)

    labels = ["1 Month", "3 Months", "6 Months", "1 Year"]
    values = [
        monthly_savings,
        monthly_savings * 3.0,
        monthly_savings * 6.0,
        annual_savings,
    ]
    bar_colors = [
        (93 / 255, 7 / 255, 3 / 255, 0.32),
        (93 / 255, 7 / 255, 3 / 255, 0.54),
        (93 / 255, 7 / 255, 3 / 255, 0.77),
        BLACK_CHERRY,
    ]

    bars = ax.bar(labels, values, color=bar_colors, width=0.52, zorder=3)
    max_val = max(values) if values else 1.0
    ax.set_ylim(0, max(max_val * 1.28, 100.0))

    for bar, val in zip(bars, values):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            val + max(max_val * 0.035, 5.0),
            format_inr(val),
            ha="center",
            va="bottom",
            fontsize=8.6,
            fontweight="bold",
            color=BLACK_CHERRY,
        )

    ax.set_title("Estimated Savings Growth", fontsize=11, fontweight="bold", color=BLACK_CHERRY, pad=10, loc="left")
    ax.set_ylabel("Savings (₹)", fontsize=9.2, color=BLACK_CHERRY)
    fig.tight_layout()
    return fig


def make_actual_vs_predicted_figure(df: pd.DataFrame, fit_result: dict) -> plt.Figure:
    """Actual vs Least-Squares Predicted graph inside Mathematical Analysis expander."""
    fig, ax = plt.subplots(figsize=(8.2, 3.3), dpi=150)
    fig.patch.set_facecolor(CREAM_VANILLA)
    _clean_axes(ax)

    ax.scatter(
        df["Hour"],
        df["Solar_Power_kW"],
        color=(93 / 255, 7 / 255, 3 / 255, 0.58),
        edgecolor=CREAM_VANILLA,
        linewidth=1.3,
        s=66,
        zorder=4,
        label="Actual CSV Data",
    )
    ax.plot(fit_result["t_smooth"], fit_result["p_smooth"], color=BLACK_CHERRY, linewidth=2.6, zorder=3, label="Least-Squares Fit")

    ax.set_title("Actual vs Predicted Solar Power", fontsize=11, fontweight="bold", color=BLACK_CHERRY, pad=10, loc="left")
    ax.set_xlabel("Hour of Day", fontsize=9.2, color=BLACK_CHERRY)
    ax.set_ylabel("Power (kW)", fontsize=9.2, color=BLACK_CHERRY)
    ax.legend(frameon=False, fontsize=8.5, loc="upper right", labelcolor=BLACK_CHERRY)
    fig.tight_layout()
    return fig


def main() -> None:
    initialize_session_state()
    apply_custom_css()

    # 1. Compact Dashboard Header
    render_header()

    # 2. Sidebar Inputs
    inputs = render_sidebar()
    errors = validate_inputs(**inputs)

    if errors:
        error_lines = "\n".join(f"- {err}" for err in errors)
        st.error(f"Please fix the following input issues before viewing results:\n\n{error_lines}")
        st.stop()

    # Core calculations (all existing formulas preserved via calculations.py)
    energy = calculate_solar_energy(
        num_panels=inputs["num_panels"],
        panel_wattage=inputs["panel_wattage"],
        peak_sun_hours=inputs["peak_sun_hours"],
        performance_ratio=inputs["performance_ratio"],
    )
    optimizer = optimize_solar_panels(
        daily_consumption=inputs["daily_consumption"],
        peak_sun_hours=inputs["peak_sun_hours"],
        performance_ratio=inputs["performance_ratio"],
        panel_wattage=inputs["panel_wattage"],
        rooftop_area=inputs["rooftop_area"],
        area_per_panel=inputs["area_per_panel"],
    )
    savings = calculate_cost_and_savings(
        daily_generation=energy["daily_kwh"],
        daily_consumption=inputs["daily_consumption"],
        electricity_tariff=inputs["electricity_tariff"],
        installation_cost=inputs["installation_cost"],
    )

    # 3. Key Result Cards (5 equal-height cards with generous spacing)
    render_section_label("Key Results", BLACK_CHERRY)
    k1, k2, k3, k4, k5 = st.columns(5, gap="medium")
    with k1:
        render_kpi_card(
            "Solar Capacity",
            format_number(energy["capacity_kw"], "kW"),
            f"{inputs['num_panels']} × {int(inputs['panel_wattage'])} W",
            tone="cherry",
        )
    with k2:
        render_kpi_card(
            "Daily Energy",
            format_number(energy["daily_kwh"], "kWh"),
            f"{format_number(energy['monthly_kwh'], 'kWh/mo')}",
            tone="soft",
        )
    with k3:
        render_kpi_card(
            "Recommended Panels",
            f"{optimizer['required_panels']} panels",
            f"{format_number(optimizer['required_capacity_kw'], 'kW')} needed",
            tone="cherry",
        )
    with k4:
        render_kpi_card(
            "Monthly Savings",
            format_inr(savings["monthly_savings"]),
            f"{format_inr(savings['annual_savings'])}/year",
            tone="solid",
        )
    with k5:
        payback_text = (
            f"{savings['payback_years']:.2f} yrs"
            if savings["payback_years"] is not None
            else "N/A"
        )
        render_kpi_card(
            "Payback Period",
            payback_text,
            f"Cost: {format_inr(inputs['installation_cost'])}",
            tone="soft",
        )

    # Demand status banner (green if met, orange warning if not)
    if energy["daily_kwh"] >= inputs["daily_consumption"]:
        surplus = energy["daily_kwh"] - inputs["daily_consumption"]
        st.success(
            f"Energy demand is met! Daily solar generation ({format_number(energy['daily_kwh'], 'kWh')}) "
            f"covers 100% of your {format_number(inputs['daily_consumption'], 'kWh')} demand "
            f"({format_number(surplus, 'kWh')} surplus not counted as savings)."
        )
    else:
        shortfall = inputs["daily_consumption"] - energy["daily_kwh"]
        st.warning(
            f"Energy demand is not fully met ({savings['demand_coverage_pct']:.1f}% covered). "
            f"Add panels to close the {format_number(shortfall, 'kWh/day')} gap "
            f"(recommended: {optimizer['required_panels']} panels)."
        )

    # Roof capacity progress bar + compact secondary summary
    max_roof = optimizer["max_panels_on_roof"]
    if max_roof > 0:
        roof_ratio = min(inputs["num_panels"] / max_roof, 1.0)
        roof_pct = (inputs["num_panels"] / max_roof) * 100.0
    else:
        roof_ratio = 1.0 if inputs["num_panels"] > 0 else 0.0
        roof_pct = 0.0

    r_col1, r_col2 = st.columns([1.25, 1], gap="large")
    with r_col1:
        if inputs["num_panels"] > max_roof:
            roof_note = "Selected panels exceed available roof space."
        elif optimizer["is_roof_sufficient"]:
            roof_note = (
                f"Rooftop is sufficient for the {optimizer['required_panels']} recommended panels "
                f"({format_number(optimizer['required_area_m2'], 'm²')} needed)."
            )
        else:
            roof_note = (
                f"Rooftop fits at most {max_roof} panels, short of the "
                f"{optimizer['required_panels']} recommended ({format_number(optimizer['required_area_m2'], 'm²')} needed)."
            )
        st.markdown(
            f'<div class="info-panel">'
            f'<div class="info-stat-label">Roof Capacity Usage</div>'
            f'<div class="info-stat-val">{inputs["num_panels"]} / {max_roof} panels &nbsp;·&nbsp; '
            f'{roof_pct:.0f}% fitted ({format_number(inputs["rooftop_area"], "m²")} available)</div>'
            f'</div>',
            unsafe_allow_html=True,
        )
        st.progress(roof_ratio)
        st.caption(roof_note)

    with r_col2:
        st.markdown(
            f'<div class="info-panel">'
            f'<div class="info-grid">'
            f'<div><div class="info-stat-label">Annual Output</div>'
            f'<div class="info-stat-val">{format_number(energy["annual_kwh"], "kWh")}</div></div>'
            f'<div><div class="info-stat-label">Demand Covered</div>'
            f'<div class="info-stat-val">{savings["demand_coverage_pct"]:.1f}%</div></div>'
            f'<div><div class="info-stat-label">Self-Consumed</div>'
            f'<div class="info-stat-val">{format_number(savings["daily_self_consumed_kwh"], "kWh/day")}</div></div>'
            f'<div><div class="info-stat-label">Area Required</div>'
            f'<div class="info-stat-val">{format_number(optimizer["required_area_m2"], "m²")}</div></div>'
            f'</div>'
            f'<div class="info-caption">Estimates exclude excess energy revenue, maintenance, financing, subsidies, and seasonal variation.</div>'
            f'</div>',
            unsafe_allow_html=True,
        )

    # 4. Solar Generation Graph (Quadratic Polynomial Model)
    render_section_label("Solar Generation Predictor", BLACK_CHERRY)
    sl1, sl2, sl3 = st.columns(3, gap="large")
    with sl1:
        a_coef = st.slider("Coefficient a (t²)", min_value=-0.50, max_value=0.10, step=0.005, key="poly_a")
    with sl2:
        b_coef = st.slider("Coefficient b (t)", min_value=0.0, max_value=6.0, step=0.05, key="poly_b")
    with sl3:
        c_coef = st.slider("Coefficient c (constant)", min_value=-25.0, max_value=5.0, step=0.1, key="poly_c")

    poly_result = analyze_quadratic_polynomial(a_coef, b_coef, c_coef)
    st.latex(f"P(t) = {format_latex_polynomial(poly_result['coeffs'], var='t', decimals=3)}")

    if poly_result["is_valid_model"]:
        r1, r2 = poly_result["real_roots"][0], poly_result["real_roots"][1]
        p1, p2, p3, p4, p5 = st.columns([0.95, 1.4, 1.05, 1.05, 1.15], gap="medium")
        p1.metric("Discriminant (Δ)", f"{poly_result['discriminant']:.2f}")
        p2.metric("Roots (P = 0)", f"{r1:.2f} h, {r2:.2f} h")
        p3.metric("Peak Time", format_hour(poly_result["peak_time"]))
        p4.metric("Max Generation", f"{poly_result['peak_power_kw']:.2f} kW")
        p5.metric("Daily Energy (∫P dt)", f"{poly_result['daily_energy_kwh']:.2f} kWh")

        fig_curve = make_solar_curve_figure(poly_result)
        st.pyplot(fig_curve, width="stretch")
        plt.close(fig_curve)

        if np.isclose(a_coef, -0.1) and np.isclose(b_coef, 2.4) and np.isclose(c_coef, -9.9):
            st.caption(
                "Note: For P(t) = -0.1t² + 2.4t - 9.9, peak generation is 4.50 kW at 12:00 PM "
                "with exact roots 5.29 h (5:18 AM) and 18.71 h (6:42 PM) from numpy.roots(). "
                "For exact 6:00 AM and 6:00 PM roots with a 4.50 kW peak, try a = -0.125, b = 3.00, c = -13.50."
            )
    else:
        st.warning(f"Non-physical or invalid solar model: {poly_result['message']}")
        if poly_result["discriminant"] is not None:
            st.caption(f"Discriminant Δ = b² − 4ac = {poly_result['discriminant']:.3f}")

    # 5. Energy & Savings Graphs
    render_section_label("Energy & Savings Overview", BLACK_CHERRY)
    g1, g2 = st.columns(2, gap="large")
    with g1:
        fig_energy = make_demand_vs_generation_figure(
            daily_demand=inputs["daily_consumption"],
            daily_generation=energy["daily_kwh"],
        )
        st.pyplot(fig_energy, width="stretch")
        plt.close(fig_energy)

    with g2:
        fig_savings = make_monthly_savings_figure(
            monthly_savings=savings["monthly_savings"],
            annual_savings=savings["annual_savings"],
        )
        st.pyplot(fig_savings, width="stretch")
        plt.close(fig_savings)

    # 6. Expandable Linear Algebra Sections
    render_section_label("Linear Algebra & Polynomial Lab", BLACK_CHERRY)

    with st.expander("Mathematical Analysis (Matrix & Least Squares)"):
        st.write(
            "Fits **P(t) = at² + bt + c** to hourly solar generation data by solving "
            "**A × X ≈ B** with `numpy.linalg.lstsq()`."
        )

        uploaded_file = st.file_uploader(
            "Upload custom CSV (columns required: Hour, Solar_Power_kW)",
            type=["csv"],
            key="solar_csv_uploader",
        )

        raw_df = None
        source_label = "Sample dataset: solar_data.csv"
        load_error = None

        if uploaded_file is not None:
            try:
                raw_df = pd.read_csv(uploaded_file)
                source_label = f"Uploaded dataset: {uploaded_file.name}"
            except Exception as exc:
                load_error = f"Could not read the uploaded CSV file: {exc}"
        else:
            default_csv_path = Path(__file__).resolve().parent / "solar_data.csv"
            try:
                raw_df = pd.read_csv(default_csv_path)
            except Exception as exc:
                load_error = f"Could not read default solar_data.csv: {exc}"

        if load_error:
            st.error(load_error)
        else:
            clean_df, validation_err = validate_and_clean_csv(raw_df)
            if validation_err:
                st.error(validation_err)
            else:
                st.caption(source_label)
                fit_res = fit_quadratic_least_squares(clean_df)

                m1, m2 = st.columns([1.2, 1])
                with m1:
                    st.markdown("**Hourly Solar Dataset**")
                    st.dataframe(clean_df, width="stretch", hide_index=True)

                with m2:
                    st.markdown("**Least-Squares Solution X = [a, b, c]ᵀ**")
                    coeffs = fit_res["coefficients"]
                    st.latex(
                        f"P(t) = {format_latex_polynomial(coeffs, var='t', decimals=4)}"
                    )
                    st.code(
                        f"a = {coeffs[0]:.6f}\n"
                        f"b = {coeffs[1]:.6f}\n"
                        f"c = {coeffs[2]:.6f}",
                        language="text",
                    )
                    st.metric("Mean Squared Error (MSE)", f"{fit_res['mse']:.6f} kW²")
                    st.caption(f"Design matrix rank: {fit_res['rank']} (of 3 columns)")

                st.markdown("**Design Matrix A = [t², t, 1] and Observation Vector B**")
                mat1, mat2 = st.columns([2, 1])
                with mat1:
                    st.dataframe(
                        pd.DataFrame(fit_res["design_matrix"], columns=["t²", "t", "1"]),
                        width="stretch",
                        hide_index=True,
                    )
                with mat2:
                    st.dataframe(
                        pd.DataFrame({"B = Solar_Power_kW": fit_res["observation_vector"]}),
                        width="stretch",
                        hide_index=True,
                    )

                fig_fit = make_actual_vs_predicted_figure(clean_df, fit_res)
                st.pyplot(fig_fit, width="stretch")
                plt.close(fig_fit)

                st.markdown("**Actual vs Predicted Table**")
                st.dataframe(fit_res["comparison_df"], width="stretch", hide_index=True)

    with st.expander("Root Transformation Lab"):
        st.info(
            "Mathematical demonstration only: transformed roots illustrate algebraic "
            "polynomial theory and are **not necessarily physically valid** solar generation times."
        )

        if len(poly_result["real_roots"]) != 2:
            st.warning(
                "The current solar polynomial does not have two real roots. "
                "Adjust sliders a, b, and c above so that a ≠ 0 and Δ ≥ 0."
            )
        else:
            orig_roots = poly_result["real_roots"]
            transformation = st.selectbox(
                "Select a root transformation",
                [
                    "Form Equation from Roots",
                    "Shift Roots (r + k)",
                    "Scale Roots (k × r)",
                    "Negate Roots (-r)",
                    "Reciprocal Roots (1 / r)",
                ],
            )

            constant = 0.0
            if transformation == "Shift Roots (r + k)":
                constant = st.slider("Shift constant (k)", min_value=-12.0, max_value=12.0, value=1.0, step=0.5)
            elif transformation == "Scale Roots (k × r)":
                constant = st.slider("Scaling factor (k)", min_value=-5.0, max_value=5.0, value=2.0, step=0.25)

            tf_res = transform_polynomial_roots(orig_roots, transformation, constant)

            st.markdown("**Original Monic Polynomial (`numpy.poly()`)**")
            st.latex(f"{format_latex_polynomial(np.poly(orig_roots), var='t', decimals=4)} = 0")
            st.write(f"**Original Roots:** `{orig_roots[0]:.4f}` and `{orig_roots[1]:.4f}`")

            if not tf_res["success"]:
                st.error(tf_res["error"])
            else:
                new_r = tf_res["new_roots"]
                st.markdown(f"**Transformation:** {tf_res['transformation']}")
                st.caption(tf_res["formula_note"])
                st.write(f"**New Transformed Roots:** `{new_r[0]:.4f}` and `{new_r[1]:.4f}`")
                st.markdown("**New Polynomial Equation (`numpy.poly()`)**")
                st.latex(f"{format_latex_polynomial(tf_res['new_poly'], var='t', decimals=4)} = 0")


if __name__ == "__main__":
    main()

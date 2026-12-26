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

# Custom colour palette (user-provided hex codes)
CHAMBRAY = "#79A3C3"
ESPRESSO = "#3A2119"
GLACIER = "#D2E2EC"
BISQUE = "#EBCDB7"
CLAY = "#957662"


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
    """Inject minimal CSS using Chambray, Espresso, Glacier, Bisque, and Clay."""
    css = f"""<style>
:root {{ color-scheme: light; }}
.stApp, [data-testid="stAppViewContainer"], [data-testid="stMain"] {{ background-color: #FFFFFF !important; color: {ESPRESSO} !important; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; }}
header[data-testid="stHeader"] {{ background-color: #FFFFFF !important; border-bottom: 1px solid {GLACIER}; }}
header[data-testid="stHeader"] button, header[data-testid="stHeader"] span, header[data-testid="stHeader"] svg {{ color: {ESPRESSO} !important; fill: {ESPRESSO} !important; }}
section[data-testid="stSidebar"] {{ background-color: {GLACIER} !important; border-right: 1px solid {CHAMBRAY}; }}
section[data-testid="stSidebar"] h1, section[data-testid="stSidebar"] h2, section[data-testid="stSidebar"] h3, section[data-testid="stSidebar"] h4, section[data-testid="stSidebar"] p, section[data-testid="stSidebar"] label, section[data-testid="stSidebar"] [data-testid="stWidgetLabel"] p {{ color: {ESPRESSO} !important; }}
[data-testid="stMain"] h1, [data-testid="stMain"] h2, [data-testid="stMain"] h3, [data-testid="stMain"] h4, [data-testid="stMain"] p, [data-testid="stMain"] li, [data-testid="stMain"] label, [data-testid="stWidgetLabel"] p {{ color: {ESPRESSO} !important; }}
[data-testid="stCaptionContainer"], [data-testid="stCaptionContainer"] p, section[data-testid="stSidebar"] [data-testid="stCaptionContainer"] p {{ color: {ESPRESSO} !important; opacity: 0.78; font-size: 0.84rem !important; }}
[data-testid="stSliderTickBarMin"], [data-testid="stSliderTickBarMax"], [data-testid="stTickBarMin"], [data-testid="stTickBarMax"], [data-testid="stSlider"] small {{ color: {ESPRESSO} !important; }}
[data-testid="stSlider"] [role="slider"] {{ background-color: {ESPRESSO} !important; border-color: {ESPRESSO} !important; }}
[data-testid="stSlider"] [data-baseweb="slider"] > div > div:first-child {{ background-color: {CHAMBRAY} !important; }}
[data-testid="stSlider"] [data-testid="stThumbValue"] {{ color: {ESPRESSO} !important; font-weight: 700 !important; }}
div[data-testid="stProgress"] > div > div > div > div {{ background-color: {CHAMBRAY} !important; }}
div[data-testid="stProgress"] > div > div > div {{ background-color: {GLACIER} !important; }}
[data-testid="stMetric"] {{ background: rgba(210, 226, 236, 0.35); border: 1px solid {GLACIER}; border-radius: 10px; padding: 0.65rem 0.8rem; }}
[data-testid="stMetricLabel"], [data-testid="stMetricLabel"] p, [data-testid="stMetricLabel"] div {{ color: {CLAY} !important; font-weight: 700 !important; }}
[data-testid="stMetricValue"], [data-testid="stMetricValue"] div {{ color: {ESPRESSO} !important; font-size: 1.32rem !important; font-weight: 700 !important; }}
[data-testid="stNumberInputContainer"], [data-testid="stNumberInput"] > div > div {{ background-color: #FFFFFF !important; border: 1px solid {CHAMBRAY} !important; border-radius: 8px !important; }}
[data-testid="stNumberInput"] input {{ color: {ESPRESSO} !important; background-color: #FFFFFF !important; -webkit-text-fill-color: {ESPRESSO} !important; }}
[data-testid="stNumberInput"] button {{ background-color: {BISQUE} !important; color: {ESPRESSO} !important; border-color: {CLAY} !important; }}
[data-testid="stNumberInput"] button svg {{ fill: {ESPRESSO} !important; }}
div[data-baseweb="select"] > div {{ background-color: #FFFFFF !important; color: {ESPRESSO} !important; border: 1px solid {CHAMBRAY} !important; }}
div[data-baseweb="select"] span, div[data-baseweb="select"] svg {{ color: {ESPRESSO} !important; fill: {ESPRESSO} !important; }}
[data-testid="stFileUploader"] section {{ background-color: rgba(210, 226, 236, 0.3) !important; border: 1px dashed {CHAMBRAY} !important; color: {ESPRESSO} !important; }}
[data-testid="stFileUploader"] small, [data-testid="stFileUploader"] span {{ color: {ESPRESSO} !important; }}
[data-testid="stButton"] button {{ background-color: {ESPRESSO} !important; color: {BISQUE} !important; border: 1px solid {ESPRESSO} !important; font-weight: 600 !important; border-radius: 8px !important; }}
[data-testid="stButton"] button p {{ color: {BISQUE} !important; }}
[data-testid="stButton"] button:hover {{ background-color: {CLAY} !important; border-color: {CLAY} !important; color: #FFFFFF !important; }}
[data-testid="stButton"] button:hover p {{ color: #FFFFFF !important; }}
code {{ background-color: {GLACIER} !important; color: {ESPRESSO} !important; padding: 0.1rem 0.35rem !important; border-radius: 4px !important; }}
[data-testid="stAlert"] {{ border-radius: 10px !important; border: 1px solid {GLACIER} !important; }}
[data-testid="stAlert"] p, [data-testid="stAlert"] strong {{ color: {ESPRESSO} !important; }}
[data-testid="stCodeBlock"] pre, [data-testid="stCodeBlock"] code {{ background-color: rgba(210, 226, 236, 0.3) !important; color: {ESPRESSO} !important; border: 1px solid {GLACIER} !important; }}
.block-container {{ padding-top: 1.4rem; padding-bottom: 2.2rem; max-width: 1200px; }}
.solar-header {{ display: flex; align-items: center; gap: 0.85rem; padding: 0.9rem 1.25rem; margin-bottom: 1.15rem; background: #FFFFFF; border: 1px solid {GLACIER}; border-left: 5px solid {ESPRESSO}; border-radius: 14px; box-shadow: 0 2px 8px rgba(58, 33, 25, 0.06); }}
.solar-icon-box {{ width: 44px; height: 44px; border-radius: 11px; background: {BISQUE}; border: 1px solid {CLAY}; display: flex; align-items: center; justify-content: center; flex-shrink: 0; }}
.solar-title {{ margin: 0; font-size: 1.4rem; font-weight: 700; color: {ESPRESSO}; line-height: 1.2; }}
.solar-subtitle {{ margin: 0.12rem 0 0 0; font-size: 0.85rem; color: {CLAY}; font-weight: 500; }}
.section-label {{ font-size: 1.02rem; font-weight: 700; color: {ESPRESSO}; margin: 1.25rem 0 0.55rem 0; display: flex; align-items: center; gap: 0.5rem; }}
.section-dot {{ display: inline-block; width: 9px; height: 9px; border-radius: 50%; }}
.kpi-card {{ background: #FFFFFF; border: 1px solid {GLACIER}; border-radius: 14px; padding: 0.9rem 1rem; box-shadow: 0 2px 8px rgba(58, 33, 25, 0.05); height: 100%; }}
.kpi-clay {{ border-top: 4px solid {CLAY}; }}
.kpi-bisque {{ border-top: 4px solid {BISQUE}; }}
.kpi-chambray {{ border-top: 4px solid {CHAMBRAY}; }}
.kpi-espresso {{ border-top: 4px solid {ESPRESSO}; }}
.kpi-glacier {{ border-top: 4px solid {GLACIER}; }}
.kpi-label {{ font-size: 0.73rem; font-weight: 700; text-transform: uppercase; letter-spacing: 0.04em; color: {CLAY}; margin-bottom: 0.25rem; }}
.kpi-value {{ font-size: 1.35rem; font-weight: 800; color: {ESPRESSO}; line-height: 1.2; }}
.kpi-sub {{ font-size: 0.76rem; color: {CLAY}; margin-top: 0.22rem; }}
div[data-testid="stExpander"] {{ background: #FFFFFF !important; border: 1px solid {GLACIER}; border-radius: 12px; margin-top: 0.65rem; box-shadow: 0 1px 4px rgba(58, 33, 25, 0.04); }}
div[data-testid="stExpander"] summary, div[data-testid="stExpander"] summary p, div[data-testid="stExpander"] summary svg {{ font-weight: 700; color: {ESPRESSO} !important; fill: {ESPRESSO} !important; }}
div[data-testid="stExpander"] [data-testid="stExpanderDetails"] {{ background: #FFFFFF !important; color: {ESPRESSO} !important; }}
.katex {{ color: {ESPRESSO} !important; }}
</style>"""
    st.markdown(css, unsafe_allow_html=True)


def render_header() -> None:
    """Render a compact header with a crisp inline solar icon in the custom palette."""
    html = (
        '<div class="solar-header">'
        '<div class="solar-icon-box">'
        '<svg width="24" height="24" viewBox="0 0 24 24" fill="none" xmlns="http://www.w3.org/2000/svg" aria-label="Sun icon">'
        f'<circle cx="12" cy="12" r="4.5" fill="{ESPRESSO}" stroke="{CLAY}" stroke-width="1.4"/>'
        f'<path d="M12 2.2V4.5M12 19.5V21.8M5.07 5.07L6.7 6.7M17.3 17.3L18.93 18.93M2.2 12H4.5M19.5 12H21.8M5.07 18.93L6.7 17.3M17.3 6.7L18.93 5.07" stroke="{ESPRESSO}" stroke-width="1.7" stroke-linecap="round"/>'
        '</svg>'
        '</div>'
        '<div>'
        '<div class="solar-title">SolarOpt Dashboard</div>'
        '<div class="solar-subtitle">Smart Solar Energy Optimization System · Linear Algebra Project</div>'
        '</div>'
        '</div>'
    )
    st.markdown(html, unsafe_allow_html=True)


def render_section_label(title: str, color: str = CHAMBRAY) -> None:
    """Render a compact section title with a small coloured dot."""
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
    tone: str = "chambray",
    value_color: str = ESPRESSO,
) -> None:
    """Render a rounded metric card using the custom palette."""
    sub_html = f'<div class="kpi-sub">{subtitle}</div>' if subtitle else ""
    html = (
        f'<div class="kpi-card kpi-{tone}">'
        f'<div class="kpi-label">{label}</div>'
        f'<div class="kpi-value" style="color:{value_color};">{value}</div>'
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
    """Apply clean, borderless chart styling with Glacier grid and Espresso labels."""
    ax.set_facecolor("#FFFFFF")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_visible(False)
    ax.spines["bottom"].set_color(GLACIER)
    ax.tick_params(axis="both", colors=ESPRESSO, labelsize=9)
    ax.tick_params(axis="y", length=0)
    ax.grid(axis="y", linestyle="--", linewidth=0.8, alpha=0.9, color=GLACIER, zorder=0)


def make_solar_curve_figure(poly_result: dict) -> plt.Figure:
    """Hourly solar power generation curve in Espresso, Bisque, and Chambray."""
    fig, ax = plt.subplots(figsize=(9.2, 3.6), dpi=150)
    fig.patch.set_facecolor("white")
    _clean_axes(ax)

    t_curve = poly_result["t_curve"]
    p_curve = poly_result["p_curve"]
    peak_t = poly_result["peak_time"]
    peak_p = poly_result["peak_power_kw"]

    ax.plot(t_curve, p_curve, color=ESPRESSO, linewidth=2.8, label="Power P(t)", zorder=3)
    ax.fill_between(t_curve, p_curve, color=BISQUE, alpha=0.58, zorder=2)

    # Peak point
    if poly_result["daylight_start"] <= peak_t <= poly_result["daylight_end"]:
        ax.scatter([peak_t], [peak_p], color=ESPRESSO, edgecolor="white", linewidth=1.6, s=78, zorder=5)
        ax.annotate(
            f"Peak: {peak_p:.2f} kW\n({format_hour(peak_t)})",
            xy=(peak_t, peak_p),
            xytext=(0, 12),
            textcoords="offset points",
            ha="center",
            fontsize=8.5,
            fontweight="bold",
            color=ESPRESSO,
        )

    # Zero-power roots inside [0, 24]
    visible_roots = [r for r in poly_result["real_roots"] if 0.0 <= r <= 24.0]
    if visible_roots:
        ax.scatter(
            visible_roots,
            [0.0] * len(visible_roots),
            color=CHAMBRAY,
            edgecolor="white",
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
                color=CLAY,
            )

    ax.set_title("Hourly Solar Generation Curve", fontsize=11.5, fontweight="bold", color=ESPRESSO, pad=10, loc="left")
    ax.set_xlabel("Time of Day (hours)", fontsize=9.5, color=ESPRESSO, labelpad=6)
    ax.set_ylabel("Power (kW)", fontsize=9.5, color=ESPRESSO)
    ax.set_xlim(max(0.0, float(t_curve.min()) - 0.8), min(24.0, float(t_curve.max()) + 0.8))
    ax.set_ylim(0, max(float(p_curve.max()) * 1.32, 1.0))
    ax.legend(frameon=False, fontsize=8.5, loc="upper right", labelcolor=ESPRESSO)
    fig.tight_layout()
    return fig


def make_demand_vs_generation_figure(daily_demand: float, daily_generation: float) -> plt.Figure:
    """Energy demand vs generation bar chart in Chambray and Clay."""
    fig, ax = plt.subplots(figsize=(5.6, 3.5), dpi=150)
    fig.patch.set_facecolor("white")
    _clean_axes(ax)

    labels = ["Daily Demand", "Daily Generation"]
    values = [daily_demand, daily_generation]
    colors = [CHAMBRAY, CLAY]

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
            color=ESPRESSO,
        )

    ax.set_title("Daily Demand vs Generation", fontsize=11, fontweight="bold", color=ESPRESSO, pad=10, loc="left")
    ax.set_ylabel("Energy (kWh/day)", fontsize=9.2, color=ESPRESSO)
    fig.tight_layout()
    return fig


def make_monthly_savings_figure(monthly_savings: float, annual_savings: float) -> plt.Figure:
    """Estimated savings growth chart progressing through Glacier, Chambray, Clay, Espresso."""
    fig, ax = plt.subplots(figsize=(5.6, 3.5), dpi=150)
    fig.patch.set_facecolor("white")
    _clean_axes(ax)

    labels = ["1 Month", "3 Months", "6 Months", "1 Year"]
    values = [
        monthly_savings,
        monthly_savings * 3.0,
        monthly_savings * 6.0,
        annual_savings,
    ]
    bar_colors = [GLACIER, CHAMBRAY, CLAY, ESPRESSO]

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
            color=ESPRESSO,
        )

    ax.set_title("Estimated Savings Growth", fontsize=11, fontweight="bold", color=ESPRESSO, pad=10, loc="left")
    ax.set_ylabel("Savings (₹)", fontsize=9.2, color=ESPRESSO)
    fig.tight_layout()
    return fig


def make_actual_vs_predicted_figure(df: pd.DataFrame, fit_result: dict) -> plt.Figure:
    """Actual vs Least-Squares Predicted graph inside Mathematical Analysis expander."""
    fig, ax = plt.subplots(figsize=(8.2, 3.3), dpi=150)
    fig.patch.set_facecolor("white")
    _clean_axes(ax)

    ax.scatter(df["Hour"], df["Solar_Power_kW"], color=CHAMBRAY, edgecolor="white", linewidth=1.2, s=62, zorder=4, label="Actual CSV Data")
    ax.plot(fit_result["t_smooth"], fit_result["p_smooth"], color=ESPRESSO, linewidth=2.5, zorder=3, label="Least-Squares Fit")

    ax.set_title("Actual vs Predicted Solar Power", fontsize=11, fontweight="bold", color=ESPRESSO, pad=10, loc="left")
    ax.set_xlabel("Hour of Day", fontsize=9.2, color=ESPRESSO)
    ax.set_ylabel("Power (kW)", fontsize=9.2, color=ESPRESSO)
    ax.legend(frameon=False, fontsize=8.5, loc="upper right", labelcolor=ESPRESSO)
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

    # 3. Key Result Cards (5 cards in the custom palette)
    render_section_label("Key Results", CHAMBRAY)
    k1, k2, k3, k4, k5 = st.columns(5)
    with k1:
        render_kpi_card(
            "Solar Capacity",
            format_number(energy["capacity_kw"], "kW"),
            f"{inputs['num_panels']} × {int(inputs['panel_wattage'])} W",
            tone="clay",
        )
    with k2:
        render_kpi_card(
            "Daily Energy",
            format_number(energy["daily_kwh"], "kWh"),
            f"{format_number(energy['monthly_kwh'], 'kWh/mo')}",
            tone="bisque",
        )
    with k3:
        render_kpi_card(
            "Recommended Panels",
            f"{optimizer['required_panels']} panels",
            f"{format_number(optimizer['required_capacity_kw'], 'kW')} needed",
            tone="chambray",
        )
    with k4:
        render_kpi_card(
            "Monthly Savings",
            format_inr(savings["monthly_savings"]),
            f"{format_inr(savings['annual_savings'])}/year",
            tone="espresso",
            value_color=ESPRESSO,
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
            tone="glacier",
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

    r_col1, r_col2 = st.columns([2.2, 1.8])
    with r_col1:
        st.markdown(
            f"**Roof Capacity Usage:** `{inputs['num_panels']} / {max_roof} panels` "
            f"({roof_pct:.0f}% of rooftop fitted · {format_number(inputs['rooftop_area'], 'm²')} available)"
        )
        st.progress(roof_ratio)
        if inputs["num_panels"] > max_roof:
            st.caption("Selected panels exceed available roof space.")
        elif optimizer["is_roof_sufficient"]:
            st.caption(
                f"Rooftop is sufficient for the {optimizer['required_panels']} recommended panels "
                f"({format_number(optimizer['required_area_m2'], 'm²')} needed)."
            )
        else:
            st.caption(
                f"Rooftop fits at most {max_roof} panels, short of the "
                f"{optimizer['required_panels']} recommended ({format_number(optimizer['required_area_m2'], 'm²')} needed)."
            )

    with r_col2:
        st.markdown(
            f"**Annual Output:** `{format_number(energy['annual_kwh'], 'kWh')}` &nbsp;·&nbsp; "
            f"**Demand Covered:** `{savings['demand_coverage_pct']:.1f}%`  \n"
            f"**Self-Consumed:** `{format_number(savings['daily_self_consumed_kwh'], 'kWh/day')}` &nbsp;·&nbsp; "
            f"**Area Required:** `{format_number(optimizer['required_area_m2'], 'm²')}`"
        )
        st.caption(
            "Estimates exclude excess energy revenue, maintenance, financing, subsidies, and seasonal variation."
        )

    # 4. Solar Generation Graph (Quadratic Polynomial Model)
    render_section_label("Solar Generation Predictor", CLAY)
    sl1, sl2, sl3 = st.columns(3)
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
        p1, p2, p3, p4, p5 = st.columns([0.95, 1.35, 1.0, 1.0, 1.1])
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
    render_section_label("Energy & Savings Overview", CHAMBRAY)
    g1, g2 = st.columns(2)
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
    render_section_label("Linear Algebra & Polynomial Lab", ESPRESSO)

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

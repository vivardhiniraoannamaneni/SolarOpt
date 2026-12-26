"""
calculations.py
---------------
Core mathematical and Linear Algebra calculations for SolarOpt:
Smart Solar Energy Optimization System.

All numeric computations use NumPy and Pandas so the code is clean,
accurate, and easy to explain during a college project viva.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def _integrate_trapezoid(y: np.ndarray, x: np.ndarray) -> float:
    """Numerical integration compatible with both NumPy 1.x and 2.x."""
    if hasattr(np, "trapezoid"):
        return float(np.trapezoid(y, x))
    return float(np.trapz(y, x))


def format_inr(amount: float, decimals: int = 0) -> str:
    """Format a numeric value using the Indian numbering system (e.g., ₹2,50,000)."""
    sign = "-" if amount < 0 else ""
    abs_val = abs(float(amount))

    if decimals > 0:
        formatted = f"{abs_val:.{decimals}f}"
        int_part, dec_part = formatted.split(".")
        dec_suffix = f".{dec_part}"
    else:
        int_part = f"{round(abs_val):d}"
        dec_suffix = ""

    if len(int_part) <= 3:
        grouped = int_part
    else:
        last_three = int_part[-3:]
        remaining = int_part[:-3]
        groups = []
        while len(remaining) > 2:
            groups.insert(0, remaining[-2:])
            remaining = remaining[:-2]
        if remaining:
            groups.insert(0, remaining)
        grouped = ",".join(groups) + "," + last_three

    return f"{sign}₹{grouped}{dec_suffix}"


def format_hour(hour: float) -> str:
    """Convert a 24-hour decimal time (e.g., 12.5) to readable clock time (12:30 PM)."""
    total_minutes = int(round(hour * 60))
    total_minutes = max(0, min(24 * 60, total_minutes))
    hh = (total_minutes // 60) % 24
    mm = total_minutes % 60
    suffix = "AM" if hh < 12 else "PM"
    display_hour = hh % 12
    if display_hour == 0:
        display_hour = 12
    return f"{display_hour}:{mm:02d} {suffix}"


def format_polynomial(coeffs: np.ndarray | list[float], var: str = "t", decimals: int = 3) -> str:
    """Format polynomial coefficients (highest degree first) as a clean equation string."""
    arr = np.asarray(coeffs, dtype=float)
    degree = len(arr) - 1
    terms = []

    for idx, coef in enumerate(arr):
        power = degree - idx
        if abs(coef) < 1e-10:
            continue

        abs_coef = abs(coef)
        coef_str = f"{abs_coef:.{decimals}f}".rstrip("0").rstrip(".")
        if coef_str == "":
            coef_str = "0"

        if power == 0:
            term = coef_str
        elif power == 1:
            term = f"{var}" if coef_str == "1" else f"{coef_str}{var}"
        else:
            superscript = "²" if power == 2 else ("³" if power == 3 else f"^{power}")
            term = f"{var}{superscript}" if coef_str == "1" else f"{coef_str}{var}{superscript}"

        if not terms:
            terms.append(f"-{term}" if coef < 0 else term)
        else:
            op = " - " if coef < 0 else " + "
            terms.append(f"{op}{term}")

    return "".join(terms) if terms else "0"


def validate_inputs(
    num_panels: int,
    panel_wattage: float,
    peak_sun_hours: float,
    performance_ratio: float,
    daily_consumption: float,
    electricity_tariff: float,
    installation_cost: float,
    rooftop_area: float,
    area_per_panel: float,
) -> list[str]:
    """Validate sidebar input parameters and return a list of clear error messages."""
    errors = []

    if num_panels < 1:
        errors.append("Number of solar panels must be at least 1.")
    if panel_wattage <= 0:
        errors.append("Panel wattage must be greater than 0 W.")
    if peak_sun_hours <= 0 or peak_sun_hours > 24:
        errors.append("Peak sun hours per day must be between 0 (exclusive) and 24.")
    if performance_ratio <= 0 or performance_ratio > 1:
        errors.append("Performance ratio must be between 0 (exclusive) and 1.0.")
    if daily_consumption < 0:
        errors.append("Daily electricity consumption cannot be negative.")
    if electricity_tariff < 0:
        errors.append("Electricity tariff cannot be negative.")
    if installation_cost < 0:
        errors.append("Installation cost cannot be negative.")
    if rooftop_area <= 0:
        errors.append("Available rooftop area must be greater than 0 m².")
    if area_per_panel <= 0:
        errors.append("Area required per panel must be greater than 0 m².")

    return errors


def calculate_solar_energy(
    num_panels: int,
    panel_wattage: float,
    peak_sun_hours: float,
    performance_ratio: float,
) -> dict[str, float]:
    """
    Calculate installed capacity and expected energy generation using NumPy.

    Formulas:
        Solar Capacity (kW)    = (Panels * Wattage) / 1000
        Daily Generation (kWh) = Capacity * Peak Sun Hours * Performance Ratio
        Monthly Generation     = Daily Generation * 30
        Annual Generation      = Daily Generation * 365
    """
    panels = np.float64(num_panels)
    wattage = np.float64(panel_wattage)
    sun_hours = np.float64(peak_sun_hours)
    perf_ratio = np.float64(performance_ratio)

    capacity_kw = (panels * wattage) / 1000.0
    daily_kwh = capacity_kw * sun_hours * perf_ratio
    monthly_kwh = daily_kwh * 30.0
    annual_kwh = daily_kwh * 365.0

    return {
        "capacity_kw": float(capacity_kw),
        "daily_kwh": float(daily_kwh),
        "monthly_kwh": float(monthly_kwh),
        "annual_kwh": float(annual_kwh),
    }


def optimize_solar_panels(
    daily_consumption: float,
    peak_sun_hours: float,
    performance_ratio: float,
    panel_wattage: float,
    rooftop_area: float,
    area_per_panel: float,
) -> dict[str, float | int | bool]:
    """
    Determine required panels, capacity, and rooftop feasibility using NumPy ceil/floor.

    Formulas:
        Required Capacity (kW) = Daily Consumption / (Peak Sun Hours * Performance Ratio)
        Required Panels        = ceil(Required Capacity * 1000 / Panel Wattage)
        Required Area (m²)     = Required Panels * Area per Panel
        Max Panels on Roof     = floor(Available Rooftop Area / Area per Panel)
    """
    effective_sun_hours = np.float64(peak_sun_hours) * np.float64(performance_ratio)
    if effective_sun_hours <= 0 or panel_wattage <= 0 or area_per_panel <= 0:
        raise ValueError("Sun hours, performance ratio, panel wattage, and area per panel must be positive.")

    required_capacity_kw = np.float64(daily_consumption) / effective_sun_hours
    required_panels = int(np.ceil((required_capacity_kw * 1000.0) / np.float64(panel_wattage)))
    required_area_m2 = float(required_panels * np.float64(area_per_panel))
    max_panels_on_roof = int(np.floor(np.float64(rooftop_area) / np.float64(area_per_panel)))
    is_roof_sufficient = required_panels <= max_panels_on_roof

    # Monthly output benchmarks for comparison chart
    optimal_daily_kwh = (required_panels * panel_wattage / 1000.0) * effective_sun_hours
    max_roof_daily_kwh = (max_panels_on_roof * panel_wattage / 1000.0) * effective_sun_hours

    return {
        "required_capacity_kw": float(required_capacity_kw),
        "required_panels": required_panels,
        "required_area_m2": required_area_m2,
        "max_panels_on_roof": max_panels_on_roof,
        "is_roof_sufficient": bool(is_roof_sufficient),
        "area_difference_m2": float(rooftop_area - required_area_m2),
        "optimal_monthly_kwh": float(optimal_daily_kwh * 30.0),
        "max_roof_monthly_kwh": float(max_roof_daily_kwh * 30.0),
    }


def calculate_cost_and_savings(
    daily_generation: float,
    daily_consumption: float,
    electricity_tariff: float,
    installation_cost: float,
) -> dict[str, float | None]:
    """
    Estimate electricity bill savings and payback period.
    Only self-consumed energy (min of generation and demand) counts as savings.
    """
    daily_self_consumed = float(np.minimum(daily_generation, daily_consumption))
    daily_excess = float(np.maximum(daily_generation - daily_consumption, 0.0))
    daily_deficit = float(np.maximum(daily_consumption - daily_generation, 0.0))

    monthly_savings = daily_self_consumed * electricity_tariff * 30.0
    annual_savings = daily_self_consumed * electricity_tariff * 365.0

    payback_years: float | None
    if annual_savings > 0:
        payback_years = float(installation_cost / annual_savings)
    else:
        payback_years = None

    if daily_consumption > 0:
        demand_coverage_pct = float((daily_self_consumed / daily_consumption) * 100.0)
    else:
        demand_coverage_pct = 0.0

    return {
        "daily_self_consumed_kwh": daily_self_consumed,
        "daily_excess_kwh": daily_excess,
        "daily_deficit_kwh": daily_deficit,
        "monthly_savings": float(monthly_savings),
        "annual_savings": float(annual_savings),
        "payback_years": payback_years,
        "demand_coverage_pct": demand_coverage_pct,
    }


def analyze_quadratic_polynomial(a: float, b: float, c: float) -> dict:
    """
    Analyze the quadratic solar power model:
        P(t) = a*t^2 + b*t + c

    Uses np.roots(), np.polyval(), np.linspace(), and trapezoidal integration.
    Handles non-quadratic, upward-opening, and negative-power edge cases safely.
    """
    coeffs = np.array([a, b, c], dtype=float)
    result = {
        "coeffs": coeffs,
        "equation": f"P(t) = {format_polynomial(coeffs, var='t', decimals=3)}",
        "is_quadratic": abs(a) > 1e-12,
        "is_physical_concave": a < -1e-12,
        "discriminant": None,
        "roots": np.array([], dtype=float),
        "real_roots": np.array([], dtype=float),
        "peak_time": None,
        "peak_power_kw": None,
        "daily_energy_kwh": 0.0,
        "daylight_start": None,
        "daylight_end": None,
        "t_curve": np.array([], dtype=float),
        "p_curve": np.array([], dtype=float),
        "is_valid_model": False,
        "message": "",
    }

    if abs(a) < 1e-12:
        result["message"] = (
            "Coefficient a = 0 makes this a linear or constant equation rather than a quadratic solar curve."
        )
        return result

    discriminant = float(b**2 - 4.0 * a * c)
    result["discriminant"] = discriminant

    raw_roots = np.roots(coeffs)
    result["roots"] = raw_roots

    if discriminant >= 0:
        real_roots = np.sort(np.real(raw_roots))
        result["real_roots"] = real_roots

    peak_time = float(-b / (2.0 * a))
    peak_power = float(np.polyval(coeffs, peak_time))
    result["peak_time"] = peak_time
    result["peak_power_kw"] = peak_power

    if a > 0:
        result["message"] = (
            "Coefficient a must be negative for a realistic solar curve (a parabola opening downward "
            "with a midday peak)."
        )
        return result

    if discriminant <= 0 or peak_power <= 0:
        result["message"] = (
            "This polynomial has no positive solar power interval (discriminant ≤ 0 or peak power ≤ 0 kW)."
        )
        return result

    # Real roots define the interval where P(t) >= 0; clamp to one 24-hour day [0, 24].
    r1, r2 = float(result["real_roots"][0]), float(result["real_roots"][1])
    daylight_start = max(0.0, r1)
    daylight_end = min(24.0, r2)

    if daylight_end <= daylight_start:
        result["message"] = (
            f"Positive power occurs outside the 24-hour day (roots: {r1:.2f} h and {r2:.2f} h)."
        )
        return result

    t_curve = np.linspace(daylight_start, daylight_end, 400)
    p_raw = np.polyval(coeffs, t_curve)
    p_curve = np.maximum(p_raw, 0.0)
    daily_energy = _integrate_trapezoid(p_curve, t_curve)

    result.update(
        {
            "daylight_start": daylight_start,
            "daylight_end": daylight_end,
            "t_curve": t_curve,
            "p_curve": p_curve,
            "daily_energy_kwh": float(daily_energy),
            "is_valid_model": True,
            "message": "Valid concave solar generation model.",
        }
    )
    return result


def validate_and_clean_csv(df: pd.DataFrame) -> tuple[pd.DataFrame | None, str | None]:
    """
    Validate an uploaded or loaded solar dataset containing Hour and Solar_Power_kW.
    Returns (cleaned_df, error_message).
    """
    required_cols = {"Hour", "Solar_Power_kW"}
    if df is None or df.empty:
        return None, "The CSV file is empty."

    cleaned = df.copy()
    cleaned.columns = [str(col).strip() for col in cleaned.columns]

    missing = required_cols - set(cleaned.columns)
    if missing:
        missing_str = ", ".join(sorted(missing))
        return None, f"Missing required column(s): {missing_str}. Expected columns: Hour, Solar_Power_kW."

    cleaned = cleaned[["Hour", "Solar_Power_kW"]].copy()
    cleaned["Hour"] = pd.to_numeric(cleaned["Hour"], errors="coerce")
    cleaned["Solar_Power_kW"] = pd.to_numeric(cleaned["Solar_Power_kW"], errors="coerce")
    cleaned = cleaned.dropna().sort_values("Hour").reset_index(drop=True)

    if len(cleaned) < 3:
        return None, "At least 3 valid numeric rows are required to fit a quadratic polynomial."

    if cleaned["Hour"].nunique() < 3:
        return None, "At least 3 distinct Hour values are required to build a valid quadratic design matrix."

    return cleaned, None


def fit_quadratic_least_squares(df: pd.DataFrame) -> dict:
    """
    Fit P(t) = a*t^2 + b*t + c to solar generation data using Linear Algebra.

    Constructs:
        Design matrix A = [t^2, t, 1]
        Observation vector B = Solar_Power_kW
        Solves A * X ≈ B via numpy.linalg.lstsq()
    """
    t = df["Hour"].to_numpy(dtype=float)
    b_vec = df["Solar_Power_kW"].to_numpy(dtype=float)

    # Design matrix A with columns [t^2, t, 1]
    design_matrix = np.column_stack([t**2, t, np.ones_like(t)])

    # Least-squares solution X = [a, b, c]
    coeffs, residuals, rank, singular_values = np.linalg.lstsq(design_matrix, b_vec, rcond=None)
    predicted = design_matrix @ coeffs
    errors = b_vec - predicted
    mse = float(np.mean(errors**2))

    # Smooth curve for plotting actual vs predicted
    t_smooth = np.linspace(float(t.min()), float(t.max()), 200)
    p_smooth = np.polyval(coeffs, t_smooth)

    comparison_df = pd.DataFrame(
        {
            "Hour": t,
            "Actual_kW": b_vec,
            "Predicted_kW": np.round(predicted, 4),
            "Residual_kW": np.round(errors, 4),
        }
    )

    return {
        "design_matrix": design_matrix,
        "observation_vector": b_vec,
        "coefficients": coeffs,
        "residuals": residuals,
        "rank": int(rank),
        "singular_values": singular_values,
        "predicted": predicted,
        "mse": mse,
        "equation": f"P(t) = {format_polynomial(coeffs, var='t', decimals=4)}",
        "t_smooth": t_smooth,
        "p_smooth": p_smooth,
        "comparison_df": comparison_df,
    }


def transform_polynomial_roots(
    roots: np.ndarray,
    transformation: str,
    constant: float = 0.0,
) -> dict:
    """
    Apply textbook polynomial root transformations and construct the new monic
    polynomial using numpy.poly().

    Supported transformations:
        - "Form Equation from Roots"
        - "Shift Roots (r + k)"
        - "Scale Roots (k × r)"
        - "Negate Roots (-r)"
        - "Reciprocal Roots (1 / r)"
    """
    orig_roots = np.asarray(roots, dtype=float)
    orig_poly = np.poly(orig_roots)
    orig_equation = f"{format_polynomial(orig_poly, var='t', decimals=4)} = 0"

    if transformation == "Form Equation from Roots":
        new_roots = orig_roots.copy()
        formula_note = "Original roots used directly to reconstruct the monic polynomial."
    elif transformation == "Shift Roots (r + k)":
        new_roots = orig_roots + constant
        formula_note = f"Each root r is replaced by r + ({constant:g})."
    elif transformation == "Scale Roots (k × r)":
        new_roots = orig_roots * constant
        formula_note = f"Each root r is multiplied by {constant:g}."
    elif transformation == "Negate Roots (-r)":
        new_roots = -orig_roots
        formula_note = "Each root r is negated (-r), reflecting the roots across 0."
    elif transformation == "Reciprocal Roots (1 / r)":
        if np.any(np.isclose(orig_roots, 0.0, atol=1e-9)):
            return {
                "success": False,
                "error": (
                    "Reciprocal transformation is undefined because one or more roots equal 0 "
                    "(division by zero)."
                ),
                "original_roots": orig_roots,
                "original_equation": orig_equation,
            }
        new_roots = 1.0 / orig_roots
        formula_note = "Each root r is replaced by 1/r."
    else:
        return {
            "success": False,
            "error": f"Unknown transformation selected: {transformation}",
            "original_roots": orig_roots,
            "original_equation": orig_equation,
        }

    new_poly = np.poly(new_roots)
    new_equation = f"{format_polynomial(new_poly, var='t', decimals=4)} = 0"

    return {
        "success": True,
        "transformation": transformation,
        "constant": float(constant),
        "formula_note": formula_note,
        "original_roots": orig_roots,
        "original_poly": orig_poly,
        "original_equation": orig_equation,
        "new_roots": new_roots,
        "new_poly": new_poly,
        "new_equation": new_equation,
    }

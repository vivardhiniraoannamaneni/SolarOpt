# SolarOpt – Smart Solar Energy Optimization System

A clean, beginner-friendly **B.Tech 2nd-year Linear Algebra** web application built with **Python, Streamlit, NumPy, Pandas, and Matplotlib**. SolarOpt solves real-life problems related to solar energy generation, rooftop panel sizing, electricity savings, quadratic curve fitting, and polynomial root transformations.

---

## Project Structure

```
SolarOpt/
    app.py              # Streamlit dashboard UI and Matplotlib charts
    calculations.py     # NumPy/Pandas mathematical and Linear Algebra functions
    solar_data.csv      # Sample hourly solar generation dataset (6 AM – 6 PM)
    requirements.txt    # Required Python packages
    README.md           # Documentation and viva guide
```

---

## Features

1. **Solar Energy Calculator** — computes installed capacity, daily, monthly, and annual generation using NumPy.
2. **Solar Panel Optimizer** — determines required capacity, panel count (`np.ceil()`), required rooftop area, maximum panels that fit (`np.floor()`), and rooftop feasibility.
3. **Cost and Savings Analyzer** — estimates monthly savings, annual savings, payback period, and demand coverage using Indian rupee (`₹`) formatting. Only matched self-consumed energy counts as savings.
4. **Polynomial Generation Predictor** — models solar power as `P(t) = at² + bt + c` with interactive sliders, computing discriminant, roots (`np.roots()`), peak time (`-b / 2a`), peak power (`np.polyval()`), and daily energy via numerical trapezoidal integration.
5. **Mathematical Analysis (Linear Algebra)** — loads `solar_data.csv` (or a user-uploaded CSV) via Pandas, builds the Vandermonde-style design matrix `A = [t², t, 1]`, solves the least-squares system `A × X ≈ B` using `numpy.linalg.lstsq()`, computes Mean Squared Error (MSE), and plots Actual vs Predicted power.
6. **Root Transformation Lab** — demonstrates equation formation from roots (`np.poly()`), shifting, scaling, negation, and reciprocal root transformations with zero-root error handling.

---

## Key Mathematical Formulas

| Module | Formula |
| --- | --- |
| Installed Capacity (kW) | `(Number of Panels × Panel Wattage) / 1000` |
| Daily Generation (kWh) | `Capacity × Peak Sun Hours × Performance Ratio` |
| Monthly Generation (kWh) | `Daily Generation × 30` |
| Annual Generation (kWh) | `Daily Generation × 365` |
| Required Capacity (kW) | `Daily Consumption / (Peak Sun Hours × Performance Ratio)` |
| Required Panels | `ceil((Required Capacity × 1000) / Panel Wattage)` |
| Required Roof Area (m²) | `Required Panels × Area per Panel` |
| Max Panels on Roof | `floor(Available Rooftop Area / Area per Panel)` |
| Self-Consumed Energy (kWh/day) | `min(Daily Generation, Daily Consumption)` |
| Monthly / Annual Savings (₹) | `Self-Consumed Energy × Tariff × 30 (or 365)` |
| Payback Period (years) | `Installation Cost / Annual Savings` |
| Quadratic Solar Model | `P(t) = at² + bt + c`, Peak time `t = -b / (2a)` |
| Linear Algebra Least Squares | `A × X ≈ B` where `A = [t², t, 1]`, `X = [a, b, c]ᵀ`, `B = P` |

> **Note on the sample polynomial:** For `P(t) = -0.1t² + 2.4t - 9.9`, peak generation is exactly **4.5 kW at 12:00 PM**, and the exact algebraic roots from `numpy.roots()` are **5.29 h (5:18 AM)** and **18.71 h (6:42 PM)**. If you want exact 6:00 AM and 6:00 PM roots with a 4.5 kW peak, use `a = -0.125`, `b = 3.0`, `c = -13.5`.

---

## Default Test Results

| Input | Default Value |
| --- | --- |
| Number of solar panels | `10` |
| Individual panel wattage | `500 W` |
| Peak sun hours per day | `5` |
| Performance ratio | `0.80` |
| Daily electricity consumption | `25 kWh` |
| Electricity tariff | `₹8/kWh` |
| Installation cost | `₹2,50,000` |
| Available rooftop area | `50 m²` |
| Area per panel | `2.5 m²` |

| Metric | Expected Result |
| --- | --- |
| Installed Capacity | `5 kW` |
| Daily Generation | `20 kWh` |
| Monthly Generation | `600 kWh` |
| Annual Generation | `7,300 kWh` |
| Required Capacity | `6.25 kW` |
| Required Panels | `13 panels` |
| Required Rooftop Area | `32.5 m²` |
| Max Panels on Roof | `20 panels` |
| Monthly Savings | `₹4,800` |
| Annual Savings | `₹58,400` |
| Payback Period | `4.28 years` |
| Demand Covered | `80.0%` |

---

## Installation & Execution

1. Open a terminal inside the `SolarOpt` folder:
   ```bash
   cd SolarOpt
   ```

2. (Recommended) Create and activate a virtual environment:
   ```bash
   python -m venv .venv
   # Windows PowerShell
   .venv\Scripts\Activate.ps1
   # macOS / Linux
   source .venv/bin/activate
   ```

3. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

4. Run the Streamlit website:
   ```bash
   streamlit run app.py
   ```
   *(If PowerShell says `streamlit is not recognized`, either activate `.venv` first with `.venv\Scripts\Activate.ps1`, or run directly using `.\.venv\Scripts\python.exe -m streamlit run app.py`.)*

5. Open the local URL shown in the terminal (usually `http://localhost:8501`).

---

## Disclaimer

All financial savings and payback values are simplified estimates for educational purposes. Excess solar generation is not counted toward savings, and maintenance costs, financing, government subsidies, net metering, and seasonal weather variations are excluded.

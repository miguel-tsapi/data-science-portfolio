
"""
05_advanced_forecasting.py

Advanced Forecasting
Project 02 - Sales Forecasting
"""

from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from statsmodels.tsa.holtwinters import (
    SimpleExpSmoothing,
    Holt,
    ExponentialSmoothing
)


# ============================================================
# 1. PROJECT CONFIGURATION
# ============================================================

PROJECT_DIR = Path(__file__).resolve().parents[1]

RAW_DIR = PROJECT_DIR / "data" / "raw"

FIGURES_DIR = PROJECT_DIR / "outputs" / "figures"
TABLES_DIR = PROJECT_DIR / "outputs" / "tables"

FIGURES_DIR.mkdir(parents=True, exist_ok=True)
TABLES_DIR.mkdir(parents=True, exist_ok=True)


# Forecasting configuration

TARGET_STORE = 45
TARGET_FAMILY = "GROCERY I"

TRAIN_END = pd.Timestamp("2017-07-30")

VALIDATION_START = pd.Timestamp("2017-07-31")
VALIDATION_END = pd.Timestamp("2017-08-15")

FORECAST_HORIZON = 16

SEASONAL_PERIOD = 7


# Professional visualization settings

sns.set_theme(
    style="whitegrid",
    context="notebook",
    palette="deep"
)

plt.rcParams.update({
    "figure.figsize": (13, 6),
    "figure.dpi": 120,
    "savefig.dpi": 300,
    "axes.titlesize": 15,
    "axes.titleweight": "bold",
    "axes.labelsize": 11,
    "legend.fontsize": 10,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "grid.alpha": 0.25
})



# ============================================================
# 2. LOAD TRAINING DATA
# ============================================================

print("=" * 65)
print("1. LOADING TRAINING DATA")
print("=" * 65)

train = pd.read_csv(
    RAW_DIR / "train.csv",
    parse_dates=["date"]
)

print(f"Training dataset shape: {train.shape}")


# ============================================================
# 3. SELECT TARGET TIME SERIES
# ============================================================

print("\n" + "=" * 65)
print("2. SELECTING TARGET TIME SERIES")
print("=" * 65)

series_data = train.loc[
    (train["store_nbr"] == TARGET_STORE) &
    (train["family"] == TARGET_FAMILY),
    ["date", "sales"]
].copy()

series_data = (
    series_data
    .groupby("date", as_index=False)["sales"]
    .sum()
    .sort_values("date")
)

print(f"Selected store: {TARGET_STORE}")
print(f"Selected family: {TARGET_FAMILY}")
print(f"Observed dates: {len(series_data)}")


# ============================================================
# 4. BUILD COMPLETE DAILY TIME SERIES
# ============================================================

print("\n" + "=" * 65)
print("3. BUILDING COMPLETE DAILY TIME SERIES")
print("=" * 65)

full_calendar = pd.date_range(
    start=series_data["date"].min(),
    end=VALIDATION_END,
    freq="D"
)

series = (
    series_data
    .set_index("date")
    .reindex(full_calendar)
    .rename_axis("date")
)

series.index.name = "date"

print(f"Calendar observations: {len(series)}")
print(f"Missing observations: {series['sales'].isna().sum()}")


# ============================================================
# 5. CHRONOLOGICAL TRAIN / VALIDATION SPLIT
# ============================================================

print("\n" + "=" * 65)
print("4. CHRONOLOGICAL TRAIN / VALIDATION SPLIT")
print("=" * 65)

train_series = series.loc[
    series.index <= TRAIN_END,
    "sales"
].copy()

validation_series = series.loc[
    series.index.to_series().between(
        VALIDATION_START,
        VALIDATION_END
    ).values,
    "sales"
].copy()

print(f"Training observations: {len(train_series)}")
print(f"Validation observations: {len(validation_series)}")

print(
    "Missing training observations:",
    train_series.isna().sum()
)

print(
    "Missing validation observations:",
    validation_series.isna().sum()
)



# ============================================================
# 6. HANDLE MISSING TRAINING OBSERVATIONS
# ============================================================

print("\n" + "=" * 65)
print("5. HANDLING MISSING TRAINING OBSERVATIONS")
print("=" * 65)

# Preserve original training observations
train_series_original = train_series.copy()

# Apply time-based linear interpolation
train_series = train_series.interpolate(
    method="time",
    limit_area="inside"
)

if train_series.isna().any():
    raise ValueError(
        "Missing values remain in the training series."
    )

print(
    "Missing values before interpolation:",
    train_series_original.isna().sum()
)

print(
    "Missing values after interpolation:",
    train_series.isna().sum()
)

print(
    "Training series ready for advanced forecasting."
)



# ============================================================
# 7. SIMPLE EXPONENTIAL SMOOTHING
# ============================================================

print("\n" + "=" * 65)
print("6. SIMPLE EXPONENTIAL SMOOTHING")
print("=" * 65)

ses_model = SimpleExpSmoothing(
    train_series,
    initialization_method="estimated"
)

ses_fit = ses_model.fit(
    optimized=True
)

ses_predictions = ses_fit.forecast(
    FORECAST_HORIZON
)

print(f"Smoothing level (alpha): {ses_fit.params['smoothing_level']:.4f}")
print("\nSES forecasts:")
print(ses_predictions)


# ============================================================
# 8. HOLT'S LINEAR TREND
# ============================================================

print("\n" + "=" * 65)
print("7. HOLT'S LINEAR TREND")
print("=" * 65)

holt_model = Holt(
    train_series,
    initialization_method="estimated"
)

holt_fit = holt_model.fit(
    optimized=True
)

holt_predictions = holt_fit.forecast(
    FORECAST_HORIZON
)

print(f"Level smoothing (alpha): {holt_fit.params['smoothing_level']:.4f}")
print(f"Trend smoothing (beta): {holt_fit.params['smoothing_trend']:.4f}")

print("\nHolt forecasts:")
print(holt_predictions)


# ============================================================
# 9. HOLT-WINTERS EXPONENTIAL SMOOTHING
# ============================================================

print("\n" + "=" * 65)
print("8. HOLT-WINTERS EXPONENTIAL SMOOTHING")
print("=" * 65)

holt_winters_model = ExponentialSmoothing(
    train_series,
    trend="add",
    seasonal="add",
    seasonal_periods=SEASONAL_PERIOD,
    initialization_method="estimated"
)

holt_winters_fit = holt_winters_model.fit(
    optimized=True
)

holt_winters_predictions = holt_winters_fit.forecast(
    FORECAST_HORIZON
)

print(
    "Level smoothing (alpha):",
    f"{holt_winters_fit.params['smoothing_level']:.4f}"
)

print(
    "Trend smoothing (beta):",
    f"{holt_winters_fit.params['smoothing_trend']:.4f}"
)

print(
    "Seasonal smoothing (gamma):",
    f"{holt_winters_fit.params['smoothing_seasonal']:.4f}"
)

print("\nHolt-Winters forecasts:")
print(holt_winters_predictions)



# ============================================================
# 10. BUILD ADVANCED FORECAST DATAFRAME
# ============================================================

print("\n" + "=" * 65)
print("9. BUILDING ADVANCED FORECAST DATAFRAME")
print("=" * 65)

advanced_forecasts = pd.DataFrame({
    "date": validation_series.index,
    "actual_sales": validation_series.to_numpy(dtype=float),
    "ses_forecast": ses_predictions.to_numpy(dtype=float),
    "holt_forecast": holt_predictions.to_numpy(dtype=float),
    "holt_winters_forecast": holt_winters_predictions.to_numpy(dtype=float)
})

print("\nAdvanced forecast results:")

print(
    advanced_forecasts.to_string(
        index=False,
        formatters={
            "actual_sales": "{:,.2f}".format,
            "ses_forecast": "{:,.2f}".format,
            "holt_forecast": "{:,.2f}".format,
            "holt_winters_forecast": "{:,.2f}".format
        }
    )
)


# Check forecast validity

forecast_columns = [
    "ses_forecast",
    "holt_forecast",
    "holt_winters_forecast"
]

if advanced_forecasts[forecast_columns].isna().any().any():
    raise ValueError("Missing values detected in advanced forecasts.")

if not np.isfinite(
    advanced_forecasts[forecast_columns].to_numpy()
).all():
    raise ValueError("Non-finite values detected in advanced forecasts.")

print("\nAll advanced forecasts are valid.")



# ============================================================
# 11. SAVE ADVANCED FORECASTS
# ============================================================

print("\n" + "=" * 65)
print("10. SAVING ADVANCED FORECASTS")
print("=" * 65)

forecast_path = (
    TABLES_DIR / "advanced_forecasts_store45_grocery_i.csv"
)

advanced_forecasts.to_csv(
    forecast_path,
    index=False
)

print(f"Advanced forecasts saved to: {forecast_path}")

print("\nAdvanced forecasting completed successfully.")

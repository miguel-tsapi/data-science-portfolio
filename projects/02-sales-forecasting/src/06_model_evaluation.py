# =============================================================================
# 1. IMPORTS AND CONFIGURATION
# =============================================================================

from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns


# -----------------------------------------------------------------------------
# Project paths
# -----------------------------------------------------------------------------

PROJECT_DIR = Path(__file__).resolve().parents[1]

TABLES_DIR = PROJECT_DIR / "outputs" / "tables"
FIGURES_DIR = PROJECT_DIR / "outputs" / "figures"

TABLES_DIR.mkdir(parents=True, exist_ok=True)
FIGURES_DIR.mkdir(parents=True, exist_ok=True)


# -----------------------------------------------------------------------------
# Input files
# -----------------------------------------------------------------------------

BASELINE_FILE = TABLES_DIR / "baseline_forecasts_store45_grocery_i.csv"

ADVANCED_FILE = TABLES_DIR / "advanced_forecasts_store45_grocery_i.csv"


# -----------------------------------------------------------------------------
# Visualization settings
# -----------------------------------------------------------------------------

sns.set_theme(
    style="whitegrid",
    context="notebook",
    palette="deep"
)

plt.rcParams.update({
    "figure.figsize": (12, 6),
    "figure.dpi": 120,
    "savefig.dpi": 300,
    "axes.titlesize": 15,
    "axes.labelsize": 12,
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
    "legend.fontsize": 10,
    "font.family": "sans-serif",
    "axes.spines.top": False,
    "axes.spines.right": False
})


print("Project directory:", PROJECT_DIR)
print("Baseline file:", BASELINE_FILE)
print("Advanced file:", ADVANCED_FILE)

print("\nConfiguration completed successfully.")


# =============================================================================
# 2. LOAD AND VALIDATE FORECAST DATA
# =============================================================================

# -----------------------------------------------------------------------------
# Load forecast datasets
# -----------------------------------------------------------------------------

baseline_df = pd.read_csv(
    BASELINE_FILE,
    parse_dates=["date"]
)

advanced_df = pd.read_csv(
    ADVANCED_FILE,
    parse_dates=["date"]
)


# -----------------------------------------------------------------------------
# Expected columns
# -----------------------------------------------------------------------------

baseline_columns = [
    "date",
    "actual_sales",
    "naive_forecast",
    "seasonal_naive_forecast",
    "moving_average_forecast"
]

advanced_columns = [
    "date",
    "actual_sales",
    "ses_forecast",
    "holt_forecast",
    "holt_winters_forecast"
]


# -----------------------------------------------------------------------------
# Validate columns
# -----------------------------------------------------------------------------

missing_baseline = set(baseline_columns) - set(baseline_df.columns)
missing_advanced = set(advanced_columns) - set(advanced_df.columns)

if missing_baseline:
    raise ValueError(
        f"Missing columns in baseline dataset: {missing_baseline}"
    )

if missing_advanced:
    raise ValueError(
        f"Missing columns in advanced dataset: {missing_advanced}"
    )


# -----------------------------------------------------------------------------
# Validate number of observations
# -----------------------------------------------------------------------------

EXPECTED_HORIZON = 16

if len(baseline_df) != EXPECTED_HORIZON:
    raise ValueError(
        f"Expected {EXPECTED_HORIZON} baseline observations, "
        f"but found {len(baseline_df)}."
    )

if len(advanced_df) != EXPECTED_HORIZON:
    raise ValueError(
        f"Expected {EXPECTED_HORIZON} advanced observations, "
        f"but found {len(advanced_df)}."
    )


# -----------------------------------------------------------------------------
# Validate dates and actual sales
# -----------------------------------------------------------------------------

baseline_df = baseline_df.sort_values("date").reset_index(drop=True)
advanced_df = advanced_df.sort_values("date").reset_index(drop=True)

if not baseline_df["date"].equals(advanced_df["date"]):
    raise ValueError("The validation dates do not match.")

if not np.allclose(
    baseline_df["actual_sales"],
    advanced_df["actual_sales"],
    rtol=0,
    atol=0
):
    raise ValueError(
        "Actual sales values differ between the two datasets."
    )


# -----------------------------------------------------------------------------
# Display validation results
# -----------------------------------------------------------------------------

print("\nBASELINE DATASET")
print("-" * 60)
print("Shape:", baseline_df.shape)
print("Columns:", baseline_df.columns.tolist())

print("\nADVANCED DATASET")
print("-" * 60)
print("Shape:", advanced_df.shape)
print("Columns:", advanced_df.columns.tolist())

print("\nVALIDATION PERIOD")
print("-" * 60)
print("Start date:", baseline_df["date"].min().date())
print("End date:", baseline_df["date"].max().date())
print("Number of observations:", EXPECTED_HORIZON)

print("\nActual sales consistency: PASSED")
print("Date consistency: PASSED")
print("Dataset validation completed successfully.")


# =============================================================================
# 3. COMBINE ALL MODEL FORECASTS
# =============================================================================

# -----------------------------------------------------------------------------
# Build a unified forecast dataset
# -----------------------------------------------------------------------------

all_forecasts = pd.DataFrame({
    "date": baseline_df["date"],
    "actual_sales": baseline_df["actual_sales"],

    # Baseline models
    "naive_forecast": baseline_df["naive_forecast"],
    "seasonal_naive_forecast": baseline_df["seasonal_naive_forecast"],
    "moving_average_forecast": baseline_df["moving_average_forecast"],

    # Advanced models
    "ses_forecast": advanced_df["ses_forecast"],
    "holt_forecast": advanced_df["holt_forecast"],
    "holt_winters_forecast": advanced_df["holt_winters_forecast"]
})


# -----------------------------------------------------------------------------
# Validate the unified dataset
# -----------------------------------------------------------------------------

forecast_columns = [
    "naive_forecast",
    "seasonal_naive_forecast",
    "moving_average_forecast",
    "ses_forecast",
    "holt_forecast",
    "holt_winters_forecast"
]

if all_forecasts[forecast_columns].isnull().any().any():
    raise ValueError("Missing forecast values detected.")

if not np.isfinite(
    all_forecasts[forecast_columns].to_numpy(dtype=float)
).all():
    raise ValueError("Infinite forecast values detected.")

if all_forecasts["actual_sales"].isnull().any():
    raise ValueError("Missing actual sales values detected.")

if not np.isfinite(
    all_forecasts["actual_sales"].to_numpy(dtype=float)
).all():
    raise ValueError("Infinite actual sales values detected.")


# -----------------------------------------------------------------------------
# Save unified forecasts
# -----------------------------------------------------------------------------

combined_forecasts_path = (
    TABLES_DIR / "all_model_forecasts_store45_grocery_i.csv"
)

all_forecasts.to_csv(
    combined_forecasts_path,
    index=False
)


# -----------------------------------------------------------------------------
# Display results
# -----------------------------------------------------------------------------

print("\nUNIFIED FORECAST DATASET")
print("-" * 60)

print("Shape:", all_forecasts.shape)
print("Number of models:", len(forecast_columns))

print("\nForecast columns:")
for column in forecast_columns:
    print("-", column)

print("\nFirst five observations:")
print(all_forecasts.head().to_string(index=False))

print("\nUnified forecasts saved to:")
print(combined_forecasts_path)

print("\nAll forecast values validated successfully.")


# =============================================================================
# 4. CALCULATE MODEL PERFORMANCE METRICS
# =============================================================================

# -----------------------------------------------------------------------------
# Define evaluation metrics
# -----------------------------------------------------------------------------

def calculate_metrics(actual, predicted):
    """
    Calculate MAE, RMSE and WAPE for a forecasting model.
    """

    actual = np.asarray(actual, dtype=float)
    predicted = np.asarray(predicted, dtype=float)

    errors = actual - predicted

    mae = np.mean(np.abs(errors))

    rmse = np.sqrt(np.mean(errors ** 2))

    total_actual = np.sum(np.abs(actual))

    if total_actual == 0:
        raise ValueError(
            "WAPE cannot be calculated because total actual sales are zero."
        )

    wape = (
        np.sum(np.abs(errors)) / total_actual
    ) * 100

    return {
        "MAE": mae,
        "RMSE": rmse,
        "WAPE (%)": wape
    }


# -----------------------------------------------------------------------------
# Define models
# -----------------------------------------------------------------------------

models = {
    "Naive": "naive_forecast",
    "Seasonal Naive": "seasonal_naive_forecast",
    "Moving Average": "moving_average_forecast",
    "Simple Exponential Smoothing": "ses_forecast",
    "Holt": "holt_forecast",
    "Holt-Winters": "holt_winters_forecast"
}


# -----------------------------------------------------------------------------
# Calculate metrics for each model
# -----------------------------------------------------------------------------

actual = all_forecasts["actual_sales"]

evaluation_results = []

for model_name, forecast_column in models.items():

    predicted = all_forecasts[forecast_column]

    metrics = calculate_metrics(actual, predicted)

    evaluation_results.append({
        "Model": model_name,
        **metrics
    })


# -----------------------------------------------------------------------------
# Create and rank performance table
# -----------------------------------------------------------------------------

performance_df = pd.DataFrame(evaluation_results)

performance_df = performance_df.sort_values(
    by="WAPE (%)",
    ascending=True
).reset_index(drop=True)

performance_df.insert(
    0,
    "Rank",
    range(1, len(performance_df) + 1)
)


# -----------------------------------------------------------------------------
# Save evaluation results
# -----------------------------------------------------------------------------

performance_path = TABLES_DIR / "final_model_comparison.csv"

performance_df.to_csv(
    performance_path,
    index=False
)


# -----------------------------------------------------------------------------
# Display results
# -----------------------------------------------------------------------------

print("\nFINAL MODEL PERFORMANCE COMPARISON")
print("=" * 75)

print(
    performance_df.to_string(
        index=False,
        formatters={
            "MAE": "{:,.2f}".format,
            "RMSE": "{:,.2f}".format,
            "WAPE (%)": "{:.2f}".format
        }
    )
)

print("\nBest model according to WAPE:")
print(performance_df.iloc[0]["Model"])

print("\nEvaluation results saved to:")
print(performance_path)

print("\nModel evaluation completed successfully.")


# =============================================================================
# 5. VISUALIZE MODEL PERFORMANCE
# =============================================================================

# -----------------------------------------------------------------------------
# 5.1 Actual sales vs all model forecasts
# -----------------------------------------------------------------------------

fig, ax = plt.subplots(figsize=(15, 7))

# Actual sales
ax.plot(
    all_forecasts["date"],
    all_forecasts["actual_sales"],
    label="Actual Sales",
    color="black",
    linewidth=2.8,
    marker="o",
    markersize=5,
    zorder=10
)

# Forecasts
forecast_styles = {
    "Naive": {
        "column": "naive_forecast",
        "linestyle": "--"
    },
    "Seasonal Naive": {
        "column": "seasonal_naive_forecast",
        "linestyle": "--"
    },
    "Moving Average": {
        "column": "moving_average_forecast",
        "linestyle": "--"
    },
    "Simple Exponential Smoothing": {
        "column": "ses_forecast",
        "linestyle": "-."
    },
    "Holt": {
        "column": "holt_forecast",
        "linestyle": "-."
    },
    "Holt-Winters": {
        "column": "holt_winters_forecast",
        "linestyle": "-"
    }
}

for model_name, style in forecast_styles.items():

    ax.plot(
        all_forecasts["date"],
        all_forecasts[style["column"]],
        label=model_name,
        linewidth=1.8,
        linestyle=style["linestyle"],
        marker=".",
        markersize=5,
        alpha=0.85
    )

ax.set_title(
    "Actual Sales vs Forecasts — Store 45, GROCERY I",
    fontweight="bold",
    pad=15
)

ax.set_xlabel("Date")
ax.set_ylabel("Daily Sales")

ax.legend(
    loc="upper left",
    bbox_to_anchor=(1.01, 1),
    frameon=False
)

ax.grid(
    axis="y",
    alpha=0.3
)

fig.autofmt_xdate()
plt.tight_layout()

forecast_comparison_path = (
    FIGURES_DIR / "08_all_model_forecast_comparison.png"
)

plt.savefig(
    forecast_comparison_path,
    bbox_inches="tight"
)

plt.show()
plt.close()


# -----------------------------------------------------------------------------
# 5.2 Compare model performance metrics
# -----------------------------------------------------------------------------

metrics_to_plot = [
    ("MAE", "MAE", "Mean Absolute Error"),
    ("RMSE", "RMSE", "Root Mean Squared Error"),
    ("WAPE (%)", "WAPE (%)", "Weighted Absolute Percentage Error")
]

fig, axes = plt.subplots(
    nrows=1,
    ncols=3,
    figsize=(18, 7)
)

for ax, (column, label, title) in zip(axes, metrics_to_plot):

    plot_data = performance_df.sort_values(
        by=column,
        ascending=True
    )

    bars = ax.barh(
        plot_data["Model"],
        plot_data[column],
        alpha=0.85
    )

    ax.set_title(
        title,
        fontweight="bold",
        pad=12
    )

    ax.set_xlabel(label)
    ax.set_ylabel("")

    ax.grid(
        axis="x",
        alpha=0.3
    )

    ax.set_axisbelow(True)

    for bar in bars:

        value = bar.get_width()

        ax.annotate(
            f"{value:,.2f}",
            xy=(value, bar.get_y() + bar.get_height() / 2),
            xytext=(5, 0),
            textcoords="offset points",
            va="center",
            fontsize=8
        )

fig.suptitle(
    "Forecasting Models — Performance Comparison",
    fontsize=17,
    fontweight="bold",
    y=1.02
)

plt.tight_layout()

performance_comparison_path = (
    FIGURES_DIR / "09_final_model_performance.png"
)

plt.savefig(
    performance_comparison_path,
    bbox_inches="tight"
)

plt.show()
plt.close()


# -----------------------------------------------------------------------------
# Display saved figures
# -----------------------------------------------------------------------------

print("\nVISUALIZATIONS SAVED")
print("-" * 60)

print("Forecast comparison:")
print(forecast_comparison_path)

print("\nPerformance comparison:")
print(performance_comparison_path)

print("\nAll visualizations generated successfully.")
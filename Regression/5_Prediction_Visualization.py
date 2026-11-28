import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt
import seaborn as sns

from pathlib import Path
from matplotlib.ticker import FuncFormatter


BASE_DIR = Path(__file__).resolve().parent

DATA_DIR = BASE_DIR / "Data"
RESULTS_DIR = BASE_DIR / "Results"
PLOTS_DIR = RESULTS_DIR / "Plots"

PREDICTIONS_PATH = RESULTS_DIR / "actual_vs_predicted.csv"
TRAIN_PATH = DATA_DIR / "train_preprocessed.csv"
MODEL_PATH = BASE_DIR / "linear_regression_model.pkl"

DROP_COLS = ["Price", "Price_log"]

# Format axis values as 500K, 1.5M, ...
def format_price(value, _=None):
    if abs(value) >= 1_000_000:
        return f"{value / 1_000_000:.1f}M"
    if abs(value) >= 1_000:
        return f"{value / 1_000:.0f}K"
    return f"{value:.0f}"


PRICE_FORMAT = FuncFormatter(format_price)


def save_plot(filename):
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / filename, dpi=150)
    plt.show()
    plt.close()


def plot_actual_vs_predicted(results):
    plt.figure(figsize=(8, 8))
    sns.scatterplot(data=results, x="Actual", y="Predicted",
                    alpha=0.4, s=20)

    low = results[["Actual", "Predicted"]].min().min()
    high = results[["Actual", "Predicted"]].max().max()
    plt.plot([low, high], [low, high], "r--", label="Perfect Prediction")

    plt.title("Actual vs Predicted House Prices")
    plt.xlabel("Actual Price")
    plt.ylabel("Predicted Price")
    plt.gca().xaxis.set_major_formatter(PRICE_FORMAT)
    plt.gca().yaxis.set_major_formatter(PRICE_FORMAT)
    plt.legend()
    save_plot("1_actual_vs_predicted.png")


def plot_residuals(results):
    plt.figure(figsize=(10, 5))
    sns.scatterplot(data=results, x="Predicted", y="Error",
                    alpha=0.4, s=20)
    plt.axhline(0, color="red", linestyle="--")

    plt.title("Residuals vs Predicted Prices")
    plt.xlabel("Predicted Price")
    plt.ylabel("Error (Actual - Predicted)")
    plt.gca().xaxis.set_major_formatter(PRICE_FORMAT)
    plt.gca().yaxis.set_major_formatter(PRICE_FORMAT)
    save_plot("2_residuals_vs_predicted.png")


def plot_error_distribution(results):
    plt.figure(figsize=(10, 5))
    sns.histplot(results["Error"], bins=50, kde=True)
    plt.axvline(0, color="red", linestyle="--", label="Zero Error")
    plt.axvline(results["Error"].median(), color="green",
                label="Median Error")

    plt.title("Distribution of Prediction Errors")
    plt.xlabel("Error (Actual - Predicted)")
    plt.ylabel("Frequency")
    plt.gca().xaxis.set_major_formatter(PRICE_FORMAT)
    plt.legend()
    save_plot("3_error_distribution.png")


def plot_sample_comparison(results, sample_size=30):
    sample = results.head(sample_size)
    positions = np.arange(1, len(sample) + 1)

    plt.figure(figsize=(14, 5))
    plt.plot(positions, sample["Actual"], marker="o", label="Actual")
    plt.plot(positions, sample["Predicted"], marker="x", label="Predicted")

    plt.title(f"Actual vs Predicted (First {len(sample)} Test Houses)")
    plt.xlabel("House Number")
    plt.ylabel("Price")
    plt.gca().yaxis.set_major_formatter(PRICE_FORMAT)
    plt.legend()
    save_plot("4_sample_comparison.png")


def plot_error_by_price_range(results):
    data = results.copy()

    # Split houses into 4 equal-sized groups based on the actual price.
    data["Price Range"] = pd.qcut(
        data["Actual"], q=4,
        labels=["Low", "Mid-Low", "Mid-High", "High"]
    )
    data["Absolute % Error"] = (
        data["Error"].abs() / data["Actual"] * 100
    )

    summary = data.groupby(
        "Price Range", observed=False
    )["Absolute % Error"].median()

    plt.figure(figsize=(9, 5))
    ax = sns.barplot(x=summary.index.astype(str), y=summary.values)
    ax.bar_label(ax.containers[0], fmt="%.1f%%")

    plt.title("Median Absolute % Error by Price Range")
    plt.xlabel("Actual Price Range")
    plt.ylabel("Median Absolute Error (%)")
    save_plot("5_error_by_price_range.png")


def plot_feature_coefficients(model, feature_names, top_n=15):
    coefficients = pd.Series(model.coef_, index=feature_names)

    top = coefficients.abs().sort_values(ascending=False).head(top_n).index
    values = coefficients[top].sort_values()
    colors = ["tomato" if v < 0 else "steelblue" for v in values]

    plt.figure(figsize=(10, 7))
    plt.barh(values.index, values.values, color=colors)
    plt.axvline(0, color="black", linewidth=0.8)

    plt.title(f"Top {len(values)} Model Coefficients (Log Price)")
    plt.xlabel("Coefficient (per 1 standard deviation)")
    plt.ylabel("Feature")
    save_plot("6_feature_coefficients.png")


def main():
    # 1) Check that the previous steps were executed.
    required_files = [PREDICTIONS_PATH, TRAIN_PATH, MODEL_PATH]

    for path in required_files:
        if not path.exists():
            raise SystemExit(
                f"{path.name} not found. Run files 2, 3 and 4 first."
            )

    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid")

    # 2) Load the test predictions saved by file 4.
    results = pd.read_csv(PREDICTIONS_PATH)

    # 3) Load the model and the feature names (same order as training).
    model = joblib.load(MODEL_PATH)
    feature_names = (
        pd.read_csv(TRAIN_PATH, nrows=0)
        .drop(columns=DROP_COLS)
        .columns
    )

    # 4) Create and save the plots.
    plot_actual_vs_predicted(results)
    plot_residuals(results)
    plot_error_distribution(results)
    plot_sample_comparison(results)
    plot_error_by_price_range(results)
    plot_feature_coefficients(model, feature_names)

    # 5) Print a short summary to support the plots.
    absolute_error = results["Error"].abs()
    under_predicted = (results["Error"] > 0).mean() * 100

    print("\n========== Prediction Summary ==========\n")
    print(f"Test houses            : {len(results):,}")
    print(f"Mean Absolute Error    : {absolute_error.mean():,.0f}")
    print(f"Median Absolute Error  : {absolute_error.median():,.0f}")
    print(f"Under-predicted houses : {under_predicted:.1f}%")

    print("\nVisualization completed successfully.")
    print("Plots saved in:", PLOTS_DIR)


if __name__ == "__main__":
    main()
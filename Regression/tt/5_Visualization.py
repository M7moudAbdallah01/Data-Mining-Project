import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from pathlib import Path
from matplotlib.ticker import FuncFormatter


BASE_DIR = Path(__file__).resolve().parent

RESULTS_DIR = BASE_DIR / "Results"
MODELS_DIR = BASE_DIR / "Models"
PLOTS_DIR = RESULTS_DIR / "Plots"

PREDICTIONS_PATH = RESULTS_DIR / "actual_vs_predicted.csv"
METRICS_PATH = RESULTS_DIR / "evaluation_metrics.csv"

MODEL_COLUMNS = {
    "Multiple Linear Regression": "multiple_linear_regression_prediction",
    "Random Forest Regression": "random_forest_regression_prediction"
}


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

    for model_name, column in MODEL_COLUMNS.items():

        plt.figure(figsize=(8, 8))

        sns.scatterplot(
            x=results["Actual"],
            y=results[column],
            alpha=0.4,
            s=20
        )

        low = min(results["Actual"].min(), results[column].min())
        high = max(results["Actual"].max(), results[column].max())

        plt.plot(
            [low, high],
            [low, high],
            "r--",
            label="Perfect Prediction"
        )

        plt.title(f"Actual vs Predicted - {model_name}")
        plt.xlabel("Actual Price")
        plt.ylabel("Predicted Price")

        plt.gca().xaxis.set_major_formatter(PRICE_FORMAT)
        plt.gca().yaxis.set_major_formatter(PRICE_FORMAT)

        plt.legend()

        filename = model_name.lower().replace(" ", "_")
        save_plot(f"1_actual_vs_predicted_{filename}.png")


def plot_residuals(results):

    for model_name, column in MODEL_COLUMNS.items():

        error = results["Actual"] - results[column]

        plt.figure(figsize=(10, 5))

        sns.scatterplot(
            x=results[column],
            y=error,
            alpha=0.4,
            s=20
        )

        plt.axhline(0, color="red", linestyle="--")

        plt.title(f"Residuals vs Predicted - {model_name}")
        plt.xlabel("Predicted Price")
        plt.ylabel("Error (Actual - Predicted)")

        plt.gca().xaxis.set_major_formatter(PRICE_FORMAT)
        plt.gca().yaxis.set_major_formatter(PRICE_FORMAT)

        filename = model_name.lower().replace(" ", "_")
        save_plot(f"2_residuals_{filename}.png")


def plot_error_distribution(results):

    plt.figure(figsize=(10, 5))

    for model_name, column in MODEL_COLUMNS.items():

        error = results["Actual"] - results[column]

        sns.kdeplot(
            error,
            label=model_name,
            fill=False
        )

    plt.axvline(0, color="red", linestyle="--", label="Zero Error")

    plt.title("Prediction Error Distribution")
    plt.xlabel("Error (Actual - Predicted)")
    plt.ylabel("Density")

    plt.gca().xaxis.set_major_formatter(PRICE_FORMAT)

    plt.legend()

    save_plot("3_error_distribution.png")


def plot_sample_comparison(results, sample_size=30):

    sample = results.head(sample_size)

    positions = np.arange(1, len(sample) + 1)

    plt.figure(figsize=(14, 6))

    plt.plot(
        positions,
        sample["Actual"],
        marker="o",
        label="Actual"
    )

    for model_name, column in MODEL_COLUMNS.items():

        plt.plot(
            positions,
            sample[column],
            marker="x",
            label=model_name
        )

    plt.title(f"Actual vs Predicted - First {len(sample)} Houses")
    plt.xlabel("House Number")
    plt.ylabel("Price")

    plt.gca().yaxis.set_major_formatter(PRICE_FORMAT)

    plt.legend()

    save_plot("4_sample_comparison.png")


def plot_error_by_price_range(results):

    data = results.copy()

    data["Price Range"] = pd.qcut(
        data["Actual"],
        q=4,
        labels=["Low", "Mid-Low", "Mid-High", "High"]
    )

    for model_name, column in MODEL_COLUMNS.items():

        data["Absolute % Error"] = (
            (data["Actual"] - data[column]).abs()
            / data["Actual"] * 100
        )

        summary = data.groupby(
            "Price Range",
            observed=False
        )["Absolute % Error"].median()

        plt.figure(figsize=(9, 5))

        ax = sns.barplot(
            x=summary.index.astype(str),
            y=summary.values
        )

        ax.bar_label(
            ax.containers[0],
            fmt="%.1f%%"
        )

        plt.title(f"Median Absolute % Error - {model_name}")
        plt.xlabel("Actual Price Range")
        plt.ylabel("Median Absolute Error (%)")

        filename = model_name.lower().replace(" ", "_")
        save_plot(f"5_error_by_price_range_{filename}.png")


def plot_model_comparison(metrics):

    # RMSE Comparison
    plt.figure(figsize=(9, 5))

    ax = sns.barplot(
        data=metrics,
        x="Model",
        y="RMSE"
    )

    ax.bar_label(
        ax.containers[0],
        fmt="%.0f"
    )

    plt.title("RMSE Comparison")
    plt.xlabel("Model")
    plt.ylabel("RMSE")

    plt.xticks(rotation=10)

    save_plot("6_rmse_comparison.png")

    # R2 Comparison
    plt.figure(figsize=(9, 5))

    ax = sns.barplot(
        data=metrics,
        x="Model",
        y="R2_Score"
    )

    ax.bar_label(
        ax.containers[0],
        fmt="%.4f"
    )

    plt.title("R2 Score Comparison")
    plt.xlabel("Model")
    plt.ylabel("R2 Score")

    plt.ylim(0, 1)

    plt.xticks(rotation=10)

    save_plot("7_r2_comparison.png")


def main():

    required_files = [
        PREDICTIONS_PATH,
        METRICS_PATH
    ]

    for path in required_files:
        if not path.exists():
            raise SystemExit(
                f"{path.name} not found. Run 4_Evaluation.py first."
            )

    PLOTS_DIR.mkdir(parents=True, exist_ok=True)

    sns.set_theme(style="whitegrid")

    # Load predictions and evaluation metrics
    results = pd.read_csv(PREDICTIONS_PATH)
    metrics = pd.read_csv(METRICS_PATH)

    # Check required prediction columns
    required_columns = ["Actual"] + list(MODEL_COLUMNS.values())

    for column in required_columns:
        if column not in results.columns:
            raise SystemExit(
                f"Column '{column}' not found in actual_vs_predicted.csv"
            )

    # Create all visualizations
    plot_actual_vs_predicted(results)

    plot_residuals(results)

    plot_error_distribution(results)

    plot_sample_comparison(results)

    plot_error_by_price_range(results)

    plot_model_comparison(metrics)

    # Print summary
    print("\n========== Prediction Summary ==========\n")

    for model_name, column in MODEL_COLUMNS.items():

        error = (results["Actual"] - results[column]).abs()

        print(model_name)
        print(f"Mean Absolute Error   : {error.mean():,.2f}")
        print(f"Median Absolute Error : {error.median():,.2f}")

        under_predicted = (
            results["Actual"] > results[column]
        ).mean() * 100

        print(f"Under-predicted       : {under_predicted:.2f}%")
        print("-" * 45)

    print("\n========== Model Performance ==========\n")

    with pd.option_context("display.float_format", "{:,.4f}".format):
        print(metrics.to_string(index=False))

    print("\nVisualization completed successfully.")
    print("Plots saved in:", PLOTS_DIR)


if __name__ == "__main__":
    main()
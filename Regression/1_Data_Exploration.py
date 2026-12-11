import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.ticker import StrMethodFormatter
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "Data" / "kc_house_data.csv"
PLOTS_DIR = BASE_DIR / "Results" / "Plots"

TARGET = "price"

pd.set_option("display.float_format", lambda x: f"{x:,.2f}")
pd.set_option("display.max_columns", None)
pd.set_option("display.width", 200)
pd.set_option("display.expand_frame_repr", False)


def print_section(title):
    print("\n" + "=" * 70)
    print(f" {title}")
    print("=" * 70)


def main():

    # 1. Load Dataset
    if not DATA_PATH.exists():
        raise FileNotFoundError(f"Dataset not found: {DATA_PATH}")

    PLOTS_DIR.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(DATA_PATH)

    if TARGET not in df.columns:
        raise ValueError(f"Target column '{TARGET}' was not found.")

    # 2. Dataset Information
    print_section("DATASET INFORMATION")

    print(f"Number of Rows    : {len(df):,}")
    print(f"Number of Columns : {len(df.columns):,}")

    # 3. First Five Rows
    print_section("FIRST FIVE ROWS")

    print(df.head().to_string(
        index=False,
        float_format=lambda x: f"{x:,.2f}"
    ))

    # 4. Data Types
    print_section("DATA TYPES")

    print(df.dtypes.to_string())

    # 5. Missing Values
    print_section("MISSING VALUES")

    missing = df.isnull().sum()
    missing = missing[missing > 0]

    if missing.empty:
        print("No missing values found.")
    else:
        print(missing.to_string())

    # 6. Duplicate Rows
    print_section("DUPLICATE ROWS")

    print(f"Duplicate Rows: {df.duplicated().sum():,}")

    # 7. Statistical Summary
    # Exclude ID and ZIP Code from statistical analysis
    analysis_df = df.drop(
        columns=["id", "zipcode"],
        errors="ignore"
    )

    print_section("STATISTICAL SUMMARY")

    print(analysis_df.describe().T.to_string(
        float_format=lambda x: f"{x:,.2f}"
    ))

    # 8. Target Analysis
    print_section("PRICE STATISTICS")

    print(f"Minimum Price : ${df[TARGET].min():,.2f}")
    print(f"Maximum Price : ${df[TARGET].max():,.2f}")
    print(f"Average Price : ${df[TARGET].mean():,.2f}")
    print(f"Median Price  : ${df[TARGET].median():,.2f}")
    print(f"Price Skewness: {df[TARGET].skew():.3f}")

    # 8.1 Outlier Detection using IQR
    numeric_df = analysis_df.select_dtypes(include="number")

    q1 = numeric_df.quantile(0.25)
    q3 = numeric_df.quantile(0.75)
    iqr = q3 - q1

    outlier_counts = (
        (numeric_df < (q1 - 1.5 * iqr)) |
        (numeric_df > (q3 + 1.5 * iqr))
    ).sum()

    print_section("IQR OUTLIER COUNTS")

    print(
        outlier_counts
        .sort_values(ascending=False)
        .head(12)
        .to_string()
    )

    # 9. Price Distribution
    plt.figure(figsize=(10, 6))

    plt.hist(
        df[TARGET],
        bins=50,
        edgecolor="black"
    )

    plt.title("House Price Distribution")
    plt.xlabel("House Price ($)")
    plt.ylabel("Number of Houses")

    plt.gca().xaxis.set_major_formatter(
        StrMethodFormatter('{x:,.0f}')
    )

    plt.xticks(rotation=20)
    plt.grid(axis="y", alpha=0.3)
    plt.tight_layout()

    plt.savefig(PLOTS_DIR / "price_distribution.png", dpi=150)
    plt.close()

    # 10. Correlation Analysis
    correlations = (
        analysis_df.select_dtypes(include="number")
        .corr()[TARGET]
        .drop(TARGET)
        .sort_values(key=abs, ascending=False)
    )

    print_section("TOP 12 FEATURES CORRELATED WITH PRICE")

    print(correlations.head(12).to_string(
        float_format=lambda x: f"{x:,.4f}"
    ))

    # 11. Correlation Plot
    plt.figure(figsize=(10, 7))

    correlations.head(12).sort_values().plot(
        kind="barh",
        edgecolor="black"
    )

    plt.title("Top 12 Features Correlated with Price")
    plt.xlabel("Correlation")
    plt.ylabel("Features")

    plt.gca().xaxis.set_major_formatter(
        StrMethodFormatter('{x:,.2f}')
    )

    plt.grid(axis="x", alpha=0.3)
    plt.tight_layout()

    plt.savefig(PLOTS_DIR / "price_correlations.png", dpi=150)
    plt.close()

    # 12. Completion
    print_section("EXPLORATION COMPLETED")

    print("Generated Plots:")
    print("- price_distribution.png")
    print("- price_correlations.png")

    print(f"\nSaved in: {PLOTS_DIR}")


if __name__ == "__main__":
    main()

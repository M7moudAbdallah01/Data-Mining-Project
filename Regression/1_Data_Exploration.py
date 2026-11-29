
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

# =========================================================
# CONFIGURATION
# =========================================================

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "Data" / "kc_house_data.csv"
RESULTS_DIR = BASE_DIR / "Results"
PLOTS_DIR = RESULTS_DIR / "Plots"

TARGET = "price"

# Display settings: prevent scientific notation
pd.set_option("display.float_format", lambda x: f"{x:,.2f}")
pd.set_option("display.max_columns", None)
pd.set_option("display.width", 180)
pd.set_option("display.expand_frame_repr", False)
pd.set_option("display.max_colwidth", 30)


def print_section(title):
    print("\n")
    print("=" * 100)
    print(f"  {title}")
    print("=" * 100)


def main():

    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found: {DATA_PATH}\n"
            "Place kc_house_data.csv inside the Data folder."
        )

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)

    # Load dataset
    df = pd.read_csv(DATA_PATH)

    # =====================================================
    # DATASET INFORMATION
    # =====================================================

    print_section("HOUSE SALES IN KING COUNTY - DATA EXPLORATION")

    print(f"\n  Number of Rows    : {len(df):,}")
    print(f"  Number of Columns : {len(df.columns):,}")

    # =====================================================
    # FIRST FIVE ROWS
    # =====================================================

    print_section("FIRST FIVE ROWS")

    print(df.head().to_string(index=False, justify="left"))

    # =====================================================
    # DATA TYPES
    # =====================================================

    print_section("DATA TYPES")

    print(df.dtypes.to_string())

    # =====================================================
    # MISSING VALUES
    # =====================================================

    print_section("MISSING VALUES")

    missing = df.isnull().sum()
    missing = missing[missing > 0]

    if missing.empty:
        print("  No missing values found.")
    else:
        print(missing.to_string())

    # =====================================================
    # DUPLICATES
    # =====================================================

    print_section("DUPLICATE ROWS")

    print(f"  Duplicate Rows: {df.duplicated().sum():,}")

    # =====================================================
    # STATISTICAL SUMMARY
    # =====================================================

    print_section("STATISTICAL SUMMARY")

    print(df.describe().T.to_string())

    # =====================================================
    # TARGET ANALYSIS
    # =====================================================

    if TARGET not in df.columns:
        raise ValueError(
            f"Target column '{TARGET}' was not found."
        )

    print_section("TARGET PRICE STATISTICS")

    print(df[TARGET].describe().to_string())

    print(f"\n  Price Skewness : {df[TARGET].skew():,.3f}")
    print(f"  Minimum Price  : {df[TARGET].min():,.2f}")
    print(f"  Maximum Price  : {df[TARGET].max():,.2f}")
    print(f"  Average Price  : {df[TARGET].mean():,.2f}")

    # =====================================================
    # SAVE EXPLORATION REPORT
    # =====================================================

    report_path = RESULTS_DIR / "data_exploration_report.txt"

    with open(report_path, "w", encoding="utf-8") as report:

        report.write("HOUSE SALES IN KING COUNTY - DATA EXPLORATION\n")
        report.write("=" * 80 + "\n\n")

        report.write(f"Rows: {len(df):,}\n")
        report.write(f"Columns: {len(df.columns):,}\n\n")

        report.write("DATA TYPES\n")
        report.write(df.dtypes.to_string() + "\n\n")

        report.write("MISSING VALUES\n")
        report.write(df.isnull().sum().to_string() + "\n\n")

        report.write("DUPLICATE ROWS\n")
        report.write(f"{df.duplicated().sum():,}\n\n")

        report.write("STATISTICAL SUMMARY\n")
        report.write(df.describe().T.to_string() + "\n\n")

        report.write("TARGET PRICE STATISTICS\n")
        report.write(df[TARGET].describe().to_string() + "\n")

    # =====================================================
    # PRICE DISTRIBUTION
    # =====================================================

    plt.figure(figsize=(11, 6))

    plt.hist(
        df[TARGET],
        bins=50,
        edgecolor="black",
        linewidth=0.7
    )

    plt.title("House Price Distribution", fontsize=15, pad=15)
    plt.xlabel("House Price ($)", fontsize=12, labelpad=10)
    plt.ylabel("Number of Houses", fontsize=12, labelpad=10)

    plt.ticklabel_format(
        style="plain",
        axis="x",
        useOffset=False
    )

    plt.xticks(rotation=20)
    plt.grid(axis="y", alpha=0.25)
    plt.tight_layout()

    plt.savefig(
        PLOTS_DIR / "price_distribution.png",
        dpi=150,
        bbox_inches="tight"
    )

    plt.close()

    # =====================================================
    # CORRELATION ANALYSIS
    # =====================================================

    correlations = (
        df.select_dtypes(include="number")
        .corr()[TARGET]
        .drop(labels=[TARGET], errors="ignore")
    )

    correlations = correlations.reindex(
        correlations.abs().sort_values(ascending=False).index
    )

    correlations.to_csv(
        RESULTS_DIR / "price_correlations.csv",
        header=["correlation"],
        float_format="%.4f"
    )

    # =====================================================
    # CORRELATION PLOT
    # =====================================================

    plt.figure(figsize=(11, 8))

    correlations.head(12).sort_values().plot(
        kind="barh",
        width=0.7
    )

    plt.title(
        "Top Numeric Correlations with Price",
        fontsize=15,
        pad=15
    )

    plt.xlabel("Correlation", fontsize=12, labelpad=10)
    plt.ylabel("Features", fontsize=12, labelpad=10)

    plt.grid(axis="x", alpha=0.25)
    plt.tight_layout()

    plt.savefig(
        PLOTS_DIR / "price_correlations.png",
        dpi=150,
        bbox_inches="tight"
    )

    plt.close()

    # =====================================================
    # COMPLETION
    # =====================================================

    print_section("EXPLORATION COMPLETED SUCCESSFULLY")

    print(f"  Report Location : {report_path}")
    print(f"  Plots Location  : {PLOTS_DIR}")

    print("\n" + "=" * 100)


if __name__ == "__main__":
    main()

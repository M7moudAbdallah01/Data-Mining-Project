import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "Data" / "kc_house_data.csv"
RESULTS_DIR = BASE_DIR / "Results"
PLOTS_DIR = RESULTS_DIR / "Plots"
TARGET = "price"


def main():
    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found: {DATA_PATH}\n"
            "Place kc_house_data.csv inside the Data folder."
        )

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(DATA_PATH)

    print("=" * 65)
    print("HOUSE SALES IN KING COUNTY - DATA EXPLORATION")
    print("=" * 65)
    print(f"Rows: {len(df):,}")
    print(f"Columns: {len(df.columns)}")
    print("\nFirst five rows:")
    print(df.head().to_string(index=False))
    print("\nData types:")
    print(df.dtypes)
    print("\nMissing values:")
    missing = df.isnull().sum()
    print(missing[missing > 0] if missing.any() else "No missing values.")
    print("\nDuplicate rows:", df.duplicated().sum())
    print("\nStatistical summary:")
    print(df.describe().T.to_string())

    if TARGET not in df.columns:
        raise ValueError(f"Target column '{TARGET}' was not found.")

    print("\nTarget price statistics:")
    print(df[TARGET].describe())
    print(f"Price skewness: {df[TARGET].skew():.3f}")

    report_path = RESULTS_DIR / "data_exploration_report.txt"
    with open(report_path, "w", encoding="utf-8") as report:
        report.write("HOUSE SALES IN KING COUNTY - DATA EXPLORATION\n")
        report.write(f"Shape: {df.shape}\n\n")
        report.write("Data types:\n" + df.dtypes.to_string())
        report.write("\n\nMissing values:\n" + df.isnull().sum().to_string())
        report.write("\n\nDuplicate rows:\n" + str(df.duplicated().sum()))
        report.write("\n\nDescription:\n" + df.describe().T.to_string())

    plt.figure(figsize=(9, 5))
    plt.hist(df[TARGET], bins=50, edgecolor="black")
    plt.title("House Price Distribution")
    plt.xlabel("Price")
    plt.ylabel("Number of Houses")
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "price_distribution.png", dpi=150)
    plt.close()

    correlations = (
        df.select_dtypes(include="number")
        .corr()[TARGET]
        .drop(labels=[TARGET], errors="ignore")
    )
    correlations = correlations.reindex(
        correlations.abs().sort_values(ascending=False).index
    )
    correlations.to_csv(RESULTS_DIR / "price_correlations.csv", header=["correlation"])

    plt.figure(figsize=(10, 7))
    correlations.head(12).sort_values().plot(kind="barh")
    plt.title("Top Numeric Correlations with Price")
    plt.xlabel("Correlation")
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "price_correlations.png", dpi=150)
    plt.close()

    print("\nExploration completed successfully.")
    print("Reports and plots saved in:", RESULTS_DIR)


if __name__ == "__main__":
    main()

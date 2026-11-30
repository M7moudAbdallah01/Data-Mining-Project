import matplotlib.pyplot as plt
import pandas as pd

from classification_utils import (
    PLOTS_DIR,
    REPORTS_DIR,
    TARGET,
    NUMERICAL_FEATURES,
    CATEGORICAL_FEATURES,
    create_directories,
    load_dataset,
    check_columns,
    show_result,
    save_report,
)


# Saves the current plot inside the Plots folder
def save_current_plot(filename):
    plt.tight_layout()
    plt.savefig(
        PLOTS_DIR / filename,
        dpi=300,
        bbox_inches="tight"
    )
    plt.close()


# Shows basic information about the dataset and checks the target class distribution.
# No plot (saves target distribution as a CSV report).
def report_dataset(df):
    show_result(
        "DATASET OVERVIEW",
        f"Rows: {len(df):,}\nColumns: {df.shape[1]}"
    )
    show_result(
        "FIRST FIVE ROWS",
        df.head().to_string(index=False))
    
    show_result(
        "DATA TYPES",
        df.dtypes.to_string())
    
    show_result(
        "DUPLICATE ROWS", 
        f"{df.duplicated().sum():,}")

    counts = df[TARGET].value_counts().sort_index()
    percentages = (counts / counts.sum() * 100).round(2)

    target_report = pd.DataFrame({
        "Count": counts,
        "Percentage": percentages
    })

    show_result("TARGET CLASS DISTRIBUTION", target_report.to_string())
    save_report(
        target_report,
        "target_distribution.csv",
        index=True,
        index_label="Class"
    )


# Checks missing values in each feature and visualizes how many values are missing.
# Plot: Bar Chart (missing_values.png).
def analyze_missing_values(df):
    missing_report = pd.DataFrame({
        "Missing_Count": df.isna().sum(),
        "Missing_Percentage": (df.isna().mean() * 100).round(2)
    })

    missing_report = missing_report.sort_values(
        "Missing_Count",
        ascending=False
    )
    save_report(
        missing_report,
        "missing_values_report.csv",
        index=True,
        index_label="Feature"
    )
    show_result("MISSING VALUES REPORT", missing_report.to_string())

    report_with_missing = missing_report[
        missing_report["Missing_Count"] > 0
    ]

    if not report_with_missing.empty:
        plt.figure(figsize=(10, 5))
        plt.bar(
            report_with_missing.index,
            report_with_missing["Missing_Count"]
        )
        plt.title("Missing Values by Feature")
        plt.xlabel("Feature")
        plt.ylabel("Number of Missing Values")
        plt.xticks(rotation=45, ha="right")
        save_current_plot("missing_values.png")
    else:
        print("No missing values were found.")


# Shows how many records belong to each target class (No CHD / CHD).
# Plot: Bar Chart (target_distribution.png).
def visualize_target(df):
    target_counts = df[TARGET].value_counts().sort_index()

    plt.figure(figsize=(6, 4))
    plt.bar(target_counts.index.astype(str), target_counts.values)
    plt.title("Ten-Year CHD Class Distribution")
    plt.xlabel("TenYearCHD (0 = No, 1 = Yes)")
    plt.ylabel("Number of Records")
    save_current_plot("target_distribution.png")


# Shows the distribution of values in each numerical feature.
# Plot: Histograms (numerical_features_distributions.png).
def plot_numerical_distributions(df):
    rows = (len(NUMERICAL_FEATURES) + 2) // 3
    fig, axes = plt.subplots(rows, 3, figsize=(15, 4 * rows))
    axes = axes.flatten()

    for i, feature in enumerate(NUMERICAL_FEATURES):
        axes[i].hist(
            df[feature].dropna(),
            bins=25,
            edgecolor="black"
        )
        axes[i].set_title(feature)
        axes[i].set_xlabel(feature)
        axes[i].set_ylabel("Frequency")

    for ax in axes[len(NUMERICAL_FEATURES):]:
        ax.set_visible(False)

    fig.suptitle("Numerical Features Distributions", fontsize=15)
    fig.tight_layout()
    fig.savefig(
        PLOTS_DIR / "numerical_features_distributions.png",
        dpi=300,
        bbox_inches="tight"
    )
    plt.close(fig)


# Shows the distribution of values across the categories of each categorical feature.
# Plot: Bar Charts in one figure (categorical_features_distributions.png).
def plot_categorical_distributions(df):
    fig, axes = plt.subplots(3, 3, figsize=(15, 12))
    axes = axes.flatten()

    for i, feature in enumerate(CATEGORICAL_FEATURES):
        counts = df[feature].value_counts(dropna=False)
        labels = counts.index.map(
            lambda x: "Missing" if pd.isna(x) else str(x)
        )

        axes[i].bar(labels, counts.values)
        axes[i].set_title(feature)
        axes[i].set_xlabel(feature)
        axes[i].set_ylabel("Frequency")

    for i in range(len(CATEGORICAL_FEATURES), len(axes)):
        axes[i].set_visible(False)

    fig.suptitle("Categorical Features Distributions")
    plt.tight_layout()
    plt.savefig(
        PLOTS_DIR / "categorical_features_distributions.png",
        dpi=300,
        bbox_inches="tight"
    )
    plt.close()


# Compares numerical feature distributions between people with and without CHD.
# Plot: Boxplots (<feature>_by_target.png).
def compare_numerical_features_with_target(df):
    for feature in NUMERICAL_FEATURES:
        group_0 = df.loc[df[TARGET] == 0, feature].dropna()
        group_1 = df.loc[df[TARGET] == 1, feature].dropna()

        plt.figure(figsize=(7, 4))
        plt.boxplot(
            [group_0, group_1],
            tick_labels=["No CHD", "CHD"]
        )
        plt.title(f"{feature} by CHD Outcome")
        plt.xlabel("CHD Status")
        plt.ylabel(feature)
        save_current_plot(f"{feature}_by_target.png")


# Compares CHD percentages across the categories of each categorical feature.
# Plot: 100% Stacked Bar Charts (<feature>_vs_target.png).
def compare_categorical_features_with_target(df):
    for feature in CATEGORICAL_FEATURES:
        valid_data = df[[feature, TARGET]].dropna()

        percentages = pd.crosstab(
            valid_data[feature],
            valid_data[TARGET],
            normalize="index"
        ) * 100

        percentages.plot(
            kind="bar",
            stacked=True,
            figsize=(7, 4)
        )
        plt.title(f"CHD Outcome by {feature}")
        plt.xlabel(feature)
        plt.ylabel("Percentage")
        plt.legend(title=TARGET)
        save_current_plot(f"{feature}_vs_target.png")


# Detects potential outliers in numerical features using the IQR method.
# No plot (saves outliers_report.csv).
def analyze_outliers(df):
    outlier_report = []

    for feature in NUMERICAL_FEATURES:
        values = df[feature].dropna()

        q1 = values.quantile(0.25)
        q3 = values.quantile(0.75)
        iqr = q3 - q1

        lower_limit = q1 - 1.5 * iqr
        upper_limit = q3 + 1.5 * iqr

        outlier_count = (
            (values < lower_limit) | (values > upper_limit)
        ).sum()

        outlier_report.append({
            "Feature": feature,
            "Outlier_Count": outlier_count
        })

    outlier_report = pd.DataFrame(outlier_report)
    save_report(outlier_report, "outliers_report.csv", index=False)

    show_result(
        "POTENTIAL OUTLIERS (IQR METHOD)",
        outlier_report.to_string(index=False)
    )
    print("Note: Potential outliers are identified, not removed.")


# Main program
def main():
    create_directories()

    df = load_dataset()
    check_columns(df)

    print("Framingham Classification - Data Exploration")
    print("The original dataset will not be modified.")

    report_dataset(df)
    visualize_target(df)
    analyze_missing_values(df)
    plot_numerical_distributions(df)
    plot_categorical_distributions(df)
    compare_numerical_features_with_target(df)
    compare_categorical_features_with_target(df)
    analyze_outliers(df)

    show_result(
        "EXPLORATION PART COMPLETED",
        f"Plots saved in: {PLOTS_DIR}\n"
        f"Reports saved in: {REPORTS_DIR}"
    )


if __name__ == "__main__":
    main()

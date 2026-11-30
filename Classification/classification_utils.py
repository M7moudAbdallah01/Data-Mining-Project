from pathlib import Path
import pandas as pd

# Shared project paths and dataset configuration
PROJECT_DIR = Path(__file__).resolve().parent
DATA_FILE = PROJECT_DIR / "Data" / "framingham.csv"

RESULTS_DIR = PROJECT_DIR / "Results"
PLOTS_DIR = RESULTS_DIR / "Plots"
REPORTS_DIR = RESULTS_DIR / "Reports"
PROCESSED_DATA_DIR = PROJECT_DIR / "Data" / "Processed_Data"
MODELS_DIR = PROJECT_DIR / "Models"
PREPROCESSING_FILE = MODELS_DIR / "preprocessing_info.pkl"
TARGET = "TenYearCHD"


NUMERICAL_FEATURES = [
    "age", "cigsPerDay", "totChol", "sysBP",
    "diaBP", "BMI", "heartRate", "glucose"
]

CATEGORICAL_FEATURES = [
    "male", "education", "currentSmoker", "BPMeds",
    "prevalentStroke", "prevalentHyp", "diabetes"
]

EXPECTED_COLUMNS = NUMERICAL_FEATURES + CATEGORICAL_FEATURES + [TARGET]


# Creates the folders needed to save project results
def create_directories():
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

# Loads the original dataset
def load_dataset():
    if not DATA_FILE.exists():
        raise FileNotFoundError(
            f"Dataset was not found: {DATA_FILE}\n"
            "Make sure framingham.csv is inside the Data folder."
        )
    return pd.read_csv(DATA_FILE)

# Checks that all required columns exist in the dataset
def check_columns(df):
    missing_columns = [
        column for column in EXPECTED_COLUMNS
        if column not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            "The dataset is missing these columns: "
            + ", ".join(missing_columns)
        )

# Prints results in a clear format
def show_result(title, content):
    print(f"\n{'-' * 60}\n{title}\n{'-' * 60}")
    print(content)

# Saves a report as a CSV file
def save_report(report, filename, index=True, index_label=None):
    report.to_csv(
        REPORTS_DIR / filename,
        index=index,
        index_label=index_label
    )

# Save processed training and testing data
def save_processed_data(X_train, X_test, y_train, y_test):

    PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)

    X_train.to_csv(PROCESSED_DATA_DIR / "X_train.csv", index=False)
    X_test.to_csv(PROCESSED_DATA_DIR / "X_test.csv", index=False)

    y_train.to_csv(PROCESSED_DATA_DIR / "y_train.csv", index=False)
    y_test.to_csv(PROCESSED_DATA_DIR / "y_test.csv", index=False)

    show_result("Saving Data", "Processed datasets saved successfully.")
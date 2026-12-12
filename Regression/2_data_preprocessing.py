import joblib
import numpy as np
import pandas as pd
from pathlib import Path

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


BASE_DIR = Path(__file__).resolve().parent

DATA_DIR = BASE_DIR / "Data"
DATA_PATH = DATA_DIR / "kc_house_data.csv"

MODELS_DIR = BASE_DIR / "Models"

TARGET = "price"
TEST_SIZE = 0.20
RANDOM_STATE = 42


def prepare_features(df):
    data = df.copy()

    # Remove ID column.
    data = data.drop(columns=["id"], errors="ignore")

    # Extract sale date information.
    sale_date = pd.to_datetime(
        data["date"].astype(str),
        format="%Y%m%dT%H%M%S",
        errors="coerce"
    )

    data["sale_year"] = sale_date.dt.year
    data["sale_month"] = sale_date.dt.month

    # Calculate house age.
    data["house_age"] = data["sale_year"] - data["yr_built"]

    # Create renovation features.
    renovated = data["yr_renovated"].fillna(0) > 0

    data["has_been_renovated"] = renovated.astype(int)

    data["years_since_renovation"] = np.where(
        renovated,
        data["sale_year"] - data["yr_renovated"],
        0
    )

    # Remove original columns.
    data = data.drop(
        columns=["date", "yr_renovated"],
        errors="ignore"
    )

    # Treat ZIP codes as categorical data.
    if "zipcode" in data.columns:
        data["zipcode"] = data["zipcode"].astype("string")

    return data


def main():

    # 1. Load Dataset

    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found: {DATA_PATH}"
        )

    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(DATA_PATH)

    if TARGET not in df.columns:
        raise ValueError(
            f"Target column '{TARGET}' was not found."
        )

    original_shape = df.shape

    # 2. Data Cleaning

    df = df.drop_duplicates()
    df = df.dropna(subset=[TARGET])
    df = df[df[TARGET] > 0].copy()

    remaining_duplicates = df.duplicated().sum()
    missing_target_values = df[TARGET].isnull().sum()
    invalid_prices = (df[TARGET] <= 0).sum()

    # 3. Feature Engineering

    y = np.log1p(df[TARGET].astype(float))

    X = prepare_features(
        df.drop(columns=[TARGET])
    )

    # 4. Train-Test Split

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE
    )

    # 5. Identify Column Types

    numeric_columns = X_train.select_dtypes(
        include=["number"]
    ).columns.tolist()

    categorical_columns = [
        col for col in X_train.columns
        if col not in numeric_columns
    ]

    # 6. Preprocessing Pipelines

    numeric_pipeline = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])

    categorical_pipeline = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(
            handle_unknown="ignore",
            sparse_output=False
        ))
    ])

    preprocessor = ColumnTransformer(
        transformers=[
            ("numeric", numeric_pipeline, numeric_columns),
            ("categorical", categorical_pipeline, categorical_columns)
        ],
        remainder="drop",
        verbose_feature_names_out=False
    )

    # Fit on training data only to avoid data leakage.
    X_train_array = preprocessor.fit_transform(X_train)
    X_test_array = preprocessor.transform(X_test)

    feature_names = preprocessor.get_feature_names_out().tolist()

    # 7. Create Processed DataFrames

    train_processed = pd.DataFrame(
        X_train_array,
        columns=feature_names
    )

    test_processed = pd.DataFrame(
        X_test_array,
        columns=feature_names
    )

    train_processed["Price"] = np.expm1(y_train.to_numpy())
    train_processed["Price_log"] = y_train.to_numpy()

    test_processed["Price"] = np.expm1(y_test.to_numpy())
    test_processed["Price_log"] = y_test.to_numpy()

    # 8. Save Processed Datasets

    train_path = DATA_DIR / "train_data.csv"
    test_path = DATA_DIR / "test_data.csv"

    train_processed.to_csv(
        train_path,
        index=False,
        float_format="%.10f"
    )

    test_processed.to_csv(
        test_path,
        index=False,
        float_format="%.10f"
    )

    # 9. Save Preprocessing Information

    preprocessing_bundle = {
        "preprocessor": preprocessor,
        "feature_columns": feature_names,
        "numeric_columns": numeric_columns,
        "categorical_columns": categorical_columns,
        "target": TARGET,
        "processed_target": "Price_log",
        "test_size": TEST_SIZE,
        "random_state": RANDOM_STATE
    }

    bundle_path = MODELS_DIR / "preprocessing_info.pkl"

    joblib.dump(
        preprocessing_bundle,
        bundle_path
    )

    # Remove old artifacts from previous versions.
    old_files = [
        "preprocessing_info.json",
        "model_config.json",
        "preprocessor.pkl"
    ]

    for old_name in old_files:
        old_path = MODELS_DIR / old_name

        if old_path.exists():
            old_path.unlink()

    # 10. Verify Data Quality

    missing_values = (
        train_processed.isnull().sum().sum()
        + test_processed.isnull().sum().sum()
    )

    numeric_train = train_processed.select_dtypes(
        include=["number"]
    )

    numeric_test = test_processed.select_dtypes(
        include=["number"]
    )

    infinite_values = (
        np.isinf(numeric_train).sum().sum()
        + np.isinf(numeric_test).sum().sum()
    )

    # 11. Final Output

    print("\nOriginal dataset shape:", original_shape)

    print("\nPreprocessing completed successfully.")
    print(f"Training rows: {len(train_processed)}")
    print(f"Testing rows: {len(test_processed)}")
    print(f"Encoded features: {len(feature_names)}")

    print("\nData Cleaning Verification:")
    print(f"Remaining duplicate rows: {remaining_duplicates}")
    print(f"Missing target values: {missing_target_values}")
    print(f"Invalid prices: {invalid_prices}")
    print(f"Missing values after preprocessing: {missing_values}")
    print(f"Infinite values after preprocessing: {infinite_values}")

    if (
        remaining_duplicates == 0
        and missing_target_values == 0
        and invalid_prices == 0
        and missing_values == 0
        and infinite_values == 0
    ):
        print("\nData is clean and ready for model training.")
    else:
        print("\nWarning: Some data quality issues remain.")

    print("\nSaved files:")
    print(f"- {train_path}")
    print(f"- {test_path}")
    print(f"- {bundle_path}")


if __name__ == "__main__":
    main()

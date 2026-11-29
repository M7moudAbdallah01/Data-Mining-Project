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
    data = data.drop(columns=["id"], errors="ignore")

    sale_date = pd.to_datetime(
        data["date"].astype(str),
        format="%Y%m%dT%H%M%S",
        errors="coerce"
    )
    data["sale_year"] = sale_date.dt.year
    data["sale_month"] = sale_date.dt.month
    data["house_age"] = data["sale_year"] - data["yr_built"]

    renovated = data["yr_renovated"].fillna(0) > 0
    data["has_been_renovated"] = renovated.astype(int)
    data["years_since_renovation"] = np.where(
        renovated,
        data["sale_year"] - data["yr_renovated"],
        0
    )

    data = data.drop(columns=["date", "yr_renovated"], errors="ignore")

    # ZIP codes are categories, not continuous numeric measurements.
    if "zipcode" in data.columns:
        data["zipcode"] = data["zipcode"].astype("string")

    return data


def main():
    if not DATA_PATH.exists():
        raise FileNotFoundError(f"Dataset not found: {DATA_PATH}")

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(DATA_PATH)

    if TARGET not in df.columns:
        raise ValueError(f"Target column '{TARGET}' was not found.")

    print("Original dataset shape:", df.shape)

    df = df.drop_duplicates()
    df = df.dropna(subset=[TARGET])
    df = df[df[TARGET] > 0].copy()

    y = np.log1p(df[TARGET].astype(float))
    X = prepare_features(df.drop(columns=[TARGET]))

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE
    )

    numeric_columns = X_train.select_dtypes(include=["number"]).columns.tolist()
    categorical_columns = [
        col for col in X_train.columns if col not in numeric_columns
    ]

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

    X_train_array = preprocessor.fit_transform(X_train)
    X_test_array = preprocessor.transform(X_test)
    feature_names = preprocessor.get_feature_names_out().tolist()

    train_processed = pd.DataFrame(X_train_array, columns=feature_names)
    test_processed = pd.DataFrame(X_test_array, columns=feature_names)

    train_processed["Price"] = np.expm1(y_train.to_numpy())
    train_processed["Price_log"] = y_train.to_numpy()
    test_processed["Price"] = np.expm1(y_test.to_numpy())
    test_processed["Price_log"] = y_test.to_numpy()

    train_path = DATA_DIR / "train_preprocessed.csv"
    test_path = DATA_DIR / "test_preprocessed.csv"
    train_processed.to_csv(train_path, index=False)
    test_processed.to_csv(test_path, index=False)

    # One PKL stores the fitted transformer and all column metadata.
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
    joblib.dump(preprocessing_bundle, bundle_path)

    # Remove artifacts from previous versions so they cannot be mistaken
    # for outputs of the current two-model pipeline.
    for old_name in [
        "preprocessing_info.json",
        "model_config.json",
        "preprocessor.pkl"
    ]:
        old_path = MODELS_DIR / old_name
        if old_path.exists():
            old_path.unlink()

    print("\nPreprocessing completed successfully.")
    print("Training rows:", len(train_processed))
    print("Testing rows:", len(test_processed))
    print("Encoded features:", len(feature_names))
    print("Saved:", train_path)
    print("Saved:", test_path)
    print("Saved preprocessing bundle:", bundle_path)


if __name__ == "__main__":
    main()

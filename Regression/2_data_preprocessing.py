import pandas as pd
import numpy as np
import joblib

from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder


BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "Data"
DATA_PATH = DATA_DIR / "melb_data(Uncleaned).csv"
INFO_PATH = BASE_DIR / "preprocessing_info.pkl"

RANDOM_STATE = 42
TARGET = "Price"

OUTLIER_COLS = [
    "Rooms", "Distance", "Bedroom2", "Bathroom", "Car",
    "Landsize", "BuildingArea"
]


def create_encoder():
    try:
        return OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    except TypeError:
        return OneHotEncoder(handle_unknown="ignore", sparse=False)


def clean_data(df):
    df = df.copy()

    if "Date" in df.columns:
        date = pd.to_datetime(df["Date"], dayfirst=True, errors="coerce")
        df["SaleYear"] = date.dt.year
        df["SaleMonth"] = date.dt.month

    df = df.drop(columns=["Address", "Date"], errors="ignore")

    if "YearBuilt" in df.columns and "SaleYear" in df.columns:
        invalid_year = (
            (df["YearBuilt"] < 1800) |
            (df["YearBuilt"] > df["SaleYear"] + 3)
        )
        df.loc[invalid_year, "YearBuilt"] = np.nan

    if "Bedroom2" in df.columns and "Rooms" in df.columns:
        df.loc[df["Bedroom2"] > df["Rooms"] + 5, "Bedroom2"] = np.nan

    if "BuildingArea" in df.columns:
        df.loc[df["BuildingArea"] <= 10, "BuildingArea"] = np.nan

    if "Landsize" in df.columns:
        df.loc[df["Landsize"] <= 0, "Landsize"] = np.nan

    return df.reset_index(drop=True)


def fill_council(X, council_by_suburb):
    if "CouncilArea" in X.columns and "Suburb" in X.columns:
        X["CouncilArea"] = X["CouncilArea"].fillna(
            X["Suburb"].map(council_by_suburb)
        )
    return X


def transform_new(df_new, info):
    X = clean_data(df_new).drop(columns=[TARGET], errors="ignore")
    X = fill_council(X, info["council_by_suburb"])

    numeric_cols = info["numeric_cols"]
    categorical_cols = info["categorical_cols"]

    X[numeric_cols] = X[numeric_cols].astype(float)
    X[numeric_cols] = X[numeric_cols].fillna(info["numeric_medians"])

    for col, value in info["categorical_modes"].items():
        X[col] = X[col].fillna(value)

    for col, (lower, upper) in info["outlier_limits"].items():
        if col in X.columns:
            X[col] = X[col].clip(lower, upper)

    encoded_values = info["encoder"].transform(X[categorical_cols])
    encoded_columns = info["encoder"].get_feature_names_out(categorical_cols)

    X_encoded = pd.DataFrame(
        encoded_values,
        columns=encoded_columns,
        index=X.index
    )

    X = pd.concat([X[numeric_cols], X_encoded], axis=1)
    X = X.reindex(columns=info["all_dummy_columns"], fill_value=0)
    X = X[info["selected_features"]]

    X_scaled = pd.DataFrame(
        info["scaler"].transform(X),
        columns=info["selected_features"],
        index=X.index
    )

    return X_scaled


def main():
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    # 1) Read data and remove duplicates / invalid prices.
    df = pd.read_csv(DATA_PATH)
    print("Original shape:", df.shape)

    rows_before = len(df)
    df = df.drop_duplicates()
    print("Duplicates removed:", rows_before - len(df))

    df = df.dropna(subset=[TARGET])
    df = df[df[TARGET] > 0]

    # 2) Initial cleaning.
    df = clean_data(df)
    print("Shape after cleaning:", df.shape)

    X = df.drop(columns=[TARGET])
    y = np.log1p(df[TARGET])

    # 3) Train/Test split before fitting preprocessing steps.
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=RANDOM_STATE
    )

    X_train = X_train.copy()
    X_test = X_test.copy()

    numeric_cols = X_train.select_dtypes(include=np.number).columns.tolist()
    categorical_cols = X_train.select_dtypes(exclude=np.number).columns.tolist()

    # 4) Learn CouncilArea mapping from training data only.
    council_by_suburb = {}

    if "CouncilArea" in X_train.columns and "Suburb" in X_train.columns:
        council_by_suburb = (
            X_train.dropna(subset=["CouncilArea"])
            .groupby("Suburb")["CouncilArea"]
            .agg(lambda values: values.mode().iloc[0])
            .to_dict()
        )

    X_train = fill_council(X_train, council_by_suburb)
    X_test = fill_council(X_test, council_by_suburb)

    X_train[numeric_cols] = X_train[numeric_cols].astype(float)
    X_test[numeric_cols] = X_test[numeric_cols].astype(float)

    # 5) Missing values: fit medians/modes on training data only.
    numeric_medians = X_train[numeric_cols].median()

    X_train[numeric_cols] = X_train[numeric_cols].fillna(numeric_medians)
    X_test[numeric_cols] = X_test[numeric_cols].fillna(numeric_medians)

    categorical_modes = {}

    for col in categorical_cols:
        mode_values = X_train[col].mode()
        fill_value = mode_values.iloc[0] if not mode_values.empty else "Unknown"

        if col == "CouncilArea":
            fill_value = "Unknown"

        categorical_modes[col] = fill_value

        X_train[col] = X_train[col].fillna(fill_value)
        X_test[col] = X_test[col].fillna(fill_value)

    # 6) Outlier treatment using training data only.
    outlier_limits = {}

    print("\nOutliers (training data):")

    for col in OUTLIER_COLS:
        if col not in X_train.columns:
            continue

        q1 = X_train[col].quantile(0.25)
        q3 = X_train[col].quantile(0.75)
        iqr = q3 - q1

        lower = q1 - 1.5 * iqr
        upper = q3 + 1.5 * iqr

        if col in ["Rooms", "Bedroom2", "Bathroom", "Car"]:
            lower, upper = X_train[col].quantile([0.001, 0.995])

        outlier_count = (
            (X_train[col] < lower) | (X_train[col] > upper)
        ).sum()

        outlier_limits[col] = (lower, upper)

        X_train[col] = X_train[col].clip(lower, upper)
        X_test[col] = X_test[col].clip(lower, upper)

        print(
            f"{col:13s} limits=({lower:.2f}, {upper:.2f}) "
            f"outliers={outlier_count}"
        )

    # 7) One-Hot Encoding.
    encoder = create_encoder()

    train_encoded_values = encoder.fit_transform(
        X_train[categorical_cols]
    )
    test_encoded_values = encoder.transform(
        X_test[categorical_cols]
    )

    encoded_columns = encoder.get_feature_names_out(categorical_cols)

    X_train_encoded = pd.DataFrame(
        train_encoded_values,
        columns=encoded_columns,
        index=X_train.index
    )

    X_test_encoded = pd.DataFrame(
        test_encoded_values,
        columns=encoded_columns,
        index=X_test.index
    )

    X_train = pd.concat(
        [X_train[numeric_cols], X_train_encoded], axis=1
    )
    X_test = pd.concat(
        [X_test[numeric_cols], X_test_encoded], axis=1
    )

    # 8) Feature Selection: select up to 25 features.
    all_dummy_columns = X_train.columns.tolist()
    correlations = X_train.corrwith(y_train).abs().fillna(0)

    selected_features = []

    for col in correlations.sort_values(ascending=False).index:
        if all(
            abs(X_train[col].corr(X_train[selected])) <= 0.90
            for selected in selected_features
        ):
            selected_features.append(col)

        if len(selected_features) == 25:
            break

    X_train = X_train[selected_features]
    X_test = X_test[selected_features]

    # 9) Feature Scaling.
    scaler = StandardScaler()

    X_train_scaled = pd.DataFrame(
        scaler.fit_transform(X_train),
        columns=selected_features,
        index=X_train.index
    )

    X_test_scaled = pd.DataFrame(
        scaler.transform(X_test),
        columns=selected_features,
        index=X_test.index
    )

    # 10) Save preprocessed training and testing data.
    train_output = X_train_scaled.copy()
    train_output["Price_log"] = y_train
    train_output["Price"] = np.expm1(y_train)

    test_output = X_test_scaled.copy()
    test_output["Price_log"] = y_test
    test_output["Price"] = np.expm1(y_test)

    train_output.to_csv(DATA_DIR / "train_preprocessed.csv", index=False)
    test_output.to_csv(DATA_DIR / "test_preprocessed.csv", index=False)

    full_output = pd.concat([
        train_output.assign(Split="train"),
        test_output.assign(Split="test")
    ])

    full_output.to_csv(
        DATA_DIR / "melb_preprocessed_full.csv",
        index=False
    )

    # Save fitted preprocessing objects for new-house prediction.
    preprocessing_info = {
        "numeric_cols": numeric_cols,
        "categorical_cols": categorical_cols,
        "numeric_medians": numeric_medians,
        "categorical_modes": categorical_modes,
        "council_by_suburb": council_by_suburb,
        "outlier_limits": outlier_limits,
        "encoder": encoder,
        "all_dummy_columns": all_dummy_columns,
        "selected_features": selected_features,
        "scaler": scaler
    }

    joblib.dump(preprocessing_info, INFO_PATH)

    print("\nMissing values after preprocessing:")
    print("Train:", int(X_train_scaled.isna().sum().sum()))
    print("Test:", int(X_test_scaled.isna().sum().sum()))

    print("\nPreprocessing completed successfully.")
    print("Train shape:", X_train_scaled.shape)
    print("Test shape:", X_test_scaled.shape)
    print("Selected features:", len(selected_features))
    print("Saved preprocessing information:", INFO_PATH.name)


if __name__ == "__main__":
    main()
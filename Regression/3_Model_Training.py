import joblib
import pandas as pd
from pathlib import Path

from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "Data"
MODELS_DIR = BASE_DIR / "Models"

TRAIN_PATH = DATA_DIR / "train_preprocessed.csv"
INFO_PATH = MODELS_DIR / "preprocessing_info.pkl"


def main():
    if not TRAIN_PATH.exists() or not INFO_PATH.exists():
        raise FileNotFoundError(
            "Preprocessed data or preprocessing_info.pkl was not found. "
            "Run 2_data_preprocessing.py first."
        )

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    train_df = pd.read_csv(TRAIN_PATH)
    preprocessing_info = joblib.load(INFO_PATH)
    feature_columns = preprocessing_info["feature_columns"]

    X_train = train_df[feature_columns]
    y_train = train_df["Price_log"]

    print("=" * 65)
    print("MODEL TRAINING - TWO REGRESSION MODELS")
    print("=" * 65)
    print("Training rows:", len(X_train))
    print("Features:", len(feature_columns))
    print("Target: log1p(price)")

    # Model 1: Multiple Linear Regression
    print("\n[1/2] Training Multiple Linear Regression...")
    linear_model = LinearRegression()
    linear_model.fit(X_train, y_train)
    joblib.dump(linear_model, MODELS_DIR / "multiple_linear_model.pkl")
    print("Multiple Linear Regression saved.")

    # Model 2: Random Forest Regression
    print("\n[2/2] Training Random Forest Regression...")
    random_forest_model = RandomForestRegressor(
        n_estimators=200,
        max_features=0.8,
        min_samples_leaf=2,
        random_state=42,
        n_jobs=-1
    )
    random_forest_model.fit(X_train, y_train)
    joblib.dump(random_forest_model, MODELS_DIR / "random_forest_model.pkl", compress=3)
    print("Random Forest Regression saved.")

    # Remove model/config artifacts from the previous three-model version.
    for old_name in [
        "model_config.json",
        "best_model.pkl",
        "best_model_info.txt"
    ]:
        old_path = MODELS_DIR / old_name
        if old_path.exists():
            old_path.unlink()

    print("\nBoth models trained and saved successfully.")
    print("Models folder:", MODELS_DIR)


if __name__ == "__main__":
    main()

import joblib
import numpy as np
import pandas as pd

from pathlib import Path


BASE_DIR = Path(__file__).resolve().parent
MODELS_DIR = BASE_DIR / "Models"

PREPROCESSING_PATH = MODELS_DIR / "preprocessing_info.pkl"
BEST_MODEL_INFO_PATH = MODELS_DIR / "best_model_info.pkl"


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

    data = data.drop(
        columns=["date", "yr_renovated"],
        errors="ignore"
    )

    if "zipcode" in data.columns:
        data["zipcode"] = data["zipcode"].astype("string")

    return data


def get_number(prompt, value_type=float):
    while True:
        try:
            return value_type(input(prompt))
        except ValueError:
            print("Please enter a valid number.")


def main():
    if not PREPROCESSING_PATH.exists():
        raise FileNotFoundError(f"Preprocessing file not found: {PREPROCESSING_PATH}")
    if not BEST_MODEL_INFO_PATH.exists():
        raise FileNotFoundError(f"Best model information not found: {BEST_MODEL_INFO_PATH}")

    preprocessing_info = joblib.load(PREPROCESSING_PATH)
    best_model_info = joblib.load(BEST_MODEL_INFO_PATH)

    preprocessor = preprocessing_info["preprocessor"]
    feature_columns = preprocessing_info["feature_columns"]

    model_path = MODELS_DIR / best_model_info["model_file"]
    if not model_path.exists():
        raise FileNotFoundError(f"Model file not found: {model_path}")

    best_model = joblib.load(model_path)

    print("=" * 65)
    print("NEW HOUSE PRICE PREDICTION")
    print("=" * 65)
    print("Enter the specifications of a house not taken from the dataset.")
    print("Use 0 for yr_renovated if the house has never been renovated.\n")

    new_house = pd.DataFrame([{
        "date": input("Sale date (YYYYMMDD, e.g. 20150515): ").strip() + "T000000",
        "bedrooms": get_number("Bedrooms: ", int),
        "bathrooms": get_number("Bathrooms: "),
        "sqft_living": get_number("Living area (sqft): ", int),
        "sqft_lot": get_number("Lot area (sqft): ", int),
        "floors": get_number("Floors: "),
        "waterfront": get_number("Waterfront (0 = No, 1 = Yes): ", int),
        "view": get_number("View rating (0-4): ", int),
        "condition": get_number("Condition rating (1-5): ", int),
        "grade": get_number("Grade (1-13): ", int),
        "sqft_above": get_number("Area above ground (sqft): ", int),
        "sqft_basement": get_number("Basement area (sqft): ", int),
        "yr_built": get_number("Year built: ", int),
        "yr_renovated": get_number("Year renovated (0 if never renovated): ", int),
        "zipcode": input("ZIP code: ").strip(),
        "lat": get_number("Latitude: "),
        "long": get_number("Longitude: "),
        "sqft_living15": get_number("Average living area of nearby 15 houses (sqft): ", int),
        "sqft_lot15": get_number("Average lot area of nearby 15 houses (sqft): ", int)
    }])

    new_house_features = prepare_features(new_house)
    new_house_processed_array = preprocessor.transform(new_house_features)

    new_house_processed = pd.DataFrame(
        new_house_processed_array,
        columns=feature_columns
    )

    predicted_log_price = best_model.predict(new_house_processed)
    predicted_price = max(float(np.expm1(predicted_log_price[0])), 0)

    print("\n" + "=" * 65)
    print("NEW HOUSE PREDICTION RESULT")
    print("=" * 65)
    print("Selected model:", best_model_info["best_model_name"])
    print(f"Predicted house price: ${predicted_price:,.2f}")


if __name__ == "__main__":
    main()

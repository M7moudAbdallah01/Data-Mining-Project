import pandas as pd
import joblib

from pathlib import Path
from sklearn.linear_model import LinearRegression


BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "Data"

DATA_PATH = DATA_DIR / "train_preprocessed.csv"
MODEL_PATH = BASE_DIR / "linear_regression_model.pkl"

DROP_COLS = ["Price", "Price_log"]


def main():
    # 1) Load the complete preprocessed training dataset.
    train = pd.read_csv(DATA_PATH)

    # 2) Separate features and target.
    X_train = train.drop(columns=DROP_COLS)
    y_train = train["Price_log"]

    print("Training data shape:", X_train.shape)

    # 3) Create Multiple Linear Regression model.
    model = LinearRegression()

    # 4) Train on all training data (no Validation split).
    model.fit(X_train, y_train)

    # 5) Save the trained model.
    joblib.dump(model, MODEL_PATH)

    print("\nMultiple Linear Regression trained successfully.")
    print("Model saved to:", MODEL_PATH)


if __name__ == "__main__":
    main()
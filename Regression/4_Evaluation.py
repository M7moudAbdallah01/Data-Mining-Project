import pandas as pd
import numpy as np
import joblib

from pathlib import Path
from sklearn.metrics import mean_squared_error, r2_score


BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "Data"
RESULTS_DIR = BASE_DIR / "Results"

MODEL_PATH = BASE_DIR / "linear_regression_model.pkl"
DROP_COLS = ["Price", "Price_log"]


def calculate_metrics(actual, predicted):
    mse = mean_squared_error(actual, predicted)

    return {
        "MSE": mse,
        "RMSE": np.sqrt(mse),
        "R2": r2_score(actual, predicted)
    }


def main():
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    # 1) Load preprocessed train and test data.
    train = pd.read_csv(DATA_DIR / "train_preprocessed.csv")
    test = pd.read_csv(DATA_DIR / "test_preprocessed.csv")

    # 2) Load the model trained in file 3.
    if not MODEL_PATH.exists():
        raise SystemExit(
            "Model file not found. Run 3_Model_Training.py first."
        )

    model = joblib.load(MODEL_PATH)

    # 3) Prepare test features and actual target values.
    X_test = test.drop(columns=DROP_COLS)
    y_test_actual = test["Price"]

    # 4) Predict prices and convert back from log scale.
    predicted_log = model.predict(X_test)
    predicted_price = np.expm1(predicted_log)

    # 5) Calculate final metrics on the unseen test set.
    metrics = calculate_metrics(y_test_actual, predicted_price)
    metrics_df = pd.DataFrame([metrics], index=["Test"])

    print("\n========== Test Evaluation ==========\n")
    print(metrics_df.to_string(float_format="{:,.4f}".format))

    metrics_df.to_csv(
        RESULTS_DIR / "evaluation_metrics.csv",
        index_label="Dataset"
    )

    # 6) Save actual and predicted prices.
    comparison = pd.DataFrame({
        "Actual": y_test_actual,
        "Predicted": predicted_price
    })

    comparison["Error"] = (
        comparison["Actual"] - comparison["Predicted"]
    )

    comparison.to_csv(
        RESULTS_DIR / "actual_vs_predicted.csv",
        index=False
    )

    print("\n========== Actual vs Predicted (First 10) ==========\n")
    print(
        comparison.head(10).to_string(
            index=False,
            float_format="{:,.0f}".format
        )
    )

    print("\nEvaluation completed successfully.")
    print("Results saved in:", RESULTS_DIR)


if __name__ == "__main__":
    main()

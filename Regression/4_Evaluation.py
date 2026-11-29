
import joblib
import numpy as np
import pandas as pd
from pathlib import Path

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "Data"
MODELS_DIR = BASE_DIR / "Models"
RESULTS_DIR = BASE_DIR / "Results"
TEST_PATH = DATA_DIR / "test_data.csv"
INFO_PATH = MODELS_DIR / "preprocessing_info.pkl"

MODEL_FILES = {
    "Multiple Linear Regression": "multiple_linear_model.pkl",
    "Random Forest Regression": "random_forest_model.pkl"
}


def main():
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    if not TEST_PATH.exists() or not INFO_PATH.exists():
        raise FileNotFoundError(
            "Test data or preprocessing_info.pkl is missing. "
            "Run preprocessing first."
        )

    test_df = pd.read_csv(TEST_PATH)
    preprocessing_info = joblib.load(INFO_PATH)
    feature_columns = preprocessing_info["feature_columns"]

    X_test = test_df[feature_columns]
    y_true = test_df["Price"].to_numpy()
    y_true_log = test_df["Price_log"].to_numpy()

    comparison = pd.DataFrame({
        "Actual": y_true,
        "Actual_Log": y_true_log
    })

    metric_rows = []
    loaded_models = {}

    for model_name, filename in MODEL_FILES.items():
        model_path = MODELS_DIR / filename
        if not model_path.exists():
            raise FileNotFoundError(
                f"{model_path.name} not found. Run 3_Model_Training.py first."
            )

        model = joblib.load(model_path)
        loaded_models[model_name] = model

        predicted_log = model.predict(X_test)
        predicted_price = np.maximum(np.expm1(predicted_log), 0)

        mse = mean_squared_error(y_true, predicted_price)
        rmse = np.sqrt(mse)
        mae = mean_absolute_error(y_true, predicted_price)
        r2 = r2_score(y_true, predicted_price)
        log_r2 = r2_score(y_true_log, predicted_log)

        safe_name = model_name.lower().replace(" ", "_")
        comparison[f"{safe_name}_prediction"] = predicted_price

        metric_rows.append({
            "Model": model_name,
            "MSE": mse,
            "RMSE": rmse,
            "MAE": mae,
            "R2_Score": r2,
            "R2_Log_Scale": log_r2
        })

        print(f"\n{model_name}")
        print(f"MAE:  ${mae:,.2f}")
        print(f"RMSE: ${rmse:,.2f}")
        print(f"R2:   {r2:.4f} ({r2 * 100:.2f}%)")
        print(f"Log-scale R2: {log_r2:.4f}")

    metrics_df = pd.DataFrame(metric_rows).sort_values(
        "R2_Score", ascending=False
    ).reset_index(drop=True)

    metrics_df.to_csv(RESULTS_DIR / "models_comparison.csv", index=False)
    metrics_df.to_csv(RESULTS_DIR / "evaluation_metrics.csv", index=False)
    comparison.to_csv(RESULTS_DIR / "actual_vs_predicted.csv", index=False)

    best_name = metrics_df.loc[0, "Model"]
    joblib.dump(
        {
            "best_model_name": best_name,
            "model_file": MODEL_FILES[best_name],
            "r2_score": float(metrics_df.loc[0, "R2_Score"]),
            "feature_columns": feature_columns
        },
        MODELS_DIR / "best_model_info.pkl"
    )

    print("\n" + "=" * 65)
    print("TWO-MODEL COMPARISON")
    print("=" * 65)

    # Display all numeric values without scientific notation
    with pd.option_context("display.float_format", "{:,.4f}".format):
        print(metrics_df.to_string(index=False))

    print("\nBest model:", best_name)
    print("Results saved in:", RESULTS_DIR)


if __name__ == "__main__":
    main()

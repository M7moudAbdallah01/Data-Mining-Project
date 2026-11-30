
import pandas as pd
import numpy as np
import joblib
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from classification_utils import (
    load_dataset,
    check_columns,
    show_result,
    save_processed_data,
    TARGET,
    NUMERICAL_FEATURES,
    CATEGORICAL_FEATURES,
    PREPROCESSING_FILE,
    MODELS_DIR
)

# Remove duplicate rows
def handle_duplicates(df):
    
    duplicates_count = df.duplicated().sum()
    show_result("Number of Duplicate Rows", duplicates_count)

    df = df.drop_duplicates().copy()
    show_result("Dataset Shape After Removing Duplicates", df.shape)

    return df

# Handle invalid values
# Number of cigarettes cannot be negative
# Columns cannot be zero or negative
# Binary columns should contain only 0 or 1
# Education should be between 1 and 4
def handle_invalid_values(df):
    df = df.copy()
    
    df.loc[df["cigsPerDay"] < 0, "cigsPerDay"] = np.nan

    positive_columns = [
        "age", "totChol", "sysBP", "diaBP",
        "BMI", "heartRate", "glucose"
    ]
    for column in positive_columns:
        df.loc[df[column] <= 0, column] = np.nan

    binary_columns = [
        "male", "currentSmoker", "BPMeds",
        "prevalentStroke", "prevalentHyp", "diabetes"
    ]
    for column in binary_columns:
        invalid_values = (df[column] != 0) & (df[column] != 1)
        df.loc[invalid_values, column] = np.nan
        
    df.loc[
        (df["education"] < 1) | (df["education"] > 4),
        "education"
    ] = np.nan
    
    show_result("Missing Values After Invalid Handling", df.isnull().sum())
    return df

# Handle outliers using IQR 
# replacing values outside the limits with the nearest boundary.
# def handle_outliers(X_train, X_test):
#     X_train = X_train.copy()
#     X_test = X_test.copy()
#     for column in NUMERICAL_FEATURES:
#         Q1 = X_train[column].quantile(0.25)
#         Q3 = X_train[column].quantile(0.75)

#         IQR = Q3 - Q1
#         lower_bound = Q1 - 1.5 * IQR
#         upper_bound = Q3 + 1.5 * IQR

#         X_train[column] = X_train[column].clip(
#             lower=lower_bound,
#             upper=upper_bound
#         )
#         X_test[column] = X_test[column].clip(
#             lower=lower_bound,
#             upper=upper_bound
#         )
#     show_result("Outliers Handling Completed", "IQR Capping applied.")
#     return X_train, X_test


# Remove rows where the target is missing
def remove_missing_target(df):
    missing_target_count = df[TARGET].isnull().sum()
    show_result("Missing Target Values", missing_target_count)

    df = df.dropna(subset=[TARGET]).copy()
    return df


# Split the dataset into training and testing sets
# use stratify=y : 
# To keep the same target class distribution in both training and testing sets because the target is imbalanced.
def split_data(df):
    X = df.drop(columns=[TARGET])
    y = df[TARGET]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42,
        stratify=y
    )

    show_result("Training Features Shape", X_train.shape)
    show_result("Testing Features Shape", X_test.shape)

    show_result("Training Target Distribution", y_train.value_counts(normalize=True))
    show_result("Testing Target Distribution", y_test.value_counts(normalize=True))

    return X_train, X_test, y_train, y_test

# Handle missing values
# Calculate statistical values using training data only to avoid data leakage from testing data
def handle_missing_values(X_train, X_test):
    X_train = X_train.copy()
    X_test = X_test.copy()

    for column in NUMERICAL_FEATURES:
        
        if X_train[column].isnull().all():
            raise ValueError(f"{column} contains only missing values in training data.")
        
        median_value = X_train[column].median()
        X_train[column] = X_train[column].fillna(median_value)
        X_test[column] = X_test[column].fillna(median_value)

    for column in CATEGORICAL_FEATURES:
        
        if X_train[column].isnull().all():
            raise ValueError(f"{column} contains only missing values in training data.")
        
        mode_value = X_train[column].mode()[0]
        X_train[column] = X_train[column].fillna(mode_value)
        X_test[column] = X_test[column].fillna(mode_value)

    show_result("Missing Values in Training Data", X_train.isnull().sum().sum())
    show_result("Missing Values in Testing Data", X_test.isnull().sum().sum())

    return X_train, X_test

# Encode education using One-Hot Encoding
# Fit on training data only
def encode_categorical_features(X_train, X_test):
    X_train = X_train.copy()
    X_test = X_test.copy()
    
    encoder = OneHotEncoder(
        categories=[[1, 2, 3, 4]],
        drop="first",
        handle_unknown="ignore",
        sparse_output=False
    )
    encoder.fit(X_train[["education"]])
    train_encoded = encoder.transform(X_train[["education"]])
    test_encoded = encoder.transform(X_test[["education"]])

    encoded_columns = encoder.get_feature_names_out(["education"])

    train_encoded = pd.DataFrame(
        train_encoded,
        columns=encoded_columns,
        index=X_train.index
    )
    test_encoded = pd.DataFrame(
        test_encoded,
        columns=encoded_columns,
        index=X_test.index
    )

    X_train = X_train.drop(columns=["education"])
    X_test = X_test.drop(columns=["education"])

    X_train = pd.concat([X_train, train_encoded], axis=1)
    X_test = pd.concat([X_test, test_encoded], axis=1)

    show_result("Categorical Encoding", "Education encoded successfully.")

    return X_train, X_test , encoder


# Scale numerical features using StandardScaler
def scale_features(X_train, X_test):
    X_train = X_train.copy()
    X_test = X_test.copy()

    scaler = StandardScaler()

    scaler.fit(X_train[NUMERICAL_FEATURES])

    X_train[NUMERICAL_FEATURES] = scaler.transform(
        X_train[NUMERICAL_FEATURES]
    )

    X_test[NUMERICAL_FEATURES] = scaler.transform(
        X_test[NUMERICAL_FEATURES]
    )

    show_result("Feature Scaling", "Numerical features scaled successfully.")

    return X_train, X_test, scaler



def main():
    df = load_dataset()
    check_columns(df)

    df = handle_duplicates(df)
    df = handle_invalid_values(df)
    df = remove_missing_target(df)

    X_train, X_test, y_train, y_test = split_data(df)
    X_train, X_test = handle_missing_values(X_train, X_test)

    X_train, X_test, encoder = encode_categorical_features( X_train, X_test )
    X_train, X_test, scaler = scale_features(X_train, X_test )

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    preprocessing_info = {
        "encoder": encoder,
        "scaler": scaler,
        "numerical_features": NUMERICAL_FEATURES
    }
    joblib.dump(preprocessing_info, PREPROCESSING_FILE)
    show_result(
        "Saving Preprocessing Tools",
        "Encoder and Scaler saved successfully."
    )
    save_processed_data(X_train, X_test, y_train, y_test)


if __name__ == "__main__":
    main()   
    
if __name__ == "__main__":
    main()
@ -1 +1,490 @@
# Data-Mining-Project
# Data Mining Project

A complete academic Data Mining project covering three different problem types: **Classification**, **Regression**, and **Association Rule Mining**. Each task uses its own dataset, preprocessing workflow, algorithms, evaluation metrics, and visualizations.

> **Project note:** The notebooks and scripts were reviewed and the local execution paths were corrected. Model files (`.pkl`) are Python/scikit-learn-version dependent. For a reliable run, install the requirements and retrain the models before using the prediction scripts.

---

## Table of Contents

- [Project Overview](#project-overview)
- [Repository Structure](#repository-structure)
- [Datasets](#datasets)
- [Environment Setup](#environment-setup)
- [Task 1 -- Classification](#task-1----classification)
- [Task 2 -- Regression](#task-2----regression)
- [Task 3 -- Association Rules](#task-3----association-rules)
- [Results](#results)
- [Assignment Requirements Checklist](#assignment-requirements-checklist)
- [Team](#team)
- [Notes and Limitations](#notes-and-limitations)

---

## Project Overview

| Task | Problem | Dataset | Main techniques | Output |
|---|---|---|---|---|
| Classification | Heart Disease Prediction | Cardiovascular Disease dataset | Logistic Regression, Decision Tree, KNN | Predict cardiovascular disease class |
| Regression | House Price Prediction | King County House Sales dataset | Multiple Linear Regression, Random Forest Regressor | Estimate a house price |
| Association Rules | Movie Recommendation Patterns | MovieLens Small | Apriori, FP-Growth, Popularity Baseline | Recommend movies from a user's liked movies |

### High-level workflow

```text
                         DATA MINING PROJECT
                                  |
             +--------------------+--------------------+
             |                    |                    |
       CLASSIFICATION         REGRESSION         ASSOCIATION RULES
             |                    |                    |
       Cardiovascular          House Sales            MovieLens
          Dataset               Dataset               Dataset
             |                    |                    |
       Preprocessing          Preprocessing          Transactions
             |                    |                    |
       Train / Test            Train / Test          User Split
             |                    |                    |
     Logistic Regression     Linear Regression       Apriori
       Decision Tree         Random Forest            FP-Growth
           KNN                    |                    |
             |                    |                    |
       Classification           Price              Recommendations
         Metrics              Evaluation             Evaluation
             |                    |                    |
        Visualizations       Visualizations         Visualizations
```

---

## Repository Structure

```text
Data-Mining-Project/
│
├── Classification/
│   ├── Data/
│   │   ├── cardio_train.csv
│   │   └── Processed_Data/
│   ├── Models/
│   ├── Notebooks/
│   │   ├── Data_Exploration.ipynb
│   │   ├── 2_Data_Preprocessing.ipynb
│   │   ├── Models_.ipynb
│   │   └── Data_Visualization (1).ipynb
│   ├── Papers/
│   ├── Results/
│   │   ├── Plots/
│   │   └── Reports/
│   └── predict_new_patient.py
│
├── Regression/
│   ├── Data/
│   ├── Models/
│   ├── Results/
│   │   └── Plots/
│   ├── 1_Data_Exploration.py
│   ├── 2_data_preprocessing.py
│   ├── 3_Model_Training.py
│   ├── 4_Evaluation.py
│   ├── 5_Visualization.py
│   ├── 6_Predict_New_House.py
│   └── Regression_Notebook.ipynb
│
├── Association/
│   ├── dataset/
│   ├── documentation/
│   ├── notebooks/
│   ├── outputs/
│   │   ├── association_rules/
│   │   ├── fpgrowth_rules/
│   │   ├── processed_data/
│   │   ├── recommendations/
│   │   └── visualizations/
│   └── src/
│       ├── 1_eda_preprocessing.py
│       ├── 2_transactions_basket.py
│       ├── 3_apriori_rule_mining.py
│       ├── 03_fpgrowth_rule_mining.py
│       └── 4_evaluation_recommendations.py
│
├── assets/
├── requirements.txt
└── README.md
```

---

## Datasets

### 1. Classification -- Cardiovascular Disease

- Raw records: **70,000**
- Raw columns: **13**
- Target: `cardio`
  - `0`: No cardiovascular disease
  - `1`: Cardiovascular disease
- Cleaned dataset: **68,645 records**
- The target is nearly balanced in the raw dataset (approximately 50/50).

### 2. Regression -- King County House Sales

- Records: **21,613**
- Columns: **21**
- Target: `price`
- The model uses house characteristics, location, and engineered date/renovation features.

### 3. Association Rules -- MovieLens Small

- Ratings: **100,836**
- Users: **610**
- Movies: **9,724**
- A movie is considered liked when its rating is **4 or higher**.
- After filtering to users with liked movies: **609 user baskets**.
- Split: **487 training users** and **122 test users**.

---

## Environment Setup

### Requirements

- Python **3.11** recommended.
- pip
- JupyterLab / Jupyter Notebook

### Windows setup (PowerShell or CMD)

Open a terminal in the project root folder:

```bash
python -m venv .venv
```

Activate the environment:

```bash
.venv\Scripts\activate
```

Upgrade pip and install all dependencies:

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Start Jupyter:

```bash
jupyter lab
```

> Run the commands below from the project root unless a section explicitly says otherwise.

---

## Task 1 -- Classification

### Heart Disease Prediction

The classification task predicts whether a patient belongs to the cardiovascular disease class using medical and lifestyle features.

**Target column:** `cardio`

**Algorithms:**
- Logistic Regression
- Decision Tree
- K-Nearest Neighbors (KNN)

### Preprocessing

The notebooks perform:
- Duplicate removal.
- Invalid and extreme blood-pressure record detection and filtering.
- Suspicious height and weight record filtering.
- Feature engineering:
  - `age_years`
  - `bmi`
  - `pulse_pressure`
  - `map`
  - `age_bp_interaction`
  - `health_index`
  - `cholesterol_gluc_interaction`
- Numerical missing-value imputation and scaling through preprocessing pipelines.
- Categorical encoding using One-Hot Encoding.
- Baseline, Improved, and Extended feature sets.

The target distribution is already close to balanced, so the project does not apply SMOTE or random over-sampling.

### How to run

Open JupyterLab from the project root and run the notebooks in this order:

1. `Classification/Notebooks/Data_Exploration.ipynb`
2. `Classification/Notebooks/2_Data_Preprocessing.ipynb`
3. `Classification/Notebooks/Models_.ipynb`

Run **all cells** in each notebook. The model notebook performs stratified 80/20 Train/Test splitting, 5-fold stratified cross-validation on the training set, trains the final models, evaluates them on the held-out test set, and saves the model pipelines in `Classification/Models/`.

Optional visualization notebook:

- `Classification/Notebooks/Data_Visualization (1).ipynb`

### Predict a new patient

After running the model notebook successfully:

```bash
python Classification/predict_new_patient.py
```

Enter the requested patient features when prompted.

The script uses the saved Improved Logistic Regression pipeline. It also derives BMI, pulse pressure, mean arterial pressure, and the age/blood-pressure interaction using the same feature definitions as the project.

**Important:** This is an academic machine-learning demonstration, not a medical diagnostic tool.

### Final held-out test results

| Model | Accuracy | Precision | Recall | F1-score | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| Logistic Regression (Improved) | 0.7301 | 0.7448 | 0.6913 | 0.7170 | 0.7946 |
| Decision Tree (Extended) | 0.7274 | 0.7467 | 0.6796 | 0.7116 | 0.7931 |
| KNN (Extended) | 0.7259 | 0.7465 | 0.6752 | 0.7091 | 0.7892 |

The final test results above are from the saved outputs in `Models_.ipynb`. Re-running the notebook may produce slightly different results if the data, preprocessing, library versions, or random settings change.

### Classification visualizations

**ROC curve comparison**

![Classification ROC curve](assets/classification_roc_curve.png)

**Confusion matrices**

![Classification confusion matrices](assets/classification_confusion_matrices.png)

---

## Task 2 -- Regression

### House Price Prediction

The regression task estimates a house's sale price using its physical and location-related features.

**Target column:** `price`

**Algorithms:**
- Multiple Linear Regression
- Random Forest Regressor

### Preprocessing

The workflow includes:
- Duplicate removal.
- Removing rows with missing or non-positive target prices.
- Date feature extraction (`sale_year`, `sale_month`).
- House age calculation.
- Renovation-related feature engineering.
- Numerical missing-value imputation using the median.
- Categorical missing-value imputation using the most frequent value.
- Standard Scaling for numerical features.
- One-Hot Encoding for categorical features.
- 80/20 Train/Test split.

The preprocessing pipeline is fitted on the training data only and then applied to the test data to avoid data leakage.

The target price is transformed using `log1p` during training and converted back using `expm1` for evaluation and prediction.

### How to run

Run these commands in order from the project root:

```bash
python Regression/1_Data_Exploration.py
python Regression/2_data_preprocessing.py
python Regression/3_Model_Training.py
python Regression/4_Evaluation.py
python Regression/5_Visualization.py
```

### Predict a new house price

After the training and evaluation steps:

```bash
python Regression/6_Predict_New_House.py
```

Enter the house information when prompted. The script loads the selected best model and the saved preprocessing pipeline, then prints the estimated price.

### Latest verified test results

| Model | MSE | RMSE | MAE | R² |
|---|---:|---:|---:|---:|
| Random Forest Regression | 19,206,468,678 | $138,587 | $71,983 | **0.8730** |
| Multiple Linear Regression | 48,433,128,423 | $220,075 | $80,794 | 0.6796 |

Random Forest achieved the best R² and the lowest RMSE and MAE in this run.

### Regression visualizations

**Actual vs. predicted house prices**

![Regression actual vs predicted](assets/regression_actual_vs_predicted.png)

**R² comparison**

![Regression R2 comparison](assets/regression_r2_comparison.png)

---

## Task 3 -- Association Rules

### Movie Recommendation Patterns

This task discovers relationships between movies that users liked and uses those relationships to recommend movies to a new user.

**Dataset:** MovieLens Small

**Algorithms:**
- Apriori
- FP-Growth
- Popularity Baseline (comparison)

### Preprocessing and transaction building

- Remove exact duplicate rows.
- Remove records missing essential fields (`userId`, `movieId`, `rating`, `title`).
- Treat ratings of 4 or higher as liked movies.
- Build one transaction (basket) per user.
- Represent each movie as `movieId - title` to distinguish movies with identical titles.
- Split users into 80% training and 20% testing with random seed 42.

Feature scaling and class-imbalance handling are not applicable to this basket-based association-rule task.

### Mining parameters

| Parameter | Apriori | FP-Growth |
|---|---:|---:|
| Minimum Support | 0.02 | 0.03 |
| Minimum Confidence | 0.30 | 0.20 |
| Minimum Lift | 1.20 | 1.20 |
| Maximum Itemset Length | 2 | 2 |

### How to run

Run the following commands in order from the project root:

```bash
python Association/src/1_eda_preprocessing.py
python Association/src/2_transactions_basket.py
python Association/src/3_apriori_rule_mining.py
python Association/src/03_fpgrowth_rule_mining.py
python Association/src/4_evaluation_recommendations.py
```

The last step compares both rule-mining methods with the popularity baseline and generates recommendation and evaluation visualizations.

### Recommend movies for a new user

Example:

```bash
python Association/src/4_evaluation_recommendations.py --movies "2948 - From Russia with Love (1963)" "2949 - Dr. No (1962)"
```

You can provide one or more liked movies. Use the exact `movieId - title` value from the dataset when possible.

### Association-rule metrics

- **Support:** how frequently the movie combination occurs in all transactions.
- **Confidence:** how often the consequent appears when the antecedent appears.
- **Lift:** how much stronger the association is compared with the consequent's general occurrence rate.

### Recommendation evaluation

The held-out evaluation uses 122 eligible test users. For each user, 20% of liked movies are hidden and the remaining movies are given to the recommender.

| K | Metric | Apriori | FP-Growth | Popularity Baseline |
|---:|---|---:|---:|---:|
| 15 | Hit Rate | 75.41% | 75.41% | 59.84% |
| 15 | Precision@K | 13.17% | 12.79% | 9.07% |
| 15 | Recall@K | 17.79% | 17.81% | 11.10% |
| 20 | Hit Rate | 78.69% | 77.05% | 63.93% |
| 20 | Precision@K | 11.76% | 11.23% | 8.03% |
| 20 | Recall@K | 20.31% | 20.04% | 13.37% |
| 50 | Hit Rate | 86.89% | 86.07% | 79.51% |
| 50 | Precision@K | 7.82% | 7.44% | 5.57% |
| 50 | Recall@K | 32.42% | 30.25% | 23.66% |
| 70 | Hit Rate | 90.98% | 87.70% | 86.07% |
| 70 | Precision@K | 6.64% | 6.18% | 5.13% |
| 70 | Recall@K | 37.76% | 35.21% | 29.23% |
| 90 | Hit Rate | 91.80% | 90.98% | 87.70% |
| 90 | Precision@K | 5.85% | 5.44% | 4.48% |
| 90 | Recall@K | 41.53% | 39.91% | 32.19% |

### Association visualizations

**Movie association network**

![Association rules network](assets/association_rules_network.png)

**Recommendation metrics across K**

![Association metrics vs K](assets/association_metrics_vs_k.png)

**Apriori and FP-Growth comparison**

![Association algorithm comparison](assets/association_algorithm_comparison.png)

---

## Results

All generated tables, model artifacts, and plots are saved inside each task's folder.

| Task | Main results folder |
|---|---|
| Classification | `Classification/Results/` |
| Regression | `Regression/Results/` |
| Association Rules | `Association/outputs/` |

---

## Assignment Requirements Checklist

| Requirement | Classification | Regression | Association Rules |
|---|---|---|---|
| A. Bring a dataset | Yes | Yes | Yes |
| B. Preprocessing | Yes | Yes | Yes |
| C. Train/Test split or CV | Stratified 80/20 + 5-fold CV | 80/20 | 80/20 by user |
| D. Predict new values | New-patient script + held-out predictions | New-house prediction script | New-user recommendation CLI |
| E. Actual vs predicted / recommendation evaluation | Test predictions and comparison plots | Actual vs predicted plots | Hidden movies vs recommendations |
| F. Evaluation metrics | Accuracy, Precision, Recall, F1, Confusion Matrix, ROC-AUC | MSE, RMSE, R² (also MAE) | Support, Confidence, Lift, Hit Rate, Precision@K, Recall@K |
| G. Supporting visualizations | Yes | Yes | Yes |

### Important interpretation notes

- The Classification target is already nearly balanced, so no oversampling method is applied.
- In Regression, outliers are identified and reported during EDA; the preprocessing script does not remove all IQR outliers.
- In Association Rules, scaling and class balancing are not relevant to the transaction-basket representation.
- The Association task evaluates recommendations against movies hidden from test users; this is the relevant actual-versus-recommended comparison for this task.

---

## Notes and Limitations

1. **Model compatibility:** scikit-learn `.pkl` files are version-sensitive. If a saved model fails to load, rerun the corresponding preprocessing/training steps under the installed environment to regenerate it.
2. **Classification notebooks:** local paths have been configured so the notebooks can run from the repository root or the `Classification/Notebooks` folder; Google Colab Drive mounting is no longer required.
3. **Association dependencies:** Apriori requires `apyori`, and FP-Growth requires `mlxtend`. Install all packages from the root `requirements.txt` before running the task.
4. **Team size:** the source archive does not contain a verified team roster. Complete the Team table with the actual 7–8 members.
5. **Dataset licensing and attribution:** retain the original dataset attribution and comply with the dataset provider's terms when publishing the repository.

---

## License

This repository was prepared for academic and educational purposes. Add a license file only if the project team has selected a license and has the rights to publish all included datasets and materials.

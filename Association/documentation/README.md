# Movie Recommendation Patterns (Association Rules)

Data Mining project, Association Rules task 3. Dataset: MovieLens small (100,836 ratings, 610 users, 9,724 movies), merged ratings + movie info.

## How to run
```
pip install pandas apyori scikit-learn matplotlib seaborn networkx
python src/1_eda_preprocessing.py
python src/2_transactions_basket.py
python src/3_apriori_rule_mining.py
python src/4_evaluation_recommendations.py
python src/4_evaluation_recommendations.py --movies "2948 - From Russia with Love (1963)"   # new user
```
Then open `notebooks/association_rules.ipynb` (needs `jupyter`) for the walkthrough of parts A-G.

## Task mapping
| Part | Where |
|---|---|
| A. Dataset | MovieLens, `dataset/` |
| B. Preprocessing | `src/1_eda_preprocessing.py`, `src/2_transactions_basket.py` |
| C. Train/test split | `src/2_transactions_basket.py` (80/20 by user, seed 42; rules mined on train only) |
| D. Predict new values | `src/4_evaluation_recommendations.py`, `outputs/recommendations/new_user_recommendations.csv` |
| E. Predicted vs actual | `outputs/visualizations/predicted_vs_actual.png`, `precision_recall_at_k.png` |
| F. Metrics | support, confidence, lift (`outputs/association_rules/`); hit rate, precision@k, recall@k (`outputs/recommendations/evaluation_summary.csv`) |
| G. Visualizations | `outputs/visualizations/` |

## Method
- Preprocessing: exact duplicates and rows with missing values removed. A movie counts as "liked" when rating >= 4. Each user is one transaction (list of liked movies); items are `movieId - title` so same-title movies stay distinct.
- Feature scaling and class imbalance do not apply: there is no target variable or numeric feature matrix, only baskets of items.
- Apriori (Apyori, as in the course slides): min support 0.02, min confidence 0.30, min lift 1.2, rule length 2.
- Recommender: rules whose antecedent is contained in a user's liked movies fire; unseen consequents are recommended. The new-user demo ranks recommendations by lift, then confidence. Hold-out evaluation ranks recommendations by confidence.
- Frequent itemsets: `MAX_LENGTH = 2`, so the mined itemsets contain pairs of movies rather than larger groups.
- Evaluation: test users with at least 5 liked movies are evaluated. For each user, 20% of liked movies are hidden and recommendations are generated from the remaining movies. Precision@K is total hits divided by (number of evaluated users × K); Recall@K is averaged across users. Hit rate is the proportion of users with at least one correct recommendation. The popularity baseline recommends the most-liked movies in the training set, breaking ties alphabetically.

## Results (122 test users)
| k | Precision (rules) | Precision (baseline) | Recall (rules) | Recall (baseline) | Hit rate |
|---|---|---|---|---|---|
| 5 | 0.202 | 0.131 | 0.099 | 0.063 | 0.615 |
| 10 | 0.146 | 0.101 | 0.133 | 0.090 | 0.672 |
| 20 | 0.114 | 0.080 | 0.201 | 0.134 | 0.779 |

33,535 rules found. Mean support 0.036, mean confidence 0.48, mean lift 3.15 (max 21.6). Strongest rules are franchise or same-director pairs (From Russia with Love -> Dr. No, Mad Max -> Road Warrior). The rules beat the popularity baseline at every k.

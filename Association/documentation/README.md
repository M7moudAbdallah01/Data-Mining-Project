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
- Recommender: rules whose antecedent is inside a user's liked movies fire; unseen consequents are ranked by lift for the new-user demo (movies most specifically watched together, e.g. Toy Story + Finding Nemo -> Monsters, Inc.) and by confidence in the evaluation (lift ranking surfaces rarer movies and scored below the popularity baseline: precision@10 0.066 vs 0.103).
- Evaluation: for each test user with >= 5 liked movies, 20% of liked movies are hidden, top-k recommendations are made from the rest, and hidden movies are the actual values. Baseline: recommend the k most-liked movies in the training set.

## Results (122 test users)
| k | Precision (rules) | Precision (baseline) | Recall (rules) | Recall (baseline) | Hit rate |
|---|---|---|---|---|---|
| 5 | 0.202 | 0.133 | 0.099 | 0.063 | 0.615 |
| 10 | 0.146 | 0.103 | 0.133 | 0.092 | 0.672 |
| 20 | 0.114 | 0.081 | 0.201 | 0.134 | 0.779 |

33,535 rules found. Mean support 0.036, mean confidence 0.48, mean lift 3.15 (max 21.6). Strongest rules are franchise or same-director pairs (From Russia with Love -> Dr. No, Mad Max -> Road Warrior). The rules beat the popularity baseline at every k.

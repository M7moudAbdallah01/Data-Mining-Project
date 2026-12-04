# Movie Recommendation Patterns with Association Rules

Data Mining project — Association Rules (Task 3).

This project uses association rule mining to recommend movies based on movies a user has already liked. It mines relationships between movies in users' baskets, then evaluates recommendations against movies held out from test users.

## Dataset

The project uses the **MovieLens small** dataset, containing 100,836 ratings from 610 users across 9,724 movies. The ratings data is merged with movie information before preprocessing.

## How to run

Run the commands from the project root:

```bash
pip install -r documentation/requirements.txt
python src/1_eda_preprocessing.py
python src/2_transactions_basket.py
python src/3_apriori_rule_mining.py
python src/4_evaluation_recommendations.py
```

To generate recommendations for a new user, provide movies they have liked:

```bash
python src/4_evaluation_recommendations.py --movies "2948 - From Russia with Love (1963)"
```

The walkthrough for parts A–G is in `notebooks/association_rules.ipynb` and requires Jupyter Notebook.

## Task mapping

| Part | Implementation / output |
|---|---|
| A. Dataset | MovieLens data in `dataset/` |
| B. Preprocessing and transactions | `src/1_eda_preprocessing.py`, `src/2_transactions_basket.py` |
| C. Train/test split | `src/2_transactions_basket.py` — 80/20 split by user, seed 42; rules are mined using training users only |
| D. Recommendations for a new user | `src/4_evaluation_recommendations.py`, `outputs/recommendations/new_user_recommendations.csv` |
| E. Predicted vs. actual results | `outputs/visualizations/predicted_vs_actual.png`, `precision_recall_at_k.png`, `metrics_vs_k.png` |
| F. Evaluation metrics | Support, confidence, and lift in `outputs/association_rules/`; hit rate, precision@k, and recall@k in `outputs/recommendations/` |
| G. Visualizations | `outputs/visualizations/` |

## Method

### Preprocessing and baskets

- Exact duplicate rows and rows with missing values are removed.
- A movie is treated as **liked** when its rating is at least 4.
- Each user is represented by one transaction containing the movies they liked.
- Items use the format `movieId - title`, so movies with the same title remain distinguishable.
- Feature scaling and class-imbalance handling are not applicable to this association-rule approach: the input consists of item baskets rather than a numeric feature matrix and target class.

### Association rule mining

The project uses the Apriori algorithm through Apyori, with the following settings:

| Parameter | Value |
|---|---:|
| Minimum support | 0.02 |
| Minimum confidence | 0.30 |
| Minimum lift | 1.20 |
| Maximum itemset length | 2 |

The maximum itemset length is set to 2, so the mined relationships are between pairs of movies.

### Recommendation generation

A rule is activated when all movies in its antecedent are present in the user's liked-movie basket. Movies in the rule's consequent that the user has not already liked become recommendation candidates.

- For the **new-user demonstration**, candidates are ranked by lift, then confidence.
- For the **held-out evaluation**, candidates are ranked by confidence, then lift.
- The popularity baseline recommends the most-liked movies in the training data. Ties are broken alphabetically to keep the results reproducible.

## Evaluation procedure and metrics

The data is split 80/20 by user using seed 42. Association rules are mined only from the training users. The evaluation is performed on **122 eligible test users**; users with fewer than five liked movies are excluded.

For each eligible test user, 20% of their liked movies are randomly held out (at least one movie), and the remaining movies are used as input to the recommender. The recommended list is compared with the held-out movies. The same hidden movies are used when comparing the association-rule recommender with the popularity baseline.

The metrics describe different aspects of recommendation quality:

- **Hit rate@k:** the proportion of evaluated users who receive at least one correct recommendation in their top-k list.
- **Precision@k:** the total number of correct recommendations across users divided by the total number of recommendation slots (`number of users × k`).
- **Recall@k:** the average, across users, of the proportion of each user's held-out movies that appear in their top-k recommendations.

The evaluation script calculates these metrics for every k from 1 through the length of the longest association-rule recommendation list. The full results are saved in `outputs/recommendations/evaluation_curve.csv`; the aggregate summary is saved in `evaluation_summary.csv`.

## Results

### Association rules compared with the popularity baseline

The following table shows selected k values from the evaluation. All values are percentages.

| k | Hit rate (rules) | Hit rate (baseline) | Precision (rules) | Precision (baseline) | Recall (rules) | Recall (baseline) |
|---:|---:|---:|---:|---:|---:|---:|
| 5 | 61.48% | 45.90% | 20.16% | 13.11% | 9.87% | 6.32% |
| 10 | 67.21% | 53.28% | 14.59% | 10.08% | 13.31% | 8.99% |
| 20 | 77.87% | 63.93% | 11.35% | 8.03% | 20.13% | 13.37% |

At these three cutoffs, the association-rule recommender performs better than the popularity baseline on all three reported metrics.

### How the metrics change with k

The metrics move differently as more recommendations are included:

- **Hit rate increases** as users have more opportunities to receive at least one relevant movie.
- **Recall increases** as the longer list can contain a larger share of each user's held-out movies.
- **Precision generally decreases** because additional recommendations include more movies that are not in the held-out set.

Across the full evaluated k range, the association-rule recommender has the following observed values:

| Metric | Observed result | Interpretation |
|---|---:|---|
| Highest hit rate | **92.62% at k = 125** | This is the maximum hit rate in the evaluated range. |
| Highest precision | **30.33% at k = 1** | Precision is highest for the shortest recommendation list. |
| Highest recall | **51.53% at k = 245** | This is the maximum recall in the evaluated range. |

As one point on the curve, hit rate first exceeds 90% at **k = 69** (90.16%). At that same k, precision is 6.72% and recall is 36.95%. The 90% value is simply an observation from the metric curve; it was not used as a project objective or as a model-optimization target.

The three metrics should not be treated as interchangeable. A high hit rate means that many users receive at least one relevant recommendation; it does not mean that most recommendations are relevant (precision), or that most of each user's hidden relevant movies were retrieved (recall).

The popularity baseline also remains useful context at larger k. For example, at k = 245 its hit rate is 94.26% and recall is 51.80%, compared with 92.62% and 51.53% for the association rules. At that k, association rules have slightly higher precision: 3.05% compared with 2.77% for the baseline.

### Association rule summary

The mining step produced **33,535 association rules**. Across these rules, mean support is 0.036, mean confidence is 0.481, and mean lift is 3.152; the maximum lift is 21.644. High-lift relationships include pairs such as *Dr. No* and *From Russia with Love*, and *Mad Max* and *The Road Warrior*.

## Outputs

- `outputs/association_rules/association_rules.csv` — mined association rules.
- `outputs/association_rules/frequent_itemsets.csv` — frequent itemsets.
- `outputs/recommendations/new_user_recommendations.csv` — recommendations for the example or supplied new user.
- `outputs/recommendations/test_user_evaluation.csv` — per-user held-out evaluation data.
- `outputs/recommendations/evaluation_summary.csv` — summary metrics at k = 5, 10, and 20, plus curve extrema.
- `outputs/recommendations/evaluation_curve.csv` — metric values across the full k range for both the association-rule recommender and popularity baseline.
- `outputs/visualizations/` — charts for the dataset, mined rules, recommendations, and evaluation metrics.

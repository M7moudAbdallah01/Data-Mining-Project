# Movie Recommendation Patterns with Association Rules

Data Mining project — Association Rules (Task 3).

This project uses association rule mining to recommend movies based on movies a user has already liked. It mines relationships between movies in users' baskets, generates recommendation candidates from matching rules, and evaluates those recommendations against movies hidden from test users.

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

The walkthrough for parts A–G is in `notebooks/association_rules.ipynb`. Run the scripts above before opening the notebook so its saved data and visualizations are available.

## Task mapping

| Part | Implementation / output |
|---|---|
| A. Dataset | MovieLens data in `dataset/` |
| B. Preprocessing and transactions | `src/1_eda_preprocessing.py`, `src/2_transactions_basket.py` |
| C. Train/test split | `src/2_transactions_basket.py` — 80/20 split by user; seed 42; rules are mined using training users only |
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

Each activated rule contributes a ranking score of:

\[
\text{rule score} = \text{confidence} \times \text{lift}
\]

When multiple activated rules recommend the same movie, their scores are **summed**. Candidates are sorted by this cumulative score, with the strongest individual rule score used as a tie-breaker. This rewards candidates supported by multiple matching rules.

The same ranking method is used for the new-user demonstration and the held-out evaluation. In `new_user_recommendations.csv`, `ranking_score` is the cumulative score; `best_rule_confidence` and `best_rule_lift` describe the strongest single contributing rule.

The popularity baseline recommends the most-liked movies in the training data. Ties are broken alphabetically to keep the results reproducible.

## Evaluation procedure and metrics

The data is split 80/20 by user using seed 42. Association rules are mined only from the training users. The evaluation is performed on **122 eligible test users**; users with fewer than five liked movies are excluded.

For each eligible test user, 20% of their liked movies are randomly held out (at least one movie), and the remaining movies are used as input to the recommender. The recommended list is compared with the held-out movies. The same hidden movies are used when comparing the association-rule recommender with the popularity baseline.

The metrics describe different aspects of recommendation quality:

- **Hit rate@k:** the proportion of evaluated users who receive at least one correct recommendation in their top-k list.
- **Precision@k:** the total number of correct recommendations across users divided by the total number of recommendation slots (`number of users × k`).
- **Recall@k:** the average, across users, of the proportion of each user's held-out movies that appear in their top-k recommendations.

The evaluation curve is reported for **k = 1 through k = 90**. This cutoff keeps the comparison focused on recommendation lists of a manageable size; it is a reporting choice, not a target. Performance beyond k = 90 is outside the reported comparison, so these results should not be interpreted as showing that the association rules remain ahead of the baseline for very long recommendation lists. The full curve for this range is saved in `outputs/recommendations/evaluation_curve.csv`.

## Results

### Association rules compared with the popularity baseline

The table shows selected cutoffs from the reported range. All values are percentages.

| k | Hit rate (rules) | Hit rate (baseline) | Precision (rules) | Precision (baseline) | Recall (rules) | Recall (baseline) |
|---:|---:|---:|---:|---:|---:|---:|
| 5 | 65.57% | 45.90% | 19.84% | 13.11% | 10.72% | 6.32% |
| 10 | **72.13%** | 53.28% | **15.98%** | 10.08% | **15.57%** | 8.99% |
| 20 | 78.69% | 63.93% | 11.76% | 8.03% | 20.31% | 13.37% |
| 90 | 91.80% | 87.70% | 5.85% | 4.48% | 41.53% | 32.19% |

At k = 10, the association-rule recommender performs better than the popularity baseline on all three metrics. It also remains ahead of the baseline at k = 90. Precision decreases as k increases because the longer lists include more recommendations that are not in the held-out set, while recall generally rises as more candidates are considered.

### Metric values within the reported range

Within k = 1–90, the highest hit rate is **91.80% at k = 79**, the highest precision is **27.05% at k = 1**, and the highest recall is **41.53% at k = 90**. These are observed results within the reported range, not project targets or claims about values beyond k = 90.

Hit rate, precision, and recall should not be treated as interchangeable. A high hit rate means that many users receive at least one relevant recommendation; it does not mean that most recommendations are relevant (precision), or that most of each user's hidden relevant movies were retrieved (recall).

### Association rule summary

The mining step produced **33,535 association rules**. Across these rules, mean support is 0.036, mean confidence is 0.481, and mean lift is 3.152; the maximum lift is 21.644. High-lift relationships include pairs such as *Dr. No* and *From Russia with Love*, and *Mad Max* and *The Road Warrior*.

## Outputs

- `outputs/association_rules/association_rules.csv` — mined association rules.
- `outputs/association_rules/frequent_itemsets.csv` — frequent itemsets.
- `outputs/recommendations/new_user_recommendations.csv` — recommendations for the example or supplied new user, including cumulative ranking scores.
- `outputs/recommendations/new_user_input.json` — liked movies used for the latest new-user demonstration.
- `outputs/recommendations/test_user_evaluation.csv` — per-user held-out evaluation data.
- `outputs/recommendations/evaluation_summary.csv` — summary metrics at k = 5, 10, 20, and 90, plus extrema within k = 1–90.
- `outputs/recommendations/evaluation_curve.csv` — hit rate, precision, and recall across k = 1–90 for both recommenders.
- `outputs/visualizations/metrics_vs_k.png` — metric curves for association rules and popularity baseline, through k = 90.
- `outputs/visualizations/precision_recall_at_k.png` — selected-cutoff comparison.
- `outputs/visualizations/` — remaining charts for the dataset and mined association rules.

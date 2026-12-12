# Movie Recommendation Patterns with Association Rules

Data Mining project — Association Rules (Task 3).

This project uses association rule mining to recommend movies based on movies a user has already liked. It compares **Apriori** (support 0.02, confidence 0.30) with **FP-Growth** (support 0.03, confidence 0.20). Each mines relationships between movies in users' baskets, generates recommendation candidates from matching rules, and evaluates those recommendations against movies hidden from test users.

## Dataset

The project uses the **MovieLens small** dataset, containing 100,836 ratings from 610 users across 9,724 movies. The ratings data is merged with movie information before preprocessing.

## How to run

Run the commands from the project root:

```bash
pip install -r documentation/requirements.txt
python src/1_eda_preprocessing.py
python src/2_transactions_basket.py
python src/3_apriori_rule_mining.py
python src/03_fpgrowth_rule_mining.py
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
| F. Evaluation metrics | Support, confidence, and lift in `outputs/association_rules/` and `outputs/fpgrowth_rules/`; hit rate, precision@k, and recall@k in `outputs/recommendations/` |
| G. Visualizations | `outputs/visualizations/` |

## Method

### Preprocessing and baskets

- Exact duplicate rows and rows with missing values are removed.
- A movie is treated as **liked** when its rating is at least 4.
- Each user is represented by one transaction containing the movies they liked.
- Items use the format `movieId - title`, so movies with the same title remain distinguishable.
- Feature scaling and class-imbalance handling are not applicable to this association-rule approach: the input consists of item baskets rather than a numeric feature matrix and target class.

### Association rule mining

Apriori runs through Apyori and FP-Growth through mlxtend (`pip install mlxtend`).

| Parameter | Apriori | FP-Growth |
|---|---:|---:|
| Minimum support | 0.02 | 0.03 |
| Minimum confidence | 0.30 | 0.20 |
| Minimum lift | 1.20 | 1.20 |
| Maximum itemset length | 2 | 2 |

Apriori and FP-Growth are both exact algorithms: with identical thresholds they find the same frequent itemsets. The differences here therefore come from the chosen support and confidence thresholds, not from the algorithms themselves. This compares two configurations, and says nothing about speed.

### Recommendation generation

A rule is activated when all movies in its antecedent are present in the user's liked-movie basket. Movies in the rule's consequent that the user has not already liked become recommendation candidates.

Each activated rule contributes a ranking score of:

\[
\text{rule score} = \text{confidence} \times \text{lift}
\]

When multiple activated rules recommend the same movie, their scores are **summed**. Candidates are sorted by this cumulative score, with the strongest individual rule score used as a tie-breaker. This rewards candidates supported by multiple matching rules.

Both rule sets use the same ranking method, which is also used for the new-user demonstration and the held-out evaluation. In `new_user_recommendations.csv`, `ranking_score` is the cumulative score; `best_rule_confidence` and `best_rule_lift` describe the strongest single contributing rule.

The popularity baseline recommends the most-liked movies in the training data. Ties are broken alphabetically to keep the results reproducible.

## Evaluation procedure and metrics

The data is split 80/20 by user using seed 42. Both sets of rules are mined only from the training users. The evaluation is performed on **122 eligible test users**; users with fewer than five liked movies are excluded.

For each eligible test user, 20% of their liked movies are randomly held out (at least one movie), and the remaining movies are used as input to the recommender. The recommended list is compared with the held-out movies. The same hidden movies are used when comparing Apriori, FP-Growth and the popularity baseline.

The metrics describe different aspects of recommendation quality:

- **Hit rate@k:** the proportion of evaluated users who receive at least one correct recommendation in their top-k list.
- **Precision@k:** the total number of correct recommendations across users divided by the total number of recommendation slots (`number of users × k`).
- **Recall@k:** the average, across users, of the proportion of each user's held-out movies that appear in their top-k recommendations.

Metrics are compared at k = 15, 20, 50, 70 and 90. The evaluation curve is reported for **k = 1 through k = 90**. This cutoff keeps the comparison focused on recommendation lists of a manageable size; it is a reporting choice, not a target. Performance beyond k = 90 is outside the reported comparison, so these results should not be interpreted as showing that the association rules remain ahead of the baseline for very long recommendation lists. The full curve for this range is saved in `outputs/recommendations/evaluation_curve.csv`.

## Results

### Apriori vs FP-Growth

| k | Metric | Apriori | FP-Growth | Popularity baseline |
|---:|---|---:|---:|---:|
| 15 | Hit rate | 75.41% | 75.41% | 59.84% |
| 15 | Precision | 13.17% | 12.79% | 9.07% |
| 15 | Recall | 17.79% | 17.81% | 11.10% |
| 20 | Hit rate | 78.69% | 77.05% | 63.93% |
| 20 | Precision | 11.76% | 11.23% | 8.03% |
| 20 | Recall | 20.31% | 20.04% | 13.37% |
| 50 | Hit rate | 86.89% | 86.07% | 79.51% |
| 50 | Precision | 7.82% | 7.44% | 5.57% |
| 50 | Recall | 32.42% | 30.25% | 23.66% |
| 70 | Hit rate | 90.98% | 87.70% | 86.07% |
| 70 | Precision | 6.64% | 6.18% | 5.13% |
| 70 | Recall | 37.76% | 35.21% | 29.23% |
| 90 | Hit rate | 91.80% | 90.98% | 87.70% |
| 90 | Precision | 5.85% | 5.44% | 4.48% |
| 90 | Recall | 41.53% | 39.91% | 32.19% |

- At k = 15 the two are practically tied: same hit rate (75.41%), Apriori slightly ahead on precision, FP-Growth marginally ahead on recall.
- From k = 20 upwards Apriori is ahead on all three metrics. The largest recall gap among the selected values is at k = 70 (37.76% vs 35.21%).
- Both beat the popularity baseline on all three metrics at every selected k.
- FP-Growth produces about 37% fewer rules (21,010 vs 33,535). The two rule sets share 15,521 rules.

### Rule statistics

| Statistic | Apriori | FP-Growth |
|---|---:|---:|
| Rules | 33,535 | 21,010 |
| Mean support | 0.036 | 0.049 |
| Mean confidence | 0.481 | 0.423 |
| Mean lift | 3.152 | 2.629 |
| Minimum lift | 1.200 | 1.200 |
| Median lift | 2.706 | 2.393 |
| Maximum lift | 21.644 | 15.584 |

FP-Growth's higher support threshold keeps more common pairs (higher mean support) and drops rarer ones, including many high-lift pairs. Its lower confidence threshold lowers the mean confidence.

## Outputs

- `outputs/association_rules/` — Apriori rules and frequent itemsets.
- `outputs/fpgrowth_rules/` — FP-Growth rules and frequent itemsets.
- `outputs/recommendations/new_user_recommendations.csv` — top 15 recommendations from each algorithm for the same new user.
- `outputs/recommendations/new_user_input.json` — liked movies used for that demonstration.
- `outputs/recommendations/test_user_evaluation.csv` — per-user held-out results.
- `outputs/recommendations/evaluation_summary.csv` — metrics at k = 15, 20, 50, 70 and 90 for Apriori, FP-Growth and the baseline.
- `outputs/recommendations/evaluation_curve.csv` — metrics for every k from 1 to 90.
- `outputs/recommendations/rule_comparison.csv` — rule statistics for both algorithms.
- `outputs/visualizations/rule_comparison.png`, `rules_scatter.png`, `top_rules_lift.png`, `rules_network.png` — rule comparisons.
- `outputs/visualizations/metrics_vs_k.png`, `precision_recall_at_k.png` (also includes hit rate), `predicted_vs_actual.png` — evaluation comparisons.
- `outputs/visualizations/` — remaining dataset charts.

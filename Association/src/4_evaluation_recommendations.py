"""
Step 4: compare Apriori and FP-Growth rules: recommendations (part D), hold-out
evaluation (parts C/E/F) and visualizations (part G).

Needs the outputs of both 3_apriori_rule_mining.py and 03_fpgrowth_rule_mining.py.

Run:  python src/4_evaluation_recommendations.py
Predict for a new user:
      python src/4_evaluation_recommendations.py --movies "2948 - From Russia with Love (1963)"
"""
import argparse
import json
import random
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import networkx as nx
import pandas as pd
import seaborn as sns

BASE_DIR = Path(__file__).resolve().parent.parent
PROCESSED = BASE_DIR / "outputs" / "processed_data"
RULE_FILES = {
    "apriori": BASE_DIR / "outputs" / "association_rules" / "association_rules.csv",
    "fpgrowth": BASE_DIR / "outputs" / "fpgrowth_rules" / "association_rules.csv",
}
LABELS = {
    "apriori": "Apriori (sup 0.02, conf 0.30)",
    "fpgrowth": "FP-Growth (sup 0.03, conf 0.20)",
    "baseline": "Popularity baseline",
}
COLORS = {"apriori": "tab:blue", "fpgrowth": "tab:orange", "baseline": "tab:gray"}
METRICS = {"hit_rate": "Hit rate", "precision": "Precision", "recall": "Recall"}
REC_DIR = BASE_DIR / "outputs" / "recommendations"
VIS_DIR = BASE_DIR / "outputs" / "visualizations"
REC_DIR.mkdir(parents=True, exist_ok=True)
VIS_DIR.mkdir(parents=True, exist_ok=True)

KS = [15, 20, 50, 70, 90]
MAX_EVAL_K = 90       # report curves for practical recommendation lists up to 90 movies
HIDE_FRAC = 0.20      # share of each test user's liked movies that is hidden
MIN_BASKET = 5        # test users with fewer liked movies are skipped
SEED = 42
SEP = " | "
RANK_BY = "confidence_lift"  # rank by confidence × lift, then confidence and lift
DEMO_RANK_BY = "confidence_lift"  # keep the new-user demo consistent with evaluation

ap = argparse.ArgumentParser()
ap.add_argument("--movies", nargs="*", help='liked movies of a NEW user, e.g. "2948 - From Russia with Love (1963)"')
args = ap.parse_args()


def name(item):
    """'2948 - Dr. No (1962)' -> 'Dr. No (1962)' (for plot labels)."""
    t = item.split(" - ", 1)[-1]
    return t if len(t) <= 30 else t[:29] + "…"


def label(items):
    return " + ".join(name(i) for i in sorted(items))


def save_fig(filename):
    plt.tight_layout()
    plt.savefig(VIS_DIR / filename, dpi=150)
    plt.close()
    print("Saved plot:", filename)


# ---------------------------------------------------------------- load
print("=" * 55 + "\nSTEP 1: Loading data\n" + "=" * 55)
rules = {algo: pd.read_csv(path) for algo, path in RULE_FILES.items()}
train = json.load(open(PROCESSED / "train_transactions.json", encoding="utf-8"))
test = json.load(open(PROCESSED / "test_transactions.json", encoding="utf-8"))
cleaned = pd.read_csv(PROCESSED / "movie_cleaned.csv")
print(f"Train users: {len(train)} | test users: {len(test)}")
for algo, df in rules.items():
    print(f"{LABELS[algo]}: {len(df)} rules")

compiled = {
    algo: [
        (set(a.split(SEP)), set(c.split(SEP)), conf, lift)
        for a, c, conf, lift in zip(df["antecedents"], df["consequents"], df["confidence"], df["lift"])
    ]
    for algo, df in rules.items()
}


# ---------------------------------------------------------------- recommender (part D)
def recommend(algo, liked, top_n=15, rank_by=None):
    """Recommend unseen consequents, summing confidence × lift across matching rules."""
    rank_by = rank_by or RANK_BY
    liked = set(liked)
    scores = {}
    for ante, cons, conf, lift in compiled[algo]:
        if ante <= liked:
            for movie in cons - liked:
                rule_score = conf * lift if rank_by == "confidence_lift" else (lift if rank_by == "lift" else conf)
                if movie not in scores:
                    scores[movie] = {
                        "ranking_score": 0.0,
                        "best_rule_score": -1.0,
                        "best_rule_confidence": conf,
                        "best_rule_lift": lift,
                    }
                scores[movie]["ranking_score"] += rule_score
                if rule_score > scores[movie]["best_rule_score"]:
                    scores[movie]["best_rule_score"] = rule_score
                    scores[movie]["best_rule_confidence"] = conf
                    scores[movie]["best_rule_lift"] = lift

    ranked = sorted(
        scores.items(),
        key=lambda item: (item[1]["ranking_score"], item[1]["best_rule_score"], item[0]),
        reverse=True,
    )
    results = [
        (movie, values["ranking_score"], values["best_rule_confidence"], values["best_rule_lift"])
        for movie, values in ranked
    ]
    return results if top_n is None else results[:top_n]

print("\n" + "=" * 55 + "\nSTEP 2: Recommendations for a new user (part D)\n" + "=" * 55)
all_items = sorted({m for t in train + test for m in t})
antecedent_items = {m for c in compiled.values() for a, _, _, _ in c for m in a}


def resolve(text):
    """Match user text to an item. Accepts '1 - Toy Story (1995)' or just 'Toy Story (1995)' (case-insensitive)."""
    t = text.strip().lower()
    for it in all_items:
        if it.lower() == t or it.split(" - ", 1)[-1].lower() == t:
            return it
    hits = [it for it in all_items if t in it.lower()]
    return hits[0] if len(hits) == 1 else None


if args.movies:
    new_user = []
    for text in args.movies:
        item = resolve(text)
        if item is None:
            print(f"  ! not found in the liked-movie data (check spelling/year): {text}")
        elif item not in antecedent_items:
            print(f"  ! found, but too rare to appear in any rule (below both support thresholds): {item}")
            new_user.append(item)
        else:
            new_user.append(item)
else:  # default demo: antecedents of the 3 strongest FP-Growth rules (both models can fire on these)
    new_user = sorted({m for a, _, _, _ in compiled["fpgrowth"][:3] for m in a})
print("New user liked:")
for m in new_user:
    print("  -", m)
demo = []
for algo in rules:
    recs_df = pd.DataFrame(
        recommend(algo, new_user, top_n=15, rank_by=DEMO_RANK_BY),
        columns=["recommended_movie", "ranking_score", "best_rule_confidence", "best_rule_lift"],
    )
    print(f"\n{LABELS[algo]}:")
    print(recs_df.to_string(index=False) if len(recs_df) else "No rule matches these movies.")
    recs_df.insert(0, "rank", range(1, len(recs_df) + 1))
    recs_df.insert(0, "algorithm", algo)
    demo.append(recs_df)
pd.concat(demo).to_csv(REC_DIR / "new_user_recommendations.csv", index=False)
json.dump(new_user, open(REC_DIR / "new_user_input.json", "w", encoding="utf-8"), ensure_ascii=False, indent=2)

# ---------------------------------------------------------------- hold-out evaluation (parts C/E/F)
print("\n" + "=" * 55 + "\nSTEP 3: Hold-out evaluation on test users\n" + "=" * 55)
rng = random.Random(SEED)
popularity_counts = pd.Series([m for t in train for m in t]).value_counts()
# Sort ties by movie name so baseline results are reproducible across runs.
popularity = sorted(
    popularity_counts.items(),
    key=lambda item: (-item[1], item[0]),
)
popularity_items = [movie for movie, _ in popularity]

MODELS = list(LABELS)  # apriori, fpgrowth, baseline
rows = []
records = []
for i, basket in enumerate(test):
    movies = list(basket)
    if len(movies) < MIN_BASKET:
        continue
    rng.shuffle(movies)
    n_hide = max(1, int(len(movies) * HIDE_FRAC))
    hidden, visible = set(movies[:n_hide]), set(movies[n_hide:])
    ranked = {algo: [m for m, _, _, _ in recommend(algo, visible, top_n=None)] for algo in rules}
    ranked["baseline"] = [m for m in popularity_items if m not in visible]
    row = {"test_user_index": i, "n_visible": len(visible), "n_hidden": n_hide}
    for model in MODELS:
        for k in KS:
            row[f"{model}_n_rec@{k}"] = len(ranked[model][:k])
            row[f"{model}_hits@{k}"] = len(set(ranked[model][:k]) & hidden)
    rows.append(row)
    records.append({"hidden": hidden, "ranked": ranked})
per_user = pd.DataFrame(rows)
n_users = len(records)

curve_rows = []
for k in range(1, MAX_EVAL_K + 1):
    row = {"k": k}
    for model in MODELS:
        hits = [len(set(r["ranked"][model][:k]) & r["hidden"]) for r in records]
        row[f"{model}_hit_rate"] = sum(h > 0 for h in hits) / n_users
        row[f"{model}_precision"] = sum(hits) / (n_users * k)
        row[f"{model}_recall"] = sum(h / len(r["hidden"]) for h, r in zip(hits, records)) / n_users
    curve_rows.append(row)
metric_curve = pd.DataFrame(curve_rows)
metric_curve.to_csv(REC_DIR / "evaluation_curve.csv", index=False)

# one row per metric, one column per model
summary = {"test_users_evaluated": {model: n_users for model in MODELS}}
summary["users_with_any_recommendation"] = {
    model: (per_user[f"{model}_n_rec@{KS[0]}"] > 0).mean() for model in MODELS
}
for k in KS:
    for metric in METRICS:
        summary[f"{metric}@{k}"] = {
            model: metric_curve.loc[metric_curve["k"] == k, f"{model}_{metric}"].iloc[0]
            for model in MODELS
        }
for metric in METRICS:
    best = {m: metric_curve.loc[metric_curve[f"{m}_{metric}"].idxmax()] for m in MODELS}
    summary[f"highest_{metric}_up_to_k{MAX_EVAL_K}"] = {m: best[m][f"{m}_{metric}"] for m in MODELS}
    summary[f"k_at_highest_{metric}"] = {m: best[m]["k"] for m in MODELS}
summary = pd.DataFrame(summary).T.rename_axis("metric")
print(summary.round(4).to_string())
per_user.to_csv(REC_DIR / "test_user_evaluation.csv", index=False)
summary.to_csv(REC_DIR / "evaluation_summary.csv")

rule_summary = pd.DataFrame({
    algo: {
        "rules": len(df),
        "mean_support": df["support"].mean(),
        "mean_confidence": df["confidence"].mean(),
        "mean_lift": df["lift"].mean(),
        "min_lift": df["lift"].min(),
        "median_lift": df["lift"].median(),
        "max_lift": df["lift"].max(),
    }
    for algo, df in rules.items()
}).rename_axis("metric")
print("\nRule statistics:")
print(rule_summary.round(3).to_string())
rule_summary.to_csv(REC_DIR / "rule_comparison.csv")

# ---------------------------------------------------------------- visualizations (part G + E)
print("\n" + "=" * 55 + "\nSTEP 4: Visualizations\n" + "=" * 55)
sns.set_theme(style="whitegrid")

sns.countplot(x="rating", data=cleaned, color="steelblue")
plt.title("Ratings distribution (cleaned data)")
save_fig("ratings_distribution.png")

sizes = pd.Series([len(t) for t in train + test])
sns.histplot(sizes, bins=30, color="seagreen")
plt.title("Basket size: liked movies per user"); plt.xlabel("Liked movies")
save_fig("basket_size.png")

top_movies = pd.Series([m for t in train for m in t]).value_counts().head(15)[::-1]
plt.barh([name(m) for m in top_movies.index], top_movies.values, color="darkorange")
plt.title("Most liked movies (train users)"); plt.xlabel("Users who liked it")
save_fig("top_movies.png")

# rule statistics side by side
fig, axes = plt.subplots(2, 4, figsize=(16, 8))
for ax, stat in zip(axes.flat, rule_summary.index):
    bars = ax.bar(["Apriori", "FP-Growth"], rule_summary.loc[stat, list(rules)],
                  color=[COLORS[a] for a in rules])
    ax.bar_label(bars, fmt="%.0f" if stat == "rules" else "%.3f")
    ax.set_title(stat.replace("_", " ").capitalize())
    ax.margins(y=0.12)
save_fig("rule_comparison.png")

fig, axes = plt.subplots(1, 2, figsize=(14, 5), sharex=True, sharey=True)
vmin = min(df["lift"].min() for df in rules.values())
vmax = max(df["lift"].max() for df in rules.values())
for ax, (algo, df) in zip(axes, rules.items()):
    sc = ax.scatter(df["support"], df["confidence"], c=df["lift"], cmap="viridis",
                    vmin=vmin, vmax=vmax, alpha=0.7, s=14)
    ax.set_title(LABELS[algo]); ax.set_xlabel("Support"); ax.set_ylabel("Confidence")
fig.colorbar(sc, ax=axes, label="Lift")
plt.savefig(VIS_DIR / "rules_scatter.png", dpi=150, bbox_inches="tight")
plt.close()
print("Saved plot: rules_scatter.png")


def unique_pairs(df):
    """A->B and B->A share lift; keep each movie pair once."""
    keys = [frozenset(a.split(SEP)) | frozenset(c.split(SEP))
            for a, c in zip(df["antecedents"], df["consequents"])]
    return df.assign(key=keys).sort_values(["lift", "confidence"], ascending=False).drop_duplicates("key")


fig, axes = plt.subplots(2, 1, figsize=(12, 10))
for ax, (algo, df) in zip(axes, rules.items()):
    top = unique_pairs(df).head(10).iloc[::-1]
    labels = [f"{label(a.split(SEP))} → {label(c.split(SEP))}"
              for a, c in zip(top["antecedents"], top["consequents"])]
    ax.barh(labels, top["lift"], color=COLORS[algo])
    ax.set_xlabel("Lift"); ax.set_title(f"Top 10 rules by lift: {LABELS[algo]}")
save_fig("top_rules_lift.png")

fig, axes = plt.subplots(1, 2, figsize=(22, 10))
for ax, (algo, df) in zip(axes, rules.items()):
    g = nx.DiGraph()
    for r in unique_pairs(df).head(15).itertuples():
        g.add_edge(label(r.antecedents.split(SEP)), label(r.consequents.split(SEP)))
    nx.draw_networkx(g, nx.spring_layout(g, seed=1, k=1.2), ax=ax, node_color="lightblue",
                     node_size=1400, font_size=7, arrows=True)
    ax.set_title(f"Top 15 rules: {LABELS[algo]}"); ax.axis("off")
save_fig("rules_network.png")

# hit rate, precision and recall at the selected k values
x = range(len(KS)); w = 0.27
fig, axes = plt.subplots(1, 3, figsize=(18, 5))
for ax, (metric, title) in zip(axes, METRICS.items()):
    for offset, model in zip((-w, 0, w), MODELS):
        ax.bar([i + offset for i in x], [summary.loc[f"{metric}@{k}", model] for k in KS], w,
               label=LABELS[model], color=COLORS[model])
    ax.set_xticks(list(x)); ax.set_xticklabels([f"k={k}" for k in KS])
    ax.set_title(f"{title}@k")
fig.legend(*axes[0].get_legend_handles_labels(), loc="upper center", ncol=3, bbox_to_anchor=(0.5, 0))
fig.tight_layout()
plt.savefig(VIS_DIR / "precision_recall_at_k.png", dpi=150, bbox_inches="tight")
plt.close()
print("Saved plot: precision_recall_at_k.png")

fig, axes = plt.subplots(1, 3, figsize=(18, 5))
for ax, (metric, title) in zip(axes, METRICS.items()):
    for model in MODELS:
        ax.plot(metric_curve["k"], metric_curve[f"{model}_{metric}"], label=LABELS[model],
                color=COLORS[model], linewidth=2, marker="o", markevery=[k - 1 for k in KS])
    ax.set_title(f"{title}@k")
    ax.set_xlabel("Number of recommendations (k)")
    ax.set_ylabel("Score")
    ax.set_xlim(1, MAX_EVAL_K + 1)
    ax.set_ylim(bottom=0)
axes[0].legend(fontsize=8, loc="lower right")
fig.suptitle("Apriori vs FP-Growth across k")
save_fig("metrics_vs_k.png")

# predicted vs actual: average counts per test user
first_k = KS[0]
categories = ["Actually liked\n(hidden)", "Recommended", "Correct", "Incorrect"]
w = 0.38
plt.figure(figsize=(10, 5.5))
for offset, algo in zip((-w / 2, w / 2), rules):
    recommended = per_user[f"{algo}_n_rec@{first_k}"]
    correct = per_user[f"{algo}_hits@{first_k}"]
    values = [per_user["n_hidden"].mean(), recommended.mean(), correct.mean(), (recommended - correct).mean()]
    bars = plt.bar([i + offset for i in range(len(categories))], values, w,
                   label=LABELS[algo], color=COLORS[algo])
    plt.bar_label(bars, fmt="%.2f", fontsize=9)
plt.xticks(range(len(categories)), categories)
plt.ylabel("Average movies per test user")
plt.title(f"Predicted vs actual (top {first_k} recommendations)")
plt.margins(y=0.12)
plt.legend()
save_fig("predicted_vs_actual.png")

print("\n" + "=" * 55 + "\nEVALUATION & RECOMMENDATIONS COMPLETED!\n" + "=" * 55)
print("Outputs:", REC_DIR, "and", VIS_DIR)

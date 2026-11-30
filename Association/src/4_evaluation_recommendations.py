"""
Step 4: recommendations (part D), hold-out evaluation (parts C/E/F) and visualizations (part G).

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
RULES_FILE = BASE_DIR / "outputs" / "association_rules" / "association_rules.csv"
REC_DIR = BASE_DIR / "outputs" / "recommendations"
VIS_DIR = BASE_DIR / "outputs" / "visualizations"
REC_DIR.mkdir(parents=True, exist_ok=True)
VIS_DIR.mkdir(parents=True, exist_ok=True)

KS = [5, 10, 20]
HIDE_FRAC = 0.20      # share of each test user's liked movies that is hidden
MIN_BASKET = 5        # test users with fewer liked movies are skipped
SEED = 42
SEP = " | "
RANK_BY = "confidence"     # ranking used in the hold-out evaluation (best precision/recall)
DEMO_RANK_BY = "lift"      # ranking used for the new-user demo: movies most specifically watched together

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
rules_df = pd.read_csv(RULES_FILE)
train = json.load(open(PROCESSED / "train_transactions.json", encoding="utf-8"))
test = json.load(open(PROCESSED / "test_transactions.json", encoding="utf-8"))
cleaned = pd.read_csv(PROCESSED / "movie_cleaned.csv")
print(f"Rules: {len(rules_df)} | train users: {len(train)} | test users: {len(test)}")

compiled = [
    (set(a.split(SEP)), set(c.split(SEP)), conf, lift)
    for a, c, conf, lift in zip(rules_df["antecedents"], rules_df["consequents"],
                                rules_df["confidence"], rules_df["lift"])
]


# ---------------------------------------------------------------- recommender (part D)
def recommend(liked, top_n=10, rank_by=None):
    """Fire every rule whose antecedent is inside the liked set; rank unseen consequents."""
    rank_by = rank_by or RANK_BY
    liked = set(liked)
    scores = {}
    for ante, cons, conf, lift in compiled:
        if ante <= liked:
            key = (lift, conf) if rank_by == "lift" else (conf, lift)
            for m in cons - liked:
                if m not in scores or key > scores[m][0]:
                    scores[m] = (key, conf, lift)
    ranked = sorted(scores.items(), key=lambda kv: kv[1][0], reverse=True)
    return [(m, c, l) for m, (_, c, l) in ranked[:top_n]]


print("\n" + "=" * 55 + "\nSTEP 2: Recommendations for a new user (part D)\n" + "=" * 55)
all_items = sorted({m for t in train + test for m in t})
antecedent_items = {m for a, _, _, _ in compiled for m in a}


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
            print(f"  ! found, but too rare to appear in any rule (support < MIN_SUPPORT): {item}")
            new_user.append(item)
        else:
            new_user.append(item)
else:  # default demo: antecedents of the 3 strongest rules
    new_user = sorted({m for a, _, _, _ in compiled[:3] for m in a})
print("New user liked:")
for m in new_user:
    print("  -", m)
recs = recommend(new_user, top_n=10, rank_by=DEMO_RANK_BY)
recs_df = pd.DataFrame(recs, columns=["recommended_movie", "confidence", "lift"])
print("\nRecommended:" if recs else "\nNo rule matches these movies.")
print(recs_df.to_string(index=False))
recs_df.to_csv(REC_DIR / "new_user_recommendations.csv", index=False)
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

rows = []
for i, basket in enumerate(test):
    movies = list(basket)
    if len(movies) < MIN_BASKET:
        continue
    rng.shuffle(movies)
    n_hide = max(1, int(len(movies) * HIDE_FRAC))
    hidden, visible = set(movies[:n_hide]), set(movies[n_hide:])
    base_rank = [m for m in popularity_items if m not in visible]
    row = {"test_user_index": i, "n_visible": len(visible), "n_hidden": n_hide}
    for k in KS:
        rec = {m for m, _, _ in recommend(visible, top_n=k)}
        row[f"n_rec@{k}"] = len(rec)
        row[f"hits@{k}"] = len(rec & hidden)
        row[f"base_hits@{k}"] = len(set(base_rank[:k]) & hidden)
    rows.append(row)
per_user = pd.DataFrame(rows)

summary = {"test_users_evaluated": len(per_user),
           "users_with_any_recommendation": (per_user["n_rec@10"] > 0).mean()}
for k in KS:
    n = len(per_user)
    summary[f"hit_rate@{k}"] = (per_user[f"hits@{k}"] > 0).mean()
    summary[f"precision@{k}"] = per_user[f"hits@{k}"].sum() / (n * k)
    summary[f"recall@{k}"] = (per_user[f"hits@{k}"] / per_user["n_hidden"]).mean()
    summary[f"baseline_precision@{k}"] = per_user[f"base_hits@{k}"].sum() / (n * k)
    summary[f"baseline_recall@{k}"] = (per_user[f"base_hits@{k}"] / per_user["n_hidden"]).mean()
summary = pd.Series(summary)
print(summary.round(4).to_string())
per_user.to_csv(REC_DIR / "test_user_evaluation.csv", index=False)
summary.rename_axis("metric").to_frame("value").to_csv(
    REC_DIR / "evaluation_summary.csv"
)

print("\nRule metrics (support / confidence / lift):")
print(rules_df[["support", "confidence", "lift"]].describe().loc[["count", "mean", "min", "max"]].round(3))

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

sc = plt.scatter(rules_df["support"], rules_df["confidence"], c=rules_df["lift"], cmap="viridis", alpha=0.7)
plt.colorbar(sc, label="Lift"); plt.xlabel("Support"); plt.ylabel("Confidence")
plt.title("Rules: support vs confidence (color = lift)")
save_fig("rules_scatter.png")

# A->B and B->A share lift; show each movie pair once
uniq = rules_df.assign(key=[frozenset(a.split(SEP)) | frozenset(c.split(SEP))
                            for a, c in zip(rules_df["antecedents"], rules_df["consequents"])])
uniq = uniq.sort_values(["lift", "confidence"], ascending=False).drop_duplicates("key")
top = uniq.head(10).iloc[::-1]
labels = [f"{label(a.split(SEP))} → {label(c.split(SEP))}" for a, c in zip(top["antecedents"], top["consequents"])]
plt.figure(figsize=(11, 5))
plt.barh(labels, top["lift"], color="crimson")
plt.xlabel("Lift"); plt.title("Top 10 rules by lift")
save_fig("top_rules_lift.png")

g = nx.DiGraph()
for r in uniq.head(15).itertuples():
    g.add_edge(label(r.antecedents.split(SEP)), label(r.consequents.split(SEP)))
plt.figure(figsize=(12, 9))
nx.draw_networkx(g, nx.spring_layout(g, seed=1, k=1.2), node_color="lightblue",
                 node_size=1600, font_size=7, arrows=True)
plt.title("Top 15 rules (network)"); plt.axis("off")
save_fig("rules_network.png")

# predicted vs actual
x = range(len(KS)); w = 0.35
fig, axes = plt.subplots(1, 2, figsize=(11, 4))
for ax, metric in zip(axes, ["precision", "recall"]):
    ax.bar([i - w / 2 for i in x], [summary[f"{metric}@{k}"] for k in KS], w, label="Association rules")
    ax.bar([i + w / 2 for i in x], [summary[f"baseline_{metric}@{k}"] for k in KS], w, label="Popularity baseline")
    ax.set_xticks(list(x)); ax.set_xticklabels([f"k={k}" for k in KS])
    ax.set_title(f"{metric.capitalize()}@k"); ax.legend()
save_fig("precision_recall_at_k.png")

hidden_counts = per_user["n_hidden"]
hits_at_10 = per_user["hits@10"]
jittered_hidden = hidden_counts + pd.Series(
    [rng.uniform(-0.2, 0.2) for _ in range(len(per_user))],
    index=per_user.index,
)

plt.figure(figsize=(8, 5))
plt.scatter(jittered_hidden, hits_at_10, alpha=0.5)
max_hidden = max(int(hidden_counts.max()), 1)
reference_x = list(range(max_hidden + 1))
maximum_possible_hits = [min(count, 10) for count in reference_x]
plt.plot(
    reference_x,
    maximum_possible_hits,
    "r--",
    label="Maximum possible hits@10",
)
plt.xlabel("Hidden liked movies per user")
plt.ylabel("Correct recommendations among top 10")
plt.title("Hidden liked movies vs correct top-10 recommendations")
plt.legend()
save_fig("predicted_vs_actual.png")

print("\n" + "=" * 55 + "\nEVALUATION & RECOMMENDATIONS COMPLETED!\n" + "=" * 55)
print("Outputs:", REC_DIR, "and", VIS_DIR)

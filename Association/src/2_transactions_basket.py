
import pandas as pd
import json
import random
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
INPUT_FILE = BASE_DIR / "outputs" / "processed_data" / "movie_cleaned.csv"
OUTPUT_DIR = BASE_DIR / "outputs" / "processed_data"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

print("=" * 50)
print("STEP 1: Loading cleaned dataset")
print("=" * 50)

df = pd.read_csv(INPUT_FILE)

print("Dataset loaded successfully!")
print("Original rows:", len(df))


# Keep liked movies only (Rating >= 4)

print("\n" + "=" * 50)
print("STEP 2: Filtering liked movies")
print("=" * 50)

liked_movies = df[df["rating"] >= 4].copy()

print("Total ratings:", len(df))
print("Liked movie ratings:", len(liked_movies))
print("Users with liked movies:", liked_movies["userId"].nunique())
print("Distinct liked movies:", liked_movies["movieId"].nunique())


# Create unique movie items

print("\n" + "=" * 50)
print("STEP 3: Creating movie items")
print("=" * 50)

# movieId guarantees that different movies
# with the same title remain distinguishable

liked_movies["item"] = (
    liked_movies["movieId"].astype(str)
    + " - "
    + liked_movies["title"].astype(str)
)

print("Example items:")
print(liked_movies["item"].head())


# Build one transaction per user

print("\n" + "=" * 50)
print("STEP 4: Building transactions")
print("=" * 50)

transactions_df = (
    liked_movies.groupby("userId")["item"]
    .apply(lambda items: sorted(set(items)))
    .reset_index(name="items")
)

# Convert the transactions into a list of lists.
transactions = transactions_df["items"].tolist()

user_ids = transactions_df["userId"].tolist()

print("Total transactions:", len(transactions))
print("Example transaction:")
print(transactions[0])


# Split users into Train and Test

print("\n" + "=" * 50)
print("STEP 5: Train/Test split")
print("=" * 50)

# Shuffle transaction indexes reproducibly.
indexes = list(range(len(transactions)))

random.seed(42)
random.shuffle(indexes)

split_index = int(len(indexes) * 0.80)

train_indexes = indexes[:split_index]
test_indexes = indexes[split_index:]

train_transactions = [transactions[i] for i in train_indexes]
test_transactions = [transactions[i] for i in test_indexes]

train_user_ids = [user_ids[i] for i in train_indexes]
test_user_ids = [user_ids[i] for i in test_indexes]

print("Training transactions:", len(train_transactions))
print("Testing transactions:", len(test_transactions))


# Save transactions as JSON

print("\n" + "=" * 50)
print("STEP 6: Saving output files")
print("=" * 50)


def save_json(data, filename):
    file_path = OUTPUT_DIR / filename

    with open(file_path, "w", encoding="utf-8") as file:
        json.dump(data, file, ensure_ascii=False, indent=4)

    print("Saved:", file_path)


save_json(train_transactions, "train_transactions.json")
save_json(test_transactions, "test_transactions.json")
save_json(train_user_ids, "train_user_ids.json")
save_json(test_user_ids, "test_user_ids.json")

print("\n" + "=" * 50)
print("TRANSACTION BUILDING COMPLETED!")
print("=" * 50)
print("Rating threshold: >= 4")
print("Total users:", len(transactions))
print("Training users:", len(train_transactions))
print("Testing users:", len(test_transactions))
print("\nAll output files are saved in:")
print(OUTPUT_DIR)

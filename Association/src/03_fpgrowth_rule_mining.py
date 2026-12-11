
import json
import pandas as pd

from pathlib import Path
from mlxtend.preprocessing import TransactionEncoder
from mlxtend.frequent_patterns import fpgrowth, association_rules


# ============================================================
# PATHS
# ============================================================

BASE_DIR = Path(__file__).resolve().parent.parent

INPUT_FILE = (
    BASE_DIR / "outputs" / "processed_data"
    / "train_transactions.json"
)

OUTPUT_DIR = BASE_DIR / "outputs" / "fpgrowth_rules"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# FP-GROWTH PARAMETERS
# ============================================================

MIN_SUPPORT = 0.02
MIN_CONFIDENCE = 0.30
MIN_LIFT = 1.2

MIN_LENGTH = 2
MAX_LENGTH = 2


# ============================================================
# STEP 1: LOAD TRANSACTIONS
# ============================================================

print("=" * 60)
print("FP-GROWTH ASSOCIATION RULE MINING")
print("=" * 60)

print("\n[1] Loading training transactions...")

with open(INPUT_FILE, "r", encoding="utf-8") as file:
    transactions = json.load(file)

if not transactions:
    raise ValueError("Training transactions are empty.")

transactions = [
    list(dict.fromkeys(transaction))
    for transaction in transactions
    if transaction
]

print(f"Transactions loaded: {len(transactions)}")

print("\n[2] Example transaction:")
print(transactions[0][:10])


# ============================================================
# STEP 2: ONE-HOT ENCODING
# ============================================================

print("\n[3] Converting transactions to One-Hot Encoding...")

encoder = TransactionEncoder()

encoded_array = encoder.fit(transactions).transform(transactions)

basket_df = pd.DataFrame(
    encoded_array,
    columns=encoder.columns_
)

print(f"Basket shape: {basket_df.shape}")
print("One-Hot Encoding completed!")


# ============================================================
# STEP 3: APPLY FP-GROWTH
# ============================================================

print("\n[4] Applying FP-Growth...")

print(f"Minimum Support: {MIN_SUPPORT}")
print(f"Maximum Itemset Length: {MAX_LENGTH}")

all_frequent_itemsets = fpgrowth(
    basket_df,
    min_support=MIN_SUPPORT,
    use_colnames=True,
    max_len=MAX_LENGTH
)

print(
    "Frequent itemsets found:",
    len(all_frequent_itemsets)
)

if all_frequent_itemsets.empty:
    raise ValueError(
        "No frequent itemsets found. "
        "Try lowering MIN_SUPPORT."
    )


# ============================================================
# STEP 4: SAVE FREQUENT ITEMSETS
# ============================================================

print("\n[5] Saving frequent itemsets...")

frequent_itemsets = all_frequent_itemsets[
    all_frequent_itemsets["itemsets"].apply(
        lambda items: len(items) >= MIN_LENGTH
    )
].copy()

frequent_itemsets["itemsets"] = frequent_itemsets[
    "itemsets"
].apply(lambda items: " | ".join(sorted(items)))

frequent_itemsets["transaction_count"] = (
    frequent_itemsets["support"] * len(transactions)
).round().astype(int)

frequent_itemsets.to_csv(
    OUTPUT_DIR / "frequent_itemsets.csv",
    index=False
)

print(
    "Frequent itemsets saved:",
    len(frequent_itemsets)
)


# ============================================================
# STEP 5: GENERATE ASSOCIATION RULES
# ============================================================

print("\n[6] Generating association rules...")

rules = association_rules(
    all_frequent_itemsets,
    metric="confidence",
    min_threshold=MIN_CONFIDENCE
)

print("Rules before lift filtering:", len(rules))


# ============================================================
# STEP 6: FILTER AND FORMAT RULES
# ============================================================

print("\n[7] Filtering association rules...")

rules = rules[
    (rules["lift"] >= MIN_LIFT) &
    (rules["antecedents"].apply(
        lambda items: len(items) == 1
    )) &
    (rules["consequents"].apply(
        lambda items: len(items) == 1
    ))
].copy()

rules["antecedents"] = rules["antecedents"].apply(
    lambda items: " | ".join(sorted(items))
)

rules["consequents"] = rules["consequents"].apply(
    lambda items: " | ".join(sorted(items))
)

rules["transaction_count"] = (
    rules["support"] * len(transactions)
).round().astype(int)

rules = rules[
    [
        "antecedents",
        "consequents",
        "support",
        "confidence",
        "lift",
        "transaction_count"
    ]
]

rules = rules.sort_values(
    by=["lift", "confidence", "support"],
    ascending=False
).reset_index(drop=True)


# ============================================================
# STEP 7: SAVE RULES
# ============================================================

print("\n[8] Saving association rules...")

rules.to_csv(
    OUTPUT_DIR / "association_rules.csv",
    index=False
)

print("Association rules found:", len(rules))

print("\nTop 10 FP-Growth Rules:")

print(rules.head(10).to_string(index=False))


# ============================================================
# FINAL SUMMARY
# ============================================================

print("\n" + "=" * 60)
print("FP-GROWTH COMPLETED SUCCESSFULLY!")
print("=" * 60)

print("Training transactions:", len(transactions))
print("Frequent itemsets:", len(frequent_itemsets))
print("Association rules:", len(rules))

print("\nOutput directory:")
print(OUTPUT_DIR)

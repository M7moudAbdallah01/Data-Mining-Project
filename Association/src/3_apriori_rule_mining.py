import json
import pandas as pd
from pathlib import Path
from apyori import apriori

BASE_DIR = Path(__file__).resolve().parent.parent

INPUT_FILE = (
    BASE_DIR
    / "outputs"
    / "processed_data"
    / "train_transactions.json"
)

OUTPUT_DIR = BASE_DIR / "outputs" / "association_rules"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)



# Apriori parameters

MIN_SUPPORT = 0.02
MIN_CONFIDENCE = 0.30
MIN_LIFT = 1.2

MIN_LENGTH = 2
MAX_LENGTH = 2


# 3. Load training transactions

print("=" * 55)
print("STEP 1: Loading training transactions")
print("=" * 55)

with open(INPUT_FILE, "r", encoding="utf-8") as file:
    transactions = json.load(file)

print("Transactions loaded:", len(transactions))

if not transactions:
    raise ValueError("No transactions found in the input file.")

if not all(isinstance(t, list) for t in transactions):
    raise ValueError("Invalid format: each transaction must be a list.")

if not all(
    isinstance(item, str)
    for transaction in transactions
    for item in transaction
):
    raise ValueError("Invalid format: every movie item must be a string.")

print("Data format is valid for Apyori.")


# Display Apriori parameters

print("\n" + "=" * 55)
print("STEP 2: Setting Apriori parameters")
print("=" * 55)

print("Minimum Support:", MIN_SUPPORT)
print("Minimum Confidence:", MIN_CONFIDENCE)
print("Minimum Lift:", MIN_LIFT)
print("Minimum Length:", MIN_LENGTH)
print("Maximum Length:", MAX_LENGTH)

print(
    "Minimum transaction count:",
    round(MIN_SUPPORT * len(transactions))
)


# Train Apriori model
 
print("\n" + "=" * 55)
print("STEP 3: Training Apriori")
print("=" * 55)

results = list(
    apriori(
        transactions,
        min_support=MIN_SUPPORT,
        min_confidence=MIN_CONFIDENCE,
        min_lift=MIN_LIFT,
        min_length=MIN_LENGTH,
        max_length=MAX_LENGTH
    )
)

print("Apriori training completed!")
print("Frequent itemsets found:", len(results))


# Extract frequent itemsets


print("\n" + "=" * 55)
print("STEP 4: Extracting frequent itemsets")
print("=" * 55)

itemsets_data = []

for result in results:
    items = sorted(list(result.items))

    itemsets_data.append({
        "items": " | ".join(items),
        "support": result.support,
        "transaction_count": round(
            result.support * len(transactions)
        ),
        "itemset_length": len(items)
    })

itemsets_df = pd.DataFrame(itemsets_data)

if not itemsets_df.empty:
    itemsets_df = itemsets_df.sort_values(
        by="support",
        ascending=False
    )

    itemsets_file = OUTPUT_DIR / "frequent_itemsets.csv"
    itemsets_df.to_csv(itemsets_file, index=False)

    print("Frequent itemsets saved:", itemsets_file)
else:
    print("No frequent itemsets found.")


# Generate association rules


print("\n" + "=" * 55)
print("STEP 5: Generating association rules")
print("=" * 55)

rules_data = []

for result in results:

    for statistic in result.ordered_statistics:

        # We need rules with a non-empty left and right side.
        if not statistic.items_base or not statistic.items_add:
            continue

        antecedents = sorted(list(statistic.items_base))
        consequents = sorted(list(statistic.items_add))

        rules_data.append({
            "antecedents": " | ".join(antecedents),
            "consequents": " | ".join(consequents),
            "support": result.support,
            "confidence": statistic.confidence,
            "lift": statistic.lift,
            "transaction_count": round(
                result.support * len(transactions)
            )
        })


rules_df = pd.DataFrame(rules_data)


#  Sort and save association rules

print("\n" + "=" * 55)
print("STEP 6: Sorting and saving rules")
print("=" * 55)

if not rules_df.empty:

    rules_df = rules_df.sort_values(
        by=["lift", "confidence", "support"],
        ascending=[False, False, False]
    ).reset_index(drop=True)

    rules_file = OUTPUT_DIR / "association_rules.csv"
    rules_df.to_csv(rules_file, index=False)

    print("Association rules found:", len(rules_df))
    print("Rules saved:", rules_file)

    print("\nTop 10 Association Rules:")

    print(
        rules_df.head(10).to_string(index=False)
    )

else:
    print("No association rules found.")
    print("Try adjusting the Apriori parameters.")



print("\n" + "=" * 55)
print("APRIORI RULE MINING COMPLETED!")
print("=" * 55)

print("Training transactions:", len(transactions))
print("Frequent itemsets:", len(results))
print("Association rules:", len(rules_df))

print("\nOutput directory:")
print(OUTPUT_DIR)

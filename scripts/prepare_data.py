"""Join the two Kaggle files into one table, and save it in a format that loads fast.

Run it once:  uv run python scripts/prepare_data.py
"""
from pathlib import Path

import pandas as pd

DATA = Path(__file__).parent.parent / "data"

# There are 339 "V" columns. float32 stores each number in half the usual space.
small_numbers = {f"V{i}": "float32" for i in range(1, 340)}

payments = pd.read_csv(DATA / "train_transaction.csv", dtype=small_numbers)
identity = pd.read_csv(DATA / "train_identity.csv")

# "left" keeps every payment, even the ones with no identity details.
# validate stops the script if a TransactionID appears twice in either file.
table = payments.merge(identity, on="TransactionID", how="left", validate="one_to_one")
assert len(table) == len(payments)

# Make the table smaller, so models can load all of it.
for column in table.columns.drop(["TransactionID", "TransactionDT", "TransactionAmt", "isFraud"]):
    if pd.api.types.is_numeric_dtype(table[column]):
        table[column] = table[column].astype("float32")  # half the space per number
    else:
        table[column] = table[column].astype("category")  # store each word once, then use codes

# Oldest payment first. Time order matters for everything we do later.
table = table.sort_values("TransactionDT", ignore_index=True)
# Saved in blocks, so we can load some days without reading the rest.
table.to_parquet(DATA / "payments.parquet", row_group_size=50_000)

print(f"Saved {len(table):,} payments with {len(table.columns)} columns")

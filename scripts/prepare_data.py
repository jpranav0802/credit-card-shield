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

# Oldest payment first. Time order matters for everything we do later.
table = table.sort_values("TransactionDT", ignore_index=True)
table.to_parquet(DATA / "payments.parquet")

print(f"Saved {len(table):,} payments with {len(table.columns)} columns")

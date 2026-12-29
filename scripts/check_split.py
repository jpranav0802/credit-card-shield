"""Check that the split by time is correct, and show what is in each part.

Run it with:  uv run python scripts/check_split.py
"""
import pandas as pd

from payments import DAY, FILE, PARTS, START, load

COLUMNS = ["TransactionID", "TransactionDT", "isFraud"]
parts = {name: load(name, COLUMNS) for name in PARTS}

for name, part in parts.items():
    days = (part["TransactionDT"] - START) // DAY
    fraud = part["isFraud"]
    print(
        f"{name:<11} days {days.min():>3} to {days.max():>3}   "
        f"{len(part):>7,} payments   {fraud.sum():>6,} fraud ({100 * fraud.mean():.2f}%)"
    )

# Every payment is in exactly one part.
everything = pd.read_parquet(FILE, columns=["TransactionID"])["TransactionID"]
together = pd.concat([part["TransactionID"] for part in parts.values()])
assert together.is_unique and set(together) == set(everything)

# No part overlaps with the one after it.
assert parts["train"]["TransactionDT"].max() < parts["validation"]["TransactionDT"].min()
assert parts["validation"]["TransactionDT"].max() < parts["test"]["TransactionDT"].min()
print("The split is correct: no payment is missing, repeated or out of order")

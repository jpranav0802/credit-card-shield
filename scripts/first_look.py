"""Print the basic facts about the data.

Run it with:  uv run python scripts/first_look.py
"""
from pathlib import Path

import pandas as pd

DATA = Path(__file__).parent.parent / "data"
SECONDS_IN_A_DAY = 24 * 60 * 60

table = pd.read_parquet(DATA / "payments.parquet")
fraud = table["isFraud"] == 1
amount = table["TransactionAmt"]


def show_rates(title: str, groups: pd.Series) -> None:
    """How common is fraud inside each group?"""
    rates = table.groupby(groups)["isFraud"].agg(payments="count", fraud_percent="mean")
    rates["fraud_percent"] = (100 * rates["fraud_percent"]).round(1)
    print(f"\n{title}\n{rates.rename_axis(None).to_string()}")


# TransactionDT is seconds from a start date that Kaggle keeps secret.
days = (table["TransactionDT"].max() - table["TransactionDT"].min()) / SECONDS_IN_A_DAY

print(f"Payments:         {len(table):,} over {days:.0f} days")
print(f"Fraud:            {fraud.sum():,} ({100 * fraud.mean():.2f}% of payments)")
print(f"Money in fraud:   ${amount[fraud].sum():,.0f} ({100 * amount[fraud].sum() / amount.sum():.2f}% of all money)")
print(f"Typical payment:  ${amount[~fraud].median():.2f} normal, ${amount[fraud].median():.2f} fraud")
print(f"Always say 'not fraud' and you are right {100 * (1 - fraud.mean()):.1f}% of the time")

show_rates("Fraud by product code", table["ProductCD"])
show_rates("Fraud by card type", table["card6"])
has_identity = table["DeviceType"].notna() | table["id_01"].notna()
show_rates("Fraud with and without identity details", has_identity.map({True: "has details", False: "none"}))

missing = table.isna().mean()
print(f"\nColumns more than half empty: {(missing > 0.5).sum()} of {len(table.columns)}")

"""Build clues a person can understand, from what each card did before.

One rule: a clue may only use payments that happened BEFORE the current one.

Run it once:  uv run python scripts/card_clues.py
"""
import pandas as pd

from payments import DAY, FILE

CLUES_FILE = FILE.parent / "card_clues.parquet"

# The data has no card number, so we combine the pieces that describe a card.
CARD = [f"card{i}" for i in range(1, 7)]


def build() -> None:
    table = pd.read_parquet(FILE, columns=["TransactionID", "TransactionDT", "TransactionAmt", "addr1", "D1", *CARD])

    # D1 seems to count the days since the card was first used. Take it away from today's
    # day number, and you get the card's first day, which is the same for all its payments.
    table["first_day"] = table["TransactionDT"] // DAY - table["D1"]

    # dropna=False: a missing piece still counts as part of the description.
    for name, pieces in {
        "card1 to card6": CARD,
        "+ billing area": [*CARD, "addr1"],
        "+ first day": [*CARD, "addr1", "first_day"],
    }.items():
        card = table.groupby(pieces, dropna=False, observed=True).ngroup()
        print(f"{name:<15} {card.nunique():>7,} cards, the busiest has {card.value_counts().max():>6,} payments")
    table["card"] = card  # keep the most detailed one

    # Payments are already sorted by time, so within a card "before" means "above".
    by_card = table.groupby("card")
    amount = table["TransactionAmt"]

    clues = table[["TransactionID"]].copy()
    clues["payments_before"] = by_card.cumcount()
    clues["hours_since_last"] = by_card["TransactionDT"].diff() / 3600

    spent_before = by_card["TransactionAmt"].cumsum() - amount
    usual = spent_before / clues["payments_before"].where(clues["payments_before"] > 0)
    clues["times_usual_amount"] = amount / usual

    # closed="left" leaves out the current payment itself.
    table["time"] = pd.to_datetime(table["TransactionDT"], unit="s")
    card_order = table.sort_values("card", kind="stable").index  # the order the answers come back in
    for name, window in {"hour": "1h", "day": "24h"}.items():
        recent = table.groupby("card").rolling(window, on="time", closed="left")["TransactionAmt"]
        clues[f"payments_last_{name}"] = recent.count().set_axis(card_order).fillna(0)
        clues[f"spent_last_{name}"] = recent.sum().set_axis(card_order).fillna(0).clip(lower=0)

    clues.to_parquet(CLUES_FILE)
    print(f"\nSaved {len(clues.columns) - 1} clues for {len(clues):,} payments")


if __name__ == "__main__":
    build()

"""Replay some cards through the live service, and check that it remembers them correctly.

Start Redis and the service first, then run:  uv run python scripts/try_history.py
"""
import httpx2
import numpy as np
import pandas as pd

from card_clues import CLUES_FILE
from card_history import PIECES, card_name, store
from payments import DAY, FILE

CARDS = 200

# Pick random cards that made at least 5 payments, and take everything they ever did.
columns = ["TransactionID", "TransactionDT", "TransactionAmt", "D1", *PIECES]
payments = pd.read_parquet(FILE, columns=columns)
payments["first_day"] = payments["TransactionDT"] // DAY - payments["D1"]
card = payments.groupby([*PIECES, "first_day"], dropna=False, observed=True).ngroup()
sizes = card.value_counts().sort_index()
chosen = sizes[sizes >= 5].sample(CARDS, random_state=0).index
payments = payments[card.isin(chosen)]

messages = [
    {name: value for name, value in payment.items() if pd.notna(value)}
    for payment in payments[columns].to_dict("records")
]

# Forget these cards, in case you ran this before.
for message in messages:
    store.delete(card_name(message))

answers = []
with httpx2.Client(base_url="http://127.0.0.1:8000") as service:
    for message in messages:  # oldest first, as it really happened
        reply = service.post("/score", json=message)
        reply.raise_for_status()
        answers.append(reply.json()["card_history"])
    # Send the last one again. A repeated message must not count as a new payment.
    repeated = service.post("/score", json=messages[-1]).json()["card_history"]

assert None not in answers, "The service could not reach Redis. Is it running?"
assert repeated == answers[-1]

live = pd.DataFrame(answers).astype(float)
expected = pd.read_parquet(CLUES_FILE).set_index("TransactionID").loc[payments["TransactionID"]]
for clue in live:
    assert np.allclose(live[clue], expected[clue], atol=0.02, equal_nan=True), clue

print(f"Replayed {len(messages):,} payments from {CARDS} cards")
print(f"All {live.shape[1]} live clues match the ones we calculated earlier")
busiest = live.loc[live["payments_last_hour"].idxmax()]
print(f"\nThe busiest moment:\n{busiest.to_string()}")

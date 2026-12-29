"""Replay a month of payments through the live service, one at a time, as if it were now.

Start Redis and the service first. Then practise:  uv run python scripts/replay.py validation
And once, at the very end:                         uv run python scripts/replay.py test
"""
import sys
import time

import httpx2
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

from card_history import PIECES, card_name, store
from decide import WRONG_BLOCK, cost
from payments import DAY, FILE, PARTS, START, load
from review import REVIEWER_RIGHT, real_cost


def as_messages(payments: pd.DataFrame):
    """One message per payment. Empty values are left out, and so is the answer."""
    for _, payment in payments.drop(columns="isFraud", errors="ignore").iterrows():
        yield {name: value for name, value in payment.items() if pd.notna(value)}


def load_past(part: str) -> None:
    """Fill Redis with what every card did before this part began."""
    store.flushdb()
    past = pd.read_parquet(
        FILE,
        columns=["TransactionID", "TransactionDT", "TransactionAmt", "D1", *PIECES],
        filters=[("TransactionDT", "<", START + PARTS[part][0] * DAY)],
    )
    records = past.astype(object).where(past.notna(), None).to_dict("records")
    for first in range(0, len(records), 1000):
        with store.pipeline(transaction=False) as steps:
            for payment in records[first : first + 1000]:
                entry = f"{payment['TransactionID']}:{payment['TransactionAmt']}"
                steps.zadd(card_name(payment), {entry: payment["TransactionDT"]})
            steps.execute()
    print(f"Loaded {len(records):,} earlier payments into Redis")


def replay(part: str) -> pd.DataFrame:
    payments = load(part)
    answers = []
    with httpx2.Client(base_url="http://127.0.0.1:8000") as service:
        for message in as_messages(payments):
            start = time.perf_counter()
            reply = service.post("/score", json=message)
            took = 1000 * (time.perf_counter() - start)
            reply.raise_for_status()
            answer = reply.json()
            answers.append((answer["risk"], answer["decision"], answer["card_history"] is not None, took))
            if len(answers) % 10_000 == 0:
                print(f"  {len(answers):,} of {len(payments):,} payments")
    results = payments[["TransactionID", "TransactionDT", "TransactionAmt", "isFraud"]].copy()
    results[["risk", "decision", "had_history", "ms"]] = answers
    return results.infer_objects()


def report(results: pd.DataFrame) -> None:
    fraud = results["isFraud"] == 1
    amount, decision = results["TransactionAmt"], results["decision"]
    days = (results["TransactionDT"].max() - results["TransactionDT"].min()) / DAY
    nothing = cost(results, amount < 0, WRONG_BLOCK)
    # A rule with no model. $500 was the cheapest limit we tried on validation.
    simple_rule = cost(results, amount > 500, WRONG_BLOCK)
    ours = real_cost(results, decision)

    reviewed, blocked = decision == "review", decision == "block"
    stopped = amount[fraud & blocked].sum() + REVIEWER_RIGHT * amount[fraud & reviewed].sum()
    honest = (blocked & ~fraud).sum() + (1 - REVIEWER_RIGHT) * (reviewed & ~fraud).sum()

    print(f"\n{len(results):,} payments over {days:.0f} days, {fraud.sum():,} of them fraud")
    print(f"PR-AUC:                  {average_precision_score(fraud, results['risk']):.3f}")
    print(f"Cost, blocking nothing:  ${nothing:,.0f}")
    print(f"Cost, blocking > $500:   ${simple_rule:,.0f}")
    print(f"Cost, our system:        ${ours:,.0f}  ({1 - ours / nothing:.0%} less than blocking nothing)")
    print(f"Fraud money stopped:     {stopped / amount[fraud].sum():.0%}")
    print(f"Honest customers blocked: {honest:,.0f} ({honest / (~fraud).sum():.2%})")
    print(f"Reviews a day:           {reviewed.sum() / days:.0f}")
    print(f"Time per payment:        {results['ms'].median():.1f} ms typical, {np.percentile(results['ms'], 99):.1f} ms for the slowest 1%")
    print(f"Had card history:        {results['had_history'].mean():.1%}")


if __name__ == "__main__":
    part = sys.argv[1] if len(sys.argv) == 2 else ""
    if part not in ("validation", "test"):
        sys.exit("Usage: uv run python scripts/replay.py validation   (or test)")

    saved = FILE.parent / f"replay_{part}.parquet"
    if part == "test" and saved.exists():
        print("The test was already used. Here is the result we got:")
        results = pd.read_parquet(saved)
    else:
        load_past(part)
        results = replay(part)
        results.to_parquet(saved)
    report(results)

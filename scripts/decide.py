"""Decide which payments to block, by counting money instead of mistakes.

Run it with:  uv run python scripts/decide.py
"""
import numpy as np
import pandas as pd

from better_model import RISK_FILE

# If we miss a fraud, we lose the whole payment.
# If we block an honest customer, we guess this cost: a support call and an annoyed customer.
WRONG_BLOCK = 25


def cost(payments: pd.DataFrame, block, wrong_block: float) -> float:
    """What our mistakes cost, in dollars."""
    fraud = payments["isFraud"] == 1
    missed = payments["TransactionAmt"][fraud & ~block].sum()
    return missed + wrong_block * (block & ~fraud).sum()


def worth_blocking(payments: pd.DataFrame, wrong_block: float):
    """Block when letting the payment through is expected to cost more than blocking it."""
    cost_of_allowing = payments["risk"] * payments["TransactionAmt"]
    cost_of_blocking = (1 - payments["risk"]) * wrong_block
    return cost_of_allowing > cost_of_blocking


def best_cutoff(payments: pd.DataFrame, wrong_block: float) -> float:
    """Try every cutoff from 1% to 99%, and keep the cheapest."""
    cutoffs = np.arange(1, 100) / 100
    return min(cutoffs, key=lambda cutoff: cost(payments, payments["risk"] > cutoff, wrong_block))


if __name__ == "__main__":
    payments = pd.read_parquet(RISK_FILE)
    fraud = payments["isFraud"] == 1
    cutoff = best_cutoff(payments, WRONG_BLOCK)
    plans = {
        "Block nothing": payments["risk"] > 1,
        "Block if risk is over 50%": payments["risk"] > 0.5,
        f"Best single cutoff ({cutoff:.0%})": payments["risk"] > cutoff,
        "Weigh risk against amount": worth_blocking(payments, WRONG_BLOCK),
    }

    print(f"One month of payments, if blocking an honest customer costs ${WRONG_BLOCK}\n")
    print(f"{'Plan':<28}{'Total cost':>11}{'Blocked':>9}{'Honest':>8}{'Fraud money stopped':>21}")
    for name, block in plans.items():
        stopped = payments["TransactionAmt"][fraud & block].sum() / payments["TransactionAmt"][fraud].sum()
        print(
            f"{name:<28}{'$' + format(cost(payments, block, WRONG_BLOCK), ',.0f'):>11}"
            f"{block.sum():>9,}{(block & ~fraud).sum():>8,}{stopped:>21.0%}"
        )

    print(f"\nOur ${WRONG_BLOCK} is a guess, so check other guesses too:")
    for guess in (5, 10, 50, 100):
        single = cost(payments, payments["risk"] > best_cutoff(payments, guess), guess)
        weighed = cost(payments, worth_blocking(payments, guess), guess)
        print(f"  ${guess:<4} best single cutoff ${single:>8,.0f}   weigh risk against amount ${weighed:>8,.0f}")

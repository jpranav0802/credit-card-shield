"""Add a third choice: send unsure payments to a person.

Run it with:  uv run python scripts/review.py
"""
import pandas as pd

from better_model import RISK_FILE
from decide import WRONG_BLOCK, cost, worth_blocking

# Three more guesses. Change them and run again to see what happens.
REVIEW_COST = 5        # dollars to have a person check one payment
REVIEWER_RIGHT = 0.90  # people make mistakes too
LEAST_SAVING = 5       # only ask a person if it should save at least this many dollars

DAYS = 30  # the validation part covers 30 days


def expected_costs(payments: pd.DataFrame) -> pd.DataFrame:
    """What we expect each choice to cost, for every payment."""
    allow = payments["risk"] * payments["TransactionAmt"]
    block = (1 - payments["risk"]) * WRONG_BLOCK
    # A wrong reviewer lets a fraud through, or blocks an honest customer.
    review = REVIEW_COST + (1 - REVIEWER_RIGHT) * (allow + block)
    return pd.DataFrame({"allow": allow, "block": block, "review": review})


def choose(payments: pd.DataFrame, least_saving: float = LEAST_SAVING) -> pd.Series:
    """Pick allow, block or review for every payment."""
    costs = expected_costs(payments)
    without_review = costs[["allow", "block"]]
    choice = without_review.idxmin(axis=1)
    saving = without_review.min(axis=1) - costs["review"]
    return choice.mask(saving >= least_saving, "review")


def real_cost(payments: pd.DataFrame, choice: pd.Series) -> float:
    """What the choices cost, now that we know which payments were fraud."""
    reviewed = payments[choice == "review"]
    decided = payments[choice != "review"]
    fraud = reviewed["isFraud"] == 1
    if_wrong = reviewed["TransactionAmt"].where(fraud, WRONG_BLOCK)
    return (
        cost(decided, choice[decided.index] == "block", WRONG_BLOCK)
        + REVIEW_COST * len(reviewed)
        + (1 - REVIEWER_RIGHT) * if_wrong.sum()
    )


if __name__ == "__main__":
    payments = pd.read_parquet(RISK_FILE)
    honest = payments["isFraud"] == 0

    without = worth_blocking(payments, WRONG_BLOCK)
    print("One month of payments\n")
    print(f"{'Plan':<34}{'Total cost':>11}{'Honest blocked':>16}{'Reviews a day':>15}")
    print(
        f"{'Allow or block':<34}{'$' + format(cost(payments, without, WRONG_BLOCK), ',.0f'):>11}"
        f"{(without & honest).sum():>16,}{0:>15}"
    )
    for least in (0, 5, 10, 20):
        choice = choose(payments, least)
        reviewed = choice == "review"
        # Some honest customers are blocked by us, and some by a reviewer's mistake.
        blocked = ((choice == "block") & honest).sum() + (1 - REVIEWER_RIGHT) * (reviewed & honest).sum()
        name = f"+ review if it saves ${least} or more"
        print(
            f"{name:<34}{'$' + format(real_cost(payments, choice), ',.0f'):>11}"
            f"{blocked:>16,.0f}{reviewed.sum() / DAYS:>15.0f}"
        )
    choice = choose(payments)
    share = payments["isFraud"][choice == "review"].mean()
    print(f"\nWith our setting (${LEAST_SAVING}), {share:.0%} of reviewed payments are fraud")
    print(choice.value_counts().to_string())

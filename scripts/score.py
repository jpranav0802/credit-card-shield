"""Measure how good a model is. Every model gets the same test, so we can compare them."""
import numpy as np
from sklearn.metrics import average_precision_score

FLAGGED = 0.02  # suppose the bank can stop the riskiest 2% of payments


def show_score(name: str, is_fraud, risk) -> None:
    """risk is the model's number for each payment. Higher means more suspicious."""
    is_fraud, risk = np.asarray(is_fraud), np.asarray(risk)

    # Take the riskiest payments, and count how many are really fraud.
    how_many = int(len(risk) * FLAGGED)
    riskiest = np.argsort(-risk, kind="stable")[:how_many]
    caught = is_fraud[riskiest].sum()

    print(f"\n{name}")
    print(f"  Flagged:         {how_many:,} of {len(risk):,} payments")
    print(f"  Precision:       {100 * caught / how_many:.1f}% of flagged payments are fraud")
    print(f"  Recall:          {100 * caught / is_fraud.sum():.1f}% of all fraud is caught")
    print(f"  Overall (PR-AUC): {average_precision_score(is_fraud, risk):.3f}  (guessing gets {is_fraud.mean():.3f})")

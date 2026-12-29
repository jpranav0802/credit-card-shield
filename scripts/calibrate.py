"""Make the risk an honest percentage: when we say 9%, about 9 in 100 should be fraud.

Run it with:  uv run python scripts/calibrate.py
"""
import json

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from better_model import RISK_FILE
from payments import DAY, FILE, load
from review import choose, real_cost

CORRECTION_FILE = FILE.parent / "correction.json"


def log_odds(risk):
    """Stretch 0-100% onto a scale with no ends, where a correction is a straight line."""
    risk = np.clip(risk, 1e-6, 1 - 1e-6)
    return np.log(risk / (1 - risk))


def learn_correction(payments: pd.DataFrame) -> dict[str, float]:
    """Compare what the model said with what happened. The answer is only two numbers."""
    line = LogisticRegression().fit(log_odds(payments[["risk"]].to_numpy()), payments["isFraud"])
    return {"stretch": float(line.coef_[0, 0]), "shift": float(line.intercept_[0])}


def correct(risk, correction: dict[str, float]):
    """Higher risks stay higher, so the order of the payments doesn't change."""
    return 1 / (1 + np.exp(-(correction["stretch"] * log_odds(risk) + correction["shift"])))


def show(name: str, payments: pd.DataFrame) -> None:
    groups = pd.cut(payments["risk"], [0, 0.01, 0.03, 0.1, 0.3, 0.6, 1], include_lowest=True)
    groups = groups.cat.rename_categories(["0-1%", "1-3%", "3-10%", "10-30%", "30-60%", "60-100%"])
    table = payments.groupby(groups, observed=True).agg(we_said=("risk", "mean"), really=("isFraud", "mean"))
    choice = choose(payments)
    print(f"\n{name}\n{(100 * table).round(1).rename_axis(None).to_string()}")
    print(f"Cost: ${real_cost(payments, choice):,.0f}, with {(choice == 'review').sum() / 15:.0f} reviews a day")


if __name__ == "__main__":
    payments = pd.read_parquet(RISK_FILE)
    time = load("validation", ["TransactionDT"])["TransactionDT"]
    first_half = time < time.min() + 15 * DAY

    # Learn from the first 15 days and test on the next 15.
    # Testing on the days we learned from would make the fix look better than it is.
    correction = learn_correction(payments[first_half])
    later = payments[~first_half]
    show("Before the fix (% fraud)", later)
    show("After the fix (% fraud)", later.assign(risk=correct(later["risk"], correction)))

    # We know it works, so learn it again from all 30 days and keep it for later.
    CORRECTION_FILE.write_text(json.dumps(learn_correction(payments), indent=2))
    print(f"\nSaved the correction: {CORRECTION_FILE.read_text()}")

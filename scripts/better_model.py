"""A stronger model: LightGBM. First with the same clues as before, then with all of them.

Run it with:  uv run python scripts/better_model.py
"""
import lightgbm as lgb
import pandas as pd
from pyarrow.parquet import read_schema

from payments import FILE, load
from score import show_score
from simple_model import NUMBERS, WORDS

# Not clues: the answer itself, a row number, and the date.
# Dates in the future are always bigger than any the model has seen, so they can't help.
NOT_CLUES = ["isFraud", "TransactionID", "TransactionDT"]

MODEL_FILE = FILE.parent / "model.txt"
RISK_FILE = FILE.parent / "validation_risk.parquet"

SETTINGS = {
    "n_estimators": 500,       # build 500 small decision trees, one after another
    "learning_rate": 0.05,     # each tree fixes a small part of the mistakes so far
    "num_leaves": 63,          # how detailed one tree can get
    "min_child_samples": 100,  # never make a rule from fewer than 100 payments
    "random_state": 0,
    "verbose": -1,
}


def train_and_score(name: str, clues: list[str]) -> tuple[lgb.LGBMClassifier, pd.DataFrame]:
    """Returns the model, and the validation payments with their risk."""
    train = load("train", [*clues, "isFraud"])
    is_fraud = train.pop("isFraud")

    # Empty values can stay empty: LightGBM learns by itself what a missing value means.
    model = lgb.LGBMClassifier(**SETTINGS)
    model.fit(train, is_fraud)
    del train  # free the memory before loading more

    validation = load("validation", [*clues, "isFraud", "TransactionID"])
    risk = model.predict_proba(validation[clues])[:, 1]
    show_score(name, validation["isFraud"], risk)
    return model, validation[["TransactionID", "TransactionAmt", "isFraud"]].assign(risk=risk)


if __name__ == "__main__":
    train_and_score("LightGBM, same 21 clues", WORDS + NUMBERS)

    every_column = read_schema(FILE).names
    clues = [column for column in every_column if column not in NOT_CLUES]
    model, payments = train_and_score(f"LightGBM, all {len(clues)} clues", clues)

    # Keep both, so later scripts don't have to train again.
    model.booster_.save_model(MODEL_FILE)
    payments.to_parquet(RISK_FILE)

    # How much each clue helped the trees separate fraud from normal payments
    helped = pd.Series(model.booster_.feature_importance("gain"), index=clues)
    helped = (100 * helped / helped.sum()).sort_values(ascending=False)
    print("\nMost useful clues (% of the total help)")
    print(helped.head(10).round(1).to_string())

"""Do our own card clues help? Test each model with and without them.

Run it with:  uv run python scripts/compare_clues.py
"""
import lightgbm as lgb
import pandas as pd
from pyarrow.parquet import read_schema
from sklearn.metrics import average_precision_score

from better_model import NOT_CLUES, SETTINGS
from card_clues import CLUES_FILE
from payments import FILE, load
from simple_model import WORDS

SEEDS = [0, 1, 2]  # train three times, because scores move a little by luck

card_clues = pd.read_parquet(CLUES_FILE).set_index("TransactionID")
OURS = list(card_clues.columns)


def scores(columns: list[str], with_ours: bool) -> list[float]:
    """Train on the past, score on validation, once per seed."""
    parts = {}
    for name in ("train", "validation"):
        part = load(name, [*columns, "isFraud", "TransactionID"])
        if with_ours:
            part = part.join(card_clues, on="TransactionID")
        parts[name] = part
    clues = columns + (OURS if with_ours else [])
    train, validation = parts["train"], parts["validation"]

    results = []
    for seed in SEEDS:
        # Each tree sees a random 80% of the payments, so different seeds really differ.
        model = lgb.LGBMClassifier(**SETTINGS | {"random_state": seed}, subsample=0.8, subsample_freq=1)
        model.fit(train[clues], train["isFraud"])
        risk = model.predict_proba(validation[clues])[:, 1]
        results.append(average_precision_score(validation["isFraud"], risk))
    return results


if __name__ == "__main__":
    everything = [column for column in read_schema(FILE).names if column not in NOT_CLUES]
    tests = {"Only clear columns": [*WORDS, "TransactionAmt"], "All 431 columns": everything}

    print("PR-AUC on validation, average of three runs (lowest to highest)")
    for name, columns in tests.items():
        for with_ours in (False, True):
            result = scores(columns, with_ours)
            label = f"{name}{' + ours' if with_ours else ''}"
            print(f"{label:<27} {sum(result) / len(result):.3f}   ({min(result):.3f} to {max(result):.3f})")

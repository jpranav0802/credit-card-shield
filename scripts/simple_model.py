"""Our first model: logistic regression, using a few columns we can understand.

Run it with:  uv run python scripts/simple_model.py
"""
import numpy as np
from sklearn.compose import make_column_transformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

from payments import load
from score import show_score

# Words, such as "visa" or "gmail.com"
WORDS = ["ProductCD", "card4", "card6", "P_emaildomain", "R_emaildomain", "DeviceType"]
# C1 to C14 are counts, such as how many addresses are linked to the card
NUMBERS = ["TransactionAmt", *[f"C{i}" for i in range(1, 15)]]

if __name__ == "__main__":
    train = load("train", [*WORDS, *NUMBERS, "isFraud"])
    validation = load("validation", [*WORDS, *NUMBERS, "isFraud"])

    model = make_pipeline(
        make_column_transformer(
            # Give each word its own yes/no column. Missing counts as a word too,
            # because we saw that missing details are a clue.
            (
                make_pipeline(
                    SimpleImputer(strategy="constant", fill_value="missing"),
                    OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=200),
                ),
                WORDS,
            ),
            # A few counts are huge, so log1p shrinks them. Then put all numbers on one scale.
            (make_pipeline(SimpleImputer(), FunctionTransformer(np.log1p), StandardScaler()), NUMBERS),
        ),
        LogisticRegression(max_iter=1000),
    )
    model.fit(train[WORDS + NUMBERS], train["isFraud"])

    # Column 1 is the chance of fraud, from 0 to 1.
    risk = model.predict_proba(validation[WORDS + NUMBERS])[:, 1]

    show_score("Only looking at the amount", validation["isFraud"], validation["TransactionAmt"])
    show_score("Logistic regression", validation["isFraud"], risk)

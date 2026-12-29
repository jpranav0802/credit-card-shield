"""The live service: send it one payment, and it answers allow, block or review.

Run it with:  uv run uvicorn --app-dir scripts service:app
Then open:    http://127.0.0.1:8000/review  to check the payments it isn't sure about
"""
import json
from pathlib import Path
from typing import Literal

import lightgbm as lgb
import numpy as np
import pandas as pd
import redis
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, ConfigDict, Field
from starlette.middleware.trustedhost import TrustedHostMiddleware

import reviews
from better_model import MODEL_FILE
from calibrate import CORRECTION_FILE, correct
from card_history import look_up_and_add
from decide import WRONG_BLOCK
from review import choose

app = FastAPI(title="Credit Card Shield")

# Stops another website from pointing its own name at this computer to use the service.
app.add_middleware(TrustedHostMiddleware, allowed_hosts=["127.0.0.1", "localhost"])

model = lgb.Booster(model_file=MODEL_FILE)
correction = json.loads(CORRECTION_FILE.read_text())
CLUES = model.feature_name()

# In training, each word became a number: its place in a list. The model file kept those
# lists, so we reuse them. A new list could give "visa" a different number without any error.
info = model.dump_model(num_iteration=1)["feature_infos"]
word_columns = [clue for clue in CLUES if info.get(clue, {}).get("values")]
assert len(word_columns) == len(model.pandas_categorical)
WORD_NUMBERS = {
    column: {word: number for number, word in enumerate(words)}
    for column, words in zip(word_columns, model.pandas_categorical)
}

# What to tell a person. Columns that aren't here have a hidden meaning.
MEANING = {
    "TransactionAmt": "the amount",
    "ProductCD": "the type of product",
    "card4": "the card brand",
    "card6": "credit or debit",
    "addr1": "the billing area",
    "P_emaildomain": "the buyer's email provider",
    "R_emaildomain": "the receiver's email provider",
    "DeviceType": "phone or computer",
    "DeviceInfo": "the device used",
}


class Payment(BaseModel):
    """Only these three are required. Any other column can be sent too, or left out."""

    model_config = ConfigDict(extra="allow")
    TransactionID: int
    TransactionDT: int = Field(ge=0)  # when it happened, in seconds
    TransactionAmt: float = Field(gt=0, allow_inf_nan=False)


def to_row(payment: dict) -> np.ndarray:
    """Turn a payment into the numbers the model expects. Anything left out stays empty."""
    row = np.full((1, len(CLUES)), np.nan)
    for place, clue in enumerate(CLUES):
        value = payment.get(clue)
        if value is None:
            continue
        if clue in WORD_NUMBERS:
            row[0, place] = WORD_NUMBERS[clue].get(value, np.nan)  # a new word counts as empty
        elif isinstance(value, (int, float)):
            row[0, place] = value
        else:
            raise HTTPException(422, f"{clue} must be a number")
    return row


def find_reasons(row: np.ndarray) -> list[str]:
    """The three clues that pushed this payment's risk up the most."""
    pushes = model.predict(row, pred_contrib=True)[0][:-1]  # the last number isn't a clue
    top = np.argsort(-pushes)[:3]
    return [MEANING.get(CLUES[i], f"a hidden signal ({CLUES[i]})") for i in top if pushes[i] > 0]


def find_history(payment: dict) -> dict | None:
    """Facts about the card, for the person reviewing. The model doesn't use them."""
    try:
        history = look_up_and_add(payment)
    except redis.RedisError:
        return None  # Redis is down. We can still score the payment without it.
    return {name: value if value is None else round(value, 2) for name, value in history.items()}


@app.post("/score")
def score(payment: Payment) -> dict:
    details = payment.model_dump()
    row = to_row(details)
    risk = float(correct(model.predict(row, num_threads=1)[0], correction))

    # The same function we tested in Phase 3, so live decisions can't be different.
    table = pd.DataFrame({"risk": [risk], "TransactionAmt": [payment.TransactionAmt]})
    decision = choose(table).iloc[0]
    answer = {
        "TransactionID": payment.TransactionID,
        "risk": round(risk, 4),
        "decision": decision,
        "reasons": [] if decision == "allow" else find_reasons(row),
        "card_history": find_history(details),
    }
    if decision == "review":
        reviews.add(for_reviewer(details, answer))
    return answer


def for_reviewer(details: dict, answer: dict) -> dict:
    """What the person sees on the review page."""

    def words(*columns: str) -> str:
        return ", ".join(str(details[column]) for column in columns if details.get(column)) or "Not given"

    return {
        "id": details["TransactionID"],
        "amount": details["TransactionAmt"],
        "risk": answer["risk"],
        "reasons": answer["reasons"],
        "card_history": answer["card_history"],
        "details": {
            "Product": words("ProductCD"),
            "Card": words("card4", "card6"),
            "Buyer's email": words("P_emaildomain"),
            "Receiver's email": words("R_emaildomain"),
            "Device": words("DeviceType", "DeviceInfo"),
        },
    }


class Decision(BaseModel):
    decision: Literal["approve", "block"]


@app.get("/reviews")
def list_reviews() -> dict:
    count, payments = reviews.waiting()
    return {"waiting": count, "payments": payments, "wrong_block": WRONG_BLOCK}


@app.post("/reviews/{id}")
def save_decision(id: int, answer: Decision) -> dict:
    if not reviews.decide(id, answer.decision):
        raise HTTPException(404, "This payment isn't waiting for a decision")
    return {"saved": True}


PAGE = Path(__file__).parent.parent / "review_page"
PAGE_FILES = {"index.html", "app.js", "style.css"}
PAGE_RULES = {
    # The page may only run our own files, and no other site may show it inside a frame.
    "Content-Security-Policy": "default-src 'none'; script-src 'self'; style-src 'self'; "
    "connect-src 'self'; base-uri 'none'; form-action 'none'; frame-ancestors 'none'",
    "Cache-Control": "no-store",
}


@app.get("/review", include_in_schema=False)
@app.get("/review/{name}", include_in_schema=False)
def review_page(name: str = "index.html") -> FileResponse:
    if name not in PAGE_FILES:
        raise HTTPException(404)
    return FileResponse(PAGE / name, headers=PAGE_RULES)

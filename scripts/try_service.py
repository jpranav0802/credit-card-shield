"""Send real payments to the live service, and check it agrees with our earlier results.

Start the service first, then run:  uv run python scripts/try_service.py
"""
import json
import time

import httpx2
import numpy as np
import pandas as pd

from better_model import RISK_FILE
from calibrate import CORRECTION_FILE, correct
from payments import load
from review import choose

HOW_MANY = 1000

payments = load("validation").sample(HOW_MANY, random_state=0)
expected = pd.read_parquet(RISK_FILE).set_index("TransactionID").loc[payments["TransactionID"]]
expected["risk"] = correct(expected["risk"], json.loads(CORRECTION_FILE.read_text()))
expected["decision"] = choose(expected)

answers, times = [], []
with httpx2.Client(base_url="http://127.0.0.1:8000") as service:
    # The answer (isFraud) is left out: a bank doesn't know it yet.
    for _, payment in payments.drop(columns="isFraud").iterrows():
        message = {name: value for name, value in payment.items() if pd.notna(value)}
        start = time.perf_counter()
        reply = service.post("/score", json=message)
        times.append(1000 * (time.perf_counter() - start))
        reply.raise_for_status()
        answers.append(reply.json())

answers = pd.DataFrame(answers).set_index("TransactionID")
assert np.allclose(answers["risk"], expected["risk"], atol=0.0001)
assert (answers["decision"] == expected["decision"]).all()

print(f"All {HOW_MANY:,} live answers match our earlier results")
print(f"Time per payment: {np.median(times):.1f} ms typical, {np.percentile(times, 99):.1f} ms for the slowest 1%")
print("\nOne example of each decision:")
for decision, group in answers.groupby("decision"):
    row = group.sort_values("risk").iloc[-1]
    amount = expected.loc[row.name, "TransactionAmt"]
    print(f"  {decision:<7} ${amount:,.2f}, risk {row['risk']:.1%}  {', '.join(row['reasons'])}")

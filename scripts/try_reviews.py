"""Send some real payments, so there is something to check on the review page.

Start Redis and the service first, then run:  uv run python scripts/try_reviews.py
"""
import httpx2

from payments import load
from replay import as_messages, load_past

HOW_MANY = 500

load_past("validation")
sent_to_review = 0
with httpx2.Client(base_url="http://127.0.0.1:8000") as service:
    for message in as_messages(load("validation").head(HOW_MANY)):
        reply = service.post("/score", json=message)
        reply.raise_for_status()
        sent_to_review += reply.json()["decision"] == "review"

print(f"Sent {HOW_MANY} payments. {sent_to_review} of them need a person.")
print("Open http://127.0.0.1:8000/review to check them")

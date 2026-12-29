"""Remember what each card did, so we can describe its recent behaviour live.

Redis keeps one list per card, sorted by time. We use the same rule as card_clues.py:
only look at payments that happened before the current one.
"""
import redis
from redis.backoff import NoBackoff
from redis.retry import Retry

from payments import DAY

HOUR = 60 * 60
PIECES = [f"card{i}" for i in range(1, 7)] + ["addr1"]

# Give up quickly if Redis doesn't answer. A slow payment is worse than a missing history.
# Without "retry", the library tries again and again, and each payment waits almost 4 seconds.
store = redis.Redis(
    host="127.0.0.1",
    decode_responses=True,
    socket_connect_timeout=0.1,
    socket_timeout=0.1,
    retry=Retry(NoBackoff(), 0),
)


def card_name(payment: dict) -> str:
    """The same pieces card_clues.py uses to tell one card from another."""
    first_day = None if payment.get("D1") is None else payment["TransactionDT"] // DAY - payment["D1"]
    pieces = [*(payment.get(piece) for piece in PIECES), first_day]
    # 150 and 150.0 are the same card, so write every number the same way.
    return "card:" + "|".join(str(float(piece)) if isinstance(piece, (int, float)) else str(piece) for piece in pieces)


def look_up_and_add(payment: dict) -> dict:
    """Describe the card's past, then remember this payment."""
    name, now = card_name(payment), payment["TransactionDT"]
    me = str(payment["TransactionID"])

    # Both steps happen as one, so two payments at the same moment can't miss each other.
    with store.pipeline(transaction=True) as steps:
        steps.zrange(name, "-inf", now, byscore=True, withscores=True)
        # Adding the same payment twice changes nothing, so a repeated request is safe.
        steps.zadd(name, {f"{me}:{payment['TransactionAmt']}": now})
        past, _ = steps.execute()

    before = []
    for entry, time in past:
        id, amount = entry.split(":")
        if id != me:
            before.append((time, float(amount)))

    def recent(seconds: int) -> list[float]:
        return [amount for time, amount in before if now - seconds <= time < now]

    usual = sum(amount for _, amount in before) / len(before) if before else None
    return {
        "payments_before": len(before),
        "hours_since_last": (now - before[-1][0]) / HOUR if before else None,
        "times_usual_amount": payment["TransactionAmt"] / usual if before else None,
        "payments_last_hour": len(recent(HOUR)),
        "spent_last_hour": sum(recent(HOUR)),
        "payments_last_day": len(recent(DAY)),
        "spent_last_day": sum(recent(DAY)),
    }

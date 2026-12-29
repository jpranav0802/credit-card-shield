# Credit Card Shield

**Spots stolen-card payments in about 2 ms, and asks a person when it isn't sure.**

Every payment gets a risk score, a decision (allow, block or review) and the reasons behind it. Uncertain payments go to a page where a person approves or blocks them.

![The review page, showing a $412.50 payment with a 23% chance of fraud, what raised the risk, what the card did before, and buttons to approve or block it.](docs/review-page.png)

*The payments in this picture are made up.*

## Results

I trained the model on 120 days of payments and tuned it on the next 30. Then I ran the last month through the live service **once**, one payment at a time, and changed nothing afterwards. That month had 92,427 payments, and 3,213 of them were fraud.

| What the bank does | Simulated cost for the month |
| --- | --- |
| Nothing | $487,462 |
| Blocks every payment over $500 | $388,274 |
| Uses Credit Card Shield | **$182,548** |

- It stopped **73% of the money lost to fraud**.
- It blocked 1,270 honest payments, which is 1.4% of them.
- It sent about 129 payments a day to a person.
- A decision took 1.8 ms on a typical payment, and 8.9 ms or more on the slowest 1%.
- PR-AUC, which measures how well the model ranks fraud above honest payments, was 0.546. Guessing would score about 0.035.

**The money is simulated.** I assumed that wrongly blocking an honest customer costs $25, that a review costs $5, and that the reviewer is right 90% of the time.

## How it works

```mermaid
flowchart LR
    P[Payment] --> S[Service<br>FastAPI]
    S <--> M[Risk score<br>LightGBM]
    S <--> H[Card history<br>Redis]
    S --> A[Allow]
    S --> B[Block]
    S --> R[Review page] --> D[A person decides]
```

1. **Score.** The model looks at 431 details of the payment and gives a risk.
2. **Correct the risk.** A second step adjusts the score, so that "9%" means about 9 in 100 are fraud.
3. **Choose the cheapest option.** A 7% risk matters more on an $800 payment than on a $10 one. The service compares the expected cost of allowing, blocking and reviewing.
4. **Explain.** Blocked and reviewed payments come with the three details that raised the risk most.

If Redis stops, payments are still scored, just without the card's history.

## What I learned

- **Counting money beat counting mistakes.** On the tuning month, the best single cutoff cost $220,659. Weighing risk against the amount brought that down to $190,850 with the same model.
- **My own card-history clues barely helped the model** (PR-AUC 0.607 to 0.609), because Kaggle's data already contains similar ones. I left them out of the model and show them to the reviewer instead.
- **The model gets worse with time.** Its weekly PR-AUC fell from 0.73 right after training to about 0.5 a month later.
- **Watching the payments doesn't catch everything.** My alarm noticed a missing column within 3 hours and a wave of $1 test payments within 15. But it stayed almost silent while the model got worse, probably because the fraud itself had changed. Catching that takes confirmed fraud reports and regular retraining.

## Limits

- The data is one company's payments from a 2019 Kaggle competition, so the results may not carry over to a real bank.
- Kaggle hid what most columns mean, so some reasons only say "a hidden signal (C13)".
- The review page has no login. It is made to run on your own computer only.
- Reviewers' decisions are saved, but the model doesn't learn from them yet.

## Run it

You need [uv](https://docs.astral.sh/uv/), Docker and a Kaggle account.

1. Accept the rules of the [IEEE-CIS Fraud Detection](https://www.kaggle.com/c/ieee-fraud-detection/data) competition, download the data, and put the CSV files in a folder called `data`.
2. Prepare the data and train the model:

   ```bash
   uv run python scripts/prepare_data.py
   uv run python scripts/better_model.py
   uv run python scripts/calibrate.py
   ```

3. Start Redis and the service:

   ```bash
   docker compose up -d
   uv run uvicorn --app-dir scripts service:app
   ```

4. In a second terminal, send 500 payments, then open http://127.0.0.1:8000/review:

   ```bash
   uv run python scripts/try_reviews.py
   ```

## What's in `scripts`

| File | What it does |
| --- | --- |
| `prepare_data.py`, `payments.py` | Join the data and split it by time |
| `simple_model.py`, `better_model.py` | Train logistic regression, then LightGBM |
| `card_clues.py`, `compare_clues.py` | Build card-history clues and test whether they help |
| `decide.py`, `review.py`, `calibrate.py` | Turn a risk into the cheapest decision |
| `service.py`, `card_history.py`, `reviews.py` | The live service, card history and review queue |
| `replay.py` | Run a whole month through the live service |
| `monitor.py` | Raise an alarm when payments change |

The data isn't included here. You can download it from Kaggle (step 1 above).

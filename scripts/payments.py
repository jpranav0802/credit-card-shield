"""Load payments from one part of the timeline: train, validation or test.

We learn from the past and test on the future, the way a bank has to.
"""
from pathlib import Path

import pandas as pd
from pyarrow.parquet import read_table

FILE = Path(__file__).parent.parent / "data" / "payments.parquet"
DAY = 24 * 60 * 60  # seconds
START = DAY         # TransactionDT begins at exactly one day, not zero

# First day and last day of each part. The last day is not included.
PARTS = {
    "train": (0, 120),         # the model learns from these
    "validation": (120, 150),  # we use these to make choices, like when to block
    "test": (150, 183),        # we look at these once, at the very end
}


def load(part: str, columns: list[str] | None = None) -> pd.DataFrame:
    """Load one part. Name the columns you need to save time and memory."""
    first, end = PARTS[part]
    table = read_table(
        FILE,
        columns=columns,
        filters=[
            ("TransactionDT", ">=", START + first * DAY),
            ("TransactionDT", "<", START + end * DAY),
        ],
    )
    # Hand the data over piece by piece, so it is never in memory twice.
    return table.to_pandas(split_blocks=True, self_destruct=True)

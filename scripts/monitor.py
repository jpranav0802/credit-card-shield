"""Raise an alarm when payments stop looking like the ones the model learned from.

We can't check the model's score live, because banks often learn about fraud weeks later.
But we can see the payments straight away.

Run it with:  uv run python scripts/monitor.py
"""
import lightgbm as lgb
import numpy as np
import pandas as pd

from better_model import MODEL_FILE
from payments import DAY, FILE, START

HOUR = 60 * 60
NORMAL_DAYS = (90, 120)  # the last 30 days of training are our idea of "normal"
ALARM = 0.25             # a common rule of thumb: above 0.25 is a big change
HOW_MANY = 20            # watch the clues the model uses most


class Watcher:
    """Remembers how one clue normally looks, and measures how different it looks now."""

    def __init__(self, normal: pd.Series):
        self.is_words = isinstance(normal.dtype, pd.CategoricalDtype)
        if self.is_words:
            share = normal.value_counts(normalize=True)
            self.groups = list(share[share > 0.01].index)  # rare words share one group
        else:
            # Cut the numbers into about ten groups of similar size.
            self.groups = np.unique(normal.quantile(np.arange(0.1, 1, 0.1)).dropna())
        self.normal = self.shares(self.to_groups(normal))

    def to_groups(self, values: pd.Series) -> np.ndarray:
        """Give every payment a group number. "Missing" is a group too."""
        missing = len(self.groups) + 1
        if self.is_words:
            number = {word: i for i, word in enumerate(self.groups)}
            groups = values.astype(object).map(number).fillna(len(self.groups))
        else:
            groups = pd.Series(np.searchsorted(self.groups, values), index=values.index)
        return groups.mask(values.isna(), missing).to_numpy(int)

    def shares(self, groups: np.ndarray) -> np.ndarray:
        """What part of the payments is in each group? Never quite zero, so we can divide."""
        counts = np.bincount(groups, minlength=len(self.groups) + 2)
        return np.clip(counts / len(groups), 0.001, None)

    def change(self, groups: np.ndarray) -> float:
        """The PSI (population stability index). 0 means nothing changed."""
        now = self.shares(groups)
        return float(((now - self.normal) * np.log(now / self.normal)).sum())


def last_day(hours: np.ndarray, now: int) -> slice:
    """The payments from the 24 hours before now."""
    return slice(np.searchsorted(hours, now - 24), np.searchsorted(hours, now))


def real_alarms(table: pd.DataFrame, watchers: dict[str, Watcher]) -> None:
    """Check once a day, over all the days after training."""
    hours = ((table["TransactionDT"] - START) // HOUR).to_numpy()
    groups = {clue: watcher.to_groups(table[clue]) for clue, watcher in watchers.items()}
    print("Alarms in the 62 days after training, checking once a day")
    for clue, watcher in watchers.items():
        changes = pd.Series(
            {day: watcher.change(groups[clue][last_day(hours, (day + 1) * 24)]) for day in range(120, 182)}
        )
        alarms = changes[changes > ALARM]
        if len(alarms):
            days = ", ".join(str(day) for day in alarms.index[:6]) + (" ..." if len(alarms) > 6 else "")
            print(f"  {clue:<15} {len(alarms):>2} days, biggest change {alarms.max():.2f}   (days {days})")


def hours_to_notice(table: pd.DataFrame, watchers: dict[str, Watcher], problem: str, start: int) -> int | None:
    """Create a problem at one moment, check every hour, and see how long the alarm takes."""
    clue = "C1" if problem == "a column goes missing" else "TransactionAmt"
    hours = ((table["TransactionDT"] - START) // HOUR).to_numpy()
    for wait in range(1, 49):
        window = last_day(hours, start + wait)
        values = table[clue].iloc[window].copy()
        broken = hours[window] >= start
        if problem == "a column goes missing":
            values[broken] = np.nan
        elif problem == "amounts sent in cents":
            values[broken] *= 100
        else:  # thieves test stolen cards with $1 payments: 30% more payments than usual
            values = pd.concat([values, pd.Series(np.ones(int(broken.sum() * 0.3)))], ignore_index=True)
        if watchers[clue].change(watchers[clue].to_groups(values)) > ALARM:
            return wait
    return None


if __name__ == "__main__":
    model = lgb.Booster(model_file=MODEL_FILE)
    helped = pd.Series(model.feature_importance("gain"), index=model.feature_name())
    clues = list(helped.sort_values(ascending=False).index[:HOW_MANY])
    print(f"Watching {HOW_MANY} clues, which give {helped[clues].sum() / helped.sum():.0%} of the model's help\n")

    first, end = NORMAL_DAYS
    table = pd.read_parquet(
        FILE, columns=["TransactionDT", *clues], filters=[("TransactionDT", ">=", START + first * DAY)]
    )
    normal = table[table["TransactionDT"] < START + end * DAY]
    watchers = {clue: Watcher(normal[clue]) for clue in clues}

    real_alarms(table, watchers)

    print("\nProblems we created on purpose, starting at noon on five different days")
    for problem in ("a column goes missing", "amounts sent in cents", "thieves test cards with $1"):
        waits = [hours_to_notice(table, watchers, problem, day * 24 + 12) for day in (121, 125, 130, 137, 142)]
        found = [wait for wait in waits if wait]
        times = f"{min(found)} to {max(found)} hours" if found else "never"
        print(f"  {problem:<27} noticed {len(found)} of {len(waits)} times, after {times}")

"""Tests for the snapshot schema, its validator and the loader protocol."""

import pandas as pd
import pytest

from mm_sim.data.book import BookSnapshotLoader, validate_snapshots


def _good_snapshots() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "timestamp": pd.to_datetime(
                ["2026-01-05 10:00:00", "2026-01-05 10:00:01", "2026-01-05 10:00:01"]
            ),
            "bid_price": [100.0, 100.1, 100.0],
            "bid_size": [10.0, 7.0, 20.0],
            "ask_price": [100.5, 100.5, 100.4],
            "ask_size": [10.0, 12.0, 6.0],
        }
    )


class InMemoryLoader:
    """The smallest possible loader: hands back a DataFrame it was given."""

    def __init__(self, snapshots: pd.DataFrame) -> None:
        self.snapshots = snapshots

    def load(self) -> pd.DataFrame:
        return self.snapshots


def test_a_loader_only_needs_a_load_method():
    loader = InMemoryLoader(_good_snapshots())
    assert isinstance(loader, BookSnapshotLoader)
    validate_snapshots(loader.load())


def test_valid_snapshots_pass_through_unchanged():
    snapshots = _good_snapshots()
    assert validate_snapshots(snapshots) is snapshots


def _broken(column: str, row: int, value) -> pd.DataFrame:
    snapshots = _good_snapshots()
    snapshots.loc[row, column] = value
    return snapshots


@pytest.mark.parametrize(
    ("snapshots", "reason"),
    [
        (_good_snapshots().drop(columns="ask_size"), "missing columns"),
        (_broken("bid_size", 1, float("nan")), "missing values"),
        (_good_snapshots().assign(timestamp=[1, 2, 3]), "datetime"),
        (_good_snapshots().iloc[::-1], "sorted"),  # newest first
        (_broken("ask_size", 0, 0.0), "ask_size must be positive"),  # empty level
        (_broken("bid_price", 2, -1.0), "bid_price must be positive"),
        (_broken("bid_price", 1, 100.5), "crossed or locked"),  # bid == ask
        (_broken("bid_price", 1, 100.7), "crossed or locked"),  # bid > ask
    ],
    ids=[
        "missing-column",
        "nan",
        "not-datetime",
        "unsorted",
        "zero",
        "negative",
        "locked",
        "crossed",
    ],
)
def test_invalid_snapshots_are_rejected_for_the_right_reason(snapshots, reason):
    with pytest.raises(ValueError, match=reason):
        validate_snapshots(snapshots)

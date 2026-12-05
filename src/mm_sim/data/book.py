"""Top-of-book snapshots: the schema every real-data loader must produce.

One row per snapshot of the best bid and ask:

    timestamp  pandas datetime, oldest first (equal timestamps are allowed)
    bid_price  best bid price
    bid_size   quantity resting at the best bid
    ask_price  best ask price
    ask_size   quantity resting at the best ask
"""

from typing import Protocol, runtime_checkable

import pandas as pd

SNAPSHOT_COLUMNS = ("timestamp", "bid_price", "bid_size", "ask_price", "ask_size")


@runtime_checkable
class BookSnapshotLoader(Protocol):
    """Anything that can produce top-of-book snapshots in the standard schema.

    The loader for whichever data source is chosen implements this, so the OFI and cost
    model code never needs to know where the data came from.
    """

    def load(self) -> pd.DataFrame:
        """Return the snapshots, one row each, with at least the columns in SNAPSHOT_COLUMNS."""
        ...


def validate_snapshots(snapshots: pd.DataFrame) -> pd.DataFrame:
    """Check that snapshots follow the schema and make physical sense; return them unchanged.

    Raises ValueError for missing columns or values, a non-datetime or unsorted timestamp
    column, non-positive prices or sizes, or a crossed or locked book (bid >= ask).
    Catching these at the boundary means a bad file fails loudly here instead of quietly
    producing a wrong OFI series later.
    """
    missing = [column for column in SNAPSHOT_COLUMNS if column not in snapshots.columns]
    if missing:
        raise ValueError(f"snapshots are missing columns: {missing}")
    data = snapshots[list(SNAPSHOT_COLUMNS)]
    if data.isna().any().any():
        raise ValueError("snapshots contain missing values")
    if not pd.api.types.is_datetime64_any_dtype(data["timestamp"]):
        raise ValueError("timestamp must be a datetime column")
    if not data["timestamp"].is_monotonic_increasing:
        raise ValueError("snapshots must be sorted by timestamp, oldest first")
    for column in ("bid_price", "bid_size", "ask_price", "ask_size"):
        if (data[column] <= 0).any():
            raise ValueError(f"{column} must be positive in every snapshot")
    if (data["bid_price"] >= data["ask_price"]).any():
        raise ValueError("crossed or locked book: bid_price >= ask_price in some snapshots")
    return snapshots

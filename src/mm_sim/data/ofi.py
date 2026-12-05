"""Order-flow imbalance (OFI) from top-of-book snapshots (Cont, Kukanov and Stoikov, 2014).

Between consecutive snapshots n-1 and n, the order-flow event is

    e_n =   1{Pb_n >= Pb_n-1} * qb_n  -  1{Pb_n <= Pb_n-1} * qb_n-1
          - 1{Pa_n <= Pa_n-1} * qa_n  +  1{Pa_n >= Pa_n-1} * qa_n-1

with Pb, qb the best bid price and size and Pa, qa the best ask price and size. On the
bid side, new or better-priced bid depth counts as buying pressure and bid depth that is
taken out (traded or cancelled) as selling pressure; the ask side is the mirror image.
OFI over an interval is the sum of e_n over the updates in it. The paper finds that
short-horizon mid-price changes are roughly linear in OFI.
"""

import pandas as pd


def order_flow_events(snapshots: pd.DataFrame) -> pd.Series:
    """e_n for every snapshot after the first, indexed like snapshots.iloc[1:].

    Expects snapshots in the standard schema (see book.validate_snapshots).
    """
    # Plain float arrays whatever the source's column types (e.g. nullable integers).
    bid_price = snapshots["bid_price"].to_numpy(dtype=float)
    bid_size = snapshots["bid_size"].to_numpy(dtype=float)
    ask_price = snapshots["ask_price"].to_numpy(dtype=float)
    ask_size = snapshots["ask_size"].to_numpy(dtype=float)

    # The [1:] slices are snapshot n and the [:-1] slices are snapshot n-1, so each
    # comparison below runs over every consecutive pair at once. A True/False indicator
    # multiplied by a size gives either the size or 0, exactly like 1{...} * q.
    events = (
        (bid_price[1:] >= bid_price[:-1]) * bid_size[1:]
        - (bid_price[1:] <= bid_price[:-1]) * bid_size[:-1]
        - (ask_price[1:] <= ask_price[:-1]) * ask_size[1:]
        + (ask_price[1:] >= ask_price[:-1]) * ask_size[:-1]
    )
    return pd.Series(events, index=snapshots.index[1:], name="ofi_event")


def order_flow_imbalance(snapshots: pd.DataFrame, interval: str) -> pd.Series:
    """OFI per time interval: the sum of e_n over the updates that fall in each interval.

    `interval` is a pandas frequency string such as "1s" or "100ms". Each e_n belongs to
    the interval containing snapshot n (the later snapshot of its pair), and intervals
    with no updates get an OFI of 0.
    """
    events = order_flow_events(snapshots)
    event_times = pd.DatetimeIndex(snapshots["timestamp"].iloc[1:])
    return pd.Series(events.to_numpy(), index=event_times, name="ofi").resample(interval).sum()

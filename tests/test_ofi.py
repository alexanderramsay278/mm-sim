"""Hand-computed tests for order-flow imbalance (Cont, Kukanov and Stoikov, 2014)."""

import numpy as np
import pandas as pd

from mm_sim.data.book import validate_snapshots
from mm_sim.data.ofi import order_flow_events, order_flow_imbalance

# One snapshot per row: (seconds after 10:00:00, bid price, bid size, ask price, ask size).
# Each update after the first exercises one case of the definition.
ROWS = [
    (0.0, 100.0, 10, 100.5, 10),  # starting book
    (0.5, 100.0, 15, 100.5, 10),  # bid unchanged, size 10 -> 15:  e = 15 - 10 = +5
    (1.0, 100.1, 7, 100.5, 10),  # bid improves to 100.1 (7):     e = +7
    (1.5, 100.0, 20, 100.5, 10),  # bid level of 7 is gone:        e = -7
    (2.0, 100.0, 20, 100.5, 14),  # ask unchanged, size 10 -> 14:  e = -(14 - 10) = -4
    (2.5, 100.0, 20, 100.4, 6),  # ask improves to 100.4 (6):     e = -6
    (3.0, 100.0, 20, 100.5, 9),  # ask level of 6 is gone:        e = +6
]
EXPECTED_EVENTS = [5.0, 7.0, -7.0, -4.0, -6.0, 6.0]


def _snapshots(rows) -> pd.DataFrame:
    seconds, bid_price, bid_size, ask_price, ask_size = zip(*rows, strict=True)
    start = pd.Timestamp("2026-01-05 10:00:00")
    return validate_snapshots(
        pd.DataFrame(
            {
                "timestamp": start + pd.to_timedelta(seconds, unit="s"),
                "bid_price": bid_price,
                "bid_size": bid_size,
                "ask_price": ask_price,
                "ask_size": ask_size,
            }
        )
    )


def test_each_case_of_the_definition_hand_computed():
    events = order_flow_events(_snapshots(ROWS))
    np.testing.assert_allclose(events.to_numpy(), EXPECTED_EVENTS)


def test_events_are_indexed_by_the_later_snapshot_of_each_pair():
    snapshots = _snapshots(ROWS)
    assert list(order_flow_events(snapshots).index) == list(snapshots.index[1:])


def test_an_unchanged_book_carries_no_order_flow():
    still = [(t, 100.0, 10, 100.5, 10) for t in (0.0, 1.0, 2.0)]
    np.testing.assert_allclose(order_flow_events(_snapshots(still)).to_numpy(), [0.0, 0.0])


def test_bid_and_ask_flows_mirror_each_other():
    # Adding 5 to the bid is +5; adding 5 to the ask is -5.
    bid_added = [(0.0, 100.0, 10, 100.5, 10), (1.0, 100.0, 15, 100.5, 10)]
    ask_added = [(0.0, 100.0, 10, 100.5, 10), (1.0, 100.0, 10, 100.5, 15)]
    assert order_flow_events(_snapshots(bid_added)).iloc[0] == 5.0
    assert order_flow_events(_snapshots(ask_added)).iloc[0] == -5.0


def test_ofi_sums_events_per_interval():
    ofi = order_flow_imbalance(_snapshots(ROWS), "1s")
    # [10:00:00, 10:00:01): +5.  [01, 02): +7 - 7.  [02, 03): -4 - 6.  [03, 04): +6.
    np.testing.assert_allclose(ofi.to_numpy(), [5.0, 0.0, -10.0, 6.0])
    assert ofi.index[0] == pd.Timestamp("2026-01-05 10:00:00")


def test_intervals_without_updates_get_zero():
    rows = [(0.0, 100.0, 10, 100.5, 10), (0.5, 100.0, 12, 100.5, 10), (3.5, 100.0, 15, 100.5, 10)]
    ofi = order_flow_imbalance(_snapshots(rows), "1s")
    np.testing.assert_allclose(ofi.to_numpy(), [2.0, 0.0, 0.0, 3.0])

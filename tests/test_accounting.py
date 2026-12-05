"""Hand-computed tests for cash, inventory and mark-to-market PnL."""

import numpy as np
import pytest

from mm_sim.accounting import Account, mark_to_market
from mm_sim.types import Fill, Side


def _fill(side: Side, price: float, mid: float = 100.0) -> Fill:
    return Fill(step=0, side=side, price=price, mid=mid, informed=False)


def test_account_starts_flat():
    account = Account()
    assert (account.cash, account.inventory) == (0.0, 0)


def test_round_trip_earns_the_spread():
    account = Account()
    account.apply_fill(_fill(Side.BID, 99.5))  # buy one at 99.5
    assert (account.cash, account.inventory) == (-99.5, 1)
    account.apply_fill(_fill(Side.ASK, 100.5))  # sell it back at 100.5
    assert account.cash == pytest.approx(1.0)  # the full spread, 100.5 - 99.5
    assert account.inventory == 0


def test_open_position_is_valued_at_the_mid():
    # Buy at 99, buy at 98, sell at 101: cash = -99 - 98 + 101 = -96, long 1 unit.
    account = Account()
    for side, price in [(Side.BID, 99.0), (Side.BID, 98.0), (Side.ASK, 101.0)]:
        account.apply_fill(_fill(side, price))
    assert (account.cash, account.inventory) == (-96.0, 1)
    # Valued at a mid of 100: -96 + 1 * 100 = 4.
    assert mark_to_market(account.cash, account.inventory, 100.0) == pytest.approx(4.0)


def test_short_position_loses_when_the_mid_rises():
    account = Account()
    account.apply_fill(_fill(Side.ASK, 100.5))  # short one unit at 100.5
    assert mark_to_market(account.cash, account.inventory, 100.0) == pytest.approx(0.5)
    assert mark_to_market(account.cash, account.inventory, 102.0) == pytest.approx(-1.5)


def test_mark_to_market_works_element_wise_on_arrays():
    cash = np.array([0.0, -99.5, 1.0])
    inventory = np.array([0, 1, 0])
    mid = np.array([100.0, 100.25, 101.0])
    np.testing.assert_allclose(mark_to_market(cash, inventory, mid), [0.0, 0.75, 1.0])

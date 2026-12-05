"""Tests for the core value types."""

import dataclasses
import math

import pytest

from mm_sim.types import Fill, Order, Quote, Side, State


def test_side_sign_is_the_inventory_change_per_fill():
    assert Side.BID.sign == 1  # our bid filled: we bought one unit
    assert Side.ASK.sign == -1  # our ask filled: we sold one unit


def test_distance_from_mid_is_positive_for_orders_behind_the_mid():
    assert Order(Side.BID, 99.5).distance_from(100.0) == pytest.approx(0.5)
    assert Order(Side.ASK, 100.5).distance_from(100.0) == pytest.approx(0.5)


def test_distance_from_mid_is_negative_for_orders_through_the_mid():
    # A bid above the mid (or an ask below it) is more aggressive than the mid itself.
    assert Order(Side.BID, 100.25).distance_from(100.0) == pytest.approx(-0.25)
    assert Order(Side.ASK, 99.75).distance_from(100.0) == pytest.approx(-0.25)


def test_quote_orders_are_bid_then_ask_at_the_quoted_prices():
    bid, ask = Quote(bid=99.0, ask=101.0).orders()
    assert bid == Order(Side.BID, 99.0)
    assert ask == Order(Side.ASK, 101.0)


@pytest.mark.parametrize(
    ("bid", "ask"),
    [
        (101.0, 99.0),  # crossed
        (100.0, 100.0),  # locked
        (math.nan, 101.0),
        (99.0, math.inf),
    ],
)
def test_quote_rejects_impossible_prices(bid, ask):
    with pytest.raises(ValueError):
        Quote(bid=bid, ask=ask)


def test_types_are_immutable():
    # Strategies receive a State; being frozen guarantees they cannot change the simulator's view.
    state = State(t=0.0, mid=100.0, inventory=0)
    with pytest.raises(dataclasses.FrozenInstanceError):
        state.inventory = 5  # type: ignore[misc]
    fill = Fill(step=0, side=Side.BID, price=99.0, mid=100.0, informed=False)
    with pytest.raises(dataclasses.FrozenInstanceError):
        fill.price = 98.0  # type: ignore[misc]

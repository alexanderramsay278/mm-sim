"""Tests for the symmetric fixed-half-spread baseline."""

import math

import pytest

from mm_sim.strategies.base import Strategy
from mm_sim.strategies.symmetric import SymmetricStrategy
from mm_sim.types import State


@pytest.mark.parametrize("inventory", [-7, 0, 12])
@pytest.mark.parametrize("mid", [50.0, 100.0])
def test_quotes_are_centred_on_the_mid_whatever_the_inventory(mid, inventory):
    quote = SymmetricStrategy(half_spread=0.75).quote(State(t=0.3, mid=mid, inventory=inventory))
    assert quote.bid == pytest.approx(mid - 0.75)
    assert quote.ask == pytest.approx(mid + 0.75)


@pytest.mark.parametrize("half_spread", [0.0, -0.5, math.nan])
def test_rejects_non_positive_half_spread(half_spread):
    with pytest.raises(ValueError):
        SymmetricStrategy(half_spread=half_spread)


def test_conforms_to_the_strategy_protocol():
    assert isinstance(SymmetricStrategy(half_spread=1.0), Strategy)

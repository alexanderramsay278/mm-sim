"""Shared test helpers."""

from dataclasses import dataclass

import pytest

from mm_sim.types import Quote, State


@dataclass(frozen=True)
class FixedOffsetStrategy:
    """Quote mid - bid_offset and mid + ask_offset, so a test can control each side separately."""

    bid_offset: float
    ask_offset: float

    def quote(self, state: State) -> Quote:
        return Quote(bid=state.mid - self.bid_offset, ask=state.mid + self.ask_offset)


@pytest.fixture
def bid_only_strategy() -> FixedOffsetStrategy:
    """Bid 0.5 below the mid; the ask sits 1000 above it, too far away to ever fill."""
    return FixedOffsetStrategy(bid_offset=0.5, ask_offset=1000.0)

"""Symmetric baseline: a fixed half-spread around the mid that ignores inventory."""

from dataclasses import dataclass

from mm_sim.types import Quote, State


@dataclass(frozen=True)
class SymmetricStrategy:
    """Always quote mid - half_spread and mid + half_spread, whatever the inventory.

    This is the benchmark the inventory-aware strategy has to beat. Because its quotes
    never lean against its position, both sides are always equally likely to fill, so its
    inventory is a driftless random walk: it earns the spread but leaves inventory risk
    unmanaged.
    """

    half_spread: float

    def __post_init__(self) -> None:
        if not self.half_spread > 0:  # written this way so NaN is rejected too
            raise ValueError(f"half_spread must be positive, got {self.half_spread}")

    def quote(self, state: State) -> Quote:
        return Quote(bid=state.mid - self.half_spread, ask=state.mid + self.half_spread)

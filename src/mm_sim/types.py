"""Core value types shared by the simulator, the strategies and the metrics.

Every order is for one unit, as in the Avellaneda-Stoikov model, so inventory is an
integer number of units and each fill changes it by exactly one. All types are frozen
dataclasses: a strategy receives a State it cannot modify, and a Fill cannot be edited
after the fact, so the recorded history is exactly what happened.
"""

import math
from dataclasses import dataclass
from enum import Enum


class Side(Enum):
    """Which of our two resting orders an event refers to."""

    BID = "bid"  # our buy order: when it fills, we buy one unit
    ASK = "ask"  # our sell order: when it fills, we sell one unit

    @property
    def sign(self) -> int:
        """+1 for BID and -1 for ASK: the change in our inventory when that order fills.

        Signing by side lets one formula cover both sides. For example a markout is
        sign * (later mid - mid at the fill), which is positive when the price moved our way.
        """
        return 1 if self is Side.BID else -1


@dataclass(frozen=True)
class State:
    """What a strategy can see when it chooses its quote for the next time step."""

    t: float  # time since the start of the session, in model units (0 <= t < T)
    mid: float  # current mid-price
    inventory: int  # units held: positive means long, negative means short


@dataclass(frozen=True)
class Order:
    """One of our resting limit orders: buy (BID) or sell (ASK) one unit at `price`."""

    side: Side
    price: float

    def distance_from(self, mid: float) -> float:
        """How far the order sits from the mid, measured away from the market.

        This is the delta in the arrival-intensity model. A bid at 99.5 with the mid at
        100 has delta 0.5, and so does an ask at 100.5. A negative delta means the order
        is through the mid, i.e. more aggressive than the mid itself.
        """
        if self.side is Side.BID:
            return mid - self.price
        return self.price - mid


@dataclass(frozen=True)
class Quote:
    """The two-sided market a strategy makes for one time step."""

    bid: float
    ask: float

    def __post_init__(self) -> None:
        # A strategy bug (NaN, inf, or bid >= ask) should fail here, where it happens,
        # rather than quietly produce impossible fills later in the simulation.
        if not (math.isfinite(self.bid) and math.isfinite(self.ask)):
            raise ValueError(f"quote prices must be finite, got bid={self.bid}, ask={self.ask}")
        if self.bid >= self.ask:
            raise ValueError(f"crossed or locked quote: bid={self.bid} >= ask={self.ask}")

    def orders(self) -> tuple[Order, Order]:
        """The quote as two resting orders, bid first, so callers can loop over both sides."""
        return Order(Side.BID, self.bid), Order(Side.ASK, self.ask)


@dataclass(frozen=True)
class Fill:
    """One execution against one of our orders."""

    step: int  # index of the time step in which the fill happened
    side: Side  # which of our orders was hit (BID means we bought)
    price: float  # our quoted price, which is the price we traded at
    mid: float  # mid-price at the moment of the fill: the reference for edge and markouts
    informed: bool  # True if the counterparty knew where the price was going next

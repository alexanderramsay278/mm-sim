"""The simulated market: mid-price dynamics and order arrivals (the Avellaneda-Stoikov model).

Mid-price: arithmetic Brownian motion, S_{i+1} = S_i + sigma * sqrt(dt) * Z_i with
Z_i ~ N(0, 1). docs/DESIGN.md explains why arithmetic rather than geometric.

Order arrivals: market orders that would hit a quote sitting at distance delta from the
mid arrive as a Poisson process with intensity lambda(delta) = A * exp(-k * delta).
Quotes further from the mid earn more per fill but are hit less often; k sets how fast
the hit rate falls away.

Informed flow (optional, off by default): each fill is against an informed trader with
probability `informed_fraction`. An informed trader knows where the price is going, so
after their trade the mid moves `informed_impact` in their direction, against us. The
remaining fills are noise traders whose trades carry no information.
"""

import math
from dataclasses import dataclass

from mm_sim.types import Side


@dataclass(frozen=True)
class MarketParams:
    """Parameters of the simulated market.

    The defaults are the simulation parameters in Section 4 of Avellaneda and Stoikov
    (2008): S0 = 100, sigma = 2, A = 140, k = 1.5, T = 1 and dt = 0.005 (200 steps).
    """

    s0: float = 100.0  # starting mid-price
    sigma: float = 2.0  # mid-price volatility, in price units per square root of time
    A: float = 140.0  # arrival rate of orders that would hit a quote sitting at the mid
    k: float = 1.5  # how quickly the arrival rate decays with distance from the mid
    T: float = 1.0  # length of the trading session
    n_steps: int = 200  # number of discrete time steps in the session
    informed_fraction: float = 0.0  # chance that a fill is against an informed trader
    informed_impact: float = 0.5  # permanent mid move after an informed fill, in price units

    def __post_init__(self) -> None:
        # Each rule paired with whether it holds, so one error message lists every problem.
        rules = {
            "s0 > 0": self.s0 > 0,
            "sigma >= 0": self.sigma >= 0,
            "A > 0": self.A > 0,
            "k > 0": self.k > 0,
            "T > 0": self.T > 0,
            "n_steps >= 1": self.n_steps >= 1,
            "0 <= informed_fraction <= 1": 0 <= self.informed_fraction <= 1,
            "informed_impact >= 0": self.informed_impact >= 0,
        }
        broken = [rule for rule, holds in rules.items() if not holds]
        if broken:
            raise ValueError(f"invalid MarketParams, these must hold: {', '.join(broken)}")

    @property
    def dt(self) -> float:
        """Length of one time step."""
        return self.T / self.n_steps


def arrival_intensity(delta: float, A: float, k: float) -> float:
    """lambda(delta) = A * exp(-k * delta): how often a quote at distance delta gets hit."""
    return A * math.exp(-k * delta)


def fill_probability(delta: float, A: float, k: float, dt: float) -> float:
    """Probability that a quote at distance delta is hit during one step of length dt.

    lambda(delta) * dt is the Bernoulli approximation to the Poisson arrivals that the
    paper's own simulation uses, so results stay comparable with it. It is capped at 1
    because a quote far through the mid would otherwise get a "probability" above one.
    Each side can fill at most once per step.
    """
    return min(1.0, arrival_intensity(delta, A, k) * dt)


def next_mid(mid: float, sigma: float, dt: float, shock: float) -> float:
    """One step of arithmetic Brownian motion, driven by a standard normal `shock`."""
    return mid + sigma * math.sqrt(dt) * shock


def informed_impact(side: Side, size: float) -> float:
    """Mid-price move after an informed trader fills our order on `side`.

    The informed trader is our counterparty. If they sold to us (our BID filled) it is
    because they expect the price to fall, so the mid moves down by `size`; if they
    bought from us (our ASK filled), it moves up. Either way the move goes against the
    position we just took on, which is what adverse selection means.
    """
    return -side.sign * size

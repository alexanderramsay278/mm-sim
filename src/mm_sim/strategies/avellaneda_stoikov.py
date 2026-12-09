"""Avellaneda-Stoikov (2008) inventory-aware quoting.

M3 IS ALEX'S TO WRITE. `reservation_price` and `optimal_spread` are deliberately left
unimplemented: write them from memory after reading the paper and filling in
docs/THEORY.md, then run tests/test_avellaneda_stoikov.py (its docstring explains how the
xfail markers tell you when you are done). The strategy class at the bottom, which turns
the two functions into quotes, is wiring and is already finished.
"""

import math
from dataclasses import dataclass

from mm_sim.types import Quote, State


def reservation_price(
    mid: float, inventory: int, gamma: float, sigma: float, t_remaining: float
) -> float:
    """The price at which the market maker is indifferent to holding its current inventory.

    Args:
        mid: current mid-price.
        inventory: current inventory in units (positive means long, negative means short).
        gamma: risk aversion, gamma > 0. Larger means more averse to inventory risk.
        sigma: mid-price volatility, in price units per square root of time.
        t_remaining: time left in the session, T - t, with t_remaining >= 0.

    Returns:
        The reservation price, in price units. The strategy centres its quotes on it
        instead of on the mid.

    Properties your implementation must satisfy (the tests check each one):
        - flat inventory: it equals the mid;
        - long inventory: strictly below the mid (you lean towards selling);
          short inventory: strictly above the mid;
        - symmetric: inventory q and -q move it by equal and opposite amounts;
        - no time left (t_remaining == 0): it equals the mid, whatever the inventory;
        - for nonzero inventory, its distance from the mid grows with |inventory|, gamma,
          sigma and t_remaining;
        - it depends on sigma and t_remaining only through the remaining price variance
          sigma**2 * t_remaining.
    """
    # Holding q units for the rest of the session has variance q^2 * sigma^2 * t_remaining.
    # Pricing that risk at gamma/2 per unit of variance, one more unit costs about
    # gamma * sigma^2 * t_remaining per unit already held. So the personal price sits
    # that far below the mid per unit held when long, and that far above when short.
    return mid - inventory * gamma * sigma**2 * t_remaining


def optimal_spread(gamma: float, sigma: float, k: float, t_remaining: float) -> float:
    """The total width (ask minus bid) of the optimal quotes.

    Args:
        gamma: risk aversion, gamma > 0.
        sigma: mid-price volatility, in price units per square root of time.
        k: how fast the order-arrival intensity decays with distance from the mid, k > 0.
        t_remaining: time left in the session, T - t, with t_remaining >= 0.

    Returns:
        The spread, in price units. The strategy quotes half of it on each side of the
        reservation price.

    Properties your implementation must satisfy (the tests check each one):
        - strictly positive for every valid input, including t_remaining == 0;
        - increasing in sigma and in t_remaining while gamma and k are fixed (more
          inventory risk still to carry), and dependent on them only through
          sigma**2 * t_remaining;
        - decreasing in k: the faster fills dry up as you quote wider, the tighter you
          should quote;
        - as gamma tends to 0 it tends to the risk-neutral spread 2 / k;
        - it does not depend on inventory (inventory moves the centre, not the width).
    """
    # Two parts. The risk part widens the quotes when inventory risk is still large
    # (high gamma, high volatility, lots of time left) and vanishes at the end of the
    # session. The fill part is the profit-per-fill versus fills trade-off from the
    # exponential fill rate; as gamma -> 0 it tends to 2 / k.
    risk_part = gamma * sigma**2 * t_remaining
    fill_part = (2 / gamma) * math.log(1 + gamma / k)
    return risk_part + fill_part


@dataclass(frozen=True)
class AvellanedaStoikovStrategy:
    """Quote symmetrically around the reservation price instead of around the mid.

    In the simulator the parameters are the market's true values. A real market maker
    would have to estimate sigma and k, and the strategy is only as good as those
    estimates.
    """

    gamma: float  # risk aversion
    k: float  # order-arrival decay rate, the market's k
    sigma: float  # mid-price volatility, the market's sigma
    T: float  # end of the trading session, the market's T

    def __post_init__(self) -> None:
        for name in ("gamma", "k", "sigma", "T"):
            value = getattr(self, name)
            if not value > 0:  # written this way so NaN is rejected too
                raise ValueError(f"{name} must be positive, got {value}")

    def quote(self, state: State) -> Quote:
        if state.t > self.T:
            raise ValueError(f"state.t = {state.t} is after the end of the session T = {self.T}")
        t_remaining = self.T - state.t
        r = reservation_price(state.mid, state.inventory, self.gamma, self.sigma, t_remaining)
        spread = optimal_spread(self.gamma, self.sigma, self.k, t_remaining)
        return Quote(bid=r - spread / 2, ask=r + spread / 2)

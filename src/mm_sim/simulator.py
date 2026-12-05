"""The simulation loop: one trading session of quotes, fills, inventory, cash and mid-prices."""

from dataclasses import dataclass

import numpy as np

from mm_sim.accounting import Account, mark_to_market
from mm_sim.market import MarketParams, fill_probability, informed_impact, next_mid
from mm_sim.strategies.base import Strategy
from mm_sim.types import Fill, State


@dataclass(frozen=True)
class PathResult:
    """Everything recorded on one simulated path.

    Arrays indexed by time point have n_steps + 1 entries: index 0 is the start of the
    session and index n_steps is the end. Arrays indexed by step have n_steps entries.
    """

    mid: np.ndarray  # mid-price at each time point
    inventory: np.ndarray  # inventory at each time point (after that step's fills)
    cash: np.ndarray  # cash at each time point
    bid: np.ndarray  # bid posted at each step
    ask: np.ndarray  # ask posted at each step
    fills: tuple[Fill, ...]  # every fill, in time order

    @property
    def n_steps(self) -> int:
        return len(self.bid)

    @property
    def pnl(self) -> np.ndarray:
        """Mark-to-market PnL at each time point."""
        return mark_to_market(self.cash, self.inventory, self.mid)


def simulate_path(strategy: Strategy, params: MarketParams, seed: int) -> PathResult:
    """Run one trading session and record everything that happened.

    Order of events in step i (time t_i = i * dt):
      1. the strategy sees State(t_i, mid_i, inventory) and posts a quote;
      2. each side is hit with probability lambda(delta) * dt, at our quoted price;
      3. the mid moves by a Brownian increment plus any informed-trader impact.
    So fills happen at the mid the quote was based on, and the inventory after step i's
    fills is what is exposed to the price move from mid_i to mid_{i+1}.
    """
    rng = np.random.default_rng(seed)
    n = params.n_steps
    dt = params.dt
    # Draw every random number up front in a fixed layout. The draws then depend only on
    # the seed, never on what the strategy did, so two strategies run with the same seed
    # face the same random market (common random numbers): differences between them
    # come from the strategy, not from luck.
    shocks = rng.standard_normal(n)  # Brownian increments of the mid
    fill_draws = rng.random((n, 2))  # column 0 is the bid side, column 1 the ask side
    informed_draws = rng.random((n, 2))  # same layout: is that fill's counterparty informed?

    mid = np.empty(n + 1)
    inventory = np.zeros(n + 1, dtype=np.int64)
    cash = np.zeros(n + 1)
    bid = np.empty(n)
    ask = np.empty(n)
    fills: list[Fill] = []
    account = Account()
    mid[0] = params.s0

    for i in range(n):
        quote = strategy.quote(State(t=i * dt, mid=float(mid[i]), inventory=account.inventory))
        bid[i], ask[i] = quote.bid, quote.ask

        impact = 0.0
        sides = zip(quote.orders(), fill_draws[i], informed_draws[i], strict=True)
        for order, u_fill, u_informed in sides:
            delta = order.distance_from(mid[i])
            if u_fill < fill_probability(delta, params.A, params.k, dt):
                fill = Fill(
                    step=i,
                    side=order.side,
                    price=order.price,
                    mid=float(mid[i]),
                    informed=bool(u_informed < params.informed_fraction),
                )
                account.apply_fill(fill)
                fills.append(fill)
                if fill.informed:
                    impact += informed_impact(fill.side, params.informed_impact)

        mid[i + 1] = next_mid(mid[i], params.sigma, dt, shocks[i]) + impact
        inventory[i + 1] = account.inventory
        cash[i + 1] = account.cash

    return PathResult(mid=mid, inventory=inventory, cash=cash, bid=bid, ask=ask, fills=tuple(fills))


def simulate_paths(
    strategy: Strategy, params: MarketParams, n_paths: int, seed: int
) -> list[PathResult]:
    """Simulate n_paths sessions with seeds seed, seed + 1, ..., seed + n_paths - 1.

    Every caller uses this same seeding rule, so path i of one strategy or parameter set
    always uses the same random draws as path i of another.
    """
    return [simulate_path(strategy, params, seed + i) for i in range(n_paths)]

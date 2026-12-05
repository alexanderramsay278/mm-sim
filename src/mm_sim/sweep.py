"""Parameter sweeps: many seeded paths per parameter cell, collected into DataFrames.

A cell is one combination of strategy, strategy knob and market parameters (k, sigma,
informed fraction). Each strategy has a single knob that trades expected PnL against
inventory risk, so sweeping it traces that strategy's risk/return frontier:

- symmetric baseline: the half-spread;
- Avellaneda-Stoikov: the risk aversion gamma.

Every cell uses the same seeds (see simulator.simulate_paths), so cells differ only in
their parameters, not in their luck.
"""

import itertools
import math
from dataclasses import dataclass, field, replace

import pandas as pd

from mm_sim.market import MarketParams
from mm_sim.metrics import path_metrics, summarize_paths
from mm_sim.simulator import simulate_paths
from mm_sim.strategies.avellaneda_stoikov import AvellanedaStoikovStrategy
from mm_sim.strategies.base import Strategy
from mm_sim.strategies.symmetric import SymmetricStrategy

# Strategy name -> the column holding its knob. The order here is the order strategies
# are drawn in, and each one keeps the same colour in every figure.
KNOB = {"symmetric": "half_spread", "avellaneda-stoikov": "gamma"}


def make_strategy(name: str, market: MarketParams, knob_value: float) -> Strategy:
    """Build the named strategy. A-S is given the market's true k, sigma and T."""
    if name == "symmetric":
        return SymmetricStrategy(half_spread=knob_value)
    if name == "avellaneda-stoikov":
        return AvellanedaStoikovStrategy(
            gamma=knob_value, k=market.k, sigma=market.sigma, T=market.T
        )
    raise ValueError(f"unknown strategy {name!r}, expected one of {list(KNOB)}")


@dataclass(frozen=True)
class SweepConfig:
    """What to run. Every market combination is crossed with every strategy knob value."""

    # Strategy name -> knob values to try. Only the strategies listed here are run.
    knobs: dict[str, tuple[float, ...]] = field(
        default_factory=lambda: {"symmetric": (0.3, 0.5, 0.7, 1.0, 1.5)}
    )
    ks: tuple[float, ...] = (1.5,)
    sigmas: tuple[float, ...] = (2.0,)
    informed_fractions: tuple[float, ...] = (0.0,)
    n_paths: int = 100
    seed: int = 0
    markout_horizon: int = 5
    # Everything that is not swept (s0, A, T, n_steps, informed_impact) comes from here.
    base_market: MarketParams = field(default_factory=MarketParams)


@dataclass(frozen=True)
class Cell:
    """One parameter combination of a sweep."""

    strategy: str
    knob_value: float  # half-spread for the symmetric baseline, gamma for A-S
    k: float
    sigma: float
    informed_fraction: float

    def as_row(self) -> dict[str, str | float]:
        """The cell's columns in the result DataFrames.

        Both knob columns are always present and the one that does not apply to this
        strategy is NaN, so the DataFrames have the same columns whatever is swept.
        """
        row: dict[str, str | float] = {
            "strategy": self.strategy,
            "gamma": math.nan,
            "half_spread": math.nan,
            "k": self.k,
            "sigma": self.sigma,
            "informed_fraction": self.informed_fraction,
        }
        row[KNOB[self.strategy]] = self.knob_value
        return row


def cells(config: SweepConfig) -> list[Cell]:
    """Every parameter combination to run, strategy by strategy."""
    out = []
    for strategy, knob_values in config.knobs.items():
        if strategy not in KNOB:
            raise ValueError(f"unknown strategy {strategy!r}, expected one of {list(KNOB)}")
        grid = itertools.product(config.ks, config.sigmas, config.informed_fractions, knob_values)
        for k, sigma, informed_fraction, knob_value in grid:
            out.append(Cell(strategy, knob_value, k, sigma, informed_fraction))
    return out


def run_sweep(config: SweepConfig) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Run every cell. Returns (one row per simulated path, one summary row per cell)."""
    path_rows = []
    summary_rows = []
    for cell in cells(config):
        market = replace(
            config.base_market, k=cell.k, sigma=cell.sigma, informed_fraction=cell.informed_fraction
        )
        strategy = make_strategy(cell.strategy, market, cell.knob_value)
        paths = simulate_paths(strategy, market, config.n_paths, config.seed)
        for i, path in enumerate(paths):
            path_rows.append(
                {**cell.as_row(), "path": i, "seed": config.seed + i, **path_metrics(path)}
            )
        summary_rows.append({**cell.as_row(), **summarize_paths(paths, config.markout_horizon)})
    return pd.DataFrame(path_rows), pd.DataFrame(summary_rows)

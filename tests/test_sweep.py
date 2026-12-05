"""Tests for the sweep harness, run against the symmetric baseline (A-S is covered in
test_avellaneda_stoikov.py once M3 exists)."""

import math

import pandas as pd
import pytest

from mm_sim.market import MarketParams
from mm_sim.metrics import summarize_paths
from mm_sim.simulator import simulate_paths
from mm_sim.strategies.avellaneda_stoikov import AvellanedaStoikovStrategy
from mm_sim.strategies.symmetric import SymmetricStrategy
from mm_sim.sweep import Cell, SweepConfig, cells, make_strategy, run_sweep

SHORT_MARKET = MarketParams(n_steps=50)  # keeps the tests fast


def test_cells_cross_the_market_axes_with_each_strategys_knob():
    config = SweepConfig(
        knobs={"symmetric": (0.5, 1.0), "avellaneda-stoikov": (0.1,)},
        ks=(1.0, 1.5),
        informed_fractions=(0.0, 0.3),
    )
    grid = cells(config)
    # (2 + 1 knob values) x 2 values of k x 1 sigma x 2 informed fractions = 12 cells.
    assert len(grid) == 12
    assert sum(cell.strategy == "symmetric" for cell in grid) == 8
    assert Cell("avellaneda-stoikov", 0.1, k=1.5, sigma=2.0, informed_fraction=0.3) in grid


def test_cell_rows_always_carry_both_knob_columns():
    symmetric = Cell("symmetric", 0.7, k=1.5, sigma=2.0, informed_fraction=0.0).as_row()
    assert symmetric["half_spread"] == 0.7
    assert math.isnan(symmetric["gamma"])
    a_s = Cell("avellaneda-stoikov", 0.1, k=1.5, sigma=2.0, informed_fraction=0.0).as_row()
    assert a_s["gamma"] == 0.1
    assert math.isnan(a_s["half_spread"])


def test_unknown_strategies_are_rejected():
    with pytest.raises(ValueError):
        cells(SweepConfig(knobs={"martingale": (1.0,)}))
    with pytest.raises(ValueError):
        make_strategy("martingale", MarketParams(), 1.0)


def test_make_strategy_hands_a_s_the_markets_true_parameters():
    market = MarketParams(k=2.0, sigma=3.0, T=2.0)
    assert make_strategy("avellaneda-stoikov", market, 0.2) == AvellanedaStoikovStrategy(
        gamma=0.2, k=2.0, sigma=3.0, T=2.0
    )
    assert make_strategy("symmetric", market, 0.8) == SymmetricStrategy(half_spread=0.8)


def test_run_sweep_returns_one_row_per_path_and_one_per_cell():
    config = SweepConfig(
        knobs={"symmetric": (0.5, 1.0)},
        informed_fractions=(0.0, 0.5),
        n_paths=5,
        base_market=SHORT_MARKET,
    )
    paths, summary = run_sweep(config)
    assert len(summary) == 4
    assert len(paths) == 4 * 5
    assert {"terminal_pnl", "terminal_inventory", "path", "seed"} <= set(paths.columns)
    assert {"pnl_mean", "pnl_std", "sharpe_like", "markout_mean"} <= set(summary.columns)
    # Every cell uses the same seeds: common random numbers across the grid.
    for _, cell_paths in paths.groupby(["half_spread", "informed_fraction"]):
        assert list(cell_paths["seed"]) == [0, 1, 2, 3, 4]


def test_run_sweep_is_reproducible():
    config = SweepConfig(
        knobs={"symmetric": (0.7,)}, informed_fractions=(0.2,), n_paths=4, base_market=SHORT_MARKET
    )
    first_paths, first_summary = run_sweep(config)
    second_paths, second_summary = run_sweep(config)
    pd.testing.assert_frame_equal(first_paths, second_paths)
    pd.testing.assert_frame_equal(first_summary, second_summary)


def test_summary_row_matches_a_direct_simulation_of_that_cell():
    # The sweep must build exactly the market and strategy that the cell describes.
    config = SweepConfig(
        knobs={"symmetric": (0.8,)},
        ks=(2.0,),
        sigmas=(1.0,),
        informed_fractions=(0.3,),
        n_paths=10,
        seed=5,
        base_market=SHORT_MARKET,
    )
    _, summary = run_sweep(config)
    market = MarketParams(n_steps=50, k=2.0, sigma=1.0, informed_fraction=0.3)
    paths = simulate_paths(SymmetricStrategy(half_spread=0.8), market, n_paths=10, seed=5)
    expected = summarize_paths(paths, markout_horizon=5)
    row = summary.iloc[0]
    for key, value in expected.items():
        assert row[key] == pytest.approx(value, nan_ok=True), key


def test_informed_fraction_axis_reaches_the_market():
    config = SweepConfig(knobs={"symmetric": (0.7,)}, informed_fractions=(0.0, 0.5), n_paths=20)
    _, summary = run_sweep(config)
    noise_only, half_informed = summary["markout_mean"]
    assert half_informed < noise_only - 0.1

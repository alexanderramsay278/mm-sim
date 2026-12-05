"""Tests for the simulation loop: hand-computed paths, consistency, reproducibility, statistics."""

import numpy as np
import pytest

from mm_sim.market import MarketParams, fill_probability
from mm_sim.simulator import simulate_path, simulate_paths
from mm_sim.strategies.symmetric import SymmetricStrategy
from mm_sim.types import Side

# A deterministic market for hand-computed tests: A is so large that any quote within a few
# price units of the mid fills with certainty, and sigma = 0 keeps the mid fixed unless an
# informed trade moves it. Four steps of length 0.25.
CERTAIN_FILLS = MarketParams(A=1e6, sigma=0.0, T=1.0, n_steps=4)


def test_both_sides_fill_every_step_earns_the_full_spread_each_step():
    path = simulate_path(SymmetricStrategy(half_spread=0.5), CERTAIN_FILLS, seed=0)
    # Every step: buy at 99.5 and sell at 100.5, so inventory stays flat and cash grows by 1.
    assert len(path.fills) == 8
    np.testing.assert_array_equal(path.inventory, [0, 0, 0, 0, 0])
    np.testing.assert_allclose(path.cash, [0.0, 1.0, 2.0, 3.0, 4.0])
    np.testing.assert_allclose(path.mid, [100.0] * 5)
    np.testing.assert_allclose(path.pnl, [0.0, 1.0, 2.0, 3.0, 4.0])


def test_informed_sellers_push_the_mid_down_after_each_fill(bid_only_strategy):
    params = MarketParams(
        A=1e6, sigma=0.0, T=1.0, n_steps=4, informed_fraction=1.0, informed_impact=0.25
    )
    path = simulate_path(bid_only_strategy, params, seed=0)
    # Every step an informed seller hits our bid (0.5 below the mid) and the mid drops 0.25.
    assert all(f.side is Side.BID and f.informed for f in path.fills)
    np.testing.assert_allclose(path.mid, [100.0, 99.75, 99.5, 99.25, 99.0])
    np.testing.assert_array_equal(path.inventory, [0, 1, 2, 3, 4])
    # Bought at 99.5, 99.25, 99.0, 98.75.
    np.testing.assert_allclose(path.cash, [0.0, -99.5, -198.75, -297.75, -396.5])
    # Final PnL: -396.5 + 4 * 99.0 = -0.5. The 2.0 of spread earned was outweighed by
    # inventory losses: adverse selection in its simplest form.
    np.testing.assert_allclose(path.pnl, [0.0, 0.25, 0.25, 0.0, -0.5])


def test_path_shapes_and_starting_values():
    params = MarketParams(n_steps=50)
    path = simulate_path(SymmetricStrategy(half_spread=0.7), params, seed=1)
    assert path.n_steps == 50
    assert len(path.mid) == len(path.inventory) == len(path.cash) == 51
    assert len(path.bid) == len(path.ask) == 50
    assert (path.mid[0], path.inventory[0], path.cash[0]) == (100.0, 0, 0.0)


def test_recorded_paths_agree_with_the_fills():
    path = simulate_path(SymmetricStrategy(half_spread=0.7), MarketParams(), seed=2)
    assert len(path.fills) > 50  # a real test needs plenty of fills on both sides
    for fill in path.fills:
        quoted = path.bid[fill.step] if fill.side is Side.BID else path.ask[fill.step]
        assert fill.price == quoted  # we always trade at our own quote
        assert fill.mid == path.mid[fill.step]
    # Rebuild the terminal inventory and cash from the fills alone.
    assert path.inventory[-1] == sum(f.side.sign for f in path.fills)
    assert path.cash[-1] == pytest.approx(-sum(f.side.sign * f.price for f in path.fills))


def test_same_seed_reproduces_the_path_and_a_new_seed_changes_it():
    strategy = SymmetricStrategy(half_spread=0.7)
    params = MarketParams(informed_fraction=0.3)
    a = simulate_path(strategy, params, seed=7)
    b = simulate_path(strategy, params, seed=7)
    c = simulate_path(strategy, params, seed=8)
    np.testing.assert_array_equal(a.mid, b.mid)
    np.testing.assert_array_equal(a.cash, b.cash)
    assert a.fills == b.fills
    assert not np.array_equal(a.mid, c.mid)


def test_common_random_numbers_give_strategies_the_same_mid_path():
    # With informed flow off the mid does not react to fills, so any two strategies run with
    # the same seed see exactly the same prices.
    tight = simulate_path(SymmetricStrategy(half_spread=0.3), MarketParams(), seed=3)
    wide = simulate_path(SymmetricStrategy(half_spread=1.5), MarketParams(), seed=3)
    np.testing.assert_array_equal(tight.mid, wide.mid)
    assert len(tight.fills) > len(wide.fills)


def test_informed_impact_is_irrelevant_when_informed_flow_is_off():
    strategy = SymmetricStrategy(half_spread=0.7)
    small = simulate_path(strategy, MarketParams(informed_impact=0.1), seed=4)
    large = simulate_path(strategy, MarketParams(informed_impact=5.0), seed=4)
    np.testing.assert_array_equal(small.mid, large.mid)
    assert small.fills == large.fills
    assert not any(f.informed for f in small.fills)


def test_simulate_paths_uses_consecutive_seeds():
    strategy = SymmetricStrategy(half_spread=0.7)
    params = MarketParams(n_steps=20)
    paths = simulate_paths(strategy, params, n_paths=3, seed=10)
    for i, path in enumerate(paths):
        np.testing.assert_array_equal(path.mid, simulate_path(strategy, params, 10 + i).mid)


def test_empirical_fill_rate_matches_the_intensity_model():
    # 100 paths x 200 steps = 20,000 chances per side. Expected rate 0.7 * exp(-0.75) = 0.3307,
    # standard error about 0.0033, so a tolerance of 0.015 is roughly 4.5 standard errors.
    params = MarketParams()
    paths = simulate_paths(SymmetricStrategy(half_spread=0.5), params, n_paths=100, seed=0)
    chances = 100 * params.n_steps
    expected = fill_probability(0.5, params.A, params.k, params.dt)
    for side in Side:
        n_fills = sum(f.side is side for path in paths for f in path.fills)
        assert n_fills / chances == pytest.approx(expected, abs=0.015)


def test_mid_increments_have_the_brownian_mean_and_volatility():
    # Without informed flow, each mid increment is sigma * sqrt(dt) * Z = 0.1414 * Z.
    params = MarketParams()
    paths = simulate_paths(SymmetricStrategy(half_spread=0.7), params, n_paths=100, seed=0)
    increments = np.concatenate([np.diff(path.mid) for path in paths])
    step_vol = params.sigma * np.sqrt(params.dt)
    assert increments.mean() == pytest.approx(0.0, abs=0.005)  # standard error about 0.001
    assert increments.std() == pytest.approx(step_vol, abs=0.005)  # standard error about 0.0007


def test_share_of_informed_fills_matches_the_informed_fraction():
    params = MarketParams(informed_fraction=0.3)
    paths = simulate_paths(SymmetricStrategy(half_spread=0.7), params, n_paths=50, seed=0)
    flags = [f.informed for path in paths for f in path.fills]
    assert len(flags) > 3000
    assert np.mean(flags) == pytest.approx(0.3, abs=0.03)

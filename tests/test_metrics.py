"""Hand-computed tests for the path metrics, on small paths built by hand."""

import math

import numpy as np
import pytest

from mm_sim.market import MarketParams
from mm_sim.metrics import (
    inventory_pnl,
    markouts,
    path_metrics,
    spread_capture,
    summarize_paths,
)
from mm_sim.simulator import PathResult, simulate_path, simulate_paths
from mm_sim.strategies.symmetric import SymmetricStrategy
from mm_sim.types import Fill, Side


def _round_trip_path() -> PathResult:
    """Three steps, built by hand.

    Step 0: mid 100, our bid at 99.5 is hit (we buy). Mid then moves to 101.
    Step 1: mid 101, our ask at 101.5 is lifted (we sell). Mid then moves to 99.
    Step 2: no fills. Mid then moves to 100.
    Cash: -99.5 after step 0, then -99.5 + 101.5 = 2.0. Final inventory 0, so PnL 2.0.
    """
    return PathResult(
        mid=np.array([100.0, 101.0, 99.0, 100.0]),
        inventory=np.array([0, 1, 0, 0]),
        cash=np.array([0.0, -99.5, 2.0, 2.0]),
        bid=np.array([99.5, 100.5, 98.5]),
        ask=np.array([100.5, 101.5, 99.5]),
        fills=(
            Fill(step=0, side=Side.BID, price=99.5, mid=100.0, informed=False),
            Fill(step=1, side=Side.ASK, price=101.5, mid=101.0, informed=False),
        ),
    )


def _flat_path() -> PathResult:
    """Three steps with no fills at all: PnL stays zero whatever the mid does."""
    return PathResult(
        mid=np.array([100.0, 100.5, 100.0, 100.0]),
        inventory=np.zeros(4, dtype=np.int64),
        cash=np.zeros(4),
        bid=np.array([99.0, 99.5, 99.0]),
        ask=np.array([101.0, 101.5, 101.0]),
        fills=(),
    )


def test_spread_capture_is_the_half_spread_earned_on_each_fill():
    # Bought 0.5 below the mid, sold 0.5 above it: 0.5 + 0.5.
    assert spread_capture(_round_trip_path()) == pytest.approx(1.0)


def test_inventory_pnl_hand_computed():
    # Inventory held over each step [1, 0, 0] times mid moves [+1, -2, +1] = 1.
    assert inventory_pnl(_round_trip_path()) == pytest.approx(1.0)


def test_markouts_hand_computed():
    path = _round_trip_path()
    # Horizon 1. Bought at mid 100, next mid 101: +1. Sold at mid 101, next mid 99: +2.
    np.testing.assert_allclose(markouts(path, horizon=1), [1.0, 2.0])
    # Horizon 2. Bought at 100, mid two steps later 99: -1. Sold at 101, later 100: +1.
    np.testing.assert_allclose(markouts(path, horizon=2), [-1.0, 1.0])
    # Horizon 3: only the step-0 fill has three steps left before the session ends.
    np.testing.assert_allclose(markouts(path, horizon=3), [0.0])


def test_markout_horizon_must_be_positive():
    with pytest.raises(ValueError):
        markouts(_round_trip_path(), horizon=0)


def test_path_metrics_hand_computed():
    assert path_metrics(_round_trip_path()) == pytest.approx(
        {
            "terminal_pnl": 2.0,
            "spread_capture": 1.0,
            "inventory_pnl": 1.0,
            "terminal_inventory": 0,
            "mean_abs_inventory": 1 / 3,  # |q| over the three steps: 1, 0, 0
            "max_abs_inventory": 1,
            "n_bid_fills": 1,
            "n_ask_fills": 1,
        }
    )


def test_summarize_paths_hand_computed():
    # Terminal PnLs 2 and 0: mean 1, sample std sqrt(((2-1)^2 + (0-1)^2) / 1) = sqrt(2).
    summary = summarize_paths([_round_trip_path(), _flat_path()], markout_horizon=1)
    assert summary["n_paths"] == 2
    assert summary["pnl_mean"] == pytest.approx(1.0)
    assert summary["pnl_std"] == pytest.approx(math.sqrt(2))
    assert summary["sharpe_like"] == pytest.approx(1 / math.sqrt(2))
    assert summary["spread_capture_mean"] == pytest.approx(0.5)
    assert summary["inventory_pnl_mean"] == pytest.approx(0.5)
    assert summary["terminal_inventory_mean"] == 0.0
    assert summary["mean_abs_inventory"] == pytest.approx(1 / 6)
    assert summary["max_abs_inventory_mean"] == pytest.approx(0.5)
    assert summary["fills_per_path"] == pytest.approx(1.0)
    # Pooled over fills: [1, 2] from the first path, none from the second.
    assert summary["markout_mean"] == pytest.approx(1.5)
    assert summary["n_markouts"] == 2


def test_summary_of_paths_without_fills_reports_nan_rather_than_dividing_by_zero():
    summary = summarize_paths([_flat_path(), _flat_path()], markout_horizon=1)
    assert summary["pnl_std"] == 0.0
    assert math.isnan(summary["sharpe_like"])
    assert math.isnan(summary["markout_mean"])


def test_summary_needs_at_least_two_paths():
    with pytest.raises(ValueError):
        summarize_paths([_round_trip_path()], markout_horizon=1)


def test_pnl_splits_exactly_into_spread_capture_and_inventory_pnl():
    # The split is an identity, so it must hold on every simulated path, informed flow or not.
    params = MarketParams(informed_fraction=0.4)
    for path in simulate_paths(SymmetricStrategy(half_spread=0.6), params, n_paths=20, seed=0):
        assert spread_capture(path) + inventory_pnl(path) == pytest.approx(path.pnl[-1], abs=1e-9)


def test_markouts_and_split_on_the_deterministic_informed_path(bid_only_strategy):
    # Same deterministic market as in test_simulator: four certain bid fills, each by an
    # informed seller who knocks the mid down 0.25.
    params = MarketParams(
        A=1e6, sigma=0.0, T=1.0, n_steps=4, informed_fraction=1.0, informed_impact=0.25
    )
    path = simulate_path(bid_only_strategy, params, seed=0)
    np.testing.assert_allclose(markouts(path, horizon=1), [-0.25] * 4)
    np.testing.assert_allclose(markouts(path, horizon=2), [-0.5] * 3)
    assert spread_capture(path) == pytest.approx(2.0)  # four fills, 0.5 each
    # Inventory 1, 2, 3, 4 held through moves of -0.25: -0.25 * (1 + 2 + 3 + 4) = -2.5.
    assert inventory_pnl(path) == pytest.approx(-2.5)

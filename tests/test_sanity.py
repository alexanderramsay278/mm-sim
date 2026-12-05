"""Statistical sanity checks: the simulator against expectations worked out from the model.

All tests use the symmetric baseline, whose quotes always sit exactly h from the mid. Each
side then fills with the same probability p = A * dt * exp(-k * h) every step, which
makes the expectations below exact:

- Spread capture: 2 sides x n steps x probability p x edge h, so E = 2 n p h.
- Inventory PnL without informed flow: each step's inventory is fixed before that step's
  price shock, and the shock has mean zero, so E = 0. Hence E[PnL] = 2 n p h.
- Terminal inventory: a sum of n independent steps of +1 (prob p), -1 (prob p), else 0,
  so mean 0 and variance 2 n p (1 - p).
- With informed flow (fraction phi, impact I): a fill's own informed trade moves the mid
  I against us with probability phi, but if the other side also filled in the same step
  (probability p) its informed trade moves the mid our way. So E[markout] =
  -phi * I * (1 - p) at any horizon, and E[inventory PnL] = -2 n p phi I (1 - p).

The seeds are fixed and the tolerances are about five standard errors, so these tests
are deterministic and a failure means a real bug, not bad luck.
"""

import math

import numpy as np
import pytest

from mm_sim.market import MarketParams
from mm_sim.metrics import summarize_paths
from mm_sim.simulator import simulate_paths
from mm_sim.strategies.symmetric import SymmetricStrategy

HALF_SPREAD = 0.75
N_PATHS = 400
HORIZON = 5
PARAMS = MarketParams()  # the paper's market: A = 140, k = 1.5, dt = 0.005, n = 200
P_FILL = PARAMS.A * PARAMS.dt * math.exp(-PARAMS.k * HALF_SPREAD)  # 0.2273 per side per step
N = PARAMS.n_steps


def _summary(informed_fraction: float, informed_impact: float = 0.5) -> dict[str, float]:
    params = MarketParams(informed_fraction=informed_fraction, informed_impact=informed_impact)
    paths = simulate_paths(SymmetricStrategy(HALF_SPREAD), params, n_paths=N_PATHS, seed=0)
    return summarize_paths(paths, markout_horizon=HORIZON)


@pytest.fixture(scope="module")
def noise_only() -> dict[str, float]:
    return _summary(informed_fraction=0.0)


@pytest.fixture(scope="module")
def half_informed() -> dict[str, float]:
    return _summary(informed_fraction=0.5, informed_impact=0.5)


def test_noise_only_inventory_is_a_driftless_random_walk(noise_only):
    expected_std = math.sqrt(2 * N * P_FILL * (1 - P_FILL))  # 8.38
    assert noise_only["terminal_inventory_mean"] == pytest.approx(0.0, abs=2.0)  # s.e. 0.40
    assert noise_only["terminal_inventory_std"] == pytest.approx(expected_std, abs=1.5)  # 0.30


def test_noise_only_pnl_is_positive_and_comes_from_spread_capture(noise_only):
    expected = 2 * N * P_FILL * HALF_SPREAD  # 68.2
    assert noise_only["spread_capture_mean"] == pytest.approx(expected, abs=1.5)  # s.e. 0.33
    assert noise_only["inventory_pnl_mean"] == pytest.approx(0.0, abs=3.0)  # s.e. 0.55
    assert noise_only["pnl_mean"] == pytest.approx(expected, abs=3.5)  # s.e. 0.65
    assert noise_only["pnl_mean"] > 0


def test_noise_only_markouts_are_zero_on_average(noise_only):
    assert noise_only["markout_mean"] == pytest.approx(0.0, abs=0.01)  # s.e. 0.0014


def test_informed_flow_turns_markouts_negative(half_informed):
    expected = -0.5 * 0.5 * (1 - P_FILL)  # -0.193
    assert half_informed["markout_mean"] < -0.1
    assert half_informed["markout_mean"] == pytest.approx(expected, abs=0.015)  # s.e. 0.003


def test_informed_flow_lowers_pnl_by_the_adverse_selection_cost(noise_only, half_informed):
    expected_cost = 2 * N * P_FILL * 0.5 * 0.5 * (1 - P_FILL)  # 17.6
    # Same seeds, same fills (the fill rate does not depend on informed flow), so the
    # spread earned is identical and the whole difference is adverse selection.
    assert half_informed["spread_capture_mean"] == pytest.approx(
        noise_only["spread_capture_mean"], abs=1e-9
    )
    assert half_informed["inventory_pnl_mean"] == pytest.approx(-expected_cost, abs=5.0)  # 1.04
    drop = noise_only["pnl_mean"] - half_informed["pnl_mean"]
    assert drop == pytest.approx(expected_cost, abs=4.5)  # paired across seeds, s.e. 0.85


def test_markouts_get_more_negative_as_informed_flow_grows():
    fractions = [0.0, 0.25, 0.5, 0.75]
    means = []
    for fraction in fractions:
        params = MarketParams(informed_fraction=fraction)
        paths = simulate_paths(SymmetricStrategy(HALF_SPREAD), params, n_paths=100, seed=0)
        means.append(summarize_paths(paths, markout_horizon=HORIZON)["markout_mean"])
    assert np.all(np.diff(means) < 0)

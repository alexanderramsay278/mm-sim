"""Tests for the c1 + c2 * size cost model, on synthetic data with known c1 and c2."""

import math

import numpy as np
import pytest

from mm_sim.data.cost_model import effective_cost, fit_cost_model


def test_effective_cost_is_positive_for_paying_away_from_the_mid():
    assert effective_cost(100.03, 100.00, side=+1) == pytest.approx(0.03)  # bought above mid
    assert effective_cost(99.98, 100.00, side=-1) == pytest.approx(0.02)  # sold below mid
    assert effective_cost(99.99, 100.00, side=+1) == pytest.approx(-0.01)  # price improvement
    np.testing.assert_allclose(
        effective_cost(np.array([100.03, 99.98]), np.array([100.0, 100.0]), np.array([1, -1])),
        [0.03, 0.02],
    )


def test_exact_data_recovers_c1_and_c2():
    sizes = np.arange(1.0, 11.0)
    fit = fit_cost_model(sizes, 0.02 + 0.003 * sizes)
    assert fit.c1 == pytest.approx(0.02)
    assert fit.c2 == pytest.approx(0.003)
    assert fit.r_squared == pytest.approx(1.0)
    assert fit.n_obs == 10
    assert fit.predict(0.0) == pytest.approx(0.02)  # a tiny trade pays the half-spread
    assert fit.predict(50.0) == pytest.approx(0.02 + 0.003 * 50)


def test_noisy_data_recovers_c1_and_c2_within_sampling_error():
    # 2,000 trades of 1 to 100 units, cost = 0.05 + 0.001 * size + N(0, 0.01^2).
    # Standard errors: about 0.00045 for c1 and 0.000008 for c2.
    rng = np.random.default_rng(0)
    sizes = rng.integers(1, 101, size=2000).astype(float)
    costs = 0.05 + 0.001 * sizes + rng.normal(0.0, 0.01, size=2000)
    fit = fit_cost_model(sizes, costs)
    assert fit.c1 == pytest.approx(0.05, abs=0.0025)
    assert fit.c2 == pytest.approx(0.001, abs=0.00005)
    # Var(size) = (100^2 - 1) / 12 = 833.25, so size explains about
    # 0.000833 / (0.000833 + 0.0001) = 89% of the variance in costs.
    assert 0.85 < fit.r_squared < 0.93


def test_costs_that_do_not_vary_give_a_flat_line_and_no_r_squared():
    # 0.25 is exact in binary, so the mean cost is exactly 0.25 and nothing is left to explain.
    fit = fit_cost_model(np.array([1.0, 2.0, 3.0]), np.array([0.25, 0.25, 0.25]))
    assert fit.c1 == pytest.approx(0.25)
    assert fit.c2 == pytest.approx(0.0)
    assert math.isnan(fit.r_squared)  # nothing to explain


@pytest.mark.parametrize(
    ("sizes", "costs"),
    [
        (np.array([1.0, 2.0, 3.0]), np.array([0.1, 0.2])),  # different lengths
        (np.array([5.0, 5.0, 5.0]), np.array([0.1, 0.2, 0.3])),  # one size only: no slope
        (np.ones((2, 2)), np.ones((2, 2))),  # not one-dimensional
    ],
)
def test_unusable_inputs_are_rejected(sizes, costs):
    with pytest.raises(ValueError):
        fit_cost_model(sizes, costs)

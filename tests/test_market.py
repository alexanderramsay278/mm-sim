"""Tests for the market model: parameters, arrival intensity, fill probability, mid dynamics."""

import math

import pytest

from mm_sim.market import (
    MarketParams,
    arrival_intensity,
    fill_probability,
    informed_impact,
    next_mid,
)
from mm_sim.types import Side


def test_defaults_are_the_papers_simulation_parameters():
    params = MarketParams()
    assert (params.s0, params.sigma, params.A, params.k, params.T) == (100.0, 2.0, 140.0, 1.5, 1.0)
    assert params.dt == pytest.approx(0.005)
    assert params.informed_fraction == 0.0  # informed flow is off unless asked for


@pytest.mark.parametrize(
    "bad",
    [
        {"s0": 0.0},
        {"sigma": -1.0},
        {"A": 0.0},
        {"k": -1.5},
        {"T": 0.0},
        {"n_steps": 0},
        {"informed_fraction": 1.5},
        {"informed_fraction": -0.1},
        {"informed_impact": -0.5},
    ],
)
def test_invalid_params_are_rejected(bad):
    with pytest.raises(ValueError):
        MarketParams(**bad)


def test_arrival_intensity_hand_computed():
    assert arrival_intensity(0.0, A=140.0, k=1.5) == pytest.approx(140.0)
    # One "decay length" 1/k away from the mid, the rate has fallen by a factor of e.
    assert arrival_intensity(1 / 1.5, A=140.0, k=1.5) == pytest.approx(140.0 / math.e)


def test_arrival_intensity_falls_with_distance():
    rates = [arrival_intensity(d, A=140.0, k=1.5) for d in (-0.5, 0.0, 0.5, 1.0, 2.0)]
    assert rates == sorted(rates, reverse=True)


def test_fill_probability_hand_computed():
    # 140 * exp(-1.5 * 0.5) * 0.005 = 0.7 * exp(-0.75) = 0.7 * 0.4723666 = 0.3306566
    assert fill_probability(0.5, A=140.0, k=1.5, dt=0.005) == pytest.approx(0.3306566, abs=1e-7)


def test_fill_probability_is_capped_at_one_and_vanishes_far_away():
    assert fill_probability(-5.0, A=140.0, k=1.5, dt=0.005) == 1.0  # quote far through the mid
    assert fill_probability(50.0, A=140.0, k=1.5, dt=0.005) < 1e-30


def test_next_mid_hand_computed():
    # 100 + 2 * sqrt(0.01) * 1.5 = 100.3
    assert next_mid(100.0, sigma=2.0, dt=0.01, shock=1.5) == pytest.approx(100.3)
    assert next_mid(100.0, sigma=0.0, dt=0.01, shock=1.5) == 100.0


def test_informed_impact_moves_the_mid_against_us():
    # They sold to us (our bid filled): the price falls. They bought from us: it rises.
    assert informed_impact(Side.BID, 0.5) == -0.5
    assert informed_impact(Side.ASK, 0.5) == 0.5

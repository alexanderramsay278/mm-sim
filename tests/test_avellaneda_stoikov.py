"""Acceptance tests for M3, the Avellaneda-Stoikov strategy. Alex implements; these check.

How the markers work
--------------------
Every test that needs `reservation_price` or `optimal_spread` carries `@awaiting_m3`,
which is `pytest.mark.xfail(raises=NotImplementedError, strict=True)`:

- Now, while the two functions raise NotImplementedError, those tests are reported as
  XFAIL (expected failure), so the suite and CI stay green.
- If your implementation raises anything else, or returns a wrong answer, the test FAILS
  normally, because only NotImplementedError counts as the expected failure.
- Once your implementation passes a test, strict mode turns the unexpected pass into a
  failure reported as XPASS(strict). That is your cue to delete `@awaiting_m3` from it.

M3 is done when no `@awaiting_m3` is left in this file and the whole suite is green.

Spoiler warning: the pinned numeric test computes its expected values from the published
formulas, which sit at the very bottom of this file. Write your implementation from
memory first.
"""

import math
from itertools import pairwise

import pytest

from mm_sim.market import MarketParams
from mm_sim.metrics import summarize_paths
from mm_sim.simulator import simulate_paths
from mm_sim.strategies.avellaneda_stoikov import (
    AvellanedaStoikovStrategy,
    optimal_spread,
    reservation_price,
)
from mm_sim.strategies.base import Strategy
from mm_sim.strategies.symmetric import SymmetricStrategy
from mm_sim.sweep import SweepConfig, run_sweep
from mm_sim.types import State

awaiting_m3 = pytest.mark.xfail(
    raises=NotImplementedError,
    strict=True,
    reason="M3 pending (Alex). XPASS(strict) means your code passes: delete @awaiting_m3 here",
)

# A spread of (gamma, sigma, t_remaining) cases, all with sigma > 0 and t_remaining > 0.
RISK_CASES = [(0.1, 2.0, 1.0), (0.5, 1.0, 0.3), (0.01, 3.0, 0.05)]


# --- Tests that run now: they do not call the unimplemented functions ------------------


def test_conforms_to_the_strategy_protocol():
    assert isinstance(AvellanedaStoikovStrategy(gamma=0.1, k=1.5, sigma=2.0, T=1.0), Strategy)


@pytest.mark.parametrize("name", ["gamma", "k", "sigma", "T"])
@pytest.mark.parametrize("bad_value", [0.0, -1.0, math.nan])
def test_rejects_non_positive_parameters(name, bad_value):
    params = {"gamma": 0.1, "k": 1.5, "sigma": 2.0, "T": 1.0, name: bad_value}
    with pytest.raises(ValueError):
        AvellanedaStoikovStrategy(**params)


def test_refuses_to_quote_after_the_session_ends():
    strategy = AvellanedaStoikovStrategy(gamma=0.1, k=1.5, sigma=2.0, T=1.0)
    with pytest.raises(ValueError):
        strategy.quote(State(t=1.5, mid=100.0, inventory=0))


# --- Reservation price -------------------------------------------------------------------


@awaiting_m3
def test_reservation_price_equals_mid_when_flat():
    for mid in (50.0, 100.0):
        for gamma, sigma, t_remaining in RISK_CASES:
            r = reservation_price(mid, 0, gamma, sigma, t_remaining)
            assert r == pytest.approx(mid), (mid, gamma, sigma, t_remaining)


@awaiting_m3
def test_long_inventory_shades_below_mid_and_short_inventory_above():
    for gamma, sigma, t_remaining in RISK_CASES:
        for q in (1, 5):
            assert reservation_price(100.0, q, gamma, sigma, t_remaining) < 100.0
            assert reservation_price(100.0, -q, gamma, sigma, t_remaining) > 100.0


@awaiting_m3
def test_reservation_price_shift_is_antisymmetric_in_inventory():
    for gamma, sigma, t_remaining in RISK_CASES:
        long_shift = reservation_price(100.0, 4, gamma, sigma, t_remaining) - 100.0
        short_shift = reservation_price(100.0, -4, gamma, sigma, t_remaining) - 100.0
        assert long_shift == pytest.approx(-short_shift)


@awaiting_m3
def test_reservation_price_equals_mid_when_no_time_is_left():
    for q in (-7, 3, 20):
        assert reservation_price(100.0, q, 0.1, 2.0, 0.0) == pytest.approx(100.0)


@awaiting_m3
def test_reservation_price_shift_grows_with_inventory_and_risk():
    def shift(q=3, gamma=0.1, sigma=2.0, t_remaining=0.5):
        return abs(reservation_price(100.0, q, gamma, sigma, t_remaining) - 100.0)

    assert shift(q=1) < shift(q=3) < shift(q=10)
    assert shift(gamma=0.05) < shift(gamma=0.1) < shift(gamma=0.5)
    assert shift(sigma=1.0) < shift(sigma=2.0) < shift(sigma=3.0)
    assert shift(t_remaining=0.1) < shift(t_remaining=0.5) < shift(t_remaining=1.0)


@awaiting_m3
def test_reservation_price_depends_on_sigma_and_time_only_through_remaining_variance():
    # sigma**2 * t_remaining is 1.0 in both cases.
    a = reservation_price(100.0, 3, 0.1, 2.0, 0.25)
    b = reservation_price(100.0, 3, 0.1, 1.0, 1.0)
    assert a == pytest.approx(b)


# --- Optimal spread ----------------------------------------------------------------------


@awaiting_m3
def test_spread_is_positive():
    for gamma in (0.001, 0.1, 1.0, 5.0):
        for sigma in (0.5, 2.0):
            for k in (0.3, 1.5, 10.0):
                for t_remaining in (0.0, 0.5, 1.0):
                    assert optimal_spread(gamma, sigma, k, t_remaining) > 0


@awaiting_m3
def test_spread_increases_with_remaining_variance():
    # gamma and k fixed: more volatility or more time left means more risk still to carry.
    def spread(sigma=2.0, t_remaining=0.5):
        return optimal_spread(0.1, sigma, 1.5, t_remaining)

    assert spread(sigma=1.0) < spread(sigma=2.0) < spread(sigma=3.0)
    assert spread(t_remaining=0.0) < spread(t_remaining=0.5) < spread(t_remaining=1.0)
    # Only sigma**2 * t_remaining matters: it is 1.0 in both of these.
    assert spread(sigma=2.0, t_remaining=0.25) == pytest.approx(spread(sigma=1.0, t_remaining=1.0))


@awaiting_m3
def test_spread_decreases_in_k():
    spreads = [optimal_spread(0.1, 2.0, k, 0.5) for k in (0.5, 1.0, 1.5, 3.0, 10.0)]
    assert all(wider > tighter for wider, tighter in pairwise(spreads))


@awaiting_m3
def test_spread_tends_to_the_risk_neutral_value_as_risk_aversion_vanishes():
    for k in (0.5, 1.5, 4.0):
        assert optimal_spread(1e-8, 2.0, k, 0.5) == pytest.approx(2 / k, rel=1e-5)


# --- The strategy ------------------------------------------------------------------------


@awaiting_m3
def test_quotes_straddle_the_reservation_price_symmetrically():
    gamma, k, sigma, T = 0.1, 1.5, 2.0, 1.0
    strategy = AvellanedaStoikovStrategy(gamma=gamma, k=k, sigma=sigma, T=T)
    for t, mid, q in [(0.0, 100.0, 0), (0.5, 101.0, 4), (0.9, 99.0, -6)]:
        quote = strategy.quote(State(t=t, mid=mid, inventory=q))
        r = reservation_price(mid, q, gamma, sigma, T - t)
        assert (quote.bid + quote.ask) / 2 == pytest.approx(r)
        assert quote.ask - quote.bid == pytest.approx(optimal_spread(gamma, sigma, k, T - t))


@awaiting_m3
def test_pinned_textbook_case():
    # The paper's simulation parameters (sigma = 2, gamma = 0.1, k = 1.5), halfway through
    # the session, long 3 units. The expected values come from the published formulas
    # (spoiler: bottom of this file): reservation price 99.4, spread 1.490770.
    mid, q, gamma, sigma, k, t_remaining = 100.0, 3, 0.1, 2.0, 1.5, 0.5
    expected_r = _paper_reservation_price(mid, q, gamma, sigma, t_remaining)
    expected_spread = _paper_optimal_spread(gamma, sigma, k, t_remaining)
    assert reservation_price(mid, q, gamma, sigma, t_remaining) == pytest.approx(expected_r)
    assert optimal_spread(gamma, sigma, k, t_remaining) == pytest.approx(expected_spread)


@awaiting_m3
def test_inventory_aware_quoting_cuts_inventory_risk_versus_the_symmetric_baseline():
    # The paper's headline result (Section 4): leaning quotes against inventory keeps it
    # near zero, so terminal inventory and PnL are far less dispersed than for a strategy
    # with a similar spread centred on the mid. Same seeds for both: common random numbers.
    params = MarketParams()
    a_s = AvellanedaStoikovStrategy(gamma=0.1, k=params.k, sigma=params.sigma, T=params.T)
    baseline = SymmetricStrategy(half_spread=0.75)  # close to A-S's average half-spread here
    as_stats = summarize_paths(simulate_paths(a_s, params, 200, seed=0), markout_horizon=5)
    sym_stats = summarize_paths(simulate_paths(baseline, params, 200, seed=0), markout_horizon=5)
    assert as_stats["terminal_inventory_std"] < 0.5 * sym_stats["terminal_inventory_std"]
    assert as_stats["pnl_std"] < sym_stats["pnl_std"]
    assert as_stats["pnl_mean"] > 0


@awaiting_m3
def test_sweep_harness_runs_the_a_s_strategy():
    # The M4 harness with A-S plugged in: higher risk aversion leans harder against
    # inventory, so less inventory is carried through the session.
    config = SweepConfig(knobs={"avellaneda-stoikov": (0.01, 0.5)}, n_paths=20)
    _, summary = run_sweep(config)
    assert list(summary["gamma"]) == [0.01, 0.5]
    low_gamma, high_gamma = summary["mean_abs_inventory"]
    assert high_gamma < low_gamma


# -----------------------------------------------------------------------------------------
# SPOILER: the published formulas, used only as the oracle for test_pinned_textbook_case.
# They are the approximate closed-form quotes of Avellaneda and Stoikov (2008), Section 3,
# which the paper's own simulations use. Do not read below this line until your own
# implementation is written.
# -----------------------------------------------------------------------------------------


def _paper_reservation_price(mid, inventory, gamma, sigma, t_remaining):
    return mid - inventory * gamma * sigma**2 * t_remaining


def _paper_optimal_spread(gamma, sigma, k, t_remaining):
    return gamma * sigma**2 * t_remaining + (2 / gamma) * math.log(1 + gamma / k)

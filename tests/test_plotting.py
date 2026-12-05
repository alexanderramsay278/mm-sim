"""Tests for the figures: row selection, figure structure, colours and saving."""

import numpy as np
import pytest
from matplotlib.colors import to_hex

from mm_sim.market import MarketParams
from mm_sim.plotting import (
    COLORS,
    plot_adverse_selection,
    plot_frontier,
    plot_inventory_histograms,
    plot_pnl_comparison,
    select_knobs,
    select_rows,
)
from mm_sim.sweep import SweepConfig, run_sweep

N_PATHS = 8


@pytest.fixture(scope="module")
def sweep_results():
    config = SweepConfig(
        knobs={"symmetric": (0.5, 0.7, 1.0)},
        informed_fractions=(0.0, 0.5),
        n_paths=N_PATHS,
        base_market=MarketParams(n_steps=50),
    )
    return run_sweep(config)


def test_select_rows_compares_floats_with_a_tolerance(sweep_results):
    _, summary = sweep_results
    assert len(select_rows(summary, half_spread=0.7, informed_fraction=0.5)) == 1
    assert len(select_rows(summary, strategy="symmetric")) == 6
    assert len(select_rows(summary, half_spread=0.7 + 1e-12)) == 2


def test_select_knobs_keeps_one_setting_per_strategy(sweep_results):
    paths, _ = sweep_results
    chosen = select_knobs(paths, {"symmetric": 0.7})
    assert set(chosen["half_spread"]) == {0.7}
    assert len(chosen) == 2 * N_PATHS  # two informed fractions


def test_frontier_draws_each_strategy_across_its_knob_in_its_own_colour(sweep_results):
    _, summary = sweep_results
    one_cell = select_rows(summary, informed_fraction=0.0)
    fig = plot_frontier(one_cell)
    pnl_risk_panel, inventory_risk_panel = fig.axes
    for panel in (pnl_risk_panel, inventory_risk_panel):
        (line,) = panel.lines  # one strategy in the data, so one curve
        assert to_hex(line.get_color()) == COLORS["symmetric"]
        expected = one_cell.sort_values("half_spread")["pnl_mean"]
        np.testing.assert_allclose(line.get_ydata(), expected)
    assert pnl_risk_panel.get_xlabel() == "Std of terminal PnL"


def test_adverse_selection_plots_against_the_informed_fraction(sweep_results):
    _, summary = sweep_results
    fig = plot_adverse_selection(select_knobs(summary, {"symmetric": 0.7}))
    markout_panel, pnl_panel = fig.axes
    strategy_line = markout_panel.lines[0]  # lines[1] is the zero reference line
    np.testing.assert_allclose(strategy_line.get_xdata(), [0.0, 0.5])


def test_distribution_plots_refuse_to_mix_knob_values(sweep_results):
    paths, _ = sweep_results
    three_half_spreads = select_rows(paths, informed_fraction=0.0)
    with pytest.raises(ValueError):
        plot_inventory_histograms(three_half_spreads)
    with pytest.raises(ValueError):
        plot_pnl_comparison(three_half_spreads)


def test_every_figure_saves_as_a_png(sweep_results, tmp_path):
    paths, summary = sweep_results
    one_cell_paths = select_knobs(select_rows(paths, informed_fraction=0.0), {"symmetric": 0.7})
    figures = {
        "frontier": plot_frontier(select_rows(summary, informed_fraction=0.0)),
        "inventory": plot_inventory_histograms(one_cell_paths),
        "pnl": plot_pnl_comparison(one_cell_paths),
        "adverse": plot_adverse_selection(select_knobs(summary, {"symmetric": 0.7})),
    }
    for name, fig in figures.items():
        out = tmp_path / f"{name}.png"
        fig.savefig(out)
        assert out.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"

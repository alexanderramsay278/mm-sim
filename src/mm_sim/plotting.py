"""Figures for sweep results.

Each plot function takes an already-filtered DataFrame and returns a matplotlib Figure;
the caller decides where to save it. Figures are built with matplotlib's object-oriented
Figure class rather than pyplot, so plotting never needs a GUI or global plotting state.

A strategy keeps the same colour in every figure: colour follows the strategy, not its
position in the data. The two colours are the first two slots of a colour-blind-safe
categorical palette, and every figure also names the strategies in a legend, so colour
is never the only cue.
"""

import numpy as np
import pandas as pd
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.ticker import MaxNLocator

from mm_sim.sweep import KNOB

COLORS = {"symmetric": "#257de0", "avellaneda-stoikov": "#f47230"}
LABELS = {"symmetric": "Symmetric baseline", "avellaneda-stoikov": "Avellaneda-Stoikov"}
KNOB_SYMBOLS = {"half_spread": "h", "gamma": "gamma"}
INK = "#191919"  # titles
SECONDARY_INK = "#666666"  # axis labels, ticks, annotations, legend text
GRID = "#e7e7e7"  # hairline gridlines, kept behind the data
AXIS = "#c2c2c2"  # axis lines and the zero line


def select_rows(df: pd.DataFrame, **conditions: float | str) -> pd.DataFrame:
    """Rows where each named column equals the given value (floats compared with a tolerance).

    Example: select_rows(summary, k=1.5, sigma=2.0, informed_fraction=0.0)
    """
    mask = np.ones(len(df), dtype=bool)
    for column, value in conditions.items():
        if isinstance(value, str):
            mask &= (df[column] == value).to_numpy()
        else:
            mask &= np.isclose(df[column], value)
    return df[mask]


def select_knobs(df: pd.DataFrame, knob_values: dict[str, float]) -> pd.DataFrame:
    """Keep each listed strategy's rows at its chosen knob value; drop everything else.

    Example: select_knobs(paths, {"symmetric": 0.7, "avellaneda-stoikov": 0.1})
    """
    mask = np.zeros(len(df), dtype=bool)
    for strategy, value in knob_values.items():
        mask |= (df["strategy"] == strategy).to_numpy() & np.isclose(df[KNOB[strategy]], value)
    return df[mask]


def plot_frontier(summary: pd.DataFrame) -> Figure:
    """Mean terminal PnL against two measures of risk, one curve per strategy.

    Each point is one value of the strategy's knob, and the two ends of each curve are
    labelled so the direction of the knob can be read. `summary` should hold one market
    cell (a single k, sigma and informed fraction).
    """
    fig = Figure(figsize=(10, 4.2), layout="constrained")
    axes = fig.subplots(1, 2, sharey=True)
    risk_measures = [
        ("pnl_std", "Std of terminal PnL", "Return against PnL risk"),
        (
            "mean_abs_inventory",
            "Mean |inventory| over the session",
            "Return against inventory risk",
        ),
    ]
    for ax, (column, xlabel, title) in zip(axes, risk_measures, strict=True):
        for strategy, knob in KNOB.items():
            rows = summary[summary["strategy"] == strategy].sort_values(knob)
            if rows.empty:
                continue
            ax.plot(
                rows[column],
                rows["pnl_mean"],
                color=COLORS[strategy],
                linewidth=1.5,
                marker="o",
                markersize=6,
                label=LABELS[strategy],
            )
            for _, row in rows.iloc[[0, -1]].iterrows():
                ax.annotate(
                    f"{KNOB_SYMBOLS[knob]}={row[knob]:g}",
                    (row[column], row["pnl_mean"]),
                    xytext=(6, 4),
                    textcoords="offset points",
                    fontsize=8,
                    color=SECONDARY_INK,
                )
        _style(ax, title, xlabel, "Mean terminal PnL" if ax is axes[0] else "")
    axes[0].legend(frameon=False, labelcolor=SECONDARY_INK)
    fig.suptitle(f"Risk/return frontier ({_market_label(summary)})", color=INK)
    return fig


def plot_inventory_histograms(paths: pd.DataFrame) -> Figure:
    """Distribution of terminal inventory, one outline per strategy.

    `paths` should hold one market cell and one knob value per strategy.
    """
    fig = Figure(figsize=(6.5, 4.2), layout="constrained")
    ax = fig.subplots()
    inventory = paths["terminal_inventory"]
    bins = np.arange(inventory.min() - 0.5, inventory.max() + 1.5)  # one bin per whole unit
    _step_histograms(ax, paths, "terminal_inventory", bins)
    _style(
        ax,
        f"Terminal inventory ({_market_label(paths)})",
        "Inventory at the end of the session (units)",
        "Number of paths",
    )
    return fig


def plot_pnl_comparison(paths: pd.DataFrame) -> Figure:
    """Distribution of terminal PnL, one outline per strategy, on shared bins.

    `paths` should hold one market cell and one knob value per strategy.
    """
    fig = Figure(figsize=(6.5, 4.2), layout="constrained")
    ax = fig.subplots()
    bins = np.histogram_bin_edges(paths["terminal_pnl"], bins=40)
    _step_histograms(ax, paths, "terminal_pnl", bins)
    _style(
        ax,
        f"Terminal PnL ({_market_label(paths)})",
        "PnL at the end of the session",
        "Number of paths",
    )
    return fig


def plot_adverse_selection(summary: pd.DataFrame) -> Figure:
    """Mean markout and mean PnL against the share of informed flow, one line per strategy.

    `summary` should hold one k and sigma, one knob value per strategy, and several
    informed fractions. Two panels rather than two y-axes on one panel, because the two
    measures have different scales.
    """
    fig = Figure(figsize=(10, 4.2), layout="constrained")
    axes = fig.subplots(1, 2)
    horizon = int(summary["markout_horizon"].iloc[0])
    panels = [
        ("markout_mean", f"Mean {horizon}-step markout (price units)", "Markouts"),
        ("pnl_mean", "Mean terminal PnL", "PnL"),
    ]
    for ax, (column, ylabel, title) in zip(axes, panels, strict=True):
        for strategy, knob in KNOB.items():
            rows = summary[summary["strategy"] == strategy].sort_values("informed_fraction")
            if rows.empty:
                continue
            value = _single_knob_value(rows, knob)
            ax.plot(
                rows["informed_fraction"],
                rows[column],
                color=COLORS[strategy],
                linewidth=1.5,
                marker="o",
                markersize=6,
                label=f"{LABELS[strategy]} ({KNOB_SYMBOLS[knob]}={value:g})",
            )
        ax.axhline(0.0, color=AXIS, linewidth=1.0)
        _style(ax, title, "Share of fills against informed traders", ylabel)
    axes[0].legend(frameon=False, labelcolor=SECONDARY_INK)
    fig.suptitle(f"Adverse selection ({_market_label(summary)})", color=INK)
    return fig


def _step_histograms(ax: Axes, paths: pd.DataFrame, column: str, bins: np.ndarray) -> None:
    """Outline histograms, so overlapping distributions stay readable without blending fills."""
    for strategy, knob in KNOB.items():
        rows = paths[paths["strategy"] == strategy]
        if rows.empty:
            continue
        value = _single_knob_value(rows, knob)
        ax.hist(
            rows[column],
            bins=bins,
            histtype="step",
            linewidth=1.5,
            color=COLORS[strategy],
            label=f"{LABELS[strategy]} ({KNOB_SYMBOLS[knob]}={value:g})",
        )
    ax.yaxis.set_major_locator(MaxNLocator(integer=True))  # the y-axis counts paths
    ax.legend(frameon=False, labelcolor=SECONDARY_INK)


def _single_knob_value(rows: pd.DataFrame, knob: str) -> float:
    """The one knob value in `rows`; refuses to label a figure that mixes several."""
    values = rows[knob].unique()
    if len(values) != 1:
        raise ValueError(f"expected one {knob} value, got {sorted(values)}: use select_knobs first")
    return float(values[0])


def _market_label(df: pd.DataFrame) -> str:
    """For example 'k 1.5, sigma 2, informed fraction 0', for the market columns with one value."""
    parts = []
    for column, name in [
        ("k", "k"),
        ("sigma", "sigma"),
        ("informed_fraction", "informed fraction"),
    ]:
        values = df[column].unique()
        if len(values) == 1:
            parts.append(f"{name} {values[0]:g}")
    return ", ".join(parts)


def _style(ax: Axes, title: str, xlabel: str, ylabel: str) -> None:
    """Recessive chrome: hairline grid behind the data, light axis lines, grey labels."""
    ax.set_title(title, color=INK, loc="left", fontsize=11)
    ax.set_xlabel(xlabel, color=SECONDARY_INK)
    ax.set_ylabel(ylabel, color=SECONDARY_INK)
    ax.tick_params(colors=SECONDARY_INK, labelsize=9)
    ax.grid(color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(AXIS)

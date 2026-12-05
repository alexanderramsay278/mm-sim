"""Make the standard figures from a sweep's CSV files.

    python scripts/make_plots.py --results results/example

Writes four PNGs into the results folder:
  frontier.png             mean PnL against PnL risk and inventory risk, across each knob
  inventory_histograms.png terminal inventory distribution per strategy
  pnl_comparison.png       terminal PnL distribution per strategy (symmetric vs A-S)
  adverse_selection.png    markout and PnL against the share of informed flow

Choose the market cell with --k, --sigma and --informed-fraction (default: the smallest
value of each in the sweep) and the strategy settings for the distributions with
--half-spread and --gamma (default: the middle swept value of each).
"""

import argparse
from pathlib import Path

import pandas as pd

from mm_sim.plotting import (
    plot_adverse_selection,
    plot_frontier,
    plot_inventory_histograms,
    plot_pnl_comparison,
    select_knobs,
    select_rows,
)
from mm_sim.sweep import KNOB


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--results", type=Path, default=Path("results/latest"))
    parser.add_argument("--k", type=float)
    parser.add_argument("--sigma", type=float)
    parser.add_argument("--informed-fraction", type=float)
    parser.add_argument("--half-spread", type=float, help="symmetric baseline setting to show")
    parser.add_argument("--gamma", type=float, help="Avellaneda-Stoikov setting to show")
    args = parser.parse_args(argv)

    paths = pd.read_csv(args.results / "paths.csv")
    summary = pd.read_csv(args.results / "summary.csv")

    market = {
        "k": args.k if args.k is not None else summary["k"].min(),
        "sigma": args.sigma if args.sigma is not None else summary["sigma"].min(),
    }
    informed = (
        args.informed_fraction
        if args.informed_fraction is not None
        else summary["informed_fraction"].min()
    )
    requested = {"symmetric": args.half_spread, "avellaneda-stoikov": args.gamma}
    knob_values = {}
    for strategy in summary["strategy"].unique():
        swept = sorted(summary.loc[summary["strategy"] == strategy, KNOB[strategy]].unique())
        choice = requested[strategy]
        knob_values[strategy] = choice if choice is not None else swept[len(swept) // 2]

    one_cell_summary = select_rows(summary, **market, informed_fraction=informed)
    one_cell_paths = select_knobs(
        select_rows(paths, **market, informed_fraction=informed), knob_values
    )
    if one_cell_summary.empty or one_cell_paths.empty:
        raise SystemExit(f"no results for {market}, informed_fraction={informed}, {knob_values}")

    figures = {
        "frontier.png": plot_frontier(one_cell_summary),
        "inventory_histograms.png": plot_inventory_histograms(one_cell_paths),
        "pnl_comparison.png": plot_pnl_comparison(one_cell_paths),
        "adverse_selection.png": plot_adverse_selection(
            select_knobs(select_rows(summary, **market), knob_values)
        ),
    }
    for name, figure in figures.items():
        figure.savefig(args.results / name, dpi=110)
        print(f"wrote {args.results / name}")


if __name__ == "__main__":
    main()

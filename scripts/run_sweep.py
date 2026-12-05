"""Run a parameter sweep and write the results to CSV.

Example (the symmetric baseline only, until M3 is implemented):

    python scripts/run_sweep.py --out results/example --informed-fractions 0 0.25 0.5

Once M3 is done, add the A-S strategy with: --strategies symmetric avellaneda-stoikov

Writes <out>/paths.csv (one row per simulated path) and <out>/summary.csv (one row per cell).
"""

import argparse
from pathlib import Path

from mm_sim.sweep import KNOB, SweepConfig, run_sweep

SUMMARY_COLUMNS = [
    "strategy",
    "half_spread",
    "gamma",
    "k",
    "sigma",
    "informed_fraction",
    "pnl_mean",
    "pnl_std",
    "sharpe_like",
    "terminal_inventory_std",
    "mean_abs_inventory",
    "fills_per_path",
    "markout_mean",
]


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--strategies", nargs="+", choices=list(KNOB), default=["symmetric"])
    parser.add_argument(
        "--half-spreads",
        nargs="+",
        type=float,
        default=[0.3, 0.5, 0.7, 1.0, 1.5],
        help="knob values for the symmetric baseline",
    )
    parser.add_argument(
        "--gammas",
        nargs="+",
        type=float,
        default=[0.01, 0.05, 0.1, 0.5, 1.0],
        help="knob values (risk aversion) for Avellaneda-Stoikov",
    )
    parser.add_argument("--ks", nargs="+", type=float, default=[1.5])
    parser.add_argument("--sigmas", nargs="+", type=float, default=[2.0])
    parser.add_argument("--informed-fractions", nargs="+", type=float, default=[0.0])
    parser.add_argument("--n-paths", type=int, default=100)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--markout-horizon", type=int, default=5)
    parser.add_argument("--out", type=Path, default=Path("results/latest"))
    args = parser.parse_args(argv)

    knob_values = {"symmetric": args.half_spreads, "avellaneda-stoikov": args.gammas}
    config = SweepConfig(
        knobs={name: tuple(knob_values[name]) for name in args.strategies},
        ks=tuple(args.ks),
        sigmas=tuple(args.sigmas),
        informed_fractions=tuple(args.informed_fractions),
        n_paths=args.n_paths,
        seed=args.seed,
        markout_horizon=args.markout_horizon,
    )
    paths, summary = run_sweep(config)

    args.out.mkdir(parents=True, exist_ok=True)
    paths.to_csv(args.out / "paths.csv", index=False)
    summary.to_csv(args.out / "summary.csv", index=False)
    print(summary[SUMMARY_COLUMNS].to_string(index=False, float_format="{:.3f}".format))
    print(f"\nWrote {len(paths)} path rows and {len(summary)} cells to {args.out}")


if __name__ == "__main__":
    main()

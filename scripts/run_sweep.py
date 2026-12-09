"""Run a parameter sweep and write the results to CSV, and optionally to a database.

Example:

    python scripts/run_sweep.py --strategies symmetric avellaneda-stoikov --out results/example

Writes <out>/paths.csv (one row per simulated path) and <out>/summary.csv (one row per cell).
With --db, the sweep is also stored as a new run in that SQLite database (mm_sim.store).
"""

import argparse
from contextlib import closing
from pathlib import Path

from mm_sim.store import connect, init_schema, save_sweep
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
    parser.add_argument(
        "--db", type=Path, help="also store the sweep as a new run in this SQLite database"
    )
    parser.add_argument("--notes", help="free text stored with the run (needs --db)")
    args = parser.parse_args(argv)
    if args.notes is not None and args.db is None:
        parser.error("--notes needs --db")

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

    if args.db is not None:
        args.db.parent.mkdir(parents=True, exist_ok=True)
        with closing(connect(args.db)) as conn:
            init_schema(conn)
            run_id = save_sweep(conn, summary, paths, seed=args.seed, notes=args.notes)
        print(f"Stored as run {run_id} in {args.db}")


if __name__ == "__main__":
    main()

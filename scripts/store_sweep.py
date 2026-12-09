"""Store a sweep's results folder (paths.csv and summary.csv) in a SQLite database.

Example:

    python scripts/store_sweep.py results/final --db results/sweeps.db --notes "500 paths"

Each call adds one new run to the database and leaves everything already in it alone.
The run's base seed is read from paths.csv (path i used seed + i). To run a sweep and
store it in one go, use run_sweep.py --db instead.
"""

import argparse
from contextlib import closing
from pathlib import Path

import pandas as pd

from mm_sim.store import connect, infer_seed, init_schema, save_sweep


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("results", type=Path, help="folder holding paths.csv and summary.csv")
    parser.add_argument("--db", type=Path, required=True, help="database file (created if new)")
    parser.add_argument("--notes", help="free text stored with the run")
    args = parser.parse_args(argv)

    summary = pd.read_csv(args.results / "summary.csv")
    paths = pd.read_csv(args.results / "paths.csv")
    args.db.parent.mkdir(parents=True, exist_ok=True)
    with closing(connect(args.db)) as conn:
        init_schema(conn)
        run_id = save_sweep(conn, summary, paths, seed=infer_seed(paths), notes=args.notes)
    print(f"Stored {len(summary)} cells and {len(paths)} paths as run {run_id} in {args.db}")


if __name__ == "__main__":
    main()

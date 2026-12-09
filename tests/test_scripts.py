"""End to end: the command-line scripts, run the way the READMEs say to run them."""

import re
import subprocess
import sys
from contextlib import closing
from pathlib import Path

import pandas as pd

from mm_sim import store

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"


def _run(script: str, *args: str, expect: int = 0) -> str:
    """Run a script with this Python, check its exit code and return what it printed."""
    result = subprocess.run(
        [sys.executable, str(SCRIPTS / script), *args], capture_output=True, text=True
    )
    assert result.returncode == expect, result.stderr
    return result.stdout


def test_sweep_then_plots(tmp_path):
    _run(
        "run_sweep.py",
        "--out",
        str(tmp_path),
        "--half-spreads",
        "0.5",
        "1.0",
        "--informed-fractions",
        "0",
        "0.5",
        "--n-paths",
        "3",
    )
    summary = pd.read_csv(tmp_path / "summary.csv")
    paths = pd.read_csv(tmp_path / "paths.csv")
    assert len(summary) == 4  # 2 half-spreads x 2 informed fractions
    assert len(paths) == 4 * 3

    _run("make_plots.py", "--results", str(tmp_path), "--half-spread", "1.0")
    for name in ("frontier", "inventory_histograms", "pnl_comparison", "adverse_selection"):
        assert (tmp_path / f"{name}.png").stat().st_size > 0


def test_store_a_sweep_both_ways_then_query_it(tmp_path):
    out = tmp_path / "run"
    db = tmp_path / "sweeps.db"
    _run(
        "run_sweep.py",
        "--out",
        str(out),
        "--strategies",
        "symmetric",
        "avellaneda-stoikov",
        "--half-spreads",
        "0.5",
        "1.0",
        "--gammas",
        "0.1",
        "--informed-fractions",
        "0",
        "0.5",
        "--n-paths",
        "3",
        "--seed",
        "11",
        "--db",
        str(db),
        "--notes",
        "straight from run_sweep",
    )
    _run("store_sweep.py", str(out), "--db", str(db), "--notes", "from the CSV folder")

    with closing(store.connect(db, read_only=True)) as conn:
        runs = store.query(conn, "SELECT seed, n_paths, notes FROM sweep_run ORDER BY id")
        paths_1, summary_1 = store.read_sweep(conn, 1)
        paths_2, summary_2 = store.read_sweep(conn, 2)
    assert runs.values.tolist() == [
        [11, 3, "straight from run_sweep"],
        [11, 3, "from the CSV folder"],  # store_sweep.py read the seed from paths.csv
    ]
    assert len(summary_1) == 6  # (2 half-spreads + 1 gamma) x 2 informed fractions
    # Straight from memory or through the CSV files, the same numbers are stored.
    pd.testing.assert_frame_equal(summary_2, summary_1, check_exact=True)
    pd.testing.assert_frame_equal(paths_2, paths_1, check_exact=True)

    queries = tmp_path / "queries.sql"
    queries.write_text(
        "-- How many paths, over both runs?\n"
        "SELECT COUNT(*) AS n_paths FROM path;\n"
        "\n"
        "-- A mistake: there is no such table.\n"
        "SELECT * FROM nowhere;\n",
        encoding="utf-8",
    )
    printed = _run("sql_shell.py", str(db), str(queries), expect=1)  # one statement failed
    assert re.search(r"n_paths\s+36\n", printed)  # 6 cells x 3 paths x 2 runs
    assert "ERROR: no such table: nowhere" in printed

    printed = _run("sql_shell.py", str(db), "-e", "SELECT notes FROM sweep_run WHERE id = 2")
    assert "from the CSV folder" in printed
    # The shell opens the database read-only, so it cannot be damaged from there.
    printed = _run("sql_shell.py", str(db), "-e", "DELETE FROM path", expect=1)
    assert "readonly" in printed
    with closing(store.connect(db, read_only=True)) as conn:
        assert store.query(conn, "SELECT COUNT(*) AS n FROM path")["n"].item() == 36

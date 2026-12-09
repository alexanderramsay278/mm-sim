"""Tests for the SQLite store: the schema and its constraints, saving and reading sweeps and
snapshots, the query helpers, and the SQL files in sql/.

Every database here is created in pytest's temporary folder (tmp_path), never in the repo.
"""

import re
import sqlite3
from contextlib import closing
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from mm_sim import store
from mm_sim.sweep import SweepConfig, run_sweep

SQL_DIR = Path(__file__).resolve().parents[1] / "sql"

# Small, but it has everything the schema tells apart: both strategies (so both knob
# columns and their NULLs), two knob values each, and runs with and without informed flow.
# Cells are stored in sweep order: ids 1-4 symmetric (half-spread 0.5, 1.0 at informed
# fraction 0, then the same at 0.5), ids 5-8 A-S (gamma 0.05, 0.5, likewise).
TINY = SweepConfig(
    knobs={"symmetric": (0.5, 1.0), "avellaneda-stoikov": (0.05, 0.5)},
    informed_fractions=(0.0, 0.5),
    n_paths=4,
    seed=7,
)
TINY_CELLS = 8
TINY_PATHS = TINY_CELLS * TINY.n_paths

# Table names cannot be placeholders, so each count is written out in full.
COUNT_SQL = {
    "sweep_run": "SELECT COUNT(*) FROM sweep_run",
    "cell": "SELECT COUNT(*) FROM cell",
    "path": "SELECT COUNT(*) FROM path",
    "book_snapshot": "SELECT COUNT(*) FROM book_snapshot",
}


def _counts(conn: sqlite3.Connection) -> dict[str, int]:
    return {table: conn.execute(sql).fetchone()[0] for table, sql in COUNT_SQL.items()}


@pytest.fixture(scope="module")
def tiny_sweep():
    """(paths, summary) for TINY, simulated once for the whole module."""
    return run_sweep(TINY)


@pytest.fixture
def conn(tmp_path):
    """A new database with the schema, in pytest's temporary folder."""
    with closing(store.connect(tmp_path / "test.db")) as connection:
        store.init_schema(connection)
        yield connection


@pytest.fixture
def stored(conn, tiny_sweep):
    """conn with TINY saved as run 1."""
    paths, summary = tiny_sweep
    store.save_sweep(conn, summary, paths, seed=TINY.seed, notes="tiny")
    return conn


# --- Schema ------------------------------------------------------------------------------


def test_schema_creates_the_tables_and_indexes(conn):
    names = store.query(conn, "SELECT name FROM sqlite_master WHERE type IN ('table', 'index')")
    expected = {"sweep_run", "cell", "path", "book_snapshot", "cell_parameters"}
    assert expected | {"book_snapshot_by_symbol"} <= set(names["name"])


def test_init_schema_leaves_an_existing_database_alone(stored):
    store.init_schema(stored)
    assert _counts(stored) == {"sweep_run": 1, "cell": 8, "path": 32, "book_snapshot": 0}


def test_init_schema_explains_when_sqlite_is_too_old(conn, monkeypatch):
    monkeypatch.setattr(sqlite3, "sqlite_version_info", (3, 36, 0))
    with pytest.raises(RuntimeError, match="3.37"):
        store.init_schema(conn)


def test_connect_switches_foreign_keys_on(conn):
    assert conn.execute("PRAGMA foreign_keys").fetchone() == (1,)


def test_sqrt_works_in_sql_on_any_sqlite_build(conn):
    assert conn.execute("SELECT sqrt(16.0), sqrt(-1.0), sqrt(NULL)").fetchone() == (4.0, None, None)


def test_the_store_knows_every_column_a_sweep_produces(tiny_sweep):
    paths, summary = tiny_sweep
    assert tuple(summary.columns) == store.CELL_COLUMNS + store.SUMMARY_COLUMNS
    assert tuple(paths.columns) == store.CELL_COLUMNS + store.PATH_COLUMNS


# --- Saving and reading sweeps -----------------------------------------------------------


def test_save_sweep_round_trips_a_sweep_exactly(stored, tiny_sweep):
    paths, summary = tiny_sweep
    paths_back, summary_back = store.read_sweep(stored, 1)
    pd.testing.assert_frame_equal(summary_back, summary, check_exact=True)
    pd.testing.assert_frame_equal(paths_back, paths, check_exact=True)
    run = store.query(stored, "SELECT seed, n_paths, notes FROM sweep_run WHERE id = 1")
    assert run.iloc[0].tolist() == [7, 4, "tiny"]


def test_csv_files_round_trip_exactly_too(conn, tiny_sweep, tmp_path):
    paths, summary = tiny_sweep
    paths.to_csv(tmp_path / "paths.csv", index=False)
    summary.to_csv(tmp_path / "summary.csv", index=False)
    paths_csv = pd.read_csv(tmp_path / "paths.csv")
    summary_csv = pd.read_csv(tmp_path / "summary.csv")

    run_id = store.save_sweep(conn, summary_csv, paths_csv, seed=store.infer_seed(paths_csv))

    paths_back, summary_back = store.read_sweep(conn, run_id)
    pd.testing.assert_frame_equal(summary_back, summary, check_exact=True)
    pd.testing.assert_frame_equal(paths_back, paths, check_exact=True)


def test_a_symmetric_only_sweep_keeps_its_all_null_gamma_column_as_floats(conn):
    paths, summary = run_sweep(SweepConfig(n_paths=2, seed=3))
    run_id = store.save_sweep(conn, summary, paths, seed=3)
    paths_back, summary_back = store.read_sweep(conn, run_id)
    pd.testing.assert_frame_equal(summary_back, summary, check_exact=True)
    pd.testing.assert_frame_equal(paths_back, paths, check_exact=True)


def test_nan_is_stored_as_null(stored):
    knobs = store.query(
        stored, "SELECT COUNT(*) AS n FROM cell WHERE strategy = 'symmetric' AND gamma IS NULL"
    )
    assert knobs["n"].item() == 4


def test_each_save_is_a_new_run(stored, tiny_sweep):
    paths, summary = tiny_sweep
    assert store.save_sweep(stored, summary, paths, seed=TINY.seed) == 2
    assert _counts(stored) == {"sweep_run": 2, "cell": 16, "path": 64, "book_snapshot": 0}


def test_read_sweep_needs_a_run_that_exists(conn):
    with pytest.raises(ValueError, match="no sweep run with id 5"):
        store.read_sweep(conn, 5)


def test_infer_seed_reads_the_base_seed_from_the_paths(tiny_sweep):
    paths, _ = tiny_sweep
    assert store.infer_seed(paths) == 7
    with pytest.raises(ValueError, match="one base seed"):
        store.infer_seed(paths.assign(seed=0))


# --- Deterministic seeds -----------------------------------------------------------------


RUN_PATHS_SQL = """
    SELECT c.strategy, c.gamma, c.half_spread, c.informed_fraction, p.path_index, p.seed,
           p.terminal_pnl, p.spread_capture, p.inventory_pnl, p.n_bid_fills, p.n_ask_fills
    FROM path AS p
    JOIN cell AS c ON c.id = p.cell_id
    WHERE c.run_id = ?
    ORDER BY c.id, p.path_index
"""


def test_the_same_seed_stores_the_same_numbers(stored):
    paths, summary = run_sweep(TINY)  # a second, separate simulation with the same seed
    store.save_sweep(stored, summary, paths, seed=TINY.seed)
    first = store.query(stored, RUN_PATHS_SQL, (1,))
    second = store.query(stored, RUN_PATHS_SQL, (2,))
    assert len(first) == TINY_PATHS
    pd.testing.assert_frame_equal(first, second, check_exact=True)


def test_every_path_used_the_run_seed_plus_its_index(stored):
    mismatches = store.query(
        stored,
        """
        SELECT COUNT(*) AS n
        FROM path AS p
        JOIN cell AS c ON c.id = p.cell_id
        JOIN sweep_run AS r ON r.id = c.run_id
        WHERE p.seed != r.seed + p.path_index
        """,
    )
    assert mismatches["n"].item() == 0


# --- Integrity: foreign keys, constraints, transactions ----------------------------------


def test_foreign_keys_are_enforced(stored):
    with pytest.raises(sqlite3.IntegrityError, match="FOREIGN KEY constraint failed"):
        stored.execute(
            """
            INSERT INTO path (
                cell_id, path_index, seed, terminal_pnl, spread_capture, inventory_pnl,
                terminal_inventory, mean_abs_inventory, max_abs_inventory,
                n_bid_fills, n_ask_fills
            ) VALUES (999, 0, 0, 0.0, 0.0, 0.0, 0, 0.0, 0, 0, 0)
            """
        )
    with pytest.raises(sqlite3.IntegrityError, match="FOREIGN KEY constraint failed"):
        stored.execute("UPDATE cell SET run_id = 42 WHERE id = 1")


def test_deleting_a_run_deletes_its_cells_and_paths(stored):
    with stored:
        stored.execute("DELETE FROM sweep_run WHERE id = 1")
    assert _counts(stored) == {"sweep_run": 0, "cell": 0, "path": 0, "book_snapshot": 0}


@pytest.mark.parametrize(
    ("sql", "reason"),
    [
        ("UPDATE sweep_run SET n_paths = 1", "n_paths >= 2"),
        ("UPDATE sweep_run SET created_at = 'yesterday'", r"datetime\(created_at\)"),
        ("UPDATE cell SET strategy = 'momentum' WHERE id = 1", "strategy IN"),
        ("UPDATE cell SET gamma = 0.1 WHERE id = 1", "one_knob_per_strategy"),
        ("UPDATE cell SET half_spread = NULL WHERE id = 1", "one_knob_per_strategy"),
        ("UPDATE cell SET informed_fraction = 1.5 WHERE id = 1", "informed_fraction BETWEEN"),
        ("UPDATE cell SET pnl_std = -1 WHERE id = 1", "pnl_std >= 0"),
        ("UPDATE cell SET pnl_mean = NULL WHERE id = 1", "NOT NULL constraint failed: cell"),
        ("UPDATE cell SET sharpe_like = NULL WHERE id = 1", "sharpe_null_when_std_zero"),
        ("UPDATE cell SET half_spread = 1.0 WHERE id = 1", "UNIQUE constraint failed"),
        (
            "UPDATE path SET n_bid_fills = n_bid_fills + 1 WHERE cell_id = 1 AND path_index = 0",
            "inventory_is_net_fills",
        ),
        (
            "UPDATE path SET terminal_pnl = terminal_pnl + 1 WHERE cell_id = 1 AND path_index = 0",
            "pnl_is_spread_plus_inventory",
        ),
        (
            "UPDATE path SET path_index = 1 WHERE cell_id = 1 AND path_index = 0",
            "UNIQUE constraint failed",
        ),
        (
            "UPDATE path SET seed = 'seven' WHERE cell_id = 1 AND path_index = 0",
            "cannot store TEXT value in INTEGER column",
        ),
        (
            "UPDATE path SET n_ask_fills = 2.5 WHERE cell_id = 1 AND path_index = 0",
            "cannot store REAL value in INTEGER column",
        ),
    ],
    ids=[
        "one-path",
        "bad-date",
        "unknown-strategy",
        "two-knobs",
        "no-knob",
        "fraction-above-one",
        "negative-std",
        "missing-mean",
        "sharpe-missing",
        "duplicate-cell",
        "inventory-identity",
        "pnl-identity",
        "duplicate-path",
        "text-in-integer-column",
        "fraction-in-integer-column",
    ],
)
def test_constraint_violations_are_rejected(stored, sql, reason):
    with pytest.raises(sqlite3.IntegrityError, match=reason):
        stored.execute(sql)


def test_strict_tables_refuse_numpy_integers(stored):
    # sqlite3 does not recognise numpy's int64 and would store it as an 8-byte blob. A
    # STRICT table refuses it, and save_sweep converts every value to plain Python first.
    with pytest.raises(sqlite3.IntegrityError, match="cannot store BLOB value in INTEGER"):
        stored.execute(
            "UPDATE path SET seed = ? WHERE cell_id = 1 AND path_index = 0", (np.int64(3),)
        )
    types = store.query(stored, "SELECT DISTINCT typeof(seed) AS type FROM path")
    assert types["type"].tolist() == ["integer"]


def test_a_failed_save_stores_nothing(conn, tiny_sweep):
    paths, summary = tiny_sweep
    duplicated = pd.concat([summary, summary.iloc[[0]]], ignore_index=True)
    with pytest.raises(sqlite3.IntegrityError, match="UNIQUE constraint failed"):
        store.save_sweep(conn, duplicated, paths, seed=TINY.seed)
    assert _counts(conn) == {"sweep_run": 0, "cell": 0, "path": 0, "book_snapshot": 0}


def _drop_a_column(paths, summary):
    return paths, summary.drop(columns="pnl_std"), TINY.seed


def _wrong_seed(paths, summary):
    return paths, summary, TINY.seed + 1


def _paths_from_another_market(paths, summary):
    return paths.assign(k=2.0), summary, TINY.seed


def _a_path_missing(paths, summary):
    return paths.iloc[:-1], summary, TINY.seed


def _mixed_path_counts(paths, summary):
    return paths, summary.assign(n_paths=[4] * 7 + [5]), TINY.seed


def _no_cells(paths, summary):
    return paths, summary.iloc[:0], TINY.seed


@pytest.mark.parametrize(
    ("change", "reason"),
    [
        (_drop_a_column, "summary is missing columns"),
        (_wrong_seed, "do not match seed 8"),
        (_paths_from_another_market, "not in summary"),
        (_a_path_missing, "exactly 4 paths"),
        (_mixed_path_counts, "same n_paths"),
        (_no_cells, "no rows"),
    ],
)
def test_save_sweep_rejects_inputs_that_do_not_fit_together(conn, tiny_sweep, change, reason):
    paths, summary, seed = change(*tiny_sweep)
    with pytest.raises(ValueError, match=reason):
        store.save_sweep(conn, summary, paths, seed=seed)
    assert _counts(conn)["sweep_run"] == 0


# --- Snapshots ---------------------------------------------------------------------------


def _snapshots() -> pd.DataFrame:
    """Four snapshots in the data.book schema; two share a timestamp."""
    return pd.DataFrame(
        {
            "timestamp": pd.to_datetime(
                [
                    "2026-01-05 10:00:00",
                    "2026-01-05 10:00:01",
                    "2026-01-05 10:00:01",
                    "2026-01-05 10:00:02.25",
                ],
                format="ISO8601",
            ),
            "bid_price": [100.0, 100.1, 100.0, 99.9],
            "bid_size": [10.0, 7.0, 20.0, 0.5],
            "ask_price": [100.5, 100.5, 100.4, 100.2],
            "ask_size": [10.0, 12.0, 6.0, 3.0],
        }
    )


def test_snapshots_round_trip(conn):
    snapshots = _snapshots()
    assert store.load_snapshots(conn, snapshots, source="test-feed", symbol="ABC") == 4
    other = snapshots.assign(bid_price=snapshots["bid_price"] - 1.0)
    store.load_snapshots(conn, other, source="test-feed", symbol="XYZ")

    back = store.read_snapshots(conn, source="test-feed", symbol="ABC")

    # Exact, including the order of the two snapshots that share a timestamp.
    pd.testing.assert_frame_equal(back, snapshots, check_exact=True)


def test_nanosecond_timestamps_survive_the_round_trip(conn):
    nanos = pd.to_datetime(
        [
            "2026-01-05 10:00:00.000000001",
            "2026-01-05 10:00:00.000000002",
            "2026-01-05 10:00:00.000000002",
            "2026-01-05 10:00:00.000000003",
        ],
        format="ISO8601",
    )
    snapshots = _snapshots().assign(timestamp=nanos)
    store.load_snapshots(conn, snapshots, source="test-feed", symbol="ABC")
    back = store.read_snapshots(conn, source="test-feed", symbol="ABC")
    pd.testing.assert_frame_equal(back, snapshots, check_exact=True)


def test_reading_an_unknown_symbol_gives_no_rows(conn):
    store.load_snapshots(conn, _snapshots(), source="test-feed", symbol="ABC")
    assert store.read_snapshots(conn, source="test-feed", symbol="NOPE").empty


def test_bad_snapshots_are_rejected_before_anything_is_stored(conn):
    crossed = _snapshots()
    crossed.loc[1, "bid_price"] = 101.0
    with pytest.raises(ValueError, match="crossed or locked"):
        store.load_snapshots(conn, crossed, source="test-feed", symbol="ABC")
    with pytest.raises(sqlite3.IntegrityError, match=r"length\(source\) > 0"):
        store.load_snapshots(conn, _snapshots(), source="", symbol="ABC")
    assert _counts(conn)["book_snapshot"] == 0


@pytest.mark.parametrize(
    ("values", "reason"),
    [
        (("feed", "ABC", "2026-01-05T10:00:00", 101.0, 1.0, 100.0, 1.0), "bid_below_ask"),
        (("feed", "ABC", "yesterday", 100.0, 1.0, 101.0, 1.0), r"datetime\(timestamp\)"),
        (("feed", "ABC", "2026-01-05T10:00:00", 100.0, 0.0, 101.0, 1.0), "bid_size > 0"),
    ],
    ids=["crossed", "bad-timestamp", "empty-level"],
)
def test_the_snapshot_table_checks_rows_itself(conn, values, reason):
    with pytest.raises(sqlite3.IntegrityError, match=reason):
        conn.execute(
            """
            INSERT INTO book_snapshot (
                source, symbol, timestamp, bid_price, bid_size, ask_price, ask_size
            ) VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            values,
        )


# --- Query helpers -----------------------------------------------------------------------


def test_query_takes_positional_or_named_parameters(stored):
    by_position = store.query(
        stored,
        "SELECT id, half_spread FROM cell WHERE strategy = ? AND informed_fraction = ?",
        ("symmetric", 0.0),
    )
    by_name = store.query(
        stored,
        "SELECT id, half_spread FROM cell WHERE strategy = :strategy AND informed_fraction = :f",
        {"strategy": "symmetric", "f": 0.0},
    )
    pd.testing.assert_frame_equal(by_position, by_name)
    assert by_position["half_spread"].tolist() == [0.5, 1.0]


def test_a_parameter_is_only_ever_data(stored):
    # Pasted into the SQL text, this value would turn the WHERE clause into "always true".
    # As a parameter it is just a strategy name that matches nothing.
    sneaky = "symmetric' OR '1' = '1"
    found = store.query(stored, "SELECT COUNT(*) AS n FROM cell WHERE strategy = ?", (sneaky,))
    assert found["n"].item() == 0


def test_query_refuses_statements_that_return_no_rows(stored):
    with pytest.raises(ValueError, match="return rows"):
        store.query(stored, "CREATE TEMP TABLE scratch (x INTEGER)")


def test_read_only_connections_cannot_change_anything(stored, tmp_path):
    with closing(store.connect(tmp_path / "test.db", read_only=True)) as reader:
        assert store.query(reader, "SELECT COUNT(*) AS n FROM path")["n"].item() == TINY_PATHS
        with pytest.raises(sqlite3.OperationalError, match="readonly"):
            reader.execute("DELETE FROM path")


def test_read_only_does_not_create_a_missing_database(tmp_path):
    with pytest.raises(sqlite3.OperationalError, match="unable to open"):
        store.connect(tmp_path / "missing.db", read_only=True)
    assert not (tmp_path / "missing.db").exists()


def test_split_statements_keeps_comments_and_skips_comment_only_text():
    text = (
        "-- Title\n"
        "SELECT 1;\n"
        "\n"
        "-- A note; with a semicolon in it\n"
        "\n"
        "SELECT 'a;b'\n"
        "    AS x; -- trailing comment\n"
        "-- Your answer:\n"
        "\n"
    )
    assert store.split_statements(text) == [
        "-- Title\nSELECT 1;",
        "-- A note; with a semicolon in it\n\nSELECT 'a;b'\n    AS x; -- trailing comment",
    ]
    assert store.split_statements("-- nothing\n-- but comments\n") == []


def test_split_statements_reports_a_missing_semicolon():
    with pytest.raises(ValueError, match="missing semicolon"):
        store.split_statements("SELECT 1;\nSELECT 2\n")


# --- The SQL files in sql/ ---------------------------------------------------------------

WORKED = store.split_statements((SQL_DIR / "queries_worked.sql").read_text(encoding="utf-8"))
MY_ANSWERS = SQL_DIR / "my_answers.sql"
CELL_KEY = ["strategy", "knob", "informed_fraction"]


@pytest.fixture(scope="module")
def worked_db(tmp_path_factory, tiny_sweep):
    """A read-only database holding an older decoy run, then TINY as the latest run.

    Yields (connection, paths, summary) for TINY. A query that forgot to keep to the
    latest run would pick up the decoy's rows and stop matching pandas. The decoy's very
    tight symmetric quote against fully informed flow loses heavily, so its paths would
    also take over the list of worst paths (Q2).
    """
    path = tmp_path_factory.mktemp("worked") / "worked.db"
    decoy = SweepConfig(
        knobs={"symmetric": (0.05, 0.7), "avellaneda-stoikov": (0.1,)},
        informed_fractions=(0.0, 1.0),
        n_paths=2,
        seed=99,
    )
    decoy_paths, decoy_summary = run_sweep(decoy)
    paths, summary = tiny_sweep
    with closing(store.connect(path)) as conn:
        store.init_schema(conn)
        store.save_sweep(conn, decoy_summary, decoy_paths, seed=decoy.seed, notes="older run")
        store.save_sweep(conn, summary, paths, seed=TINY.seed, notes="latest run")
    with closing(store.connect(path, read_only=True)) as conn:
        yield conn, paths, summary


def _with_knob(frame: pd.DataFrame) -> pd.DataFrame:
    """frame plus a knob column: gamma in A-S rows, half_spread in symmetric rows."""
    return frame.assign(knob=frame["gamma"].fillna(frame["half_spread"]))


# The pandas version of each worked query, from the sweep's own DataFrames.


def expected_q1(paths: pd.DataFrame, summary: pd.DataFrame) -> pd.DataFrame:
    rows = summary[(summary["strategy"] == "symmetric") & (summary["informed_fraction"] == 0)]
    columns = ["half_spread", "pnl_mean", "pnl_std", "sharpe_like", "fills_per_path"]
    return rows.sort_values("half_spread")[columns]


def expected_q2(paths: pd.DataFrame, summary: pd.DataFrame) -> pd.DataFrame:
    worst = _with_knob(paths).nsmallest(5, "terminal_pnl").rename(columns={"path": "path_index"})
    return worst[CELL_KEY + ["path_index", "seed", "terminal_pnl", "terminal_inventory"]]


def expected_q3(paths: pd.DataFrame, summary: pd.DataFrame) -> pd.DataFrame:
    recomputed = (
        _with_knob(paths)
        .groupby(CELL_KEY, as_index=False)["terminal_pnl"]
        .agg(n_paths="count", pnl_mean="mean", pnl_std="std")
    )
    stored = _with_knob(summary)[CELL_KEY + ["pnl_mean", "pnl_std"]].rename(
        columns={"pnl_mean": "stored_pnl_mean", "pnl_std": "stored_pnl_std"}
    )
    both = recomputed.merge(stored, on=CELL_KEY)
    both = both.sort_values(["strategy", "informed_fraction", "knob"])
    return both[CELL_KEY + ["n_paths", "pnl_mean", "stored_pnl_mean", "pnl_std", "stored_pnl_std"]]


def expected_q4(paths: pd.DataFrame, summary: pd.DataFrame) -> pd.DataFrame:
    cells = _with_knob(summary)
    ranks = cells.groupby(["strategy", "informed_fraction"])["sharpe_like"].rank(
        method="min", ascending=False
    )
    cells = cells.assign(sharpe_rank=ranks.astype("int64"))
    cells = cells.sort_values(["strategy", "informed_fraction", "sharpe_rank"])
    return cells[["strategy", "informed_fraction", "knob", "sharpe_like", "sharpe_rank"]]


def expected_q5(paths: pd.DataFrame, summary: pd.DataFrame) -> pd.DataFrame:
    cells = _with_knob(summary)
    twin = ["strategy", "knob", "k", "sigma"]
    without = cells[cells["informed_fraction"] == 0][twin + ["pnl_mean"]]
    with_informed = cells[cells["informed_fraction"] > 0]
    pairs = with_informed.merge(without, on=twin, suffixes=("_with", "_without"))
    pairs["pnl_change"] = pairs["pnl_mean_with"] - pairs["pnl_mean_without"]
    pairs["pct_change"] = 100 * pairs["pnl_change"] / pairs["pnl_mean_without"]
    pairs = pairs.sort_values(["strategy", "informed_fraction", "knob"])
    return pairs[CELL_KEY + ["pnl_mean_without", "pnl_mean_with", "pnl_change", "pct_change"]]


def expected_q6(paths: pd.DataFrame, summary: pd.DataFrame) -> pd.DataFrame:
    best = (
        summary.groupby(["informed_fraction", "strategy"])
        .agg(sharpe=("sharpe_like", "max"), std=("pnl_std", "min"))
        .unstack("strategy")
    )
    return pd.DataFrame(
        {
            "informed_fraction": best.index,
            "best_sharpe_symmetric": best[("sharpe", "symmetric")].to_numpy(),
            "best_sharpe_as": best[("sharpe", "avellaneda-stoikov")].to_numpy(),
            "lowest_std_symmetric": best[("std", "symmetric")].to_numpy(),
            "lowest_std_as": best[("std", "avellaneda-stoikov")].to_numpy(),
        }
    )


def expected_q7(paths: pd.DataFrame, summary: pd.DataFrame) -> pd.DataFrame:
    as_cells = summary[summary["strategy"] == "avellaneda-stoikov"]
    sym_cells = summary[summary["strategy"] == "symmetric"]
    market = ["k", "sigma", "informed_fraction"]
    pairs = as_cells.merge(sym_cells, on=market, suffixes=("_as", "_sym"))
    pairs["distance"] = (pairs["fills_per_path_as"] - pairs["fills_per_path_sym"]).abs()
    closest = (
        pairs.sort_values(["distance", "half_spread_sym"]).groupby(market + ["gamma_as"]).head(1)
    )
    closest = closest.rename(
        columns={
            "gamma_as": "gamma",
            "half_spread_sym": "half_spread",
            "fills_per_path_as": "fills_as",
            "fills_per_path_sym": "fills_sym",
            "pnl_mean_as": "mean_as",
            "pnl_mean_sym": "mean_sym",
            "pnl_std_as": "std_as",
            "pnl_std_sym": "std_sym",
        }
    )
    columns = ["informed_fraction", "gamma", "half_spread", "fills_as", "fills_sym"]
    columns += ["mean_as", "mean_sym", "std_as", "std_sym"]
    return closest.sort_values(["informed_fraction", "gamma"])[columns]


# Query number in sql/queries_worked.sql -> the same computation in pandas.
EXPECTED = {
    1: expected_q1,
    2: expected_q2,
    3: expected_q3,
    4: expected_q4,
    5: expected_q5,
    6: expected_q6,
    7: expected_q7,
}


def assert_matches_pandas(result: pd.DataFrame, expected: pd.DataFrame) -> None:
    """Same columns, same rows in the same order, numbers equal to 9 significant digits."""
    pd.testing.assert_frame_equal(
        result.reset_index(drop=True),
        expected.reset_index(drop=True),
        check_dtype=False,
        rtol=1e-9,
    )


def test_the_worked_file_holds_seven_numbered_queries():
    assert len(WORKED) == len(EXPECTED) == 7
    for number, statement in enumerate(WORKED, start=1):
        assert f"-- Q{number}. " in statement


@pytest.mark.parametrize("number", sorted(EXPECTED))
def test_each_worked_query_matches_a_pandas_computation(worked_db, number):
    conn, paths, summary = worked_db
    result = store.query(conn, WORKED[number - 1])
    assert len(result) > 0
    assert_matches_pandas(result, EXPECTED[number](paths, summary))


def test_q3_reproduces_the_stored_summary_from_the_paths(worked_db):
    conn, _, _ = worked_db
    result = store.query(conn, WORKED[2])
    assert (result["n_paths"] == TINY.n_paths).all()
    np.testing.assert_allclose(result["pnl_mean"], result["stored_pnl_mean"], rtol=1e-12)
    np.testing.assert_allclose(result["pnl_std"], result["stored_pnl_std"], rtol=1e-9)


def test_the_exercises_file_has_six_exercises_and_no_answers():
    text = (SQL_DIR / "exercises.sql").read_text(encoding="utf-8")
    # Nothing but comments: every answer area is empty.
    assert store.split_statements(text) == []
    # re.split with a group gives [preamble, number, body, number, body, ...].
    sections = re.split(r"^-- Exercise (\d) ", text, flags=re.MULTILINE)
    assert sections[1::2] == ["1", "2", "3", "4", "5", "6"]
    for body in sections[2::2]:
        for label in ("Question:", "Hint:", "Expected result:", "Your answer:"):
            assert label in body
    # As it stands the file is valid SQL (all comments), so running it does nothing.
    with closing(sqlite3.connect(":memory:")) as conn:
        conn.executescript(text)


@pytest.mark.skipif(not MY_ANSWERS.exists(), reason="no sql/my_answers.sql yet (sql/README.md)")
def test_every_statement_in_my_answers_runs(worked_db):
    conn, _, _ = worked_db
    for statement in store.split_statements(MY_ANSWERS.read_text(encoding="utf-8")):
        try:
            conn.execute(statement).fetchall()
        except sqlite3.Error as error:
            pytest.fail(f"{error}\nin this statement:\n{statement}")

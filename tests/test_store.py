"""Tests for the SQLite store: the schema and its constraints, saving and reading sweeps and
snapshots, and the query helpers.

Every database here is created in pytest's temporary folder (tmp_path), never in the repo.
"""

import sqlite3
from contextlib import closing

import numpy as np
import pandas as pd
import pytest

from mm_sim import store
from mm_sim.sweep import SweepConfig, run_sweep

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

"""Store sweep results and order-book snapshots in SQLite, and query them with plain SQL.

Only the standard library's sqlite3 module is used, no ORM, so every statement here is
ordinary SQL that can be copied into a SQL prompt and run by hand. The tables, and the
reason for each constraint, are in schema.sql next to this file.

Two rules hold throughout:

- Values always reach the database through placeholders (? or :name), never by pasting
  them into the SQL text. The database then treats them strictly as data, which rules
  out SQL injection and quoting bugs.
- Each save is one transaction: either every row of it is stored or none is.

Typical use:

    conn = connect("results/sweeps.db")
    init_schema(conn)
    run_id = save_sweep(conn, summary, paths, seed=0, notes="first sweep")
    query(conn, "SELECT strategy, pnl_mean FROM cell WHERE run_id = ?", (run_id,))
    conn.close()
"""

import math
import sqlite3
from collections import Counter
from collections.abc import Mapping, Sequence
from os import PathLike
from pathlib import Path
from typing import Any

import pandas as pd

from mm_sim.data.book import SNAPSHOT_COLUMNS, validate_snapshots

SCHEMA_PATH = Path(__file__).with_name("schema.sql")

# STRICT tables, which schema.sql uses, arrived in SQLite 3.37.0.
MIN_SQLITE_VERSION = (3, 37, 0)

# The columns of summary.csv and paths.csv (see sweep.run_sweep), grouped by the table
# they are stored in. The cell columns identify a cell, and paths.csv repeats them on
# every row; the database stores them once, in the cell table.
CELL_COLUMNS = ("strategy", "gamma", "half_spread", "k", "sigma", "informed_fraction")
SUMMARY_COLUMNS = (
    "n_paths",
    "pnl_mean",
    "pnl_std",
    "sharpe_like",
    "spread_capture_mean",
    "inventory_pnl_mean",
    "terminal_inventory_mean",
    "terminal_inventory_std",
    "mean_abs_inventory",
    "max_abs_inventory_mean",
    "fills_per_path",
    "markout_horizon",
    "markout_mean",
    "n_markouts",
)
PATH_COLUMNS = (
    "path",
    "seed",
    "terminal_pnl",
    "spread_capture",
    "inventory_pnl",
    "terminal_inventory",
    "mean_abs_inventory",
    "max_abs_inventory",
    "n_bid_fills",
    "n_ask_fills",
)
# Columns holding whole numbers. Every other column except strategy holds floats.
INTEGER_COLUMNS = frozenset(
    {
        "n_paths",
        "markout_horizon",
        "n_markouts",
        "path",
        "seed",
        "terminal_inventory",
        "max_abs_inventory",
        "n_bid_fills",
        "n_ask_fills",
    }
)

# What can fill a statement's placeholders: a sequence for ?, a mapping for :name.
Params = Sequence[Any] | Mapping[str, Any]


def connect(path: str | PathLike[str], *, read_only: bool = False) -> sqlite3.Connection:
    """Open the database file at path (creating it if needed), with foreign keys enforced.

    read_only=True opens an existing file without permission to change it, and fails
    rather than create an empty database when the file does not exist.

    Close the connection when done, with conn.close() or contextlib.closing(connect(...)).
    ("with conn:" on its own commits or rolls back a transaction; it does not close.)
    """
    if read_only:
        # A URI lets sqlite3 take options; mode=ro means read-only.
        conn = sqlite3.connect(f"{Path(path).resolve().as_uri()}?mode=ro", uri=True)
    else:
        conn = sqlite3.connect(path)
    # SQLite only enforces foreign keys when asked, separately on every connection.
    conn.execute("PRAGMA foreign_keys = ON")
    # Not every SQLite build includes the maths functions. Registering sqrt here means the
    # queries in sql/ run on any build. It behaves like SQLite's own sqrt.
    conn.create_function("sqrt", 1, _sqrt, deterministic=True)
    return conn


def _sqrt(value: float | None) -> float | None:
    """Square root for SQL: NULL for NULL or negative input, as in SQLite's own sqrt."""
    if value is None or value < 0:
        return None
    return math.sqrt(value)


def init_schema(conn: sqlite3.Connection) -> None:
    """Create whichever tables and indexes in schema.sql do not exist yet."""
    if sqlite3.sqlite_version_info < MIN_SQLITE_VERSION:
        raise RuntimeError(
            f"SQLite {sqlite3.sqlite_version} is too old: the schema uses STRICT tables, "
            "which need SQLite 3.37 or newer"
        )
    conn.executescript(SCHEMA_PATH.read_text(encoding="utf-8"))


def save_sweep(
    conn: sqlite3.Connection,
    summary: pd.DataFrame,
    paths: pd.DataFrame,
    *,
    seed: int,
    notes: str | None = None,
) -> int:
    """Store one sweep as a new run and return the run's id.

    summary and paths are the DataFrames sweep.run_sweep returns, or summary.csv and
    paths.csv read back with pandas. seed is the sweep's base seed: path i of every cell
    used seed + i, and that is checked against the paths' seed column.

    Everything is inserted in one transaction. If any row breaks a rule in schema.sql,
    sqlite3.IntegrityError is raised and nothing at all is stored.
    """
    _require_columns(summary, CELL_COLUMNS + SUMMARY_COLUMNS, "summary")
    _require_columns(paths, CELL_COLUMNS + PATH_COLUMNS, "paths")
    cell_rows = _records(summary)
    path_rows = _records(paths)
    if not cell_rows:
        raise ValueError("summary has no rows")
    n_paths_values = {row["n_paths"] for row in cell_rows}
    if len(n_paths_values) != 1:
        raise ValueError(f"every cell must have the same n_paths, got {sorted(n_paths_values)}")
    (n_paths,) = n_paths_values
    if any(row["seed"] != seed + row["path"] for row in path_rows):
        raise ValueError(
            f"paths do not match seed {seed}: path i of every cell should have used seed + i"
        )
    # Each path belongs to the cell with the same parameter columns.
    cell_keys = [_cell_key(row) for row in cell_rows]
    paths_per_cell = Counter(_cell_key(row) for row in path_rows)
    unknown = set(paths_per_cell) - set(cell_keys)
    if unknown:
        raise ValueError(f"paths has rows for cells that are not in summary: {list(unknown)}")
    incomplete = [key for key in cell_keys if paths_per_cell[key] != n_paths]
    if incomplete:
        raise ValueError(f"each cell needs exactly {n_paths} paths; these do not: {incomplete}")

    # "with conn" commits when the block finishes and rolls back if anything in it raises.
    with conn:
        cursor = conn.execute(
            "INSERT INTO sweep_run (seed, n_paths, notes) VALUES (?, ?, ?)",
            (seed, n_paths, notes),
        )
        # lastrowid is the id SQLite just gave the new row.
        run_id = cursor.lastrowid
        cell_ids = {}
        for key, row in zip(cell_keys, cell_rows, strict=True):
            cursor = conn.execute(
                """
                INSERT INTO cell (
                    run_id, strategy, gamma, half_spread, k, sigma, informed_fraction,
                    n_paths, pnl_mean, pnl_std, sharpe_like, spread_capture_mean,
                    inventory_pnl_mean, terminal_inventory_mean, terminal_inventory_std,
                    mean_abs_inventory, max_abs_inventory_mean, fills_per_path,
                    markout_horizon, markout_mean, n_markouts
                ) VALUES (
                    :run_id, :strategy, :gamma, :half_spread, :k, :sigma, :informed_fraction,
                    :n_paths, :pnl_mean, :pnl_std, :sharpe_like, :spread_capture_mean,
                    :inventory_pnl_mean, :terminal_inventory_mean, :terminal_inventory_std,
                    :mean_abs_inventory, :max_abs_inventory_mean, :fills_per_path,
                    :markout_horizon, :markout_mean, :n_markouts
                )
                """,
                {**row, "run_id": run_id},
            )
            cell_ids[key] = cursor.lastrowid
        # executemany runs the same statement once for every row in the list.
        conn.executemany(
            """
            INSERT INTO path (
                cell_id, path_index, seed, terminal_pnl, spread_capture, inventory_pnl,
                terminal_inventory, mean_abs_inventory, max_abs_inventory,
                n_bid_fills, n_ask_fills
            ) VALUES (
                :cell_id, :path, :seed, :terminal_pnl, :spread_capture, :inventory_pnl,
                :terminal_inventory, :mean_abs_inventory, :max_abs_inventory,
                :n_bid_fills, :n_ask_fills
            )
            """,
            [{**row, "cell_id": cell_ids[_cell_key(row)]} for row in path_rows],
        )
    return run_id


def read_sweep(conn: sqlite3.Connection, run_id: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Read a stored run back as (paths, summary): the same DataFrames run_sweep returns."""
    if query(conn, "SELECT id FROM sweep_run WHERE id = ?", (run_id,)).empty:
        raise ValueError(f"there is no sweep run with id {run_id}")
    summary = query(
        conn,
        """
        SELECT strategy, gamma, half_spread, k, sigma, informed_fraction,
               n_paths, pnl_mean, pnl_std, sharpe_like, spread_capture_mean,
               inventory_pnl_mean, terminal_inventory_mean, terminal_inventory_std,
               mean_abs_inventory, max_abs_inventory_mean, fills_per_path,
               markout_horizon, markout_mean, n_markouts
        FROM cell
        WHERE run_id = ?
        ORDER BY id
        """,
        (run_id,),
    )
    paths = query(
        conn,
        """
        SELECT c.strategy, c.gamma, c.half_spread, c.k, c.sigma, c.informed_fraction,
               p.path_index AS path, p.seed, p.terminal_pnl, p.spread_capture,
               p.inventory_pnl, p.terminal_inventory, p.mean_abs_inventory,
               p.max_abs_inventory, p.n_bid_fills, p.n_ask_fills
        FROM path AS p
        JOIN cell AS c ON c.id = p.cell_id
        WHERE c.run_id = ?
        ORDER BY c.id, p.path_index
        """,
        (run_id,),
    )
    return _with_sweep_dtypes(paths), _with_sweep_dtypes(summary)


def infer_seed(paths: pd.DataFrame) -> int:
    """A sweep's base seed, worked out from its paths (path i used seed + i)."""
    seeds = (paths["seed"] - paths["path"]).unique()
    if len(seeds) != 1:
        raise ValueError(f"paths do not share one base seed: seed - path is {seeds.tolist()}")
    return int(seeds[0])


def load_snapshots(
    conn: sqlite3.Connection, snapshots: pd.DataFrame, *, source: str, symbol: str
) -> int:
    """Store top-of-book snapshots (the data.book schema) for one source and symbol.

    The snapshots are validated first (data.book.validate_snapshots), so a bad file fails
    before anything is written. Timestamps are stored as ISO-8601 text, for example
    '2026-01-05T10:00:01.500000'. Returns the number of snapshots stored.
    """
    validate_snapshots(snapshots)
    rows = [
        (
            source,
            symbol,
            row.timestamp.isoformat(),
            float(row.bid_price),
            float(row.bid_size),
            float(row.ask_price),
            float(row.ask_size),
        )
        for row in snapshots[list(SNAPSHOT_COLUMNS)].itertuples(index=False)
    ]
    with conn:
        conn.executemany(
            """
            INSERT INTO book_snapshot (
                source, symbol, timestamp, bid_price, bid_size, ask_price, ask_size
            ) VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            rows,
        )
    return len(rows)


def read_snapshots(conn: sqlite3.Connection, *, source: str, symbol: str) -> pd.DataFrame:
    """The stored snapshots for one source and symbol, oldest first, in the data.book schema.

    Timestamps come back at the resolution pandas reads from the text: microseconds,
    or nanoseconds if any timestamp has them.
    """
    snapshots = query(
        conn,
        """
        SELECT timestamp, bid_price, bid_size, ask_price, ask_size
        FROM book_snapshot
        WHERE source = ? AND symbol = ?
        ORDER BY timestamp, id
        """,
        (source, symbol),
    )
    snapshots["timestamp"] = pd.to_datetime(snapshots["timestamp"], format="ISO8601")
    prices_and_sizes = ["bid_price", "bid_size", "ask_price", "ask_size"]
    snapshots[prices_and_sizes] = snapshots[prices_and_sizes].astype("float64")
    return validate_snapshots(snapshots)


def query(conn: sqlite3.Connection, sql: str, params: Params = ()) -> pd.DataFrame:
    """Run one SELECT statement and return its rows as a DataFrame.

    params fill the statement's placeholders: a sequence for ? placeholders, a dict for
    :name placeholders. For example:

        query(conn, "SELECT * FROM cell WHERE strategy = ? AND k = ?", ("symmetric", 1.5))
        query(conn, "SELECT * FROM cell WHERE k = :k", {"k": 1.5})
    """
    cursor = conn.execute(sql, params)
    if cursor.description is None:
        raise ValueError("query() only runs statements that return rows, such as SELECT")
    # cursor.description has one entry per result column; the first item is its name.
    columns = [column[0] for column in cursor.description]
    return pd.DataFrame(cursor.fetchall(), columns=columns)


def split_statements(sql: str) -> list[str]:
    """Split the text of a .sql file into statements, each with the comments above it.

    A statement ends at a semicolon; sqlite3.complete_statement knows to ignore semicolons
    inside strings and comments. Stretches with nothing but -- comments (such as the empty
    answer areas in sql/exercises.sql) are not statements and are skipped. Put each
    statement on lines of its own: two statements on one line stay together.
    """
    statements = []
    lines: list[str] = []
    for line in sql.splitlines():
        lines.append(line)
        chunk = "\n".join(lines)
        if sqlite3.complete_statement(chunk):
            if _has_code(chunk):
                statements.append(chunk.strip())
            lines = []
    leftover = "\n".join(lines)
    if _has_code(leftover):
        raise ValueError(f"unfinished statement (missing semicolon?):\n{leftover.strip()}")
    return statements


def _has_code(chunk: str) -> bool:
    """True if chunk holds anything besides -- comments, blank lines and semicolons."""
    return any(line.split("--", 1)[0].strip(" \t;") for line in chunk.splitlines())


def _require_columns(frame: pd.DataFrame, columns: Sequence[str], name: str) -> None:
    missing = [column for column in columns if column not in frame.columns]
    if missing:
        raise ValueError(f"{name} is missing columns: {missing}")


def _records(frame: pd.DataFrame) -> list[dict[str, Any]]:
    """The rows of frame as dicts of plain Python values, with NaN turned into None.

    None is how sqlite3 writes NULL. to_dict gives Python ints, floats and strings rather
    than numpy scalars, which matters: sqlite3 does not recognise numpy integers and would
    store them as 8-byte blobs (the STRICT tables would reject those).
    """
    return [
        {column: None if pd.isna(value) else value for column, value in row.items()}
        for row in frame.to_dict("records")
    ]


def _cell_key(row: Mapping[str, Any]) -> tuple:
    """The values that identify a cell: strategy, both knobs (one is None), k, sigma and
    informed_fraction."""
    return tuple(row[column] for column in CELL_COLUMNS)


def _with_sweep_dtypes(frame: pd.DataFrame) -> pd.DataFrame:
    """Give each column the dtype run_sweep gives it.

    A column that is NULL in every row (gamma, when only the symmetric baseline was run)
    would otherwise come back as Python objects instead of floats.
    """
    dtypes = {
        column: "int64" if column in INTEGER_COLUMNS else "float64"
        for column in frame.columns
        if column != "strategy"
    }
    return frame.astype(dtypes)

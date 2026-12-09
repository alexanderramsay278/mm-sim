"""Run SQL against a results database and print each result as a table.

Run every statement in a .sql file, or one statement given with -e:

    python scripts/sql_shell.py results/sweeps.db sql/queries_worked.sql
    python scripts/sql_shell.py results/sweeps.db -e "SELECT COUNT(*) AS n_paths FROM path"

Each statement is printed with the comments above it, then its result. The database is
opened read-only, so nothing run here can change it, and sqrt() works even if your
SQLite was built without its maths functions. A statement that fails prints its error
and the rest still run; the exit code is 1 if any statement failed.
"""

import argparse
import sqlite3
import sys
from contextlib import closing
from pathlib import Path

import pandas as pd

from mm_sim.store import connect, split_statements


def run(conn: sqlite3.Connection, statement: str) -> pd.DataFrame | None:
    """Run one statement. Return its rows as a DataFrame, or None if it returns no rows."""
    cursor = conn.execute(statement)
    if cursor.description is None:
        return None
    return pd.DataFrame(cursor.fetchall(), columns=[column[0] for column in cursor.description])


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("db", type=Path, help="the database file")
    parser.add_argument("file", type=Path, nargs="?", help="a .sql file to run")
    parser.add_argument("-e", "--execute", metavar="SQL", help="run this SQL instead of a file")
    parser.add_argument(
        "--max-rows", type=int, default=60, help="longest result printed in full (default 60)"
    )
    args = parser.parse_args(argv)
    if (args.file is None) == (args.execute is None):
        parser.error("give either a .sql file or -e SQL (one of the two)")

    if args.execute is not None:
        sql = args.execute
        if not sqlite3.complete_statement(sql):
            sql += ";"  # the closing semicolon is optional with -e
    else:
        sql = args.file.read_text(encoding="utf-8")
    try:
        statements = split_statements(sql)
    except ValueError as error:
        print(f"error: {error}", file=sys.stderr)
        return 2

    failures = 0
    with closing(connect(args.db, read_only=True)) as conn:
        for statement in statements:
            print(statement)
            try:
                result = run(conn, statement)
            except sqlite3.Error as error:
                failures += 1
                print(f"ERROR: {error}")
            else:
                if result is None:
                    print("(done; this statement returns no rows)")
                elif result.empty:
                    print("(no rows)")
                else:
                    print(result.to_string(index=False, max_rows=args.max_rows))
            print()
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())

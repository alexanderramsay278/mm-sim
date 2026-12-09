# SQL on the sweep results

Sweep results can be stored in a SQLite database and queried with plain SQL. SQLite needs no
server: a database is a single file, and Python talks to it through the standard library's
`sqlite3` module. The code is in `src/mm_sim/store.py`, and the tables are defined in
`src/mm_sim/schema.sql`, with a comment on every constraint.

## Build a database

With the environment activated (see the main README), run a sweep straight into a database:

```
python scripts/run_sweep.py --strategies symmetric avellaneda-stoikov --informed-fractions 0 0.25 0.5 --n-paths 200 --out results/sql --db results/sweeps.db
```

It takes about 15 seconds, writes the usual CSV files to `results/sql`, and stores the same
numbers as a new run in `results/sweeps.db`. To store a results folder you already have:

```
python scripts/store_sweep.py results/final --db results/sweeps.db --notes "500-path sweep"
```

Each command adds one run and leaves earlier runs alone. The worked queries and the
exercises only look at the latest run, and the numbers and result shapes they quote are for
the database the first command builds (30 cells of 200 paths, seed 0). Database files
(`*.db`, `*.sqlite`) are ignored by git, as is everything in `results/`. To start again,
delete the file.

## Run SQL

`scripts/sql_shell.py` runs a file of SQL, or one statement given with `-e`, and prints each
statement with its result as a table:

```
python scripts/sql_shell.py results/sweeps.db sql/queries_worked.sql
python scripts/sql_shell.py results/sweeps.db -e "SELECT strategy, COUNT(*) AS n_cells FROM cell GROUP BY strategy"
```

It needs nothing but Python, so it works whether or not the `sqlite3` command-line program
is installed. It opens the database read-only, so nothing run from it can change the data,
and it provides `sqrt()` even where SQLite was built without its maths functions.

Python 3.12 also ships a small interactive prompt:

```
python -m sqlite3 results/sweeps.db
```

Type a statement ending in `;` and press Enter; `.quit` leaves. It prints rows as Python
tuples, it can change the database, and it creates a new empty database if the file name is
mistyped. It has no command to list tables, but SQL can do it:

```
SELECT name FROM sqlite_master WHERE type = 'table';
SELECT sql FROM sqlite_master WHERE name = 'cell';
```

From Python, `mm_sim.store.query` returns a pandas DataFrame. Values go in through `?`
placeholders, never by pasting them into the SQL text:

```python
from mm_sim import store

conn = store.connect("results/sweeps.db", read_only=True)
store.query(conn, "SELECT * FROM cell WHERE strategy = ? AND k = ?", ("symmetric", 1.5))
conn.close()
```

## The tables

```
sweep_run          one row per stored sweep
  |                id, created_at, seed, n_paths, notes
  |
  +--< cell        one row per parameter cell: a row of summary.csv
        |          id, run_id, strategy, gamma, half_spread, k, sigma,
        |          informed_fraction, then every summary.csv statistic
        |
        +--< path  one row per simulated path: a row of paths.csv
                   cell_id, path_index, seed, terminal_pnl, spread_capture,
                   inventory_pnl, terminal_inventory, mean_abs_inventory,
                   max_abs_inventory, n_bid_fills, n_ask_fills

book_snapshot      top-of-book snapshots, separate from the sweeps
                   id, source, symbol, timestamp, bid_price, bid_size,
                   ask_price, ask_size
```

`--<` means one to many: a run has many cells and a cell has many paths. A path row does not
repeat its cell's parameters; join it to its cell on `path.cell_id = cell.id`. `gamma` is
NULL in symmetric cells and `half_spread` is NULL in A-S cells, so
`COALESCE(gamma, half_spread)` gives the knob for both.

## Worked queries and exercises

- `queries_worked.sql`: seven queries, from a plain SELECT to a window function inside a
  CTE. Each one gives the question it answers, the SQL ideas it uses and what to look for
  in the result. Run the file, then read each query next to its output.
- `exercises.sql`: six exercises, easiest first, each with a hint and the shape of the
  expected result. Copy it to `sql/my_answers.sql` and answer there. `exercises.sql` itself
  stays blank (a test checks that it holds no answers), and once `my_answers.sql` exists,
  `pytest` also checks that every statement in it runs. If the repo is public, committing
  `my_answers.sql` publishes your answers; add it to `.gitignore` to keep them private.

## SQL in ten lines

```
WITH t AS (SELECT ...)                 -- optional: name a query, then use t like a table
SELECT c.strategy, AVG(p.terminal_pnl) AS pnl   -- the columns to return (* for all)
FROM cell AS c                         -- the table to read, with a short alias
JOIN path AS p ON p.cell_id = c.id     -- add the matching rows of another table
WHERE c.informed_fraction = 0          -- keep rows that pass a test (before grouping)
GROUP BY c.strategy                    -- one row per group; COUNT, SUM, AVG, MIN, MAX
HAVING COUNT(*) > 100                  -- keep groups that pass a test (after grouping)
ORDER BY pnl DESC                      -- sort the result (ASC, smallest first, is the default)
LIMIT 5;                               -- keep only the first rows
-- Window functions, e.g. RANK() OVER (PARTITION BY x ORDER BY y), work per group but keep every row
```

SQL runs these clauses in a different order from the one they are written in: FROM and JOIN
first, then WHERE, GROUP BY, HAVING, SELECT, ORDER BY and LIMIT. That is why WHERE cannot use
a name defined in SELECT (ORDER BY can), and why a condition on an aggregate goes in HAVING.

Three traps the worked queries point out: `NULL = NULL` is not true, so compare with `IS`
where a value may be NULL; in SQLite an integer divided by an integer drops the fraction
(`200 / 199` is 1), so multiply by `1.0` first; and floating-point sums added up in a
different order can differ in their last digits.

-- The mm-sim results database: sweep results and top-of-book snapshots (SQLite).
--
-- mm_sim.store.init_schema runs this file. Every statement says IF NOT EXISTS, so running
-- it again on an existing database changes nothing.
--
-- The sweep tables nest: a run has many cells, a cell has many paths.
--
--     sweep_run --< cell --< path        (--< reads "one to many")
--
-- Conventions used throughout:
--
-- * STRICT tables. By default SQLite lets any column hold any type of value; the declared
--   type is only a preference. STRICT makes it reject a value of the wrong type instead,
--   the way most databases behave. (Needs SQLite 3.37 or newer.)
-- * "id INTEGER PRIMARY KEY" makes id an alias for SQLite's built-in row number, so every
--   new row is given the next free id automatically.
-- * NULL means "does not apply". A CHECK constraint only fails when its condition is
--   false, and a comparison with NULL gives NULL (unknown), not false. So a NULL passes a
--   check such as "gamma > 0", and NOT NULL is added wherever a value is required.
-- * Checks that involve several columns are named (CONSTRAINT name CHECK ...), so the
--   error for a bad row says which rule it broke.
-- * SQLite indexes PRIMARY KEY and UNIQUE columns, but not foreign key columns. Each
--   foreign key below is the first column of some index, so joins and cascading deletes
--   look rows up instead of scanning the whole table.
-- * Foreign keys are only enforced when a connection runs PRAGMA foreign_keys = ON (SQLite
--   leaves them off by default, for backwards compatibility). mm_sim.store.connect does.


-- One row per stored sweep.
CREATE TABLE IF NOT EXISTS sweep_run (
    id INTEGER PRIMARY KEY,
    -- When the run was stored: UTC, as 'YYYY-MM-DD HH:MM:SS' text. SQLite has no date
    -- type, and text in this format sorts in time order. datetime() returns NULL for text
    -- that is not a valid date and time, so the CHECK rejects it.
    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP CHECK (datetime(created_at) IS NOT NULL),
    -- The base seed: path i of every cell used seed + i, so this one number (with the
    -- cells' parameters) reproduces the whole run. numpy only accepts seeds >= 0.
    seed INTEGER NOT NULL CHECK (seed >= 0),
    -- Paths per cell. metrics.summarize_paths needs at least two for a standard deviation.
    n_paths INTEGER NOT NULL CHECK (n_paths >= 2),
    -- Free text, for example any market parameter that was not left at its default.
    notes TEXT
) STRICT;


-- One row per parameter cell of a run: one row of summary.csv.
CREATE TABLE IF NOT EXISTS cell (
    id INTEGER PRIMARY KEY,
    -- The run this cell belongs to. ON DELETE CASCADE: deleting a run deletes its cells
    -- (and, through path.cell_id, their paths), so no orphaned rows are left behind.
    run_id INTEGER NOT NULL REFERENCES sweep_run (id) ON DELETE CASCADE,
    -- Only the strategies the simulator knows (sweep.KNOB).
    strategy TEXT NOT NULL CHECK (strategy IN ('symmetric', 'avellaneda-stoikov')),
    -- The strategy's knob: gamma for A-S, half_spread for the symmetric baseline. The one
    -- that does not apply is NULL (see the table check at the end). Both strategies
    -- reject a knob that is not positive.
    gamma REAL CHECK (gamma > 0),
    half_spread REAL CHECK (half_spread > 0),
    -- Market parameters, with the same rules MarketParams applies.
    k REAL NOT NULL CHECK (k > 0),
    sigma REAL NOT NULL CHECK (sigma >= 0),
    informed_fraction REAL NOT NULL CHECK (informed_fraction BETWEEN 0 AND 1),
    -- From here on: the summary statistics of metrics.summarize_paths, in summary.csv order.
    n_paths INTEGER NOT NULL CHECK (n_paths >= 2),
    pnl_mean REAL NOT NULL,
    -- A standard deviation is never negative.
    pnl_std REAL NOT NULL CHECK (pnl_std >= 0),
    sharpe_like REAL,
    spread_capture_mean REAL NOT NULL,
    inventory_pnl_mean REAL NOT NULL,
    terminal_inventory_mean REAL NOT NULL,
    terminal_inventory_std REAL NOT NULL CHECK (terminal_inventory_std >= 0),
    mean_abs_inventory REAL NOT NULL CHECK (mean_abs_inventory >= 0),
    max_abs_inventory_mean REAL NOT NULL CHECK (max_abs_inventory_mean >= 0),
    fills_per_path REAL NOT NULL CHECK (fills_per_path >= 0),
    markout_horizon INTEGER NOT NULL CHECK (markout_horizon >= 1),
    markout_mean REAL,
    n_markouts INTEGER NOT NULL CHECK (n_markouts >= 0),
    -- Exactly the knob that belongs to the strategy is set, never both and never neither.
    CONSTRAINT one_knob_per_strategy CHECK (
        (strategy = 'symmetric' AND half_spread IS NOT NULL AND gamma IS NULL)
        OR (strategy = 'avellaneda-stoikov' AND gamma IS NOT NULL AND half_spread IS NULL)
    ),
    -- sharpe_like is pnl_mean / pnl_std, so it is NULL (undefined) exactly when pnl_std is 0.
    -- (x IS NULL) and (y = 0) are each 1 or 0, so "=" between them means "both or neither".
    CONSTRAINT sharpe_null_when_std_zero CHECK ((sharpe_like IS NULL) = (pnl_std = 0)),
    -- markout_mean is NULL exactly when no fill had a full markout horizon to average.
    CONSTRAINT markout_null_when_none CHECK ((markout_mean IS NULL) = (n_markouts = 0))
) STRICT;

-- At most one cell per parameter combination in a run. A plain UNIQUE constraint over
-- gamma and half_spread would not catch duplicates: SQLite treats NULLs as distinct from
-- each other, so two symmetric cells with the same half_spread (gamma NULL in both) would
-- not count as equal. COALESCE returns its first non-NULL argument, so
-- COALESCE(gamma, half_spread) is the knob that does apply. run_id comes first, so this
-- index also serves "WHERE run_id = ?" and the foreign key on run_id.
CREATE UNIQUE INDEX IF NOT EXISTS cell_parameters
    ON cell (run_id, strategy, COALESCE(gamma, half_spread), k, sigma, informed_fraction);


-- One row per simulated path: one row of paths.csv. The cell's parameters are not repeated
-- here (they are stored once, in cell); join to cell to get them.
CREATE TABLE IF NOT EXISTS path (
    -- The cell this path belongs to. Deleting the cell deletes its paths.
    cell_id INTEGER NOT NULL REFERENCES cell (id) ON DELETE CASCADE,
    -- The path's position within its cell: the "path" column of paths.csv.
    path_index INTEGER NOT NULL CHECK (path_index >= 0),
    seed INTEGER NOT NULL CHECK (seed >= 0),
    terminal_pnl REAL NOT NULL,
    spread_capture REAL NOT NULL,
    inventory_pnl REAL NOT NULL,
    terminal_inventory INTEGER NOT NULL,
    mean_abs_inventory REAL NOT NULL CHECK (mean_abs_inventory >= 0),
    max_abs_inventory INTEGER NOT NULL CHECK (max_abs_inventory >= 0),
    n_bid_fills INTEGER NOT NULL CHECK (n_bid_fills >= 0),
    n_ask_fills INTEGER NOT NULL CHECK (n_ask_fills >= 0),
    -- A path is identified by its cell and its position in that cell together: a composite
    -- primary key. Its index starts with cell_id, which covers the foreign key.
    PRIMARY KEY (cell_id, path_index),
    -- The checks below are identities of the model, so a row that breaks one is corrupt.
    -- Inventory starts at zero and every fill is for one unit:
    CONSTRAINT inventory_is_net_fills CHECK (terminal_inventory = n_bid_fills - n_ask_fills),
    -- The peak |inventory| bounds both the final |inventory| and the average |inventory|:
    CONSTRAINT peak_bounds_final_inventory CHECK (abs(terminal_inventory) <= max_abs_inventory),
    CONSTRAINT peak_bounds_mean_inventory CHECK (mean_abs_inventory <= max_abs_inventory),
    -- Terminal PnL splits into spread capture plus inventory PnL (metrics.py). The two
    -- sides are summed differently, so allow for floating-point rounding.
    CONSTRAINT pnl_is_spread_plus_inventory
        CHECK (abs(terminal_pnl - spread_capture - inventory_pnl) < 1e-6)
) STRICT;


-- One row per top-of-book snapshot: the columns of data.book.SNAPSHOT_COLUMNS, plus where
-- the snapshot came from.
CREATE TABLE IF NOT EXISTS book_snapshot (
    id INTEGER PRIMARY KEY,
    -- The data source (an exchange, a vendor, a file) and the instrument.
    source TEXT NOT NULL CHECK (length(source) > 0),
    symbol TEXT NOT NULL CHECK (length(symbol) > 0),
    -- ISO-8601 text as pandas writes it, for example '2026-01-05T10:00:01.500000'.
    -- data.book allows equal timestamps, so this is not UNIQUE; snapshots that share a
    -- timestamp keep their original order through id.
    timestamp TEXT NOT NULL CHECK (datetime(timestamp) IS NOT NULL),
    -- Prices and sizes must be positive: an empty level is not a quote.
    bid_price REAL NOT NULL CHECK (bid_price > 0),
    bid_size REAL NOT NULL CHECK (bid_size > 0),
    ask_price REAL NOT NULL CHECK (ask_price > 0),
    ask_size REAL NOT NULL CHECK (ask_size > 0),
    -- A crossed or locked book (bid >= ask) is a data error, as in data.book.validate_snapshots.
    CONSTRAINT bid_below_ask CHECK (bid_price < ask_price)
) STRICT;

-- Snapshots are read one source and symbol at a time, oldest first. This index finds them
-- without scanning the table and returns them already in time order.
CREATE INDEX IF NOT EXISTS book_snapshot_by_symbol
    ON book_snapshot (source, symbol, timestamp);

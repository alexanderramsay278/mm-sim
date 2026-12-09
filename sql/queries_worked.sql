-- Worked SQL queries on the sweep results database
--
-- Build the database first (see sql/README.md), then run all seven queries with:
--
--     python scripts/sql_shell.py results/sweeps.db sql/queries_worked.sql
--
-- They go from a plain SELECT to a window function inside a CTE. Each one says what it
-- asks, which SQL ideas it uses and what to look for in the result. The numbers quoted
-- come from the database that sql/README.md builds (seed 0, 200 paths per cell).
--
-- A database can hold several runs, and every query looks only at the latest one:
--
--     run_id = (SELECT MAX(id) FROM sweep_run)
--
-- The part in brackets is a subquery: a query inside another query. This one returns a
-- single value, the largest run id.


-- =====================================================================================
-- Q1. SELECT, WHERE, ORDER BY: the symmetric baseline's frontier
-- =====================================================================================
-- Question: with no informed flow, how do mean PnL, PnL risk and the number of fills
-- change as the symmetric baseline quotes wider?
--
-- SQL ideas:
-- - SELECT lists the columns to return and FROM names the table they come from.
-- - WHERE keeps only the rows that pass every condition joined by AND.
-- - ORDER BY sorts the result, smallest first unless you add DESC.
--
-- What to look for: mean PnL peaks at half_spread = 0.7 (69.3), close to 1/k = 0.67 (see
-- docs/DESIGN.md, Sweeps). Fills fall from 178.5 to 29.5 per path as the quotes widen,
-- while pnl_std hardly moves until the quotes are wide.
SELECT half_spread, pnl_mean, pnl_std, sharpe_like, fills_per_path
FROM cell
WHERE run_id = (SELECT MAX(id) FROM sweep_run)
  AND strategy = 'symmetric'
  AND informed_fraction = 0
ORDER BY half_spread;


-- =====================================================================================
-- Q2. JOIN, ORDER BY, LIMIT: the five worst paths
-- =====================================================================================
-- Question: which five paths ended the session with the lowest PnL, and which cells do
-- they belong to?
--
-- SQL ideas:
-- - path has no strategy column; each row points to its cell through cell_id. JOIN ... ON
--   pairs every path with the cell whose id equals its cell_id.
-- - "AS p" and "AS c" give the tables short names (aliases): p.seed is path's seed column.
-- - COALESCE returns its first argument that is not NULL. gamma is NULL in symmetric
--   cells and half_spread is NULL in A-S cells, so COALESCE(gamma, half_spread) is the
--   strategy's knob either way.
-- - ORDER BY terminal_pnl puts the worst first and LIMIT 5 keeps the first five rows.
--
-- What to look for: all five are the symmetric baseline quoting tight (0.3 or 0.5) with
-- informed flow at 0.5, and each ends holding a large inventory. Seeds 54 and 75 appear
-- twice: every cell uses the same random draws, so a bad draw hurts several cells.
SELECT c.strategy,
       COALESCE(c.gamma, c.half_spread) AS knob,
       c.informed_fraction,
       p.path_index,
       p.seed,
       p.terminal_pnl,
       p.terminal_inventory
FROM path AS p
JOIN cell AS c ON c.id = p.cell_id
WHERE c.run_id = (SELECT MAX(id) FROM sweep_run)
ORDER BY p.terminal_pnl
LIMIT 5;


-- =====================================================================================
-- Q3. GROUP BY with AVG and a standard deviation: recompute the summary from the paths
-- =====================================================================================
-- Question: does each cell's stored summary agree with its own paths? Recompute the
-- number of paths, the mean PnL and the PnL standard deviation from the path rows.
--
-- SQL ideas:
-- - GROUP BY c.id collapses the rows of each cell into one output row, and aggregate
--   functions (COUNT, SUM, AVG, MIN, MAX) summarise each group. c.strategy and the other
--   cell columns can be listed as they are because c.id is the primary key, so they hold
--   one value per group.
-- - SQLite has no standard deviation function, so build one. The variance is the mean of
--   the squares minus the square of the mean, AVG(x * x) - AVG(x) * AVG(x). Multiplying by
--   n / (n - 1) makes it the sample variance (pandas' default) and sqrt() turns it into a
--   standard deviation. This one-pass formula loses precision when the standard deviation
--   is tiny next to the mean; here it is fine.
-- - The integer trap: COUNT(*) is an integer, and in SQLite integer / integer drops the
--   fraction (200 / 199 = 1). So n / (n - 1) is written COUNT(*) * 1.0 / (COUNT(*) - 1).
-- - ORDER BY can use a column alias such as knob.
--
-- What to look for: the recomputed columns match the stored ones. Where they differ at
-- all, it is in the last digits, because the sums are done in a different order.
SELECT c.strategy,
       COALESCE(c.gamma, c.half_spread) AS knob,
       c.informed_fraction,
       COUNT(*) AS n_paths,
       AVG(p.terminal_pnl) AS pnl_mean,
       c.pnl_mean AS stored_pnl_mean,
       sqrt(
           (AVG(p.terminal_pnl * p.terminal_pnl) - AVG(p.terminal_pnl) * AVG(p.terminal_pnl))
           * (COUNT(*) * 1.0 / (COUNT(*) - 1))
       ) AS pnl_std,
       c.pnl_std AS stored_pnl_std
FROM cell AS c
JOIN path AS p ON p.cell_id = c.id
WHERE c.run_id = (SELECT MAX(id) FROM sweep_run)
GROUP BY c.id
ORDER BY c.strategy, c.informed_fraction, knob;


-- =====================================================================================
-- Q4. A window function: rank the knob values within each market
-- =====================================================================================
-- Question: within each strategy and informed fraction, which knob values give the best
-- Sharpe-like ratio?
--
-- SQL ideas:
-- - RANK() OVER (...) is a window function. Unlike GROUP BY it keeps every row, and adds
--   a value computed over a group of related rows, called the window.
-- - PARTITION BY says which rows share a window (same strategy and informed fraction);
--   the ORDER BY inside OVER says how to rank within it (highest ratio first).
-- - RANK gives tied rows the same rank. ROW_NUMBER (used in Q7) numbers rows without ties.
--
-- What to look for: A-S does best at gamma = 0.1 whatever the informed fraction. The
-- baseline's best setting moves from half_spread = 0.7 without informed flow to the
-- widest quote, 1.5, with it: wider quotes mean fewer fills, so fewer informed ones.
SELECT strategy,
       informed_fraction,
       COALESCE(gamma, half_spread) AS knob,
       sharpe_like,
       RANK() OVER (
           PARTITION BY strategy, informed_fraction
           ORDER BY sharpe_like DESC
       ) AS sharpe_rank
FROM cell
WHERE run_id = (SELECT MAX(id) FROM sweep_run)
ORDER BY strategy, informed_fraction, sharpe_rank;


-- =====================================================================================
-- Q5. A CTE and a NULL-safe self-join: what informed flow costs each cell
-- =====================================================================================
-- Question: for every cell with informed flow, how much lower is its mean PnL than that
-- of the same strategy and knob value without informed flow?
--
-- SQL ideas:
-- - WITH name AS (SELECT ...) defines a common table expression (CTE): a named query that
--   the rest of the statement can use like a table. Here "latest" holds the latest run's
--   cells and "no_informed" those of them without informed flow.
-- - Joining latest to no_informed matches each cell with its twin. A join between two
--   copies of the same table (here two CTEs built from cell) is called a self-join.
-- - NULL = NULL is not true but NULL (unknown), so "n.gamma = l.gamma" would never match
--   two symmetric cells, whose gamma is NULL. IS compares NULLs safely: NULL IS NULL is
--   true, and for other values IS works like =.
-- - Writing 100.0 rather than 100 makes the percentage a float even for integer inputs.
--
-- What to look for: informed flow lowers the mean PnL of every cell, more at 0.5 than at
-- 0.25. The baseline's tightest quote suffers most (39% lower at 0.5): it trades the
-- most, so it meets the most informed traders. A-S cells lose between 8% and 21%.
WITH latest AS (
    SELECT *
    FROM cell
    WHERE run_id = (SELECT MAX(id) FROM sweep_run)
),
no_informed AS (
    SELECT strategy, gamma, half_spread, k, sigma, pnl_mean
    FROM latest
    WHERE informed_fraction = 0
)
SELECT l.strategy,
       COALESCE(l.gamma, l.half_spread) AS knob,
       l.informed_fraction,
       n.pnl_mean AS pnl_mean_without,
       l.pnl_mean AS pnl_mean_with,
       l.pnl_mean - n.pnl_mean AS pnl_change,
       100.0 * (l.pnl_mean - n.pnl_mean) / n.pnl_mean AS pct_change
FROM latest AS l
JOIN no_informed AS n
  ON n.strategy = l.strategy
 AND n.gamma IS l.gamma
 AND n.half_spread IS l.half_spread
 AND n.k = l.k
 AND n.sigma = l.sigma
WHERE l.informed_fraction > 0
ORDER BY l.strategy, l.informed_fraction, knob;


-- =====================================================================================
-- Q6. Conditional aggregation: A-S and the baseline side by side
-- =====================================================================================
-- Question: for each informed fraction, what is the best Sharpe-like ratio, and the lowest
-- PnL standard deviation, that each strategy reaches anywhere on its grid?
--
-- SQL ideas:
-- - CASE WHEN condition THEN value END gives value where the condition holds and NULL
--   everywhere else. Aggregates skip NULLs, so
--   MAX(CASE WHEN strategy = 'symmetric' THEN sharpe_like END) is the maximum over the
--   symmetric rows only.
-- - One such column per strategy turns rows into columns (a pivot) in a single GROUP BY.
--
-- What to look for: A-S's best ratio is two to two and a half times the baseline's at
-- every informed fraction, and its lowest standard deviation is under half the
-- baseline's. Careful: each column picks its own best knob value, so one row mixes
-- different settings. Q7 compares like with like.
SELECT informed_fraction,
       MAX(CASE WHEN strategy = 'symmetric' THEN sharpe_like END) AS best_sharpe_symmetric,
       MAX(CASE WHEN strategy = 'avellaneda-stoikov' THEN sharpe_like END) AS best_sharpe_as,
       MIN(CASE WHEN strategy = 'symmetric' THEN pnl_std END) AS lowest_std_symmetric,
       MIN(CASE WHEN strategy = 'avellaneda-stoikov' THEN pnl_std END) AS lowest_std_as
FROM cell
WHERE run_id = (SELECT MAX(id) FROM sweep_run)
GROUP BY informed_fraction
ORDER BY informed_fraction;


-- =====================================================================================
-- Q7. A CTE, a self-join and ROW_NUMBER: A-S and the baseline at the same activity
-- =====================================================================================
-- Question: pair each A-S cell with the symmetric cell in the same market whose fills per
-- path are closest, and compare their PnL means and standard deviations.
--
-- SQL ideas:
-- - The self-join pairs every A-S cell (alias a) with every symmetric cell (alias s) in
--   the same market: the same k, sigma and informed fraction.
-- - ROW_NUMBER() OVER (PARTITION BY a.id ORDER BY distance) numbers each A-S cell's
--   candidates from closest to furthest, and keeping number 1 keeps the best match. This
--   is the standard way to pick the top row of each group.
-- - s.half_spread breaks ties, so the answer cannot change from one run to the next even
--   if two candidates were exactly as close.
--
-- What to look for: gamma 0.01 to 0.1 trade about as often as half_spread 0.7, and at
-- that activity A-S has about half the PnL standard deviation (6.3 against 13.7 for gamma
-- 0.1 without informed flow) for a mean about 7% lower. With informed flow, gamma 0.01
-- and 0.05 even have the higher mean. The nearest match is not always near: no symmetric
-- cell comes close to the 78 fills per path of gamma 0.5, so check the matching columns
-- (fills_as, fills_sym) before trusting a pair.
WITH latest AS (
    SELECT *
    FROM cell
    WHERE run_id = (SELECT MAX(id) FROM sweep_run)
),
pairs AS (
    SELECT a.informed_fraction,
           a.gamma,
           s.half_spread,
           a.fills_per_path AS fills_as,
           s.fills_per_path AS fills_sym,
           a.pnl_mean AS mean_as,
           s.pnl_mean AS mean_sym,
           a.pnl_std AS std_as,
           s.pnl_std AS std_sym,
           ROW_NUMBER() OVER (
               PARTITION BY a.id
               ORDER BY abs(a.fills_per_path - s.fills_per_path), s.half_spread
           ) AS closeness
    FROM latest AS a
    JOIN latest AS s
      ON s.k = a.k
     AND s.sigma = a.sigma
     AND s.informed_fraction = a.informed_fraction
    WHERE a.strategy = 'avellaneda-stoikov'
      AND s.strategy = 'symmetric'
)
SELECT informed_fraction, gamma, half_spread, fills_as, fills_sym,
       mean_as, mean_sym, std_as, std_sym
FROM pairs
WHERE closeness = 1
ORDER BY informed_fraction, gamma;

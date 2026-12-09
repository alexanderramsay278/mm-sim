-- SQL exercises on the sweep results database
--
-- Six exercises, easiest first. Work through sql/queries_worked.sql before starting:
-- every idea needed here appears there or in the hints.
--
-- Copy this file to sql/my_answers.sql and write each answer below its "Your answer"
-- line, then run them all with:
--
--     python scripts/sql_shell.py results/sweeps.db sql/my_answers.sql
--
-- Leave this file itself blank: tests/test_store.py checks that it holds no answers, and
-- that every statement in sql/my_answers.sql runs, if that file exists.
--
-- The expected result shapes are for the database that sql/README.md builds: two
-- strategies with 5 knob values each, 3 informed fractions (0, 0.25 and 0.5), so 30 cells
-- of 200 paths each. As in the worked queries, look only at the latest run:
--
--     WHERE run_id = (SELECT MAX(id) FROM sweep_run)


-- =====================================================================================
-- Exercise 1 (easy): the best cells
-- =====================================================================================
-- Question: which three cells of the latest run have the highest Sharpe-like ratio? Show
-- each cell's strategy, knob value, informed fraction and Sharpe-like ratio.
--
-- Hint: COALESCE(gamma, half_spread) gives the knob for either strategy. Sort with
-- ORDER BY ... DESC and keep the first rows with LIMIT.
--
-- Expected result: 3 rows, 4 columns (strategy, knob, informed_fraction, sharpe_like),
-- highest ratio first. The top ratio is a little over 10.
--
-- Your answer:




-- =====================================================================================
-- Exercise 2 (easy): losing sessions
-- =====================================================================================
-- Question: for each strategy, how many paths ended the session with a loss (terminal PnL
-- below zero), out of how many paths, and what percentage is that?
--
-- Hint: the strategy is in cell and the PnL is in path, so join them. COUNT(*) counts the
-- rows of each group, and SUM(CASE WHEN condition THEN 1 ELSE 0 END) counts the rows where
-- the condition holds. Watch out for integer division in the percentage.
--
-- Expected result: 2 rows (one per strategy), 4 columns (strategy, n_paths, n_losing,
-- pct_losing). n_paths is 3000 for each strategy: 15 cells of 200 paths.
--
-- Your answer:




-- =====================================================================================
-- Exercise 3 (medium): does informed flow change how often a strategy trades?
-- =====================================================================================
-- Question: for each strategy and knob value, show how many informed fractions were run
-- and the smallest and the largest fills_per_path across them. Then explain what you see
-- in a comment of one or two sentences.
--
-- Hint: GROUP BY the strategy and the knob, with COUNT, MIN and MAX. For the explanation,
-- read the "Informed flow" and "Randomness and reproducibility" sections of
-- docs/DESIGN.md, and think about where each strategy places its quotes.
--
-- Expected result: 10 rows (5 knob values for each strategy), 5 columns (strategy, knob,
-- n_fractions, min_fills, max_fills).
--
-- Your answer:




-- =====================================================================================
-- Exercise 4 (medium): walk along each frontier
-- =====================================================================================
-- Question: within each strategy and informed fraction, order the cells by knob value and
-- show how pnl_mean and pnl_std change from the previous (smaller) knob value.
--
-- Hint: LAG(column) OVER (PARTITION BY ... ORDER BY ...) is a window function that returns
-- the column's value in the previous row of the window, and NULL in the first row.
--
-- Expected result: 30 rows, 6 columns (strategy, informed_fraction, knob, pnl_mean,
-- pnl_mean_change, pnl_std_change). The first row of each of the 6 frontiers has NULL
-- changes, because it has no previous row.
--
-- Your answer:




-- =====================================================================================
-- Exercise 5 (harder): a worst-case number for each cell
-- =====================================================================================
-- Question: for each cell, find the 10th-worst terminal PnL among its 200 paths. With 200
-- paths that is the 5% quantile, a value-at-risk style figure. Show it next to the cell's
-- mean PnL.
--
-- Hint: SQLite has no percentile function, so rank the paths yourself. In a CTE, number
-- each cell's paths from worst to best with
-- ROW_NUMBER() OVER (PARTITION BY cell_id ORDER BY terminal_pnl), then keep row number 10
-- and join to cell for the strategy, knob and mean.
--
-- Expected result: 30 rows, 5 columns (strategy, knob, informed_fraction, pnl_mean,
-- pnl_5pct). Every pnl_5pct is below its cell's pnl_mean. Which strategy's 5% figure
-- sits closer to its mean?
--
-- Your answer:




-- =====================================================================================
-- Exercise 6 (hard): a paired comparison, seed by seed
-- =====================================================================================
-- Question: every cell uses the same seeds, so path i of one cell faced exactly the same
-- random draws as path i of any other cell. Compare A-S with gamma = 0.1 against the
-- symmetric baseline with half_spread = 0.7, both without informed flow, seed by seed: on
-- how many of the 200 seeds did A-S end with the higher PnL, what share of the seeds is
-- that, and what is the average PnL difference (A-S minus symmetric)?
--
-- Hint: write one CTE per cell, each selecting the seed and terminal PnL of that cell's
-- paths, then JOIN the two CTEs on seed. Count A-S's wins with SUM(CASE ...) and average
-- the difference with AVG.
--
-- Expected result: 1 row, 4 columns (n_seeds, n_as_higher, share_as_higher,
-- mean_difference), with n_seeds = 200. Check: mean_difference must equal the difference
-- between the two cells' pnl_mean in the cell table. Then think about why pairing paths
-- by seed makes this comparison less noisy than comparing two independent runs would be.
--
-- Your answer:




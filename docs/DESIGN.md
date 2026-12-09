# Design decisions

Why the simulator is built the way it is. The theory of the strategy itself (the
Avellaneda-Stoikov derivation) is deliberately not here: that goes in `THEORY.md`.

## Mid-price: arithmetic Brownian motion

`S[i+1] = S[i] + sigma * sqrt(dt) * Z[i]`, with `Z[i]` independent standard normals.

Chosen over geometric Brownian motion (GBM) for three reasons:

1. **It is the model Avellaneda and Stoikov solve.** Their closed-form quotes are derived
   for an arithmetic mid-price, so in this market the A-S strategy is the strategy the
   paper says it is, and results can be compared with Section 4 of the paper.
2. **Units.** `sigma` is in price units, the same units as the spread and the reservation
   price shift, so every term in the quoting formulas is in one unit.
3. **At this scale the difference does not matter.** With the defaults (S0 = 100,
   sigma = 2, T = 1) the session standard deviation is 2 price units, about 2% of the
   price. Hitting zero would take a 50-standard-deviation move, and GBM's log-normal skew
   is invisible over such a small range.

The cost: arithmetic BM can in principle go negative, and its volatility does not scale
with the price level, so it would be the wrong choice for long horizons or for assets
that move a lot relative to their price. Gaussian increments simulate the process exactly
at the grid points, so there is no discretisation error in the price path itself.

## Time steps and the order of events

The session `[0, T]` is split into `n_steps` steps of length `dt = T / n_steps`
(defaults: T = 1, 200 steps, dt = 0.005, as in the paper). In step `i`:

1. the strategy sees `State(t_i, mid_i, inventory)` and posts a bid and an ask;
2. each side is hit or not (see the fill model), at our quoted price;
3. the mid moves to `mid_{i+1}`: a Brownian increment plus any informed-trader impact.

So a fill happens at the mid the quote was based on, and the inventory after step `i`'s
fills is what is exposed to the move from `mid_i` to `mid_{i+1}`. This timing is what
makes the PnL decomposition in `metrics.py` exact.

## Fill model

- Market orders that would hit a quote at distance `delta` from the mid arrive at rate
  `lambda(delta) = A * exp(-k * delta)`, the A-S assumption.
- Each step, each side fills with probability `min(1, lambda(delta) * dt)`, independently.
  This is the same Bernoulli approximation the paper's own simulation uses. With the
  defaults `A * dt = 0.7`, which is not small, so it differs noticeably from the exact
  Poisson probability `1 - exp(-lambda * dt)`. Kept for comparability with the paper; it
  is a known simplification.
- Every order is for one unit and each side fills at most once per step. There is no queue
  position, no partial fill, no latency and no fee.

## Informed flow (adverse-selection tier)

Off by default (`informed_fraction = 0`), in which case the market is exactly the A-S model.

When on, the total arrival rate is unchanged, but each fill is against an informed trader
with probability `informed_fraction`. After an informed fill the mid jumps
`informed_impact` in the informed trader's direction (down if they sold to us, up if they
bought), permanently. That is the simplest model of adverse selection: the trades you get
are the ones that predict a move against you. Keeping the fill rate fixed isolates the
effect: switching informed flow on changes what happens after fills, not how many there are.

This is deliberately crude. Real informed flow is not a fixed fraction, its impact is not
a fixed size, and informed traders choose when to trade.

## Randomness and reproducibility

- Each path gets its own `numpy.random.default_rng(seed)`. All random numbers for the path
  (price shocks, fill draws, informed draws) are drawn up front in a fixed layout, so they
  depend only on the seed and never on what the strategy did.
- Path `i` of a run always uses seed `seed + i`. Every strategy and parameter set run
  with the same base seed therefore faces the same draws (common random numbers), which
  makes comparisons between them far less noisy than independent runs would be.

## Accounting

- The account starts flat: no cash, no inventory.
- PnL is mark-to-market: `cash + inventory * mid`. At the end of the session this is the
  terminal wealth the paper evaluates. It values leftover inventory at the mid, i.e. it
  ignores the cost of actually getting out of the position.

## Metrics

**PnL decomposition.** Because fills happen at the step's starting mid, terminal PnL
splits exactly into two parts (tested as an identity on simulated paths):

- *spread capture*: the sum over fills of `sign * (mid - price)`, the half-spread earned
  at the moment of each trade;
- *inventory PnL*: the sum over steps of `q[i+1] * (S[i+1] - S[i])`, the gain or loss
  from holding inventory while the mid moved.

Spread capture is what a market maker is paid for; inventory PnL is the risk it carries.
Adverse selection shows up as a negative inventory PnL on average.

**Markouts.** For a fill at step `i`, the `h`-step markout is
`sign * (S[i+h] - S[i])`: positive if the price moved our way after we traded, negative
if it moved against us. Averaged over many fills, a negative markout is the standard
measure of adverse selection. Fills with fewer than `h` steps left in the session are
dropped rather than truncated, and markouts are pooled over all fills of all paths, so
each fill counts equally. Markouts are measured from the mid, so they exclude the
half-spread earned; edge after `h` steps is half-spread plus markout.

**Sharpe-like ratio.** Mean terminal PnL divided by its standard deviation across paths.
It is a signal-to-noise ratio for one session, not an annualised Sharpe ratio.

**Inventory statistics.** Terminal inventory (mean, std), the time-average of `|q|` over
the session, and the peak `|q|` of each path, both averaged over paths. Averaging the
per-path peak, rather than taking the largest peak seen, keeps the number comparable
between runs with different numbers of paths.

**Validation.** `tests/test_sanity.py` checks the simulator against expectations worked
out from the model for the symmetric baseline (spread capture `2 n p h`, terminal
inventory variance `2 n p (1 - p)`, markout `-phi * I * (1 - p)` with informed flow).

## Sweeps

- Each strategy has one knob that trades expected PnL against inventory risk: the
  half-spread for the symmetric baseline, the risk aversion `gamma` for A-S. Sweeping the
  knob traces that strategy's risk/return frontier; the market axes (`k`, `sigma`,
  informed fraction) are crossed with every knob value.
- A-S is handed the market's true `k`, `sigma` and `T`. A real market maker has to
  estimate them, so the simulated A-S is an upper bound on what the strategy would do.
- Every cell uses the same seeds (common random numbers), so the differences between
  cells come from the parameters, not from luck.
- Output: `paths.csv` (one row per simulated path, used for the distributions) and
  `summary.csv` (one row per cell, used for the frontier and the adverse-selection plot).
- For the symmetric baseline, expected spread capture per step is proportional to
  `h * exp(-k * h)`, which peaks at `h = 1 / k` (0.67 with the default `k`). That is why
  the example frontier's mean PnL peaks near `h = 0.7`: quoting tighter earns too little
  per fill, quoting wider gets too few fills. The default half-spreads bracket that value.

## SQL store

`store.py` keeps sweep results, and top-of-book snapshots, in a SQLite database so they can
be queried with plain SQL (see `sql/README.md`). It uses only the standard library's
`sqlite3` and no ORM, so every statement is ordinary SQL that can be read and run by hand.
The tables, with the reason for each constraint, are in `schema.sql`.

- **Normalised.** A run has cells and a cell has paths. A cell's parameters are stored once,
  in `cell`, and each `path` row points to its cell instead of repeating them the way
  `paths.csv` does.
- **The database checks its own data.** The tables are STRICT, so a value of the wrong type
  is rejected instead of stored. Foreign keys reject orphaned rows (SQLite only enforces
  them when a connection asks, so `connect` does). CHECK constraints reject impossible rows:
  an unknown strategy, both knobs or neither set, and paths that break the model's own
  identities (terminal inventory = bid fills - ask fills; terminal PnL = spread capture +
  inventory PnL, up to rounding).
- **numpy integers are a trap.** `sqlite3` does not recognise `numpy.int64` and quietly
  stores it as an 8-byte blob. `save_sweep` converts every value to plain Python first, and
  a STRICT table would reject the blob anyway.
- **NULL means "does not apply".** pandas' NaN becomes NULL: the knob a strategy does not
  use, and `sharpe_like` or `markout_mean` where they are undefined. SQLite never treats two
  NULLs as equal, so "one cell per parameter combination" is enforced by a unique index on
  `COALESCE(gamma, half_spread)` rather than on the two knob columns.
- **One transaction per save, values only as parameters.** A failed save leaves nothing
  behind, and no value is ever pasted into SQL text. `read_sweep` returns exactly the
  DataFrames `run_sweep` produced (tested bit for bit, also through the CSV files).
- **Not stored.** The market parameters that are not swept (S0, A, T, n_steps, informed
  impact) are not in the CSV files either, so a run's `notes` is the place to record any
  that are not at their defaults. Individual steps and fills are not stored.
- **Snapshot timestamps** are ISO-8601 text, which sorts in time order within one source and
  symbol.

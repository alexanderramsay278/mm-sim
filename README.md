# mm-sim

Inventory-aware market making on a simulated limit order book: the Avellaneda-Stoikov
(2008) model, a symmetric baseline for it to beat, and an adverse-selection extension.
This is a simulation study of market-making mechanics. It makes no claim of alpha.

## Limitations

Read the numbers this project produces as properties of a model, not as evidence that a
strategy makes money. In particular:

- **The market is the model's own.** One asset, one dealer, a driftless Brownian mid-price
  with constant volatility, and market orders that arrive at an assumed rate
  `A * exp(-k * delta)`. There are no jumps, fat tails, volatility clustering, competing
  dealers, queue priority, tick sizes, fees or latency. Every order is one unit.
- **The strategy is told the true parameters.** Avellaneda-Stoikov quotes here use the
  market's exact `sigma`, `k` and `T`. A real market maker has to estimate them, so the
  simulated results are an upper bound. How badly misspecified parameters hurt is not
  studied here.
- **The closed form is an approximation.** Equations (29) and (30) of the paper come from
  a first-order expansion in inventory and a linearised arrival term, not from the exact
  solution. There is no inventory limit.
- **Discrete time follows the paper's shortcut.** Each side fills with probability
  `lambda * dt` per step, which is not the exact Poisson probability when `lambda * dt` is
  not small (here `A * dt = 0.7`). It is kept so the results can be compared with the
  paper's.
- **The adverse-selection extension is crude.** A fixed fraction of fills is informed and
  each is followed by a fixed-size price move. The strategy does not adjust its quotes for
  it.
- **PnL is marked at the mid.** Leftover inventory is valued at the mid-price, ignoring
  the cost of closing it.
- **The real-data tools are tested on synthetic inputs only.** The order-flow imbalance
  and cost-model fit work on hand-built snapshots. No real order-book results are
  reported.

Design choices behind the simulator are in [docs/DESIGN.md](docs/DESIGN.md), and the
model is explained in [docs/THEORY.md](docs/THEORY.md).

## What it does

- Simulates one trading session at a time: a market maker posts a bid and an ask around
  a Brownian mid-price, and market orders hit its quotes at a rate that decays
  exponentially with their distance from the mid (the Avellaneda-Stoikov fill model).
- Compares a symmetric baseline (fixed half-spread, ignores inventory) with the
  Avellaneda-Stoikov strategy, which leans its quotes against its inventory.
- Splits PnL into spread capture and inventory PnL, and measures inventory risk, fills
  and markouts.
- Optionally makes a share of the order flow informed, so fills are followed by price
  moves against the market maker (adverse selection).
- Sweeps strategy and market parameters over many seeded paths, and plots the results.
- Provides source-agnostic tools for real order-book data: order-flow imbalance and a
  half-spread plus book-slope execution cost model.

## Status

| Milestone | Scope | Status |
|---|---|---|
| M0 | Scaffold, core types, symmetric baseline | Done |
| M1 | Market model and simulator loop, informed-flow tier | Done |
| M2 | Accounting and metrics, markouts | Done |
| M3 | Avellaneda-Stoikov strategy | Done; reproduces the paper's Tables 1-3 within sampling noise |
| M4 | Parameter sweeps and plots | Done; runs both strategies |
| M5 | Real data: OFI and cost model | Source-agnostic code done; no real data loaded yet |
| M6 | CI, lint, docs | Done |

Acceptance tests for every milestone: [docs/ROADMAP.md](docs/ROADMAP.md).

## Architecture

```
            strategies/                       market.py
   symmetric | avellaneda_stoikov       mid-price, fill odds,
            Strategy.quote(state)          informed impact
                   |   ^                         |
             Quote |   | State                   |
                   v   |                         v
            +--------------------------------------------+
            | simulator.py: one session, step by step     |   accounting.py
            |   quote -> fills -> account -> mid moves    |-- cash, inventory,
            +--------------------------------------------+   mark-to-market
                   |
                   | PathResult (mid, inventory, cash, quotes, fills)
                   v
            metrics.py   PnL split, inventory and fill stats, markouts
                   |
                   v
            sweep.py     cells x N seeded paths -> paths.csv, summary.csv
                   |
                   v
            plotting.py  frontier, distributions, adverse selection

            data/ (M5, separate): snapshot schema and loader protocol -> OFI, cost model
```

| Module | Role |
|---|---|
| `types.py` | Frozen value types: `Side`, `State`, `Order`, `Quote`, `Fill` |
| `strategies/base.py` | The `Strategy` protocol: `quote(state) -> Quote` |
| `strategies/symmetric.py` | Baseline: fixed half-spread around the mid |
| `strategies/avellaneda_stoikov.py` | A-S strategy: reservation price and optimal spread (paper eqs. 29 and 30) |
| `market.py` | `MarketParams`, arrival intensity, fill probability, Brownian step, informed impact |
| `accounting.py` | `Account` (cash and inventory) and mark-to-market PnL |
| `simulator.py` | The loop: `simulate_path`, `simulate_paths`, `PathResult` |
| `metrics.py` | PnL split, inventory and fill statistics, markouts, per-cell summaries |
| `sweep.py` | `SweepConfig`, the grid of cells, `run_sweep` |
| `plotting.py` | The four standard figures |
| `data/book.py` | Snapshot schema, `BookSnapshotLoader` protocol, validation |
| `data/ofi.py` | Order-flow imbalance (Cont, Kukanov and Stoikov, 2014) |
| `data/cost_model.py` | Effective cost and the `c1 + c2 * size` fit |

## Setup

Needs Python 3.12. From the repo folder:

```
# Windows (PowerShell)
py -3.12 -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -e ".[dev]"

# macOS / Linux
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[dev]"
```

Without activating the environment, call its Python directly, for example
`.venv\Scripts\python.exe -m pytest` on Windows.

## Test and lint

```
pytest
ruff check .
ruff format --check .
```

CI runs the same three commands on every push.

## Run a sweep and make the figures

```
python scripts/run_sweep.py --strategies symmetric avellaneda-stoikov \
    --gammas 0.01 0.03 0.1 0.3 1 3 --half-spreads 0.2 0.4 0.6 0.8 1.0 1.4 2.0 \
    --informed-fractions 0 0.25 0.5 --n-paths 500 --out results/final
python scripts/make_plots.py --results results/final --informed-fraction 0 --gamma 0.1 --half-spread 0.8
```

The first command writes `paths.csv` (one row per simulated path) and `summary.csv` (one
row per parameter cell) and prints the summary. The second writes `frontier.png`,
`inventory_histograms.png`, `pnl_comparison.png` and `adverse_selection.png` into the same
folder. `results/` is not committed. Both scripts take `--help`.

## Results

Defaults: `k = 1.5`, `sigma = 2`, `T = 1`, 500 seeded paths per cell, every strategy facing
the same random draws.

![Risk/return frontier: symmetric baseline against Avellaneda-Stoikov](docs/figures/frontier.png)

Each point is one setting of a strategy's knob (half-spread `h` for the baseline, risk
aversion `gamma` for A-S). The A-S curve sits above and to the left of the baseline: for
the same mean PnL it carries far less risk. At comparable mean PnL (baseline `h = 0.8`:
66.8; A-S `gamma = 0.1`: 64.6), A-S has about half the PnL standard deviation (6.6 against
13.1) and a third of the terminal-inventory standard deviation (2.9 against 7.5). The
numbers match Tables 1 to 3 of Avellaneda and Stoikov (2008) within sampling noise. This is
a result about the model's own market, not about real markets (see Limitations).

![Terminal PnL distribution: symmetric against A-S](docs/figures/pnl-comparison.png)

![Markouts and PnL against the share of informed flow](docs/figures/adverse-selection.png)

With informed flow, fills are followed by price moves against the market maker, so mean
markouts turn negative and PnL falls for both strategies. A-S is not aware of
informed flow and still loses less here (PnL down 10.4 against 15.0 for the baseline at an
informed share of 0.5). Likely because it holds less inventory when the price moves, but
that explanation is untested. It is not a sign that A-S handles adverse selection: it does
not try to.

## Query the results with SQL

Sweep results can be stored in a SQLite database (standard-library `sqlite3`, no server) and
queried with plain SQL:

```
python scripts/run_sweep.py --strategies symmetric avellaneda-stoikov --informed-fractions 0 0.25 0.5 --n-paths 200 --out results/sql --db results/sweeps.db
python scripts/sql_shell.py results/sweeps.db sql/queries_worked.sql
```

The schema (`src/mm_sim/schema.sql`) has runs, parameter cells, per-path results and
order-book snapshots, with constraints and foreign keys. `sql/queries_worked.sql` has
seven annotated queries (joins, grouping, window functions, a CTE), each tested against
the same quantity computed in pandas. Details are in [sql/README.md](sql/README.md).

## Project layout

```
mm-sim/
  src/mm_sim/         the package (see Architecture), including schema.sql and store.py
  tests/              pytest suite, including statistical sanity checks of the simulator
  scripts/            run_sweep.py, make_plots.py, store_sweep.py, sql_shell.py
  sql/                worked queries, exercises and a guide
  docs/               ROADMAP, DESIGN, THEORY, figures/
  .github/workflows/  CI: ruff and pytest on Python 3.12
  pyproject.toml      pinned dependencies, ruff and pytest settings
```

## References

- Avellaneda, M. and Stoikov, S. (2008). High-frequency trading in a limit order book.
  *Quantitative Finance*, 8(3), 217-224.
- Cont, R., Kukanov, A. and Stoikov, S. (2014). The price impact of order book events.
  *Journal of Financial Econometrics*, 12(1), 47-88.

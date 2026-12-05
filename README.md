# mm-sim

Inventory-aware market making on a simulated limit order book: the Avellaneda-Stoikov
(2008) model, a symmetric baseline for it to beat, and an adverse-selection extension.
This is a simulation study of market-making mechanics. It makes no claim of alpha.

## Limitations

TODO (Alex): write this section in your own words and keep it first. The simulator's
modelling choices are listed in [docs/DESIGN.md](docs/DESIGN.md); section 6 of
[docs/THEORY.md](docs/THEORY.md) is where you work through the model's assumptions.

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
| M3 | Avellaneda-Stoikov strategy | Interface and acceptance tests done; maths TODO (Alex) |
| M4 | Parameter sweeps and plots | Done; runs on the baseline, A-S plugs in after M3 |
| M5 | Real data: OFI and cost model | Source-agnostic code done; data source DECISION NEEDED |
| M6 | CI, lint, docs | Done; CI first runs when the repo is pushed |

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
| `strategies/avellaneda_stoikov.py` | A-S strategy; its two maths functions are M3 |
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

The M3 acceptance tests show as `xfailed` until the A-S maths is written; see
[docs/ALEX-TODO.md](docs/ALEX-TODO.md) for how the markers work. CI runs the same three
commands on every push.

## Run a sweep and make the figures

```
python scripts/run_sweep.py --out results/example --informed-fractions 0 0.25 0.5 --n-paths 200
python scripts/make_plots.py --results results/example
```

The first command writes `paths.csv` (one row per simulated path) and `summary.csv` (one
row per parameter cell) and prints the summary; it takes a few seconds. The second writes
`frontier.png`, `inventory_histograms.png`, `pnl_comparison.png` and
`adverse_selection.png` into the same folder. `results/` is not committed. Both scripts
take `--help`. Once M3 is done, add `--strategies symmetric avellaneda-stoikov` to the
sweep.

![Risk/return frontier of the symmetric baseline](docs/figures/example-frontier-symmetric.png)

Symmetric baseline only (200 paths per half-spread, no informed flow). The A-S curve is
added when M3 is done.

## Project layout

```
mm-sim/
  src/mm_sim/         the package (see Architecture)
  tests/              pytest suite, including statistical sanity checks of the simulator
  scripts/            run_sweep.py and make_plots.py
  docs/               ROADMAP, DESIGN, THEORY (Alex), ALEX-TODO, figures/
  .github/workflows/  CI: ruff and pytest on Python 3.12
  pyproject.toml      pinned dependencies, ruff and pytest settings
```

## Interview Q&A

TODO (Alex): the questions you expect about this project, each answered in your own
words.

## References

- Avellaneda, M. and Stoikov, S. (2008). High-frequency trading in a limit order book.
  *Quantitative Finance*, 8(3), 217-224.
- Cont, R., Kukanov, A. and Stoikov, S. (2014). The price impact of order book events.
  *Journal of Financial Econometrics*, 12(1), 47-88.

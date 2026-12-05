# Roadmap

What each milestone delivers and the acceptance tests that define "done". Status as of
2026-12-05. Run everything with `pytest`; the files named below hold the tests.

| Milestone | Status |
|---|---|
| M0 Scaffold, core types, symmetric baseline | Done |
| M1 Market model and simulator loop | Done |
| M2 Accounting and metrics | Done |
| M3 Avellaneda-Stoikov strategy | Interface and tests done; maths pending (Alex) |
| M4 Parameter sweeps and plots | Done (baseline now, A-S after M3) |
| M5 Real data: OFI and cost model | Source-agnostic code done; DECISION NEEDED on the data source |
| M6 Infrastructure: CI, lint, docs | Done; CI first runs when the repo is pushed |

## M0: Scaffold, core types, symmetric baseline

Delivers: package layout, pinned dependencies, the `Side`, `State`, `Order`, `Quote` and
`Fill` types, the `Strategy` protocol and `SymmetricStrategy`.

Acceptance tests (`test_types.py`, `test_symmetric.py`):
- a quote that is crossed, locked, NaN or infinite is rejected;
- an order's distance from the mid is positive behind the mid and negative through it;
- the baseline quotes exactly `mid -/+ half_spread` whatever the inventory, rejects a
  non-positive half-spread and conforms to the `Strategy` protocol.

## M1: Market model and simulator loop

Delivers: arithmetic Brownian mid-price, arrival intensity `A * exp(-k * delta)`,
per-side Bernoulli fills, the optional informed-flow tier, cash and inventory
bookkeeping, and seeded, reproducible paths with common random numbers.

Acceptance tests (`test_market.py`, `test_accounting.py`, `test_simulator.py`):
- hand-computed intensity, fill probability (capped at 1) and Brownian step;
- hand-computed deterministic paths: both sides filling every step earns the full spread
  each step; informed sellers hitting the bid give the exact cash, inventory and PnL path;
- the recorded inventory and cash agree with the fills, which happen at our own quotes;
- the same seed reproduces a path exactly, and strategies on the same seed see the same
  mid path when informed flow is off;
- statistics on 20,000 steps: the fill rate matches the intensity model and the mid
  increments have mean 0 and standard deviation `sigma * sqrt(dt)`;
- informed flow is off by default and, when off, the impact parameter has no effect.

## M2: Accounting and metrics

Delivers: mark-to-market PnL, the exact split of PnL into spread capture and inventory
PnL, per-path and per-cell statistics (PnL mean, std and Sharpe-like ratio; inventory
mean-abs, peak and terminal; fill counts) and markouts.

Acceptance tests (`test_accounting.py`, `test_metrics.py`, `test_sanity.py`):
- hand-computed cash, inventory and PnL for small fill sequences;
- hand-computed markouts at several horizons on a path built by hand, with fills too
  close to the end of the session dropped;
- spread capture plus inventory PnL equals terminal PnL on every simulated path;
- symmetric baseline, no informed flow: mean terminal inventory about 0 with the
  random-walk standard deviation, mean PnL equal to the expected spread capture, markouts
  about 0;
- with informed flow: markouts are negative and match `-phi * I * (1 - p)`, and PnL drops
  by the predicted adverse-selection cost.

## M3: Avellaneda-Stoikov strategy

Delivers: `AvellanedaStoikovStrategy(gamma, k, sigma, T)`, which quotes symmetrically
around the reservation price. The wiring is done. `reservation_price` and
`optimal_spread` raise `NotImplementedError` until Alex writes them.

Acceptance tests (`test_avellaneda_stoikov.py`, marked strict xfail until implemented):
- reservation price: equals the mid when flat or when no time is left; below the mid
  when long and above when short, by equal and opposite amounts; its distance from the
  mid grows with inventory, gamma, sigma and time left, and depends on sigma and time
  only through `sigma**2 * t_remaining`;
- spread: positive everywhere; increasing in `sigma**2 * t_remaining`; decreasing in k;
  tends to `2 / k` as gamma tends to 0;
- the strategy's quotes straddle the reservation price symmetrically;
- a pinned numeric case computed from the published formulas;
- against the symmetric baseline on the same seeds: less than half the terminal
  inventory dispersion, lower PnL dispersion, positive mean PnL;
- the sweep harness runs the strategy, and higher gamma carries less inventory.

Already passing: protocol conformance, parameter validation, refusing to quote after `T`.

## M4: Parameter sweeps and plots

Delivers: a grid of strategy knob (half-spread or gamma) by k, sigma and informed
fraction, N seeded paths per cell, per-path and per-cell DataFrames written to CSV, and
four figures: risk/return frontier, terminal inventory histograms, terminal PnL
comparison (symmetric vs A-S) and an adverse-selection plot.

Acceptance tests (`test_sweep.py`, `test_plotting.py`, `test_scripts.py`):
- the grid has the right cells; unknown strategies are rejected; A-S gets the market's
  true k, sigma and T;
- one row per path and per cell, the same seeds in every cell, identical results on a
  rerun, and a summary row equal to a direct simulation of that cell;
- the informed-fraction axis reaches the market (markouts fall as it rises);
- each figure has the expected structure and colours and saves as a PNG; distribution
  plots refuse to mix several knob values;
- both command-line scripts run end to end and write the CSVs and PNGs.

## M5: Real data, OFI and cost model

Delivers so far (no data code): the top-of-book snapshot schema and the
`BookSnapshotLoader` protocol any loader must implement, a validator, order-flow
imbalance (Cont, Kukanov and Stoikov, 2014) and an OLS fit of
`effective cost = c1 + c2 * size`.

Acceptance tests (`test_book.py`, `test_ofi.py`, `test_cost_model.py`):
- malformed snapshots (missing columns or values, non-datetime or unsorted timestamps,
  non-positive prices or sizes, crossed or locked books) are rejected for the right reason;
- every case of the OFI definition, hand-computed on built snapshots; an unchanged book
  gives zero; per-interval sums, with empty intervals at zero;
- the cost fit recovers known c1 and c2 exactly from exact data and within sampling error
  from noisy synthetic data; unusable inputs are rejected.

Still to do once the source is chosen: a loader for it, then OFI against mid-price
changes and the c1/c2 fit on real trades and snapshots.

### DECISION NEEDED: the real-data source

Alex decides; nothing data-specific gets written until then. What the code needs:

- top-of-book snapshots (best bid and ask, with sizes) with timestamps, for OFI;
- trades with price, size and side (or the aggressor flag) plus the mid just before each
  trade, for the cost model; full depth would also allow costing hypothetical sizes by
  walking the book;
- enough history to fit over several days, and terms of use that allow publishing
  derived results in a public repo.

Candidates noted so far: Binance public data, Crypto.com, ASX. Weigh cost, licence,
granularity (tick-by-tick or sampled) and how much cleaning each needs.

## M6: Infrastructure

Delivers: pinned dependencies and ruff and pytest configuration in `pyproject.toml`, a
GitHub Actions workflow (`.github/workflows/ci.yml`: ruff lint, ruff format check and
pytest on Python 3.12), `.gitignore`, and the README with commands documented (no
Makefile).

Acceptance: `ruff check .`, `ruff format --check .` and `pytest` pass locally (pytest
shows the M3 tests as xfailed); the CI run is green once the repo is on GitHub.

## Re-aim (proposed 2026-12-05): adverse selection, markouts and a spread/slope cost model

Points the project at how a market maker actually loses money (being picked off by
informed flow) and what trading really costs (spread plus book slope):

- **M2 adds markouts.** Done: `metrics.markouts`, pooled into `markout_mean` per cell.
- **M4 adds informed-vs-noise flow tiers.** Done: `informed_fraction` and
  `informed_impact` in `MarketParams`, the `--informed-fractions` sweep axis and the
  adverse-selection figure.
- **M5 fits a c1 half-spread + c2 book-slope cost model on real order-book snapshots.**
  The fit is done and tested on synthetic data; the real-data fit waits on the decision
  above.

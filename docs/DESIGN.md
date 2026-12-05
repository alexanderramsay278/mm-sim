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

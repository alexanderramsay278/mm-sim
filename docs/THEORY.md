# Theory notes

The model this project simulates: Avellaneda and Stoikov (2008), "High-frequency trading in
a limit order book", *Quantitative Finance* 8(3), 217-224. Equation numbers below are the
paper's. Notation: `s` mid-price, `q` inventory, `t` time, `T` end of session,
`tau = T - t` time left, `sigma` volatility, `gamma` risk aversion, `delta` distance of a
quote from the mid.

## 1. Model setup

A market maker posts a bid and an ask and is paid the spread whenever a market order hits
one of them. The state is the mid-price `s`, the inventory `q` (positive means long) and
the time `t`. The controls are the two quote distances `delta_bid` and `delta_ask`.

The mid-price is a driftless Brownian motion, `dS = sigma dW` (eq. 1): it has no memory,
no average direction, and its standard deviation over a time `tau` is `sigma * sqrt(tau)`.
The market maker has no view on where the price goes.

The objective is the expected exponential utility of terminal wealth, `X_T + q_T S_T`
(eq. 13). To a first approximation this is the same as scoring a plan by

    expected profit - (gamma / 2) * variance of profit

which is the form the paper's appendix uses. `gamma` is how much the market maker dislikes
risk. Exponential utility has the convenient property that the resulting prices do not
depend on the market maker's wealth.

## 2. Reservation price

Holding `q` units for the rest of the session leaves a profit variance of
`q^2 * sigma^2 * tau` (volatility `sigma`, time `tau`, size `q`). Priced at `gamma / 2` per
unit of variance, the risk penalty is `(gamma / 2) * q^2 * sigma^2 * tau`.

The reservation price is the price at which the market maker is indifferent to taking on
one more unit. With the quadratic penalty above, buying a unit at inventory `q` adds
`(gamma / 2) sigma^2 tau (2q + 1)` of penalty, and selling one saves
`(gamma / 2) sigma^2 tau (2q - 1)`. The average of the two is

    r(s, q, t) = s - q * gamma * sigma^2 * (T - t)                         (eq. 29)

Reading it: the personal price sits below the mid when long (the market maker wants to
sell) and above it when short. The shift grows with inventory, risk aversion, volatility
and time left, and vanishes at `T`, because inventory held to the end is simply valued at
the final mid. Quotes are placed around `r`, not around `s`, which is what pulls inventory
back towards zero: a long market maker's ask becomes more attractive to buyers and its bid
less attractive to sellers.

## 3. Optimal spread

The total spread is the same for every inventory level:

    spread = gamma * sigma^2 * (T - t) + (2 / gamma) * ln(1 + gamma / k)    (eq. 30)

It has two parts:

- **Risk part, `gamma * sigma^2 * tau`.** Widens the quotes when there is still a lot of
  inventory risk to carry (high risk aversion, high volatility, lots of time left). It
  shrinks to zero at the end of the session.
- **Fill part, `(2 / gamma) * ln(1 + gamma / k)`.** The trade-off between profit per fill
  and the number of fills. As `gamma` tends to 0 it tends to `2 / k`, the spread that
  maximises expected spread income when fills fade at rate `k` (section 4).

Half of the spread goes on each side of the reservation price. Neither formula is exact:
the paper reaches them by expanding the exact optimality equation (15) in inventory and
linearising the arrival term (eq. 26).

## 4. Intensity / fill model

Market orders reach a quote at distance `delta` from the mid as a Poisson process with rate

    lambda(delta) = A * exp(-k * delta)                                     (eq. 12)

The paper derives the exponential form by combining a power-law distribution of market
order sizes with a logarithmic price impact (eqs. 9 and 11). Economically:

- `A` is the fill rate for a quote placed right at the mid. It scales with the overall
  frequency of market orders.
- `k` is how quickly fills dry up as a quote moves away from the mid. A larger `k` means a
  thinner market where wide quotes are rarely hit.

Why a spread has an optimum even with no risk aversion: expected income per unit time from
one side is `delta * A * exp(-k * delta)`. Quoting closer earns less per fill; quoting
further out earns more per fill but gets far fewer of them. The product peaks at
`delta = 1 / k`, so the best total spread without risk aversion is `2 / k`. The sweep in
`docs/figures/` shows this peak for the symmetric baseline.

## 5. Why inventory risk matters

A symmetric market maker earns the spread but ignores what it holds. A run of fills on one
side leaves it with a position that the price can move against. In the simulation this
shows up directly: at `gamma = 0.1` the inventory-aware strategy earns about 5% less mean
profit than the symmetric one using the same average spread, but the standard deviation of
its profit is roughly half and the standard deviation of its terminal inventory is about
a third. The paper's Table 1 reports the same shape, and this repo's sweep reproduces
Tables 1 to 3 within sampling noise.

The cost of controlling inventory is the fills given up by quoting off-centre: the quotes
are further from the mid on the side the market maker is trying to attract less. The
benefit is a much narrower distribution of outcomes. `gamma` sets the exchange rate between
the two, from nearly identical strategies at `gamma = 0.01` to very low risk and much lower
profit at `gamma = 1`.

## 6. Limitations

The assumptions that matter most, and what relaxing each would likely change:

- **Known parameters.** The strategy is given the true `sigma` and `k`. Estimated values
  would add error to both the reservation price and the spread.
- **Constant volatility and no jumps.** Real volatility clusters and the price jumps.
  Inventory would be riskier than `sigma^2 * tau` says, so the model understates the
  penalty, most of all around news.
- **Uninformed flow.** In the base model every order is uninformed. With informed
  traders, fills predict adverse price moves and the spread should widen. The
  adverse-selection extension in this repo measures that with markouts but does not feed
  it back into the quotes.
- **Assumed fill rates.** `A` and `k` are not estimated from data. If the true decay is not
  exponential (the paper also derives a power-law form), the optimal spread changes.
- **No frictions.** One-unit orders, no queue priority, tick size, fees or latency, and
  quotes that update continuously at no cost.
- **Approximate closed form.** First order in inventory, with no inventory limit.

"""A two-parameter execution cost model: effective cost per unit = c1 + c2 * size.

c1 is what a vanishingly small trade costs, i.e. the half-spread. c2 is how much worse
the average price gets per extra unit traded, i.e. the slope of the order book that a
larger trade walks through. Both are fitted by ordinary least squares on observed
(trade size, effective cost) pairs.
"""

import math
from dataclasses import dataclass

import numpy as np


def effective_cost(
    trade_price: float | np.ndarray, mid_before: float | np.ndarray, side: int | np.ndarray
) -> float | np.ndarray:
    """Per-unit cost of a trade measured against the mid just before it: side * (price - mid).

    `side` is +1 for a buy and -1 for a sell, so paying above the mid to buy and receiving
    below the mid to sell both count as positive costs. Works element-wise on arrays.
    """
    return side * (trade_price - mid_before)


@dataclass(frozen=True)
class CostModelFit:
    """Result of fitting cost = c1 + c2 * size."""

    c1: float  # intercept: the half-spread, the cost of a tiny trade
    c2: float  # slope: how much the per-unit cost rises with each extra unit traded
    r_squared: float  # share of the variance in costs explained by size
    n_obs: int  # number of trades used

    def predict(self, size: float | np.ndarray) -> float | np.ndarray:
        """Expected per-unit cost of a trade of this size."""
        return self.c1 + self.c2 * size


def fit_cost_model(sizes: np.ndarray, costs: np.ndarray) -> CostModelFit:
    """Ordinary least squares fit of costs = c1 + c2 * sizes.

    Uses the textbook simple-regression formulas: the slope is the covariance of size and
    cost divided by the variance of size, and the intercept makes the line pass through
    the point (mean size, mean cost).
    """
    sizes = np.asarray(sizes, dtype=float)
    costs = np.asarray(costs, dtype=float)
    if sizes.ndim != 1 or sizes.shape != costs.shape:
        raise ValueError("sizes and costs must be one-dimensional and the same length")
    if np.unique(sizes).size < 2:
        raise ValueError("need at least two different trade sizes to estimate a slope")

    size_deviation = sizes - sizes.mean()
    cost_deviation = costs - costs.mean()
    c2 = np.sum(size_deviation * cost_deviation) / np.sum(size_deviation**2)
    c1 = costs.mean() - c2 * sizes.mean()

    residuals = costs - (c1 + c2 * sizes)
    total_sum_of_squares = np.sum(cost_deviation**2)
    r_squared = (
        1 - np.sum(residuals**2) / total_sum_of_squares if total_sum_of_squares > 0 else math.nan
    )
    return CostModelFit(c1=float(c1), c2=float(c2), r_squared=float(r_squared), n_obs=len(sizes))

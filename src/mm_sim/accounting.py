"""Cash and inventory bookkeeping for the market maker."""

from dataclasses import dataclass

import numpy as np

from mm_sim.types import Fill


@dataclass
class Account:
    """Running cash and inventory. Starts flat (no cash, no inventory), as in the paper."""

    cash: float = 0.0
    inventory: int = 0

    def apply_fill(self, fill: Fill) -> None:
        """Update cash and inventory for one fill.

        A BID fill means we bought one unit at fill.price: inventory goes up by one and
        cash goes down by the price. An ASK fill is the mirror image. side.sign is +1
        for a buy and -1 for a sell, so the same two lines handle both sides.
        """
        self.inventory += fill.side.sign
        self.cash -= fill.side.sign * fill.price


def mark_to_market(
    cash: float | np.ndarray, inventory: float | np.ndarray, mid: float | np.ndarray
) -> float | np.ndarray:
    """Account value with the inventory valued at the mid: cash + inventory * mid.

    Because the account starts at zero, this is also the PnL. At the end of the session
    it is the terminal wealth X_T + q_T * S_T that Avellaneda and Stoikov evaluate. It
    ignores the cost of actually liquidating the inventory (crossing the spread), which
    is one of the model's simplifications. Works on numbers and element-wise on arrays.
    """
    return cash + inventory * mid

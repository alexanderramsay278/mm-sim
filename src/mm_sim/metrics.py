"""Metrics for simulated paths: PnL and where it came from, inventory, fills and markouts."""

import math
from collections.abc import Sequence

import numpy as np

from mm_sim.simulator import PathResult
from mm_sim.types import Side


def spread_capture(path: PathResult) -> float:
    """Edge earned at the moment of trading: the sum over fills of sign * (mid - price).

    For a bid fill that is mid - bid and for an ask fill ask - mid, i.e. the half-spread
    actually earned on each trade, measured against the mid at the time of the trade.
    """
    return float(sum(f.side.sign * (f.mid - f.price) for f in path.fills))


def inventory_pnl(path: PathResult) -> float:
    """PnL from holding inventory while the mid moved: sum of q[i+1] * (S[i+1] - S[i]).

    q[i+1] is the inventory after step i's fills, which is exactly what is exposed to the
    move from S[i] to S[i+1]. With spread_capture this splits the terminal PnL exactly:
    terminal PnL = spread_capture + inventory_pnl. Adverse selection lands in this term,
    because informed fills are followed by moves against the new inventory.
    """
    return float(np.sum(path.inventory[1:] * np.diff(path.mid)))


def markouts(path: PathResult, horizon: int) -> np.ndarray:
    """Signed mid change `horizon` steps after each fill: sign * (S[step + horizon] - S[step]).

    Positive means the price moved our way after we traded (we bought and it went up).
    Negative means it moved against us, the signature of adverse selection. Fills too close
    to the end of the session to have a full horizon are left out rather than truncated.
    """
    if horizon < 1:
        raise ValueError(f"horizon must be at least one step, got {horizon}")
    return np.array(
        [
            f.side.sign * (path.mid[f.step + horizon] - f.mid)
            for f in path.fills
            if f.step + horizon <= path.n_steps
        ]
    )


def path_metrics(path: PathResult) -> dict[str, float]:
    """Statistics for one path. Inventory averages use q[1:], the inventory held over each step."""
    abs_inventory = np.abs(path.inventory[1:])
    return {
        "terminal_pnl": float(path.pnl[-1]),
        "spread_capture": spread_capture(path),
        "inventory_pnl": inventory_pnl(path),
        "terminal_inventory": int(path.inventory[-1]),
        "mean_abs_inventory": float(abs_inventory.mean()),
        "max_abs_inventory": int(abs_inventory.max()),
        "n_bid_fills": sum(f.side is Side.BID for f in path.fills),
        "n_ask_fills": sum(f.side is Side.ASK for f in path.fills),
    }


def summarize_paths(paths: Sequence[PathResult], markout_horizon: int) -> dict[str, float]:
    """Statistics across many paths of the same strategy in the same market.

    - pnl_mean, pnl_std: mean and sample standard deviation of terminal PnL across paths.
    - sharpe_like: pnl_mean / pnl_std, a signal-to-noise ratio for one session. It is not an
      annualised Sharpe ratio and has no risk-free rate.
    - inventory: terminal inventory mean and std, the time-averaged |q| (averaged over
      paths) and the peak |q| of each path (averaged over paths).
    - markout_mean: the average markout over all fills from all paths pooled together, so
      every fill counts equally. NaN if no fill had a full horizon.
    """
    if len(paths) < 2:
        raise ValueError("need at least two paths to estimate a standard deviation")
    rows = [path_metrics(p) for p in paths]

    def column(name: str) -> np.ndarray:
        return np.array([row[name] for row in rows], dtype=float)

    pnl = column("terminal_pnl")
    pnl_std = float(pnl.std(ddof=1))
    pooled_markouts = np.concatenate([markouts(p, markout_horizon) for p in paths])
    return {
        "n_paths": len(paths),
        "pnl_mean": float(pnl.mean()),
        "pnl_std": pnl_std,
        "sharpe_like": float(pnl.mean()) / pnl_std if pnl_std > 0 else math.nan,
        "spread_capture_mean": float(column("spread_capture").mean()),
        "inventory_pnl_mean": float(column("inventory_pnl").mean()),
        "terminal_inventory_mean": float(column("terminal_inventory").mean()),
        "terminal_inventory_std": float(column("terminal_inventory").std(ddof=1)),
        "mean_abs_inventory": float(column("mean_abs_inventory").mean()),
        "max_abs_inventory_mean": float(column("max_abs_inventory").mean()),
        "fills_per_path": float((column("n_bid_fills") + column("n_ask_fills")).mean()),
        "markout_horizon": markout_horizon,
        "markout_mean": float(pooled_markouts.mean()) if len(pooled_markouts) else math.nan,
        "n_markouts": len(pooled_markouts),
    }

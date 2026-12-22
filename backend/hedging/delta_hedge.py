"""
Delta-Hedge Rebalancing Study
=============================

Standard deviation of the P&L of a short call delta-hedged under Black-Scholes,
against the rebalancing frequency and the proportional transaction cost.
Paths come from ``backend.accel.delta_hedge`` (Rust or Numba): the underlying
starts at 1, so ``K`` is a moneyness, and the seller receives the
Black-Scholes premium. Every cell reuses the same normals (daily grid,
``REBAL_STEPS_PER_YEAR`` steps a year, seed ``REBAL_SEED``), so the
differences between cells are not Monte-Carlo noise.

Without costs the mean P&L is about zero and the standard deviation grows like
``sqrt(dt)`` (Derman-Kamal: ``std ≈ sqrt(pi / 4) vega sigma / sqrt(N)``,
``N`` rebalancings). Costs lower the mean.

Author: Thomas Vaudescal
Created: 2026
"""

from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np
import pandas as pd

from backend.accel import delta_hedge_grid
from backend.utils.constants.replication import REBAL_SEED, REBAL_STEPS_PER_YEAR
from backend.utils.logging import get_logger
from backend.utils.math import bs_price

logger = get_logger(__name__)

__all__ = ["rebalancing_study"]


def rebalancing_study(
    sigma: float,
    r: float,
    T: float,
    K: float,
    freqs: Sequence[int] = (1, 5, 21),
    costs: Sequence[float] = (0.0, 0.001, 0.005),
    n_paths: int = 20_000,
) -> pd.DataFrame:
    """P&L of a delta-hedged short call per (rebalancing, cost) cell.

    Parameters
    ----------
    sigma, r, T : float
        Volatility, rate, maturity (years).
    K : float
        Strike as a moneyness (the underlying starts at 1).
    freqs : Sequence[int]
        Rebalance every this many trading days.
    costs : Sequence[float]
        Proportional cost per trade (fraction of the traded notional).
    n_paths : int
        Monte-Carlo paths.

    Returns
    -------
    pd.DataFrame
        Columns ``rebalance_every`` (days), ``rebalances_per_year``, ``cost``,
        ``premium``, ``pnl_mean``, ``pnl_std`` and ``pnl_std_pct_premium``.
    """
    if not (sigma > 0.0 and T > 0.0 and K > 0.0):
        raise ValueError(f"sigma, T and K must be positive, got {sigma}, {T}, {K}")
    if n_paths < 2:
        raise ValueError(f"n_paths must be >= 2, got {n_paths}")
    n_steps = max(1, round(REBAL_STEPS_PER_YEAR * T))
    z = np.random.default_rng(REBAL_SEED).standard_normal((n_paths, n_steps))
    premium = float(bs_price(1.0, K, T, r, sigma, True, 0.0))
    freqs_list = [int(reb) for reb in freqs]
    costs_list = [float(tc) for tc in costs]
    means, stds = delta_hedge_grid(z, T, r, sigma, K, freqs_list, costs_list, premium)
    df = math.exp(-r * T)
    rows = []
    for fi, reb in enumerate(freqs_list):
        reb_per_year = REBAL_STEPS_PER_YEAR / reb
        for ci, tc in enumerate(costs_list):
            mean_pv = df * float(means[fi, ci])
            std_pv = df * float(stds[fi, ci])
            rows.append(
                {
                    "rebalance_every": reb,
                    "rebalances_per_year": reb_per_year,
                    "cost": tc,
                    "premium": premium,
                    "pnl_mean": mean_pv,
                    "pnl_std": std_pv,
                    "pnl_std_pct_premium": (
                        std_pv / premium if premium > 0.0 else math.nan
                    ),
                }
            )
    logger.debug("rebalancing study: %d cells, %d paths", len(rows), n_paths)
    return pd.DataFrame(rows)

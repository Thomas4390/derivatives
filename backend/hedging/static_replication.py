"""
Derman-Ergener-Kani Static Replication
======================================

Static replication of the knock-in put the notes embed (the Reverse
Convertible holder sells a down-and-in put struck at the initial level), after
Derman, Ergener and Kani (1995), "Static options replication", Journal of
Derivatives 2(4).

Construction (Black-Scholes, optional continuous dividend yield ``q``)
----------------------------------------------------------------------
Spot ``S0 = DEK_SPOT``, barrier ``B < min(S0, K)``, dates ``t_i = i T / n``.
The down-and-out put ``DOP`` is replicated by the vanilla put ``P(K, T)`` plus
``n`` puts struck at the barrier, ``w_i`` units expiring at ``t_i``. A put
struck at ``B`` is worth nothing above the barrier at its expiry, so the
portfolio matches the payoff in the alive region. The ``w_i`` are solved
backward so that the portfolio is worth zero on the barrier ``S = B`` at
``t_{n-1}, ..., t_0``:

    w_{j+1} P(B, B, t_{j+1} - t_j) = -P(B, K, T - t_j) - sum_{i > j+1} w_i P(B, B, t_i - t_j)

Then ``DIP = P(K, T) - DOP`` is replicated by ``-w_i`` puts struck at the
barrier. For ``n >= 2``, this is a **signed** strip (not an all-long strip):
the final barrier put at ``t_n = T`` carries a large long position ``q_n > 0``
while the ``n - 1`` earlier maturities carry short positions ``q_i < 0`` that
offset its overshoot on the barrier, with gross notional growing like
``O(sqrt(n))`` near the ``(B, T)`` corner. When the spot touches the barrier
the strip is unwound and the vanilla put bought: the replication error is the
gap between the strip and ``P(B, K, T - t)`` on the barrier, equal to the value
of the DOP portfolio there. It is zero at the dates ``t_j`` by construction, so
it is measured on ``DEK_ERROR_POINTS_PER_INTERVAL`` points strictly inside each
interval.

The error does not vanish uniformly. Just before ``T`` the vanilla put is worth
``K - B`` on the barrier while the true DOP is worth zero there: the barrier
puts expiring at ``T`` are at the money and worth ``O(sqrt(T - t))``, so they
cannot cancel it. The DOP is discontinuous at the corner ``(S, t) = (B, T)``
and no finite strip of continuous prices removes that jump: the largest error
stays near ``K - B`` in the last interval whatever ``n``. Refining the strip
shrinks the interval where the error is large (width ``T / n``), so the error
averaged along the barrier and the price error at ``t = 0`` decrease with
``n``. This is the case study's teaching point: the static hedge of a knock-in
put is good far from maturity and fails near the corner.

Author: Thomas Vaudescal
Created: 2026
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd

from backend.engines.exotic.barrier import barrier_option_price
from backend.utils.constants.replication import DEK_ERROR_POINTS_PER_INTERVAL, DEK_SPOT
from backend.utils.logging import get_logger
from backend.utils.math import bs_price

logger = get_logger(__name__)

__all__ = ["dek_replication"]


def _put(
    spot: float,
    strike: float,
    tau: float,
    r: float,
    sigma: float,
    q: float = 0.0,
) -> float:
    return float(bs_price(spot, strike, tau, r, sigma, False, q))


def dek_replication(
    barrier: float,
    strike: float,
    T: float,
    sigma: float,
    r: float,
    n_options: int,
    *,
    spot: float = DEK_SPOT,
    q: float = 0.0,
) -> pd.DataFrame:
    """Static DEK replication of a down-and-in put (module docstring).

    Parameters
    ----------
    barrier, strike, T, sigma, r : float
        Barrier ``B < min(spot, strike)``, strike ``K``, maturity (years),
        flat Black-Scholes volatility and continuously compounded risk-free rate.
    n_options : int
        Number of staggered barrier puts expiring on the uniform grid ``t_i = i T / n``.
    spot : float, default ``DEK_SPOT``
        Initial underlying spot.
    q : float, default ``0.0``
        Continuously compounded dividend yield.

    Returns
    -------
    pd.DataFrame
        One row per barrier put of the replicating strip: ``instrument``,
        ``strike`` (the barrier), ``maturity`` (``t_i``), ``quantity`` (signed
        units, ``> 0`` = long, ``< 0`` = short) and ``barrier_error`` (largest
        absolute replication error on the barrier inside ``(t_{i-1}, t_i)``).
        ``attrs`` holds ``max_barrier_error``, ``price`` (the strip at ``t = 0``),
        ``exact_price`` (Reiner-Rubinstein, continuous monitoring),
        ``vanilla_put``, ``n_options``, ``dividend_yield`` and
        ``mean_barrier_error`` (average over the uniform time grid).
    """
    if n_options < 1:
        raise ValueError(f"n_options must be >= 1, got {n_options}")
    if not (T > 0.0 and sigma > 0.0):
        raise ValueError(f"T and sigma must be positive, got T={T}, sigma={sigma}")
    if not (math.isfinite(r) and math.isfinite(q)):
        raise ValueError(f"r and q must be finite, got r={r}, q={q}")
    if not 0.0 < barrier < min(spot, strike):
        raise ValueError(
            f"barrier must lie in (0, min(spot, strike)) = (0, {min(spot, strike)}), "
            f"got {barrier}"
        )
    times = T * np.arange(n_options + 1) / n_options
    w = np.zeros(n_options + 1)  # w[i] for the put expiring at times[i], i >= 1
    for j in range(n_options - 1, -1, -1):
        known = _put(barrier, strike, T - times[j], r, sigma, q) + sum(
            w[i] * _put(barrier, barrier, times[i] - times[j], r, sigma, q)
            for i in range(j + 2, n_options + 1)
        )
        w[j + 1] = -known / _put(barrier, barrier, times[j + 1] - times[j], r, sigma, q)
    qty = -w[1:]

    def dop_on_barrier(t: float) -> float:
        value = _put(barrier, strike, T - t, r, sigma, q)
        for i in range(1, n_options + 1):
            if times[i] > t:
                value += w[i] * _put(barrier, barrier, times[i] - t, r, sigma, q)
        return value

    frac = np.arange(1, DEK_ERROR_POINTS_PER_INTERVAL + 1) / (
        DEK_ERROR_POINTS_PER_INTERVAL + 1
    )
    grid = np.array(
        [
            [
                abs(dop_on_barrier(times[i] + f * (times[i + 1] - times[i])))
                for f in frac
            ]
            for i in range(n_options)
        ]
    )
    errors = grid.max(axis=1)
    price = float(
        sum(qt * _put(spot, barrier, t, r, sigma, q) for qt, t in zip(qty, times[1:]))
    )
    exact = float(
        barrier_option_price(spot, strike, barrier, T, r, q, sigma, False, True, False)
    )
    df = pd.DataFrame(
        {
            "instrument": [f"Put K={barrier:g}, T={t:.3f}" for t in times[1:]],
            "strike": np.full(n_options, float(barrier)),
            "maturity": times[1:],
            "quantity": qty,
            "barrier_error": errors,
        }
    )
    df.attrs.update(
        max_barrier_error=float(errors.max()),
        mean_barrier_error=float(grid.mean()),
        price=price,
        exact_price=exact,
        vanilla_put=_put(spot, strike, T, r, sigma, q),
        n_options=int(n_options),
        dividend_yield=float(q),
    )
    logger.debug(
        "DEK n=%d: price %.4f vs exact %.4f, max barrier error %.4g",
        n_options,
        price,
        exact,
        errors.max(),
    )
    return df

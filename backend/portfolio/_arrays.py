"""
Canonical Position-to-Array Conversion
======================================

Single source of truth for encoding ``PortfolioPosition`` sequences into
contiguous ``float64`` NumPy arrays for Numba/Rust kernels.

Makes the put-encoding boundary explicit via ``put_code``:

- ``put_code=-1`` (default): convention used by ``pnl.py``, ``breakeven.py``,
  ``risk_analysis.py`` (``1.0`` = call, ``-1.0`` = put).
- ``put_code=0``: convention used by ``vectorized_bs.py`` / ``greeks_surfaces.py``
  (``1.0`` = call, ``0.0`` = put).

Author: Thomas Vaudescal
Created: 2026
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Literal

import numpy as np

from backend.portfolio.positions import PortfolioPosition

__all__ = ["positions_to_arrays"]


def positions_to_arrays(
    positions: Sequence[PortfolioPosition],
    *,
    put_code: Literal[-1, 0] = -1,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Convert option positions to contiguous float64 arrays for Numba/Rust kernels.

    Parameters
    ----------
    positions : Sequence[PortfolioPosition]
        Option positions to convert.
    put_code : Literal[-1, 0], default -1
        Encoding for put options (calls are always ``1.0``):
        ``-1`` for P&L / breakeven / risk-analysis kernels,
        ``0`` for Black-Scholes / Greeks-surface kernels.

    Returns
    -------
    tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]
        ``(strikes, option_types, position_types, quantities, premiums)`` where
        ``position_types`` is ``1.0`` (long) or ``-1.0`` (short), and
        ``quantities`` holds ``abs(pos.quantity)``.
    """
    if put_code not in (-1, 0):
        raise ValueError(f"put_code must be -1 or 0, got {put_code!r}")

    put_val = float(put_code)
    n_legs = len(positions)

    strikes = np.empty(n_legs, dtype=np.float64)
    option_types = np.empty(n_legs, dtype=np.float64)
    position_types = np.empty(n_legs, dtype=np.float64)
    quantities = np.empty(n_legs, dtype=np.float64)
    premiums = np.empty(n_legs, dtype=np.float64)

    for i, pos in enumerate(positions):
        strikes[i] = pos.strike
        option_types[i] = 1.0 if pos.is_call else put_val
        position_types[i] = 1.0 if pos.is_long else -1.0
        quantities[i] = abs(pos.quantity)
        premiums[i] = pos.premium

    return strikes, option_types, position_types, quantities, premiums

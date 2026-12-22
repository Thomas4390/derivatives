"""Per-leg implied volatilities — the bridge between model premiums and BS views.

Premiums in the Simulation Explorer are model-consistent (Carr-Madan FFT for the
affine models, risk-neutral Monte-Carlo for the GARCH family). Every downstream
Black-Scholes view — the mark-to-market P&L by DTE, its breakeven curve, the
practitioner Greeks surface — must therefore be greeked and repriced at the
volatility that *reproduces those premiums*, not at a flat sigma. Otherwise the
BS view disagrees with the price actually paid, by exactly the model error: a
constant offset that makes a freshly opened position show a non-zero P&L.

Backing out one implied vol per leg is the practitioner-BS convention: the smile
is absorbed into a per-strike vol, and repricing at t=0 returns the premium by
construction.

Author: Thomas Vaudescal
"""

from __future__ import annotations

from typing import Any

import numpy as np

from backend.utils.math import implied_volatility


def per_leg_implied_vols(
    position_arrays: dict[str, Any],
    spot: float,
    rate: float,
    time_to_expiry: float,
    fallback_sigma: float,
    q: float = 0.0,
) -> np.ndarray:
    """Implied volatility of each leg, backed out from its own premium.

    Parameters
    ----------
    position_arrays : dict
        Portfolio leg arrays (``strikes``, ``option_types``, ``premiums``,
        ``exotic_metadata``).
    spot, rate, time_to_expiry, q : float
        Market state at inception — the point where each premium was struck.
    fallback_sigma : float
        Volatility kept for legs whose implied vol cannot be inverted: exotics
        (no BS inverse), and premiums outside the no-arbitrage band.

    Returns
    -------
    np.ndarray
        Shape ``(n_legs,)`` volatilities, always finite and strictly positive.
    """
    strikes = np.asarray(position_arrays.get("strikes", []), dtype=float)
    option_types = np.asarray(position_arrays.get("option_types", []), dtype=float)
    premiums = np.asarray(position_arrays.get("premiums", []), dtype=float)
    exotic_metadata = position_arrays.get("exotic_metadata", [])

    sigmas = np.full(len(strikes), float(fallback_sigma), dtype=float)
    if time_to_expiry <= 0.0:
        return sigmas

    for j in range(len(strikes)):
        meta = exotic_metadata[j] if j < len(exotic_metadata) else None
        is_exotic = bool(meta) and meta.get("instrument_class", "vanilla") != "vanilla"
        if is_exotic or j >= len(premiums):
            continue
        iv = implied_volatility(
            float(premiums[j]),
            float(spot),
            float(strikes[j]),
            float(time_to_expiry),
            float(rate),
            bool(option_types[j] == 1.0),
            float(q),
        )
        if np.isfinite(iv) and iv > 0.0:
            sigmas[j] = float(iv)

    return sigmas

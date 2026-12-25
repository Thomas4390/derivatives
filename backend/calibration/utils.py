"""
Calibration Utilities
=====================

Shared helpers for all calibrators.

Author: Thomas Vaudescal
Created: 2026
"""

from __future__ import annotations

import numpy as np

from backend.utils.math import implied_volatility
from backend.utils.math.implied_vol import implied_volatility_batch


def compute_rmse_price(model_prices: np.ndarray, market_prices: np.ndarray) -> float:
    """Root mean squared error in price space."""
    return float(np.sqrt(np.mean((model_prices - market_prices) ** 2)))


def compute_rmse_iv(model_ivs: np.ndarray, market_ivs: np.ndarray) -> float:
    """Root mean squared error in IV space (basis points)."""
    return float(np.sqrt(np.mean((model_ivs - market_ivs) ** 2)) * 10_000)


def vega_weights(
    spot: float,
    strikes: np.ndarray,
    maturities: np.ndarray,
    rate: float,
    ivs: np.ndarray,
    dividend_yield: float = 0.0,
    min_vega: float = 1e-6,
) -> np.ndarray:
    """Compute squared inverse-vega weights ``w_i ∝ 1 / vega_i^2``.

    So that ``sqrt(w_i) * (P_mod - P_mkt) ∝ (P_mod - P_mkt) / vega_i``
    matches the first-order IV error ``Δσ ≈ ΔP / Vega`` (Cont & Tankov 2004).
    Fully vectorized with NumPy broadcasting.
    """
    strikes = np.asarray(strikes, dtype=float)
    maturities = np.asarray(maturities, dtype=float)
    ivs = np.asarray(ivs, dtype=float)

    sigmas = np.where(ivs > 0, ivs, 0.2)
    sqrt_t = np.where(maturities > 0, np.sqrt(np.maximum(maturities, 1e-10)), 0.01)
    d1 = (
        np.log(spot / strikes) + (rate - dividend_yield + 0.5 * sigmas**2) * maturities
    ) / (sigmas * sqrt_t)
    pdf_d1 = np.exp(-0.5 * d1**2) / np.sqrt(2.0 * np.pi)
    vegas = spot * np.exp(-dividend_yield * maturities) * pdf_d1 * sqrt_t
    weights = 1.0 / np.maximum(vegas, float(min_vega)) ** 2
    # Normalize so weights sum to number of observations
    weights *= len(weights) / np.sum(weights)
    return weights


def model_prices_to_ivs(
    model_prices: np.ndarray,
    spot: float,
    strikes: np.ndarray,
    maturities: np.ndarray,
    rate: float,
    is_calls: np.ndarray,
    dividend_yield: float = 0.0,
) -> np.ndarray:
    """Convert model prices to implied volatilities (NaN where no root).

    One batched call (Rust or parallel Numba) instead of a Python loop of
    scalar inversions: the calibration app re-runs this per animation frame.
    """
    if len(model_prices) == 0:
        return np.full(0, np.nan)
    return implied_volatility_batch(
        np.asarray(model_prices, dtype=np.float64),
        spot,
        np.asarray(strikes, dtype=np.float64),
        np.asarray(maturities, dtype=np.float64),
        rate,
        np.asarray(is_calls, dtype=bool),
        dividend_yield,
    )


def get_atm_iv(market_data) -> float:
    """Extract ATM implied volatility from market data.

    Returns the IV of the quote closest to ATM (strike ≈ spot).
    Falls back to 0.20 if no IV available.
    """
    spot = market_data.spot
    best_quote = min(market_data.quotes, key=lambda q: abs(q.strike - spot))
    quoted = best_quote.implied_vol
    if quoted is not None and np.isfinite(quoted) and quoted > 0.0:
        return quoted
    # Compute IV from price (implied_volatility returns nan on failure or a
    # no-arbitrage violation — fall back to the documented 0.20 default).
    try:
        iv = implied_volatility(
            price=best_quote.market_price,
            spot=spot,
            strike=best_quote.strike,
            time_to_expiry=best_quote.maturity,
            rate=market_data.rate,
            is_call=best_quote.is_call,
            dividend_yield=market_data.dividend_yield,
        )
    except (ValueError, RuntimeError):
        return 0.20
    return iv if (np.isfinite(iv) and iv > 0.0) else 0.20

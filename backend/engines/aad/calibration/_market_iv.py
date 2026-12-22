"""
JAX-traceable market data for differentiable calibration
========================================================

The ``MarketIVData`` NamedTuple carrier and its two factory builders, which
pre-compute Black-Scholes market prices and 1/vega weights from market implied
vols. Shared by the Heston and Bates differentiable calibrators.

Author: Thomas Vaudescal
Created: 2026
"""

from __future__ import annotations

from typing import Any, NamedTuple

import backend.engines.aad._jax_config as _jax_cfg  # noqa: F401 -- ensures x64
import jax
import jax.numpy as jnp
import numpy as np

from backend.engines.aad.calibration._bs_jax import _bs_price_numpy, _bs_vega_numpy
from backend.utils.logging import get_logger

_logger = get_logger(__name__)


class MarketIVData(NamedTuple):
    """JAX-traceable market data for calibration.

    All arrays are JAX arrays. Scalar fields (spot, rate, dividend_yield)
    are Python floats captured as constants in the JAX trace.

    Attributes
    ----------
    strikes : jax.Array
        Strike prices, shape (n_quotes,).
    maturities : jax.Array
        Times to maturity, shape (n_quotes,).
    market_ivs : jax.Array
        Market implied volatilities, shape (n_quotes,).
    market_prices : jax.Array
        Market option prices (pre-computed from IVs via BS), shape (n_quotes,).
    is_calls : jax.Array
        Boolean array, shape (n_quotes,).
    vega_weights : jax.Array
        1/vega weights for residuals, shape (n_quotes,).
    spot : float
        Current spot price.
    rate : float
        Risk-free rate.
    dividend_yield : float
        Continuous dividend yield.
    """

    strikes: jax.Array
    maturities: jax.Array
    market_ivs: jax.Array
    market_prices: jax.Array
    is_calls: jax.Array
    vega_weights: jax.Array
    spot: float
    rate: float
    dividend_yield: float


def market_iv_data_from_arrays(
    strikes: np.ndarray,
    maturities: np.ndarray,
    market_ivs: np.ndarray,
    is_calls: np.ndarray,
    spot: float,
    rate: float,
    dividend_yield: float = 0.0,
) -> MarketIVData:
    """Create MarketIVData from NumPy arrays.

    Pre-computes BS prices and vega weights from market IVs.
    """
    n = len(strikes)
    market_prices = np.zeros(n)
    vega_weights = np.ones(n)

    for i in range(n):
        sigma = max(market_ivs[i], 0.01)
        T = max(maturities[i], 1e-4)
        market_prices[i] = _bs_price_numpy(
            spot,
            strikes[i],
            T,
            rate,
            dividend_yield,
            sigma,
            bool(is_calls[i]),
        )
        vega = _bs_vega_numpy(spot, strikes[i], T, rate, dividend_yield, sigma)
        vega_weights[i] = 1.0 / max(vega, 1e-6)

    # Normalize weights
    vega_weights *= n / np.sum(vega_weights)

    return MarketIVData(
        strikes=jnp.array(strikes, dtype=jnp.float64),
        maturities=jnp.array(maturities, dtype=jnp.float64),
        market_ivs=jnp.array(market_ivs, dtype=jnp.float64),
        market_prices=jnp.array(market_prices, dtype=jnp.float64),
        is_calls=jnp.array(is_calls, dtype=jnp.bool_),
        vega_weights=jnp.array(vega_weights, dtype=jnp.float64),
        spot=float(spot),
        rate=float(rate),
        dividend_yield=float(dividend_yield),
    )


def market_iv_data_from_option_market_data(omd: Any) -> MarketIVData:
    """Convert existing OptionMarketData to JAX-friendly MarketIVData.

    Parameters
    ----------
    omd : OptionMarketData
        Existing market data from backend.calibration.market_data.

    Returns
    -------
    MarketIVData
    """
    strikes = np.array([q.strike for q in omd.quotes])
    maturities = np.array([q.maturity for q in omd.quotes])
    is_calls = np.array([q.is_call for q in omd.quotes])
    missing = [i for i, q in enumerate(omd.quotes) if q.implied_vol is None]
    if missing:
        _logger.warning(
            "Missing implied vols for %d quote(s), defaulting to 0.20: indices %s",
            len(missing),
            missing[:5],
        )
    market_ivs = np.array(
        [q.implied_vol if q.implied_vol is not None else 0.20 for q in omd.quotes]
    )

    return market_iv_data_from_arrays(
        strikes,
        maturities,
        market_ivs,
        is_calls,
        spot=omd.spot,
        rate=omd.rate,
        dividend_yield=omd.dividend_yield,
    )

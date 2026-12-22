"""
Differentiable Black-Scholes helpers (NumPy + JAX)
==================================================

Black-Scholes price/vega in two flavours used by the differentiable calibrators:

- NumPy variants (``_bs_price_numpy``/``_bs_vega_numpy``) for one-shot
  pre-computation of market prices and 1/vega weights. ``_bs_price_numpy``
  delegates to the canonical ``utils.math.bs_price``.
- JAX-differentiable variants (``_bs_price_jax``/``_bs_vega_jax``) required for
  ``jax.grad`` to flow through the IV -> price map inside the calibration graph.

``_bs_price_jax`` is a *legitimate* duplicate of ``utils.math.bs_price``: it must
be built on ``jax.numpy``/``jax.scipy`` for autodiff and is intentionally NOT
consolidated into the canonical NumPy/Numba implementation.

Author: Thomas Vaudescal
Created: 2026
"""

from __future__ import annotations

import backend.engines.aad._jax_config as _jax_cfg  # noqa: F401 -- ensures x64
import jax
import jax.numpy as jnp
import jax.scipy.stats as jstats
import numpy as np
from scipy.stats import norm

from backend.utils.math import bs_price as _bs_price_canonical


def _bs_price_numpy(
    spot: float,
    strike: float,
    T: float,
    r: float,
    q: float,
    sigma: float,
    is_call: bool,
) -> float:
    """Black-Scholes price (NumPy, for pre-computation only).  Delegates to canonical ``bs_price``."""
    return _bs_price_canonical(spot, strike, T, r, sigma, is_call, q)


def _bs_vega_numpy(
    spot: float,
    strike: float,
    T: float,
    r: float,
    q: float,
    sigma: float,
) -> float:
    """Black-Scholes vega (NumPy, for pre-computation only)."""
    sqrt_t = np.sqrt(T)
    d1 = (np.log(spot / strike) + (r - q + 0.5 * sigma**2) * T) / (sigma * sqrt_t)
    return spot * np.exp(-q * T) * norm.pdf(d1) * sqrt_t


def _bs_price_jax(
    spot: float,
    strikes: jax.Array,
    maturities: jax.Array,
    rate: float,
    dividend_yield: float,
    ivs: jax.Array,
    is_calls: jax.Array,
) -> jax.Array:
    """JAX-differentiable vectorized Black-Scholes pricing.

    This is a legitimate duplicate of ``utils.math.bs_price``: JAX requires
    its own implementation built on ``jax.numpy`` and ``jax.scipy`` for
    automatic differentiation through the calibration graph.

    All inputs and outputs are JAX arrays, enabling ``jax.grad`` to
    propagate through the IV -> price mapping inside the pipeline.

    Parameters
    ----------
    spot : float
        Current spot price (scalar).
    strikes : jax.Array
        Strike prices, shape ``(n,)``.
    maturities : jax.Array
        Times to maturity, shape ``(n,)``.
    rate : float
        Risk-free rate (scalar).
    dividend_yield : float
        Continuous dividend yield (scalar).
    ivs : jax.Array
        Implied volatilities, shape ``(n,)``.
    is_calls : jax.Array
        Boolean array, shape ``(n,)``.  True for calls, False for puts.

    Returns
    -------
    jax.Array
        Option prices, shape ``(n,)``.
    """
    sigma = jnp.maximum(ivs, 1e-8)
    T = jnp.maximum(maturities, 1e-8)
    sqrt_t = jnp.sqrt(T)
    d1 = (jnp.log(spot / strikes) + (rate - dividend_yield + 0.5 * sigma**2) * T) / (
        sigma * sqrt_t
    )
    d2 = d1 - sigma * sqrt_t
    df_q = jnp.exp(-dividend_yield * T)
    df_r = jnp.exp(-rate * T)
    call_price = spot * df_q * jstats.norm.cdf(d1) - strikes * df_r * jstats.norm.cdf(
        d2
    )
    put_price = strikes * df_r * jstats.norm.cdf(-d2) - spot * df_q * jstats.norm.cdf(
        -d1
    )
    return jnp.where(is_calls, call_price, put_price)


def _bs_vega_jax(
    spot: float,
    strikes: jax.Array,
    maturities: jax.Array,
    rate: float,
    dividend_yield: float,
    ivs: jax.Array,
) -> jax.Array:
    """JAX-differentiable vectorized Black-Scholes vega.

    Parameters
    ----------
    spot, strikes, maturities, rate, dividend_yield, ivs :
        Same as ``_bs_price_jax``.

    Returns
    -------
    jax.Array
        Vega values, shape ``(n,)``.
    """
    sigma = jnp.maximum(ivs, 1e-8)
    T = jnp.maximum(maturities, 1e-8)
    sqrt_t = jnp.sqrt(T)
    d1 = (jnp.log(spot / strikes) + (rate - dividend_yield + 0.5 * sigma**2) * T) / (
        sigma * sqrt_t
    )
    return spot * jnp.exp(-dividend_yield * T) * jstats.norm.pdf(d1) * sqrt_t

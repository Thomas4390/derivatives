"""
End-to-End Differentiable Pipeline
====================================

Assembles the full calibration-in-the-graph pipeline:
    market IVs -> calibrate Heston (implicit diff) -> price exotic (MC + AAD) -> V

jax.grad(full_pipeline) gives all hedging Greeks in ONE reverse pass:
    - bucketed vega: dV/d(sigma_impl(K_i, T_j))
    - total delta: dV/dS (including recalibration effect)
    - total rho: dV/dr
    - dividend sensitivity: dV/dq

References:
    Henrard (2011). AAD: Calibration and Implicit Function Theorem.
    Savine (2018). Modern Computational Finance: AAD.

Author: Thomas Vaudescal
Created: 2026
"""

from __future__ import annotations

from typing import Any, Callable

import jax
import backend.engines.aad._jax_config as _jax_cfg  # noqa: F401 -- ensures x64

import jax.numpy as jnp
import numpy as np

from backend.engines.aad.calibration.calibrator import (
    DifferentiableHestonCalibrator,
    MarketIVData,
    _bs_price_jax,
    _bs_vega_jax,
)


# =============================================================================
# Exotic Pricer Factory
# =============================================================================


def make_heston_vanilla_pricer(
    strike: float,
    maturity: float,
    is_call: bool = True,
    n_paths: int = 100_000,
    n_steps: int = 50,
    seed: int = 42,
) -> Callable:
    """Create a JIT-compiled vanilla pricer for use in the pipeline.

    The pricer takes calibrated Heston params as explicit arguments
    (not closure-captured) so jax.grad flows through them.

    Parameters
    ----------
    strike : float
        Option strike price.
    maturity : float
        Time to maturity.
    is_call : bool
        True for call, False for put.
    n_paths : int
        Number of MC paths.
    n_steps : int
        Number of time steps.
    seed : int
        RNG seed.

    Returns
    -------
    Callable
        Function (theta_star, spot, rate, q) -> price
    """
    from backend.engines.aad.heston_simulator import simulate_heston

    key = jax.random.PRNGKey(seed)
    K = strike
    T = maturity

    @jax.jit
    def pricer(theta_star: jax.Array, spot: float, rate: float, q: float) -> jax.Array:
        v0, kappa, theta, alpha, rho = (
            theta_star[0],
            theta_star[1],
            theta_star[2],
            theta_star[3],
            theta_star[4],
        )
        spot_paths, _ = simulate_heston(
            key,
            spot,
            v0,
            rate,
            q,
            kappa,
            theta,
            alpha,
            rho,
            T,
            n_steps,
            n_paths,
        )
        S_T = spot_paths[:, -1]
        if is_call:
            payoffs = jnp.maximum(S_T - K, 0.0)
        else:
            payoffs = jnp.maximum(K - S_T, 0.0)
        return jnp.exp(-rate * T) * jnp.mean(payoffs)

    return pricer


def make_heston_exotic_pricer(
    payoff_fn: Callable,
    maturity: float,
    path_dependent: bool = True,
    n_paths: int = 100_000,
    n_steps: int = 50,
    seed: int = 42,
) -> Callable:
    """Create a JIT-compiled exotic pricer for use in the pipeline.

    Parameters
    ----------
    payoff_fn : Callable
        Payoff function. If path_dependent, takes full paths (n_paths, n_steps+1).
        Otherwise, takes terminal values S_T (n_paths,).
    maturity : float
        Time to maturity.
    path_dependent : bool
        Whether payoff depends on full paths.
    n_paths, n_steps, seed : int
        MC configuration.

    Returns
    -------
    Callable
        Function (theta_star, spot, rate, q) -> price
    """
    from backend.engines.aad.heston_simulator import simulate_heston

    key = jax.random.PRNGKey(seed)
    T = maturity

    @jax.jit
    def pricer(theta_star: jax.Array, spot: float, rate: float, q: float) -> jax.Array:
        v0, kappa, theta, alpha, rho = (
            theta_star[0],
            theta_star[1],
            theta_star[2],
            theta_star[3],
            theta_star[4],
        )
        spot_paths, _ = simulate_heston(
            key,
            spot,
            v0,
            rate,
            q,
            kappa,
            theta,
            alpha,
            rho,
            T,
            n_steps,
            n_paths,
        )
        if path_dependent:
            payoffs = payoff_fn(spot_paths)
        else:
            payoffs = payoff_fn(spot_paths[:, -1])
        return jnp.exp(-rate * T) * jnp.mean(payoffs)

    return pricer


# =============================================================================
# End-to-End Pipeline
# =============================================================================


def full_pipeline(
    market_ivs: jnp.ndarray,
    strikes: jnp.ndarray,
    maturities: jnp.ndarray,
    is_calls: jnp.ndarray,
    spot: float,
    rate: float,
    dividend_yield: float,
    exotic_pricer_fn: Callable,
    vega_weights: jnp.ndarray | None = None,
    market_prices: jnp.ndarray | None = None,
    calibrator_config: dict | None = None,
    theta_init: jnp.ndarray | None = None,
) -> float:
    """End-to-end differentiable pipeline.

    market IVs -> BS prices (JAX) -> calibrate Heston -> price exotic -> scalar price.

    ``market_prices`` and ``vega_weights`` are computed **inside** the JAX
    trace from ``market_ivs`` via a differentiable Black-Scholes pricer so
    that ``jax.grad`` with respect to ``market_ivs`` yields non-zero
    bucketed vega.  Pre-computed values passed as arguments are ignored
    when the internal JAX BS path is used (the arguments are kept for
    backward compatibility but have no effect on the traced computation).

    jax.grad(full_pipeline, argnums=(0, 4, 5, 6)) gives:
        - dV/d(market_ivs):      bucketed vega (n_quotes,)
        - dV/d(spot):            total delta (with recalibration)
        - dV/d(rate):            total rho
        - dV/d(dividend_yield):  dividend sensitivity

    Parameters
    ----------
    market_ivs : jnp.ndarray
        Market implied volatilities, shape (n_quotes,).
    strikes, maturities, is_calls : jnp.ndarray
        Quote grid (constants, not differentiated).
    spot, rate, dividend_yield : float
        Market observables (differentiable).
    exotic_pricer_fn : Callable
        Function (theta_star, spot, rate, q) -> price.
    vega_weights : jnp.ndarray or None
        Legacy argument, kept for backward compatibility.
        Vega weights are now computed inside the trace from ``market_ivs``.
    market_prices : jnp.ndarray or None
        Legacy argument, kept for backward compatibility.
        Market prices are now computed inside the trace from ``market_ivs``.
    calibrator_config : dict, optional
        Override calibrator defaults.
    theta_init : jnp.ndarray, optional
        Initial Heston parameters for calibration.

    Returns
    -------
    float
        Exotic option price.
    """
    config = calibrator_config or {}
    calibrator = DifferentiableHestonCalibrator(**config)

    # ---- Compute market_prices inside the JAX trace (differentiable) ----
    traced_prices = _bs_price_jax(
        spot,
        strikes,
        maturities,
        rate,
        dividend_yield,
        market_ivs,
        is_calls,
    )

    # ---- Compute vega_weights inside the JAX trace ----
    raw_vega = _bs_vega_jax(spot, strikes, maturities, rate, dividend_yield, market_ivs)
    inv_vega = 1.0 / jnp.maximum(raw_vega, 1e-6)
    n_quotes = market_ivs.shape[0]
    traced_weights = inv_vega * (n_quotes / jnp.sum(inv_vega))

    # Pack market data for calibrator
    market_data = MarketIVData(
        strikes=strikes,
        maturities=maturities,
        market_ivs=market_ivs,
        market_prices=traced_prices,
        is_calls=is_calls,
        vega_weights=traced_weights,
        spot=spot,
        rate=rate,
        dividend_yield=dividend_yield,
    )

    # Step 1: Calibrate (implicit diff attached)
    theta_star = calibrator.calibrate(market_data, theta_init=theta_init)

    # Step 2: Price exotic (AAD through MC)
    price = exotic_pricer_fn(theta_star, spot, rate, dividend_yield)

    return price


def pipeline_greeks(
    market_ivs: jnp.ndarray,
    strikes: jnp.ndarray,
    maturities: jnp.ndarray,
    is_calls: jnp.ndarray,
    spot: float,
    rate: float,
    dividend_yield: float,
    exotic_pricer_fn: Callable,
    vega_weights: jnp.ndarray | None = None,
    market_prices: jnp.ndarray | None = None,
    calibrator_config: dict | None = None,
    theta_init: jnp.ndarray | None = None,
) -> dict[str, Any]:
    """Compute all hedging Greeks in one reverse pass.

    Returns
    -------
    dict with keys:
        - "price": float
        - "bucketed_vega": jnp.ndarray, shape (n_quotes,)
        - "total_delta": float
        - "total_rho": float
        - "total_div_sens": float
    """
    # Price + all first-order Greeks in one reverse pass
    val_and_grad_fn = jax.value_and_grad(
        full_pipeline,
        argnums=(0, 4, 5, 6),
    )
    price, (bucketed_vega, total_delta, total_rho, total_div_sens) = val_and_grad_fn(
        market_ivs,
        strikes,
        maturities,
        is_calls,
        spot,
        rate,
        dividend_yield,
        exotic_pricer_fn,
        vega_weights,
        market_prices,
        calibrator_config,
        theta_init,
    )

    # Gamma via bump-on-AAD delta
    delta_fn = jax.grad(full_pipeline, argnums=4)
    h = spot * 0.001
    delta_up = delta_fn(
        market_ivs,
        strikes,
        maturities,
        is_calls,
        spot + h,
        rate,
        dividend_yield,
        exotic_pricer_fn,
        vega_weights,
        market_prices,
        calibrator_config,
        theta_init,
    )
    delta_dn = delta_fn(
        market_ivs,
        strikes,
        maturities,
        is_calls,
        spot - h,
        rate,
        dividend_yield,
        exotic_pricer_fn,
        vega_weights,
        market_prices,
        calibrator_config,
        theta_init,
    )
    gamma = (delta_up - delta_dn) / (2.0 * h)

    return {
        "price": float(price),
        "bucketed_vega": bucketed_vega,
        "total_delta": float(total_delta),
        "total_rho": float(total_rho),
        "total_div_sens": float(total_div_sens),
        "gamma": float(gamma),
    }


if __name__ == "__main__":
    print("=" * 50)
    print("End-to-End Pipeline Smoke Test")
    print("=" * 50)

    from backend.engines.aad.calibration.cos_pricer import cos_price_call

    # Market data: synthetic Heston surface
    true_params = jnp.array([0.04, 2.0, 0.04, 0.3, -0.7])
    strikes_np = np.array([90.0, 95.0, 100.0, 105.0, 110.0])
    maturities_np = np.array([0.25, 0.25, 0.25, 0.25, 0.25])
    is_calls_np = np.array([True, True, True, True, True])
    spot_val = 100.0
    rate_val = 0.05
    q_val = 0.0

    # Generate synthetic market prices (for reference only)
    true_prices = cos_price_call(
        jnp.array(strikes_np),
        0.25,
        spot_val,
        rate_val,
        q_val,
        0.04,
        2.0,
        0.04,
        0.3,
        -0.7,
    )

    # Approximate IVs
    market_ivs_np = np.full(len(strikes_np), 0.20)

    # Create vanilla call pricer as "exotic"
    vanilla_pricer = make_heston_vanilla_pricer(
        strike=100.0,
        maturity=0.25,
        is_call=True,
        n_paths=30_000,
        n_steps=50,
        seed=42,
    )

    # Run pipeline (vega_weights and market_prices computed inside the trace)
    price = full_pipeline(
        jnp.array(market_ivs_np),
        jnp.array(strikes_np),
        jnp.array(maturities_np),
        jnp.array(is_calls_np),
        spot_val,
        rate_val,
        q_val,
        vanilla_pricer,
        calibrator_config={"max_iter": 50, "feller_penalty_weight": 5.0},
    )
    print(f"  Pipeline price: {price:.6f}")
    print(f"  COS reference:  {float(true_prices[2]):.6f}")
    assert np.isfinite(price) and price > 0, f"Price not valid: {price}"

    print("\n  Smoke test completed")

"""
Smoothing Primitives
====================

Smooth approximations for discontinuous payoff components.
Used in the backward pass (custom_vjp) to produce unbiased Greeks.

References
----------
- Sigmoid: Analogue of Gumbel-Softmax trick for indicators.
- Vibrato: Giles (2008), conditioning on t_{k-1}.
- LRM: Glasserman (2003), likelihood ratio method.

Author: Thomas Vaudescal
Created: 2026
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
from jax.scipy.stats import norm


def smooth_indicator(S: jax.Array, B: float, eps: float = 0.02) -> jax.Array:
    """Smooth approximation of 1_{S>B} using normal CDF.

    1_{S>B} -> Phi(ln(S/B) / eps)
    """
    return norm.cdf(jnp.log(S / B) / eps)


def vibrato_barrier(
    S_prev: jax.Array, B: float, r: float, q: float, sigma: float, dt: float
) -> jax.Array:
    """Vibrato MC: analytical conditioning on previous step.

    E[1_{S_t > B} | S_{t-1}] = Phi(d)
    where d = (ln(S_prev/B) + (r - q - sigma^2/2)*dt) / (sigma*sqrt(dt))
    """
    d = (jnp.log(S_prev / B) + (r - q - 0.5 * sigma**2) * dt) / (sigma * jnp.sqrt(dt))
    return norm.cdf(d)


def lrm_delta(
    payoff_values: jax.Array,
    S0: float,
    S_T: jax.Array,
    r: float,
    q: float,
    sigma: float,
    T: float,
) -> float:
    """Likelihood Ratio Method for Delta.

    For GBM with dividend yield q:
        d(ln f)/dS0 = (ln(S_T/S0) - (r - q - sigma^2/2)*T) / (S0 * sigma^2 * T)
    """
    log_return = jnp.log(S_T / S0)
    score = (log_return - (r - q - 0.5 * sigma**2) * T) / (S0 * sigma**2 * T)
    return float(jnp.exp(-r * T) * jnp.mean(payoff_values * score))


def lrm_vega(
    payoff_values: jax.Array,
    S0: float,
    S_T: jax.Array,
    r: float,
    q: float,
    sigma: float,
    T: float,
) -> float:
    """Likelihood Ratio Method for Vega.

    Score function for sigma under GBM lognormal density with dividend q:
        d(ln f)/d(sigma) = ((ln(S_T/S0) - mu*T)^2 / (sigma^3 * T))
                           - (ln(S_T/S0) - mu*T) / sigma - 1/sigma
    where mu = r - q - sigma^2/2.
    """
    log_return = jnp.log(S_T / S0)
    mu_T = (r - q - 0.5 * sigma**2) * T
    residual = log_return - mu_T
    score = residual**2 / (sigma**3 * T) - residual / sigma - 1.0 / sigma
    return float(jnp.exp(-r * T) * jnp.mean(payoff_values * score))


# =============================================================================
# Smoke Test
# =============================================================================

if __name__ == "__main__":
    print("=" * 50)
    print("Smoothing Primitives Smoke Test")
    print("=" * 50)

    # --- smooth_indicator ---
    print("\nTest 1: smooth_indicator")
    S = jnp.array([95.0, 100.0, 105.0])
    B = 100.0
    result = smooth_indicator(S, B)
    print(f"  smooth_indicator({S}, {B}): {result}")
    # S[2]=105 > B -> should be close to 1; S[0]=95 < B -> should be close to 0
    assert float(result[2]) > 0.9, f"105 > 100: expected ~1, got {float(result[2])}"
    assert float(result[0]) < 0.1, f"95 < 100: expected ~0, got {float(result[0])}"
    # Midpoint S=B gives 0.5 (CDF at 0)
    assert abs(float(result[1]) - 0.5) < 1e-5, (
        f"ATM: expected 0.5, got {float(result[1])}"
    )

    # --- smooth_indicator: default eps gives smooth transitions ---
    print("\nTest 2: smooth_indicator monotonicity")
    S_range = jnp.array([80.0, 90.0, 100.0, 110.0, 120.0])
    res_range = smooth_indicator(S_range, B)
    print(f"  smooth_indicator at {S_range}: {res_range}")
    for i in range(len(res_range) - 1):
        assert float(res_range[i]) <= float(res_range[i + 1]), (
            "smooth_indicator must be monotonically non-decreasing"
        )

    # --- vibrato_barrier ---
    print("\nTest 3: vibrato_barrier")
    S_prev = jnp.array([90.0, 100.0, 110.0])
    r, sigma, dt = 0.05, 0.2, 1.0 / 52
    q_div = 0.0
    res_vib = vibrato_barrier(S_prev, B, r, q_div, sigma, dt)
    print(f"  vibrato_barrier(S_prev={S_prev}, B={B}): {res_vib}")
    # S_prev < B -> P(S_t > B) < 0.5; S_prev > B -> P(S_t > B) > 0.5
    assert float(res_vib[0]) < 0.5, (
        f"S_prev=90 < B=100: expected <0.5, got {float(res_vib[0])}"
    )
    assert float(res_vib[2]) > 0.5, (
        f"S_prev=110 > B=100: expected >0.5, got {float(res_vib[2])}"
    )
    # All probabilities in [0, 1]
    assert jnp.all((res_vib >= 0.0) & (res_vib <= 1.0)), "All values must be in [0, 1]"

    # --- lrm_delta ---
    print("\nTest 4: lrm_delta")
    import jax

    key = jax.random.PRNGKey(0)
    S0 = 100.0
    r_rate, sigma_lrm, T = 0.05, 0.2, 1.0
    n = 10_000
    Z = jax.random.normal(key, (n,))
    S_T_lrm = S0 * jnp.exp(
        (r_rate - 0.5 * sigma_lrm**2) * T + sigma_lrm * jnp.sqrt(T) * Z
    )
    K = 100.0
    payoff_vals = jnp.maximum(S_T_lrm - K, 0.0)
    q_lrm = 0.0
    delta_lrm = lrm_delta(payoff_vals, S0, S_T_lrm, r_rate, q_lrm, sigma_lrm, T)
    print(
        f"  lrm_delta (ATM call, S0={S0}, K={K}, sigma={sigma_lrm}, T={T}): {delta_lrm:.4f}"
    )
    # ATM GBM call delta is ~N(d1) ~ 0.6; accept wide range for MC noise
    assert 0.4 < delta_lrm < 0.8, (
        f"LRM delta out of expected range [0.4, 0.8]: {delta_lrm:.4f}"
    )
    assert isinstance(delta_lrm, float), "lrm_delta must return a Python float"

    # --- lrm_vega ---
    print("\nTest 5: lrm_vega")
    vega_lrm = lrm_vega(payoff_vals, S0, S_T_lrm, r_rate, q_lrm, sigma_lrm, T)
    print(
        f"  lrm_vega (ATM call, S0={S0}, K={K}, sigma={sigma_lrm}, T={T}): {vega_lrm:.4f}"
    )
    # ATM GBM call vega (unscaled) = S0*sqrt(T)*N'(d1) ~ 100*1*0.3989 ~ 39.9
    assert 20 < vega_lrm < 60, (
        f"LRM vega out of expected range [20, 60]: {vega_lrm:.4f}"
    )
    assert isinstance(vega_lrm, float), "lrm_vega must return a Python float"

    print("\n✓ All smoke tests passed")

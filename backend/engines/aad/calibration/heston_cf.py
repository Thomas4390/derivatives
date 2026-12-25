"""
Heston Characteristic Function (JAX)
=====================================

Pure JAX port of the Heston (1993) characteristic function.
Uses the Gatheral (2006) formulation for numerical stability.

Compatible with jax.grad, jax.jit, and jax.vmap.
All Python-level branching replaced with jnp.where for JIT tracing.

Reference implementation: backend/models/characteristic_functions/heston_cf.py

Author: Thomas Vaudescal
Created: 2026
"""

from __future__ import annotations

import functools

import jax
import jax.numpy as jnp

from backend.utils.constants.numerical import CF_EXP_OVERFLOW_GUARD
from backend.utils.jump import lognormal_jump_compensator_jax


def heston_cf_jax(
    u: jax.Array,
    v0: float,
    kappa: float,
    theta: float,
    alpha: float,
    rho: float,
    tau: float,
    r: float,
    q: float = 0.0,
) -> jax.Array:
    """Heston characteristic function phi(u) = E^Q[exp(i*u*ln(S_T/S_0))].

    Uses the Gatheral (2006) formulation which avoids branch-cut
    discontinuities in the complex logarithm.

    Parameters
    ----------
    u : jnp.ndarray
        Frequency points, shape (N,). Real-valued (cast to complex internally).
    v0 : float
        Initial variance.
    kappa : float
        Mean-reversion speed.
    theta : float
        Long-run variance.
    alpha : float
        Volatility of volatility.
    rho : float
        Spot-vol correlation.
    tau : float
        Time to maturity.
    r : float
        Risk-free rate.
    q : float
        Dividend yield.

    Returns
    -------
    jnp.ndarray
        Complex CF values, shape (N,).
    """
    u_c = u * 1.0 + 0.0j  # promote to complex
    i = 1.0j
    eps = 1e-12
    xi = alpha
    xi2 = xi * xi

    # Gatheral (2006) intermediate quantities using the rationalised identity
    #   b - d = -(xi^2 * (i*u + u^2)) / (b + d)
    # where b = kappa - rho*xi*i*u and d = sqrt(b^2 + xi^2*(i*u + u^2)).
    # This eliminates catastrophic cancellation in (b - d) / xi^2 as xi -> 0
    # and converges smoothly to the exact deterministic-variance BS limit.
    b = kappa - rho * xi * i * u_c
    iu_plus_u2 = i * u_c + u_c**2
    d = jnp.sqrt(b * b + xi2 * iu_plus_u2)

    denominator = b + d
    safe_denom = jnp.where(jnp.abs(denominator) < eps, eps + 0.0j, denominator)

    # num_over_xi2 = (b - d) / xi^2 = -(i*u + u^2) / (b + d)
    num_over_xi2 = -iu_plus_u2 / safe_denom
    g_over_xi2 = num_over_xi2 / safe_denom
    g = xi2 * g_over_xi2

    exp_dt = jnp.exp(-d * tau)
    one_minus_exp = 1.0 - exp_dt

    one_minus_g = 1.0 - g
    one_minus_g_exp = 1.0 - g * exp_dt

    # Guard log singularity
    safe_omg = jnp.where(jnp.abs(one_minus_g) < eps, eps + 0.0j, one_minus_g)
    safe_omge = jnp.where(jnp.abs(one_minus_g_exp) < eps, eps + 0.0j, one_minus_g_exp)

    # Evaluate log((1 - g*exp(-d*tau)) / (1 - g)) / xi^2 = log(1 + w) / xi^2
    # where w = g*(1 - exp(-d*tau))/(1 - g) = xi^2 * q_w. For |w| < 1e-4, use
    # the exact Taylor series q_w * (1 - w/2 + w^2/3 - w^3/4) so xi^2 cancels
    # out analytically even at xi = 0 (truncation error < 2e-17).
    q_w = g_over_xi2 * one_minus_exp / safe_omg
    w = xi2 * q_w
    small_w = jnp.abs(w) < 1e-4
    safe_xi2 = jnp.where(small_w, 1.0, jnp.maximum(xi2, 1e-30))
    log_term_over_xi2 = jnp.where(
        small_w,
        q_w * (1.0 - w * (0.5 - w * (1.0 / 3.0 - 0.25 * w))),
        jnp.log(safe_omge / safe_omg) / safe_xi2,
    )

    # C coefficient
    C = (r - q) * i * u_c * tau + kappa * theta * (
        num_over_xi2 * tau - 2.0 * log_term_over_xi2
    )

    # D coefficient
    D = num_over_xi2 * (one_minus_exp / safe_omge)

    return jnp.exp(C + D * v0)


def bates_cf_jax(
    u: jax.Array,
    v0: float,
    kappa: float,
    theta: float,
    alpha: float,
    rho: float,
    tau: float,
    r: float,
    q: float = 0.0,
    lam: float = 0.0,
    alpha_j: float = 0.0,
    sigma_j: float = 0.0,
) -> jax.Array:
    """Bates (1996) characteristic function: Heston + Merton jumps.

    phi_Bates(u) = phi_Heston(u) * exp(jump_correction)

    The jump component adds a compensated Poisson process with
    log-normal jump sizes to the Heston stochastic volatility.

    Parameters
    ----------
    u : jnp.ndarray
        Frequency points, shape (N,).
    v0, kappa, theta, alpha, rho : float
        Heston parameters.
    tau, r, q : float
        Time, rate, dividend yield.
    lam : float
        Jump intensity (jumps per year).
    alpha_j : float
        Mean log-jump size (negative for equity).
    sigma_j : float
        Jump size volatility.

    Returns
    -------
    jnp.ndarray
        Complex CF values, shape (N,).
    """
    # Heston component
    cf_heston = heston_cf_jax(u, v0, kappa, theta, alpha, rho, tau, r, q)

    # Jump component: Merton (1976) jump factor
    u_c = u * 1.0 + 0.0j
    i = 1.0j

    # E[exp(i*u*J)] where J ~ N(alpha_j, sigma_j^2); clamp real part to avoid overflow
    jump_exp_raw = i * u_c * alpha_j - 0.5 * sigma_j**2 * u_c**2
    jump_exp_clamped = jnp.where(
        jump_exp_raw.real > CF_EXP_OVERFLOW_GUARD,
        CF_EXP_OVERFLOW_GUARD + jump_exp_raw.imag * 1.0j,
        jump_exp_raw,
    )
    jump_cf = jnp.exp(jump_exp_clamped)

    # Compensator: -lam * (E[exp(J)] - 1) * tau ensures martingale
    mean_jump = lognormal_jump_compensator_jax(alpha_j, sigma_j)
    compensator = -lam * mean_jump * i * u_c * tau

    # Jump contribution
    jump_factor = jnp.exp(lam * tau * (jump_cf - 1.0) + compensator)

    return cf_heston * jump_factor


@functools.partial(jax.jit, static_argnums=())
def heston_cf_jax_jit(
    u: jax.Array,
    v0: float,
    kappa: float,
    theta: float,
    alpha: float,
    rho: float,
    tau: float,
    r: float,
    q: float = 0.0,
) -> jax.Array:
    """JIT-compiled version of heston_cf_jax."""
    return heston_cf_jax(u, v0, kappa, theta, alpha, rho, tau, r, q)


if __name__ == "__main__":
    print("=" * 50)
    print("Heston CF JAX Smoke Test")
    print("=" * 50)

    # Test params
    v0, kappa, theta, alpha, rho = 0.04, 2.0, 0.04, 0.3, -0.7
    tau, r, q = 1.0, 0.05, 0.0

    u = jnp.linspace(0.1, 20.0, 20)
    cf_vals = heston_cf_jax(u, v0, kappa, theta, alpha, rho, tau, r, q)

    print(f"  u shape: {u.shape}")
    print(f"  CF shape: {cf_vals.shape}")
    assert cf_vals.shape == u.shape
    assert jnp.all(jnp.isfinite(jnp.abs(cf_vals)))
    print(f"  |CF(0.1)| = {float(jnp.abs(cf_vals[0])):.6f}")
    print(f"  |CF(20)| = {float(jnp.abs(cf_vals[-1])):.10f}")

    # CF at u=0 should be 1 (normalization)
    cf_zero = heston_cf_jax(jnp.array([0.0]), v0, kappa, theta, alpha, rho, tau, r, q)
    print(f"  CF(0) = {cf_zero[0]} (should be ~1.0)")
    assert jnp.abs(cf_zero[0] - 1.0) < 1e-10

    # Differentiability w.r.t. v0
    def mean_abs_cf(v0_val):
        vals = heston_cf_jax(u, v0_val, kappa, theta, alpha, rho, tau, r, q)
        return jnp.mean(jnp.abs(vals))

    grad_v0 = jax.grad(mean_abs_cf)(v0)
    print(f"  d|CF|/dv0 = {float(grad_v0):.6f}")
    assert jnp.isfinite(grad_v0)

    print("\n  All smoke tests passed")

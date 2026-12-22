"""
COS Method European Option Pricer (JAX)
========================================

Fourier-cosine series expansion for European option pricing
under the Heston stochastic volatility model.

Implements Fang & Oosterlee (2008) with:
- Adaptive truncation bounds via Heston cumulants
- Vectorized evaluation over strikes
- Full JAX compatibility (jax.grad, jax.jit, jax.vmap)

References:
    Fang, F. & Oosterlee, C. (2008). A Novel Pricing Method for European
    Options Based on Fourier-Cosine Series Expansions. SIAM J. Sci. Comput.

Author: Thomas Vaudescal
Created: 2026
"""

from __future__ import annotations

import functools

import jax
import backend.engines.aad._jax_config as _jax_cfg  # noqa: F401 -- ensures x64

import jax.numpy as jnp

from backend.engines.aad.calibration.heston_cf import bates_cf_jax, heston_cf_jax


# =============================================================================
# COS Expansion Helpers
# =============================================================================


def _chi_cos(
    k: jax.Array,
    a: float,
    b: float,
    c: float,
    d: float,
) -> jax.Array:
    """COS coefficient chi: integral of e^x * cos(k*pi*(x-a)/(b-a)) over [c,d].

    Parameters
    ----------
    k : jnp.ndarray
        Cosine indices, shape (N,).
    a, b : float
        COS truncation domain [a, b].
    c, d : float
        Payoff integration limits.

    Returns
    -------
    jnp.ndarray
        Chi coefficients, shape (N,).
    """
    bma = b - a
    k_pi_bma = k * jnp.pi / bma

    arg_d = k_pi_bma * (d - a)
    arg_c = k_pi_bma * (c - a)

    denom = 1.0 + k_pi_bma**2

    chi = (
        jnp.exp(d) * (jnp.cos(arg_d) + k_pi_bma * jnp.sin(arg_d))
        - jnp.exp(c) * (jnp.cos(arg_c) + k_pi_bma * jnp.sin(arg_c))
    ) / denom

    return chi


def _psi_cos(
    k: jax.Array,
    a: float,
    b: float,
    c: float,
    d: float,
) -> jax.Array:
    """COS coefficient psi: integral of cos(k*pi*(x-a)/(b-a)) over [c,d].

    Handles k=0 case via jnp.where for JIT compatibility.

    Parameters
    ----------
    k : jnp.ndarray
        Cosine indices, shape (N,).
    a, b : float
        COS truncation domain [a, b].
    c, d : float
        Payoff integration limits.

    Returns
    -------
    jnp.ndarray
        Psi coefficients, shape (N,).
    """
    bma = b - a
    k_pi = k * jnp.pi

    # For k > 0: (sin(k*pi*(d-a)/bma) - sin(k*pi*(c-a)/bma)) * bma / (k*pi)
    sin_d = jnp.sin(k_pi * (d - a) / bma)
    sin_c = jnp.sin(k_pi * (c - a) / bma)

    # Use safe division (k_pi could be 0 for k=0)
    safe_k_pi = jnp.where(k == 0, 1.0, k_pi)
    psi_nonzero = (sin_d - sin_c) * bma / safe_k_pi

    return jnp.where(k == 0, d - c, psi_nonzero)


def _truncation_bounds(
    tau: float,
    r: float,
    q: float,
    v0: float,
    kappa: float,
    theta: float,
    alpha: float,
    L: float = 12.0,
    lam: float = 0.0,
    alpha_j: float = 0.0,
    sigma_j: float = 0.0,
    rho: float = 0.0,
) -> tuple[jax.Array, jax.Array]:
    """Compute adaptive COS truncation bounds via the log-return cumulants.

    Uses the exact first two cumulants of the Heston log-return (corrected
    Fang & Oosterlee 2008/2009), a variance-of-integrated-variance kurtosis
    proxy ``c4 = 3 * Var(I_T)`` per eq. (49) of Fang & Oosterlee (2008), and
    Merton jump cumulants (including the risk-neutral martingale compensator)
    when ``lam > 0``.
    """
    safe_kappa = jnp.maximum(kappa, 1e-8)
    exp_kt = jnp.exp(-safe_kappa * tau)
    exp_2kt = jnp.exp(-2.0 * safe_kappa * tau)
    kt = safe_kappa * tau
    one_m_ekt_over_k = jnp.where(kappa > 1e-8, (1.0 - exp_kt) / safe_kappa, tau)

    # First cumulant (mean of log-return, including Bates martingale compensator)
    k_jump = jnp.exp(alpha_j + 0.5 * sigma_j**2) - 1.0
    c1 = (
        (r - q) * tau
        + 0.5 * (theta - v0) * one_m_ekt_over_k
        - 0.5 * theta * tau
        + lam * tau * (alpha_j - k_jump)
    )

    # Exact second cumulant of Heston log-return:
    # Var(ln S_T) = E[I_T] + (1/4) Var(I_T) - rho * Cov(int sqrt(v) dW1, I_T)
    c2_det = theta * tau + (v0 - theta) * one_m_ekt_over_k
    var_i = (alpha**2 / (2.0 * safe_kappa**3)) * (
        theta * (2.0 * kt - 3.0 + 4.0 * exp_kt - exp_2kt)
        + 2.0 * (v0 - theta) * (1.0 - 2.0 * kt * exp_kt - exp_2kt)
    )
    cov_term = -(rho * alpha / safe_kappa**2) * (
        theta * (kt - 1.0 + exp_kt) + (v0 - theta) * (1.0 - exp_kt - kt * exp_kt)
    )
    c2_small = c2_det + alpha**2 * tau / 8.0 * (theta + v0)
    c2_heston = jnp.where(kappa > 1e-4, c2_det + 0.25 * var_i + cov_term, c2_small)
    # Leading kurtosis proxy c4 = 3 * Var(I_T) for normal variance-mixture tails
    c4_heston = jnp.where(
        kappa > 1e-4,
        3.0 * jnp.maximum(var_i, 0.0),
        0.5 * alpha**2 * tau**3 * (theta + v0),
    )
    c2_jump = lam * tau * (alpha_j**2 + sigma_j**2)
    c2_tot = jnp.maximum(c2_heston, 0.5 * c2_det) + c2_jump
    # Smooth +1e-16 floor keeps reverse-mode AD finite at alpha = 0
    scale = jnp.sqrt(jnp.maximum(c2_tot + jnp.sqrt(c4_heston + 1e-16), 1e-8))

    a = c1 - L * scale
    b = c1 + L * scale

    return a, b


def _cos_put_from_cf(
    strikes: jax.Array,
    tau: float,
    spot: float,
    r: float,
    a: jax.Array,
    b: jax.Array,
    cf_values: jax.Array,
    k_vec: jax.Array,
) -> jax.Array:
    """Evaluate European put prices via x-centered COS (avoids exp(b) blow-up)."""
    x = jnp.log(spot / strikes)
    bma = b - a
    u_k = k_vec * jnp.pi / bma
    # F_k = Re(phi(u_k) * exp(-i * u_k * a)) is independent of strike (x cancels)
    cf_re = jnp.real(cf_values * jnp.exp(-1j * u_k * a))

    # Truncation interval of ln(S_T / K) = x + ln(S_T / S_0): [x + a, x + b]
    a_y = x + a
    b_y = x + b
    hi = jnp.maximum(jnp.minimum(b_y, 0.0), a_y)
    span = hi - a_y
    exp_ay = jnp.exp(a_y)
    exp_hi = jnp.exp(hi)

    u_pos = u_k[1:]
    uk_span = u_pos[None, :] * span[:, None]
    sin_a = jnp.sin(uk_span)
    cos_a = jnp.cos(uk_span)
    chi_pos = (
        exp_hi[:, None] * (cos_a + u_pos[None, :] * sin_a) - exp_ay[:, None]
    ) / (1.0 + u_pos[None, :] ** 2)
    psi_pos = sin_a / u_pos[None, :]
    v_pos = (2.0 / bma) * (psi_pos - chi_pos)
    v0 = (1.0 / bma) * (span - (exp_hi - exp_ay))

    series = cf_re[0] * v0 + jnp.sum(cf_re[None, 1:] * v_pos, axis=1)
    put_prices = jnp.exp(-r * tau) * strikes * series
    return jnp.maximum(put_prices, 0.0)


# =============================================================================
# COS Method Pricer
# =============================================================================


@functools.partial(jax.jit, static_argnums=(10,))
def cos_price_call(
    strikes: jax.Array,
    tau: float,
    spot: float,
    r: float,
    q: float,
    v0: float,
    kappa: float,
    theta: float,
    alpha: float,
    rho: float,
    N: int = 128,
) -> jax.Array:
    """Price European call options via COS expansion under Heston.

    Vectorized over strikes. Fully JAX-compatible for autodiff.

    Parameters
    ----------
    strikes : jnp.ndarray
        Strike prices, shape (n_strikes,).
    tau : float
        Time to maturity.
    spot : float
        Current spot price.
    r : float
        Risk-free rate.
    q : float
        Dividend yield.
    v0 : float
        Initial variance.
    kappa : float
        Mean-reversion speed.
    theta : float
        Long-run variance.
    alpha : float
        Vol-of-vol.
    rho : float
        Spot-vol correlation.
    N : int
        Number of COS terms (default 128).

    Returns
    -------
    jnp.ndarray
        Call option prices, shape (n_strikes,).
    """
    # Adaptive truncation bounds for ln(S_T / S_0)
    a, b = _truncation_bounds(tau, r, q, v0, kappa, theta, alpha, rho=rho)
    bma = b - a

    k_vec = jnp.arange(N, dtype=jnp.float64)
    u_k = k_vec * jnp.pi / bma
    cf_values = heston_cf_jax(u_k, v0, kappa, theta, alpha, rho, tau, r, q)

    put_prices = _cos_put_from_cf(strikes, tau, spot, r, a, b, cf_values, k_vec)
    # Put-call parity: C = P + S*exp(-q*tau) - K*exp(-r*tau)
    call_prices = put_prices + spot * jnp.exp(-q * tau) - strikes * jnp.exp(-r * tau)
    return jnp.maximum(call_prices, 0.0)


@functools.partial(jax.jit, static_argnums=(10,))
def cos_price_put(
    strikes: jax.Array,
    tau: float,
    spot: float,
    r: float,
    q: float,
    v0: float,
    kappa: float,
    theta: float,
    alpha: float,
    rho: float,
    N: int = 128,
) -> jax.Array:
    """Price European put options directly via x-centered COS expansion."""
    a, b = _truncation_bounds(tau, r, q, v0, kappa, theta, alpha, rho=rho)
    bma = b - a

    k_vec = jnp.arange(N, dtype=jnp.float64)
    u_k = k_vec * jnp.pi / bma
    cf_values = heston_cf_jax(u_k, v0, kappa, theta, alpha, rho, tau, r, q)

    return _cos_put_from_cf(strikes, tau, spot, r, a, b, cf_values, k_vec)


def cos_price(
    strikes: jax.Array,
    tau: float,
    spot: float,
    r: float,
    q: float,
    v0: float,
    kappa: float,
    theta: float,
    alpha: float,
    rho: float,
    is_calls: jax.Array,
    N: int = 128,
) -> jax.Array:
    """Price European options (calls and puts) via COS method.

    Parameters
    ----------
    strikes : jnp.ndarray
        Strike prices, shape (n,).
    is_calls : jnp.ndarray
        Boolean array, shape (n,). True for calls, False for puts.
    Other parameters same as cos_price_call.

    Returns
    -------
    jnp.ndarray
        Option prices, shape (n,).
    """
    put_prices = cos_price_put(
        strikes,
        tau,
        spot,
        r,
        q,
        v0,
        kappa,
        theta,
        alpha,
        rho,
        N,
    )
    call_prices = jnp.maximum(
        put_prices + spot * jnp.exp(-q * tau) - strikes * jnp.exp(-r * tau), 0.0
    )
    return jnp.where(is_calls, call_prices, put_prices)


# =============================================================================
# Bates COS Pricer
# =============================================================================


@functools.partial(jax.jit, static_argnums=(13,))
def cos_price_call_bates(
    strikes: jax.Array,
    tau: float,
    spot: float,
    r: float,
    q: float,
    v0: float,
    kappa: float,
    theta: float,
    alpha: float,
    rho: float,
    lam: float,
    alpha_j: float,
    sigma_j: float,
    N: int = 128,
) -> jax.Array:
    """Price European call options via COS expansion under Bates.

    Same as cos_price_call but uses the Bates CF (Heston + jumps).
    """
    # Truncation bounds from the full Bates log-return cumulants (Heston + Merton
    # jump mean shift with martingale compensator + variance inflation).
    a, b = _truncation_bounds(
        tau,
        r,
        q,
        v0,
        kappa,
        theta,
        alpha,
        L=12.0,
        lam=lam,
        alpha_j=alpha_j,
        sigma_j=sigma_j,
        rho=rho,
    )
    bma = b - a

    k_vec = jnp.arange(N, dtype=jnp.float64)
    u_k = k_vec * jnp.pi / bma

    # Bates CF
    cf_values = bates_cf_jax(
        u_k,
        v0,
        kappa,
        theta,
        alpha,
        rho,
        tau,
        r,
        q,
        lam,
        alpha_j,
        sigma_j,
    )

    put_prices = _cos_put_from_cf(strikes, tau, spot, r, a, b, cf_values, k_vec)
    call_prices = put_prices + spot * jnp.exp(-q * tau) - strikes * jnp.exp(-r * tau)
    return jnp.maximum(call_prices, 0.0)


if __name__ == "__main__":
    print("=" * 50)
    print("COS Pricer Smoke Test")
    print("=" * 50)

    # Heston params
    v0, kappa, theta, alpha, rho = 0.04, 2.0, 0.04, 0.3, -0.7
    spot, r, q, tau = 100.0, 0.05, 0.0, 0.25

    strikes = jnp.array([90.0, 95.0, 100.0, 105.0, 110.0])

    # Test call pricing
    call_prices = cos_price_call(strikes, tau, spot, r, q, v0, kappa, theta, alpha, rho)
    print(f"  Strikes: {strikes}")
    print(f"  Call prices: {call_prices}")
    assert jnp.all(call_prices > 0), "All call prices must be positive"
    assert jnp.all(jnp.isfinite(call_prices)), "All prices must be finite"

    # Monotonicity: ITM > ATM > OTM for calls
    for i in range(len(call_prices) - 1):
        assert call_prices[i] > call_prices[i + 1], (
            f"Call prices not monotonically decreasing: {call_prices}"
        )
    print("  Call monotonicity: OK")

    # Put pricing
    put_prices = cos_price_put(strikes, tau, spot, r, q, v0, kappa, theta, alpha, rho)
    print(f"  Put prices: {put_prices}")
    assert jnp.all(put_prices > 0)

    # Put-call parity
    parity_lhs = call_prices - put_prices
    parity_rhs = spot * jnp.exp(-q * tau) - strikes * jnp.exp(-r * tau)
    assert jnp.allclose(parity_lhs, parity_rhs, atol=1e-6), (
        f"Put-call parity violated: diff = {parity_lhs - parity_rhs}"
    )
    print("  Put-call parity: OK")

    # Differentiability (delta via jax.grad)
    def price_scalar(s):
        return cos_price_call(
            jnp.array([100.0]),
            tau,
            s,
            r,
            q,
            v0,
            kappa,
            theta,
            alpha,
            rho,
        )[0]

    delta = jax.grad(price_scalar)(spot)
    print(f"  Delta (ATM call): {float(delta):.6f}")
    assert jnp.isfinite(delta)
    assert 0 < float(delta) < 1, f"Delta out of range: {delta}"

    # alpha -> 0 should degenerate to BS
    import numpy as np
    from scipy.stats import norm

    sigma_bs = float(jnp.sqrt(v0))
    d1 = (np.log(spot / 100.0) + (r - q + 0.5 * sigma_bs**2) * tau) / (
        sigma_bs * np.sqrt(tau)
    )
    d2 = d1 - sigma_bs * np.sqrt(tau)
    bs_price = spot * np.exp(-q * tau) * norm.cdf(d1) - 100.0 * np.exp(
        -r * tau
    ) * norm.cdf(d2)

    cos_bs = cos_price_call(
        jnp.array([100.0]),
        tau,
        spot,
        r,
        q,
        v0,
        kappa=5.0,
        theta=v0,
        alpha=0.001,
        rho=0.0,
    )[0]
    diff = abs(float(cos_bs) - bs_price)
    print(f"  COS (alpha~0): {float(cos_bs):.6f}, BS: {bs_price:.6f}, diff: {diff:.6f}")
    assert diff < 0.05, f"COS-BS degeneration too large: {diff}"

    print("\n  All smoke tests passed")

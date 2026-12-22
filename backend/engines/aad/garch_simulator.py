"""
JAX GARCH Family Simulators
=============================

Pure-functional GARCH(1,1), NGARCH, and GJR-GARCH simulation in JAX
for differentiability via jax.grad.

Risk-neutral dynamics (LRNVR, Duan 1995):
    r_t = (r - q - 0.5·var_t)·dt + sqrt(var_t)·sqrt(dt)·z_t
    S_t = S_{t-1}·exp(r_t)

Variance recursions (identical under P and Q measures):
    GARCH(1,1):  var_t = omega + alpha·var_{t-1}·z²_{t-1} + beta·var_{t-1}
    NGARCH:      var_t = omega + alpha·var_{t-1}·(z_{t-1} - gamma)² + beta·var_{t-1}
    GJR-GARCH:   var_t = omega + alpha·var_{t-1}·z²_{t-1}
                        + gamma·var_{t-1}·min(z_{t-1}, 0)² + beta·var_{t-1}

References:
    - Bollerslev (1986): GARCH(1,1)
    - Engle & Ng (1993): NGARCH
    - Glosten, Jagannathan & Runkle (1993): GJR-GARCH
    - Duan (1995): LRNVR risk-neutral pricing

Author: Thomas Vaudescal
Created: 2026
"""

from __future__ import annotations

import functools

import jax
import jax.numpy as jnp

from backend.utils.constants.numerical import VAR_FLOOR


# =============================================================================
# GARCH(1,1) Simulator
# =============================================================================


def _simulate_garch_core(
    Z: jax.Array,
    S0: float,
    sigma0: float,
    omega: float,
    alpha: float,
    beta: float,
    r: float,
    q: float,
    dt: float,
) -> tuple[jax.Array, jax.Array]:
    """Core GARCH(1,1) simulation from pre-computed standard normals.

    Parameters
    ----------
    Z : jax.Array
        Standard normal samples, shape (n_paths, n_steps).
    S0 : float
        Initial spot price.
    sigma0 : float
        Initial volatility (annualized).
    omega, alpha, beta : float
        GARCH(1,1) variance parameters.
    r, q : float
        Risk-free rate and dividend yield.
    dt : float
        Time step size.

    Returns
    -------
    tuple[jax.Array, jax.Array]
        (spot_paths, var_paths) each of shape (n_paths, n_steps+1).
    """
    n_paths = Z.shape[0]
    n_steps = Z.shape[1]
    sqrt_dt = jnp.sqrt(dt)
    var0 = sigma0**2

    @jax.checkpoint
    def step(carry, t_idx):
        S, var_t = carry
        var_pos = jnp.maximum(var_t, VAR_FLOOR)
        sqrt_var = jnp.sqrt(var_pos)
        z = Z[:, t_idx]

        # Log-Euler price update (risk-neutral LRNVR)
        S_new = S * jnp.exp((r - q - 0.5 * var_pos) * dt + sqrt_var * sqrt_dt * z)

        # GARCH(1,1) variance recursion
        var_new = omega + alpha * var_pos * z**2 + beta * var_pos
        var_new = jnp.maximum(var_new, VAR_FLOOR)

        return (S_new, var_new), (S_new, var_new)

    init = (jnp.full(n_paths, S0), jnp.full(n_paths, var0))
    _, (S_all, V_all) = jax.lax.scan(step, init, jnp.arange(n_steps))

    S_paths = jnp.concatenate([jnp.full((1, n_paths), S0), S_all], axis=0).T
    V_paths = jnp.concatenate([jnp.full((1, n_paths), var0), V_all], axis=0).T

    return S_paths, V_paths


@functools.partial(jax.jit, static_argnums=(9, 10))
def simulate_garch(
    key: jax.Array,
    S0: float,
    sigma0: float,
    omega: float,
    alpha: float,
    beta: float,
    r: float,
    q: float,
    T: float,
    n_steps: int,
    n_paths: int,
) -> tuple[jax.Array, jax.Array]:
    """Simulate GARCH(1,1) paths in JAX.

    Returns (spot_paths, var_paths) each of shape (n_paths, n_steps+1).
    """
    dt = T / n_steps
    Z = jax.random.normal(key, shape=(n_paths, n_steps))
    return _simulate_garch_core(Z, S0, sigma0, omega, alpha, beta, r, q, dt)


@functools.partial(jax.jit, static_argnums=(9,))
def simulate_garch_from_normals(
    Z: jax.Array,
    S0: float,
    sigma0: float,
    omega: float,
    alpha: float,
    beta: float,
    r: float,
    q: float,
    T: float,
    n_steps: int,
) -> tuple[jax.Array, jax.Array]:
    """Simulate GARCH(1,1) from pre-generated normal samples (for Sobol QMC).

    Parameters
    ----------
    Z : jax.Array
        Normal samples of shape (n_paths, n_steps).
    """
    dt = T / n_steps
    return _simulate_garch_core(Z, S0, sigma0, omega, alpha, beta, r, q, dt)


# =============================================================================
# NGARCH Simulator
# =============================================================================


def _simulate_ngarch_core(
    Z: jax.Array,
    S0: float,
    sigma0: float,
    omega: float,
    alpha: float,
    beta: float,
    gamma_lev: float,
    r: float,
    q: float,
    dt: float,
) -> tuple[jax.Array, jax.Array]:
    """Core NGARCH simulation from pre-computed standard normals.

    The shifted term (z - gamma)² captures the leverage effect:
    negative returns (z < 0) increase future volatility more when gamma > 0.

    Parameters
    ----------
    gamma_lev : float
        Leverage parameter (named gamma_lev to avoid conflict with
        Heston's gamma which is long-run variance).
    """
    n_paths = Z.shape[0]
    n_steps = Z.shape[1]
    sqrt_dt = jnp.sqrt(dt)
    var0 = sigma0**2

    @jax.checkpoint
    def step(carry, t_idx):
        S, var_t = carry
        var_pos = jnp.maximum(var_t, VAR_FLOOR)
        sqrt_var = jnp.sqrt(var_pos)
        z = Z[:, t_idx]

        S_new = S * jnp.exp((r - q - 0.5 * var_pos) * dt + sqrt_var * sqrt_dt * z)

        # NGARCH variance: shifted squared term
        shifted = z - gamma_lev
        var_new = omega + alpha * var_pos * shifted**2 + beta * var_pos
        var_new = jnp.maximum(var_new, VAR_FLOOR)

        return (S_new, var_new), (S_new, var_new)

    init = (jnp.full(n_paths, S0), jnp.full(n_paths, var0))
    _, (S_all, V_all) = jax.lax.scan(step, init, jnp.arange(n_steps))

    S_paths = jnp.concatenate([jnp.full((1, n_paths), S0), S_all], axis=0).T
    V_paths = jnp.concatenate([jnp.full((1, n_paths), var0), V_all], axis=0).T

    return S_paths, V_paths


@functools.partial(jax.jit, static_argnums=(10, 11))
def simulate_ngarch(
    key: jax.Array,
    S0: float,
    sigma0: float,
    omega: float,
    alpha: float,
    beta: float,
    gamma_lev: float,
    r: float,
    q: float,
    T: float,
    n_steps: int,
    n_paths: int,
) -> tuple[jax.Array, jax.Array]:
    """Simulate NGARCH paths in JAX.

    Returns (spot_paths, var_paths) each of shape (n_paths, n_steps+1).
    """
    dt = T / n_steps
    Z = jax.random.normal(key, shape=(n_paths, n_steps))
    return _simulate_ngarch_core(Z, S0, sigma0, omega, alpha, beta, gamma_lev, r, q, dt)


@functools.partial(jax.jit, static_argnums=(10,))
def simulate_ngarch_from_normals(
    Z: jax.Array,
    S0: float,
    sigma0: float,
    omega: float,
    alpha: float,
    beta: float,
    gamma_lev: float,
    r: float,
    q: float,
    T: float,
    n_steps: int,
) -> tuple[jax.Array, jax.Array]:
    """Simulate NGARCH from pre-generated normal samples (for Sobol QMC)."""
    dt = T / n_steps
    return _simulate_ngarch_core(Z, S0, sigma0, omega, alpha, beta, gamma_lev, r, q, dt)


# =============================================================================
# GJR-GARCH Simulator
# =============================================================================


def _simulate_gjr_garch_core(
    Z: jax.Array,
    S0: float,
    sigma0: float,
    omega: float,
    alpha: float,
    beta: float,
    gamma: float,
    r: float,
    q: float,
    dt: float,
) -> tuple[jax.Array, jax.Array]:
    """Core GJR-GARCH simulation from pre-computed standard normals.

    The GJR asymmetry term I(z<0)·z² is reformulated as min(z,0)²
    to preserve differentiability:
        min(z,0)² = z² when z < 0, 0 when z >= 0
        Derivative at z=0: 2·min(z,0) = 0 from both sides → smooth

    Parameters
    ----------
    gamma : float
        Asymmetry/leverage parameter (γ ≥ 0).
    """
    n_paths = Z.shape[0]
    n_steps = Z.shape[1]
    sqrt_dt = jnp.sqrt(dt)
    var0 = sigma0**2

    @jax.checkpoint
    def step(carry, t_idx):
        S, var_t = carry
        var_pos = jnp.maximum(var_t, VAR_FLOOR)
        sqrt_var = jnp.sqrt(var_pos)
        z = Z[:, t_idx]

        S_new = S * jnp.exp((r - q - 0.5 * var_pos) * dt + sqrt_var * sqrt_dt * z)

        # GJR-GARCH variance: min(z,0)² replaces I(z<0)·z²
        z_sq = z**2
        z_neg_sq = jnp.minimum(z, 0.0) ** 2
        var_new = (
            omega + alpha * var_pos * z_sq + gamma * var_pos * z_neg_sq + beta * var_pos
        )
        var_new = jnp.maximum(var_new, VAR_FLOOR)

        return (S_new, var_new), (S_new, var_new)

    init = (jnp.full(n_paths, S0), jnp.full(n_paths, var0))
    _, (S_all, V_all) = jax.lax.scan(step, init, jnp.arange(n_steps))

    S_paths = jnp.concatenate([jnp.full((1, n_paths), S0), S_all], axis=0).T
    V_paths = jnp.concatenate([jnp.full((1, n_paths), var0), V_all], axis=0).T

    return S_paths, V_paths


@functools.partial(jax.jit, static_argnums=(10, 11))
def simulate_gjr_garch(
    key: jax.Array,
    S0: float,
    sigma0: float,
    omega: float,
    alpha: float,
    beta: float,
    gamma: float,
    r: float,
    q: float,
    T: float,
    n_steps: int,
    n_paths: int,
) -> tuple[jax.Array, jax.Array]:
    """Simulate GJR-GARCH paths in JAX.

    Returns (spot_paths, var_paths) each of shape (n_paths, n_steps+1).
    """
    dt = T / n_steps
    Z = jax.random.normal(key, shape=(n_paths, n_steps))
    return _simulate_gjr_garch_core(Z, S0, sigma0, omega, alpha, beta, gamma, r, q, dt)


@functools.partial(jax.jit, static_argnums=(10,))
def simulate_gjr_garch_from_normals(
    Z: jax.Array,
    S0: float,
    sigma0: float,
    omega: float,
    alpha: float,
    beta: float,
    gamma: float,
    r: float,
    q: float,
    T: float,
    n_steps: int,
) -> tuple[jax.Array, jax.Array]:
    """Simulate GJR-GARCH from pre-generated normal samples (for Sobol QMC)."""
    dt = T / n_steps
    return _simulate_gjr_garch_core(Z, S0, sigma0, omega, alpha, beta, gamma, r, q, dt)


# =============================================================================
# Smoke Test
# =============================================================================

if __name__ == "__main__":
    print("=" * 60)
    print("JAX GARCH Family Simulator Smoke Tests")
    print("=" * 60)

    key = jax.random.PRNGKey(42)
    S0, r, q, T = 100.0, 0.05, 0.02, 1.0
    n_steps, n_paths = 50, 1000

    # GARCH(1,1) params
    sigma0 = 0.20
    omega, alpha, beta = 0.00001, 0.05, 0.90

    # --- GARCH(1,1) ---
    print("\n--- GARCH(1,1) ---")
    spot, var = simulate_garch(
        key, S0, sigma0, omega, alpha, beta, r, q, T, n_steps, n_paths
    )
    print(f"  Spot shape: {spot.shape}, Var shape: {var.shape}")
    assert spot.shape == (n_paths, n_steps + 1)
    assert jnp.allclose(spot[:, 0], S0)
    assert jnp.all(spot > 0), "All spot paths must be positive"
    assert jnp.all(var >= 1e-8), "All variances must be >= floor"
    print(f"  Terminal spot mean: {float(jnp.mean(spot[:, -1])):.4f}")
    print(f"  Terminal var  mean: {float(jnp.mean(var[:, -1])):.8f}")

    # Differentiability
    def mean_terminal_garch(s0):
        sp, _ = simulate_garch(
            key, s0, sigma0, omega, alpha, beta, r, q, T, n_steps, n_paths
        )
        return jnp.mean(sp[:, -1])

    grad_s0 = jax.grad(mean_terminal_garch)(S0)
    print(f"  Grad w.r.t. S0: {float(grad_s0):.6f}")
    assert jnp.isfinite(grad_s0)

    def mean_terminal_garch_sigma(sig0):
        sp, _ = simulate_garch(
            key, S0, sig0, omega, alpha, beta, r, q, T, n_steps, n_paths
        )
        return jnp.mean(sp[:, -1])

    grad_sig = jax.grad(mean_terminal_garch_sigma)(sigma0)
    print(f"  Grad w.r.t. sigma0: {float(grad_sig):.6f}")
    assert jnp.isfinite(grad_sig)

    # from_normals
    Z = jax.random.normal(key, shape=(n_paths, n_steps))
    sp2, vp2 = simulate_garch_from_normals(
        Z, S0, sigma0, omega, alpha, beta, r, q, T, n_steps
    )
    assert sp2.shape == (n_paths, n_steps + 1)
    print("  from_normals: OK")

    # --- NGARCH ---
    print("\n--- NGARCH ---")
    gamma_lev = 0.5
    spot_n, var_n = simulate_ngarch(
        key, S0, sigma0, omega, alpha, beta, gamma_lev, r, q, T, n_steps, n_paths
    )
    print(f"  Spot shape: {spot_n.shape}")
    assert jnp.all(spot_n > 0)
    assert jnp.all(var_n >= 1e-8)
    print(f"  Terminal spot mean: {float(jnp.mean(spot_n[:, -1])):.4f}")

    # gamma=0 should behave like GARCH
    spot_n0, var_n0 = simulate_ngarch(
        key, S0, sigma0, omega, alpha, beta, 0.0, r, q, T, n_steps, n_paths
    )
    # Same key + same gamma=0 should give identical results to GARCH
    diff = float(jnp.mean(jnp.abs(spot_n0 - spot)))
    print(f"  NGARCH(gamma=0) vs GARCH diff: {diff:.8f} (should be 0)")
    assert diff < 1e-6, f"NGARCH(gamma=0) should match GARCH, diff={diff}"

    # Differentiability
    def mean_terminal_ngarch(s0):
        sp, _ = simulate_ngarch(
            key, s0, sigma0, omega, alpha, beta, gamma_lev, r, q, T, n_steps, n_paths
        )
        return jnp.mean(sp[:, -1])

    grad_n = jax.grad(mean_terminal_ngarch)(S0)
    print(f"  Grad w.r.t. S0: {float(grad_n):.6f}")
    assert jnp.isfinite(grad_n)

    # --- GJR-GARCH ---
    print("\n--- GJR-GARCH ---")
    gamma_gjr = 0.04
    spot_g, var_g = simulate_gjr_garch(
        key, S0, sigma0, omega, alpha, beta, gamma_gjr, r, q, T, n_steps, n_paths
    )
    print(f"  Spot shape: {spot_g.shape}")
    assert jnp.all(spot_g > 0)
    assert jnp.all(var_g >= 1e-8)
    print(f"  Terminal spot mean: {float(jnp.mean(spot_g[:, -1])):.4f}")

    # gamma=0 should behave like GARCH
    spot_g0, _ = simulate_gjr_garch(
        key, S0, sigma0, omega, alpha, beta, 0.0, r, q, T, n_steps, n_paths
    )
    diff_g = float(jnp.mean(jnp.abs(spot_g0 - spot)))
    print(f"  GJR(gamma=0) vs GARCH diff: {diff_g:.8f} (should be 0)")
    assert diff_g < 1e-6, f"GJR(gamma=0) should match GARCH, diff={diff_g}"

    # Differentiability
    def mean_terminal_gjr(s0):
        sp, _ = simulate_gjr_garch(
            key, s0, sigma0, omega, alpha, beta, gamma_gjr, r, q, T, n_steps, n_paths
        )
        return jnp.mean(sp[:, -1])

    grad_g = jax.grad(mean_terminal_gjr)(S0)
    print(f"  Grad w.r.t. S0: {float(grad_g):.6f}")
    assert jnp.isfinite(grad_g)

    # min(z,0)² equivalence test
    print("\n--- min(z,0)² equivalence ---")
    z_test = jnp.array([-2.0, -1.0, -0.5, 0.0, 0.5, 1.0, 2.0])
    indicator = jnp.where(z_test < 0, 1.0, 0.0)
    classic = indicator * z_test**2
    reformulated = jnp.minimum(z_test, 0.0) ** 2
    assert jnp.allclose(classic, reformulated), "min(z,0)² must equal I(z<0)·z²"
    print(f"  I(z<0)·z²:  {classic}")
    print(f"  min(z,0)²:  {reformulated}")
    print("  Equivalence: OK")

    print("\n" + "=" * 60)
    print("✓ All GARCH family smoke tests passed")
    print("=" * 60)

"""
JAX Heston Simulator
=====================

Stochastic volatility simulation via Euler-Maruyama in JAX.

Model:
    dS = (r - q) S dt + sqrt(V) S dW_S
    dV = kappa (theta - V) dt + alpha sqrt(V) dW_V
    Corr(dW_S, dW_V) = rho

Author: Thomas Vaudescal
Created: 2026
"""

from __future__ import annotations

import functools

import jax
import jax.numpy as jnp

from backend.utils.constants.numerical import VAR_FLOOR


def _simulate_heston_core(
    dW_S: jax.Array,
    dW_V: jax.Array,
    S0: float,
    v0: float,
    r: float,
    q: float,
    kappa: float,
    theta: float,
    alpha: float,
    dt: float,
) -> tuple[jax.Array, jax.Array]:
    """Core Heston Euler-Maruyama simulation from pre-computed increments.

    Uses full truncation scheme: V is floored at 0 in drift and diffusion
    to prevent negative variance while preserving differentiability.
    Log-Euler for spot ensures numerical stability.

    Parameters
    ----------
    dW_S, dW_V : jax.Array
        Correlated Brownian increments, shape (n_paths, n_steps).
    S0 : float
        Initial spot price.
    v0 : float
        Initial variance.
    r, q : float
        Risk-free rate and dividend yield.
    kappa, theta, alpha : float
        Heston variance process parameters.
    dt : float
        Time step size.

    Returns
    -------
    tuple[jax.Array, jax.Array]
        (spot_paths, var_paths) each of shape (n_paths, n_steps+1).
    """
    n_paths = dW_S.shape[0]
    n_steps = dW_S.shape[1]

    @jax.checkpoint
    def step(carry, t_idx):
        S, V = carry
        # Full truncation: floor V at 0 for drift and diffusion
        V_pos = jnp.maximum(V, VAR_FLOOR)
        sqrt_V = jnp.sqrt(V_pos)

        # Log-Euler for spot (numerically stable)
        S_new = S * jnp.exp((r - q - 0.5 * V_pos) * dt + sqrt_V * dW_S[:, t_idx])
        # Euler-Maruyama for variance
        V_new = V + kappa * (theta - V_pos) * dt + alpha * sqrt_V * dW_V[:, t_idx]

        return (S_new, V_new), (S_new, V_new)

    init = (jnp.full(n_paths, S0), jnp.full(n_paths, v0))
    _, (S_all, V_all) = jax.lax.scan(step, init, jnp.arange(n_steps))

    # S_all shape: (n_steps, n_paths) -> prepend initial values, transpose
    S_paths = jnp.concatenate(
        [jnp.full((1, n_paths), S0), S_all], axis=0
    ).T  # (n_paths, n_steps+1)

    V_paths = jnp.concatenate([jnp.full((1, n_paths), v0), V_all], axis=0).T

    return S_paths, V_paths


def _correlate_increments(
    Z1: jax.Array,
    Z2: jax.Array,
    rho: float,
    sqrt_dt: float,
) -> tuple[jax.Array, jax.Array]:
    """Build correlated Brownian increments via Cholesky decomposition.

    dW_S = Z1 * sqrt(dt)
    dW_V = (rho * Z1 + sqrt(1 - rho^2) * Z2) * sqrt(dt)
    """
    dW_S = Z1 * sqrt_dt
    dW_V = (rho * Z1 + jnp.sqrt(1.0 - rho**2) * Z2) * sqrt_dt
    return dW_S, dW_V


@functools.partial(jax.jit, static_argnums=(10, 11))
def simulate_heston(
    key: jax.Array,
    S0: float,
    v0: float,
    r: float,
    q: float,
    kappa: float,
    theta: float,
    alpha: float,
    rho: float,
    T: float,
    n_steps: int,
    n_paths: int,
) -> tuple[jax.Array, jax.Array]:
    """Simulate Heston SDE paths in JAX via Euler-Maruyama.

    Returns (spot_paths, var_paths) each of shape (n_paths, n_steps+1).

    Parameters
    ----------
    key : jax.Array
        JAX PRNG key.
    S0 : float
        Initial spot price.
    v0 : float
        Initial variance.
    r, q : float
        Risk-free rate and dividend yield.
    kappa, theta, alpha, rho : float
        Heston model parameters.
    T : float
        Time to maturity.
    n_steps : int
        Number of time steps.
    n_paths : int
        Number of simulation paths.
    """
    dt = T / n_steps

    key_s, key_v = jax.random.split(key)
    Z1 = jax.random.normal(key_s, shape=(n_paths, n_steps))
    Z2 = jax.random.normal(key_v, shape=(n_paths, n_steps))

    dW_S, dW_V = _correlate_increments(Z1, Z2, rho, jnp.sqrt(dt))
    return _simulate_heston_core(dW_S, dW_V, S0, v0, r, q, kappa, theta, alpha, dt)


@functools.partial(jax.jit, static_argnums=(11,))
def simulate_heston_from_normals(
    Z1: jax.Array,
    Z2: jax.Array,
    S0: float,
    v0: float,
    r: float,
    q: float,
    kappa: float,
    theta: float,
    alpha: float,
    rho: float,
    T: float,
    n_steps: int,
) -> tuple[jax.Array, jax.Array]:
    """Simulate Heston from pre-generated normal samples (for Sobol QMC).

    Parameters
    ----------
    Z1, Z2 : jax.Array
        Normal samples of shape (n_paths, n_steps).
    """
    dt = T / n_steps

    dW_S, dW_V = _correlate_increments(Z1, Z2, rho, jnp.sqrt(dt))
    return _simulate_heston_core(dW_S, dW_V, S0, v0, r, q, kappa, theta, alpha, dt)


# =============================================================================
# Smoke Test
# =============================================================================

if __name__ == "__main__":
    print("=" * 50)
    print("JAX Heston Simulator Smoke Test")
    print("=" * 50)

    import jax
    import jax.numpy as jnp

    key = jax.random.PRNGKey(42)

    S0, v0 = 100.0, 0.04
    r, q = 0.05, 0.0
    kappa, theta, alpha, rho = 2.0, 0.04, 0.3, -0.7
    T = 1.0
    n_steps, n_paths = 50, 1000

    # Test 1: Basic simulation shape
    print("\nTest 1: Basic simulation")
    spot_paths, var_paths = simulate_heston(
        key, S0, v0, r, q, kappa, theta, alpha, rho, T, n_steps, n_paths
    )
    print(f"  Spot shape: {spot_paths.shape}")
    print(f"  Var  shape: {var_paths.shape}")
    assert spot_paths.shape == (n_paths, n_steps + 1)
    assert var_paths.shape == (n_paths, n_steps + 1)

    # Test 2: Initial values pinned
    print("\nTest 2: Initial values")
    assert jnp.allclose(spot_paths[:, 0], S0), "First spot column must equal S0"
    assert jnp.allclose(var_paths[:, 0], v0), "First var column must equal v0"
    print(f"  spot[:, 0] mean: {float(jnp.mean(spot_paths[:, 0])):.4f} (expected {S0})")
    print(f"  var[:, 0]  mean: {float(jnp.mean(var_paths[:, 0])):.6f} (expected {v0})")

    # Test 3: Positivity (spot must be positive; variance stored before floor so
    # can be slightly negative — full truncation floors at 1e-8 on next use).
    print("\nTest 3: Positivity")
    assert jnp.all(spot_paths > 0), "All spot paths must be positive"
    assert jnp.all(var_paths > -0.1), "Variance paths must not be wildly negative"
    print("  All spot > 0: True")
    print("  All var > -0.1: True (full-truncation floor applied at next step)")
    print(f"  Terminal spot mean: {float(jnp.mean(spot_paths[:, -1])):.4f}")
    print(f"  Terminal var  mean: {float(jnp.mean(var_paths[:, -1])):.6f}")

    # Test 4: Differentiability via jax.grad w.r.t. S0
    print("\nTest 4: Differentiability (jax.grad w.r.t. S0)")

    def mean_terminal_spot(s0):
        sp, _ = simulate_heston(
            key, s0, v0, r, q, kappa, theta, alpha, rho, T, n_steps, n_paths
        )
        return jnp.mean(sp[:, -1])

    grad_val = jax.grad(mean_terminal_spot)(S0)
    print(f"  Gradient w.r.t. S0: {float(grad_val):.6f}")
    assert jnp.isfinite(grad_val), "Gradient must be finite"

    # Test 5: Differentiability w.r.t. v0
    print("\nTest 5: Differentiability (jax.grad w.r.t. v0)")

    def mean_terminal_v0(v0_):
        sp, _ = simulate_heston(
            key, S0, v0_, r, q, kappa, theta, alpha, rho, T, n_steps, n_paths
        )
        return jnp.mean(sp[:, -1])

    grad_v0 = jax.grad(mean_terminal_v0)(v0)
    print(f"  Gradient w.r.t. v0: {float(grad_v0):.6f}")
    assert jnp.isfinite(grad_v0), "Gradient w.r.t. v0 must be finite"

    # Test 6: from_normals variant
    print("\nTest 6: simulate_heston_from_normals")
    key_z1, key_z2 = jax.random.split(key)
    Z1 = jax.random.normal(key_z1, shape=(n_paths, n_steps))
    Z2 = jax.random.normal(key_z2, shape=(n_paths, n_steps))
    sp2, vp2 = simulate_heston_from_normals(
        Z1, Z2, S0, v0, r, q, kappa, theta, alpha, rho, T, n_steps
    )
    print(f"  Spot shape: {sp2.shape}")
    assert sp2.shape == (n_paths, n_steps + 1)
    assert vp2.shape == (n_paths, n_steps + 1)
    assert jnp.all(sp2 > 0), "from_normals spot paths must be positive"
    print("  All spot > 0: True")

    print("\n✓ All smoke tests passed")

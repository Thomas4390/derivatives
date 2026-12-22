"""
JAX GBM Simulator
==================

Pure-functional GBM simulation in JAX for differentiability via jax.grad.

Author: Thomas Vaudescal
Created: 2026
"""

from __future__ import annotations

import functools

import jax
import jax.numpy as jnp


@functools.partial(jax.jit, static_argnums=(6, 7))
def simulate_gbm(
    key: jax.Array,
    S0: float,
    r: float,
    q: float,
    sigma: float,
    T: float,
    n_steps: int,
    n_paths: int,
) -> jax.Array:
    """Simulate GBM paths in JAX. Returns (n_paths, n_steps+1) array.

    Parameters
    ----------
    key : jax.Array
        JAX PRNG key for reproducibility.
    S0 : float
        Initial spot price.
    r : float
        Risk-free rate.
    q : float
        Dividend yield.
    sigma : float
        Volatility.
    T : float
        Time to maturity in years.
    n_steps : int
        Number of time steps.
    n_paths : int
        Number of simulation paths.

    Returns
    -------
    jax.Array
        Price paths of shape (n_paths, n_steps+1). First column is S0.
    """
    dt = T / n_steps
    drift = (r - q - 0.5 * sigma**2) * dt
    diffusion = sigma * jnp.sqrt(dt)

    # Generate all random normals at once: (n_steps, n_paths)
    Z = jax.random.normal(key, shape=(n_steps, n_paths))

    # Log-returns for each step
    log_returns = drift + diffusion * Z  # (n_steps, n_paths)

    # Cumulative sum of log-returns, prepend 0 for initial value
    cum_log_returns = jnp.concatenate(
        [jnp.zeros((1, n_paths)), jnp.cumsum(log_returns, axis=0)], axis=0
    )  # (n_steps+1, n_paths)

    # Convert to prices
    paths = S0 * jnp.exp(cum_log_returns)  # (n_steps+1, n_paths)

    return paths.T  # (n_paths, n_steps+1)


@functools.partial(jax.jit, static_argnums=(6,))
def simulate_gbm_from_normals(
    Z: jax.Array,
    S0: float,
    r: float,
    q: float,
    sigma: float,
    T: float,
    n_steps: int,
) -> jax.Array:
    """Simulate GBM from pre-generated normal samples.

    Parameters
    ----------
    Z : jax.Array
        Normal samples of shape (n_paths, n_steps).
    S0 : float
        Initial spot price.
    r : float
        Risk-free rate.
    q : float
        Dividend yield.
    sigma : float
        Volatility.
    T : float
        Time to maturity in years.
    n_steps : int
        Number of time steps (must match Z.shape[1]).

    Returns
    -------
    jax.Array
        Price paths of shape (n_paths, n_steps+1). First column is S0.
    """
    dt = T / n_steps
    drift = (r - q - 0.5 * sigma**2) * dt
    diffusion = sigma * jnp.sqrt(dt)
    n_paths = Z.shape[0]

    log_returns = drift + diffusion * Z  # (n_paths, n_steps)
    cum_log_returns = jnp.concatenate(
        [jnp.zeros((n_paths, 1)), jnp.cumsum(log_returns, axis=1)], axis=1
    )
    return S0 * jnp.exp(cum_log_returns)  # (n_paths, n_steps+1)


# =============================================================================
# Smoke Test
# =============================================================================

if __name__ == "__main__":
    print("=" * 50)
    print("JAX GBM Simulator Smoke Test")
    print("=" * 50)

    import jax
    import jax.numpy as jnp

    key = jax.random.PRNGKey(42)

    S0, r, q, sigma, T = 100.0, 0.05, 0.02, 0.2, 1.0
    n_steps, n_paths = 50, 1000

    # Test 1: Basic simulation shape
    print("\nTest 1: Basic simulation")
    paths = simulate_gbm(key, S0, r, q, sigma, T, n_steps, n_paths)
    print(f"  Shape: {paths.shape}")
    assert paths.shape == (n_paths, n_steps + 1), f"Expected ({n_paths}, {n_steps + 1})"

    # Test 2: Initial value pinned to S0
    print("\nTest 2: Initial value")
    assert jnp.allclose(paths[:, 0], S0), "First column must equal S0"
    print(f"  paths[:, 0] mean: {float(jnp.mean(paths[:, 0])):.4f} (expected {S0})")

    # Test 3: Positivity
    print("\nTest 3: Positivity")
    assert jnp.all(paths > 0), "All paths must be positive"
    print("  All positive: True")
    print(f"  Terminal mean: {float(jnp.mean(paths[:, -1])):.4f}")

    # Test 4: Differentiability via jax.grad
    print("\nTest 4: Differentiability (jax.grad w.r.t. S0)")

    def mean_terminal(s0):
        p = simulate_gbm(key, s0, r, q, sigma, T, n_steps, n_paths)
        return jnp.mean(p[:, -1])

    grad_fn = jax.grad(mean_terminal)
    grad_val = grad_fn(S0)
    print(f"  Gradient w.r.t. S0: {float(grad_val):.6f}")
    assert jnp.isfinite(grad_val), "Gradient must be finite"

    # Test 5: from_normals variant
    print("\nTest 5: simulate_gbm_from_normals")
    Z = jax.random.normal(key, shape=(n_paths, n_steps))
    paths2 = simulate_gbm_from_normals(Z, S0, r, q, sigma, T, n_steps)
    print(f"  Shape: {paths2.shape}")
    assert paths2.shape == (n_paths, n_steps + 1)
    assert jnp.all(paths2 > 0), "from_normals paths must be positive"
    print("  All positive: True")

    print("\n✓ All smoke tests passed")

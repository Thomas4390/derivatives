"""
JAX Merton Jump-Diffusion Simulator
=====================================

Euler discretization of Merton (1976) jump-diffusion in JAX.

Model:
    dS = (r - q - lam * k) * S * dt + sigma * S * dW + (J - 1) * S * dN

Where k = exp(alpha_j + 0.5 * sigma_j^2) - 1 (compensator).

Author: Thomas Vaudescal
Created: 2026
"""

from __future__ import annotations

import functools

import jax
import jax.numpy as jnp

from backend.utils.jump import lognormal_jump_compensator_jax


def _simulate_merton_core(
    Z_diffusion: jax.Array,
    S0: float,
    r: float,
    q: float,
    sigma: float,
    dt: float,
    n_steps: int,
    key_jumps: jax.Array,
    lam: float,
    alpha_j: float,
    sigma_j: float,
) -> jax.Array:
    """Core Merton simulation from pre-computed diffusion normals."""
    n_paths = Z_diffusion.shape[0]

    # Compensator for risk-neutral pricing
    k = lognormal_jump_compensator_jax(alpha_j, sigma_j)
    # Gradient flows through drift compensator; stop_gradient only on Poisson (non-differentiable)
    compensated_drift = (r - q - lam * k - 0.5 * sigma**2) * dt

    # Pre-generate all jump counts and sizes
    key_n, key_j = jax.random.split(key_jumps)
    # Poisson sampler is not differentiable w.r.t. its rate — stop_gradient required here
    jump_counts = jax.random.poisson(
        key_n, jax.lax.stop_gradient(lam) * dt, shape=(n_paths, n_steps)
    )
    # One-draw-per-step compound Poisson with the EXACT conditional law: the sum
    # of N_t iid N(alpha_j, sigma_j^2) jumps is N(N_t*alpha_j, N_t*sigma_j^2), so
    # the std scales as sqrt(N_t), not N_t. Still one draw per step and fully
    # differentiable w.r.t. alpha_j, sigma_j (jump_counts is stop_gradient'd).
    Z_jump = jax.random.normal(key_j, shape=(n_paths, n_steps))
    log_jump = jump_counts * alpha_j + jnp.sqrt(jump_counts) * sigma_j * Z_jump

    # Log-returns per step
    diffusion = sigma * jnp.sqrt(dt) * Z_diffusion
    log_returns = compensated_drift + diffusion + log_jump

    # Cumulative sum → paths
    cum_log_returns = jnp.concatenate(
        [jnp.zeros((n_paths, 1)), jnp.cumsum(log_returns, axis=1)], axis=1
    )
    return S0 * jnp.exp(cum_log_returns)


@functools.partial(jax.jit, static_argnums=(6, 7))
def simulate_merton(
    key: jax.Array,
    S0: float,
    r: float,
    q: float,
    sigma: float,
    T: float,
    n_steps: int,
    n_paths: int,
    lam: float = 0.0,
    alpha_j: float = 0.0,
    sigma_j: float = 0.0,
) -> jax.Array:
    """Simulate Merton jump-diffusion paths in JAX.
    Returns paths of shape (n_paths, n_steps + 1).
    """
    dt = T / n_steps
    key_z, key_jumps = jax.random.split(key)
    Z_diffusion = jax.random.normal(key_z, shape=(n_paths, n_steps))
    return _simulate_merton_core(
        Z_diffusion,
        S0,
        r,
        q,
        sigma,
        dt,
        n_steps,
        key_jumps,
        lam,
        alpha_j,
        sigma_j,
    )


@functools.partial(jax.jit, static_argnums=(6,))
def simulate_merton_from_normals(
    Z: jax.Array,
    S0: float,
    r: float,
    q: float,
    sigma: float,
    T: float,
    n_steps: int,
    key_jumps: jax.Array,
    lam: float = 0.0,
    alpha_j: float = 0.0,
    sigma_j: float = 0.0,
) -> jax.Array:
    """Simulate Merton from pre-generated Sobol normals for diffusion.
    Z: (n_paths, n_steps) normal samples for diffusion.
    key_jumps: JAX PRNGKey for Poisson draws (required, always pseudo-random).
    """
    dt = T / n_steps
    return _simulate_merton_core(
        Z,
        S0,
        r,
        q,
        sigma,
        dt,
        n_steps,
        key_jumps,
        lam,
        alpha_j,
        sigma_j,
    )


# =============================================================================
# Smoke Test
# =============================================================================

if __name__ == "__main__":
    print("=" * 50)
    print("JAX Merton Jump-Diffusion Simulator Smoke Test")
    print("=" * 50)

    import jax
    import jax.numpy as jnp

    key = jax.random.PRNGKey(42)

    S0, r, q, sigma, T = 100.0, 0.05, 0.0, 0.2, 1.0
    n_steps, n_paths = 50, 1000
    lam, alpha_j, sigma_j = 1.0, -0.05, 0.1

    # Test 1: Basic simulation shape (with jumps)
    print("\nTest 1: Basic simulation (with jumps)")
    paths = simulate_merton(
        key,
        S0,
        r,
        q,
        sigma,
        T,
        n_steps,
        n_paths,
        lam=lam,
        alpha_j=alpha_j,
        sigma_j=sigma_j,
    )
    print(f"  Shape: {paths.shape}")
    assert paths.shape == (n_paths, n_steps + 1)

    # Test 2: Initial value pinned to S0
    print("\nTest 2: Initial value")
    assert jnp.allclose(paths[:, 0], S0), "First column must equal S0"
    print(f"  paths[:, 0] mean: {float(jnp.mean(paths[:, 0])):.4f} (expected {S0})")

    # Test 3: Positivity
    print("\nTest 3: Positivity")
    assert jnp.all(paths > 0), "All paths must be positive"
    print("  All positive: True")
    print(f"  Terminal mean: {float(jnp.mean(paths[:, -1])):.4f}")

    # Test 4: Jump impact — jumps shift terminal distribution
    print("\nTest 4: Jump impact (compare with/without jumps)")
    paths_nojump = simulate_merton(
        key,
        S0,
        r,
        q,
        sigma,
        T,
        n_steps,
        n_paths,
        lam=0.0,
        alpha_j=0.0,
        sigma_j=0.0,
    )
    mean_jump = float(jnp.mean(paths[:, -1]))
    mean_nojump = float(jnp.mean(paths_nojump[:, -1]))
    print(f"  Terminal mean (with jumps):    {mean_jump:.4f}")
    print(f"  Terminal mean (without jumps): {mean_nojump:.4f}")
    # With negative alpha_j the jump component depresses the mean
    assert mean_jump != mean_nojump, "Jump paths should differ from pure diffusion"
    print("  Distributions differ: True")

    # Test 5: Differentiability via jax.grad w.r.t. S0
    print("\nTest 5: Differentiability (jax.grad w.r.t. S0)")

    def mean_terminal(s0):
        p = simulate_merton(
            key,
            s0,
            r,
            q,
            sigma,
            T,
            n_steps,
            n_paths,
            lam=lam,
            alpha_j=alpha_j,
            sigma_j=sigma_j,
        )
        return jnp.mean(p[:, -1])

    grad_val = jax.grad(mean_terminal)(S0)
    print(f"  Gradient w.r.t. S0: {float(grad_val):.6f}")
    assert jnp.isfinite(grad_val), "Gradient must be finite"

    # Test 6: from_normals variant
    print("\nTest 6: simulate_merton_from_normals")
    key_z, key_j = jax.random.split(key)
    Z = jax.random.normal(key_z, shape=(n_paths, n_steps))
    paths2 = simulate_merton_from_normals(
        Z,
        S0,
        r,
        q,
        sigma,
        T,
        n_steps,
        key_j,
        lam=lam,
        alpha_j=alpha_j,
        sigma_j=sigma_j,
    )
    print(f"  Shape: {paths2.shape}")
    assert paths2.shape == (n_paths, n_steps + 1)
    assert jnp.all(paths2 > 0), "from_normals paths must be positive"
    print("  All positive: True")

    print("\n✓ All smoke tests passed")

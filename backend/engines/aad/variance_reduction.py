"""
Variance Reduction
==================

Sobol quasi-MC and antithetic variates for AAD Monte Carlo.

Author: Thomas Vaudescal
Created: 2026
"""

from __future__ import annotations

import numpy as np
import jax
import jax.numpy as jnp
from scipy.stats import qmc, norm


def sobol_normal_samples(
    n_paths: int,
    n_steps: int,
    n_dims: int = 1,
    skip: int = 0,
    seed: int = 0,
) -> jax.Array:
    """Generate quasi-random normal samples via Sobol sequences.

    Sobol samples are constants for jax.grad — the AD tape
    does not differentiate through random number generation.

    Parameters
    ----------
    n_paths : int
        Number of Monte Carlo paths.
    n_steps : int
        Number of time steps per path.
    n_dims : int
        Number of asset dimensions (default 1 for single-asset).
    skip : int
        Number of initial Sobol points to skip (fast-forward).
    seed : int
        Seed for Sobol scrambling (controls reproducibility).

    Returns
    -------
    jnp.ndarray
        Normal samples of shape (n_paths, n_steps) when n_dims == 1,
        or (n_paths, n_steps, n_dims) otherwise.
    """
    total_dims = n_steps * n_dims
    sampler = qmc.Sobol(d=total_dims, scramble=True, seed=seed)

    if skip > 0:
        sampler.fast_forward(skip)

    uniform_samples = sampler.random(n_paths)
    normal_samples = norm.ppf(np.clip(uniform_samples, 1e-10, 1 - 1e-10))

    result = jnp.array(normal_samples)
    if n_dims == 1:
        return result  # (n_paths, n_steps)
    return result.reshape(n_paths, n_steps, n_dims)


def antithetic_paths(Z: jax.Array) -> jax.Array:
    """Double paths by adding negated copies. (n, d) -> (2n, d).

    Parameters
    ----------
    Z : jnp.ndarray
        Normal samples of shape (n, d).

    Returns
    -------
    jnp.ndarray
        Concatenation of Z and -Z along axis 0, shape (2n, d).
    """
    return jnp.concatenate([Z, -Z], axis=0)


if __name__ == "__main__":
    print("=" * 50)
    print("Variance Reduction Smoke Test")
    print("=" * 50)
    import jax.numpy as jnp

    # Sobol samples
    Z = sobol_normal_samples(1000, 50)
    print(f"Sobol shape: {Z.shape}")
    assert Z.shape == (1000, 50)

    # Should be approximately standard normal
    print(f"Mean: {float(jnp.mean(Z)):.4f}")
    print(f"Std: {float(jnp.std(Z)):.4f}")
    assert abs(float(jnp.mean(Z))) < 0.1
    assert abs(float(jnp.std(Z)) - 1.0) < 0.1

    # Multi-dim
    Z_2d = sobol_normal_samples(1000, 50, n_dims=2)
    print(f"Sobol 2D shape: {Z_2d.shape}")
    assert Z_2d.shape == (1000, 50, 2)

    # Antithetic
    Z_anti = antithetic_paths(Z)
    print(f"Antithetic shape: {Z_anti.shape}")
    assert Z_anti.shape == (2000, 50)
    # Mean should be closer to zero
    print(f"Antithetic mean: {float(jnp.mean(Z_anti)):.6f}")

    print("\n✓ All smoke tests passed")

"""
JAX Bates Simulator
====================

Euler discretization of Bates (1996) stochastic volatility + jumps in JAX.

Model:
    dS = (r - q - lam * k) * S * dt + sqrt(V) * S * dW_S + (J - 1) * S * dN
    dV = kappa * (theta - V) * dt + alpha * sqrt(V) * dW_V
    Corr(dW_S, dW_V) = rho

Author: Thomas Vaudescal
Created: 2026
"""

from __future__ import annotations

import functools

import jax
import jax.numpy as jnp

from backend.utils.constants.numerical import VAR_FLOOR
from backend.engines.aad.heston_simulator import _correlate_increments
from backend.utils.jump import lognormal_jump_compensator_jax


def _simulate_bates_core(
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
    n_steps: int,
    key_jumps: jax.Array,
    lam: float,
    alpha_j: float,
    sigma_j: float,
) -> tuple[jax.Array, jax.Array]:
    """Core Bates simulation from pre-computed correlated increments.
    Variance: full truncation scheme (same as heston_simulator, floor 1e-8).
    Spot: Heston diffusion + Poisson compound jumps.
    """
    n_paths = dW_S.shape[0]

    k = lognormal_jump_compensator_jax(alpha_j, sigma_j)

    key_n, key_j = jax.random.split(key_jumps)
    jump_counts = jax.random.poisson(
        key_n, jax.lax.stop_gradient(lam) * dt, shape=(n_paths, n_steps)
    )
    # Exact conditional law: sum of N_t iid N(alpha_j, sigma_j^2) jumps is
    # N(N_t*alpha_j, N_t*sigma_j^2), so the std scales as sqrt(N_t), not N_t.
    Z_jump = jax.random.normal(key_j, shape=(n_paths, n_steps))
    log_jump = jump_counts * alpha_j + jnp.sqrt(jump_counts) * sigma_j * Z_jump

    @jax.checkpoint
    def step(carry, t_idx):
        S, V = carry
        V_pos = jnp.maximum(V, VAR_FLOOR)
        sqrt_V = jnp.sqrt(V_pos)

        compensated_drift = (r - q - lam * k - 0.5 * V_pos) * dt
        S_new = S * jnp.exp(
            compensated_drift + sqrt_V * dW_S[:, t_idx] + log_jump[:, t_idx]
        )
        V_new = V + kappa * (theta - V_pos) * dt + alpha * sqrt_V * dW_V[:, t_idx]
        return (S_new, V_new), (S_new, V_new)

    init = (jnp.full(n_paths, S0), jnp.full(n_paths, v0))
    _, (S_all, V_all) = jax.lax.scan(step, init, jnp.arange(n_steps))

    S_paths = jnp.concatenate([jnp.full((1, n_paths), S0), S_all], axis=0).T
    V_paths = jnp.concatenate([jnp.full((1, n_paths), v0), V_all], axis=0).T
    return S_paths, V_paths


@functools.partial(jax.jit, static_argnums=(10, 11))
def simulate_bates(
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
    lam: float = 0.0,
    alpha_j: float = 0.0,
    sigma_j: float = 0.0,
) -> tuple[jax.Array, jax.Array]:
    """Simulate Bates SDE paths in JAX.
    Returns (spot_paths, var_paths) each of shape (n_paths, n_steps + 1).
    """
    dt = T / n_steps
    key_s, key_v, key_jumps = jax.random.split(key, 3)
    Z1 = jax.random.normal(key_s, shape=(n_paths, n_steps))
    Z2 = jax.random.normal(key_v, shape=(n_paths, n_steps))
    dW_S, dW_V = _correlate_increments(Z1, Z2, rho, jnp.sqrt(dt))
    return _simulate_bates_core(
        dW_S,
        dW_V,
        S0,
        v0,
        r,
        q,
        kappa,
        theta,
        alpha,
        dt,
        n_steps,
        key_jumps,
        lam,
        alpha_j,
        sigma_j,
    )


@functools.partial(jax.jit, static_argnums=(11,))
def simulate_bates_from_normals(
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
    key_jumps: jax.Array,
    lam: float = 0.0,
    alpha_j: float = 0.0,
    sigma_j: float = 0.0,
) -> tuple[jax.Array, jax.Array]:
    """Simulate Bates from pre-generated Sobol normals for spot/vol diffusion.
    key_jumps: JAX PRNGKey for Poisson draws (required, always pseudo-random).
    """
    dt = T / n_steps
    dW_S, dW_V = _correlate_increments(Z1, Z2, rho, jnp.sqrt(dt))
    return _simulate_bates_core(
        dW_S,
        dW_V,
        S0,
        v0,
        r,
        q,
        kappa,
        theta,
        alpha,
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
    print("JAX Bates Simulator Smoke Test")
    print("=" * 50)

    import jax
    import jax.numpy as jnp

    key = jax.random.PRNGKey(42)

    S0, v0 = 100.0, 0.04
    r, q = 0.05, 0.0
    kappa, theta, alpha, rho = 2.0, 0.04, 0.3, -0.7
    T = 1.0
    n_steps, n_paths = 50, 1000
    lam, alpha_j, sigma_j = 1.0, -0.05, 0.1

    # Test 1: Basic simulation shape (with jumps)
    print("\nTest 1: Basic simulation (with jumps)")
    spot_paths, var_paths = simulate_bates(
        key,
        S0,
        v0,
        r,
        q,
        kappa,
        theta,
        alpha,
        rho,
        T,
        n_steps,
        n_paths,
        lam=lam,
        alpha_j=alpha_j,
        sigma_j=sigma_j,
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

    # Test 4: Jump impact — compare with pure Heston (lam=0)
    print("\nTest 4: Jump impact (compare with/without jumps)")
    sp_nojump, _ = simulate_bates(
        key,
        S0,
        v0,
        r,
        q,
        kappa,
        theta,
        alpha,
        rho,
        T,
        n_steps,
        n_paths,
        lam=0.0,
        alpha_j=0.0,
        sigma_j=0.0,
    )
    mean_jump = float(jnp.mean(spot_paths[:, -1]))
    mean_nojump = float(jnp.mean(sp_nojump[:, -1]))
    print(f"  Terminal mean (Bates with jumps): {mean_jump:.4f}")
    print(f"  Terminal mean (Heston no jumps):  {mean_nojump:.4f}")
    assert mean_jump != mean_nojump, "Jump paths should differ from pure Heston"
    print("  Distributions differ: True")

    # Test 5: Differentiability via jax.grad w.r.t. S0
    print("\nTest 5: Differentiability (jax.grad w.r.t. S0)")

    def mean_terminal_spot(s0):
        sp, _ = simulate_bates(
            key,
            s0,
            v0,
            r,
            q,
            kappa,
            theta,
            alpha,
            rho,
            T,
            n_steps,
            n_paths,
            lam=lam,
            alpha_j=alpha_j,
            sigma_j=sigma_j,
        )
        return jnp.mean(sp[:, -1])

    grad_val = jax.grad(mean_terminal_spot)(S0)
    print(f"  Gradient w.r.t. S0: {float(grad_val):.6f}")
    assert jnp.isfinite(grad_val), "Gradient must be finite"

    # Test 6: Differentiability w.r.t. v0
    print("\nTest 6: Differentiability (jax.grad w.r.t. v0)")

    def mean_terminal_v0(v0_):
        sp, _ = simulate_bates(
            key,
            S0,
            v0_,
            r,
            q,
            kappa,
            theta,
            alpha,
            rho,
            T,
            n_steps,
            n_paths,
            lam=lam,
            alpha_j=alpha_j,
            sigma_j=sigma_j,
        )
        return jnp.mean(sp[:, -1])

    grad_v0 = jax.grad(mean_terminal_v0)(v0)
    print(f"  Gradient w.r.t. v0: {float(grad_v0):.6f}")
    assert jnp.isfinite(grad_v0), "Gradient w.r.t. v0 must be finite"

    # Test 7: from_normals variant
    print("\nTest 7: simulate_bates_from_normals")
    key_z1, key_z2, key_j = jax.random.split(key, 3)
    Z1 = jax.random.normal(key_z1, shape=(n_paths, n_steps))
    Z2 = jax.random.normal(key_z2, shape=(n_paths, n_steps))
    sp2, vp2 = simulate_bates_from_normals(
        Z1,
        Z2,
        S0,
        v0,
        r,
        q,
        kappa,
        theta,
        alpha,
        rho,
        T,
        n_steps,
        key_j,
        lam=lam,
        alpha_j=alpha_j,
        sigma_j=sigma_j,
    )
    print(f"  Spot shape: {sp2.shape}")
    assert sp2.shape == (n_paths, n_steps + 1)
    assert vp2.shape == (n_paths, n_steps + 1)
    assert jnp.all(sp2 > 0), "from_normals spot paths must be positive"
    print("  All spot > 0: True")

    print("\n✓ All smoke tests passed")

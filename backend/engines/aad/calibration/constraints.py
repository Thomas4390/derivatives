"""
Heston Parameter Constraints
==============================

JAX-differentiable reparametrization mapping unconstrained R^5
to valid Heston parameter space, and vice versa.

Mapping:
    v0    = softplus(raw[0])    > 0
    kappa = softplus(raw[1])    > 0
    theta = softplus(raw[2])    > 0
    alpha    = softplus(raw[3])    > 0
    rho   = tanh(raw[4])        in (-1, 1)

The Feller condition (2*kappa*theta >= alpha^2) is NOT enforced by the
reparametrization (too restrictive). Instead, a soft penalty is provided
as an additional residual for the least-squares objective.

Author: Thomas Vaudescal
Created: 2026
"""

from __future__ import annotations

import jax
import jax.numpy as jnp


def raw_to_heston(raw: jax.Array) -> jax.Array:
    """Map unconstrained R^5 to valid Heston parameters.

    Parameters
    ----------
    raw : jnp.ndarray
        Unconstrained parameters, shape (5,).

    Returns
    -------
    jnp.ndarray
        [v0, kappa, theta, alpha, rho], shape (5,).
    """
    v0 = jax.nn.softplus(raw[0])
    kappa = jax.nn.softplus(raw[1])
    theta = jax.nn.softplus(raw[2])
    alpha = jax.nn.softplus(raw[3])
    rho = jnp.tanh(raw[4])
    return jnp.array([v0, kappa, theta, alpha, rho])


def heston_to_raw(params: jax.Array) -> jax.Array:
    """Map valid Heston parameters to unconstrained R^5 (inverse of raw_to_heston).

    Parameters
    ----------
    params : jnp.ndarray
        [v0, kappa, theta, alpha, rho], shape (5,).

    Returns
    -------
    jnp.ndarray
        Unconstrained parameters, shape (5,).
    """
    v0, kappa, theta, alpha, rho = params[0], params[1], params[2], params[3], params[4]
    # inverse softplus: log(exp(x) - 1) = x + log(1 - exp(-x))
    raw_0 = _inverse_softplus(v0)
    raw_1 = _inverse_softplus(kappa)
    raw_2 = _inverse_softplus(theta)
    raw_3 = _inverse_softplus(alpha)
    # inverse tanh = arctanh = 0.5 * log((1+x)/(1-x))
    rho_clamped = jnp.clip(rho, -0.999, 0.999)
    raw_4 = jnp.arctanh(rho_clamped)
    return jnp.array([raw_0, raw_1, raw_2, raw_3, raw_4])


def _inverse_softplus(x: jax.Array) -> jax.Array:
    """Inverse of softplus: log(exp(x) - 1).

    Numerically stable for large x where exp(x) overflows. Uses the JAX
    "double where" pattern: ``jnp.where`` evaluates BOTH branches, so for large
    x the ``log(expm1(x))`` branch overflows to inf and back-propagates NaN
    gradients even though it is unused. Feed that branch a safe value wherever
    the large-x branch is selected so both branches stay finite under grad.
    """
    is_large = x > 20.0
    safe_x = jnp.where(is_large, 1.0, jnp.maximum(x, 1e-10))
    return jnp.where(is_large, x, jnp.log(jnp.expm1(safe_x)))


def feller_penalty(
    v0: jax.Array, kappa: jax.Array, theta: jax.Array, alpha: jax.Array
) -> jax.Array:
    """Soft Feller condition penalty.

    Returns a smooth approximation of relu(alpha^2 - 2*kappa*theta), which is
    near-zero when Feller is satisfied and positive when violated.
    Uses softplus with a sharpness parameter for smooth IFT Jacobians.

    Parameters
    ----------
    v0 : float
        Initial variance (unused, kept for API consistency).
    kappa, theta, alpha : float
        Heston parameters.

    Returns
    -------
    float
        Non-negative penalty value.
    """
    violation = alpha**2 - 2.0 * kappa * theta
    # Sharpness controls how tightly softplus approximates relu.
    # Higher values → closer to relu but steeper (still smooth) transition.
    # At sharpness=50, penalty < 1e-3 when Feller margin is 0.07.
    sharpness = 50.0
    return jax.nn.softplus(violation * sharpness) / sharpness


if __name__ == "__main__":
    print("=" * 50)
    print("Heston Constraints Smoke Test")
    print("=" * 50)

    # Round-trip test
    params = jnp.array([0.04, 2.0, 0.04, 0.3, -0.7])
    raw = heston_to_raw(params)
    recovered = raw_to_heston(raw)
    print(f"  Original:  {params}")
    print(f"  Raw:       {raw}")
    print(f"  Recovered: {recovered}")
    assert jnp.allclose(recovered, params, atol=1e-5), (
        f"Round-trip failed: {recovered} != {params}"
    )
    print("  Round-trip: OK")

    # Feller check
    penalty_ok = feller_penalty(0.04, 2.0, 0.04, 0.3)
    print(f"  Feller penalty (satisfied): {float(penalty_ok):.6f}")
    assert penalty_ok == 0.0 or penalty_ok < 1e-6

    penalty_bad = feller_penalty(0.04, 0.5, 0.01, 0.5)
    print(f"  Feller penalty (violated): {float(penalty_bad):.6f}")
    assert penalty_bad > 0

    # Differentiability
    def loss(raw_vals):
        p = raw_to_heston(raw_vals)
        return jnp.sum(p**2)

    grad = jax.grad(loss)(raw)
    print(f"  Grad shape: {grad.shape}")
    assert jnp.all(jnp.isfinite(grad))

    print("\n  All smoke tests passed")

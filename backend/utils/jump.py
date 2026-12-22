"""
Jump Compensator
================

Single source of truth for the lognormal jump-size compensator shared by the
Merton and Bates jump-diffusion models::

    k = E[J - 1] = exp(alpha_j + 0.5 * sigma_j**2) - 1

where the jump multiplier ``J`` is lognormal with ``ln J ~ N(alpha_j,
sigma_j**2)``. Subtracting ``lam * k`` from the risk-neutral drift
restores the martingale property of the discounted asset price.

Three numerically identical variants are provided so the exact same scalar
formula can be reused from every execution backend without re-implementing it:

- :func:`lognormal_jump_compensator`      -- pure-Python / NumPy call sites
- :func:`lognormal_jump_compensator_njit` -- Numba ``@njit`` (force-inlined,
  safe to call from inside other ``@njit`` kernels, including
  ``parallel=True`` path simulators, with no call overhead)
- :func:`lognormal_jump_compensator_jax`  -- JAX (pure ``jnp`` expression,
  fully differentiable -- the gradient must flow through the drift
  compensator). ``jax.numpy`` is imported lazily so this module stays
  importable on the JAX-free ``light`` branch.

All inputs are scalars: ``alpha_j`` and ``sigma_j`` are model parameters, never
vectors, at every call site.

Author: Thomas Vaudescal
Created: 2026
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

from numba import njit

if TYPE_CHECKING:
    from jax import Array as JaxArray


def lognormal_jump_compensator(alpha_j: float, sigma_j: float) -> float:
    """Return the lognormal jump compensator ``exp(alpha_j + 0.5*sigma_j**2) - 1``.

    Pure-Python reference implementation (bit-identical to ``np.exp`` for
    scalar float64 inputs).

    Parameters
    ----------
    alpha_j
        Mean of the log jump size.
    sigma_j
        Standard deviation of the log jump size.

    Returns
    -------
    float
        The risk-neutral jump compensator ``k = E[J - 1]``.
    """
    return math.exp(alpha_j + 0.5 * sigma_j**2) - 1.0


@njit(cache=True, fastmath=True, inline="always")
def lognormal_jump_compensator_njit(alpha_j: float, sigma_j: float) -> float:
    """Numba variant of :func:`lognormal_jump_compensator`.

    Force-inlined (``inline="always"``) so call sites inside hot ``@njit``
    kernels -- including ``parallel=True`` Monte-Carlo path simulators --
    keep the original inline ``exp`` semantics with zero call overhead.
    """
    return math.exp(alpha_j + 0.5 * sigma_j**2) - 1.0


def lognormal_jump_compensator_jax(alpha_j: float, sigma_j: float) -> JaxArray:
    """JAX variant of :func:`lognormal_jump_compensator`.

    Pure ``jnp`` expression with no ``stop_gradient`` and no control flow, so
    the gradient flows through the drift compensator (required by the AAD
    simulators and calibrators). ``jax.numpy`` is imported lazily to keep this
    module importable without JAX installed (e.g. on the ``light`` branch).
    """
    import jax.numpy as jnp

    return jnp.exp(alpha_j + 0.5 * sigma_j**2) - 1.0

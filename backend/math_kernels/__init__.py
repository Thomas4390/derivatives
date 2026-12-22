"""
Math Kernels Package
====================

Shared pure-numeric Numba-optimized kernel layer consumed by ``instruments``
and ``engines``.

Architecture
------------
``math_kernels`` isolates stateless, JIT-compiled numerical building blocks
from higher-level domain objects (``Instrument``, ``Model``, ``PricingEngine``):

- ``payoff_kernels``: Vectorized payoff evaluation (vanilla, digital, Asian,
  barriers) shared by instruments and pricing engines.
- ``structured``: Numba-compiled structured-product path evaluators
  (autocallables, conditional coupons, participation notes, terminal payoffs)
  consumed by ``backend.engines.structured``.
- ``sde_kernels``: Euler, Milstein, Heston QE, and Merton jump discretization
  step kernels.
- ``random``: Correlated Brownian motion, Cholesky, Box-Muller, and antithetic
  variate generators.
- ``regression``: Longstaff-Schwartz polynomial/Laguerre regression for
  American exercise continuation values.

All functions are JIT-compiled with Numba for high-throughput execution and
can also be invoked directly for research, prototyping, or validation.

Example
-------
    from backend.math_kernels import gbm_exact_step, call_payoff_vec
    import numpy as np

    # Simulate GBM paths manually
    dt = 1/252
    paths = np.zeros((10000, 252))
    paths[:, 0] = 100.0
    for t in range(1, 252):
        dW = np.random.randn(10000) * np.sqrt(dt)
        paths[:, t] = gbm_exact_step(paths[:, t-1], 0.05, 0.2, dt, dW)

    # Evaluate payoffs
    payoffs = call_payoff_vec(paths[:, -1], 100.0)

Author: Thomas Vaudescal
Created: 2026
"""

from backend.math_kernels.payoff_kernels import (
    asian_arithmetic_payoff,
    barrier_down_out_put_payoff,
    barrier_up_out_call_payoff,
    butterfly_payoff,
    call_payoff,
    call_payoff_vec,
    digital_call_payoff,
    digital_call_payoff_vec,
    digital_put_payoff,
    digital_put_payoff_vec,
    put_payoff,
    put_payoff_vec,
    straddle_payoff,
    strangle_payoff,
)
from backend.math_kernels.random import (
    box_muller_transform,
    cholesky_transform,
    compute_cholesky,
    generate_antithetic_brownian,
    generate_antithetic_normals,
    generate_correlated_brownian,
    generate_correlated_normals,
    generate_normal,
    generate_normal_2d,
)
from backend.math_kernels.regression import (
    continuation_value,
    laguerre_basis,
    lstsq_regression,
    polynomial_basis,
)
from backend.math_kernels.sde_kernels import (
    euler_step,
    gbm_euler_step,
    gbm_exact_step,
    heston_euler_step,
    heston_qe_step,
    heston_reflection_step,
    heston_spot_step,
    heston_truncation_step,
    merton_jump_step,
    milstein_step,
)

__all__ = [
    # SDE kernels
    "euler_step",
    "milstein_step",
    "gbm_exact_step",
    "gbm_euler_step",
    "heston_euler_step",
    "heston_truncation_step",
    "heston_reflection_step",
    "heston_qe_step",
    "heston_spot_step",
    "merton_jump_step",
    # Random
    "generate_normal",
    "generate_normal_2d",
    "generate_correlated_normals",
    "generate_correlated_brownian",
    "generate_antithetic_normals",
    "generate_antithetic_brownian",
    "cholesky_transform",
    "compute_cholesky",
    "box_muller_transform",
    # Payoffs
    "call_payoff",
    "put_payoff",
    "call_payoff_vec",
    "put_payoff_vec",
    "digital_call_payoff",
    "digital_put_payoff",
    "digital_call_payoff_vec",
    "digital_put_payoff_vec",
    "straddle_payoff",
    "strangle_payoff",
    "butterfly_payoff",
    "asian_arithmetic_payoff",
    "barrier_up_out_call_payoff",
    "barrier_down_out_put_payoff",
    # Regression
    "laguerre_basis",
    "polynomial_basis",
    "lstsq_regression",
    "continuation_value",
]

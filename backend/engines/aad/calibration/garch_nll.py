"""
JAX implementations of GARCH/NGARCH/GJR-GARCH negative log-likelihoods.
========================================================================

Ported from backend.calibration.garch_calibrator (Numba) to JAX, using
``jax.lax.scan`` for the variance recursion. Fully differentiable via
``jax.grad`` / ``jax.jacfwd`` — enables exact gradient-based MLE and
per-observation score vectors for BHHH covariance.

All three functions return the scalar NLL (with stationarity penalty)
and expose a sibling that yields the per-observation log-likelihood
contributions, used for BHHH standard errors.

Reference: backend/calibration/garch_calibrator.py

Author: Thomas Vaudescal
Created: 2026
"""

from __future__ import annotations


import jax
import jax.numpy as jnp

from backend.utils.constants.numerical import (
    GARCH_CALIBRATION_VARIANCE_FLOOR as _VARIANCE_FLOOR,
    LOG_2PI as _LOG2PI,
)


# --------------------------------------------------------------------------- #
# GARCH(1,1)
# --------------------------------------------------------------------------- #


def _garch_step(var_t: jnp.ndarray, r_t: jnp.ndarray, omega, alpha, beta):
    """One step of the GARCH variance recursion, returning (new_var, logL_t)."""
    var_t = jnp.maximum(var_t, _VARIANCE_FLOOR)
    logL_t = -0.5 * (_LOG2PI + jnp.log(var_t) + r_t * r_t / var_t)
    z = r_t / jnp.sqrt(var_t)
    var_next = omega + alpha * var_t * z * z + beta * var_t
    return var_next, logL_t


def garch_per_obs_logL(params: jnp.ndarray, returns: jnp.ndarray) -> jnp.ndarray:
    """Per-observation log-likelihood vector for GARCH(1,1).

    Parameters
    ----------
    params : jnp.ndarray, shape (3,)
        [omega, alpha, beta]
    returns : jnp.ndarray, shape (T,)

    Returns
    -------
    jnp.ndarray, shape (T,)
        ``log L_t`` for each observation.
    """
    omega, alpha, beta = params[0], params[1], params[2]
    var0 = jnp.var(returns)

    def _scan(var_t, r_t):
        return _garch_step(var_t, r_t, omega, alpha, beta)

    _, logLs = jax.lax.scan(_scan, var0, returns)
    return logLs


def _stationarity_barrier(persistence: jnp.ndarray) -> jnp.ndarray:
    """Smooth C^1 stationarity barrier active strictly outside ``[0, 1)``.

    Zero (with zero derivative) on the entire stationary region
    ``persistence <= 1``, rising quadratically with weight ``1e8`` once
    ``persistence > 1`` so MLE fits are unbiased near 1 and never see a
    discontinuity at the boundary.
    """
    excess = jnp.maximum(persistence - 1.0, 0.0)
    return 1e8 * excess * excess


def neg_log_likelihood_garch(params, returns) -> jnp.ndarray:
    """GARCH(1,1) negative log-likelihood with smooth stationarity barrier."""
    alpha, beta = params[1], params[2]
    persistence = alpha + beta
    return -jnp.sum(garch_per_obs_logL(params, returns)) + _stationarity_barrier(
        persistence
    )


# --------------------------------------------------------------------------- #
# NGARCH
# --------------------------------------------------------------------------- #


def _ngarch_step(var_t, r_t, omega, alpha, beta, gamma):
    var_t = jnp.maximum(var_t, _VARIANCE_FLOOR)
    logL_t = -0.5 * (_LOG2PI + jnp.log(var_t) + r_t * r_t / var_t)
    z = r_t / jnp.sqrt(var_t)
    var_next = omega + alpha * var_t * (z - gamma) ** 2 + beta * var_t
    return var_next, logL_t


def ngarch_per_obs_logL(params, returns):
    omega, alpha, beta, gamma = params[0], params[1], params[2], params[3]
    var0 = jnp.var(returns)

    def _scan(var_t, r_t):
        return _ngarch_step(var_t, r_t, omega, alpha, beta, gamma)

    _, logLs = jax.lax.scan(_scan, var0, returns)
    return logLs


def neg_log_likelihood_ngarch(params, returns):
    alpha, beta, gamma = params[1], params[2], params[3]
    persistence = alpha * (1.0 + gamma * gamma) + beta
    return -jnp.sum(ngarch_per_obs_logL(params, returns)) + _stationarity_barrier(
        persistence
    )


# --------------------------------------------------------------------------- #
# GJR-GARCH
# --------------------------------------------------------------------------- #


def _gjr_step(var_t, r_t, omega, alpha, beta, gamma):
    var_t = jnp.maximum(var_t, _VARIANCE_FLOOR)
    logL_t = -0.5 * (_LOG2PI + jnp.log(var_t) + r_t * r_t / var_t)
    z = r_t / jnp.sqrt(var_t)
    indicator = jnp.where(z < 0.0, 1.0, 0.0)
    var_next = omega + (alpha + gamma * indicator) * var_t * z * z + beta * var_t
    return var_next, logL_t


def gjr_per_obs_logL(params, returns):
    omega, alpha, beta, gamma = params[0], params[1], params[2], params[3]
    var0 = jnp.var(returns)

    def _scan(var_t, r_t):
        return _gjr_step(var_t, r_t, omega, alpha, beta, gamma)

    _, logLs = jax.lax.scan(_scan, var0, returns)
    return logLs


def neg_log_likelihood_gjr(params, returns):
    alpha, beta, gamma = params[1], params[2], params[3]
    persistence = alpha + 0.5 * gamma + beta
    return -jnp.sum(gjr_per_obs_logL(params, returns)) + _stationarity_barrier(
        persistence
    )


# --------------------------------------------------------------------------- #
# JIT-compiled versions with grad
# --------------------------------------------------------------------------- #


nll_garch_jit = jax.jit(neg_log_likelihood_garch)
nll_ngarch_jit = jax.jit(neg_log_likelihood_ngarch)
nll_gjr_jit = jax.jit(neg_log_likelihood_gjr)

nll_garch_grad = jax.jit(jax.grad(neg_log_likelihood_garch))
nll_ngarch_grad = jax.jit(jax.grad(neg_log_likelihood_ngarch))
nll_gjr_grad = jax.jit(jax.grad(neg_log_likelihood_gjr))

# Per-observation score (Jacobian of log-likelihood vector wrt params)
scores_garch_jit = jax.jit(jax.jacfwd(garch_per_obs_logL))
scores_ngarch_jit = jax.jit(jax.jacfwd(ngarch_per_obs_logL))
scores_gjr_jit = jax.jit(jax.jacfwd(gjr_per_obs_logL))

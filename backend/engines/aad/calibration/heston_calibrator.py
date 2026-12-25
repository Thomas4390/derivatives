"""
Differentiable Heston Calibrator
==================================

JAX-differentiable Heston calibration using jaxopt LevenbergMarquardt
with implicit differentiation via the implicit function theorem.

The calibrator works in price space (not IV space) to avoid
non-differentiable BS IV inversion inside the JAX graph.

References:
    Blondel et al. (2022). Efficient and Modular Implicit Differentiation. NeurIPS.
    Henrard (2011). AAD: Calibration and Implicit Function Theorem. OpenGamma.

Author: Thomas Vaudescal
Created: 2026
"""

from __future__ import annotations

from dataclasses import dataclass

import jax

import backend.engines.aad._jax_config as _jax_cfg  # noqa: F401 -- ensures x64
from backend.utils.logging import get_logger

_logger = get_logger(__name__)

import jax.numpy as jnp
import jaxopt
import numpy as np

from backend.engines.aad.calibration._market_iv import MarketIVData
from backend.engines.aad.calibration.constraints import (
    feller_penalty,
    heston_to_raw,
    raw_to_heston,
)
from backend.engines.aad.calibration.cos_pricer import cos_price_call
from backend.utils.constants import (
    LM_DEFAULT_DAMPING,
    LM_DEFAULT_MAX_ITER,
    LM_DEFAULT_TOL,
)


@dataclass(frozen=True)
class DifferentiableHestonCalibrator:
    """Heston calibrator with implicit differentiation for end-to-end AAD.

    Uses jaxopt.LevenbergMarquardt with implicit_diff=True. The output
    theta_star has VJP attached via the implicit function theorem, enabling
    jax.grad to propagate through the calibration step.

    Parameters
    ----------
    n_cos_terms : int
        COS expansion terms (default 128).
    max_iter : int
        LM iterations (default 100).
    feller_penalty_weight : float
        Weight for soft Feller penalty (default 10.0).
    use_reparametrisation : bool
        Map through softplus/tanh (default True).
    damping : float
        LM damping parameter (default 1e-3).
    tol : float
        LM convergence tolerance (default 1e-8).
    log_residual : bool
        Log the final residual norm from ``calibrate`` (default True). The log
        goes through a host callback, which keeps a jitted ``calibrate`` out of
        the persistent compilation cache: pass False to cache it.
    """

    n_cos_terms: int = 128
    max_iter: int = LM_DEFAULT_MAX_ITER
    feller_penalty_weight: float = 10.0
    use_reparametrisation: bool = True
    damping: float = LM_DEFAULT_DAMPING
    tol: float = LM_DEFAULT_TOL
    log_residual: bool = True

    def _model_prices(
        self,
        heston_params: jax.Array,
        market_data: MarketIVData,
    ) -> jax.Array:
        """Compute COS model prices for all quotes.

        Loops over unique maturities (typically 3-8),
        vectorized over strikes within each maturity.
        """
        v0, kappa, theta, alpha, rho = (
            heston_params[0],
            heston_params[1],
            heston_params[2],
            heston_params[3],
            heston_params[4],
        )
        spot = market_data.spot
        r = market_data.rate
        q = market_data.dividend_yield

        # Compute call prices for all quotes (calls and puts use the same call price)
        call_prices = cos_price_call(
            market_data.strikes,
            market_data.maturities[0],  # assumes single maturity per batch
            spot,
            r,
            q,
            v0,
            kappa,
            theta,
            alpha,
            rho,
            self.n_cos_terms,
        )

        # Put-call parity for puts
        put_prices = (
            call_prices
            - spot * jnp.exp(-q * market_data.maturities[0])
            + market_data.strikes * jnp.exp(-r * market_data.maturities[0])
        )
        put_prices = jnp.maximum(put_prices, 0.0)

        return jnp.where(market_data.is_calls, call_prices, put_prices)

    def _model_prices_multi_maturity(
        self,
        heston_params: jax.Array,
        market_data: MarketIVData,
    ) -> jax.Array:
        """Compute COS model prices across multiple maturities.

        Groups quotes by unique maturity and vectorizes COS over strikes
        within each group. Much faster than per-quote vmap since the CF
        and COS coefficients are computed once per maturity.

        For JIT compatibility, uses padded arrays and masking rather than
        dynamic Python loops.
        """
        v0, kappa, theta, alpha, rho = (
            heston_params[0],
            heston_params[1],
            heston_params[2],
            heston_params[3],
            heston_params[4],
        )
        spot = market_data.spot
        r = market_data.rate
        q = market_data.dividend_yield
        N = self.n_cos_terms

        # Price each quote at its own maturity via vmap.
        # COS is fast (~128 FFT evals) so per-quote overhead is acceptable.
        # For single-maturity surfaces, _model_prices() is used instead
        # (see residuals() dispatch below).
        def price_single(i):
            tau = market_data.maturities[i]
            K = market_data.strikes[i]
            call_p = cos_price_call(
                jnp.array([K]),
                tau,
                spot,
                r,
                q,
                v0,
                kappa,
                theta,
                alpha,
                rho,
                N,
            )[0]
            put_p = jnp.maximum(
                call_p - spot * jnp.exp(-q * tau) + K * jnp.exp(-r * tau),
                0.0,
            )
            return jnp.where(market_data.is_calls[i], call_p, put_p)

        return jax.vmap(price_single)(jnp.arange(len(market_data.strikes)))

    def residuals(
        self,
        raw_params: jax.Array,
        market_data: MarketIVData,
    ) -> jax.Array:
        """Vega-weighted price residuals for LM solver.

        residual_i = (model_price_i - market_price_i) * vega_weight_i

        Parameters
        ----------
        raw_params : jax.Array
            Unconstrained parameters, shape (5,).
        market_data : MarketIVData
            Market data with pre-computed prices and weights.

        Returns
        -------
        jax.Array
            Residuals, shape (n_quotes,) or (n_quotes+1,) with Feller penalty.
        """
        if self.use_reparametrisation:
            heston_params = raw_to_heston(raw_params)
        else:
            heston_params = raw_params

        model_prices = self._model_prices_multi_maturity(heston_params, market_data)

        price_residuals = (
            model_prices - market_data.market_prices
        ) * market_data.vega_weights

        # Append Feller penalty as extra residual
        if self.feller_penalty_weight > 0:
            penalty = self.feller_penalty_weight * feller_penalty(
                heston_params[0],
                heston_params[1],
                heston_params[2],
                heston_params[3],
            )
            return jnp.append(price_residuals, penalty)

        return price_residuals

    def _residuals_single_mat(
        self,
        raw_params: jax.Array,
        market_data: MarketIVData,
    ) -> jax.Array:
        """Fast residuals for single-maturity surfaces.

        Uses vectorized COS over all strikes at once instead of per-quote vmap.
        """
        if self.use_reparametrisation:
            heston_params = raw_to_heston(raw_params)
        else:
            heston_params = raw_params

        model_prices = self._model_prices(heston_params, market_data)

        price_residuals = (
            model_prices - market_data.market_prices
        ) * market_data.vega_weights

        if self.feller_penalty_weight > 0:
            penalty = self.feller_penalty_weight * feller_penalty(
                heston_params[0],
                heston_params[1],
                heston_params[2],
                heston_params[3],
            )
            return jnp.append(price_residuals, penalty)

        return price_residuals

    def calibrate(
        self,
        market_data: MarketIVData,
        theta_init: jax.Array | None = None,
    ) -> jax.Array:
        """Calibrate Heston parameters from market data.

        The output has implicit differentiation attached via jaxopt,
        enabling jax.grad to flow through the calibration step.

        Parameters
        ----------
        market_data : MarketIVData
            Market data with prices and weights.
        theta_init : jax.Array, optional
            Initial Heston params [v0, kappa, theta, alpha, rho].
            If None, uses heuristic from ATM IV.

        Returns
        -------
        jax.Array
            Calibrated Heston parameters [v0, kappa, theta, alpha, rho], shape (5,).
        """
        if theta_init is None:
            atm_iv = jnp.mean(market_data.market_ivs)
            theta_init = jnp.array(
                [
                    atm_iv**2,  # v0
                    2.0,  # kappa
                    atm_iv**2,  # theta
                    0.3,  # alpha
                    -0.7,  # rho
                ]
            )

        if self.use_reparametrisation:
            init_raw = heston_to_raw(theta_init)
        else:
            init_raw = theta_init

        # Select residual function: fast path for single-maturity (jit-safe)
        is_single = (
            not isinstance(market_data.maturities, jax.core.Tracer)
            and len(np.unique(np.asarray(market_data.maturities))) == 1
        )
        residual_fn = self._residuals_single_mat if is_single else self.residuals

        solver = jaxopt.LevenbergMarquardt(
            residual_fun=residual_fn,
            maxiter=self.max_iter,
            tol=self.tol,
            damping_parameter=self.damping,
            implicit_diff=True,
            implicit_diff_solve=jaxopt.linear_solve.solve_lu,
        )

        result = solver.run(init_raw, market_data)

        if self.log_residual and hasattr(result, "state"):
            state = result.state
            if hasattr(state, "residual") and state.residual is not None:
                res_norm = jnp.sqrt(jnp.sum(state.residual**2))
                # Use debug.callback to avoid ConcretizationTypeError during tracing
                jax.debug.callback(
                    lambda n: _logger.info(
                        "LM calibration: residual norm = %.4e", float(n)
                    ),
                    res_norm,
                )

        if self.use_reparametrisation:
            return raw_to_heston(result.params)
        return result.params

    def calibrate_no_implicit_diff(
        self,
        market_data: MarketIVData,
        theta_init: jax.Array | None = None,
    ) -> jax.Array:
        """Calibrate without implicit diff (for debugging/comparison).

        Same as calibrate() but with implicit_diff=False. Useful for
        comparing convergence behavior.
        """
        if theta_init is None:
            atm_iv = jnp.mean(market_data.market_ivs)
            theta_init = jnp.array(
                [
                    atm_iv**2,
                    2.0,
                    atm_iv**2,
                    0.3,
                    -0.7,
                ]
            )

        if self.use_reparametrisation:
            init_raw = heston_to_raw(theta_init)
        else:
            init_raw = theta_init

        solver = jaxopt.LevenbergMarquardt(
            residual_fun=self.residuals,
            maxiter=self.max_iter,
            tol=self.tol,
            damping_parameter=self.damping,
            implicit_diff=False,
        )

        result = solver.run(init_raw, market_data)

        if hasattr(result, "state"):
            state = result.state
            if hasattr(state, "residual") and state.residual is not None:
                res_norm = jnp.sqrt(jnp.sum(state.residual**2))
                # Use debug.callback to avoid ConcretizationTypeError during tracing
                jax.debug.callback(
                    lambda n: _logger.info(
                        "LM calibration: residual norm = %.4e", float(n)
                    ),
                    res_norm,
                )

        if self.use_reparametrisation:
            return raw_to_heston(result.params)
        return result.params

    def calibrate_robust(
        self,
        market_data: MarketIVData,
        theta_init: jax.Array | None = None,
        seed: int | None = 42,
    ) -> jax.Array:
        """Robust calibration via scipy DE+NM with implicit diff via @custom_root.

        Uses scipy's differential_evolution (global) + Nelder-Mead (local) as
        the inner solver for better convergence on complex surfaces. The
        @custom_root decorator adds the VJP via the implicit function theorem
        without differentiating through the scipy iterations.

        Parameters
        ----------
        market_data : MarketIVData
            Market data with prices and weights.
        theta_init : jax.Array, optional
            Initial Heston params (used as center for DE bounds).
        seed : int | None, optional
            Seed for the differential_evolution global search. Default 42 for
            reproducibility; pass a different seed (or None) to probe multi-start
            variance.

        Returns
        -------
        jax.Array
            Calibrated Heston parameters [v0, kappa, theta, alpha, rho], shape (5,).
        """
        from jaxopt import implicit_diff
        from scipy.optimize import differential_evolution, minimize

        use_reparam = self.use_reparametrisation

        # Optimality conditions: gradient of least-squares loss = 0
        def optimality_fn(raw_params, market_data_):
            """F(theta*, x) = grad_theta ||r(theta*, x)||^2 = 0 at solution."""

            def loss(t):
                r = self.residuals(t, market_data_)
                return 0.5 * jnp.sum(r**2)

            return jax.grad(loss)(raw_params)

        @implicit_diff.custom_root(optimality_fn)
        def _solve(init_params, market_data_):
            # Inner solver: scipy (not JAX-traced, just forward evaluation)
            def scipy_loss(params_np):
                p = jnp.array(params_np)
                r = self.residuals(p, market_data_)
                return float(jnp.sum(r**2))

            # DE bounds (wide search)
            if use_reparam:
                bounds = [(-5, 5)] * 5  # unconstrained space
            else:
                bounds = [
                    (0.001, 1.0),  # v0
                    (0.1, 10.0),  # kappa
                    (0.001, 1.0),  # theta
                    (0.05, 3.0),  # alpha
                    (-0.99, 0.01),  # rho
                ]

            # Phase 1: Global search (seed configurable; pass different seeds to
            # probe multi-start variance instead of always the same DE run).
            de_result = differential_evolution(
                scipy_loss,
                bounds,
                maxiter=30,
                seed=seed,
                tol=1e-6,
            )

            # Phase 2: Local refinement
            nm_result = minimize(
                scipy_loss,
                de_result.x,
                method="Nelder-Mead",
                options={"maxiter": 200, "xatol": 1e-10, "fatol": 1e-10},
            )

            return jnp.array(nm_result.x)

        if theta_init is None:
            atm_iv = jnp.mean(market_data.market_ivs)
            theta_init = jnp.array(
                [
                    atm_iv**2,
                    2.0,
                    atm_iv**2,
                    0.3,
                    -0.7,
                ]
            )

        if use_reparam:
            init_raw = heston_to_raw(theta_init)
        else:
            init_raw = theta_init

        raw_result = _solve(init_raw, market_data)

        if use_reparam:
            return raw_to_heston(raw_result)
        return raw_result

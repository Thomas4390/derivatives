"""
Differentiable Bates Calibrator
================================

JAX-differentiable Bates (Heston stochastic vol + Merton jumps) calibration via
jaxopt LevenbergMarquardt with implicit differentiation. Adds 3 jump parameters
(lam, alpha_j, sigma_j) on top of the 5 Heston parameters, with their own
R^8 <-> Bates reparametrization maps.

Author: Thomas Vaudescal
Created: 2026
"""

from __future__ import annotations

from dataclasses import dataclass

import backend.engines.aad._jax_config as _jax_cfg  # noqa: F401 -- ensures x64
import jax
import jax.numpy as jnp
import jaxopt
import numpy as np

from backend.engines.aad.calibration._market_iv import MarketIVData
from backend.engines.aad.calibration.constraints import (
    _inverse_softplus,
    feller_penalty,
    heston_to_raw,
    raw_to_heston,
)
from backend.engines.aad.calibration.cos_pricer import cos_price_call_bates
from backend.utils.constants import (
    LM_DEFAULT_DAMPING,
    LM_DEFAULT_MAX_ITER,
    LM_DEFAULT_TOL,
)


def _raw_to_bates(raw: jax.Array) -> jax.Array:
    """Map unconstrained R^8 to valid Bates parameters.

    [v0, kappa, theta, alpha, rho, lam, alpha_j, sigma_j]
    """
    heston = raw_to_heston(raw[:5])
    lam = jax.nn.softplus(raw[5])  # > 0
    alpha_j = raw[6]  # unconstrained (can be negative)
    sigma_j = jax.nn.softplus(raw[7])  # > 0
    return jnp.concatenate([heston, jnp.array([lam, alpha_j, sigma_j])])


def _bates_to_raw(params: jax.Array) -> jax.Array:
    """Map valid Bates parameters to unconstrained R^8."""
    heston_raw = heston_to_raw(params[:5])
    raw_lj = _inverse_softplus(params[5])
    raw_mu = params[6]
    raw_sj = _inverse_softplus(params[7])
    return jnp.concatenate([heston_raw, jnp.array([raw_lj, raw_mu, raw_sj])])


@dataclass(frozen=True)
class DifferentiableBatesCalibrator:
    """Bates calibrator with implicit differentiation.

    Extends DifferentiableHestonCalibrator with 3 jump parameters:
    lam (intensity), alpha_j (mean jump), sigma_j (jump vol).

    Parameters
    ----------
    n_cos_terms : int
        COS expansion terms (default 128).
    max_iter : int
        LM iterations (default 100).
    feller_penalty_weight : float
        Soft Feller penalty (default 10.0).
    damping : float
        LM damping parameter (default 1e-3).
    tol : float
        LM convergence tolerance (default 1e-8).
    """

    n_cos_terms: int = 128
    max_iter: int = LM_DEFAULT_MAX_ITER
    feller_penalty_weight: float = 10.0
    damping: float = LM_DEFAULT_DAMPING
    tol: float = LM_DEFAULT_TOL

    def _model_prices(
        self,
        bates_params: jax.Array,
        market_data: MarketIVData,
    ) -> jax.Array:
        """COS model prices for single-maturity Bates."""
        v0 = bates_params[0]
        kappa, theta, alpha, rho = (
            bates_params[1],
            bates_params[2],
            bates_params[3],
            bates_params[4],
        )
        lam, alpha_j, sigma_j = bates_params[5], bates_params[6], bates_params[7]

        call_prices = cos_price_call_bates(
            market_data.strikes,
            market_data.maturities[0],
            market_data.spot,
            market_data.rate,
            market_data.dividend_yield,
            v0,
            kappa,
            theta,
            alpha,
            rho,
            lam,
            alpha_j,
            sigma_j,
            self.n_cos_terms,
        )

        put_prices = jnp.maximum(
            call_prices
            - market_data.spot
            * jnp.exp(-market_data.dividend_yield * market_data.maturities[0])
            + market_data.strikes
            * jnp.exp(-market_data.rate * market_data.maturities[0]),
            0.0,
        )
        return jnp.where(market_data.is_calls, call_prices, put_prices)

    def _model_prices_multi_maturity(
        self,
        bates_params: jax.Array,
        market_data: MarketIVData,
    ) -> jax.Array:
        """Compute COS model prices across multiple maturities for Bates.

        Prices each quote at its own maturity via vmap. COS is fast
        (~128 FFT evals) so per-quote overhead is acceptable.
        For single-maturity surfaces, _model_prices() is used instead
        (see _residuals_single_mat / residuals dispatch below).
        """
        v0 = bates_params[0]
        kappa, theta, alpha, rho = (
            bates_params[1],
            bates_params[2],
            bates_params[3],
            bates_params[4],
        )
        lam, alpha_j, sigma_j = (
            bates_params[5],
            bates_params[6],
            bates_params[7],
        )
        spot = market_data.spot
        r = market_data.rate
        q = market_data.dividend_yield
        N = self.n_cos_terms

        def price_single(i):
            tau = market_data.maturities[i]
            K = market_data.strikes[i]
            call_p = cos_price_call_bates(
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
                lam,
                alpha_j,
                sigma_j,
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
        """Vega-weighted price residuals for Bates LM solver (multi-maturity)."""
        bates_params = _raw_to_bates(raw_params)
        model_prices = self._model_prices_multi_maturity(bates_params, market_data)

        price_residuals = (
            model_prices - market_data.market_prices
        ) * market_data.vega_weights

        if self.feller_penalty_weight > 0:
            penalty = self.feller_penalty_weight * feller_penalty(
                bates_params[0],
                bates_params[1],
                bates_params[2],
                bates_params[3],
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
        bates_params = _raw_to_bates(raw_params)
        model_prices = self._model_prices(bates_params, market_data)

        price_residuals = (
            model_prices - market_data.market_prices
        ) * market_data.vega_weights

        if self.feller_penalty_weight > 0:
            penalty = self.feller_penalty_weight * feller_penalty(
                bates_params[0],
                bates_params[1],
                bates_params[2],
                bates_params[3],
            )
            return jnp.append(price_residuals, penalty)

        return price_residuals

    def calibrate(
        self,
        market_data: MarketIVData,
        theta_init: jax.Array | None = None,
    ) -> jax.Array:
        """Calibrate Bates parameters with implicit differentiation.

        Parameters
        ----------
        market_data : MarketIVData
            Market data with prices and weights.
        theta_init : jax.Array, optional
            Initial Bates params [v0, kappa, theta, alpha, rho, lam, alpha_j, sigma_j].

        Returns
        -------
        jax.Array
            Calibrated Bates parameters, shape (8,).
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
                    0.5,
                    -0.1,
                    0.2,  # jump defaults
                ]
            )

        init_raw = _bates_to_raw(theta_init)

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
        )

        result = solver.run(init_raw, market_data)
        return _raw_to_bates(result.params)

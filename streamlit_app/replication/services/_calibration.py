"""
Heston calibration of the replication app
=========================================

``calibrate_heston(market)`` returns Heston fitted on every quote of
``market``, memoised per market object. The default synthetic market
(``make_synthetic_market()``, deterministic) gets the parameters shipped in
``SYNTH_HESTON_CALIBRATED`` (ruling R32): the app then compiles no calibration
at startup. It is recognised by its ``synthetic_market_digest``, shipped as
``SYNTH_MARKET_DIGEST``. Any other market
is fitted by ``fit_heston``: one jitted Levenberg-Marquardt run of
``DifferentiableHestonCalibrator`` (COS terms of the surface generator, no
Feller penalty).

Merton, Bates, Heston-Nandi and NGARCH-Q follow the same rule through
``calibrate_model(key, market)``: shipped ``SYNTH_<MODEL>_CALIBRATED`` for the
default market, a fit with the backend calibrators otherwise. The market comes
from a Heston truth, so these models fit it less well than Heston, by design.
``fit_rmse_iv`` measures that gap in implied vol.

Author: Thomas Vaudescal
Created: 2026
"""

from __future__ import annotations

import hashlib
from collections.abc import Callable
from functools import lru_cache
from typing import Any

import jax
import numpy as np

from backend.calibration import (
    BatesCalibrator,
    FellerMode,
    GARCHRiskNeutralCalibrator,
    HestonNandiGARCHCalibrator,
    MertonCalibrator,
)
from backend.calibration.market_data import OptionMarketData, OptionQuote
from backend.core.interfaces import Model
from backend.engines.aad import market_iv_data_from_arrays
from backend.engines.aad.calibration.heston_calibrator import (
    DifferentiableHestonCalibrator,
)
from backend.hedging.vanilla_state import vanilla_values
from backend.market.synthetic import SyntheticMarket
from backend.models.bates import BatesModel
from backend.models.heston import HestonModel
from backend.models.heston_nandi import HestonNandiGARCHModel
from backend.models.merton import MertonModel
from backend.models.ngarch_q import NGARCHRiskNeutralModel
from backend.rust_accel import f64 as _f64
from backend.rust_accel import kernels as _rust_kernels
from backend.utils.constants.replication import (
    CALIB_N_RESTARTS,
    GARCH_KERNEL_STEPS_PER_YEAR,
    HESTON_CALIB_COS_N,
    HESTON_CALIB_FELLER_WEIGHT,
    NGARCH_CALIB_MAX_NFEV,
    NGARCH_CALIB_MC_SEED,
    NGARCH_CALIB_N_PATHS,
    NGARCH_CALIB_POLISH_NFEV,
    NGARCH_RMSE_N_PATHS,
    NGARCH_RMSE_SEED,
    REPRICE_COS_N,
    SYNTH_BATES_CALIBRATED,
    SYNTH_DIGEST_DECIMALS,
    SYNTH_HESTON_CALIBRATED,
    SYNTH_HESTON_NANDI_CALIBRATED,
    SYNTH_IV_PRICE_TOL,
    SYNTH_MARKET_DIGEST,
    SYNTH_MERTON_CALIBRATED,
    SYNTH_NGARCH_Q_CALIBRATED,
)
from backend.utils.logging import get_logger
from backend.utils.math import bs_price, implied_volatility

logger = get_logger(__name__)

__all__ = [
    "CALIBRATED_KEYS",
    "calibrate_heston",
    "calibrate_model",
    "fit_bates",
    "fit_heston",
    "fit_heston_nandi",
    "fit_merton",
    "fit_ngarch_q",
    "fit_rmse_iv",
    "gbm_rmse_iv",
    "model_ivs",
    "option_market_data",
    "synthetic_market_digest",
]


def synthetic_market_digest(market: SyntheticMarket) -> str:
    """SHA-256 of the quotes and rates of ``market``, IVs rounded."""
    strikes, maturities, ivs, is_call = market.quotes()
    h = hashlib.sha256()
    for arr in (strikes, maturities, np.round(ivs, SYNTH_DIGEST_DECIMALS), is_call):
        h.update(np.ascontiguousarray(arr, dtype=np.float64).tobytes())
    h.update(repr((market.spot, market.rate, market.dividend_yield)).encode())
    return h.hexdigest()


@lru_cache(maxsize=8)
def calibrate_heston(market: SyntheticMarket) -> HestonModel:
    """Heston calibrated on every quote of ``market`` (memoised by identity).

    The default synthetic market gets the shipped calibration
    (``SYNTH_HESTON_CALIBRATED``, ruling R32), any other market is fitted.
    """
    if synthetic_market_digest(market) == SYNTH_MARKET_DIGEST:
        return HestonModel(*SYNTH_HESTON_CALIBRATED)
    return fit_heston(market)


def fit_heston(market: SyntheticMarket) -> HestonModel:
    """Levenberg-Marquardt fit of Heston on every quote of ``market``."""
    strikes, maturities, ivs, is_call = market.quotes()
    data = market_iv_data_from_arrays(
        strikes,
        maturities,
        ivs,
        is_call,
        market.spot,
        market.rate,
        market.dividend_yield,
    )
    calibrator = DifferentiableHestonCalibrator(
        n_cos_terms=HESTON_CALIB_COS_N,
        feller_penalty_weight=HESTON_CALIB_FELLER_WEIGHT,
        log_residual=False,
    )
    # One jit over the whole Levenberg-Marquardt run: a single XLA compile
    # instead of about a hundred op-by-op ones (cold start), and, free of host
    # callbacks, an executable the persistent JAX cache keeps across restarts.
    fitted = jax.jit(lambda: calibrator.calibrate(data))()
    v0, kappa, theta, alpha, rho = (float(x) for x in np.asarray(fitted))
    logger.info(
        "Heston calibrated: v0=%.5f kappa=%.4f theta=%.5f alpha=%.4f rho=%.4f",
        v0,
        kappa,
        theta,
        alpha,
        rho,
    )
    return HestonModel(v0=v0, kappa=kappa, theta=theta, alpha=alpha, rho=rho)


# --- B2: Merton, Bates, Heston-Nandi, NGARCH-Q --------------------------------------


def option_market_data(market: SyntheticMarket) -> OptionMarketData:
    """The quotes of ``market`` as backend ``OptionMarketData`` (Black-Scholes prices)."""
    strikes, maturities, ivs, is_call = market.quotes()
    quotes = tuple(
        OptionQuote(
            strike=float(k),
            maturity=float(t),
            is_call=bool(c),
            market_price=float(
                bs_price(
                    market.spot, k, t, market.rate, v, bool(c), market.dividend_yield
                )
            ),
            implied_vol=float(v),
        )
        for k, t, v, c in zip(strikes, maturities, ivs, is_call)
    )
    return OptionMarketData(
        spot=market.spot,
        rate=market.rate,
        dividend_yield=market.dividend_yield,
        quotes=quotes,
    )


def _fit(calibrator: Any, market: SyntheticMarket, name: str) -> Model:
    result = calibrator.calibrate(option_market_data(market))
    if not getattr(result, "success", True) or result.model is None:
        detail = getattr(result, "message", "")
        raise RuntimeError(
            f"La calibration de {name} a échoué" + (f" : {detail}" if detail else ".")
        )
    logger.info("%s calibrated: %r", name, result.model)
    return result.model


def fit_merton(market: SyntheticMarket) -> MertonModel:
    """Merton fitted on every quote of ``market`` (backend ``MertonCalibrator``)."""
    cal = MertonCalibrator(n_restarts=CALIB_N_RESTARTS, compute_uncertainty=False)
    return _fit(cal, market, "Merton")


def fit_bates(market: SyntheticMarket) -> BatesModel:
    """Bates fitted on every quote of ``market``, Feller penalty off."""
    cal = BatesCalibrator(
        n_restarts_joint=CALIB_N_RESTARTS,
        compute_uncertainty=False,
        feller_mode=FellerMode.OFF,
    )
    return _fit(cal, market, "Bates")


def fit_heston_nandi(market: SyntheticMarket) -> HestonNandiGARCHModel:
    """Heston-Nandi fitted on every quote of ``market``."""
    atm_short = market.atm_vol(float(market.maturities[0]))
    h0_lo = (0.95 * atm_short) ** 2 / GARCH_KERNEL_STEPS_PER_YEAR
    h0_hi = (1.35 * atm_short) ** 2 / GARCH_KERNEL_STEPS_PER_YEAR
    cal = HestonNandiGARCHCalibrator(
        n_restarts=CALIB_N_RESTARTS,
        compute_uncertainty=False,
        param_bounds={
            "beta": (0.82, 0.999),
            "gamma": (0.0, 220.0),
            "h0": (h0_lo, h0_hi),
        },
    )
    return _fit(cal, market, "Heston-Nandi")


def fit_ngarch_q(market: SyntheticMarket) -> NGARCHRiskNeutralModel:
    """Duan NGARCH-Q fitted on every quote of ``market`` (Monte-Carlo surface)."""
    atm_short = market.atm_vol(float(market.maturities[0]))
    h0_lo = (0.85 * atm_short) ** 2 / GARCH_KERNEL_STEPS_PER_YEAR
    h0_hi = (1.25 * atm_short) ** 2 / GARCH_KERNEL_STEPS_PER_YEAR
    cal = GARCHRiskNeutralCalibrator(
        garch_type="ngarch",
        n_restarts=CALIB_N_RESTARTS,
        max_nfev=NGARCH_CALIB_MAX_NFEV,
        n_paths=NGARCH_CALIB_N_PATHS,
        mc_seed=NGARCH_CALIB_MC_SEED,
        polish_nfev=NGARCH_CALIB_POLISH_NFEV,
        param_bounds={"h0": (h0_lo, h0_hi)},
    )
    return _fit(cal, market, "NGARCH-Q")


# Kernel name -> (fitter, model class, shipped parameters of the default market).
_FITTERS: dict[
    str, tuple[Callable[[SyntheticMarket], Model], type, tuple[float, ...]]
] = {
    "merton": (fit_merton, MertonModel, SYNTH_MERTON_CALIBRATED),
    "bates": (fit_bates, BatesModel, SYNTH_BATES_CALIBRATED),
    "heston_nandi": (
        fit_heston_nandi,
        HestonNandiGARCHModel,
        SYNTH_HESTON_NANDI_CALIBRATED,
    ),
    "ngarch_q": (fit_ngarch_q, NGARCHRiskNeutralModel, SYNTH_NGARCH_Q_CALIBRATED),
}
CALIBRATED_KEYS: tuple[str, ...] = tuple(_FITTERS)


@lru_cache(maxsize=16)
def calibrate_model(key: str, market: SyntheticMarket) -> Model:
    """Model ``key`` (``CALIBRATED_KEYS``) calibrated on ``market``, memoised.

    The default synthetic market gets the shipped parameters
    (``SYNTH_<MODEL>_CALIBRATED``), any other market is fitted. The fitters are
    looked up at call time, so tests can replace them.
    """
    if key not in _FITTERS:
        raise KeyError(f"No calibration for {key!r}, expected one of {CALIBRATED_KEYS}")
    _, cls, shipped = _FITTERS[key]
    if synthetic_market_digest(market) == SYNTH_MARKET_DIGEST:
        return cls(*shipped)
    return globals()[f"fit_{key}"](market)


def model_ivs(model: Model, market: SyntheticMarket) -> np.ndarray:
    """Implied vols of ``model`` at every quote of ``market`` (row-major, as ``quotes``).

    Closed forms and COS of ``backend.hedging.vanilla_state`` for GBM, Merton,
    Heston, Bates and Heston-Nandi, Monte-Carlo (``NGARCH_RMSE_N_PATHS`` paths,
    seed ``NGARCH_RMSE_SEED``) for NGARCH-Q. A price that admits no implied vol
    gives NaN.
    """
    strikes, maturities, _, is_call = market.quotes()
    s0, r, q = market.spot, market.rate, market.dividend_yield
    if isinstance(model, NGARCHRiskNeutralModel):
        calls, puts = model.create_simulator().price_surface_call_put(
            s0,
            market.strikes,
            market.maturities,
            r,
            n_paths=NGARCH_RMSE_N_PATHS,
            seed=NGARCH_RMSE_SEED,
            q=q,
        )
        prices = np.where(is_call, calls.ravel(), puts.ravel())
    elif isinstance(model, HestonModel | BatesModel | HestonNandiGARCHModel) and (
        (rs := _rust_kernels()) is not None
    ):
        if strikes.size == 0:
            prices = np.empty(0, dtype=np.float64)
        else:
            if isinstance(model, HestonModel):
                kind = 0
                params = _f64(
                    [model.v0, model.kappa, model.theta, model.alpha, model.rho]
                )
                spy = 252
            elif isinstance(model, BatesModel):
                kind = 1
                params = _f64(
                    [
                        model.v0,
                        model.kappa,
                        model.theta,
                        model.alpha,
                        model.rho,
                        model.lam,
                        model.alpha_j,
                        model.sigma_j,
                    ]
                )
                spy = 252
            else:
                kind = 2
                params = _f64(
                    [model.omega, model.alpha, model.beta, model.gamma, model.h0]
                )
                spy = int(model.steps_per_year)
            prices = np.asarray(
                rs.cos_price_quotes(
                    kind,
                    params,
                    np.array([float(s0)], dtype=np.float64),
                    _f64(strikes),
                    _f64(maturities),
                    np.asarray(is_call, dtype=bool),
                    float(r),
                    float(q),
                    REPRICE_COS_N,
                    spy,
                    False,
                    False,
                ),
                dtype=np.float64,
            )
    else:
        prices = np.array(
            [
                vanilla_values(
                    model, np.array([s0]), _start_var(model), t, k, bool(c), r, q
                ).price[0]
                for k, t, c in zip(strikes, maturities, is_call)
            ]
        )
    out = np.full(prices.size, np.nan)
    for i, (p, k, t, c) in enumerate(zip(prices, strikes, maturities, is_call)):
        try:
            out[i] = implied_volatility(
                float(p), s0, float(k), float(t), r, bool(c), q, tol=SYNTH_IV_PRICE_TOL
            )
        except (ValueError, RuntimeError):
            continue
    return out


def _start_var(model: Model) -> float:
    """Annualised start variance of ``model`` (``var`` of ``vanilla_values``)."""
    if isinstance(model, HestonModel | BatesModel):
        return model.v0
    if isinstance(model, HestonNandiGARCHModel):
        return model.h0 * model.steps_per_year
    return 0.0  # GBM, Merton: ignored


def fit_rmse_iv(model: Model, market: SyntheticMarket) -> float:
    """Root mean square gap, in vol, between the IVs of ``model`` and of ``market``.

    Quotes whose model price admits no implied vol are left out, with a logged
    warning (all 180 quotes invert cleanly for the closed-form and COS models
    including Heston-Nandi, while 3 deep OTM short-maturity calls under
    NGARCH-Q fall below the Monte-Carlo inversion floor).
    """
    gap = model_ivs(model, market) - market.ivs.ravel()
    n_nan = int(np.isnan(gap).sum())
    if n_nan:
        logger.warning(
            "%s: %d quote(s) without a model IV left out of the RMSE", model, n_nan
        )
    return float(np.sqrt(np.nanmean(gap * gap)))


def gbm_rmse_iv(market: SyntheticMarket) -> float:
    """Fit error of GBM as the app uses it: each maturity at its own ATM vol.

    The root mean square gap between every IV and the ATM IV of its maturity,
    which is the smile GBM cannot produce.
    """
    atm = np.array([market.atm_vol(float(t)) for t in market.maturities])
    gap = market.ivs - atm[:, None]
    return float(np.sqrt(np.mean(gap * gap)))

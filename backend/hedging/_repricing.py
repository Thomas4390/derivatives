"""
Vanilla repricing and Heston shock mappings of the stress test
==============================================================

Helpers of ``backend.hedging.backtest`` (conventions in its docstring):
vanilla values and deltas in the build model (Black-Scholes at the quoted IV
under GBM, COS under Heston) and the maps of the ``vol_parallel`` and
``skew_steepen`` shocks onto the Heston parameters.

The four other models of the app
--------------------------------
``vanilla_prices`` and ``vanilla_deltas`` also accept Merton, Bates,
Heston-Nandi and NGARCH-Q, ``vol_shifted`` maps a parallel vol shock onto each
of the six models (``backend.hedging.stress_grid`` uses it). The ``skew_steepen``
map stays GBM and Heston only.

- Merton, Bates, Heston-Nandi: ``backend.hedging.vanilla_state.vanilla_values``
  at the model's start state (Merton's series, COS), exact to the COS
  truncation.
- NGARCH-Q has no characteristic function. Its vanillas are a **Monte-Carlo
  estimate** on the pricing kernel (``backend.accel.book_payoffs``, daily grid,
  ``STRESS_N_PATHS`` paths, seed ``STRESS_SEED``). Every call reads the same
  normals, so a shocked price minus the base price carries little noise
  (common random numbers), and a spot bump starts the same paths from the new
  spot. The level itself keeps a Monte-Carlo error of about 1 % of an ATM
  price (0.7 % at 1 year, 0.9 % at 3 years, over seeds), which the
  ``note_std_error`` of the stress grid does not include.
- ``vol_shifted``: rescales the model's volatility process by a single
  multiplicative factor ``c = max(1 + dvol / s_scale, VOL_FLOOR / s_scale)``
  calibrated so the ATM implied-volatility slope ``d(IV_ATM)/d(dvol)`` equals
  1 at ``dvol = 0`` (cached per calibrated model at ``ref_maturity``).
  - GBM shifts ``sigma`` directly by ``dvol`` (floored at ``VOL_FLOOR``).
  - Heston scales ``(v0, theta, alpha) -> (c^2 v0, c^2 theta, c alpha)``,
    preserving both the Feller ratio and the smile skew so parallel vol shocks
    do not flatten the skew on capped call-spread notes.
  - Bates scales ``(v0, theta, alpha, alpha_j, sigma_j) -> (c^2 v0, c^2 theta,
    c alpha, c alpha_j, c sigma_j)``.
  - Merton scales ``(sigma, alpha_j, sigma_j) -> (c sigma, c alpha_j,
    c sigma_j)``, keeping the jump-to-diffusion variance ratio and smile
    shape invariant across strikes.
  - Heston-Nandi scales ``(omega, alpha, beta, gamma, h0) -> (c^2 omega,
    c^2 alpha, beta, gamma / c, c^2 h0)``: exact variance rescaling
    ``h'_t = c^2 h_t`` with strictly invariant persistence
    ``p = beta + alpha gamma^2``, non-negative ``omega`` for every ``dvol``,
    and zero kink at ``dvol = 0``.
  - NGARCH-Q scales ``(omega, alpha, beta, gamma, h0) -> (c^2 omega, alpha,
    beta, gamma, c^2 h0)``: exact variance rescaling ``h'_t = c^2 h_t`` with
    strictly invariant persistence ``p = beta + alpha (1 + gamma^2)``.

Author: Thomas Vaudescal
Created: 2026
"""

from __future__ import annotations

import dataclasses
import math
from collections.abc import Sequence
from functools import lru_cache

import numpy as np
from scipy.optimize import brentq

from backend.accel import book_payoffs
from backend.accel.note_spec import NoteSpec
from backend.core.interfaces import Model
from backend.hedging.optimizer import HedgeInstrument
from backend.hedging.vanilla_state import vanilla_values
from backend.market.synthetic import SyntheticMarket
from backend.models.bates import BatesModel
from backend.models.gbm import GBMModel
from backend.models.heston import HestonModel
from backend.models.heston_nandi import HestonNandiGARCHModel
from backend.models.merton import MertonModel
from backend.models.ngarch_q import NGARCHRiskNeutralModel
from backend.rust_accel import f64 as _f64
from backend.rust_accel import kernels as _rust_kernels
from backend.utils.constants.replication import (
    GARCH_KERNEL_STEPS_PER_YEAR,
    NOTE_KIND_CAPITAL_PROTECTED,
    REPRICE_COS_N,
    STRESS_DELTA_BUMP_REL,
    STRESS_N_PATHS,
    STRESS_RHO_MAX,
    STRESS_SEED,
    STRESS_SKEW_STRIKES,
    STRESS_VOL_FLOOR,
    SYNTH_COS_N,
    SYNTH_IV_PRICE_TOL,
)
from backend.utils.math import bs_delta, bs_price, implied_volatility

VOL_FLOOR = STRESS_VOL_FLOOR

_StateModel = MertonModel | BatesModel | HestonNandiGARCHModel
_GarchModel = HestonNandiGARCHModel | NGARCHRiskNeutralModel


# --- the four other models ------------------------------------------------------------


def start_variance(model: Model) -> float:
    """Annualised start variance, the ``var`` of ``vanilla_values``.

    ``v0`` under Heston and Bates, ``steps_per_year * h0`` under the GARCH
    models, 0 under GBM and Merton (ignored there).
    """
    if isinstance(model, HestonModel | BatesModel):
        return float(model.v0)
    if isinstance(model, _GarchModel):
        return float(model.h0 * model.steps_per_year)
    return 0.0


def _vanilla_book_spec(T: float, rate: float) -> NoteSpec:
    """A bond that never calls: ``book_payoffs`` needs a note next to the vanillas."""
    return NoteSpec(
        kind_id=NOTE_KIND_CAPITAL_PROTECTED,
        notional=1.0,
        obs_steps=np.array([round(GARCH_KERNEL_STEPS_PER_YEAR * T)], dtype=np.int64),
        obs_df=np.array([math.exp(-rate * T)]),
        coupon_per_obs=0.0,
        autocall=math.inf,
        coupon_barrier=0.0,
        ki_barrier=0.0,
        memory=False,
        ki_every_step=False,
        participation=0.0,
        cap=math.inf,
        protection=1.0,
    )


def ngarch_vanilla_prices(
    instruments: Sequence[HedgeInstrument],
    market: SyntheticMarket,
    model: NGARCHRiskNeutralModel,
    spot: float,
    n_paths: int = STRESS_N_PATHS,
    seed: int = STRESS_SEED,
) -> np.ndarray:
    """Monte-Carlo vanilla values under NGARCH-Q (module docstring), fixed normals."""
    if not instruments:
        return np.zeros(0)
    spy = GARCH_KERNEL_STEPS_PER_YEAR
    steps = np.array([max(1, round(spy * i.maturity)) for i in instruments])
    n = int(steps.max())
    T = n / spy  # the daily grid the GARCH kernel requires
    params = np.array(
        [model.omega, model.alpha, model.beta, model.gamma, model.h0], dtype=np.float64
    )
    _, pay = book_payoffs(
        _vanilla_book_spec(T, market.rate),
        ("ngarch_q", params),
        spot,
        market.rate,
        market.dividend_yield,
        T,
        n,
        n_paths,
        seed,
        np.array([i.strike for i in instruments], dtype=np.float64),
        steps.astype(np.int64),
        np.array([i.is_call for i in instruments], dtype=bool),
    )
    return np.asarray(pay.mean(axis=0), dtype=np.float64)


def _state_vanilla_prices(
    instruments: Sequence[HedgeInstrument],
    market: SyntheticMarket,
    model: _StateModel,
    spots: np.ndarray,
) -> np.ndarray:
    """``(n_spots, n_instruments)`` values by ``vanilla_values`` (Merton, COS)."""
    if not instruments:
        return np.zeros((spots.size, 0), dtype=np.float64)
    if isinstance(model, BatesModel | HestonNandiGARCHModel):
        rs = _rust_kernels()
        if rs is not None:
            if isinstance(model, BatesModel):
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
            return np.asarray(
                rs.cos_price_grid_spots(
                    kind,
                    params,
                    _f64(spots),
                    _f64([i.strike for i in instruments]),
                    _f64([i.maturity for i in instruments]),
                    np.asarray([i.is_call for i in instruments], dtype=bool),
                    float(market.rate),
                    float(market.dividend_yield),
                    REPRICE_COS_N,
                    spy,
                    False,
                    False,
                ),
                dtype=np.float64,
            )
    var = np.full(spots.size, start_variance(model))
    out = np.zeros((spots.size, len(instruments)))
    for k, inst in enumerate(instruments):
        out[:, k] = vanilla_values(
            model,
            spots,
            var,
            inst.maturity,
            inst.strike,
            inst.is_call,
            market.rate,
            market.dividend_yield,
        ).price
    return out


def vanilla_price_grid(
    instruments: Sequence[HedgeInstrument],
    market: SyntheticMarket,
    model: Model,
    spots: Sequence[float] | np.ndarray,
) -> np.ndarray:
    """``(n_spots, n_instruments)`` vanilla values, one row per spot.

    Same values as ``vanilla_prices(..., spot=s)`` row by row, the closed forms
    of Merton, Bates, Heston and Heston-Nandi priced for every spot in one call.
    """
    s = np.asarray(spots, dtype=np.float64)
    if isinstance(model, _StateModel):
        return _state_vanilla_prices(instruments, market, model, s)
    if isinstance(model, HestonModel):
        rs = _rust_kernels()
        if rs is not None:
            if not instruments:
                return np.zeros((s.size, 0), dtype=np.float64)
            return np.asarray(
                rs.cos_price_grid_spots(
                    0,
                    _f64([model.v0, model.kappa, model.theta, model.alpha, model.rho]),
                    _f64(s),
                    _f64([i.strike for i in instruments]),
                    _f64([i.maturity for i in instruments]),
                    np.asarray([i.is_call for i in instruments], dtype=bool),
                    float(market.rate),
                    float(market.dividend_yield),
                    SYNTH_COS_N,
                    252,
                    True,
                    True,
                ),
                dtype=np.float64,
            )
    if isinstance(model, NGARCHRiskNeutralModel):
        if not instruments or s.size == 0:
            return np.zeros((s.size, len(instruments)), dtype=np.float64)
        if np.all(s > 0.0):
            s0 = float(market.spot)
            book = [
                dataclasses.replace(inst, strike=inst.strike * s0 / float(sp))
                for sp in s
                for inst in instruments
            ]
            prices = ngarch_vanilla_prices(book, market, model, s0)
            return np.asarray(
                prices.reshape(s.size, len(instruments)) * (s / s0)[:, None],
                dtype=np.float64,
            )
    return np.array([vanilla_prices(instruments, market, model, spot=x) for x in s])


@dataclasses.dataclass(frozen=True)
class _NeutralMarket:
    """Minimal zero-rate market used to calibrate intrinsic model vol scales."""

    spot: float = 100.0
    rate: float = 0.0
    dividend_yield: float = 0.0


_NEUTRAL_MARKET = _NeutralMarket()
_VOL_SCALE_DC = 0.05
_VOL_SCALE_REF_MATURITY = 2.0


def _scale_vol_process(model: Model, c: float) -> Model:
    """Apply exact volatility-scale factor ``c`` to ``model`` (module docstring)."""
    c = max(float(c), 1e-4)
    c2 = c * c
    if isinstance(model, GBMModel):
        return dataclasses.replace(model, sigma=max(model.sigma * c, VOL_FLOOR))
    if isinstance(model, MertonModel):
        return dataclasses.replace(
            model,
            sigma=max(model.sigma * c, VOL_FLOOR),
            alpha_j=model.alpha_j * c,
            sigma_j=model.sigma_j * c,
        )
    if isinstance(model, HestonModel):
        return dataclasses.replace(
            model,
            v0=max(model.v0 * c2, VOL_FLOOR * VOL_FLOOR),
            theta=max(model.theta * c2, VOL_FLOOR * VOL_FLOOR),
            alpha=model.alpha * c,
        )
    if isinstance(model, BatesModel):
        return dataclasses.replace(
            model,
            v0=max(model.v0 * c2, VOL_FLOOR * VOL_FLOOR),
            theta=max(model.theta * c2, VOL_FLOOR * VOL_FLOOR),
            alpha=model.alpha * c,
            alpha_j=model.alpha_j * c,
            sigma_j=model.sigma_j * c,
        )
    if isinstance(model, HestonNandiGARCHModel):
        h_floor = (VOL_FLOOR * VOL_FLOOR) / float(model.steps_per_year)
        return dataclasses.replace(
            model,
            omega=max(model.omega * c2, 0.0),
            alpha=max(model.alpha * c2, 0.0),
            gamma=model.gamma / c,
            h0=max(model.h0 * c2, h_floor),
        )
    if isinstance(model, NGARCHRiskNeutralModel):
        h_floor = (VOL_FLOOR * VOL_FLOOR) / float(model.steps_per_year)
        return dataclasses.replace(
            model,
            omega=max(model.omega * c2, 0.0),
            h0=max(model.h0 * c2, h_floor),
        )
    raise TypeError(f"Unsupported model: {type(model).__name__}")


def _model_scale_key(model: Model) -> tuple[str, tuple[float, ...], int]:
    if isinstance(model, MertonModel):
        return (
            "merton",
            (
                float(model.sigma),
                float(model.lam),
                float(model.alpha_j),
                float(model.sigma_j),
            ),
            0,
        )
    if isinstance(model, HestonModel):
        return (
            "heston",
            (
                float(model.v0),
                float(model.kappa),
                float(model.theta),
                float(model.alpha),
                float(model.rho),
            ),
            0,
        )
    if isinstance(model, BatesModel):
        return (
            "bates",
            (
                float(model.v0),
                float(model.kappa),
                float(model.theta),
                float(model.alpha),
                float(model.rho),
                float(model.lam),
                float(model.alpha_j),
                float(model.sigma_j),
            ),
            0,
        )
    if isinstance(model, HestonNandiGARCHModel):
        return (
            "heston_nandi",
            (
                float(model.omega),
                float(model.alpha),
                float(model.beta),
                float(model.gamma),
                float(model.h0),
            ),
            int(model.steps_per_year),
        )
    if isinstance(model, NGARCHRiskNeutralModel):
        return (
            "ngarch_q",
            (
                float(model.omega),
                float(model.alpha),
                float(model.beta),
                float(model.gamma),
                float(model.h0),
            ),
            int(model.steps_per_year),
        )
    raise TypeError(f"Unsupported model: {type(model).__name__}")


def _rebuild_from_scale_key(key: tuple[str, tuple[float, ...], int]) -> Model:
    kind, vals, spy = key
    if kind == "merton":
        sigma, lam, alpha_j, sigma_j = vals
        return MertonModel(sigma, lam, alpha_j, sigma_j)
    if kind == "heston":
        v0, kappa, theta, alpha, rho = vals
        return HestonModel(v0, kappa, theta, alpha, rho)
    if kind == "bates":
        v0, kappa, theta, alpha, rho, lam, alpha_j, sigma_j = vals
        return BatesModel(v0, kappa, theta, alpha, rho, lam, alpha_j, sigma_j)
    if kind == "heston_nandi":
        omega, alpha, beta, gamma, h0 = vals
        return HestonNandiGARCHModel(omega, alpha, beta, gamma, h0, steps_per_year=spy)
    if kind == "ngarch_q":
        omega, alpha, beta, gamma, h0 = vals
        return NGARCHRiskNeutralModel(omega, alpha, beta, gamma, h0, steps_per_year=spy)
    raise ValueError(f"Unknown model scale key: {kind!r}")


def _fallback_vol_scale(model: Model) -> float:
    if isinstance(model, MertonModel):
        v_tot = model.sigma**2 + model.lam * (model.alpha_j**2 + model.sigma_j**2)
        return max(math.sqrt(max(v_tot, 0.0)), VOL_FLOOR)
    if isinstance(model, HestonModel | BatesModel):
        return max(math.sqrt(max(0.5 * (model.v0 + model.theta), 0.0)), VOL_FLOOR)
    if isinstance(model, _GarchModel):
        spy = float(model.steps_per_year)
        var = model.long_run_variance if model.persistence < 1.0 else model.h0
        return max(math.sqrt(max(spy * var, 0.0)), VOL_FLOOR)
    return VOL_FLOOR


@lru_cache(maxsize=128)
def _vol_scale_slope(
    model_key: tuple[str, tuple[float, ...], int], ref_maturity: float
) -> float:
    """Intrinsic ATM IV derivative ``d(IV_ATM)/dc`` at ``c = 1`` for ``ref_maturity``."""
    model = _rebuild_from_scale_key(model_key)
    t_ref = max(float(ref_maturity), 1.0 / 12.0)
    inst = (HedgeInstrument(_NEUTRAL_MARKET.spot, t_ref, True, 0.0, 0.0),)
    dc = _VOL_SCALE_DC
    try:
        m_up = _scale_vol_process(model, 1.0 + dc)
        m_dn = _scale_vol_process(model, 1.0 - dc)
        p_up = float(vanilla_prices(inst, _NEUTRAL_MARKET, m_up)[0])  # type: ignore[arg-type]
        p_dn = float(vanilla_prices(inst, _NEUTRAL_MARKET, m_dn)[0])  # type: ignore[arg-type]
        iv_up = float(
            implied_volatility(
                p_up,
                _NEUTRAL_MARKET.spot,
                _NEUTRAL_MARKET.spot,
                t_ref,
                0.0,
                True,
                0.0,
                tol=SYNTH_IV_PRICE_TOL,
            )
        )
        iv_dn = float(
            implied_volatility(
                p_dn,
                _NEUTRAL_MARKET.spot,
                _NEUTRAL_MARKET.spot,
                t_ref,
                0.0,
                True,
                0.0,
                tol=SYNTH_IV_PRICE_TOL,
            )
        )
        slope = (iv_up - iv_dn) / (2.0 * dc)
        if math.isfinite(slope) and slope > VOL_FLOOR:
            return slope
    except (ValueError, RuntimeError):
        pass
    return _fallback_vol_scale(model)


def vol_shifted(
    model: Model, dvol: float, *, ref_maturity: float = _VOL_SCALE_REF_MATURITY
) -> Model:
    """``model`` after a parallel vol shock of ``dvol`` (module docstring).

    Scales the volatility process so that a parallel shock ``dvol`` produces an
    honest ~1.00 ATM implied-vol shift at ``ref_maturity`` with no kink at
    ``dvol = 0`` and without distorting the smile skew.
    """
    dv = float(dvol)
    if dv == 0.0:
        return model
    if isinstance(model, GBMModel):
        return dataclasses.replace(model, sigma=max(model.sigma + dv, VOL_FLOOR))
    if isinstance(model, MertonModel | HestonModel | BatesModel | _GarchModel):
        t_key = round(max(float(ref_maturity), 1.0 / 12.0), 4)
        slope = _vol_scale_slope(_model_scale_key(model), t_key)
        c_floor = VOL_FLOOR / max(slope, VOL_FLOOR)
        c = max(1.0 + dv / slope, c_floor)
        return _scale_vol_process(model, c)
    raise TypeError(f"Unsupported model: {type(model).__name__}")


# --- vanillas -----------------------------------------------------------------------


def _quoted_iv(inst: HedgeInstrument, market: SyntheticMarket) -> float:
    return float(
        implied_volatility(
            inst.price,
            market.spot,
            inst.strike,
            inst.maturity,
            market.rate,
            inst.is_call,
            market.dividend_yield,
            tol=SYNTH_IV_PRICE_TOL,
        )
    )


def quoted_iv_or(
    inst: HedgeInstrument, market: SyntheticMarket, fallback: float
) -> float:
    """Quoted IV of ``inst`` on ``market``, falling back to ``fallback`` if absent."""
    if inst.price > 0.0:
        try:
            return max(_quoted_iv(inst, market), VOL_FLOOR)
        except (ValueError, RuntimeError):
            pass
    return max(float(fallback), VOL_FLOOR)


_quoted_iv_or = quoted_iv_or


def cos_vanilla_price(
    inst: HedgeInstrument, spot: float, market: SyntheticMarket, model: HestonModel
) -> float:
    """Price a single European vanilla under Heston via Rust COS (or JAX fallback)."""
    rs = _rust_kernels()
    if rs is not None:
        return float(
            rs.cos_price_quotes(
                0,
                _f64([model.v0, model.kappa, model.theta, model.alpha, model.rho]),
                np.array([float(spot)], dtype=np.float64),
                np.array([float(inst.strike)], dtype=np.float64),
                np.array([float(inst.maturity)], dtype=np.float64),
                np.array([bool(inst.is_call)], dtype=bool),
                float(market.rate),
                float(market.dividend_yield),
                SYNTH_COS_N,
                252,
                True,
                True,
            )[0]
        )
    from backend.engines.aad import enable_jax_x64

    enable_jax_x64()
    import jax.numpy as jnp

    from backend.engines.aad.calibration.cos_pricer import cos_price_call, cos_price_put

    fn = cos_price_call if inst.is_call else cos_price_put
    out = fn(
        jnp.array([inst.strike]),
        inst.maturity,
        spot,
        market.rate,
        market.dividend_yield,
        model.v0,
        model.kappa,
        model.theta,
        model.alpha,
        model.rho,
        SYNTH_COS_N,
    )
    return float(out[0])


def vanilla_prices(
    instruments: Sequence[HedgeInstrument],
    market: SyntheticMarket,
    model: Model,
    *,
    spot: float | None = None,
    vol_shift: float = 0.0,
    skew: float = 0.0,
) -> np.ndarray:
    """Vanilla values: Black-Scholes at quoted IVs (GBM model) or COS (Heston).

    ``vol_shift`` and ``skew`` (vol per unit of ``ln(K/S0)``) shock the quoted
    IVs and only apply under GBM: under Heston, shock the model instead
    (``heston_vol_shift``, ``heston_skew_shift``). Merton, Bates, Heston-Nandi
    and NGARCH-Q are valued in the model (module docstring), ``vol_shifted``
    shocks them.
    """
    s = market.spot if spot is None else spot
    if isinstance(model, NGARCHRiskNeutralModel):
        return ngarch_vanilla_prices(instruments, market, model, s)
    if isinstance(model, _StateModel):
        row: np.ndarray = _state_vanilla_prices(
            instruments, market, model, np.array([s])
        )[0]
        return row
    if isinstance(model, HestonModel):
        rs = _rust_kernels()
        if rs is not None:
            if not instruments:
                return np.zeros(0, dtype=np.float64)
            return np.asarray(
                rs.cos_price_quotes(
                    0,
                    _f64([model.v0, model.kappa, model.theta, model.alpha, model.rho]),
                    np.array([float(s)], dtype=np.float64),
                    _f64([i.strike for i in instruments]),
                    _f64([i.maturity for i in instruments]),
                    np.asarray([i.is_call for i in instruments], dtype=bool),
                    float(market.rate),
                    float(market.dividend_yield),
                    SYNTH_COS_N,
                    252,
                    True,
                    True,
                ),
                dtype=np.float64,
            )
    out = np.zeros(len(instruments))
    for k, inst in enumerate(instruments):
        if isinstance(model, HestonModel):
            out[k] = cos_vanilla_price(inst, s, market, model)
            continue
        if not isinstance(model, GBMModel):
            raise TypeError(f"Unsupported model: {type(model).__name__}")
        iv = _quoted_iv(inst, market)
        iv += vol_shift + skew * math.log(inst.strike / market.spot)
        out[k] = bs_price(
            s,
            inst.strike,
            inst.maturity,
            market.rate,
            max(iv, VOL_FLOOR),
            inst.is_call,
            market.dividend_yield,
        )
    return out


def vanilla_deltas(
    instruments: Sequence[HedgeInstrument],
    market: SyntheticMarket,
    model: Model,
    bump: float = STRESS_DELTA_BUMP_REL,
) -> np.ndarray:
    """dPrice/dS0 in the build model.

    GBM: Black-Scholes delta at each instrument's quoted IV (matching
    ``vanilla_prices``, ``stress`` and ``hedge_spot_profile``; falls back to
    ``model.sigma`` if an instrument carries no quote price). The five others:
    central difference of ``vanilla_prices`` (COS, Merton's series, NGARCH-Q's
    Monte-Carlo on fixed normals).
    """
    if isinstance(model, GBMModel):
        return np.array(
            [
                bs_delta(
                    market.spot,
                    i.strike,
                    i.maturity,
                    market.rate,
                    quoted_iv_or(i, market, model.sigma),
                    i.is_call,
                    market.dividend_yield,
                )
                for i in instruments
            ]
        )
    h = bump * market.spot
    up = vanilla_prices(instruments, market, model, spot=market.spot + h)
    down = vanilla_prices(instruments, market, model, spot=market.spot - h)
    return np.asarray((up - down) / (2.0 * h))


# --- Heston shock mappings -----------------------------------------------------------


def heston_vol_shift(model: HestonModel, dvol: float) -> HestonModel:
    """Scale Heston ``(v0, theta, alpha)`` for a parallel vol shock ``dvol``."""
    shifted = vol_shifted(model, dvol)
    assert isinstance(shifted, HestonModel)
    return shifted


def skew_slope(model: HestonModel, market: SyntheticMarket, T: float) -> float:
    lo, hi = STRESS_SKEW_STRIKES
    ivs = []
    for frac in (lo, hi):
        k = frac * market.spot
        is_call = k >= market.spot
        inst = HedgeInstrument(k, T, is_call, 0.0, 0.0)
        p = cos_vanilla_price(inst, market.spot, market, model)
        ivs.append(
            implied_volatility(
                p,
                market.spot,
                k,
                T,
                market.rate,
                is_call,
                market.dividend_yield,
                tol=SYNTH_IV_PRICE_TOL,
            )
        )
    return float((ivs[1] - ivs[0]) / (math.log(hi) - math.log(lo)))


def heston_skew_shift_details(
    model: HestonModel, market: SyntheticMarket, T: float, slope_shift: float
) -> tuple[HestonModel, float, bool]:
    """Solve for ``rho`` achieving ``slope_shift``, returning ``(model, achieved, saturated)``.

    Uses exact bounded root-finding (Brent's method on ``[-STRESS_RHO_MAX,
    +STRESS_RHO_MAX]``) instead of a single Newton step. When the requested
    shift exceeds what ``rho`` in ``[-STRESS_RHO_MAX, +STRESS_RHO_MAX]`` can
    deliver, returns the clamped boundary model together with the actually
    achieved shift and ``saturated=True``.
    """
    shift = float(slope_shift)
    if shift == 0.0:
        return model, 0.0, False
    base = skew_slope(model, market, T)
    target = base + shift
    lo_rho = -float(STRESS_RHO_MAX)
    hi_rho = float(STRESS_RHO_MAX)
    s_lo = skew_slope(dataclasses.replace(model, rho=lo_rho), market, T)
    s_hi = skew_slope(dataclasses.replace(model, rho=hi_rho), market, T)
    f_lo = s_lo - target
    f_hi = s_hi - target
    if f_lo == 0.0:
        return dataclasses.replace(model, rho=lo_rho), s_lo - base, False
    if f_hi == 0.0:
        return dataclasses.replace(model, rho=hi_rho), s_hi - base, False
    if f_lo * f_hi < 0.0:
        new_rho = float(
            brentq(
                lambda x: (
                    skew_slope(dataclasses.replace(model, rho=float(x)), market, T)
                    - target
                ),
                lo_rho,
                hi_rho,
                xtol=1e-6,
                rtol=1e-6,
            )
        )
        shifted = dataclasses.replace(model, rho=new_rho)
        return shifted, skew_slope(shifted, market, T) - base, False
    # Requested shift lies outside the reachable correlation range.
    if abs(f_lo) <= abs(f_hi):
        return dataclasses.replace(model, rho=lo_rho), s_lo - base, True
    return dataclasses.replace(model, rho=hi_rho), s_hi - base, True


def heston_skew_shift(
    model: HestonModel, market: SyntheticMarket, T: float, slope_shift: float
) -> HestonModel:
    """``rho`` moved so that the IV slope in ``ln K`` at ``T`` moves by ``slope_shift``."""
    return heston_skew_shift_details(model, market, T, slope_shift)[0]

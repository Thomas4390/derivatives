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
- ``vol_shifted``: the annualised vol of the start state and of the long run
  both move by ``dvol``, floored at ``VOL_FLOOR``, as ``sqrt(v0)`` and
  ``sqrt(theta)`` under Heston. Merton moves its diffusion vol ``sigma``, the
  jumps unchanged: the rare large jumps of the calibrated model live in the
  tails, the ATM implied vol follows ``sigma`` (moving the total vol instead
  would move the ATM vol 1.4 times the shock). Bates moves ``v0`` and ``theta``
  as Heston. The GARCH models
  move ``h0`` and the long-run variance ``h_inf`` (per trading day, annualised
  with ``steps_per_year``) by rescaling ``omega`` at fixed persistence:
  ``omega = h_inf (1 - p) - alpha`` (Heston-Nandi, ``p = beta + alpha
  gamma^2``) or ``h_inf (1 - p)`` (NGARCH-Q, ``p = beta + alpha (1 +
  gamma^2)``), floored at 0, so a large cut lowers the long run less than
  asked. A non-stationary GARCH (``p >= 1``) only moves ``h0``. The ATM
  implied vol then moves by less than ``dvol`` under NGARCH-Q: about 60 % of
  a 2-point shock at 1 year and 70 % at 3 years on the default market, whose
  start vol (2.4 %) sits far below the long run.

Author: Thomas Vaudescal
Created: 2026
"""

from __future__ import annotations

import dataclasses
import math
from collections.abc import Sequence

import numpy as np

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
    STRESS_RHO_FD_STEP,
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


def _shift_vol(vol: float, dvol: float) -> float:
    return max(vol + dvol, VOL_FLOOR)


def _garch_vol_shift(model: _GarchModel, dvol: float) -> _GarchModel:
    spy = model.steps_per_year
    h0 = _shift_vol(math.sqrt(spy * model.h0), dvol) ** 2 / spy
    p = model.persistence
    if p >= 1.0:
        return dataclasses.replace(model, h0=h0)
    h_inf = _shift_vol(math.sqrt(spy * model.long_run_variance), dvol) ** 2 / spy
    omega = h_inf * (1.0 - p)
    if isinstance(model, HestonNandiGARCHModel):
        omega -= model.alpha
    return dataclasses.replace(model, omega=max(omega, 0.0), h0=h0)


def vol_shifted(model: Model, dvol: float) -> Model:
    """``model`` after a parallel vol shock of ``dvol`` (module docstring).

    Delegates to :meth:`VolBumpable.with_bumped_vol` where mathematically
    equivalent (GBM, Merton, Heston, Bates — flooring diffusion vol at
    ``VOL_FLOOR``). GARCH models use :func:`_garch_vol_shift` because their
    ``with_bumped_vol(parallel_theta=True)`` rescales ``omega`` by
    ``new_h0 / h0`` rather than shifting ``sqrt(long_run_variance)`` by
    ``dvol``.
    """
    if isinstance(model, GBMModel | MertonModel):
        if model.sigma + dvol >= VOL_FLOOR:
            return model.with_bumped_vol(dvol, parallel_theta=True)
        return dataclasses.replace(model, sigma=VOL_FLOOR)
    if isinstance(model, HestonModel | BatesModel):
        return model.with_bumped_vol(dvol, parallel_theta=True)
    if isinstance(model, _GarchModel):
        return _garch_vol_shift(model, dvol)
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
    """``sqrt(v0)`` and ``sqrt(theta)`` both moved by ``dvol`` (module docstring)."""
    return model.with_bumped_vol(dvol, parallel_theta=True)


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


def heston_skew_shift(
    model: HestonModel, market: SyntheticMarket, T: float, slope_shift: float
) -> HestonModel:
    """``rho`` moved so that the IV slope in ``ln K`` at ``T`` moves by ``slope_shift``."""
    h = STRESS_RHO_FD_STEP
    rho = model.rho
    lo_rho, hi_rho = max(rho - h, -STRESS_RHO_MAX), min(rho + h, STRESS_RHO_MAX)
    d_slope = (
        skew_slope(dataclasses.replace(model, rho=hi_rho), market, T)
        - skew_slope(dataclasses.replace(model, rho=lo_rho), market, T)
    ) / (hi_rho - lo_rho)
    new_rho = rho + slope_shift / d_slope if d_slope != 0.0 else rho
    new_rho = float(np.clip(new_rho, -STRESS_RHO_MAX, STRESS_RHO_MAX))
    return dataclasses.replace(model, rho=new_rho)

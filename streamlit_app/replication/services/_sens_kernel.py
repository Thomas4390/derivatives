"""
Kernel side of the sensitivities service (Merton, Bates, Heston-Nandi, NGARCH-Q)
================================================================================

These four models have no differentiable note pricer in the app: their Greeks
are central finite differences of the pricing kernels (``backend.accel``, Rust
or Numba) on common normals, and their bucketed vega goes through a
calibration Jacobian, as under Heston (``_sens_heston``).

Note partials
-------------
The note runs on the daily pricing grid (``PRICING_STEPS_PER_YEAR``, which the
GARCH kernels require) with ``n_paths`` paths that the engine draws from
``seed``, one stream per path: every bump below reads the same normals
(common random numbers, CRN).

- ``dV/dS`` and gamma: the paths start at ``S (1 +- h)``,
  ``h = SENS_SPOT_BUMP_REL``, against a fixing kept at ``S`` (the kernel's
  ``fixing``).
- ``dV/dr``: the spec rebuilt at ``r +- KERNEL_RATE_BUMP`` (its ``obs_df``) and
  the kernel run at that rate, so the drift and every discount factor move.
- vega: one central difference per **calibration mode** ``j`` (below), the
  parameters moved by ``+- eps directions[j]``, ``eps`` sized so that the
  model IVs move by ``KERNEL_MODE_IV_RMS`` (root mean square over the
  quotes). Each bump is then a realistic recalibration, whatever the scale of
  the parameters: a fixed relative bump would be a 10 % move of Heston-Nandi's
  persistence (0.994), past 1.
- theta: the note one grid step later, ``(V(T - dt) - V(T)) / dt`` with
  ``dt = T / n_steps`` (one trading day): the remaining life on
  ``n_steps - 1`` steps, each observation one step closer and its discount
  factor ``exp(r dt)`` higher, spot, fixing and model state unchanged. The
  shorter run reads the first ``n_steps - 1`` steps of the same streams.

Gamma and theta are at fixed calibrated parameters, as under Heston. The
payoff is the exact kernel payoff, without the sigmoid smoothing of the AAD
models (``eps`` does not apply here): the coupon, autocall and knock-in
indicators make the spot differences noisy, gamma most of all, which
``greeks_se`` reports. The default size stays ``SENS_N_PATHS`` (20 000), as
for the AAD models, so a call fits the 3 s budget on two threads (Bates, the
slowest kernel with four normals a step, makes 16 pricings of the 3-year
Phoenix). Five times more paths divide the standard errors by 2.2 at about
five times the time.

Standard errors
---------------
The paths are split into ``SENS_SE_BLOCKS`` contiguous blocks, every Greek and
every bucket is computed block by block, ``greeks_se`` and ``bucket_se`` are
the batch-means SEs (the same as propagating the block covariance of the
slopes through the Jacobian, Heston's formula). The Jacobian itself is
deterministic (closed forms).

Calibration Jacobian (Merton, Bates, Heston-Nandi)
--------------------------------------------------
``calibration_jacobian(name, market)``: the linear response of the calibrated
parameters to the market quotes, Gauss-Newton on an implied-vol least squares.
The residual of quote ``i`` is the IV gap ``e_i = IV_model,i(theta, S, r, q) -
sigma_i``. A Gauss-Newton step from the calibrated parameters moves them by
``J^+ (d sigma - e - de/dx dx)``, so its derivatives are ``d_ivs = J^+``,
``d_spot = -J^+ de/dS`` (quotes held in IV at
absolute strikes, as Heston's ``d_spot``), ``d_rate``, ``d_div`` likewise. The
model IV is inverted once at the fit, its derivatives follow from
``P_BS(IV_model, x) = P_model(x)``: ``dIV/dx = (dP_model/dx - dP_BS/dx) /
vega``, the Black-Scholes vega and Greeks taken **at the model IV**, not at
the quote (Merton misses some quotes by 16 vol points, the vegas then differ
by a factor up to 10 and a Jacobian built at the quoted IVs no longer inverts
the model's own IV moves). The derivatives are central differences of
closed-form put prices (call and put share ``dP/dtheta``, ``dP/dS - e^{-qT}``
and so on by parity, so puts serve every quote). A quote without a model IV
is left out (zero row):
Merton's series and Bates' COS through ``backend.hedging.vanilla_state``,
Heston-Nandi by COS on its characteristic function (``_hn_puts``, every
strike of a maturity in one recursion).

Approximations, against Heston's exact implicit differentiation of its own
calibrator:

- the backend calibrators of these models do not minimise exactly this
  objective (vega-weighted prices, Merton's Tikhonov prior on ``sigma``,
  bounds, reparametrisation), so their output is not a stationary point of
  it: on the default market the IV residual projects 45 % of its norm onto
  the kept modes under Merton, 64 % under Heston-Nandi (Bates fits, 2e-5 in
  vol). ``d_ivs`` is the derivative of one Gauss-Newton step taken from the
  shipped parameters, not of a converged refit,
- Gauss-Newton drops the second-order term ``sum e_i d2e_i``, small when the
  model fits (Bates, 2e-5 in vol) and not negligible otherwise (Merton and
  Heston-Nandi miss the surface by about 1.8 vol point),
- ``J^+`` is a truncated pseudo-inverse of ``J`` scaled by the parameter
  values, singular values below ``JAC_RCOND`` of the largest dropped: Bates'
  ``lam`` sits on its lower bound and its jump size is then unidentified,
  those directions get no response instead of an exploding one.

The kept singular triplets factor ``d_ivs = directions^T modes``: ``modes``
are orthonormal IV patterns, ``directions`` the parameter move per unit of
each. The note's bucket vega is ``sum_j slope_j modes_j`` with ``slope_j`` the
directional derivative above, the same as ``d_ivs^T dV/dtheta`` with fewer
pricings. Delta and rho add the recalibration, ``slope . mode_spot`` and
``slope . mode_rate``, as Heston's ``dV/dtheta . dtheta*/dS``.
``bucket_rank`` is the number of kept modes, the rank of ``d_ivs``: every
bucket vector lies in their span. ``numerical_rank(d_ivs)`` would miss one
under Heston-Nandi, whose parameters span ten orders of magnitude (``alpha``
near 1e-6, ``gamma`` near 760).

NGARCH-Q: parallel vega only
----------------------------
NGARCH-Q has no characteristic function, so its Jacobian would rest on
Monte-Carlo prices of deep out-of-the-money quotes divided by their small
vegas. One trial on Merton against its closed form (50 000 paths, vegas then
taken at the quoted IV, not retried with the final weighting) put the columns
8 to 25 % off. The service takes the degradation the specification allows
instead: ``bucket_vega`` holds
one number, the derivative of the note along ``_repricing.vol_shifted`` (the
start and long-run vols both move by the shock, ``KERNEL_VOL_BUMP`` both
ways), ``bucket_rank`` is 1, delta and rho are at fixed parameters, and
``Sensitivities.parallel_vega_only`` says so. The vanillas of a hedge get the
same parallel vega (``instrument_parallel_vega``).

Author: Thomas Vaudescal
Created: 2026
"""

from __future__ import annotations

import dataclasses
import math
from collections.abc import Sequence
from dataclasses import dataclass
from functools import lru_cache
from typing import cast

import numpy as np
from scipy.special import ndtr

from backend.accel import price_note
from backend.accel.note_spec import NoteSpec, note_spec_from_product
from backend.core.interfaces import Model
from backend.core.structured_product import StructuredProduct
from backend.hedging import (
    HedgeInstrument,
    kernel_model,
    ngarch_vanilla_prices,
    start_variance,
    vanilla_values,
    vol_shifted,
)
from backend.market.synthetic import SyntheticMarket
from backend.models.bates import BatesModel
from backend.models.heston_nandi import HestonNandiGARCHModel
from backend.models.ngarch_q import NGARCHRiskNeutralModel
from backend.rust_accel import f64 as _f64
from backend.rust_accel import kernels as _rust_kernels
from backend.utils.constants.replication import (
    PRICING_STEPS_PER_YEAR,
    REPRICE_COS_L,
    REPRICE_COS_N,
    REPRICE_CUMULANT_DU,
    SENS_N_PATHS,
    SENS_SE_BLOCKS,
    SENS_SEED,
    SENS_SPOT_BUMP_REL,
    SYNTH_IV_PRICE_TOL,
)
from backend.utils.logging import get_logger
from backend.utils.math import implied_volatility
from streamlit_app.replication.services._sens_common import block_se
from streamlit_app.replication.services._sens_heston import CalibrationJacobian
from streamlit_app.replication.services.models import calibrated_model
from streamlit_app.replication.services.termsheet import TermSheet

logger = get_logger(__name__)

__all__ = [
    "JACOBIAN_MODELS",
    "KERNEL_MODELS",
    "KernelGreeks",
    "calibration_jacobian",
    "instrument_parallel_vega",
    "kernel_greeks",
    "vanilla_bucket_vega",
]

KERNEL_MODELS: tuple[str, ...] = ("Merton", "Bates", "Heston-Nandi", "NGARCH-Q")
# Models whose bucketed vega goes through a closed-form calibration Jacobian.
JACOBIAN_MODELS: tuple[str, ...] = ("Merton", "Bates", "Heston-Nandi")

# Local to this module (the replication constants are outside its scope).
# Note: central bump along each calibration mode, sized so that the model IVs
# move by this much (root mean square over the quotes): half a vol point.
KERNEL_MODE_IV_RMS = 0.005
# Note: central bump of the rate (absolute, both drift and discounting).
KERNEL_RATE_BUMP = 1e-3
# Note: wider relative spot bump for Gamma FD (reduces MC variance by 9x over
# the 1 % Delta bump while staying well inside the smooth interior).
KERNEL_GAMMA_BUMP_REL = 0.03
# Note: multi-day horizon for Theta FD (trading days), strictly before the
# first observation/call date so no discrete coupon/autocall jump is crossed.
KERNEL_THETA_STEPS = 10
# NGARCH-Q: central bump of the parallel vol shock (1 vol point).
KERNEL_VOL_BUMP = 0.01
# Jacobian: central bumps on closed-form prices (relative to theta and S,
# absolute for r and q), and the relative singular-value cut of J^+.
JAC_PARAM_BUMP_REL = 1e-4
JAC_SPOT_BUMP_REL = 1e-4
JAC_RATE_BUMP = 1e-5
JAC_RCOND = 1e-4
_C2_FLOOR = 1e-12


# --- closed-form puts ------------------------------------------------------------------


def _hn_puts(
    model: HestonNandiGARCHModel,
    s: float,
    r: float,
    q: float,
    t: float,
    strikes: np.ndarray,
) -> np.ndarray:
    """Heston-Nandi puts of one maturity by COS (Fang and Oosterlee 2008).

    ``phi(u) = E[exp(i u ln(S_t / S))]`` from the model's numba recursion, the
    window ``c1 +- REPRICE_COS_L sqrt(c2)`` from its first two cumulants, put
    payoff integrated in closed form on ``[a, min(b, ln(K / S))]``.
    """

    def phi(u: np.ndarray) -> np.ndarray:
        return np.asarray(
            model.characteristic_function_vectorized(
                np.asarray(u, dtype=np.complex128), 1.0, t, r, q
            )
        )

    du = REPRICE_CUMULANT_DU
    log_phi = np.log(phi(np.array([du]))[0])
    c1 = log_phi.imag / du
    c2 = max(-2.0 * log_phi.real / (du * du), _C2_FLOOR)
    a = c1 - REPRICE_COS_L * math.sqrt(c2)
    b = c1 + REPRICE_COS_L * math.sqrt(c2)
    w = b - a
    k = np.arange(REPRICE_COS_N, dtype=np.float64)
    u = k * math.pi / w
    coef = np.real(phi(u) * np.exp(-1j * u * a))
    x = np.log(s / strikes)
    d = np.minimum(b, -x)  # put region: ln(S_t / S) < ln(K / S)
    span = np.maximum(d - a, 0.0)
    arg = u[None, :] * span[:, None]
    safe = np.where(k == 0, 1.0, u)
    psi = np.where(k == 0, span[:, None], np.sin(arg) / safe)
    e_d = np.exp(a + span)[:, None]
    chi = (e_d * (np.cos(arg) + u * np.sin(arg)) - math.exp(a)) / (1.0 + u * u)
    v = 2.0 / w * strikes[:, None] * (psi - np.exp(x)[:, None] * chi)
    v[:, 0] *= 0.5
    out: np.ndarray = math.exp(-r * t) * (v @ coef)
    return out


def _puts(
    model: Model,
    s: float,
    r: float,
    q: float,
    strikes: np.ndarray,
    maturities: np.ndarray,
) -> np.ndarray:
    """Closed-form puts at every ``(strike, maturity)`` pair, one call per maturity.

    Merton and Bates go through ``vanilla_values``, homogeneous of degree one
    in ``(S, K)``: ``P(S, K) = K P(S / K, 1)`` prices a whole maturity at once.
    """
    strikes = np.asarray(strikes, dtype=np.float64)
    maturities = np.asarray(maturities, dtype=np.float64)
    if strikes.size == 0:
        return np.empty(0, dtype=np.float64)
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
                rs.cos_price_quotes(
                    kind,
                    params,
                    np.array([float(s)], dtype=np.float64),
                    _f64(strikes),
                    _f64(maturities),
                    np.zeros(strikes.size, dtype=bool),
                    float(r),
                    float(q),
                    REPRICE_COS_N,
                    spy,
                    False,
                    False,
                ),
                dtype=np.float64,
            )
    out = np.empty(strikes.size)
    var = start_variance(model)
    for t in np.unique(maturities):
        ix = np.flatnonzero(maturities == t)
        k = strikes[ix]
        if isinstance(model, HestonNandiGARCHModel):
            out[ix] = _hn_puts(model, s, r, q, float(t), k)
            continue
        out[ix] = (
            k
            * vanilla_values(
                model, s / k, np.full(k.size, var), float(t), 1.0, False, r, q
            ).price
        )
    return out


def _bs_puts(
    s: float, k: np.ndarray, t: np.ndarray, r: float, q: float, sigma: np.ndarray
) -> np.ndarray:
    sq = sigma * np.sqrt(t)
    d1 = (np.log(s / k) + (r - q + 0.5 * sigma * sigma) * t) / sq
    out: np.ndarray = k * np.exp(-r * t) * ndtr(-(d1 - sq)) - s * np.exp(-q * t) * ndtr(
        -d1
    )
    return out


def _model_ivs(
    puts: np.ndarray,
    strikes: np.ndarray,
    maturities: np.ndarray,
    is_call: np.ndarray,
    market: SyntheticMarket,
) -> np.ndarray:
    """Implied vols of model puts, each quote inverted as its own type, NaN if none."""
    s, r, q = market.spot, market.rate, market.dividend_yield
    out = np.full(puts.size, np.nan)
    for i, (p, k, t, c) in enumerate(zip(puts, strikes, maturities, is_call)):
        price = p + s * math.exp(-q * t) - k * math.exp(-r * t) if c else p
        try:
            out[i] = implied_volatility(
                float(price),
                s,
                float(k),
                float(t),
                r,
                bool(c),
                q,
                tol=SYNTH_IV_PRICE_TOL,
            )
        except (ValueError, RuntimeError):
            continue
    n_nan = int(np.isnan(out).sum())
    if n_nan:
        logger.warning("%d quote(s) without a model IV left out of the Jacobian", n_nan)
    return out


def _bs_vega(
    s: float, k: np.ndarray, t: np.ndarray, r: float, q: float, sigma: np.ndarray
) -> np.ndarray:
    sq = sigma * np.sqrt(t)
    d1 = (np.log(s / k) + (r - q + 0.5 * sigma * sigma) * t) / sq
    out: np.ndarray = s * np.exp(-q * t - 0.5 * d1 * d1) * np.sqrt(t / (2.0 * math.pi))
    return out


# --- calibration Jacobian ----------------------------------------------------------


@dataclass(frozen=True)
class GaussNewtonJacobian(CalibrationJacobian):
    """``CalibrationJacobian`` with the factors of its truncated pseudo-inverse.

    ``d_ivs = directions.T @ modes``: ``modes`` (``(k, n_quotes)``, orthonormal)
    are the IV patterns the model can follow, ``directions`` (``(k, p)``) the
    parameter move of one unit of each. ``mode_spot`` and ``mode_rate`` are the
    mode coordinates of the spot and rate responses, ``d_spot =
    directions.T @ mode_spot``.
    """

    directions: np.ndarray
    modes: np.ndarray
    mode_spot: np.ndarray
    mode_rate: np.ndarray


def _theta(model: Model) -> np.ndarray:
    """Kernel parameters of ``model``, also the order of its fields."""
    return np.array(kernel_model(model)[1], dtype=np.float64)


def _rebuild(model: Model, theta: np.ndarray) -> Model:
    vals = [float(x) for x in theta]
    if isinstance(model, HestonNandiGARCHModel | NGARCHRiskNeutralModel):
        return type(model)(*vals, steps_per_year=model.steps_per_year)
    return type(model)(*vals)


def _mode_step_valid(
    name: str,
    base: np.ndarray,
    cand: np.ndarray,
    p_bounds: tuple[float, float] | None,
) -> bool:
    if name == "merton":
        # [sigma, lam, alpha_j, sigma_j]
        if cand[0] <= 0.0:
            return False
        for idx in (1, 3):
            if base[idx] > 0.0 and cand[idx] < 0.0:
                return False
        return True
    if name == "bates":
        # [v0, kappa, theta, alpha, rho, lam, alpha_j, sigma_j]
        for idx in (0, 1, 2, 3, 5, 7):
            if base[idx] > 0.0 and cand[idx] < 0.0:
                return False
        return bool(abs(cand[4]) <= 1.0 - 1e-4)
    if name == "heston_nandi":
        # [omega, alpha, beta, gamma, h0]
        for idx in range(5):
            if base[idx] > 0.0 and cand[idx] < 0.0:
                return False
        if p_bounds is not None:
            pers = float(cand[2] + cand[1] * cand[3] * cand[3])
            if not (p_bounds[0] <= pers <= p_bounds[1]):
                return False
        return True
    return True


def _clamp_zero_boundary(name: str, base: np.ndarray, cand: np.ndarray) -> np.ndarray:
    """Clip non-negative coordinates that sit at 0 in ``base`` so bumps stay valid."""
    out = cand.copy()
    if name == "merton":
        nonneg = (1, 3)
    elif name == "bates":
        nonneg = (0, 1, 2, 3, 5, 7)
    elif name == "heston_nandi":
        nonneg = (0, 1, 2, 3, 4)
    else:
        nonneg = ()
    for idx in nonneg:
        if base[idx] == 0.0 and out[idx] < 0.0:
            out[idx] = 0.0
    return out


def _safe_mode_step(
    name: str, theta: np.ndarray, direction: np.ndarray, eps: float
) -> float:
    """Largest ``eps / 2**k`` keeping both ``theta +- step * direction`` in-domain.

    For Heston-Nandi, when the calibrated model is stationary (``p0 < 1``), the
    persistence ``beta + alpha * gamma^2`` is also kept within
    ``+- 0.15 * (1 - p0)`` of ``p0`` so curved SVD modes cannot push persistence
    past 1 or collapse the long-run variance by an order of magnitude.
    """
    p_bounds: tuple[float, float] | None = None
    if name == "heston_nandi":
        p0 = float(theta[2] + theta[1] * theta[3] * theta[3])
        if p0 < 1.0:
            margin = 0.15 * (1.0 - p0)
            p_bounds = (p0 - margin, p0 + margin)
    step = float(eps)
    for _ in range(30):
        up = theta + step * direction
        dn = theta - step * direction
        if _mode_step_valid(name, theta, up, p_bounds) and _mode_step_valid(
            name, theta, dn, p_bounds
        ):
            return step
        step *= 0.5
    return step


@dataclass(frozen=True)
class _AtmCall:
    strike: float
    maturity: float
    is_call: bool = True


@lru_cache(maxsize=32)
def _ngarch_parallel_iv_shift(
    market: SyntheticMarket,
    model: NGARCHRiskNeutralModel,
    h: float,
    maturity: float | None = None,
    ref_maturity: float | None = None,
) -> float:
    """ATM implied-vol shift produced by ``vol_shifted(model, +-h)``.

    When ``maturity`` is given, evaluates the ATM implied-vol shift directly at
    that maturity (matching the note or vanilla horizon) instead of averaging
    across all market maturities. Falls back to the mean across
    ``market.maturities`` only when ``maturity`` is omitted or invalid.
    """
    fallback = 2.0 * float(h)
    shift_kw = {} if ref_maturity is None else {"ref_maturity": float(ref_maturity)}
    m_up = cast(NGARCHRiskNeutralModel, vol_shifted(model, h, **shift_kw))
    m_dn = cast(NGARCHRiskNeutralModel, vol_shifted(model, -h, **shift_kw))
    if maturity is not None and float(maturity) > 0.0:
        mats = [float(maturity)]
    else:
        mats = [float(t) for t in market.maturities if float(t) > 0.0]
    if not mats:
        return fallback
    atm_probes = [_AtmCall(float(market.spot), t, True) for t in mats]
    p_up = ngarch_vanilla_prices(atm_probes, market, m_up, market.spot)
    p_dn = ngarch_vanilla_prices(atm_probes, market, m_dn, market.spot)
    s, r, q = float(market.spot), float(market.rate), float(market.dividend_yield)
    diffs: list[float] = []
    for t, pu, pd in zip(mats, p_up, p_dn, strict=True):
        try:
            iv_up = float(
                implied_volatility(
                    float(pu), s, s, t, r, True, q, tol=SYNTH_IV_PRICE_TOL
                )
            )
            iv_dn = float(
                implied_volatility(
                    float(pd), s, s, t, r, True, q, tol=SYNTH_IV_PRICE_TOL
                )
            )
            diff = iv_up - iv_dn
            if math.isfinite(diff) and diff > 1e-6:
                diffs.append(diff)
        except (ValueError, RuntimeError):
            continue
    return float(np.mean(diffs)) if diffs else fallback


@lru_cache(maxsize=8)
def calibration_jacobian(
    model_name: str, market: SyntheticMarket
) -> GaussNewtonJacobian:
    """Gauss-Newton Jacobian of the calibration of ``model_name`` (module docstring).

    Memoised per model and market. ``JACOBIAN_MODELS`` only.
    """
    if model_name not in JACOBIAN_MODELS:
        raise ValueError(f"no calibration Jacobian for {model_name!r}")
    model = calibrated_model(model_name, market)
    theta = _theta(model)
    strikes, maturities, _, is_call = market.quotes()
    s, r, q = market.spot, market.rate, market.dividend_yield
    model_iv = _model_ivs(
        _puts(model, s, r, q, strikes, maturities), strikes, maturities, is_call, market
    )
    vega = _bs_vega(s, strikes, maturities, r, q, model_iv)
    weight = np.where(np.isfinite(model_iv), 1.0 / vega, 0.0)  # no IV: row dropped
    model_iv = np.nan_to_num(model_iv, nan=1.0)

    def gap(th: np.ndarray, s_: float, r_: float, q_: float) -> np.ndarray:
        """Model put minus the Black-Scholes put at the model IV, price units.

        Divided by the vega, its derivatives are those of the model IV
        (implicit function of ``P_BS(IV, x) = P_model(x)``).
        """
        model_puts = _puts(_rebuild(model, th), s_, r_, q_, strikes, maturities)
        out: np.ndarray = model_puts - _bs_puts(
            s_, strikes, maturities, r_, q_, model_iv
        )
        return out

    cols = []
    for i, x in enumerate(theta):
        h = JAC_PARAM_BUMP_REL * (abs(x) if x != 0.0 else 1.0)
        up, dn = theta.copy(), theta.copy()
        up[i] += h
        dn[i] -= h
        cols.append((gap(up, s, r, q) - gap(dn, s, r, q)) / (2.0 * h))
    jac = np.column_stack(cols) * weight[:, None]
    h_s = JAC_SPOT_BUMP_REL * s
    de_ds = (gap(theta, s + h_s, r, q) - gap(theta, s - h_s, r, q)) / (2.0 * h_s)
    h_r = JAC_RATE_BUMP
    de_dr = (gap(theta, s, r + h_r, q) - gap(theta, s, r - h_r, q)) / (2.0 * h_r)
    de_dq = (gap(theta, s, r, q + h_r) - gap(theta, s, r, q - h_r)) / (2.0 * h_r)

    scale = np.where(theta != 0.0, np.abs(theta), 1.0)
    u, sv, vt = np.linalg.svd(jac * scale, full_matrices=False)
    keep = sv > JAC_RCOND * sv[0]
    directions = (vt[keep] / sv[keep][:, None]) * scale  # (k, p)
    modes = u[:, keep].T  # (k, n_quotes), orthonormal
    pinv = directions.T @ modes
    logger.info(
        "%s calibration Jacobian: %d of %d directions kept (singular values %s)",
        model_name,
        int(keep.sum()),
        sv.size,
        np.array2string(sv, precision=3),
    )
    mode_spot, mode_rate, mode_div = (
        -modes @ (x * weight) for x in (de_ds, de_dr, de_dq)
    )
    return GaussNewtonJacobian(
        theta_star=theta,
        d_ivs=pinv,
        d_spot=directions.T @ mode_spot,
        d_rate=directions.T @ mode_rate,
        d_div=directions.T @ mode_div,
        directions=directions,
        modes=modes,
        mode_spot=mode_spot,
        mode_rate=mode_rate,
    )


def vanilla_bucket_vega(
    model_name: str,
    market: SyntheticMarket,
    strikes: Sequence[float],
    maturities: Sequence[float],
) -> np.ndarray:
    """``d price / d market_ivs`` of vanillas through the calibration Jacobian.

    Shape ``(n_instruments, n_quotes)``, the layout of the note's buckets. A
    call and a put of the same strike share it (parity does not depend on the
    model parameters).
    """
    jac = calibration_jacobian(model_name, market)
    model = calibrated_model(model_name, market)
    k = np.asarray(strikes, dtype=np.float64)
    t = np.asarray(maturities, dtype=np.float64)
    if k.size == 0:
        return np.zeros((0, market.ivs.size))
    s, r, q = market.spot, market.rate, market.dividend_yield
    if isinstance(model, BatesModel | HestonNandiGARCHModel):
        rs = _rust_kernels()
        if rs is not None:
            th = np.asarray(jac.theta_star, dtype=np.float64)
            if isinstance(model, BatesModel):
                kind = 1
                params = _f64(th)
                spy = 252
            else:
                kind = 2
                params = _f64(th)
                spy = int(model.steps_per_year)
            _, jac_cos = rs.cos_price_and_jac_quotes(
                kind,
                params,
                np.array([float(s)], dtype=np.float64),
                _f64(k),
                _f64(t),
                np.zeros(k.size, dtype=bool),
                float(r),
                float(q),
                REPRICE_COS_N,
                spy,
                False,
                False,
                False,
            )
            jac_arr = np.asarray(jac_cos, dtype=np.float64)
            out_rs: np.ndarray = jac_arr @ jac.d_ivs
            return out_rs
    cols = []
    for i, x in enumerate(jac.theta_star):
        h = JAC_PARAM_BUMP_REL * (abs(x) if x != 0.0 else 1.0)
        up, dn = jac.theta_star.copy(), jac.theta_star.copy()
        up[i] += h
        dn[i] -= h
        p_up = _puts(_rebuild(model, up), s, r, q, k, t)
        p_dn = _puts(_rebuild(model, dn), s, r, q, k, t)
        cols.append((p_up - p_dn) / (2.0 * h))
    out: np.ndarray = np.column_stack(cols) @ jac.d_ivs
    return out


def instrument_parallel_vega(
    market: SyntheticMarket, instruments: Sequence[HedgeInstrument]
) -> np.ndarray:
    """NGARCH-Q vanillas along ``vol_shifted``, shape ``(n_instruments, 1)``.

    Monte-Carlo prices on fixed normals (``_repricing.ngarch_vanilla_prices``),
    central difference of ``KERNEL_VOL_BUMP``, normalised per maturity by the
    ATM implied-vol shift at each instrument's horizon so every vanilla shares
    the exact 1-vol-point scale.
    """
    insts = list(instruments)
    if not insts:
        return np.zeros((0, 1), dtype=np.float64)
    model = calibrated_model("NGARCH-Q", market)
    assert isinstance(model, NGARCHRiskNeutralModel)
    h = KERNEL_VOL_BUMP
    m_up = cast(NGARCHRiskNeutralModel, vol_shifted(model, h))
    m_dn = cast(NGARCHRiskNeutralModel, vol_shifted(model, -h))
    up = ngarch_vanilla_prices(insts, market, m_up, market.spot)
    dn = ngarch_vanilla_prices(insts, market, m_dn, market.spot)
    d_ivs = np.array(
        [
            _ngarch_parallel_iv_shift(market, model, h, maturity=float(i.maturity))
            for i in insts
        ],
        dtype=np.float64,
    )
    out: np.ndarray = ((up - dn) / d_ivs)[:, None]
    return out


# --- note Greeks ---------------------------------------------------------------------


@dataclass(frozen=True)
class KernelGreeks:
    """Greeks, buckets, their SEs, ``rank`` and ``parallel_only`` (NGARCH-Q)."""

    greeks: dict[str, float]
    greeks_se: dict[str, float]
    bucket: np.ndarray
    bucket_se: np.ndarray
    rank: int
    parallel_only: bool


@dataclass(frozen=True)
class _NoteRun:
    """A note on the daily grid and the engine inputs every bump shares."""

    product: StructuredProduct
    spec: NoteSpec
    market: SyntheticMarket
    T: float
    n_steps: int
    n_paths: int
    seed: int

    def blocks(
        self,
        params: tuple[str, np.ndarray],
        *,
        spot: float | None = None,
        rate: float | None = None,
        shorter_steps: int = 0,
    ) -> np.ndarray:
        """Antithetic block means of the note value, ``(SENS_SE_BLOCKS,)``, CRN."""
        m = self.market
        r = m.rate if rate is None else rate
        spec = (
            self.spec
            if rate is None
            else note_spec_from_product(self.product, self.n_steps, r)
        )
        T, n = self.T, self.n_steps
        if shorter_steps > 0:
            k = int(shorter_steps)
            dt = T / n
            spec = dataclasses.replace(
                spec,
                obs_steps=spec.obs_steps - k,
                obs_df=spec.obs_df * math.exp(r * k * dt),
                first_call_step=max(0, spec.first_call_step - k),
            )
            T, n = T - k * dt, n - k
        pv = price_note(
            spec,
            params,
            m.spot if spot is None else spot,
            r,
            m.dividend_yield,
            T,
            n,
            self.n_paths,
            self.seed,
            antithetic=True,
            fixing=m.spot,
        ).pv
        # Antithetic pairs sit adjacent at (2*i, 2*i + 1) and n_paths is a
        # multiple of 2 * SENS_SE_BLOCKS, so each block holds complete pairs.
        return pv.reshape(SENS_SE_BLOCKS, -1).mean(axis=1)


def _theta_horizon_steps(spec: NoteSpec, n_steps: int) -> int:
    """Multi-day Theta FD step count, strictly before any observation/call jump."""
    max_k = int(spec.obs_steps[0]) - 1 if spec.obs_steps.size else n_steps - 1
    if spec.first_call_step > 0:
        max_k = min(max_k, int(spec.first_call_step) - 1)
    return max(1, min(KERNEL_THETA_STEPS, max_k, max(1, n_steps // 12)))


def kernel_greeks(
    ts: TermSheet,
    market: SyntheticMarket,
    model_name: str,
    n_paths: int = SENS_N_PATHS,
    seed: int = SENS_SEED,
) -> KernelGreeks:
    """Greeks of ``ts`` under one of ``KERNEL_MODELS`` (module docstring)."""
    if model_name not in KERNEL_MODELS:
        raise ValueError(f"{model_name!r} is not a kernel model")
    T = float(ts.maturity)
    n = max(1, round(PRICING_STEPS_PER_YEAR * T))
    product = ts.build_note()
    block_unit = 2 * SENS_SE_BLOCKS
    usable = n_paths - n_paths % block_unit
    if usable < block_unit:
        raise ValueError(f"n_paths must be >= {block_unit}, got {n_paths}")
    spec = note_spec_from_product(product, n, market.rate)
    run = _NoteRun(
        product,
        spec,
        market,
        T,
        n,
        usable,
        seed,
    )
    model = calibrated_model(model_name, market, T=T)
    name, theta = kernel_model(model)
    s, r = market.spot, market.rate
    h_s = SENS_SPOT_BUMP_REL * s
    base = run.blocks((name, theta))
    up = run.blocks((name, theta), spot=s + h_s)
    dn = run.blocks((name, theta), spot=s - h_s)
    g_spot = (up - dn) / (2.0 * h_s)

    h_g = KERNEL_GAMMA_BUMP_REL * s
    if spec.ki_every_step and ts.kind != "capital_protected" and ts.ki_barrier < 1.0:
        margin = 0.5 * (1.0 - float(ts.ki_barrier)) * s
        if margin > 0.0:
            h_g = min(h_g, max(margin, h_s))
    if abs(h_g - h_s) <= 1e-12 * s:
        up_g, dn_g = up, dn
    else:
        up_g = run.blocks((name, theta), spot=s + h_g)
        dn_g = run.blocks((name, theta), spot=s - h_g)
    gamma = (up_g - 2.0 * base + dn_g) / (h_g * h_g)

    h_r = KERNEL_RATE_BUMP
    g_rate = (
        run.blocks((name, theta), rate=r + h_r)
        - run.blocks((name, theta), rate=r - h_r)
    ) / (2.0 * h_r)
    k_theta = _theta_horizon_steps(spec, n)
    dt_theta = k_theta * (T / n)
    theta_t = (run.blocks((name, theta), shorter_steps=k_theta) - base) / dt_theta

    if model_name not in JACOBIAN_MODELS:
        hv = KERNEL_VOL_BUMP
        assert isinstance(model, NGARCHRiskNeutralModel)
        m_up = cast(NGARCHRiskNeutralModel, vol_shifted(model, hv, ref_maturity=T))
        m_dn = cast(NGARCHRiskNeutralModel, vol_shifted(model, -hv, ref_maturity=T))
        d_iv = _ngarch_parallel_iv_shift(market, model, hv, maturity=T, ref_maturity=T)
        vega = (run.blocks(kernel_model(m_up)) - run.blocks(kernel_model(m_dn))) / d_iv
        blocks = {
            "delta": g_spot,
            "gamma": gamma,
            "vega": vega,
            "rho": g_rate,
            "theta": theta_t,
        }
        return KernelGreeks(
            greeks={k: float(x.mean()) for k, x in blocks.items()},
            greeks_se={k: float(block_se(x)) for k, x in blocks.items()},
            bucket=np.array([float(vega.mean())]),
            bucket_se=np.array([float(block_se(vega))]),
            rank=1,
            parallel_only=True,
        )

    jac = calibration_jacobian(model_name, market)
    # One bump per mode, sized to move the model IVs by KERNEL_MODE_IV_RMS (RMS),
    # halved per mode whenever the step leaves the model's domain or stability cap.
    eps = KERNEL_MODE_IV_RMS * math.sqrt(jac.modes.shape[1])
    slope = np.empty((SENS_SE_BLOCKS, jac.directions.shape[0]))
    for j, direction in enumerate(jac.directions):
        step_j = _safe_mode_step(name, jac.theta_star, direction, eps)
        th_up = _clamp_zero_boundary(
            name, jac.theta_star, jac.theta_star + step_j * direction
        )
        th_dn = _clamp_zero_boundary(
            name, jac.theta_star, jac.theta_star - step_j * direction
        )
        up = run.blocks((name, th_up))
        dn = run.blocks((name, th_dn))
        slope[:, j] = (up - dn) / (2.0 * step_j)
    bucket = slope @ jac.modes  # (B, n_quotes), dV/d market_ivs per block
    blocks = {
        "delta": g_spot + slope @ jac.mode_spot,
        "gamma": gamma,
        "vega": bucket.sum(axis=1),
        "rho": g_rate + slope @ jac.mode_rate,
        "theta": theta_t,
    }
    return KernelGreeks(
        greeks={k: float(x.mean()) for k, x in blocks.items()},
        greeks_se={k: float(block_se(x)) for k, x in blocks.items()},
        bucket=bucket.mean(axis=0).reshape(market.ivs.shape),
        bucket_se=block_se(bucket).reshape(market.ivs.shape),
        rank=int(jac.modes.shape[0]),
        parallel_only=False,
    )

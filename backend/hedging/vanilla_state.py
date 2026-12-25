"""
Vanilla values from the state of each path
==========================================

Vectorised repricing of a European vanilla at an intermediate date, one value
per path, from the state ``(S, var, tau)`` of that path: spot, annualised
variance and remaining life. The backtest uses it to unwind the hedge book when
the note is called before its maturity.

``vanilla_values(model, S, var, tau, K, is_call, r, q)`` returns the price, the
delta ``dV/dS`` and the vega ``dV/d sqrt(var)`` of each path:

* GBM: Black-Scholes at the model volatility.
* Merton: the Merton (1976) series of Black-Scholes prices, at the model
  diffusion volatility.
* Heston, Bates, Heston-Nandi: the COS method of Fang and Oosterlee (2008).
  The three log-return characteristic functions are affine in the variance,
  ``ln E[exp(iu ln(S_T/S_t))] = C(u, tau) + D(u, tau) state``, so ``C`` and
  ``D`` are computed once per ``tau`` and each path only exponentiates. The
  state is ``var`` for Heston and Bates, the next-period conditional variance
  ``h = var / steps_per_year`` for Heston-Nandi (``var`` is annualised).
* NGARCH-Q has no characteristic function: ``vanilla_values`` raises, and
  ``conditional_value_regression`` estimates the value from simulated payoffs.

Conventions
-----------
* GBM and Merton have a constant diffusion volatility: their ``var`` argument is
  ignored and the vega is the derivative in the model volatility.
* COS prices the put and gets the call by put-call parity (Fang and Oosterlee
  2008, section 5: the call payoff grows like ``exp(y)`` and amplifies the
  truncation error). The truncation window is centred, for each path, on the
  mean of ``ln(S_T/K)`` and spans ``REPRICE_COS_L`` standard deviations each
  side. The two cumulants come from the characteristic function itself (central
  difference at ``u = REPRICE_CUMULANT_DU``). Window widths are rounded up to
  powers of ``REPRICE_COS_WIDTH_RATIO``, so the paths of one width class share
  their frequencies.
* Delta and vega differentiate the COS series analytically, the window held
  fixed: ``i u`` and ``D(u)`` factors under the sum, no finite difference.
* An expired option (``tau <= 0``) is worth its intrinsic value, with zero vega.
* ``var`` is the kernels' ``var_stop``: ``sigma^2`` under GBM and Merton, the
  raw full-truncation ``v`` under Heston and Bates (it can be slightly
  negative, and is floored at 0), and ``252 h`` under the GARCH models, ``h``
  the variance of the next daily return.

Author: Thomas Vaudescal
Created: 2026
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from itertools import product

import numpy as np
from scipy.special import ndtr
from scipy.stats import poisson

from backend.core.interfaces import Model
from backend.models.bates import BatesModel
from backend.models.gbm import GBMModel
from backend.models.heston import HestonModel
from backend.models.heston_nandi import HestonNandiGARCHModel
from backend.models.merton import MertonModel
from backend.models.ngarch_q import NGARCHRiskNeutralModel
from backend.rust_accel import f64 as _f64
from backend.rust_accel import kernels as _rust_kernels
from backend.utils.constants.replication import (
    REPRICE_COS_CHUNK,
    REPRICE_COS_L,
    REPRICE_COS_N,
    REPRICE_COS_WIDTH_RATIO,
    REPRICE_CUMULANT_DU,
    REPRICE_MERTON_TAIL,
)

__all__ = ["VanillaValues", "conditional_value_regression", "vanilla_values"]

_C2_FLOOR = 1e-12
_STD_FLOOR = 1e-12

_AffineModel = HestonModel | BatesModel | HestonNandiGARCHModel


@dataclass(frozen=True)
class VanillaValues:
    """Price, delta ``dV/dS`` and vega ``dV/d sqrt(var)``, one entry per path."""

    price: np.ndarray
    delta: np.ndarray
    vega: np.ndarray


# --- Black-Scholes and Merton --------------------------------------------------------


def _bs(
    S: np.ndarray,
    K: float,
    tau: float,
    r: float,
    q: float,
    sigma: float,
    is_call: bool,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    sq = sigma * math.sqrt(tau)
    d1 = (np.log(S / K) + (r - q + 0.5 * sigma * sigma) * tau) / sq
    d2 = d1 - sq
    df_q, df_r = math.exp(-q * tau), math.exp(-r * tau)
    if is_call:
        price = S * df_q * ndtr(d1) - K * df_r * ndtr(d2)
        delta = df_q * ndtr(d1)
    else:
        price = K * df_r * ndtr(-d2) - S * df_q * ndtr(-d1)
        delta = -df_q * ndtr(-d1)
    vega = S * df_q * np.exp(-0.5 * d1 * d1) / math.sqrt(2.0 * math.pi) * math.sqrt(tau)
    return price, delta, vega


def _merton(
    model: MertonModel,
    S: np.ndarray,
    K: float,
    tau: float,
    r: float,
    q: float,
    is_call: bool,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Merton (1976) series: Poisson mixture of Black-Scholes prices."""
    k = math.exp(model.alpha_j + 0.5 * model.sigma_j**2) - 1.0
    lam_t = model.lam * (1.0 + k) * tau
    n_max = int(poisson.isf(REPRICE_MERTON_TAIL, lam_t)) + 1 if lam_t > 0.0 else 0
    price, delta, vega = (np.zeros_like(S) for _ in range(3))
    for n in range(n_max + 1):
        w = (
            math.exp(-lam_t + n * math.log(lam_t) - math.lgamma(n + 1))
            if lam_t > 0
            else 1.0
        )
        sig_n = math.sqrt(model.sigma**2 + n * model.sigma_j**2 / tau)
        r_n = r - model.lam * k + n * math.log1p(k) / tau
        p, d, v = _bs(S, K, tau, r_n, q, sig_n, is_call)
        price += w * p
        delta += w * d
        vega += w * v * model.sigma / sig_n
    return price, delta, vega


# --- affine characteristic functions -------------------------------------------------


def _heston_cd(
    u: np.ndarray, tau: float, kappa: float, theta: float, alpha: float, rho: float
) -> tuple[np.ndarray, np.ndarray]:
    """Heston ``(C, D)`` without drift (Gatheral form, as ``_heston_core``)."""
    iu = 1j * u
    d = np.sqrt((rho * alpha * iu - kappa) ** 2 + alpha**2 * (iu + u * u))
    num = kappa - rho * alpha * iu - d
    g = num / (kappa - rho * alpha * iu + d)
    e = np.exp(-d * tau)
    c = kappa * theta / alpha**2 * (num * tau - 2.0 * np.log((1.0 - g * e) / (1.0 - g)))
    dd = num / alpha**2 * (1.0 - e) / (1.0 - g * e)
    return c, dd


def _hn_cd(
    u: np.ndarray, tau: float, model: HestonNandiGARCHModel, r: float
) -> tuple[np.ndarray, np.ndarray]:
    """Heston-Nandi ``(A, B)`` recursion of ``heston_nandi_cf``, rate included."""
    n_steps = max(1, round(tau * model.steps_per_year))
    r_step = r / model.steps_per_year
    phi = 1j * u
    a = np.zeros_like(phi)
    b = np.zeros_like(phi)
    al, be, ga, om = model.alpha, model.beta, model.gamma, model.omega
    for _ in range(n_steps):
        denom = 1.0 - 2.0 * al * b
        b_new = (
            phi * (ga - 0.5) - 0.5 * ga * ga + be * b + 0.5 * (phi - ga) ** 2 / denom
        )
        a = a + phi * r_step + om * b - 0.5 * np.log(denom)
        b = b_new
    return a, b


def _affine_coeffs(
    model: _AffineModel, u: np.ndarray, tau: float, r: float, q: float
) -> tuple[np.ndarray, np.ndarray]:
    """``(C, D)`` with ``ln E[exp(iu ln(S_T/S_t))] = C + D state``."""
    u = np.asarray(u, dtype=np.complex128)
    if isinstance(model, HestonNandiGARCHModel):
        a, b = _hn_cd(u, tau, model, r)
        return a - 1j * u * q * tau, b
    c, d = _heston_cd(u, tau, model.kappa, model.theta, model.alpha, model.rho)
    drift = r - q
    if isinstance(model, BatesModel):
        k = math.exp(model.alpha_j + 0.5 * model.sigma_j**2) - 1.0
        drift -= model.lam * k
        c = c + model.lam * tau * (
            np.exp(1j * u * model.alpha_j - 0.5 * u * u * model.sigma_j**2) - 1.0
        )
    return c + 1j * u * drift * tau, d


def _state_scale(model: _AffineModel) -> float:
    """``state = scale * var``: per-period variance for Heston-Nandi."""
    if isinstance(model, HestonNandiGARCHModel):
        return 1.0 / model.steps_per_year
    return 1.0


# --- COS -----------------------------------------------------------------------------


def _chi_psi(
    k: np.ndarray, a: np.ndarray, w: float, c: np.ndarray, d: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """COS payoff integrals of ``exp(y)`` and ``1`` over ``[c, d]``, window ``[a, a+w]``."""
    kw = k[None, :] * math.pi / w
    arg_d = kw * (d - a)[:, None]
    arg_c = kw * (c - a)[:, None]
    chi = (
        np.exp(d)[:, None] * (np.cos(arg_d) + kw * np.sin(arg_d))
        - np.exp(c)[:, None] * (np.cos(arg_c) + kw * np.sin(arg_c))
    ) / (1.0 + kw * kw)
    safe = np.where(k == 0, 1.0, k * math.pi)
    psi = (np.sin(arg_d) - np.sin(arg_c)) * w / safe[None, :]
    psi[:, 0] = d - c
    return chi, psi


def _cos_put_block(
    cd: tuple[np.ndarray, np.ndarray],
    u: np.ndarray,
    w: float,
    state: np.ndarray,
    x: np.ndarray,
    c1: np.ndarray,
    K: float,
    disc: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Put price, ``dP/dx`` and ``dP/dstate`` of paths sharing one window width."""
    c, d = cd
    k = np.arange(u.size, dtype=np.float64)
    a = x + c1 - 0.5 * w
    lo, hi = a, np.minimum(0.0, a + w)
    chi, psi = _chi_psi(k, a, w, lo, np.maximum(hi, lo))
    v = 2.0 / w * (psi - chi)
    v[:, 0] *= 0.5
    terms = np.exp(
        c[None, :] + d[None, :] * state[:, None] + 1j * u[None, :] * (x - a)[:, None]
    )
    scale = disc * K
    price = scale * np.sum(np.real(terms) * v, axis=1)
    d_x = scale * np.sum(np.real(1j * u[None, :] * terms) * v, axis=1)
    d_state = scale * np.sum(np.real(d[None, :] * terms) * v, axis=1)
    return price, d_x, d_state


def _cos_put(
    model: _AffineModel,
    S: np.ndarray,
    state: np.ndarray,
    tau: float,
    K: float,
    r: float,
    q: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """COS put price, delta and ``dP/dstate`` at one ``tau``, per path."""
    du = REPRICE_CUMULANT_DU
    c_du, d_du = _affine_coeffs(model, np.array([du]), tau, r, q)
    f = c_du[0] + d_du[0] * state
    c1 = np.imag(f) / du
    c2 = np.maximum(-2.0 * np.real(f) / (du * du), _C2_FLOOR)
    width = 2.0 * REPRICE_COS_L * np.sqrt(c2)
    log_ratio = math.log(REPRICE_COS_WIDTH_RATIO)
    cls = np.ceil(np.log(width) / log_ratio).astype(np.int64)
    x = np.log(S / K)
    disc = math.exp(-r * tau)
    price, d_x, d_state = (np.empty_like(S) for _ in range(3))
    for c_id in np.unique(cls):
        w = math.exp(int(c_id) * log_ratio)
        u = np.arange(REPRICE_COS_N, dtype=np.float64) * math.pi / w
        cd = _affine_coeffs(model, u, tau, r, q)
        idx = np.flatnonzero(cls == c_id)
        for start in range(0, idx.size, REPRICE_COS_CHUNK):
            sl = idx[start : start + REPRICE_COS_CHUNK]
            price[sl], d_x[sl], d_state[sl] = _cos_put_block(
                cd, u, w, state[sl], x[sl], c1[sl], K, disc
            )
    return price, d_x / S, d_state


def _cos_model_spec(model: _AffineModel) -> tuple[int, np.ndarray, int]:
    if isinstance(model, HestonModel):
        return (
            0,
            _f64([model.v0, model.kappa, model.theta, model.alpha, model.rho]),
            252,
        )
    if isinstance(model, BatesModel):
        return (
            1,
            _f64(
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
            ),
            252,
        )
    return (
        2,
        _f64([model.omega, model.alpha, model.beta, model.gamma, model.h0]),
        int(model.steps_per_year),
    )


def _cos_values(
    model: _AffineModel,
    S: np.ndarray,
    var: np.ndarray,
    tau: float,
    K: float,
    is_call: bool,
    r: float,
    q: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    scale = _state_scale(model)
    put, delta, d_state = _cos_put(model, S, scale * var, tau, K, r, q)
    # Enforce strict no-arbitrage bounds before put-call parity so deep OTM
    # truncation noise cannot yield negative call/put prices while parity holds.
    df_q = math.exp(-q * tau)
    df_r = math.exp(-r * tau)
    disc_s = S * df_q
    disc_k = K * df_r
    put = np.clip(put, np.maximum(disc_k - disc_s, 0.0), disc_k)
    # dV/d sqrt(var) = dV/dstate * dstate/dvar * 2 sqrt(var)
    vega = d_state * scale * 2.0 * np.sqrt(var)
    if not is_call:
        return put, delta, vega
    call = np.clip(put + disc_s - disc_k, np.maximum(disc_s - disc_k, 0.0), disc_s)
    return call, delta + df_q, vega


# --- public API ----------------------------------------------------------------------


def vanilla_values(
    model: Model,
    S: np.ndarray,
    var: np.ndarray,
    tau: np.ndarray | float,
    K: float,
    is_call: bool,
    r: float,
    q: float = 0.0,
) -> VanillaValues:
    """Price, delta and vega of one vanilla on every path (module docstring).

    Parameters
    ----------
    model : Model
        ``GBMModel``, ``MertonModel``, ``HestonModel``, ``BatesModel`` or
        ``HestonNandiGARCHModel``.
    S, var : np.ndarray
        Spot and annualised variance of each path, shape ``(n_paths,)``. ``var``
        is ignored under GBM and Merton.
    tau : np.ndarray or float
        Remaining life in years, scalar or one per path. Paths are grouped by
        their exact ``tau``.
    K : float
        Strike.
    is_call : bool
        Call (True) or put (False).
    r, q : float
        Rate and dividend yield, continuously compounded.

    Raises
    ------
    NotImplementedError
        Under NGARCH-Q: use ``conditional_value_regression``.
    TypeError
        For any other model.
    ValueError
        If a spot is not positive. A negative variance is floored at 0.
    """
    if isinstance(model, NGARCHRiskNeutralModel):
        raise NotImplementedError(
            "NGARCH-Q has no characteristic function: estimate the value with "
            "conditional_value_regression on simulated payoffs"
        )
    if not isinstance(
        model, GBMModel | MertonModel | HestonModel | BatesModel | HestonNandiGARCHModel
    ):
        raise TypeError(f"Unsupported model: {type(model).__name__}")
    S = np.atleast_1d(np.asarray(S, dtype=np.float64))
    # The full-truncation Heston/Bates scheme can stop on a slightly negative v.
    var = np.maximum(np.broadcast_to(np.asarray(var, dtype=np.float64), S.shape), 0.0)
    taus = np.broadcast_to(np.asarray(tau, dtype=np.float64), S.shape)
    if np.any(S <= 0.0):
        raise ValueError("spots must be positive")

    price, delta, vega = np.zeros_like(S), np.zeros_like(S), np.zeros_like(S)
    expired = taus <= 0.0
    if expired.any():
        s = S[expired]
        price[expired] = np.maximum(s - K, 0.0) if is_call else np.maximum(K - s, 0.0)
        delta[expired] = (s > K).astype(float) if is_call else -(s < K).astype(float)
    active = ~expired
    if isinstance(model, _AffineModel) and active.any():
        rs = _rust_kernels()
        if rs is not None:
            kind, params, spy = _cos_model_spec(model)
            p_act, d_act, v_act = rs.cos_vanilla_state_values(
                kind,
                params,
                _f64(S[active]),
                _f64(var[active]),
                _f64(taus[active]),
                float(K),
                bool(is_call),
                float(r),
                float(q),
                REPRICE_COS_N,
                spy,
            )
            disc_s = S[active] * np.exp(-q * taus[active])
            disc_k = K * np.exp(-r * taus[active])
            if is_call:
                p_act = np.clip(p_act, np.maximum(disc_s - disc_k, 0.0), disc_s)
            else:
                p_act = np.clip(p_act, np.maximum(disc_k - disc_s, 0.0), disc_k)
            price[active] = p_act
            delta[active] = d_act
            vega[active] = v_act
            return VanillaValues(price=price, delta=delta, vega=vega)
    for t in np.unique(taus[active]):
        sl = taus == t
        t = float(t)
        if isinstance(model, GBMModel):
            out = _bs(S[sl], K, t, r, q, model.sigma, is_call)
        elif isinstance(model, MertonModel):
            out = _merton(model, S[sl], K, t, r, q, is_call)
        else:
            out = _cos_values(model, S[sl], var[sl], t, K, is_call, r, q)
        price[sl], delta[sl], vega[sl] = out
    return VanillaValues(price=price, delta=delta, vega=vega)


def _monomials(degree: int, n_vars: int) -> list[tuple[int, ...]]:
    return [p for p in product(range(degree + 1), repeat=n_vars) if sum(p) <= degree]


def conditional_value_regression(
    states: np.ndarray, payoffs: np.ndarray, degree: int = 3
) -> VanillaValues:
    """Cross-sectional regression estimate of a conditional value (Longstaff-Schwartz).

    Regresses the discounted payoffs on polynomials of total degree ``degree``
    in ``(ln S, var)`` (both standardised), across the paths, and returns the
    fitted value with its derivatives: ``delta = df/dS`` and
    ``vega = df/dvar * 2 sqrt(var)``, the convention of ``vanilla_values``.

    This is an approximation, not a pricer: the fit projects the conditional
    expectation on a finite basis, so it is biased where the value function is
    not polynomial (around the strike, near expiry) and in the tails of the
    states, where few paths constrain it. Its derivatives are noisier than its
    level. A variance with no dispersion across paths (GBM) is dropped from the
    basis.

    Parameters
    ----------
    states : np.ndarray
        Shape ``(n_paths, 2)``: column 0 the spot, column 1 the annualised
        variance, at the valuation date.
    payoffs : np.ndarray
        Shape ``(n_paths,)``: payoff of each path discounted to the valuation
        date.
    degree : int
        Total degree of the polynomial basis.

    Returns
    -------
    VanillaValues
        Fitted value, delta and vega of each path.
    """
    states = np.asarray(states, dtype=np.float64)
    y = np.asarray(payoffs, dtype=np.float64)
    if states.ndim != 2 or states.shape[1] != 2 or states.shape[0] != y.size:
        raise ValueError("states must have shape (n_paths, 2) matching payoffs")
    if degree < 0:
        raise ValueError(f"degree must be non-negative, got {degree}")
    S, var = states[:, 0], np.maximum(states[:, 1], 0.0)
    if np.any(S <= 0.0):
        raise ValueError("spots must be positive")
    cols = [np.log(S), var]
    means = [float(c.mean()) for c in cols]
    stds = [float(c.std()) for c in cols]
    keep = [i for i in range(2) if stds[i] > _STD_FLOOR * max(1.0, abs(means[i]))]
    z = [(cols[i] - means[i]) / stds[i] for i in keep]
    powers = _monomials(degree, len(keep))

    def basis(p: tuple[int, ...]) -> np.ndarray:
        out = np.ones_like(y)
        for zi, e in zip(z, p):
            out = out * zi**e
        return out

    design = np.column_stack([basis(p) for p in powers])
    beta, *_ = np.linalg.lstsq(design, y, rcond=None)
    fitted = design @ beta

    def derivative(j: int) -> np.ndarray:
        out = np.zeros_like(y)
        for b, p in zip(beta, powers):
            if p[j] == 0:
                continue
            lowered = tuple(e - 1 if i == j else e for i, e in enumerate(p))
            out += b * p[j] * basis(lowered)
        return out / stds[keep[j]]

    delta = np.zeros_like(y)
    vega = np.zeros_like(y)
    for j, i in enumerate(keep):
        if i == 0:
            delta = derivative(j) / S
        else:
            vega = derivative(j) * 2.0 * np.sqrt(var)
    return VanillaValues(price=fitted, delta=delta, vega=vega)

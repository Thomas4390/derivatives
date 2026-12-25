"""
Hedge diagnostics service for the « Couvrir » tab
=================================================

Pure service (no Streamlit) powering Charts 2 and 3 of Tab 4 across all three
hedge modes, all three products and all six calibrated models:

1. ``hedge_greeks_diagnostic``: one batch ``spot_vol_value_grid`` pass (2 dates
   ``[0, theta_step]`` strictly before the first observation date, 3 parallel
   vol shifts ``[-1, 0, +1]`` vol pts, spot grid + 2-point halo) paired with
   exact hedge-book valuation (quoted IVs under GBM, ``vanilla_price_grid``
   under Heston/Bates/Heston-Nandi/Merton, homogeneous CRN
   ``ngarch_vanilla_prices`` under NGARCH-Q) to produce spot profiles and four
   additive desk-sign P&L impacts at ``S0``.
2. ``hedge_architecture``: per-leg vega weights, shares and costs, the shield
   survival staircase over ``t in [0, T]``, and the optional 2D note vega grid.

Author: Thomas Vaudescal
Created: 2026
"""

from __future__ import annotations

import dataclasses
import math
from collections.abc import Sequence
from typing import Final

import numpy as np

from backend.accel import spot_vol_value_grid
from backend.accel.note_spec import note_spec_from_product
from backend.core.interfaces import Model
from backend.hedging import (
    VOL_FLOOR,
    HedgeInstrument,
    HedgePortfolio,
    kernel_model,
    ngarch_vanilla_prices,
    quoted_iv_or,
    vanilla_price_grid,
    vanilla_prices,
    vol_shifted,
)
from backend.market.synthetic import SyntheticMarket
from backend.models.gbm import GBMModel
from backend.models.ngarch_q import NGARCHRiskNeutralModel
from backend.utils.constants.replication import (
    HEDGE_QTY_ZERO_TOL,
    PRICING_STEPS_PER_YEAR,
    STRESS_SEED,
    SURFACE_N_PATHS,
    SURFACE_STEPS_PER_YEAR,
    SYNTH_IV_PRICE_TOL,
)
from backend.utils.logging import get_logger
from backend.utils.math import implied_volatility
from backend.utils.math.black_scholes import bs_price_batch
from streamlit_app.replication.services import backtest
from streamlit_app.replication.services.models import calibrated_model
from streamlit_app.replication.services.pricing import MODEL_NAMES
from streamlit_app.replication.services.sensitivities import Sensitivities
from streamlit_app.replication.services.termsheet import TermSheet

logger = get_logger(__name__)

__all__ = [
    "HEDGE_GREEKS_GAMMA_SHOCK_PCT",
    "HEDGE_GREEKS_SPOT_SHOCK_PCT",
    "HEDGE_GREEKS_THETA_YEARS",
    "HEDGE_GREEKS_VOL_SHOCK_PTS",
    "GreekImpact",
    "HedgeArchitecture",
    "HedgeGreeksDiagnostic",
    "HedgeLegDetail",
    "SurvivalPoint",
    "hedge_architecture",
    "hedge_greeks_diagnostic",
]

HEDGE_GREEKS_SPOT_SHOCK_PCT: Final[float] = 5.0
HEDGE_GREEKS_GAMMA_SHOCK_PCT: Final[float] = 10.0
HEDGE_GREEKS_VOL_SHOCK_PTS: Final[float] = 5.0
HEDGE_GREEKS_THETA_YEARS: Final[float] = 1.0 / 12.0

_DAILY_FAMILIES: Final[frozenset[str]] = frozenset({"heston_nandi", "ngarch_q"})
_VOL_BUMP_PTS: Final[float] = 1.0
_DEFAULT_SPOT_STEP_PCT: Final[float] = 2.5
_MIN_SPOT_PCT: Final[float] = 1.0
_MIN_OPTION_TAU: Final[float] = 1e-6
_MATURITY_TOL: Final[float] = 1e-12
_NNBSP: Final[str] = "\u202f"


@dataclasses.dataclass(frozen=True)
class GreekImpact:
    """Standardized P&L-equivalent impact at ``S0`` (% of notional, desk sign)."""

    key: str
    label: str
    shock_desc: str
    note_desk: float
    hedge_desk: float
    net: float


@dataclasses.dataclass(frozen=True)
class HedgeGreeksDiagnostic:
    """Four-Greek balance at ``S0`` and spot profiles of note vs. hedge book."""

    spots_pct: np.ndarray
    note_values: np.ndarray
    hedge_values: np.ndarray
    note_delta: np.ndarray
    hedge_delta: np.ndarray
    note_gamma: np.ndarray
    hedge_gamma: np.ndarray
    note_vega: np.ndarray
    hedge_vega: np.ndarray
    option_strikes_pct: np.ndarray
    impacts: tuple[GreekImpact, ...]
    note_theta: float
    hedge_theta: float
    dt_theta: float
    model: str
    n_paths: int

    def impact(self, key: str) -> GreekImpact:
        """Look up one of ``('delta', 'gamma', 'vega', 'theta')``."""
        for item in self.impacts:
            if item.key == key:
                return item
        raise KeyError(f"Unknown Greek impact key {key!r}")


@dataclasses.dataclass(frozen=True)
class HedgeLegDetail:
    """One active option leg of the hedge book."""

    is_call: bool
    strike_pct: float
    maturity: float
    quantity: float
    cost: float
    vega_weight: float
    vega_share_pct: float


@dataclasses.dataclass(frozen=True)
class SurvivalPoint:
    """One knot of the shield survival staircase over ``[0, T]``."""

    time: float
    vega_alive_pct: float
    options_alive: int


@dataclasses.dataclass(frozen=True)
class HedgeArchitecture:
    """Book K x T architecture, shield survival calendar and optional 2D backdrop."""

    legs: tuple[HedgeLegDetail, ...]
    survival: tuple[SurvivalPoint, ...]
    times: np.ndarray
    vega_alive_pct: np.ndarray
    options_alive: np.ndarray
    obs_times: np.ndarray
    first_call_time: float
    maturity: float
    total_cost_pct: float
    underlying_qty: float
    model: str
    strikes_pct: np.ndarray | None = None
    maturities: np.ndarray | None = None
    note_vega_2d: np.ndarray | None = None


def _active_legs(hp: HedgePortfolio) -> tuple[tuple[HedgeInstrument, ...], np.ndarray]:
    pairs = [(i, float(q)) for i, q in zip(hp.instruments, hp.quantities, strict=True) if abs(float(q)) > HEDGE_QTY_ZERO_TOL]
    if not pairs:
        return (), np.zeros(0, dtype=np.float64)
    insts, qs = zip(*pairs, strict=True)
    return tuple(insts), np.asarray(qs, dtype=np.float64)


def _default_spots_pct(ts: TermSheet, active_strikes: Sequence[float]) -> np.ndarray:
    upper = 130.0
    if ts.kind == "capital_protected" and ts.cap is not None:
        upper = max(upper, 100.0 * float(ts.cap) + 10.0)
    if active_strikes:
        upper = max(upper, max(active_strikes))
    upper = float(np.ceil(upper / 10.0) * 10.0)
    return np.linspace(50.0, upper, max(33, round((upper - 50.0) / _DEFAULT_SPOT_STEP_PCT) + 1), dtype=float)


def _theta_step(obs_steps: np.ndarray, n_steps: int, spy: int) -> int:
    if n_steps <= 1:
        return 0
    target = max(1, round(spy / 48.0))
    step = max(1, min(target, int(obs_steps[0]) - 1)) if (obs_steps.size > 0 and int(obs_steps[0]) > 1) else 1
    return min(step, n_steps - 1)


def _same_side(s: np.ndarray, a: int, b: int, ki_pct: float | None) -> bool:
    if ki_pct is None:
        return True
    return bool((float(s[a]) > ki_pct + 1e-9) == (float(s[b]) > ki_pct + 1e-9))


def _d1(s: np.ndarray, v: np.ndarray, i: int, ki_pct: float | None = None) -> float:
    left_ok = i - 1 >= 0 and _same_side(s, i - 1, i, ki_pct) and float(s[i] - s[i - 1]) > 1e-12
    right_ok = i + 1 < s.size and _same_side(s, i + 1, i, ki_pct) and float(s[i + 1] - s[i]) > 1e-12
    if left_ok and right_ok:
        hl, hr = float(s[i] - s[i - 1]), float(s[i + 1] - s[i])
        if abs(hl - hr) <= 1e-10:
            return float((v[i + 1] - v[i - 1]) / (hl + hr))
        return float((hl / (hr * (hl + hr))) * v[i + 1] + ((hr - hl) / (hl * hr)) * v[i] - (hr / (hl * (hl + hr))) * v[i - 1])
    if left_ok:
        h1 = float(s[i] - s[i - 1])
        if i - 2 >= 0 and _same_side(s, i - 2, i, ki_pct):
            h2 = float(s[i] - s[i - 2])
            if h2 > h1 + 1e-12:
                return float(((h1 + h2) / (h1 * h2)) * v[i] - (h2 / (h1 * (h2 - h1))) * v[i - 1] + (h1 / (h2 * (h2 - h1))) * v[i - 2])
        return float((v[i] - v[i - 1]) / h1)
    if right_ok:
        h1 = float(s[i + 1] - s[i])
        if i + 2 < s.size and _same_side(s, i + 2, i, ki_pct):
            h2 = float(s[i + 2] - s[i])
            if h2 > h1 + 1e-12:
                return float((-(h1 + h2) / (h1 * h2)) * v[i] + (h2 / (h1 * (h2 - h1))) * v[i + 1] - (h1 / (h2 * (h2 - h1))) * v[i + 2])
        return float((v[i + 1] - v[i]) / h1)
    return 0.0


def _d2(s: np.ndarray, v: np.ndarray, i: int, ki_pct: float | None = None) -> float:
    candidates = (
        (i - 2, i, i + 2),
        (i - 1, i, i + 1),
        (i - 4, i - 2, i),
        (i, i + 2, i + 4),
        (i - 2, i - 1, i),
        (i, i + 1, i + 2),
    )
    for il, im, ir in candidates:
        if il < 0 or ir >= s.size:
            continue
        if not (_same_side(s, il, i, ki_pct) and _same_side(s, im, i, ki_pct) and _same_side(s, ir, i, ki_pct)):
            continue
        a, b = float(s[im] - s[il]), float(s[ir] - s[im])
        if a > 1e-12 and b > 1e-12:
            return float(2.0 * (a * v[ir] - (a + b) * v[im] + b * v[il]) / (a * b * (a + b)))
    return 0.0


def _profile_derivatives(
    s_eval: np.ndarray,
    v_eval: np.ndarray,
    n_disp: int,
    *,
    ki_pct: float | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    return (
        np.array([_d1(s_eval, v_eval, j + 2, ki_pct) for j in range(n_disp)], dtype=float),
        np.array([_d2(s_eval, v_eval, j + 2, ki_pct) for j in range(n_disp)], dtype=float),
    )


def _effective_vol_span_pts(
    market: SyntheticMarket,
    model: Model,
    m_dn: Model,
    m_up: Model,
    maturity: float,
) -> float:
    """Actual ATM implied-vol span (in vol pts) produced by ``m_dn`` and ``m_up``."""
    fallback = 2.0 * _VOL_BUMP_PTS
    if isinstance(model, GBMModel):
        return fallback
    t_ref = max(float(maturity), 1.0 / 12.0)
    s0, r, q = float(market.spot), float(market.rate), float(market.dividend_yield)
    atm_call = (HedgeInstrument(s0, t_ref, True, 0.0, 0.0),)
    try:
        p_up = float(vanilla_prices(atm_call, market, m_up)[0])
        p_dn = float(vanilla_prices(atm_call, market, m_dn)[0])
        iv_up = float(implied_volatility(p_up, s0, s0, t_ref, r, True, q, tol=SYNTH_IV_PRICE_TOL))
        iv_dn = float(implied_volatility(p_dn, s0, s0, t_ref, r, True, q, tol=SYNTH_IV_PRICE_TOL))
        span_pts = 100.0 * (iv_up - iv_dn)
        if math.isfinite(span_pts) and span_pts > 1e-4:
            return span_pts
    except (ValueError, RuntimeError):
        pass
    return fallback


def _intrinsic(spot: float, inst: HedgeInstrument) -> float:
    return max(spot - inst.strike, 0.0) if inst.is_call else max(inst.strike - spot, 0.0)


def _gbm_book_values(
    insts: Sequence[HedgeInstrument],
    qty: np.ndarray,
    market: SyntheticMarket,
    spots_abs: np.ndarray,
    dvol_dec: float,
    dt_elapsed: float,
    quoted_ivs: np.ndarray,
) -> np.ndarray:
    n_s, n_i = spots_abs.size, len(insts)
    if n_i == 0 or n_s == 0:
        return np.zeros(n_s, dtype=np.float64)
    prices = bs_price_batch(
        np.repeat(spots_abs, n_i),
        np.tile([i.strike for i in insts], n_s),
        np.tile(np.maximum([i.maturity - dt_elapsed for i in insts], 0.0), n_s),
        float(market.rate),
        np.tile(np.maximum(quoted_ivs + dvol_dec, VOL_FLOOR), n_s),
        np.tile([1.0 if i.is_call else 0.0 for i in insts], n_s),
        float(market.dividend_yield),
    ).reshape(n_s, n_i)
    return np.asarray(prices @ qty, dtype=np.float64)


def _split_alive_at(
    insts: Sequence[HedgeInstrument], qty: np.ndarray, spots_abs: np.ndarray, dt_elapsed: float
) -> tuple[list[int], list[HedgeInstrument], np.ndarray]:
    alive_idx: list[int] = []
    alive_insts: list[HedgeInstrument] = []
    total = np.zeros(spots_abs.size, dtype=np.float64)
    for k, inst in enumerate(insts):
        tau = float(inst.maturity) - dt_elapsed
        if tau <= _MIN_OPTION_TAU:
            total += qty[k] * np.array([_intrinsic(float(sp), inst) for sp in spots_abs])
        else:
            alive_idx.append(k)
            alive_insts.append(inst if dt_elapsed == 0.0 else dataclasses.replace(inst, maturity=tau))
    return alive_idx, alive_insts, total


def _ngarch_homogeneous(
    insts: Sequence[HedgeInstrument],
    qty: np.ndarray,
    market: SyntheticMarket,
    model: NGARCHRiskNeutralModel,
    spots_abs: np.ndarray,
    *,
    extra_s0: Sequence[HedgeInstrument] = (),
    n_paths: int,
    seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    s0, n_s, n_i = float(market.spot), spots_abs.size, len(insts)
    book = [dataclasses.replace(inst, strike=inst.strike * s0 / float(sp)) for sp in spots_abs for inst in insts]
    raw = ngarch_vanilla_prices(book + list(extra_s0), market, model, s0, n_paths=n_paths, seed=seed)
    grid = raw[: n_s * n_i].reshape(n_s, n_i) * (spots_abs / s0)[:, None]
    return np.asarray(grid @ qty, dtype=np.float64), raw[n_s * n_i :]


def _evaluate_hedge_book(
    insts: Sequence[HedgeInstrument],
    qty: np.ndarray,
    underlying_qty: float,
    market: SyntheticMarket,
    model: Model,
    vol_models: Sequence[Model],
    spots_abs: np.ndarray,
    s0_idx: int,
    dt_theta: float,
    *,
    n_paths: int,
    seed: int,
) -> tuple[np.ndarray, float]:
    """Evaluate hedge book on ``(3 vols, n_spots)`` at t = 0 and at ``(S0, dt_theta)``."""
    s0, u = float(market.spot), float(underlying_qty)
    u_leg, u_s0 = u * spots_abs, u * s0
    if not insts:
        return np.tile(u_leg[None, :], (3, 1)), u_s0

    t0 = np.empty((3, spots_abs.size), dtype=np.float64)
    if isinstance(model, GBMModel):
        ivs = np.array([quoted_iv_or(i, market, model.sigma) for i in insts], dtype=float)
        for vi, dv in enumerate((-_VOL_BUMP_PTS, 0.0, _VOL_BUMP_PTS)):
            t0[vi] = _gbm_book_values(insts, qty, market, spots_abs, dv / 100.0, 0.0, ivs) + u_leg
        opt_th = _gbm_book_values(
            insts, qty, market, np.array([s0]), 0.0, dt_theta, ivs
        )[0]
        return t0, float(opt_th) + u_s0

    if isinstance(model, NGARCHRiskNeutralModel):
        th_idx, th_insts, th_intr = _split_alive_at(
            insts, qty, np.array([s0], dtype=float), dt_theta
        )
        mid_opt, th_raw = _ngarch_homogeneous(
            insts, qty, market, vol_models[1], spots_abs,  # type: ignore[arg-type]
            extra_s0=th_insts, n_paths=n_paths, seed=seed,
        )
        t0[1] = mid_opt + u_leg
        opt_th = float(th_intr[0]) + (float(th_raw @ qty[th_idx]) if th_idx else 0.0)
        for vi in (0, 2):
            opt_v, _ = _ngarch_homogeneous(
                insts, qty, market, vol_models[vi], spots_abs,  # type: ignore[arg-type]
                n_paths=n_paths, seed=seed,
            )
            t0[vi] = opt_v + u_leg
        return t0, opt_th + u_s0

    for vi in range(3):
        t0[vi] = np.asarray(vanilla_price_grid(insts, market, vol_models[vi], spots_abs) @ qty) + u_leg
    if dt_theta <= 0.0:
        return t0, float(t0[1, s0_idx])
    th_idx, th_insts, th_intr = _split_alive_at(
        insts, qty, np.array([spots_abs[s0_idx]], dtype=float), dt_theta
    )
    opt_th = float(th_intr[0])
    if th_insts:
        grid_th = vanilla_price_grid(th_insts, market, vol_models[1], np.array([spots_abs[s0_idx]]))
        opt_th += float(grid_th[0] @ qty[th_idx])
    return t0, opt_th + u_s0


def _build_impacts(
    note_d0: float,
    hedge_d0: float,
    note_g0: float,
    hedge_g0: float,
    note_v0: float,
    hedge_v0: float,
    note_th0: float,
    hedge_th0: float,
) -> tuple[GreekImpact, ...]:
    d_s, g_s = HEDGE_GREEKS_SPOT_SHOCK_PCT, HEDGE_GREEKS_GAMMA_SHOCK_PCT
    v_s, dt_m = HEDGE_GREEKS_VOL_SHOCK_PTS, HEDGE_GREEKS_THETA_YEARS
    specs = (
        ("delta", f"Delta (+{d_s:g}{_NNBSP}% S)", f"Impact linéaire d’un saut spot de +{d_s:g}{_NNBSP}% (Δ × {d_s:g})", note_d0 * d_s, hedge_d0 * d_s),
        ("gamma", f"Gamma (±{g_s:g}{_NNBSP}% S)", f"Terme de convexité sur ±{g_s:g}{_NNBSP}% de spot (½ Γ × {g_s:g}²)", 0.5 * note_g0 * (g_s**2), 0.5 * hedge_g0 * (g_s**2)),
        ("vega", f"Vega (+{v_s:g} pts σ)", f"Choc parallèle de volatilité de +{v_s:g} pts (V × {v_s:g})", note_v0 * v_s, hedge_v0 * v_s),
        ("theta", "Theta (1 mois)", "Portage temporel pur sur 1 mois (∂V/∂t × 1/12)", note_th0 * dt_m, hedge_th0 * dt_m),
    )
    return tuple(
        GreekImpact(k, lbl, desc, -float(nv), float(hv), float(hv) - float(nv))
        for k, lbl, desc, nv, hv in specs
    )


def hedge_greeks_diagnostic(
    ts: TermSheet,
    market: SyntheticMarket,
    hp: HedgePortfolio,
    model_name: str,
    *,
    spots_pct: Sequence[float] | np.ndarray | None = None,
    n_paths: int = SURFACE_N_PATHS,
    seed: int = STRESS_SEED,
) -> HedgeGreeksDiagnostic:
    """Compute 4-Greek P&L balance at ``S0`` and spot profiles for note vs. hedge."""
    if model_name not in MODEL_NAMES:
        raise ValueError(
            f"Modèle inconnu «\u00a0{model_name}\u00a0» (valeurs admises\u202f: {', '.join(MODEL_NAMES)})."
        )

    s_fix = float(market.spot)
    active_insts, active_qty = _active_legs(hp)
    active_strikes = [100.0 * inst.strike / s_fix for inst in active_insts]
    strikes_pct = (
        np.unique(np.round(active_strikes, 6)) if active_strikes else np.zeros(0, dtype=float)
    )
    spots_disp = (
        _default_spots_pct(ts, active_strikes)
        if spots_pct is None
        else np.asarray(spots_pct, dtype=np.float64).ravel()
    )

    T = float(ts.maturity)
    model = calibrated_model(model_name, market, T=T)
    km_name, _ = kernel_model(model)
    cont_ki = (
        ts.kind != "capital_protected"
        and ts.barrier_monitoring == "continuous"
        and float(ts.ki_barrier) > 0.0
    )
    ki_pct: float | None = (100.0 * float(ts.ki_barrier)) if cont_ki else None
    spy = (
        PRICING_STEPS_PER_YEAR
        if (km_name in _DAILY_FAMILIES or cont_ki)
        else SURFACE_STEPS_PER_YEAR
    )
    n_steps = max(1, round(spy * T))
    dt = T / n_steps
    spec = note_spec_from_product(ts.build_note(), n_steps, market.rate)
    th_step = _theta_step(spec.obs_steps, n_steps, spy)
    dt_theta = float(th_step * dt)
    elapsed = np.array([0, th_step], dtype=np.int64) if th_step > 0 else np.array([0], dtype=np.int64)
    missed = np.zeros(elapsed.size, dtype=np.int64)

    # Profile spots + 2-point halo, plus dedicated 5-point S0 stencil (appended if absent).
    s0_stencil = np.array([95.0, 97.5, 100.0, 102.5, 105.0], dtype=np.float64)
    n_disp = spots_disp.size
    if n_disp > 0:
        order = np.argsort(spots_disp, kind="stable")
        spots_sorted = spots_disp[order]
        pos_diffs = np.diff(spots_sorted)
        pos_diffs = pos_diffs[pos_diffs > 1e-9]
        dx = float(np.median(pos_diffs)) if pos_diffs.size else _DEFAULT_SPOT_STEP_PCT
        prof_eval = np.maximum(
            np.concatenate([
                [spots_sorted[0] - 2.0 * dx, spots_sorted[0] - dx],
                spots_sorted,
                [spots_sorted[-1] + dx, spots_sorted[-1] + 2.0 * dx],
            ]),
            _MIN_SPOT_PCT,
        )
    else:
        order, prof_eval = np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.float64)

    eval_list = list(prof_eval)
    s0_indices: list[int] = []
    for sp in s0_stencil:
        hit = next((i for i, v in enumerate(eval_list) if abs(v - float(sp)) <= 1e-9), None)
        if hit is None:
            s0_indices.append(len(eval_list))
            eval_list.append(float(sp))
        else:
            s0_indices.append(hit)
    all_spots_abs = (np.asarray(eval_list, dtype=np.float64) / 100.0) * s_fix
    s0_c = s0_indices[2]

    vol_models = [
        vol_shifted(model, dv / 100.0, ref_maturity=T)
        for dv in (-_VOL_BUMP_PTS, 0.0, _VOL_BUMP_PTS)
    ]
    params_grid = np.ascontiguousarray(np.vstack([kernel_model(m)[1] for m in vol_models]), dtype=float)
    n_even = max(2, int(n_paths) - int(n_paths) % 2)
    raw_note = spot_vol_value_grid(
        spec, km_name, params_grid, all_spots_abs, elapsed, missed,
        float(market.rate), float(market.dividend_yield), T, n_steps, n_even, int(seed),
        antithetic=True, fixing=s_fix, ki_hit0=False,
    )

    scale = 100.0 / float(ts.notional)
    note_t0 = scale * raw_note[0]
    note_th_s0 = float(scale * raw_note[1, 1, s0_c]) if th_step > 0 else float(note_t0[1, s0_c])
    note_theta = (note_th_s0 - float(note_t0[1, s0_c])) / dt_theta if dt_theta > 0.0 else 0.0

    raw_h_t0, raw_h_th = _evaluate_hedge_book(
        active_insts, active_qty, float(hp.underlying_qty), market, model,
        vol_models, all_spots_abs, s0_c, dt_theta, n_paths=n_even, seed=int(seed),
    )
    hedge_t0, hedge_th_s0 = scale * raw_h_t0, scale * raw_h_th
    hedge_theta = (hedge_th_s0 - float(hedge_t0[1, s0_c])) / dt_theta if dt_theta > 0.0 else 0.0

    dv_span = _effective_vol_span_pts(market, model, vol_models[0], vol_models[2], T)
    n_s0, h_s0 = note_t0[1, s0_indices], hedge_t0[1, s0_indices]
    impacts = _build_impacts(
        _d1(s0_stencil, n_s0, 2, ki_pct),
        _d1(s0_stencil, h_s0, 2),
        _d2(s0_stencil, n_s0, 2, ki_pct),
        _d2(s0_stencil, h_s0, 2),
        float((note_t0[2, s0_c] - note_t0[0, s0_c]) / dv_span),
        float((hedge_t0[2, s0_c] - hedge_t0[0, s0_c]) / dv_span),
        note_theta,
        hedge_theta,
    )

    if n_disp > 0:
        note_mid, hedge_mid = note_t0[1, : prof_eval.size], hedge_t0[1, : prof_eval.size]
        nd_s, ng_s = _profile_derivatives(prof_eval, note_mid, n_disp, ki_pct=ki_pct)
        hd_s, hg_s = _profile_derivatives(prof_eval, hedge_mid, n_disp)
        inv = np.empty(n_disp, dtype=np.int64)
        inv[order] = np.arange(n_disp)
        sl = slice(2, 2 + n_disp)
        note_values = (note_mid[sl] - float(note_t0[1, s0_c]))[inv]
        hedge_values = (hedge_mid[sl] - float(hedge_t0[1, s0_c]))[inv]
        note_delta, hedge_delta, note_gamma, hedge_gamma = nd_s[inv], hd_s[inv], ng_s[inv], hg_s[inv]
        note_vega = ((note_t0[2, sl] - note_t0[0, sl]) / dv_span)[inv]
        hedge_vega = ((hedge_t0[2, sl] - hedge_t0[0, sl]) / dv_span)[inv]
    else:
        empty = np.zeros(0, dtype=np.float64)
        note_values = hedge_values = note_delta = hedge_delta = note_gamma = hedge_gamma = note_vega = hedge_vega = empty

    logger.debug("hedge_greeks_diagnostic %s (%s): %d spots, dt_theta=%.4f yr", ts.kind, model_name, n_disp, dt_theta)
    return HedgeGreeksDiagnostic(
        spots_disp, note_values, hedge_values, note_delta, hedge_delta,
        note_gamma, hedge_gamma, note_vega, hedge_vega, strikes_pct,
        impacts, note_theta, hedge_theta, dt_theta, model_name, n_even,
    )


def hedge_architecture(
    ts: TermSheet,
    market: SyntheticMarket,
    hp: HedgePortfolio,
    model_name: str,
    sens: Sensitivities | None = None,
) -> HedgeArchitecture:
    """Build K x T leg architecture and shield survival calendar over ``[0, T]``."""
    if model_name not in MODEL_NAMES:
        raise ValueError(f"Modèle inconnu «\u00a0{model_name}\u00a0» (valeurs admises\u202f: {', '.join(MODEL_NAMES)}).")

    T, s_fix = float(ts.maturity), float(market.spot)
    cost_scale = 100.0 / float(ts.notional)
    obs_times = np.asarray(ts.build_note().observation_schedule.times, dtype=np.float64)
    first_call = float(ts.first_call_time) if ts.kind == "phoenix" else 0.0

    active_insts, active_qty = _active_legs(hp)
    legs_list: list[HedgeLegDetail] = []
    if active_insts:
        a = np.asarray(backtest.hedge_buckets(ts, market, model_name, active_insts), dtype=float)
        a = a.reshape(len(active_insts), -1)
        weights = [
            vn if (math.isfinite(vn := float(np.linalg.norm(float(q) * a[idx]))) and vn > 1e-12) else abs(float(q))
            for idx, q in enumerate(active_qty)
        ]
        total_w = float(sum(weights))
        legs_list = sorted(
            (
                HedgeLegDetail(
                    bool(inst.is_call), 100.0 * float(inst.strike) / s_fix, float(inst.maturity),
                    float(q), cost_scale * float(inst.half_spread) * abs(float(q)), float(w),
                    (100.0 * float(w) / total_w) if total_w > 0.0 else 0.0,
                )
                for inst, q, w in zip(active_insts, active_qty, weights, strict=True)
            ),
            key=lambda leg: (leg.maturity, leg.strike_pct, leg.is_call),
        )
    legs = tuple(legs_list)

    survival: tuple[SurvivalPoint, ...]
    if not legs:
        survival = (SurvivalPoint(0.0, 0.0, 0), SurvivalPoint(T, 0.0, 0))
    else:
        knots = [0.0]
        for t_exp in sorted({leg.maturity for leg in legs if leg.maturity <= T + _MATURITY_TOL}):
            if t_exp > knots[-1] + _MATURITY_TOL:
                knots.append(min(t_exp, T))
        if T > knots[-1] + _MATURITY_TOL:
            knots.append(T)
        total_w = sum(leg.vega_weight for leg in legs)
        survival = tuple(
            SurvivalPoint(
                float(tk),
                float(np.clip(
                    100.0 * sum(leg.vega_weight for leg in legs if leg.maturity > tk + _MATURITY_TOL) / total_w
                    if total_w > 0.0 else 0.0,
                    0.0, 100.0,
                )),
                sum(1 for leg in legs if leg.maturity > tk + _MATURITY_TOL),
            )
            for tk in knots
        )

    strikes_pct = maturities = note_vega_2d = None
    if sens is not None and np.ndim(sens.bucket_vega) == 2:
        raw_b = np.asarray(sens.bucket_vega, dtype=np.float64)
        all_mats = np.asarray(market.maturities, dtype=np.float64)
        mask = all_mats <= T + _MATURITY_TOL
        if not np.any(mask):
            mask = np.zeros(all_mats.size, dtype=bool)
            mask[0] = True
        maturities = all_mats[mask]
        strikes_pct = 100.0 * np.asarray(market.strikes, dtype=np.float64) / s_fix
        note_vega_2d = (0.01 * cost_scale) * raw_b[mask, :]

    return HedgeArchitecture(
        legs, survival,
        np.array([p.time for p in survival], dtype=np.float64),
        np.array([p.vega_alive_pct for p in survival], dtype=np.float64),
        np.array([p.options_alive for p in survival], dtype=np.int64),
        obs_times, first_call, T, cost_scale * float(hp.cost), float(hp.underlying_qty),
        model_name, strikes_pct, maturities, note_vega_2d,
    )

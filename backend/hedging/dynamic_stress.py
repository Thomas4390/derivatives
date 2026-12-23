"""
Time-animated combined spot × vol stress grid of a hedged book
==============================================================

Evaluates the instantaneous shock resistance of a hedged structured-note book
over elapsed time ``t in [0, T)`` on a daily simulation grid (252 steps/yr):

- For each elapsed date ``t_k``, the note is conditional on being still alive at
  ``S_ref = market.spot`` (with optional ``ki_hit0`` state) and repriced across
  every ``(vol_shock, spot_jump)`` pair in ONE single batch call to
  ``backend.accel.spot_vol_value_grid`` (Rayon-parallel Rust / Numba twin,
  antithetic common random numbers).
- Active hedge vanillas (``abs(q_m) > HEDGE_QTY_ZERO_TOL``) with remaining life
  ``tau_{m,k} = T_m - t_k <= 1e-9`` have already expired and contribute strictly
  ``0.0`` to any shock at ``t_k``. Alive vanillas are repriced at ``tau_{m,k}``
  in the build model (Black-Scholes at precomputed t = 0 quoted IVs under GBM,
  vectorised COS / Merton series under Heston, Bates, Heston-Nandi and Merton,
  and one degree-1 homogeneous ``ngarch_vanilla_prices`` batch per vol level
  under NGARCH-Q).
- The underlying leg carries reinvested dividends:
  ``u * exp(q * t_k) * S0 * (jump_j / 100)``.
- Net desk P&L follows the repository convention ``net = -note_change + hedge_change``.

Author: Thomas Vaudescal
Created: 2026
"""

from __future__ import annotations

import dataclasses
import math
from collections.abc import Sequence

import numpy as np

from backend.accel import engine as active_engine
from backend.accel import spot_vol_value_grid
from backend.accel.note_spec import note_spec_from_product
from backend.core.interfaces import Model
from backend.core.structured_product import StructuredProduct
from backend.hedging._repricing import (
    VOL_FLOOR,
    ngarch_vanilla_prices,
    quoted_iv_or,
    vanilla_price_grid,
    vol_shifted,
)
from backend.hedging.backtest import _check_instruments, grid_steps, kernel_model
from backend.hedging.optimizer import HedgeInstrument, HedgePortfolio
from backend.instruments.structured.products import PhoenixAutocallable
from backend.market.synthetic import SyntheticMarket
from backend.models.gbm import GBMModel
from backend.models.ngarch_q import NGARCHRiskNeutralModel
from backend.utils.constants.replication import (
    HEDGE_QTY_ZERO_TOL,
    STRESS_ANIM_MAX_FRAMES,
    STRESS_ANIM_PATHS,
    STRESS_SEED,
)
from backend.utils.logging import get_logger
from backend.utils.math.black_scholes import bs_price_batch

logger = get_logger(__name__)

__all__ = [
    "DynamicStressGridValues",
    "dynamic_stress_grid",
    "stress_elapsed_steps",
]

_ALIVE_TOL = 1e-9
_ZERO_TOL = 1e-12


@dataclasses.dataclass(frozen=True)
class DynamicStressGridValues:
    """Book stress tensor across ``(time, vol_shock, spot_jump)`` in price units.

    Attributes
    ----------
    times : np.ndarray
        Elapsed evaluation dates ``t_k`` in years, shape ``(n_time,)``.
    taus : np.ndarray
        Remaining note life ``T - t_k`` in years, shape ``(n_time,)``.
    elapsed_steps : np.ndarray
        Daily grid indices in ``[0, n_steps - 1]``, int64 shape ``(n_time,)``.
    spot_shocks_pct : np.ndarray
        Spot jumps in %, shape ``(n_spot,)``.
    vol_shocks_pts : np.ndarray
        Parallel volatility shocks in vol points, shape ``(n_vol,)``.
    note_change, hedge_change, net : np.ndarray
        ``Δnote``, ``Δhedge`` and ``-Δnote + Δhedge`` in price units, shape
        ``(n_time, n_vol, n_spot)``.
    alive_counts : np.ndarray
        Number of active hedge vanillas strictly alive (``T_m - t_k > 1e-9``)
        at each frame, int64 shape ``(n_time,)``.
    expiry_times : np.ndarray
        Sorted distinct expiries ``0 < T_m < T`` of active hedge vanillas.
    total_options : int
        Total count of active hedge vanillas (``abs(q_m) > HEDGE_QTY_ZERO_TOL``).
    n_paths : int
        Even antithetic Monte-Carlo path count evaluated for the note grid.
    engine : str
        Active kernel engine (``"rust"`` or ``"numba"``).
    """

    times: np.ndarray
    taus: np.ndarray
    elapsed_steps: np.ndarray
    spot_shocks_pct: np.ndarray
    vol_shocks_pts: np.ndarray
    note_change: np.ndarray
    hedge_change: np.ndarray
    net: np.ndarray
    alive_counts: np.ndarray
    expiry_times: np.ndarray
    total_options: int
    n_paths: int
    engine: str


def _active_positions(
    hedge: HedgePortfolio,
) -> list[tuple[HedgeInstrument, float]]:
    """Active ``(instrument, quantity)`` pairs with ``abs(q) > HEDGE_QTY_ZERO_TOL``."""
    q = np.asarray(hedge.quantities, dtype=np.float64)
    if q.size != len(hedge.instruments):
        raise ValueError(
            f"hedge.quantities length ({q.size}) differs from "
            f"hedge.instruments ({len(hedge.instruments)})"
        )
    return [
        (inst, float(qty))
        for inst, qty in zip(hedge.instruments, q, strict=True)
        if abs(float(qty)) > HEDGE_QTY_ZERO_TOL
    ]


def _pick_evenly(items: Sequence[int], count: int) -> list[int]:
    """Select ``count`` evenly spaced items from a non-empty sorted sequence."""
    if count <= 0 or not items:
        return []
    if count >= len(items):
        return list(items)
    idx = np.round(np.linspace(0, len(items) - 1, count)).astype(int)
    return [items[int(i)] for i in dict.fromkeys(idx.tolist())]


def stress_elapsed_steps(
    product: StructuredProduct,
    hedge: HedgePortfolio,
    n_steps: int,
    *,
    max_frames: int = STRESS_ANIM_MAX_FRAMES,
) -> np.ndarray:
    """Strategic elapsed-step grid in ``[0, n_steps - 1]`` for stress animation.

    Always includes ``0``, just before (``max(0, e_m - 1)``) and at (``e_m``)
    every distinct active vanilla expiry ``0 < T_m < T`` (within ``max_frames``),
    the first autocall step on Phoenix notes, near-maturity anchors
    (``T - 3m``, ``T - 1m``, ``T - 1w``), and a smooth backbone filling the
    widest gaps up to ``max_frames``.
    """
    if max_frames < 1:
        raise ValueError(f"max_frames must be >= 1, got {max_frames}")
    if n_steps < 1:
        raise ValueError(f"n_steps must be >= 1, got {n_steps}")
    if n_steps == 1 or max_frames == 1:
        return np.array([0], dtype=np.int64)

    T = float(product.maturity)
    dt = T / n_steps
    max_e = n_steps - 1
    lead_1w = max(1, round((1.0 / 52.0) * n_steps / T))
    near_mat = min(max_e, max(1, n_steps - lead_1w))

    selected: set[int] = {0, near_mat}

    # Distinct active vanilla expiry steps strictly before note maturity.
    active = _active_positions(hedge)
    exp_steps_set: set[int] = set()
    for inst, _ in active:
        tm = float(inst.maturity)
        if 0.0 < tm < T - _ALIVE_TOL:
            e_m = math.ceil(tm / dt - _ALIVE_TOL)
            if 1 <= e_m <= max_e:
                exp_steps_set.add(int(e_m))
    distinct_exp = sorted(exp_steps_set)

    if distinct_exp:
        all_exp_pts = {
            pt for e_m in distinct_exp for pt in (max(0, e_m - 1), e_m)
        }
        if len(selected | all_exp_pts) <= max_frames:
            selected |= all_exp_pts
        elif len(selected | set(distinct_exp)) <= max_frames:
            selected |= set(distinct_exp)
            pre_pts = [
                max(0, e_m - 1)
                for e_m in distinct_exp
                if max(0, e_m - 1) not in selected
            ]
            selected.update(_pick_evenly(pre_pts, max_frames - len(selected)))
        else:
            rem_exp = [e_m for e_m in distinct_exp if e_m not in selected]
            selected.update(_pick_evenly(rem_exp, max_frames - len(selected)))

    # Secondary anchors: first Phoenix autocall step, T - 1m, T - 3m.
    secondary: list[int] = []
    if isinstance(product, PhoenixAutocallable):
        spec = note_spec_from_product(product, n_steps, 0.0)
        fc = (
            int(spec.first_call_step)
            if spec.first_call_step > 0
            else (int(spec.obs_steps[0]) if spec.obs_steps.size > 0 else 0)
        )
        if 0 < fc <= max_e:
            secondary.append(fc)
    for tau_yr in (1.0 / 12.0, 0.25):
        e_tau = n_steps - round(tau_yr * n_steps / T)
        if 0 < e_tau < near_mat:
            secondary.append(int(e_tau))

    for anchor in secondary:
        if len(selected) >= max_frames:
            break
        selected.add(anchor)

    # Regular backbone: bisect the widest remaining intervals until full.
    while len(selected) < max_frames:
        ordered = sorted(selected)
        best_gap = 0
        best_mid = -1
        for i in range(len(ordered) - 1):
            gap = ordered[i + 1] - ordered[i]
            if gap > best_gap:
                best_gap = gap
                best_mid = (ordered[i] + ordered[i + 1]) // 2
        if best_gap <= 1 or best_mid < 0:
            break
        selected.add(best_mid)

    return np.array(sorted(selected), dtype=np.int64)


def _vanilla_hedge_change(
    active: Sequence[tuple[HedgeInstrument, float]],
    times: np.ndarray,
    market: SyntheticMarket,
    build_model: Model,
    vol_models_eval: Sequence[Model],
    vol_eval_pts: np.ndarray,
    spots_eval: np.ndarray,
    iv0: int,
    is0: int,
    n_vol: int,
    n_spot: int,
    *,
    n_paths: int,
    seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute alive vanilla ``Δhedge`` on ``(n_time, n_vol, n_spot)`` and counts."""
    n_time = times.size
    alive_counts = np.zeros(n_time, dtype=np.int64)
    vanilla_change = np.zeros((n_time, n_vol, n_spot), dtype=np.float64)
    if not active:
        return vanilla_change, alive_counts

    # Collect every alive (time_idx, option_idx) instance across all frames.
    all_insts: list[HedgeInstrument] = []
    entry_ti: list[int] = []
    entry_q: list[float] = []
    entry_opt: list[int] = []
    for ti, t_k in enumerate(times):
        t_val = float(t_k)
        cnt = 0
        for opt_idx, (inst, qty) in enumerate(active):
            tau_mk = float(inst.maturity) - t_val
            if tau_mk <= _ALIVE_TOL:
                continue
            all_insts.append(dataclasses.replace(inst, maturity=tau_mk))
            entry_ti.append(ti)
            entry_q.append(qty)
            entry_opt.append(opt_idx)
            cnt += 1
        alive_counts[ti] = cnt

    m_alive = len(all_insts)
    if m_alive == 0:
        return vanilla_change, alive_counts

    n_vol_eval = len(vol_models_eval)
    n_spot_eval = spots_eval.size

    if isinstance(build_model, GBMModel):
        # Precompute each option's quoted IV once at t = 0, then vectorise BS.
        opt_ivs = np.array(
            [quoted_iv_or(inst, market, build_model.sigma) for inst, _ in active],
            dtype=np.float64,
        )
        base_ivs = opt_ivs[np.asarray(entry_opt, dtype=np.int64)]
        strikes = np.array([i.strike for i in all_insts], dtype=np.float64)
        taus = np.array([i.maturity for i in all_insts], dtype=np.float64)
        is_call = np.array([i.is_call for i in all_insts], dtype=np.float64)
        sigmas = np.maximum(
            base_ivs[None, None, :] + (vol_eval_pts[:, None, None] / 100.0),
            VOL_FLOOR,
        )
        prices = bs_price_batch(
            spots_eval[None, :, None],
            strikes[None, None, :],
            taus[None, None, :],
            float(market.rate),
            sigmas,
            is_call[None, None, :],
            float(market.dividend_yield),
        ).reshape(n_vol_eval, n_spot_eval, m_alive)
    elif isinstance(build_model, NGARCHRiskNeutralModel):
        # Degree-1 homogeneity in (S, K): ONE ngarch_vanilla_prices call per vol.
        s0 = float(market.spot)
        scale = (spots_eval / s0)[:, None]
        prices = np.empty((n_vol_eval, n_spot_eval, m_alive), dtype=np.float64)
        book = [
            dataclasses.replace(inst, strike=inst.strike * s0 / float(sp))
            for sp in spots_eval
            for inst in all_insts
        ]
        for vi, model_i in enumerate(vol_models_eval):
            assert isinstance(model_i, NGARCHRiskNeutralModel)
            raw = ngarch_vanilla_prices(
                book, market, model_i, s0, n_paths=n_paths, seed=seed
            )
            prices[vi] = raw.reshape(n_spot_eval, m_alive) * scale
    else:
        # Heston, Bates, Heston-Nandi, Merton: one vectorised grid call per vol.
        prices = np.empty((n_vol_eval, n_spot_eval, m_alive), dtype=np.float64)
        for vi, model_i in enumerate(vol_models_eval):
            prices[vi] = vanilla_price_grid(all_insts, market, model_i, spots_eval)

    # Difference against base (dv = 0, S = S0), sliced to requested grid.
    base_prices = prices[iv0, is0, :]
    diffs = prices[:n_vol, :n_spot, :] - base_prices[None, None, :]

    # Aggregate weighted vanilla changes per frame ti.
    ti_arr = np.asarray(entry_ti, dtype=np.int64)
    q_arr = np.asarray(entry_q, dtype=np.float64)
    for ti in range(n_time):
        idx = np.flatnonzero(ti_arr == ti)
        if idx.size > 0:
            vanilla_change[ti] = np.tensordot(
                diffs[:, :, idx], q_arr[idx], axes=([2], [0])
            )
    return vanilla_change, alive_counts


def dynamic_stress_grid(
    product: StructuredProduct,
    market: SyntheticMarket,
    hedge: HedgePortfolio,
    build_model: Model,
    spot_jumps_pct: Sequence[float],
    vol_shocks_pts: Sequence[float],
    *,
    n_paths: int = STRESS_ANIM_PATHS,
    seed: int = STRESS_SEED,
    max_frames: int = STRESS_ANIM_MAX_FRAMES,
    ki_hit0: bool = False,
) -> DynamicStressGridValues:
    """Reprice the hedged book across elapsed times and ``(vol, spot)`` shocks.

    Parameters
    ----------
    product : StructuredProduct
        Structured note sold by the desk.
    market : SyntheticMarket
        Market environment (spot, rate, dividend yield, quotes).
    hedge : HedgePortfolio
        Static vanilla + underlying portfolio constructed at ``t = 0``.
    build_model : Model
        Calibrated pricing model (any of the six replication families).
    spot_jumps_pct : Sequence[float]
        Spot jumps in %.
    vol_shocks_pts : Sequence[float]
        Parallel volatility shocks in vol points.
    n_paths : int
        Antithetic Monte-Carlo path count (rounded down to an even integer >= 2).
    seed : int
        Base RNG seed for the CRN batch kernel.
    max_frames : int
        Maximum number of elapsed-time frames.
    ki_hit0 : bool
        When True, conditions the note on a knock-in barrier already breached.
    """
    T = float(product.maturity)
    _check_instruments(hedge.instruments, T)

    spot_jumps = np.asarray(spot_jumps_pct, dtype=np.float64)
    vol_shocks = np.asarray(vol_shocks_pts, dtype=np.float64)
    if spot_jumps.ndim != 1 or spot_jumps.size < 1:
        raise ValueError("spot_jumps_pct must be a non-empty 1-D sequence")
    if vol_shocks.ndim != 1 or vol_shocks.size < 1:
        raise ValueError("vol_shocks_pts must be a non-empty 1-D sequence")
    if np.any(1.0 + spot_jumps / 100.0 <= 0.0):
        raise ValueError("spot_jumps_pct must keep shocked spot strictly positive")

    n_spot = int(spot_jumps.size)
    n_vol = int(vol_shocks.size)

    # Ensure reference (dv = 0, jump = 0) is evaluated in the same CRN pass.
    v0_hits = np.flatnonzero(np.abs(vol_shocks) <= _ZERO_TOL)
    if v0_hits.size > 0:
        iv0 = int(v0_hits[0])
        vol_eval_pts = vol_shocks
    else:
        iv0 = n_vol
        vol_eval_pts = np.append(vol_shocks, 0.0)

    s0_hits = np.flatnonzero(np.abs(spot_jumps) <= _ZERO_TOL)
    if s0_hits.size > 0:
        is0 = int(s0_hits[0])
        spot_eval_pct = spot_jumps
    else:
        is0 = n_spot
        spot_eval_pct = np.append(spot_jumps, 0.0)

    spots_eval = float(market.spot) * (1.0 + spot_eval_pct / 100.0)
    vol_models_eval: list[Model] = [
        build_model
        if abs(float(dv)) <= _ZERO_TOL
        else vol_shifted(build_model, float(dv) / 100.0)
        for dv in vol_eval_pts
    ]
    kms = [kernel_model(m) for m in vol_models_eval]
    km_name = kms[0][0]
    if {name for name, _ in kms} != {km_name}:
        raise ValueError("every shocked model must stay in the build model's family")
    params_grid = np.ascontiguousarray(
        np.vstack([params for _, params in kms]), dtype=np.float64
    )

    n_steps = grid_steps(T)
    dt = T / n_steps
    spec = note_spec_from_product(product, n_steps, float(market.rate))
    elapsed = stress_elapsed_steps(product, hedge, n_steps, max_frames=max_frames)
    times = elapsed.astype(np.float64) * dt
    taus = T - times
    missed0 = np.zeros(elapsed.size, dtype=np.int64)
    n_even = max(2, int(n_paths) - int(n_paths) % 2)

    # Single CRN batch call across all (time, vol, spot) cells.
    pv_eval = spot_vol_value_grid(
        spec,
        km_name,
        params_grid,
        spots_eval,
        elapsed,
        missed0,
        float(market.rate),
        float(market.dividend_yield),
        T,
        n_steps,
        n_even,
        int(seed),
        antithetic=True,
        fixing=float(market.spot),
        ki_hit0=bool(ki_hit0),
    )
    base_pv = pv_eval[:, iv0 : iv0 + 1, is0 : is0 + 1]
    note_change = np.ascontiguousarray(
        pv_eval[:, :n_vol, :n_spot] - base_pv, dtype=np.float64
    )

    active = _active_positions(hedge)
    vanilla_change, alive_counts = _vanilla_hedge_change(
        active,
        times,
        market,
        build_model,
        vol_models_eval,
        vol_eval_pts,
        spots_eval,
        iv0,
        is0,
        n_vol,
        n_spot,
        n_paths=n_even,
        seed=int(seed),
    )

    # Underlying leg with continuous dividend reinvestment: u * exp(q * t_k) * S0 * jump_j.
    carry = np.exp(float(market.dividend_yield) * times)[:, None, None]
    spot_delta = (float(market.spot) * (spot_jumps / 100.0))[None, None, :]
    under_change = float(hedge.underlying_qty) * carry * spot_delta
    hedge_change = np.ascontiguousarray(
        vanilla_change + under_change, dtype=np.float64
    )
    net = np.ascontiguousarray(-note_change + hedge_change, dtype=np.float64)

    expiry_times = np.array(
        sorted(
            {
                round(float(inst.maturity), 10)
                for inst, _ in active
                if 0.0 < float(inst.maturity) < T - _ALIVE_TOL
            }
        ),
        dtype=np.float64,
    )
    eng = active_engine()
    logger.debug(
        "dynamic_stress_grid %dx%dx%d (%s, %s) on %d paths, |net| max %.4f",
        times.size,
        n_vol,
        n_spot,
        km_name,
        eng,
        n_even,
        float(np.abs(net).max()),
    )
    return DynamicStressGridValues(
        times=times,
        taus=taus,
        elapsed_steps=elapsed,
        spot_shocks_pct=spot_jumps,
        vol_shocks_pts=vol_shocks,
        note_change=note_change,
        hedge_change=hedge_change,
        net=net,
        alive_counts=alive_counts,
        expiry_times=expiry_times,
        total_options=len(active),
        n_paths=n_even,
        engine=eng,
    )

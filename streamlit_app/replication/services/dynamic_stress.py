"""
Time-animated 3D stress service for the « Backtester » tab
==========================================================

Pure service (no Streamlit): wraps ``backend.hedging.dynamic_stress`` to return
notional-scaled (% of notional) spot × vol × time stress tensors and provides
vectorised bilinear interpolation across every time frame for the active
sidebar stress scenario.

Author: Thomas Vaudescal
Created: 2026
"""

from __future__ import annotations

import dataclasses
import time

import numpy as np

from backend.hedging.dynamic_stress import (
    dynamic_stress_grid as _backend_dynamic_stress_grid,
)
from backend.hedging.optimizer import HedgePortfolio
from backend.market.synthetic import SyntheticMarket
from backend.utils.constants.replication import (
    HEDGE_QTY_ZERO_TOL,
    STRESS_ANIM_MAX_FRAMES,
    STRESS_ANIM_PATHS,
    STRESS_SEED,
)
from backend.utils.logging import get_logger
from streamlit_app.replication.services.backtest import stress_axes
from streamlit_app.replication.services.models import calibrated_model
from streamlit_app.replication.services.pricing import MODEL_NAMES
from streamlit_app.replication.services.termsheet import TermSheet

logger = get_logger(__name__)

__all__ = [
    "DynamicStressGrid",
    "DynamicStressSeries",
    "dynamic_stress_grid",
    "interpolate_dynamic_stress",
]


@dataclasses.dataclass(frozen=True)
class DynamicStressGrid:
    """Time-animated combined stress tensor scaled to % of notional.

    Attributes
    ----------
    times : np.ndarray
        Elapsed evaluation times ``t`` in years, shape ``(n_time,)``.
    taus : np.ndarray
        Remaining note life ``T - t`` in years, shape ``(n_time,)``.
    elapsed_steps : np.ndarray
        Daily grid indices, int64 shape ``(n_time,)``.
    spot_shocks : np.ndarray
        Spot jumps in %, shape ``(n_spot,)``.
    vol_shocks : np.ndarray
        Parallel volatility shocks in vol points, shape ``(n_vol,)``.
    note_change, hedge_change, net : np.ndarray
        ``Δnote``, ``Δhedge`` and ``-Δnote + Δhedge`` in % of notional,
        shape ``(n_time, n_vol, n_spot)``.
    alive_counts : np.ndarray
        Active hedge options still alive at each frame, int64 shape ``(n_time,)``.
    expiry_times : np.ndarray
        Sorted distinct active vanilla expiries strictly before ``T``.
    total_options : int
        Total count of active hedge options at ``t = 0``.
    n_paths : int
        Antithetic Monte-Carlo path count evaluated.
    model : str
        Build model name (one of ``MODEL_NAMES``).
    engine : str
        Active kernel engine (``"rust"`` or ``"numba"``).
    ki_hit0 : bool
        True when conditioned on an already-breached knock-in barrier.
    expiry_counts : np.ndarray | None
        Optional count of active options expiring at each date in
        ``expiry_times``, int64 shape ``(expiry_times.size,)``.
    elapsed_s : float
        Wall time of the computation in seconds.
    """

    times: np.ndarray
    taus: np.ndarray
    elapsed_steps: np.ndarray
    spot_shocks: np.ndarray
    vol_shocks: np.ndarray
    note_change: np.ndarray
    hedge_change: np.ndarray
    net: np.ndarray
    alive_counts: np.ndarray
    expiry_times: np.ndarray
    total_options: int
    n_paths: int
    model: str
    engine: str
    ki_hit0: bool = False
    expiry_counts: np.ndarray | None = None
    elapsed_s: float = 0.0


@dataclasses.dataclass(frozen=True)
class DynamicStressSeries:
    """Active-shock desk P&L evolution across every time frame (% of notional).

    Attributes
    ----------
    spot_jump, vol_shock : float
        Active shock coordinates (spot jump in %, vol shock in pts).
    times, taus : np.ndarray
        Elapsed and remaining times in years, shape ``(n_time,)``.
    note_pnl : np.ndarray
        Unhedged desk P&L ``-Δnote`` at the active shock, shape ``(n_time,)``.
    hedge_pnl : np.ndarray
        Hedge contribution ``+Δhedge`` at the active shock, shape ``(n_time,)``.
    net_pnl : np.ndarray
        Net desk P&L ``-Δnote + Δhedge`` at the active shock, shape ``(n_time,)``.
    cushion : np.ndarray
        Shock absorption ``|note_pnl| - |net_pnl|``, shape ``(n_time,)``.
    """

    spot_jump: float
    vol_shock: float
    times: np.ndarray
    taus: np.ndarray
    note_pnl: np.ndarray
    hedge_pnl: np.ndarray
    net_pnl: np.ndarray
    cushion: np.ndarray


def _bilinear_stack(
    xs: np.ndarray, ys: np.ndarray, z: np.ndarray, x: float, y: float
) -> np.ndarray:
    """Vectorised bilinear interpolation on ``z[ti, iy, ix]`` clamped to bounds."""
    x_arr = np.asarray(xs, dtype=np.float64)
    y_arr = np.asarray(ys, dtype=np.float64)
    z_arr = np.asarray(z, dtype=np.float64)
    xc = float(np.clip(x, x_arr[0], x_arr[-1]))
    yc = float(np.clip(y, y_arr[0], y_arr[-1]))

    if x_arr.size == 1:
        ix0 = ix1 = 0
        tx = 0.0
    else:
        ix1 = int(np.searchsorted(x_arr, xc, side="right"))
        ix1 = min(max(ix1, 1), x_arr.size - 1)
        ix0 = ix1 - 1
        span_x = float(x_arr[ix1] - x_arr[ix0])
        tx = 0.0 if span_x == 0.0 else (xc - float(x_arr[ix0])) / span_x

    if y_arr.size == 1:
        iy0 = iy1 = 0
        ty = 0.0
    else:
        iy1 = int(np.searchsorted(y_arr, yc, side="right"))
        iy1 = min(max(iy1, 1), y_arr.size - 1)
        iy0 = iy1 - 1
        span_y = float(y_arr[iy1] - y_arr[iy0])
        ty = 0.0 if span_y == 0.0 else (yc - float(y_arr[iy0])) / span_y

    v00 = z_arr[:, iy0, ix0]
    v01 = z_arr[:, iy0, ix1]
    v10 = z_arr[:, iy1, ix0]
    v11 = z_arr[:, iy1, ix1]
    v0 = v00 * (1.0 - tx) + v01 * tx
    v1 = v10 * (1.0 - tx) + v11 * tx
    return np.asarray(v0 * (1.0 - ty) + v1 * ty, dtype=np.float64)


def interpolate_dynamic_stress(
    grid: DynamicStressGrid, spot_jump: float, vol_shock: float
) -> DynamicStressSeries:
    """Evaluate per-time desk P&L series at any ``(spot_jump, vol_shock)``."""
    note_pnl = -_bilinear_stack(
        grid.spot_shocks, grid.vol_shocks, grid.note_change, spot_jump, vol_shock
    )
    hedge_pnl = _bilinear_stack(
        grid.spot_shocks, grid.vol_shocks, grid.hedge_change, spot_jump, vol_shock
    )
    net_pnl = _bilinear_stack(
        grid.spot_shocks, grid.vol_shocks, grid.net, spot_jump, vol_shock
    )
    cushion = np.abs(note_pnl) - np.abs(net_pnl)
    return DynamicStressSeries(
        spot_jump=float(spot_jump),
        vol_shock=float(vol_shock),
        times=np.asarray(grid.times, dtype=np.float64),
        taus=np.asarray(grid.taus, dtype=np.float64),
        note_pnl=note_pnl,
        hedge_pnl=hedge_pnl,
        net_pnl=net_pnl,
        cushion=cushion,
    )


def _count_expiries(
    hedge: HedgePortfolio, expiry_times: np.ndarray
) -> np.ndarray:
    """Count active hedge options expiring at each timestamp in ``expiry_times``."""
    if expiry_times.size == 0:
        return np.zeros(0, dtype=np.int64)
    q = np.asarray(hedge.quantities, dtype=np.float64)
    counts = np.zeros(expiry_times.size, dtype=np.int64)
    for inst, qty in zip(hedge.instruments, q, strict=True):
        if abs(float(qty)) <= HEDGE_QTY_ZERO_TOL:
            continue
        hits = np.flatnonzero(np.abs(expiry_times - float(inst.maturity)) <= 1e-8)
        if hits.size > 0:
            counts[int(hits[0])] += 1
    return counts


def dynamic_stress_grid(
    ts: TermSheet,
    market: SyntheticMarket,
    hedge: HedgePortfolio,
    model_name: str,
    *,
    ki_hit0: bool = False,
    n_paths: int = STRESS_ANIM_PATHS,
    seed: int = STRESS_SEED,
    max_frames: int = STRESS_ANIM_MAX_FRAMES,
) -> DynamicStressGrid:
    """Compute time-animated combined spot × vol stress scaled to % of notional."""
    if model_name not in MODEL_NAMES:
        raise ValueError(
            f"Modèle inconnu «\u00a0{model_name}\u00a0» "
            f"(valeurs admises\u202f: {', '.join(MODEL_NAMES)})."
        )
    start = time.perf_counter()
    spot, vol = stress_axes()
    model = calibrated_model(model_name, market, T=float(ts.maturity))
    eff_ki = (
        bool(ki_hit0)
        and ts.kind != "capital_protected"
        and ts.barrier_monitoring != "maturity"
    )
    values = _backend_dynamic_stress_grid(
        ts.build_note(),
        market,
        hedge,
        model,
        spot,
        vol,
        n_paths=n_paths,
        seed=seed,
        max_frames=max_frames,
        ki_hit0=eff_ki,
    )
    scale = 100.0 / float(ts.notional)
    elapsed_s = time.perf_counter() - start
    logger.debug(
        "services.dynamic_stress_grid %s (%s, ki_hit0=%s): %d frames in %.3f s",
        ts.kind,
        model_name,
        eff_ki,
        values.times.size,
        elapsed_s,
    )
    return DynamicStressGrid(
        times=values.times,
        taus=values.taus,
        elapsed_steps=values.elapsed_steps,
        spot_shocks=spot,
        vol_shocks=vol,
        note_change=scale * values.note_change,
        hedge_change=scale * values.hedge_change,
        net=scale * values.net,
        alive_counts=values.alive_counts,
        expiry_times=values.expiry_times,
        total_options=values.total_options,
        n_paths=values.n_paths,
        model=model_name,
        engine=values.engine,
        ki_hit0=eff_ki,
        expiry_counts=_count_expiries(hedge, values.expiry_times),
        elapsed_s=elapsed_s,
    )

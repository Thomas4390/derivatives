"""
Combined stress grid of a hedged book
=====================================

``stress_grid`` reprices the book of ``backend.hedging.backtest.stress`` on a
grid of spot jumps × parallel vol shocks applied together, with the same
conventions (instantaneous repricing at t = 0 in the build model, fixing kept
at the original spot, ``net = - Δnote + Δhedge``).

The note is priced on exactly the normals of ``backtest.note_values`` (same
chunks, same generator), so a row or column of the grid with the other shock at
zero reproduces the one-shock ``stress`` to rounding. Two differences make the
grid affordable:

- the spot jump only moves the first step's normals
  (``backtest._shift_first_step``), so those one or two columns are rewritten in
  place instead of copying the whole matrix per scenario,
- the per-path change ``pv_k - pv_0`` is accumulated, which gives the
  Monte-Carlo standard error of each Δnote (common random numbers).

Merton, Bates, Heston-Nandi and NGARCH-Q (``backtest.stress`` takes GBM and
Heston only): the vol shock is ``_repricing.vol_shifted`` and the vanillas are
valued in the shocked model (``_repricing.vanilla_price_grid``). The spot jump
starts the paths from ``S0 (1 + j)`` with the fixing kept at ``S0`` (the
kernel's ``fixing``) on unchanged normals: shifting the first normal, as for
GBM and Heston, would also move the next GARCH variance, which reacts to that
normal. Under NGARCH-Q the vanillas are a Monte-Carlo estimate on fixed
normals, so ``note_std_error`` leaves out their own (small, common-normals)
error.

Author: Thomas Vaudescal
Created: 2026
"""

from __future__ import annotations

import dataclasses
import math
from collections.abc import Sequence

import numpy as np

from backend.accel import price_note
from backend.accel.note_spec import note_spec_from_product
from backend.core.interfaces import Model
from backend.core.structured_product import StructuredProduct
from backend.hedging._repricing import vanilla_price_grid, vanilla_prices, vol_shifted
from backend.hedging.backtest import (
    _check_instruments,
    _shocked,
    grid_steps,
    kernel_model,
)
from backend.hedging.dynamic_stress import (
    DynamicStressGridValues,
    dynamic_stress_grid,
    stress_elapsed_steps,
)
from backend.hedging.optimizer import HedgePortfolio
from backend.market.synthetic import SyntheticMarket
from backend.models.gbm import GBMModel
from backend.models.heston import HestonModel
from backend.utils.constants.replication import (
    MODEL_NORMALS_PER_STEP,
    PRICING_CHUNK_BYTES,
    STRESS_N_PATHS,
    STRESS_SEED,
)
from backend.utils.logging import get_logger

logger = get_logger(__name__)

__all__ = [
    "DynamicStressGridValues",
    "StressGridValues",
    "dynamic_stress_grid",
    "stress_elapsed_steps",
    "stress_grid",
]


@dataclasses.dataclass(frozen=True)
class StressGridValues:
    """Book changes on the grid, rows = vol shocks, columns = spot jumps.

    Attributes
    ----------
    note_change, hedge_change, net : np.ndarray
        Δnote, Δhedge and ``- Δnote + Δhedge``, price units, shape
        ``(n_vol, n_spot)``.
    note_std_error : np.ndarray
        Monte-Carlo standard error of Δnote (the hedge is priced in closed form
        or by COS, so it is also the standard error of ``net``).
    """

    note_change: np.ndarray
    hedge_change: np.ndarray
    net: np.ndarray
    note_std_error: np.ndarray


def _vol_models(
    build_model: Model, market: SyntheticMarket, T: float, vol_pts: Sequence[float]
) -> list[tuple[Model, dict[str, float]]]:
    """Note model and vanilla keyword arguments of each vol shock (0 = untouched)."""
    out: list[tuple[Model, dict[str, float]]] = []
    for x in vol_pts:
        if x == 0.0:
            out.append((build_model, {}))
            continue
        if not isinstance(build_model, GBMModel | HestonModel):
            out.append((vol_shifted(build_model, float(x) / 100.0), {}))
            continue
        model, _, kw = _shocked("vol_parallel", float(x), build_model, market, T)
        out.append((model, kw))
    return out


def stress_grid(
    product: StructuredProduct,
    market: SyntheticMarket,
    hedge: HedgePortfolio,
    build_model: Model,
    spot_jumps_pct: Sequence[float],
    vol_shocks_pts: Sequence[float],
    n_paths: int = STRESS_N_PATHS,
    seed: int = STRESS_SEED,
) -> StressGridValues:
    """Instantaneous repricing of the book under every (vol, spot) pair.

    Parameters
    ----------
    spot_jumps_pct : Sequence[float]
        Spot jumps in % (``"spot_jump"`` of ``backtest.stress``).
    vol_shocks_pts : Sequence[float]
        Parallel vol shocks in vol points (``"vol_parallel"``).
    n_paths, seed : int
        Note Monte-Carlo size and seed, as in ``backtest.stress``.
    """
    T = float(product.maturity)
    insts = hedge.instruments
    _check_instruments(insts, T)
    jumps = np.asarray(spot_jumps_pct, dtype=np.float64) / 100.0
    rows_models = _vol_models(build_model, market, T, vol_shocks_pts)
    kms = [kernel_model(m) for m, _ in rows_models]
    base_km = kernel_model(build_model)
    if {name for name, _ in kms} != {base_km[0]}:
        raise ValueError("every shocked model must stay in the build model's family")

    n = grid_steps(T)
    spec = note_spec_from_product(product, n, market.rate)
    head_w = MODEL_NORMALS_PER_STEP[base_km[0]]
    width = n * head_w
    chunk = max(1, PRICING_CHUNK_BYTES // (8 * width))
    shape = (len(rows_models), jumps.size)
    d_sum, d_sq = np.zeros(shape), np.zeros(shape)

    def pv(
        km: tuple[str, np.ndarray], z: np.ndarray, m: int, jump: float = 0.0
    ) -> np.ndarray:
        return price_note(
            spec,
            km,
            market.spot * (1.0 + jump),
            market.rate,
            market.dividend_yield,
            T,
            n,
            m,
            seed,
            z=z,
            fixing=None if jump == 0.0 else market.spot,
        ).pv

    for start in range(0, n_paths, chunk):
        m = min(chunk, n_paths - start)
        # Same draw as backtest.note_values: the 1-D stress sees these normals.
        z = np.random.default_rng([seed, start]).standard_normal((m, width))
        base = pv(base_km, z, m)
        for i, (name, params) in enumerate(kms):
            for j, jump in enumerate(jumps):
                diff = pv((name, params), z, m, float(jump)) - base
                d_sum[i, j] += diff.sum()
                d_sq[i, j] += diff @ diff
    note_change = d_sum / n_paths
    var = np.maximum(d_sq / n_paths - note_change**2, 0.0)
    note_se = np.sqrt(var / max(n_paths - 1, 1))

    q = np.asarray(hedge.quantities, dtype=np.float64)
    base_vanillas = vanilla_prices(insts, market, build_model)
    hedge_change = np.zeros(shape)
    for i, (model_i, kw) in enumerate(rows_models):
        if base_km[0] != "gbm" or not kw:
            # One call per row: the closed forms price every spot at once.
            grid = vanilla_price_grid(
                insts, market, model_i, market.spot * (1.0 + jumps)
            )
            hedge_change[i] = (grid - base_vanillas) @ q + (
                hedge.underlying_qty * market.spot * jumps
            )
            continue
        for j, jump in enumerate(jumps):
            spot_kw = {"spot": market.spot * (1.0 + jump)} if jump != 0.0 else {}
            vanillas = vanilla_prices(insts, market, model_i, **kw, **spot_kw)
            hedge_change[i, j] = float(q @ (vanillas - base_vanillas)) + (
                hedge.underlying_qty * market.spot * float(jump)
            )
    net = -note_change + hedge_change
    logger.debug(
        "stress grid %dx%d on %d paths, |net| max %.4f, SE max %.4f",
        shape[0],
        shape[1],
        n_paths,
        float(np.abs(net).max()),
        float(note_se.max()) if note_se.size else math.nan,
    )
    return StressGridValues(note_change, hedge_change, net, note_se)

"""
Batched first-order exotic Greeks over a (spot, column) grid
============================================================

The options_greeks app evaluates exotic Greeks on grids: a 200-spot ladder for
every (DTE, IV) pair of the 2D chain, and a spot x DTE or spot x IV 3D surface.
Per cell, ``GreeksCalculator`` built an instrument, a model, a market and ran
eight scalar repricings through Python (``_registry.fd_greeks``). This module
evaluates the same central finite differences (same bumps, same formulas,
same scalar kernels) over the whole grid in one call.

A *column* is one (instrument, volatility) pair: the instrument carries the
maturity and the static contract terms. The caller builds one instrument per
maturity with its own factory, so every default it resolves stays its own.

Engines, chosen per call:

- registry (Haug) families: Rust ``exotic_fd_grid`` for ``RUST_FAMILIES`` when
  the wheel is active, else the Numba stencil of ``_grid_kernels``.
- native families (``ExoticAnalyticEngine.greeks_surface``, e.g. chooser,
  power, gap): one existing parallel kernel sweep per column.
- anything else: ``None``, the caller keeps its per-cell path.

Author: Thomas Vaudescal
Created: 2026
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any, Final

import numpy as np

from backend import rust_accel
from backend.core.interfaces import Instrument
from backend.core.market import MarketEnvironment
from backend.engines.exotic import _grid_kernels as gk
from backend.engines.exotic._advanced_registration import _PTB_CODE
from backend.engines.exotic.engine import ExoticAnalyticEngine
from backend.instruments.exotic_advanced import (
    ArithmeticAsianOption,
    BinaryBarrierOption,
    CappedPowerOption,
    DiscreteBarrierOption,
    DoubleBarrierOption,
    LogContract,
    LogOption,
    PartialTimeBarrierOption,
    PoweredOption,
    SupershareOption,
)
from backend.models.gbm import GBMModel
from backend.utils.constants.exotic import (
    DOUBLE_BARRIER_SERIES_N,
    FD_RATE_BUMP,
    FD_SIGMA_FLOOR,
    FD_SPOT_REL_BUMP,
    FD_TIME_BUMP,
    FD_VOL_BUMP,
)
from backend.utils.logging import get_logger

logger = get_logger(__name__)

GRID_GREEK_KEYS: Final[tuple[str, ...]] = (
    "price",
    "delta",
    "gamma",
    "vega",
    "theta",
    "rho",
)

_Params = Callable[[Any], tuple[float, ...]]


def _f(b: bool) -> float:
    return 1.0 if b else 0.0


# Instrument type -> (family code shared with Rust, parameter-row extractor).
# Each row lists the static arguments the registry adapter closure captures,
# in the order the family's price wrapper reads them.
_FAMILIES: Final[dict[type, tuple[int, _Params]]] = {
    DoubleBarrierOption: (
        0,
        lambda o: (
            o.strike,
            o.lower,
            o.upper,
            _f(o.is_call),
            _f(o.is_knock_in),
            *o.curvature,
            float(DOUBLE_BARRIER_SERIES_N),
        ),
    ),
    DiscreteBarrierOption: (
        1,
        lambda o: (
            o.strike,
            o.barrier,
            _f(o.is_call),
            _f(o.is_knock_in),
            _f(o.is_up),
            float(o.monitoring_points),
            o.rebate,
        ),
    ),
    PartialTimeBarrierOption: (
        2,
        lambda o: (
            o.strike,
            o.barrier,
            o.t1,
            float(_PTB_CODE[(o.barrier_type, o.is_call)]),
        ),
    ),
    BinaryBarrierOption: (
        3,
        lambda o: (o.strike, o.barrier, o.cash, float(o.binary_type)),
    ),
    SupershareOption: (4, lambda o: (o.lower_strike, o.upper_strike)),
    PoweredOption: (5, lambda o: (o.strike, float(o.power), _f(o.is_call))),
    CappedPowerOption: (
        6,
        lambda o: (o.strike, float(o.power), o.cap, _f(o.is_call)),
    ),
    LogContract: (7, lambda o: (o.strike,)),
    LogOption: (8, lambda o: (o.strike,)),
    ArithmeticAsianOption: (
        9,
        lambda o: (o.strike, o.average_period, o.realized_average, _f(o.is_call)),
    ),
}

# Registry families routed to Rust `derivatives_rs::exotic_fd_grid` (all 10
# families: 4 barrier + 6 closed-form/analytic).
RUST_FAMILIES: Final[frozenset[str]] = frozenset(
    {
        "double_barrier",
        "discrete_barrier",
        "partial_barrier",
        "binary_barrier",
        "supershare",
        "powered",
        "capped_power",
        "log_contract",
        "log_option",
        "arithmetic_asian",
    }
)

# Families whose Numba stencil runs parallel over spots: the kernel-bound
# ones, where the parallel twin saves >= 100 ms per 2D chain (690 ladders) and
# so repays its extra ~0.6-0.9 s of first-call JIT within a few page loads.
# Double, partial, discrete and binary barrier.
_PARALLEL_CODES: Final[frozenset[int]] = frozenset({0, 1, 2, 3})

_FAMILY_NAMES: Final[dict[int, str]] = {
    0: "double_barrier",
    1: "discrete_barrier",
    2: "partial_barrier",
    3: "binary_barrier",
    4: "supershare",
    5: "powered",
    6: "capped_power",
    7: "log_contract",
    8: "log_option",
    9: "arithmetic_asian",
}


def registry_family(instrument: Instrument) -> str | None:
    """Batch-family name of a registry instrument, or ``None``."""
    entry = _FAMILIES.get(type(instrument))
    return None if entry is None else _FAMILY_NAMES[entry[0]]


def _registry_grid(
    code: int,
    rows: list[tuple[float, ...]],
    spots: np.ndarray,
    taus: np.ndarray,
    sigmas: np.ndarray,
    rate: float,
    dividend_yield: float,
) -> np.ndarray:
    params = np.zeros((len(rows), gk.N_PARAMS))
    for j, row in enumerate(rows):
        params[j, : len(row)] = row
    bumps = (FD_SPOT_REL_BUMP, FD_VOL_BUMP, FD_TIME_BUMP, FD_RATE_BUMP, FD_SIGMA_FLOOR)
    rs = rust_accel.kernels()
    if rs is not None and _FAMILY_NAMES[code] in RUST_FAMILIES:
        return np.asarray(
            rs.exotic_fd_grid(
                code,
                spots,
                taus,
                sigmas,
                params,
                float(rate),
                float(dividend_yield),
                *bumps,
            )
        )
    stencil = gk.fd_grid_parallel if code in _PARALLEL_CODES else gk.fd_grid_serial
    return stencil(
        gk.PRICE_WRAPPERS[code],
        spots,
        taus,
        sigmas,
        params,
        float(rate),
        float(dividend_yield),
        *bumps,
    )


def _native_grid(
    instruments: Sequence[Instrument],
    spots: np.ndarray,
    sigmas: np.ndarray,
    rate: float,
    dividend_yield: float,
) -> np.ndarray | None:
    engine = ExoticAnalyticEngine()
    out = np.zeros((len(spots), len(instruments), gk.N_FIRST_ORDER))
    valid = spots > 0.0
    if not np.any(valid):
        return out
    sub = spots[valid]
    market = MarketEnvironment(
        spot=float(sub[0]), rate=float(rate), dividend_yield=float(dividend_yield)
    )
    for j, (inst, sigma) in enumerate(zip(instruments, sigmas, strict=True)):
        if inst.maturity <= 0.0 or sigma <= 0.0:
            continue
        surface = engine.greeks_surface(inst, GBMModel(sigma=float(sigma)), market, sub)
        if surface is None:
            return None
        for g, key in enumerate(GRID_GREEK_KEYS):
            out[valid, j, g] = surface[key]
    return out


def first_order_greeks_grid(
    instruments: Sequence[Instrument],
    spot_range: np.ndarray,
    sigmas: np.ndarray,
    rate: float,
    dividend_yield: float = 0.0,
) -> np.ndarray | None:
    """First-order Greeks of exotic columns over a spot ladder.

    Parameters
    ----------
    instruments : sequence of Instrument
        One instrument per column, all of one type; its ``maturity`` is the
        column's time to expiry.
    spot_range : np.ndarray
        Spot ladder, shape ``(n,)``. Cells with spot <= 0 stay 0.
    sigmas : np.ndarray
        GBM volatility per column, shape ``(m,)``. Columns with sigma <= 0 or
        maturity <= 0 stay 0.
    rate, dividend_yield : float
        Flat risk-free rate and dividend yield.

    Returns
    -------
    np.ndarray or None
        ``(n, m, 6)`` array ``[price, delta, gamma, vega, theta, rho]`` with
        the bump conventions of ``ExoticAnalyticEngine.greeks`` (vega and rho
        per 1 %, theta per calendar day), or ``None`` when the instrument type
        has no batch path (the caller then keeps its per-cell loop).
    """
    spots = rust_accel.f64(spot_range)
    sig = rust_accel.f64(sigmas)
    if len(instruments) != len(sig):
        raise ValueError("one volatility per instrument column is required")
    if not instruments:
        return np.zeros((len(spots), 0, gk.N_FIRST_ORDER))
    kinds = {type(inst) for inst in instruments}
    if len(kinds) != 1:
        return None
    entry = _FAMILIES.get(kinds.pop())
    if entry is not None:
        code, extract = entry
        rows = [extract(inst) for inst in instruments]
        taus = rust_accel.f64([inst.maturity for inst in instruments])
        return _registry_grid(code, rows, spots, taus, sig, rate, dividend_yield)
    return _native_grid(instruments, spots, sig, rate, dividend_yield)


__all__ = [
    "GRID_GREEK_KEYS",
    "RUST_FAMILIES",
    "first_order_greeks_grid",
    "registry_family",
]

"""
Flat numeric description of a replication note
===============================================

``NoteSpec`` is the single payoff description shared by the Numba reference
kernels, their Rust twin and the JAX payoff. It holds only numbers and NumPy
arrays so that it crosses every language boundary unchanged.

Conventions (binding for every implementation)
----------------------------------------------
- Time grid: ``t_j = j * T / n_steps`` for ``j = 0 .. n_steps``. Step ``j >= 1``
  consumes the normals of column ``j - 1`` (see ``numba_kernels``).
- ``obs_steps[k]`` is the grid index of observation ``k``, mapped to the nearest
  grid point exactly as ``StructuredProductMCEngine._map_obs_to_grid`` does.
- ``obs_df[k] = exp(-rate * t_{obs_steps[k]})``, on the grid time.
- ``coupon_per_obs`` is a **fraction of notional** paid per observation
  (``coupon_rate * period``). The engine pays ``coupon_rate * obs_dt * notional``
  with ``obs_dt`` taken from the grid, which equals this value when observations
  fall on a uniform sub-grid (e.g. 252 steps per year, monthly or quarterly).
- Barriers, ``autocall`` and ``cap`` are levels relative to ``S0``.
- Terminal redemption is discounted with ``exp(-r * T)`` inside the kernels.

Author: Thomas Vaudescal
Created: 2026
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

import numpy as np

from backend.core.structured_product import StructuredProduct
from backend.instruments.structured.products import (
    CapitalProtectedNote,
    PhoenixAutocallable,
    ReverseConvertible,
)
from backend.utils.constants.replication import (
    DECREMENT_MODE_IDS,
    DECREMENT_NONE,
    NOTE_KIND_CAPITAL_PROTECTED,
    NOTE_KIND_PHOENIX,
    NOTE_KIND_REVERSE_CONVERTIBLE,
    TERMSHEET_OBS_TOLERANCE,
)
from backend.utils.constants.time import OBSERVATION_PERIODS
from backend.utils.logging import get_logger

logger = get_logger(__name__)

NoteKind = Literal["phoenix", "reverse_convertible", "capital_protected"]


@dataclass(frozen=True)
class NoteSpec:
    """Flat payoff description of a Phoenix, Reverse Convertible or CPN.

    Attributes
    ----------
    kind_id : int
        0 Phoenix, 1 Reverse Convertible, 2 Capital Protected
        (``backend.utils.constants.replication``).
    notional : float
        Notional amount.
    obs_steps : np.ndarray
        int64 grid indices of the observation dates, strictly increasing.
    obs_df : np.ndarray
        float64 discount factors at the observation dates.
    coupon_per_obs : float
        Coupon per observation as a fraction of notional.
    autocall : float
        Autocall trigger relative to S0 (``inf`` when the note has none).
    coupon_barrier : float
        Coupon barrier relative to S0 (``0`` for an unconditional coupon).
    ki_barrier : float
        Knock-in barrier relative to S0 (``0`` when the note has none).
        Breach means ``S <= ki_barrier * S0``.
    memory : bool
        Unpaid Phoenix coupons accumulate and are paid at the next coupon event.
    ki_every_step : bool
        True: knock-in checked at every grid step (continuous monitoring).
        False: only at the observation dates (discrete monitoring), unless
        ``ki_at_maturity`` is True.
    participation : float
        Upside participation of the CPN.
    cap : float
        CPN performance cap relative to S0 (``inf`` if uncapped).
    protection : float
        CPN capital protection level, as a fraction of notional.
    ki_at_maturity : bool
        True: European knock-in barrier checked only at final maturity ``T``.
    first_call_step : int
        Earliest grid step on which autocall is active (``0`` = from the first
        observation date).
    decrement_mode : int
        0 none (standard underlying), 1 percentage AR decrement (GTR minus
        annual ``decrement_rate``), 2 fixed-point AR decrement (GTR minus
        annual ``decrement_rate * fixing`` points).
    decrement_rate : float
        Annual decrement rate (fraction of level for mode 1, fraction of
        initial fixing for mode 2).
    """

    kind_id: int
    notional: float
    obs_steps: np.ndarray
    obs_df: np.ndarray
    coupon_per_obs: float
    autocall: float
    coupon_barrier: float
    ki_barrier: float
    memory: bool
    ki_every_step: bool
    participation: float
    cap: float
    protection: float
    ki_at_maturity: bool = False
    first_call_step: int = 0
    decrement_mode: int = DECREMENT_NONE
    decrement_rate: float = 0.0


def _obs_grid(
    product: StructuredProduct, n_steps: int, rate: float
) -> tuple[np.ndarray, np.ndarray]:
    """Map the observation schedule to grid indices and discount factors."""
    time_grid = np.linspace(0.0, product.maturity, n_steps + 1)
    obs_times = np.asarray(product.observation_schedule.times, dtype=np.float64)
    idx = np.argmin(np.abs(time_grid[np.newaxis, :] - obs_times[:, np.newaxis]), axis=1)
    if idx.size and int(idx[0]) < 1:
        raise ValueError(
            f"n_steps={n_steps} is too coarse: first observation maps to grid step 0"
        )
    if np.any(np.diff(idx) <= 0):
        raise ValueError(
            f"n_steps={n_steps} is too coarse: two observation dates share a grid step"
        )
    obs_steps = idx.astype(np.int64)
    obs_df = np.exp(-rate * time_grid[obs_steps])
    return obs_steps, obs_df


def note_spec_from_product(
    product: StructuredProduct, n_steps: int, rate: float
) -> NoteSpec:
    """Flatten a supported ``StructuredProduct`` into a ``NoteSpec``.

    Parameters
    ----------
    product : StructuredProduct
        A ``PhoenixAutocallable``, ``ReverseConvertible`` or
        ``CapitalProtectedNote``.
    n_steps : int
        Number of simulation steps over the product's maturity.
    rate : float
        Flat continuously compounded discount rate.

    Returns
    -------
    NoteSpec
    """
    if n_steps < 1:
        raise ValueError(f"n_steps must be >= 1, got {n_steps}")
    obs_steps, obs_df = _obs_grid(product, n_steps, rate)
    dec_mode_str = getattr(product, "decrement_mode", "none")
    if dec_mode_str not in DECREMENT_MODE_IDS:
        raise ValueError(
            f"Unknown decrement_mode '{dec_mode_str}', "
            f"expected one of {list(DECREMENT_MODE_IDS)}"
        )
    dec_mode = DECREMENT_MODE_IDS[dec_mode_str]
    dec_rate = float(getattr(product, "decrement_rate", 0.0)) if dec_mode != DECREMENT_NONE else 0.0

    if isinstance(product, PhoenixAutocallable):
        period = OBSERVATION_PERIODS[product.observation_frequency]
        first_call_time = float(getattr(product, "first_call_time", 0.0))
        if first_call_time > 0.0:
            obs_times = np.asarray(product.observation_schedule.times, dtype=np.float64)
            eligible = np.flatnonzero(obs_times >= first_call_time - TERMSHEET_OBS_TOLERANCE)
            first_call_step = (
                int(obs_steps[eligible[0]]) if eligible.size > 0 else n_steps + 1
            )
        else:
            first_call_step = 0
        return NoteSpec(
            kind_id=NOTE_KIND_PHOENIX,
            notional=float(product.notional),
            obs_steps=obs_steps,
            obs_df=obs_df,
            coupon_per_obs=float(product.coupon_rate * period),
            autocall=float(product.autocall_trigger),
            coupon_barrier=float(product.coupon_barrier),
            ki_barrier=float(product.ki_barrier),
            memory=bool(product.memory_coupon),
            ki_every_step=product.barrier_monitoring == "continuous",
            participation=0.0,
            cap=math.inf,
            protection=0.0,
            ki_at_maturity=product.barrier_monitoring == "maturity",
            first_call_step=first_call_step,
            decrement_mode=dec_mode,
            decrement_rate=dec_rate,
        )
    if isinstance(product, ReverseConvertible):
        period = OBSERVATION_PERIODS[product.observation_frequency]
        return NoteSpec(
            kind_id=NOTE_KIND_REVERSE_CONVERTIBLE,
            notional=float(product.notional),
            obs_steps=obs_steps,
            obs_df=obs_df,
            coupon_per_obs=float(product.coupon_rate * period),
            autocall=math.inf,
            coupon_barrier=0.0,
            ki_barrier=float(product.barrier),
            memory=False,
            ki_every_step=product.barrier_monitoring == "continuous",
            participation=0.0,
            cap=math.inf,
            protection=0.0,
            ki_at_maturity=product.barrier_monitoring == "maturity",
            decrement_mode=dec_mode,
            decrement_rate=dec_rate,
        )
    if isinstance(product, CapitalProtectedNote):
        return NoteSpec(
            kind_id=NOTE_KIND_CAPITAL_PROTECTED,
            notional=float(product.notional),
            obs_steps=obs_steps,
            obs_df=obs_df,
            coupon_per_obs=0.0,
            autocall=math.inf,
            coupon_barrier=0.0,
            ki_barrier=0.0,
            memory=False,
            ki_every_step=False,
            participation=float(product.participation_rate),
            cap=math.inf if product.cap is None else float(product.cap),
            protection=float(product.protection_level),
            decrement_mode=dec_mode,
            decrement_rate=dec_rate,
        )
    raise TypeError(f"Unsupported product for replication: {type(product).__name__}")

"""
Process-wide resources of the replication app
=============================================

Held in ``st.cache_resource``, never ``st.cache_data``: ``pricing`` memoises the
Heston calibration with an ``lru_cache`` keyed on the identity of the
``SyntheticMarket``. A pickled copy (what ``st.cache_data`` returns) would be a
new object on every rerun and would recalibrate each time.

``prewarm()`` runs once per process at startup. It enables JAX float64 and,
when the Numba fallback is active, loads (or compiles) the replication kernels.
The Rust engine needs no warm-up. The Heston calibration and its Jacobian are
left to the first tab that needs them.

Author: Thomas Vaudescal
Created: 2026
"""

from __future__ import annotations

import time

import numpy as np
import streamlit as st

from backend.market.synthetic import SyntheticMarket, make_synthetic_market
from backend.core.interfaces import Model
from backend.utils.logging import get_logger

logger = get_logger(__name__)

__all__ = ["get_market", "get_models", "prewarm"]

_WARM_PATHS = 8
_WARM_STEPS_PER_YEAR = 52


@st.cache_resource(show_spinner=False)
def get_market() -> SyntheticMarket:
    """The synthetic market shared by every session (fixed seed)."""
    return make_synthetic_market()


@st.cache_resource(show_spinner="Calibration des modèles…")
def get_models(T: float) -> dict[str, Model]:
    """GBM and Heston calibrated on ``get_market()`` for a note of maturity ``T``."""
    from streamlit_app.replication.services.pricing import calibrate_models

    return calibrate_models(get_market(), T)


def _warm_numba() -> None:
    from backend.accel.note_spec import note_spec_from_product
    from backend.accel.numba_kernels import (
        book_payoffs_numba,
        delta_hedge_numba,
        price_note_numba,
    )
    from streamlit_app.replication.services.termsheet import PRESETS

    ts = next(iter(PRESETS.values()))
    T, r = ts.maturity, 0.03
    n_steps = max(1, round(_WARM_STEPS_PER_YEAR * T))  # weekly grid
    spec = note_spec_from_product(ts.build_note(), n_steps, r)
    models = (
        ("gbm", np.array([0.2])),
        ("heston", np.array([0.04, 1.5, 0.05, 0.6, -0.7])),
    )
    z = np.zeros((_WARM_PATHS, n_steps))
    for model in models:
        price_note_numba(spec, model, 100.0, r, 0.0, T, n_steps, _WARM_PATHS, 0)
        price_note_numba(
            spec, model, 100.0, r, 0.0, T, n_steps, _WARM_PATHS, 0, antithetic=True
        )
        book_payoffs_numba(
            spec,
            model,
            100.0,
            r,
            0.0,
            T,
            n_steps,
            _WARM_PATHS,
            0,
            np.array([100.0]),
            np.array([n_steps]),
            np.array([True]),
        )
    price_note_numba(spec, models[0], 100.0, r, 0.0, T, n_steps, _WARM_PATHS, 0, z=z)
    delta_hedge_numba(z, T, r, 0.2, 1.0, 1, 0.0, 0.1)


def _prewarm() -> str:
    """Uncached body of ``prewarm``.

    Enables JAX float64 unconditionally (never silently swallowed), then
    performs optional Numba/market warm-up whose failures are logged.
    """
    from backend.accel import ENGINE
    from backend.engines.aad import enable_jax_x64

    enable_jax_x64()
    start = time.perf_counter()
    try:
        if ENGINE == "numba":
            _warm_numba()
        get_market()
    except Exception:  # noqa: BLE001  (warm-up is an optimisation only)
        logger.exception("replication app warm-up failed, continuing without it")
    else:
        logger.info(
            "replication app warm-up: %.2f s (engine %s)",
            time.perf_counter() - start,
            ENGINE,
        )
    return ENGINE


@st.cache_resource(show_spinner="Préparation des moteurs de calcul…")
def prewarm() -> str:
    """Enable JAX x64, warm the Numba kernels if needed, build the market.

    Runs once per process. Errors are logged and swallowed: the tabs then pay
    the compile or build cost on first use. Returns the active engine name
    (``backend.accel.ENGINE``).
    """
    return _prewarm()

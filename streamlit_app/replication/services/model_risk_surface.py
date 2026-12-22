"""
3D model-risk surface ΔV(S, τ) service for the « Pricer » tab
=============================================================

Pure service (no Streamlit) computing where and when calibrated models disagree
across the full ``(Spot % S0, remaining maturity τ)`` domain of any structured
note:

- **Pair mode** (``mode="pair"``): signed difference
  ``ΔV(S, τ) = V_B(S, τ) − V_A(S, τ)`` in % of the notional (e.g. ``Heston − GBM``
  isolates skew and stochastic volatility, ``Bates − Heston`` isolates jumps at
  short remaining maturities, ``NGARCH-Q − Heston`` compares discrete GARCH
  against continuous diffusion).
- **Dispersion mode** (``mode="dispersion"``): unsigned spread
  ``max_m V_m(S, τ) − min_m V_m(S, τ)`` across all active models in Pricer.

All six models are evaluated on the **same daily simulation grid**
(``PRICING_STEPS_PER_YEAR = 252``) via the Rayon-parallel batch kernel
``backend.accel.spot_vol_value_grid`` with:

- identical starting convention (``s0 = spot``, ``fixing = market.spot``,
  ``ki_hit0 = False``), avoiding any step-0 barrier mismatch at ``S = KI``,
- coupled antithetic common random numbers (CRN) sharing the primary asset
  normal shock ``Z_S`` across all six models (plus ``Z_v`` between Heston and
  Bates, and jump draws between Merton and Bates), so Monte-Carlo noise largely
  cancels in ``V_B − V_A``,
- exact agreement with the Pricer tab's headline KPI strip at the corner
  ``(S = 100 %, τ = T)``.

Author: Thomas Vaudescal
Created: 2026
"""

from __future__ import annotations

import dataclasses
import math
import time
from collections.abc import Sequence
from typing import Literal

import numpy as np

from backend.accel import ENGINE, spot_vol_value_grid
from backend.accel.note_spec import note_spec_from_product
from backend.hedging import kernel_model
from backend.market.synthetic import SyntheticMarket
from backend.utils.constants.replication import (
    MODEL_RISK_SURFACE_N_PATHS,
    MODEL_RISK_SURFACE_N_TAUS,
    MODEL_RISK_SURFACE_SEED,
    MODEL_RISK_SURFACE_SPOT_STEP_PCT,
    PRICING_STEPS_PER_YEAR,
)
from backend.utils.logging import get_logger
from streamlit_app.replication.services.models import (
    ALL_MODEL_NAMES as MODEL_NAMES,
)
from streamlit_app.replication.services.models import (
    calibrated_model,
)
from streamlit_app.replication.services.termsheet import TermSheet

logger = get_logger(__name__)

__all__ = [
    "ModelRiskMode",
    "ModelRiskSurface",
    "coupled_normals",
    "default_model_pair",
    "evaluate_model_grid",
    "model_risk_spots_pct",
    "model_risk_surface",
    "model_risk_taus",
]

ModelRiskMode = Literal["pair", "dispersion"]

# Channel indices into the 4-channel coupled master normal array (n_paths, n_steps, 4):
# channel 0 = asset Brownian Z_S (shared by ALL 6 models),
# channel 1 = variance Brownian Z_v (shared by Heston & Bates),
# channels 2, 3 = jump count & jump size (shared by Merton & Bates).
_MODEL_Z_CHANNELS: dict[str, tuple[int, ...]] = {
    "gbm": (0,),
    "heston": (0, 1),
    "merton": (0, 2, 3),
    "bates": (0, 1, 2, 3),
    "heston_nandi": (0,),
    "ngarch_q": (0,),
}


@dataclasses.dataclass(frozen=True)
class ModelRiskSurface:
    """Model-risk surface on a shared ``(τ, Spot % S0)`` grid.

    Attributes
    ----------
    mode : {"pair", "dispersion"}
        ``"pair"`` for signed ``V_B − V_A`` or ``"dispersion"`` for unsigned
        ``max_m V_m − min_m V_m``.
    model_b : str
        Target model in ``"pair"`` mode (empty string in ``"dispersion"`` mode).
    model_a : str
        Reference model in ``"pair"`` mode (empty string in ``"dispersion"`` mode).
    models : tuple[str, ...]
        Ordered models evaluated in ``values_by_model``.
    spots_pct : np.ndarray
        Spot axis in % of fixing ``S0``, shape ``(n_spot,)``, always containing 100.
    taus : np.ndarray
        Remaining maturities in years, strictly increasing, shape ``(n_tau,)``,
        ending at exact contract maturity ``T``.
    diff : np.ndarray
        Plotted surface in % of notional, shape ``(n_tau, n_spot)``.
    values_by_model : dict[str, np.ndarray]
        Per-model discounted value surfaces in % of notional, shape ``(n_tau, n_spot)``.
    n_paths : int
        Antithetic coupled paths per grid node.
    steps_per_year : int
        Daily grid resolution (252) shared by all six models.
    engine : str
        Active acceleration engine (``"rust"`` or ``"numba"``).
    elapsed_s : float
        Wall-clock computation time in seconds.
    """

    mode: ModelRiskMode
    model_b: str
    model_a: str
    models: tuple[str, ...]
    spots_pct: np.ndarray
    taus: np.ndarray
    diff: np.ndarray
    values_by_model: dict[str, np.ndarray]
    n_paths: int
    steps_per_year: int
    engine: str
    elapsed_s: float = 0.0


def default_model_pair(models: Sequence[str]) -> tuple[str, str]:
    """Return the default ``(model_b, model_a)`` comparison pair from ``models``.

    Prefers ``("Heston", "GBM")`` whenever both are selected (isolating skew and
    stochastic volatility against flat Black-Scholes), otherwise pairs the second
    and first distinct models.
    """
    unique = tuple(dict.fromkeys(models))
    if len(unique) < 2:
        raise ValueError("Il faut au moins deux modèles distincts pour comparer.")
    if "Heston" in unique and "GBM" in unique:
        return ("Heston", "GBM")
    return (unique[1], unique[0])


def model_risk_spots_pct(ts: TermSheet) -> np.ndarray:
    """Product-aware spot grid (% of ``S0``) covering barriers, autocall and cap.

    Always contains ``100.0`` exactly so the ``(S0, T)`` point priced in the
    Pricer KPI strip sits on an exact grid node.
    """
    if ts.kind == "capital_protected":
        lo = 50.0
        hi = 150.0
        if ts.cap is not None:
            hi = max(hi, math.ceil((100.0 * float(ts.cap) + 20.0) / 5.0) * 5.0)
    else:
        ki_pct = 100.0 * float(ts.ki_barrier)
        lo = min(45.0, max(20.0, math.floor((ki_pct - 15.0) / 5.0) * 5.0))
        hi = 130.0
        if ts.kind == "phoenix":
            ac_pct = 100.0 * float(ts.autocall_trigger)
            hi = max(hi, math.ceil((ac_pct + 20.0) / 5.0) * 5.0)
    step = MODEL_RISK_SURFACE_SPOT_STEP_PCT
    if (hi - lo) / step > 40.0:
        step = 5.0
    n_pts = round((hi - lo) / step) + 1
    grid = np.round(np.linspace(lo, hi, n_pts), 6)
    if not np.any(np.isclose(grid, 100.0)):
        grid = np.sort(np.append(grid, 100.0))
    return grid


def model_risk_taus(
    maturity: float,
    n_steps: int,
    max_taus: int = MODEL_RISK_SURFACE_N_TAUS,
) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(elapsed_steps, taus)`` on the daily grid, ending at exact ``T``.

    ``taus`` is strictly increasing from roughly one trading week (``5 / 252``)
    up to the full maturity ``T`` (``elapsed = 0``), so both short-maturity
    jump/barrier cliffs and inception ``t = 0`` are resolved cleanly.
    """
    if n_steps < 1:
        raise ValueError("n_steps must be >= 1")
    min_k = min(5, n_steps)
    n_nodes = max(2, min(int(max_taus), n_steps - min_k + 1))
    ks = np.unique(np.round(np.linspace(min_k, n_steps, n_nodes)).astype(np.int64))
    if ks[-1] != n_steps:
        ks = np.append(ks, n_steps)
    elapsed = (n_steps - ks).astype(np.int64)
    dt = float(maturity) / n_steps
    taus = ks.astype(np.float64) * dt
    taus[-1] = float(maturity)
    return elapsed, taus


def coupled_normals(n_paths: int, n_steps: int, seed: int) -> np.ndarray:
    """Antithetic 4-channel normal draws of shape ``(n_even, n_steps, 4)``.

    Channel 0 is shared as the primary asset shock across every model so
    Monte-Carlo variance cancels sharply in ``V_B(S, τ) − V_A(S, τ)``.
    """
    half_n = max(1, int(n_paths) // 2)
    half = np.random.default_rng(int(seed)).standard_normal((half_n, n_steps, 4))
    return np.concatenate([half, -half], axis=0)


def evaluate_model_grid(
    ts: TermSheet,
    market: SyntheticMarket,
    model_name: str,
    spots_pct: np.ndarray,
    elapsed_steps: np.ndarray,
    z_master: np.ndarray,
    *,
    seed: int = MODEL_RISK_SURFACE_SEED,
) -> np.ndarray:
    """Evaluate one calibrated model's ``V(τ, S)`` grid (% of notional)."""
    if model_name not in MODEL_NAMES:
        raise ValueError(
            f"Modèle inconnu «\u00a0{model_name}\u00a0» (valeurs admises\u202f: "
            f"{', '.join(MODEL_NAMES)})."
        )
    T = float(ts.maturity)
    n_steps = int(z_master.shape[1])
    n_paths = int(z_master.shape[0])
    spec = note_spec_from_product(ts.build_note(), n_steps, market.rate)
    km_name, params = kernel_model(calibrated_model(model_name, market, T=T))
    cols = _MODEL_Z_CHANNELS[km_name]
    z_model = np.ascontiguousarray(
        z_master[:, :, cols].reshape(n_paths, n_steps * len(cols)),
        dtype=np.float64,
    )
    spots_abs = np.ascontiguousarray(
        (spots_pct / 100.0) * float(market.spot), dtype=np.float64
    )
    missed = np.zeros(elapsed_steps.size, dtype=np.int64)
    raw = spot_vol_value_grid(
        spec,
        km_name,
        np.ascontiguousarray(params[None, :], dtype=np.float64),
        spots_abs,
        elapsed_steps,
        missed,
        float(market.rate),
        float(market.dividend_yield),
        T,
        n_steps,
        n_paths,
        int(seed),
        z=z_model,
        antithetic=False,
        fixing=float(market.spot),
        ki_hit0=False,
    )[:, 0, :]
    return (100.0 / float(ts.notional)) * raw


def model_risk_surface(
    ts: TermSheet,
    market: SyntheticMarket,
    models: Sequence[str],
    *,
    mode: ModelRiskMode = "pair",
    model_b: str | None = None,
    model_a: str | None = None,
    n_paths: int = MODEL_RISK_SURFACE_N_PATHS,
    seed: int = MODEL_RISK_SURFACE_SEED,
    max_taus: int = MODEL_RISK_SURFACE_N_TAUS,
    precomputed: dict[str, np.ndarray] | None = None,
) -> ModelRiskSurface:
    """Build the 3D model-risk surface on ``(τ, Spot % S0)`` for ``ts``.

    Parameters
    ----------
    models
        Models active in the Pricer tab (at least two distinct models).
    mode
        ``"pair"`` for signed ``V_B − V_A`` or ``"dispersion"`` for unsigned
        ``max_m V_m − min_m V_m`` across ``models``.
    model_b, model_a
        Explicit pair when ``mode == "pair"``; defaults to ``default_model_pair``.
    precomputed
        Optional mapping ``model -> V(τ, S)`` already computed on the exact same
        grid/seed (used by the Streamlit cache to make pair switches instant).
    """
    if mode not in ("pair", "dispersion"):
        raise ValueError(f"Mode inconnu {mode!r} (attendu 'pair' ou 'dispersion').")
    unique_models = tuple(dict.fromkeys(models))
    for m in unique_models:
        if m not in MODEL_NAMES:
            raise ValueError(
                f"Modèle inconnu «\u00a0{m}\u00a0» (valeurs admises\u202f: "
                f"{', '.join(MODEL_NAMES)})."
            )
    if len(unique_models) < 2:
        raise ValueError("Il faut au moins deux modèles distincts pour comparer.")

    start = time.perf_counter()
    if mode == "pair":
        def_b, def_a = default_model_pair(unique_models)
        mb = def_b if model_b is None else model_b
        ma = def_a if model_a is None else model_a
        for m in (mb, ma):
            if m not in MODEL_NAMES:
                raise ValueError(
                    f"Modèle inconnu «\u00a0{m}\u00a0» (valeurs admises\u202f: "
                    f"{', '.join(MODEL_NAMES)})."
                )
        if mb == ma:
            raise ValueError("Les deux modèles comparés doivent être distincts.")
        needed = (ma, mb)
    else:
        mb, ma = "", ""
        needed = unique_models

    T = float(ts.maturity)
    n_steps = max(1, round(PRICING_STEPS_PER_YEAR * T))
    spots_pct = model_risk_spots_pct(ts)
    elapsed_steps, taus = model_risk_taus(T, n_steps, max_taus=max_taus)
    n_even = max(2, int(n_paths) - int(n_paths) % 2)

    values_by_model: dict[str, np.ndarray] = {}
    missing = [m for m in needed if precomputed is None or m not in precomputed]
    z_master = coupled_normals(n_even, n_steps, seed) if missing else None
    for m in needed:
        if precomputed is not None and m in precomputed:
            values_by_model[m] = np.asarray(precomputed[m], dtype=np.float64)
        else:
            assert z_master is not None
            values_by_model[m] = evaluate_model_grid(
                ts,
                market,
                m,
                spots_pct,
                elapsed_steps,
                z_master,
                seed=seed,
            )

    if mode == "pair":
        diff = values_by_model[mb] - values_by_model[ma]
        used_models: tuple[str, ...] = (ma, mb)
    else:
        stack = np.stack([values_by_model[m] for m in unique_models], axis=0)
        diff = np.max(stack, axis=0) - np.min(stack, axis=0)
        used_models = unique_models

    elapsed_s = time.perf_counter() - start
    logger.debug(
        "model_risk_surface %s (%s, %s): %dx%d on %d paths (%s) in %.3f s",
        ts.kind,
        mode,
        f"{mb}-{ma}" if mode == "pair" else f"{len(used_models)}m",
        taus.size,
        spots_pct.size,
        n_even,
        ENGINE,
        elapsed_s,
    )
    return ModelRiskSurface(
        mode=mode,
        model_b=mb,
        model_a=ma,
        models=used_models,
        spots_pct=spots_pct,
        taus=taus,
        diff=diff,
        values_by_model=values_by_model,
        n_paths=n_even,
        steps_per_year=PRICING_STEPS_PER_YEAR,
        engine=ENGINE,
        elapsed_s=elapsed_s,
    )

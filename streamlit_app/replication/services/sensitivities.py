"""
Sensitivities service of the replication app
============================================

Pure service (no Streamlit): Greeks and bucketed vega of a ``TermSheet`` under
the six models of ``pricing.MODEL_NAMES``, by AAD (JAX) under GBM and Heston,
by finite differences on the pricing kernels under Merton, Bates,
Heston-Nandi and NGARCH-Q (``_sens_kernel``), with their Monte-Carlo standard errors and
a method tag per Greek, plus the two teaching tables of the "Mesurer" tab (AAD
against finite differences, the digital scene).

Not every Greek is AAD. ``Sensitivities.methods`` says how each one is
obtained, with labels from a fixed vocabulary (``METHOD_LABELS``):

- GBM: delta, vega, rho and ``bucket_vega`` by AAD, gamma by central
  differences of the AAD delta on common normals, theta from the pricing PDE.
- Heston: delta and rho combine AAD (spot, rate) with ``dV/dtheta`` by central
  differences on common normals (CRN) and the implicit-diff calibration
  Jacobian. Vega and ``bucket_vega`` are the CRN ``dV/dtheta`` through that
  Jacobian. Gamma and theta as under GBM.
- Merton, Bates, Heston-Nandi (``_sens_kernel``): every Greek by central
  differences of the kernel on common normals, the exact payoff (no
  smoothing, ``eps`` unused). Vega, ``bucket_vega``, and the recalibration
  part of delta and rho go through a Gauss-Newton calibration Jacobian of
  closed-form prices, ``bucket_vega`` of shape ``(n_T, n_K)`` as under
  Heston. Gamma and theta at fixed parameters, theta over one trading day.
- NGARCH-Q: the same finite differences, but no closed form to build its
  Jacobian: ``bucket_vega`` is the single parallel vega (shape ``(1,)``,
  ``parallel_vega_only``, ``vega_note``), delta and rho at fixed parameters.

Greeks and units
----------------
``greeks`` holds ``delta`` (per unit of spot), ``gamma``, ``vega`` (per 1.00
of implied vol, a parallel shift of the vols the model is fitted to, equal to
``bucket_vega.sum()``), ``rho`` (per 1.00 of rate, every cash flow
rediscounted) and ``theta`` (per year of calendar time, from the pricing PDE).
The note's initial fixing stays at the market spot when the spot moves.

- **GBM** (``_sens_gbm``): ``jax.value_and_grad`` through
  ``gbm_term_paths_jax`` with one **forward** vol per interval between market
  maturities, up to the note maturity (« vol forward par intervalle », see
  ``_sens_gbm``). ``bucket_vega[b] = dV/dsigma_b`` has shape ``(n_T,)``, zero
  beyond the note maturity.
- **Heston** (``_sens_heston``): the derivative of ``pipeline_greeks``
  (``market IVs -> calibration -> note``) split by the chain rule into a
  per-market calibration Jacobian (implicit differentiation by AAD, cached)
  and per-note partials: ``dV/dS``, ``dV/dr``, ``dV/dq`` by AAD on the normals
  of ``make_heston_exotic_pricer``, ``dV/dtheta`` (5 parameters) by central
  differences on the same normals, because the pathwise derivative of the
  full-truncation scheme w.r.t. the Heston parameters has heavy tails (see
  ``_sens_heston``). ``bucket_vega = dV/d market_ivs``, shape ``(n_T, n_K)``.
  Delta and rho include the recalibration, gamma and theta are at fixed
  calibrated parameters.

``bucket_rank``
---------------
How many independent directions of the vol surface the model can react to:

- Heston: the numerical rank of the ``(5, n_quotes)`` Jacobian
  ``dtheta*/d market_ivs`` of the calibrated parameters (singular values above
  ``1e-8`` times the largest). It is at most 5, whatever the note: every bucket
  vector the model produces, note or vanilla, lies in its row space. This is
  what limits the hedgeable directions ("le modèle ne voit que N directions de
  la surface").
- GBM: the number of maturity buckets with a non-zero vega (same relative
  threshold).

Discontinuous payoffs
---------------------
Coupon, autocall and knock-in indicators are sigmoids of width ``eps``
(performance units, default ``SENS_SMOOTHING_EPS = 0.01``), see
``backend.engines.aad.note_payoffs``.

Standard errors
---------------
The normals are split into ``SENS_SE_BLOCKS`` equal blocks evaluated in one
``vmap``: every scalar Greek is computed block by block and ``greeks_se`` is
its batch-means SE. Under GBM ``bucket_se`` is the batch-means SE of each
bucket. Under Heston it propagates the ``5 x 5`` covariance ``Sigma`` of the
block estimates of ``dV/dtheta`` through the Jacobian,
``Var(bucket_i) = J_i Sigma J_i^T``. No extra simulation is needed.

Monte-Carlo size
----------------
``SENS_N_PATHS = 20 000`` paths on ``SENS_STEPS_PER_YEAR = 48`` steps a year
(a 3-year note: 20 000 x 144), fixed normals shared by every bump. This is
what fits the 1.5 s budget on 2 threads: under Heston a call is three AAD
gradients (base, spot +-) and one batch of 15 forward pricings (parameter and
cross bumps), 0.85 s for the 5-year CPN. The standard error of the value is
about ``sqrt(100 000 / 20 000) = 2.2`` times that of the 100 000-path price.
Bumps share the normals. Over seeds the GBM forward buckets of the Phoenix
spread by about 5 %, the Heston buckets by about 20 % (median), see
``bucket_se``. The
grid is coarser than the 252/yr pricing grid: a continuously monitored
knock-in is checked 48 times a year here. Compiled Greeks functions are
cached per note structure (``SpecShape``: kind, observation grid, memory,
monitoring) and MC configuration, the note's numbers being jit arguments, so
a new coupon or barrier reuses them. The Heston calibration Jacobian is cached
per market.

Author: Thomas Vaudescal
Created: 2026
"""

from __future__ import annotations

import math
import time
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol

import numpy as np
import pandas as pd

from backend.accel import price_note_spot_ladder
from backend.accel.note_spec import note_spec_from_product
from backend.hedging import vol_shifted
from backend.hedging.backtest import grid_steps, kernel_model
from backend.hedging.optimizer import HedgeInstrument
from backend.market.synthetic import SyntheticMarket
from backend.utils.constants.replication import (
    SENS_N_PATHS,
    SENS_SEED,
    SENS_SMOOTHING_EPS,
    SENS_SPOT_BUMP_REL,
    SURFACE_N_PATHS,
)
from backend.utils.logging import get_logger
from backend.utils.math.greeks_first_order import bs_vega
from streamlit_app.replication.services import _sens_gbm, _sens_heston, _sens_kernel
from streamlit_app.replication.services._sens_common import (
    METHOD_AAD,
    METHOD_FD_OF_AAD,
    METHOD_HESTON_TOTAL,
    METHOD_HESTON_VEGA,
    METHOD_KERNEL_FD,
    METHOD_KERNEL_PARALLEL,
    METHOD_KERNEL_TOTAL,
    METHOD_KERNEL_VEGA,
    METHOD_LABELS,
    METHOD_PDE,
    numerical_rank,
)
from streamlit_app.replication.services._sens_digital import digital_deltas
from streamlit_app.replication.services.models import calibrated_model
from streamlit_app.replication.services.pricing import MODEL_NAMES
from streamlit_app.replication.services.termsheet import TermSheet

logger = get_logger(__name__)

__all__ = [
    "GREEK_NAMES",
    "METHOD_LABELS",
    "HedgeInstrumentLike",
    "Sensitivities",
    "SpotGreeksProfile",
    "aad_vs_fd_benchmark",
    "compute",
    "digital_scene",
    "instrument_bucket_vega",
    "spot_greeks_profile",
]

GREEK_NAMES: tuple[str, ...] = ("delta", "gamma", "vega", "rho", "theta")

_METHODS: dict[str, dict[str, str]] = {
    "GBM": {
        "delta": METHOD_AAD,
        "gamma": METHOD_FD_OF_AAD,
        "vega": METHOD_AAD,
        "rho": METHOD_AAD,
        "theta": METHOD_PDE,
        "bucket_vega": METHOD_AAD,
    },
    "Heston": {
        "delta": METHOD_HESTON_TOTAL,
        "gamma": METHOD_FD_OF_AAD,
        "vega": METHOD_HESTON_VEGA,
        "rho": METHOD_HESTON_TOTAL,
        "theta": METHOD_PDE,
        "bucket_vega": METHOD_HESTON_VEGA,
    },
    **{
        name: {
            "delta": METHOD_KERNEL_TOTAL,
            "gamma": METHOD_KERNEL_FD,
            "vega": METHOD_KERNEL_VEGA,
            "rho": METHOD_KERNEL_TOTAL,
            "theta": METHOD_KERNEL_FD,
            "bucket_vega": METHOD_KERNEL_VEGA,
        }
        for name in _sens_kernel.JACOBIAN_MODELS
    },
    "NGARCH-Q": {
        "delta": METHOD_KERNEL_FD,
        "gamma": METHOD_KERNEL_FD,
        "vega": METHOD_KERNEL_PARALLEL,
        "rho": METHOD_KERNEL_FD,
        "theta": METHOD_KERNEL_FD,
        "bucket_vega": METHOD_KERNEL_PARALLEL,
    },
}

# Sensitivities.vega_note of a model without bucketed vega.
_PARALLEL_VEGA_NOTE = (
    "NGARCH-Q n’a pas de fonction caractéristique : son vega est la réponse à "
    "un choc de vol parallèle, sans découpage par bucket de la surface."
)


@dataclass(frozen=True)
class Sensitivities:
    """Greeks and bucketed vega of a note (see the module docstring for units).

    Attributes
    ----------
    greeks : dict[str, float]
        ``GREEK_NAMES``.
    bucket_vega : np.ndarray
        ``(n_T, n_K)`` under Heston (``dV/d market_ivs``), ``(n_T,)`` under GBM.
        ``greeks["vega"]`` is its sum.
    bucket_rank : int
        Directions of the surface the model sees (module docstring).
    elapsed_s : float
        Wall time of ``compute``.
    methods : dict[str, str]
        How each Greek is obtained, keys of ``greeks`` plus ``"bucket_vega"``,
        values in ``METHOD_LABELS``.
    bucket_se : np.ndarray
        Monte-Carlo standard error of each bucket, shape of ``bucket_vega``.
    greeks_se : dict[str, float]
        Monte-Carlo standard error of each Greek (batch means).
    parallel_vega_only : bool
        True when the model has no bucketed vega (NGARCH-Q): ``bucket_vega``
        then holds the single parallel vega, shape ``(1,)``.
    vega_note : str
        French sentence for display when ``parallel_vega_only``, else empty.
    """

    greeks: dict[str, float]
    bucket_vega: np.ndarray
    bucket_rank: int
    elapsed_s: float
    methods: dict[str, str]
    bucket_se: np.ndarray
    greeks_se: dict[str, float]
    parallel_vega_only: bool = False
    vega_note: str = ""


class HedgeInstrumentLike(Protocol):
    """A European vanilla on the underlying (absolute strike, years)."""

    @property
    def strike(self) -> float: ...

    @property
    def maturity(self) -> float: ...

    @property
    def is_call(self) -> bool: ...


def _check_model(model_name: str) -> None:
    if model_name not in MODEL_NAMES:
        raise ValueError(
            f"Modèle inconnu « {model_name} » (valeurs admises : "
            f"{', '.join(MODEL_NAMES)})."
        )


def compute(
    ts: TermSheet,
    market: SyntheticMarket,
    model_name: str,
    *,
    eps: float = SENS_SMOOTHING_EPS,
    n_paths: int = SENS_N_PATHS,
    seed: int = SENS_SEED,
) -> Sensitivities:
    """Greeks, bucketed vega and their standard errors (methods: module docstring).

    Parameters
    ----------
    ts : TermSheet
        A valid term sheet.
    market : SyntheticMarket
        Spot, rate, dividend yield and the surface the models are fitted to.
    model_name : str
        One of ``MODEL_NAMES``.
    eps : float
        Smoothing width of the payoff indicators (performance units). GBM and
        Heston only: the kernel models price the exact payoff.
    n_paths, seed : int
        Monte-Carlo size and seed (the same normals for every bump).
    """
    _check_model(model_name)
    start = time.perf_counter()
    res: _sens_gbm.GbmGreeks | _sens_heston.HestonGreeks | _sens_kernel.KernelGreeks
    parallel = False
    if model_name == "GBM":
        problem = _sens_gbm.gbm_problem(ts, market, eps, n_paths, seed)
        res = _sens_gbm.gbm_greeks(problem, market, SENS_SPOT_BUMP_REL)
        rank = numerical_rank(np.diag(res.bucket))  # non-zero buckets
    elif model_name == "Heston":
        heston = _sens_heston.heston_greeks(ts, market, eps, n_paths, seed)
        res, rank = heston, heston.rank
    else:
        kernel = _sens_kernel.kernel_greeks(ts, market, model_name, n_paths, seed)
        res, rank, parallel = kernel, kernel.rank, kernel.parallel_only
    elapsed = time.perf_counter() - start
    logger.debug("%s %s Greeks in %.3f s: %s", ts.kind, model_name, elapsed, res.greeks)
    return Sensitivities(
        greeks=res.greeks,
        bucket_vega=res.bucket,
        bucket_rank=rank,
        elapsed_s=elapsed,
        methods=dict(_METHODS[model_name]),
        bucket_se=res.bucket_se,
        greeks_se=res.greeks_se,
        parallel_vega_only=parallel,
        vega_note=_PARALLEL_VEGA_NOTE if parallel else "",
    )


def instrument_bucket_vega(
    market: SyntheticMarket,
    model_name: str,
    instruments: Sequence[HedgeInstrumentLike],
    *,
    gbm_sigma: float | None = None,
) -> np.ndarray:
    """Bucketed vega of vanillas, in the layout of ``Sensitivities.bucket_vega`` flattened.

    Heston: ``d price / d market_ivs`` of the COS price through the same
    calibration Jacobian as the note, shape ``(n_instruments, n_T * n_K)``.
    GBM: forward-vol buckets like the note's, shape ``(n_instruments, n_T)``.
    A vanilla expiring at ``T_j`` has ``sigma_T^2 T_j = sum_k sigma_k^2 dt_k``,
    so its Black-Scholes vega (per 1.00 of vol) spreads over the buckets up to
    ``T_j`` with ``dsigma_T / dsigma_k = sigma_k dt_k / (sigma_T T_j)``,
    ``vega dt_k / T_j`` for flat vols, and the buckets after ``T_j`` are zero.
    The vol is ``gbm_sigma`` (pass the note's GBM vol to price the book in one
    model), else the ATM vol at the instrument's maturity.
    Merton, Bates, Heston-Nandi: ``d price / d market_ivs`` of closed-form
    prices through their Gauss-Newton calibration Jacobian, shape
    ``(n_instruments, n_T * n_K)`` (``_sens_kernel``). NGARCH-Q: the parallel
    vega of each vanilla, shape ``(n_instruments, 1)``, as its note.
    """
    _check_model(model_name)
    instruments = list(instruments)
    if model_name in _sens_kernel.JACOBIAN_MODELS:
        return _sens_kernel.vanilla_bucket_vega(
            model_name,
            market,
            [i.strike for i in instruments],
            [i.maturity for i in instruments],
        )
    if model_name == "NGARCH-Q":
        if not instruments:
            return np.zeros((0, 1))
        vanillas = [
            HedgeInstrument(i.strike, i.maturity, i.is_call, 0.0, 0.0)
            for i in instruments
        ]
        return _sens_kernel.instrument_parallel_vega(market, vanillas)
    if model_name == "Heston":
        if not instruments:
            return np.zeros((0, market.ivs.size))
        return _sens_heston.vanilla_bucket_vega(
            market,
            [i.strike for i in instruments],
            [i.maturity for i in instruments],
            [i.is_call for i in instruments],
        )
    out = np.zeros((len(instruments), market.maturities.size))
    for row, inst in enumerate(instruments):
        sigma = gbm_sigma if gbm_sigma is not None else market.atm_vol(inst.maturity)
        vega = 100.0 * bs_vega(  # bs_vega is per vol point
            market.spot,
            inst.strike,
            inst.maturity,
            market.rate,
            sigma,
            market.dividend_yield,
        )
        out[row] = _sens_gbm.vanilla_forward_buckets(market, inst.maturity, vega, sigma)
    return out


def aad_vs_fd_benchmark(
    ts: TermSheet,
    market: SyntheticMarket,
    n_buckets: Sequence[int] = (1, 4, 12, 26, 52),
    *,
    n_paths: int = SENS_N_PATHS,
    eps: float = SENS_SMOOTHING_EPS,
    seed: int = SENS_SEED,
) -> pd.DataFrame:
    """Time of the bucketed vega by AAD and by finite differences, against the buckets.

    GBM at the ATM vol of the note maturity, ``n_buckets`` equal-width
    forward-vol buckets on a 52-per-year grid, the same normals on both sides.
    AAD: one ``jax.grad`` of the smoothed payoff (compiled beforehand, best of
    ``SENS_BENCH_REPEATS``). Finite differences: two ``backend.accel``
    pricings per bucket of the exact payoff (central bump
    ``SENS_BENCH_VOL_BUMP``). The engine takes one vol, so a bucket is bumped by
    rescaling its normals. ``max_abs_diff`` compares the AAD vector with central
    differences of the same smoothed payoff on the same normals (bump
    ``SENS_BENCH_SMOOTH_FD_BUMP``): it holds truncation and rounding only, no
    Monte-Carlo noise and no smoothing bias.

    Columns ``n_buckets``, ``aad_s``, ``fd_s``, ``ratio`` (``fd_s / aad_s``),
    ``max_abs_diff``.
    """
    return _sens_gbm.aad_vs_fd(ts, market, n_buckets, n_paths, eps, seed)


def digital_scene(eps_values: Sequence[float]) -> pd.DataFrame:
    """Delta of a digital call: naive AAD, smoothed, Vibrato, finite differences.

    Columns ``method`` (``"naïf"``, ``"lissé"``, ``"vibrato"``,
    ``"différences finies"``), ``eps`` (the smoothing width of the ``lissé``
    rows, NaN elsewhere), ``value``, ``std_error``. See ``_sens_digital``.
    """
    return digital_deltas(eps_values)


@dataclass(frozen=True)
class SpotGreeksProfile:
    """Spot profile of note value, Delta, Gamma and Vega over ``S / S0`` (%)."""

    spots_pct: np.ndarray
    values: np.ndarray
    delta: np.ndarray
    gamma: np.ndarray
    vega: np.ndarray
    model: str
    n_paths: int
    notional: float = 100.0


def spot_greeks_profile(
    ts: TermSheet,
    market: SyntheticMarket,
    model_name: str,
    *,
    spots_pct: Sequence[float] | np.ndarray | None = None,
    n_paths: int = SURFACE_N_PATHS,
    seed: int = SENS_SEED,
    spot_bump_rel: float = 0.02,
    vol_bump: float = 0.01,
) -> SpotGreeksProfile:
    """Delta(S), Gamma(S) and Vega(S) across spot levels via ``backend.accel.price_note``.

    Evaluates all six models on ``grid_steps(T)`` with ``fixing=market.spot``
    and ``antithetic=True`` using central finite differences in spot and
    parallel-shifted volatility (``vol_shifted``).
    """
    _check_model(model_name)
    spots = (
        np.linspace(50.0, 130.0, 33)
        if spots_pct is None
        else np.asarray(spots_pct, dtype=np.float64)
    )
    n_even = max(2, int(n_paths) - int(n_paths) % 2)
    T = float(ts.maturity)
    n_steps = grid_steps(T)
    spec = note_spec_from_product(ts.build_note(), n_steps, market.rate)
    model = calibrated_model(model_name, market, T=T)
    km = kernel_model(model)
    km_up = kernel_model(vol_shifted(model, float(vol_bump), ref_maturity=T))
    km_dn = kernel_model(vol_shifted(model, -float(vol_bump), ref_maturity=T))
    r = float(market.rate)
    q = float(market.dividend_yield)
    s_fix = float(market.spot)
    h_s = float(spot_bump_rel) * s_fix

    spot_arr = np.maximum((spots / 100.0) * s_fix, 1e-4)
    h_effs = np.minimum(h_s, 0.5 * spot_arr)
    n = spots.size

    # Avoid stepping across the step-0 continuous knock-in discontinuity: use a
    # one-sided 3-point stencil on the same side of ki_level instead of straddling it.
    has_cont_ki = bool(spec.ki_every_step) and ts.kind != "capital_protected"
    ki_level = float(spec.ki_barrier) * s_fix if has_cont_ki else -math.inf
    s0_pts = spot_arr - h_effs
    s1_pts = spot_arr.copy()
    s2_pts = spot_arr + h_effs
    modes = np.zeros(n, dtype=np.int8)  # 0 = central, +1 = forward, -1 = backward
    if has_cont_ki:
        fwd = (spot_arr > ki_level + 1e-9) & (s0_pts <= ki_level + 1e-9)
        bwd = (spot_arr <= ki_level + 1e-9) & (s2_pts > ki_level + 1e-9)
        if np.any(fwd):
            modes[fwd] = 1
            s0_pts[fwd] = spot_arr[fwd]
            s1_pts[fwd] = spot_arr[fwd] + h_effs[fwd]
            s2_pts[fwd] = spot_arr[fwd] + 2.0 * h_effs[fwd]
        if np.any(bwd):
            modes[bwd] = -1
            h_effs[bwd] = np.minimum(h_effs[bwd], 0.25 * spot_arr[bwd])
            s0_pts[bwd] = spot_arr[bwd] - 2.0 * h_effs[bwd]
            s1_pts[bwd] = spot_arr[bwd] - h_effs[bwd]
            s2_pts[bwd] = spot_arr[bwd]

    all_spots = np.concatenate([s0_pts, s1_pts, s2_pts])
    m_base, _ = price_note_spot_ladder(
        spec,
        km,
        all_spots,
        r,
        q,
        T,
        n_steps,
        n_even,
        seed,
        antithetic=True,
        fixing=s_fix,
    )
    v0 = m_base[:n]
    v1 = m_base[n : 2 * n]
    v2 = m_base[2 * n : 3 * n]
    values = np.where(modes == 1, v0, np.where(modes == -1, v2, v1))
    delta = np.where(
        modes == 1,
        (-3.0 * v0 + 4.0 * v1 - v2) / (2.0 * h_effs),
        np.where(
            modes == -1,
            (v0 - 4.0 * v1 + 3.0 * v2) / (2.0 * h_effs),
            (v2 - v0) / (2.0 * h_effs),
        ),
    )
    gamma = (v2 - 2.0 * v1 + v0) / (h_effs * h_effs)
    vu, _ = price_note_spot_ladder(
        spec,
        km_up,
        spot_arr,
        r,
        q,
        T,
        n_steps,
        n_even,
        seed,
        antithetic=True,
        fixing=s_fix,
    )
    vd, _ = price_note_spot_ladder(
        spec,
        km_dn,
        spot_arr,
        r,
        q,
        T,
        n_steps,
        n_even,
        seed,
        antithetic=True,
        fixing=s_fix,
    )
    vega = (vu - vd) / (2.0 * float(vol_bump))

    return SpotGreeksProfile(
        spots_pct=spots,
        values=values,
        delta=delta,
        gamma=gamma,
        vega=vega,
        model=model_name,
        n_paths=n_even,
        notional=float(ts.notional),
    )

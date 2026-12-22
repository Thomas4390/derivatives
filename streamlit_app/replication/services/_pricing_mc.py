"""
Monte-Carlo sampling and estimators of the pricing service
==========================================================

``simulate`` runs one or several ``NoteSpec`` on **the same** normals through the
active accelerated engine (``backend.accel``, Rust or Numba) and returns per-path
outcomes. ``estimate`` turns a per-path quantity into a price and a standard error.

Normals
-------
- No variance reduction: ``z=None`` and a fixed seed. The engine derives one
  stream per path from the seed, so every call sees the same normals: ``price``
  at the coupon ``fair_coupon`` returns hits its target. This also holds for
  ``control_variate`` alone, which needs no special normals.
- ``antithetic``: drawn inside the kernel (``antithetic=True``, ``z=None``):
  paths ``2k`` and ``2k + 1`` share the stream of pair ``k``, the odd path
  takes the negated normals. Pairs are the sampling units. An odd request
  drops one path.
- ``sobol``: ``PRICING_SOBOL_REPLICATES`` independent Owen scrambles of a
  Sobol' sequence of dimension ``n_steps * normals_per_step``, mapped through the
  inverse normal CDF and passed as explicit ``z``. Dimension ``k`` drives step
  ``k // normals_per_step`` (no Brownian bridge, so the late steps get the weak
  high dimensions). The path count is floored to the largest power of two not
  above the request (never rounded up), split evenly between the replicates.
  The replicate means are the sampling units. With ``antithetic`` too, each
  replicate is half Sobol' points and half their mirror.
- Sobol' normals are drawn and priced in chunks of at most
  ``PRICING_CHUNK_BYTES``. Drawing them costs a Python-side transform per
  dimension and path, reported separately as ``sampling_s``.

Control variate
---------------
The control is the underlying at the note's stop date, carried at the
dividend-adjusted rate: ``X = S_tau exp(-(r - q) tau)`` with ``tau`` the autocall
date or the maturity (``NotePaths.s_stop`` and ``stop_step``). ``S_t e^{-(r-q)t}``
is a discrete-time martingale under GBM and under the full-truncation Heston
scheme (each log-Euler step has conditional mean one), and ``tau`` is a bounded
stopping time, so ``E[X] = S0`` exactly (optional stopping). For notes without
autocall, ``X = S_T e^{-(r-q)T}``. It comes from the same engine run as the
note, at no extra cost (a terminal-underlying control would forbid the kernel's
early exit after an autocall). The coefficient ``beta`` is the per-path
regression slope and the standard error comes from the residuals. The estimator
is linear in the payoff, so bricks estimated with it still add up to the price.

Author: Thomas Vaudescal
Created: 2026
"""

from __future__ import annotations

import math
import time
import warnings
from dataclasses import dataclass

import numpy as np
from scipy.special import ndtri
from scipy.stats import qmc

from backend.accel import price_note, price_note_sobol, sobol_normals_into
from backend.accel.note_spec import NoteSpec
from backend.utils.constants.replication import (
    DECREMENT_PERCENT,
    DECREMENT_POINTS,
    MODEL_NORMALS_PER_STEP,
    PRICING_CHUNK_BYTES,
    PRICING_SOBOL_CLIP,
    PRICING_SOBOL_REPLICATES,
)
from backend.utils.logging import get_logger

logger = get_logger(__name__)

VARIANCE_REDUCTIONS: frozenset[str] = frozenset(
    {"antithetic", "sobol", "control_variate"}
)
SOBOL_MAX_DIM = 21201  # scipy.stats.qmc.Sobol direction numbers


@dataclass(frozen=True)
class Simulation:
    """Market and model inputs of one simulation (kernel conventions)."""

    model: tuple[str, np.ndarray]
    s0: float
    r: float
    q: float
    T: float
    n_steps: int


@dataclass(frozen=True)
class Samples:
    """Per-path outcomes, grouped in contiguous sampling units of equal size.

    Attributes
    ----------
    pv : np.ndarray
        ``(n_specs, n_paths)`` discounted note cash flows, one row per spec.
    stop_step, called : np.ndarray
        Outcome of the first spec (autocall date and flag).
    s_stop : np.ndarray
        ``(n_paths,)`` index level at the stop step of the first spec.
    coupon_pv : np.ndarray
        ``(n_paths,)`` coupon leg inside the first spec's ``pv``, so
        ``pv[0] - coupon_pv`` is that note without its coupons.
    control : np.ndarray | None
        ``S_tau exp(-(r - q) tau)`` per path when the control variate is on.
    control_mean : float
        Exact expectation of ``control``.
    unit_size : int
        Paths per sampling unit (1 plain, 2 antithetic pair, ``2**m`` Sobol').
    sampling_s, engine_s : float
        Wall time drawing explicit normals (Sobol' only) and inside the engine.
    """

    pv: np.ndarray
    stop_step: np.ndarray
    called: np.ndarray
    coupon_pv: np.ndarray
    control: np.ndarray | None
    control_mean: float
    unit_size: int
    sampling_s: float = 0.0
    engine_s: float = 0.0
    s_stop: np.ndarray | None = None

    @property
    def n_paths(self) -> int:
        return int(self.pv.shape[1])


def check_variance_reduction(variance_reduction: frozenset[str]) -> None:
    """Raise ``ValueError`` on an unknown switch."""
    unknown = set(variance_reduction) - VARIANCE_REDUCTIONS
    if unknown:
        raise ValueError(
            f"Réduction de variance inconnue : {sorted(unknown)} "
            f"(valeurs admises : {sorted(VARIANCE_REDUCTIONS)})."
        )


def _run_specs(
    specs: list[NoteSpec],
    sim: Simulation,
    n_paths: int,
    seed: int,
    z: np.ndarray | None,
    with_control: bool,
    antithetic: bool = False,
) -> tuple[
    np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray | None
]:
    """Price every spec on the same normals, plus the control on the first."""
    args = (sim.model, sim.s0, sim.r, sim.q, sim.T, sim.n_steps, n_paths, seed)
    first = price_note(specs[0], *args, z, antithetic)
    pvs = [first.pv] + [price_note(spec, *args, z, antithetic).pv for spec in specs[1:]]
    control = None
    if with_control and specs[0].decrement_mode != DECREMENT_POINTS:
        t_stop = first.stop_step * (sim.T / sim.n_steps)
        q_ctrl = (
            specs[0].decrement_rate
            if specs[0].decrement_mode == DECREMENT_PERCENT
            else sim.q
        )
        control = first.s_stop * np.exp(-(sim.r - q_ctrl) * t_stop)
    return (
        np.vstack(pvs),
        first.stop_step,
        first.called,
        first.coupon_pv,
        first.s_stop,
        control,
    )


def _chunk_rows(dim: int) -> int:
    """Largest power of two of paths whose normals fit in one chunk (>= 2)."""
    rows = max(2, PRICING_CHUNK_BYTES // (8 * dim))
    return 1 << int(math.floor(math.log2(rows)))


def _pair_interleave(a: np.ndarray, h: int) -> np.ndarray:
    """Reorder ``[x_0..x_{h-1}, -x_0..-x_{h-1}]`` so each pair is contiguous."""
    return np.stack((a[..., :h], a[..., h:]), axis=-1).reshape(*a.shape[:-1], 2 * h)


def sobol_path_count(n_paths: int) -> int:
    """Paths simulated in Sobol' mode: the largest power of two <= ``n_paths``.

    It is split in ``PRICING_SOBOL_REPLICATES`` replicates of at least 4 points.
    """
    floor = 4 * PRICING_SOBOL_REPLICATES
    if n_paths < floor:
        raise ValueError(
            f"Sobol' demande au moins {floor} trajectoires, reçu {n_paths}."
        )
    return 1 << int(math.floor(math.log2(n_paths)))


def _sobol_blocks(
    rng: np.random.Generator,
    replicates: int,
    m: int,
    dim: int,
    chunk: int,
    mirror: bool,
):
    """Yield ``(z, h)`` blocks of scrambled Sobol' normals, replicate after replicate.

    ``h`` is the half size when ``mirror`` (block ``[y, -y]``), else 0.
    """
    draw = 1 << (m - 1 if mirror else m)
    step = chunk // 2 if mirror else chunk
    for _ in range(replicates):
        engine = qmc.Sobol(dim, scramble=True, seed=rng)
        done = 0
        while done < draw:
            k = min(step, draw - done)
            with warnings.catch_warnings():
                # Chunks are powers of two, the full replicate is balanced.
                warnings.simplefilter("ignore", UserWarning)
                u = engine.random(k)
            y = ndtri(np.clip(u, PRICING_SOBOL_CLIP, 1.0 - PRICING_SOBOL_CLIP))
            done += k
            yield (np.vstack((y, -y)), k) if mirror else (y, 0)


def simulate(
    specs: list[NoteSpec],
    sim: Simulation,
    n_paths: int,
    seed: int,
    variance_reduction: frozenset[str],
) -> Samples:
    """Run ``specs`` on common normals with the requested variance reduction."""
    check_variance_reduction(variance_reduction)
    if n_paths < 2:
        raise ValueError(f"n_paths must be >= 2, got {n_paths}")
    with_control = (
        "control_variate" in variance_reduction
        and specs[0].decrement_mode != DECREMENT_POINTS
    )
    antithetic = "antithetic" in variance_reduction
    dim = sim.n_steps * MODEL_NORMALS_PER_STEP[sim.model[0]]
    control_mean = sim.s0

    if "sobol" not in variance_reduction:
        # Internal generator of the engine, antithetic pairs drawn in the kernel.
        n = n_paths - n_paths % 2 if antithetic else n_paths
        t0 = time.perf_counter()
        pv, stop, called, cpn, s_stop, control = _run_specs(
            specs, sim, n, seed, None, with_control, antithetic
        )
        engine_s = time.perf_counter() - t0
        unit = 2 if antithetic else 1
        return Samples(
            pv, stop, called, cpn, control, control_mean, unit, 0.0, engine_s, s_stop
        )

    if dim > SOBOL_MAX_DIM:
        raise ValueError(
            f"Sobol' limité à {SOBOL_MAX_DIM} dimensions, la note en demande {dim}."
        )
    total = sobol_path_count(n_paths)
    m = int(math.log2(total // PRICING_SOBOL_REPLICATES))
    if len(specs) == 1:
        sobol_res = price_note_sobol(
            specs[0],
            sim.model,
            sim.s0,
            sim.r,
            sim.q,
            sim.T,
            sim.n_steps,
            PRICING_SOBOL_REPLICATES,
            m,
            seed,
            antithetic=antithetic,
            clip=PRICING_SOBOL_CLIP,
        )
        if sobol_res is not None:
            first, sampling_s, engine_s = sobol_res
            control = None
            if with_control and specs[0].decrement_mode != DECREMENT_POINTS:
                t_ctrl0 = time.perf_counter()
                t_stop = first.stop_step * (sim.T / sim.n_steps)
                q_ctrl = (
                    specs[0].decrement_rate
                    if specs[0].decrement_mode == DECREMENT_PERCENT
                    else sim.q
                )
                control = first.s_stop * np.exp(-(sim.r - q_ctrl) * t_stop)
                engine_s += time.perf_counter() - t_ctrl0
            return Samples(
                pv=first.pv[None, :],
                stop_step=first.stop_step,
                called=first.called,
                coupon_pv=first.coupon_pv,
                control=control,
                control_mean=control_mean,
                unit_size=1 << m,
                sampling_s=sampling_s,
                engine_s=engine_s,
                s_stop=first.s_stop,
            )

    parts: list[
        tuple[
            np.ndarray,
            np.ndarray,
            np.ndarray,
            np.ndarray,
            np.ndarray,
            np.ndarray | None,
        ]
    ] = []
    sampling_s = engine_s = 0.0
    chunk_rows = _chunk_rows(dim)
    draw = 1 << (m - 1 if antithetic else m)
    step = min(draw, chunk_rows // 2 if antithetic else chunk_rows)
    if sobol_normals_into(
        dim,
        0,
        seed,
        np.empty((0, dim), dtype=np.float64),
        scramble=True,
        skip=0,
        clip=PRICING_SOBOL_CLIP,
    ):
        z_buf = np.empty((2 * step if antithetic else step, dim), dtype=np.float64)
        for rep_idx in range(PRICING_SOBOL_REPLICATES):
            rep_seed = (seed ^ (rep_idx * 0x9E37_79B9_7F4A_7C15)) & 0x7FFF_FFFF_FFFF_FFFF
            done = 0
            while done < draw:
                k = min(step, draw - done)
                t0 = time.perf_counter()
                pos_view = z_buf[:k]
                sobol_normals_into(
                    dim,
                    k,
                    rep_seed,
                    pos_view,
                    scramble=True,
                    skip=done,
                    clip=PRICING_SOBOL_CLIP,
                )
                if antithetic:
                    neg_view = z_buf[k : 2 * k]
                    np.negative(pos_view, out=neg_view)
                    z = z_buf[: 2 * k]
                    h = k
                else:
                    z = pos_view
                    h = 0
                done += k
                t1 = time.perf_counter()
                sampling_s += t1 - t0
                pv, stop, called, cpn, s_stop, control = _run_specs(
                    specs, sim, z.shape[0], seed, z, with_control
                )
                engine_s += time.perf_counter() - t1
                if h:
                    pv, stop, called, cpn, s_stop = (
                        _pair_interleave(a, h)
                        for a in (pv, stop, called, cpn, s_stop)
                    )
                    control = None if control is None else _pair_interleave(control, h)
                parts.append((pv, stop, called, cpn, s_stop, control))
        return Samples(
            pv=np.concatenate([p[0] for p in parts], axis=1),
            stop_step=np.concatenate([p[1] for p in parts]),
            called=np.concatenate([p[2] for p in parts]),
            coupon_pv=np.concatenate([p[3] for p in parts]),
            control=(
                None
                if not with_control or parts[0][5] is None
                else np.concatenate([p[5] for p in parts if p[5] is not None])
            ),
            control_mean=control_mean,
            unit_size=1 << m,
            sampling_s=sampling_s,
            engine_s=engine_s,
            s_stop=np.concatenate([p[4] for p in parts]),
        )

    blocks = _sobol_blocks(
        np.random.default_rng(seed),
        PRICING_SOBOL_REPLICATES,
        m,
        dim,
        chunk_rows,
        antithetic,
    )
    while True:
        t0 = time.perf_counter()
        block = next(blocks, None)
        t1 = time.perf_counter()
        sampling_s += t1 - t0
        if block is None:
            break
        z, h = block
        pv, stop, called, cpn, s_stop, control = _run_specs(
            specs, sim, z.shape[0], seed, z, with_control
        )
        engine_s += time.perf_counter() - t1
        if h:
            pv, stop, called, cpn, s_stop = (
                _pair_interleave(a, h) for a in (pv, stop, called, cpn, s_stop)
            )
            control = None if control is None else _pair_interleave(control, h)
        parts.append((pv, stop, called, cpn, s_stop, control))
    return Samples(
        pv=np.concatenate([p[0] for p in parts], axis=1),
        stop_step=np.concatenate([p[1] for p in parts]),
        called=np.concatenate([p[2] for p in parts]),
        coupon_pv=np.concatenate([p[3] for p in parts]),
        control=(
            None
            if not with_control or parts[0][5] is None
            else np.concatenate([p[5] for p in parts])
        ),
        control_mean=control_mean,
        unit_size=1 << m,
        sampling_s=sampling_s,
        engine_s=engine_s,
        s_stop=np.concatenate([p[4] for p in parts]),
    )


def estimate(y: np.ndarray, samples: Samples) -> tuple[float, float]:
    """Mean and standard error of the per-path quantity ``y``.

    The control variate (if any) adjusts ``y`` with its per-path slope, then the
    standard error is the spread of the sampling-unit means.
    """
    y = np.asarray(y, dtype=np.float64)
    if samples.control is not None:
        x = samples.control
        xc = x - x.mean()
        var_x = float(xc @ xc)
        beta = float((y - y.mean()) @ xc) / var_x if var_x > 0.0 else 0.0
        y = y - beta * (x - samples.control_mean)
    units = y.reshape(-1, samples.unit_size).mean(axis=1)
    n_units = units.shape[0]
    se = float(units.std(ddof=1) / math.sqrt(n_units)) if n_units > 1 else math.nan
    return float(units.mean()), se

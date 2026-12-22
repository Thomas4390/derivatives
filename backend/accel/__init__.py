"""
Accelerated kernels for the structured-note replication app.

``note_spec`` flattens a ``StructuredProduct`` into a numeric ``NoteSpec``.
``numba_kernels`` holds the reference Numba implementation that the Rust twin
(``replication_kernels``, crate ``rust/replication_kernels``) and the JAX
payoff are checked against.

This package is the engine selector. ``price_note``, ``book_payoffs`` and
``delta_hedge`` take the same arguments as their ``*_numba`` counterparts and
delegate to the active engine, named by ``ENGINE`` (and ``engine()``):

- ``"rust"`` when ``replication_kernels`` imports and matches ``RUST_KERNELS_VERSION``,
- ``"numba"`` when it does not (a warning is logged), or when the environment
  variable ``REPLICATION_ENGINE=numba`` (or ``DERIVATIVES_ENGINE=numba``) forces
  the fallback.
- ``REPLICATION_ENGINE=rust`` fails fast with ``RuntimeError`` when the Rust
  extension is missing or stale.
"""

from __future__ import annotations

import logging
import math
from collections.abc import Sequence
from typing import Any, Final, Literal, Protocol

import numpy as np

from backend._rust_bridge import RustExtension
from backend.accel.anatomy_kernels import anatomy_bricks_grid_numba
from backend.accel.grid_kernels import spot_vol_value_grid_numba
from backend.accel.note_spec import NoteSpec
from backend.accel.numba_kernels import (
    NotePaths,
    book_payoffs_numba,
    delta_hedge_numba,
    price_note_issuer_numba,
    price_note_numba,
)
from backend.accel.numba_kernels import (
    _ncdf as norm_cdf_scalar,
)
from backend.accel.numba_kernels import (
    _poisson_count as poisson_count,
)
from backend.utils.constants.replication import DECREMENT_POINTS


class _ReplicationKernelsModule(Protocol):
    """Structural typing contract for the ``replication_kernels`` PyO3 wheel."""

    __version__: str

    def price_note(self, *args: Any, **kwargs: Any) -> tuple[Any, ...]: ...
    def price_note_issuer(self, *args: Any, **kwargs: Any) -> tuple[Any, ...]: ...
    def price_note_spot_ladder(self, *args: Any, **kwargs: Any) -> tuple[np.ndarray, np.ndarray]: ...
    def book_payoffs(self, *args: Any, **kwargs: Any) -> tuple[Any, ...]: ...
    def delta_hedge(self, *args: Any, **kwargs: Any) -> np.ndarray: ...
    def delta_hedge_grid(self, *args: Any, **kwargs: Any) -> tuple[np.ndarray, np.ndarray]: ...
    def design_surface_grid(self, *args: Any, **kwargs: Any) -> np.ndarray: ...
    def spot_vol_value_grid(self, *args: Any, **kwargs: Any) -> np.ndarray: ...
    def anatomy_bricks_grid(self, *args: Any, **kwargs: Any) -> np.ndarray: ...
    def index_paths(self, *args: Any, **kwargs: Any) -> tuple[Any, ...]: ...
    def heston_sens_dual(self, *args: Any, **kwargs: Any) -> tuple[Any, ...]: ...
    def digital_sens_dual(self, *args: Any, **kwargs: Any) -> tuple[np.ndarray, np.ndarray]: ...
    def sobol_normals_into(self, *args: Any, **kwargs: Any) -> None: ...
    def price_note_sobol(self, *args: Any, **kwargs: Any) -> tuple[Any, ...]: ...


ENGINE_ENV_VAR: Final[str] = "REPLICATION_ENGINE"
# Version of the Rust crate whose return tuples this module unpacks. An older
# build (another tuple layout) falls back to Numba instead of failing.
RUST_KERNELS_VERSION: Final[str] = "0.8.0"

__all__ = [
    "ENGINE",
    "ENGINE_ENV_VAR",
    "RUST_KERNELS_VERSION",
    "NotePaths",
    "anatomy_bricks_grid",
    "book_payoffs",
    "delta_hedge",
    "delta_hedge_grid",
    "design_surface_grid",
    "digital_sens_dual",
    "engine",
    "heston_sens_dual",
    "norm_cdf_scalar",
    "poisson_count",
    "price_note",
    "price_note_issuer",
    "price_note_sobol",
    "price_note_spot_ladder",
    "sobol_normals_into",
    "spot_paths",
    "spot_vol_value_grid",
]

_EXT: RustExtension[_ReplicationKernelsModule] = RustExtension(
    module_name="replication_kernels",
    env_var=ENGINE_ENV_VAR,
    expected_version=RUST_KERNELS_VERSION,
    global_env_var="DERIVATIVES_ENGINE",
    build_hint="Rebuild it with scripts/build_rust_wheel.sh --develop.",
    missing_log_level=logging.WARNING,
)

_rust: _ReplicationKernelsModule | None = _EXT.module()
ENGINE: Literal["rust", "numba"] = "numba" if _rust is None else "rust"


def _active_rust() -> _ReplicationKernelsModule | None:
    """Resolve the active Rust extension dynamically (honors env overrides)."""
    return _EXT.module()


def engine() -> Literal["rust", "numba"]:
    """Name of the active replication kernel engine (``"rust"`` or ``"numba"``)."""
    return _EXT.engine()


def _note_paths(raw: tuple[Any, ...]) -> NotePaths:
    pv, stop_step, s_stop, called, coupon_pv, var_stop = raw
    return NotePaths(
        pv=pv,
        stop_step=stop_step,
        s_stop=s_stop,
        called=called,
        coupon_pv=coupon_pv,
        var_stop=var_stop,
    )


def _price_note_rust(
    spec: NoteSpec,
    model: tuple[str, np.ndarray],
    s0: float,
    r: float,
    q: float,
    T: float,
    n_steps: int,
    n_paths: int,
    seed: int,
    z: np.ndarray | None = None,
    antithetic: bool = False,
    fixing: float | None = None,
    ki_hit0: bool = False,
    missed0: int = 0,
) -> NotePaths:
    """Rust ``price_note`` with dynamic Numba fallback. See ``price_note_numba``."""
    rs = _active_rust()
    if rs is None:
        return price_note_numba(
            spec,
            model,
            s0,
            r,
            q,
            T,
            n_steps,
            n_paths,
            seed,
            z,
            antithetic,
            fixing,
            ki_hit0,
            missed0,
        )
    return _note_paths(
        rs.price_note(
            spec,
            model,
            s0,
            r,
            q,
            T,
            n_steps,
            n_paths,
            seed,
            z,
            antithetic,
            fixing,
            ki_hit0,
            missed0,
        )
    )


def _book_payoffs_rust(
    spec: NoteSpec,
    model: tuple[str, np.ndarray],
    s0: float,
    r: float,
    q: float,
    T: float,
    n_steps: int,
    n_paths: int,
    seed: int,
    hedge_strikes: np.ndarray,
    hedge_steps: np.ndarray,
    hedge_is_call: np.ndarray,
    z: np.ndarray | None = None,
    antithetic: bool = False,
    fixing: float | None = None,
    ki_hit0: bool = False,
    missed0: int = 0,
) -> tuple[NotePaths, np.ndarray]:
    """Rust ``book_payoffs`` with dynamic Numba fallback. See ``book_payoffs_numba``."""
    rs = _active_rust()
    if rs is None:
        return book_payoffs_numba(
            spec,
            model,
            s0,
            r,
            q,
            T,
            n_steps,
            n_paths,
            seed,
            hedge_strikes,
            hedge_steps,
            hedge_is_call,
            z,
            antithetic,
            fixing,
            ki_hit0,
            missed0,
        )
    raw = rs.book_payoffs(
        spec,
        model,
        s0,
        r,
        q,
        T,
        n_steps,
        n_paths,
        seed,
        hedge_strikes,
        hedge_steps,
        hedge_is_call,
        z,
        antithetic,
        fixing,
        ki_hit0,
        missed0,
    )
    return _note_paths(raw[:6]), raw[6]


def _delta_hedge_rust(
    z: np.ndarray,
    T: float,
    r: float,
    sigma: float,
    K: float,
    reb: int,
    tc: float,
    premium: float,
) -> np.ndarray:
    """Rust ``delta_hedge`` with dynamic Numba fallback. See ``delta_hedge_numba``."""
    rs = _active_rust()
    if rs is None:
        return delta_hedge_numba(z, T, r, sigma, K, reb, tc, premium)
    pnl: np.ndarray = rs.delta_hedge(z, T, r, sigma, K, reb, tc, premium)
    return pnl


def _price_note_issuer_rust(
    spec: NoteSpec,
    model: tuple[str, np.ndarray],
    s0: float,
    r: float,
    q: float,
    T: float,
    n_steps: int,
    n_paths: int,
    seed: int,
    funded_obs_df: np.ndarray,
    funded_coupon_per_obs: float,
    funding_spread: float,
    z: np.ndarray | None = None,
    antithetic: bool = False,
    fixing: float | None = None,
    ki_hit0: bool = False,
    missed0: int = 0,
) -> tuple[NotePaths, np.ndarray, np.ndarray]:
    """Rust ``price_note_issuer`` with dynamic Numba fallback."""
    rs = _active_rust()
    if rs is None:
        return price_note_issuer_numba(
            spec,
            model,
            s0,
            r,
            q,
            T,
            n_steps,
            n_paths,
            seed,
            funded_obs_df,
            funded_coupon_per_obs,
            funding_spread,
            z,
            antithetic,
            fixing,
            ki_hit0,
            missed0,
        )
    raw = rs.price_note_issuer(
        spec,
        model,
        s0,
        r,
        q,
        T,
        n_steps,
        n_paths,
        seed,
        funded_obs_df,
        funded_coupon_per_obs,
        funding_spread,
        z,
        antithetic,
        fixing,
        ki_hit0,
        missed0,
    )
    return _note_paths(raw[:6]), raw[6], raw[7]


def _spot_vol_value_grid_rust(
    spec: NoteSpec,
    model_name: str,
    params_grid: np.ndarray,
    spots: np.ndarray,
    elapsed_steps: np.ndarray,
    missed0_per_time: np.ndarray,
    r: float,
    q: float,
    T: float,
    n_steps: int,
    n_paths: int,
    seed: int,
    z: np.ndarray | None = None,
    antithetic: bool = False,
    fixing: float | None = None,
    ki_hit0: bool = False,
) -> np.ndarray:
    """Rust ``spot_vol_value_grid`` with dynamic Numba fallback."""
    rs = _active_rust()
    if rs is None:
        return spot_vol_value_grid_numba(
            spec,
            model_name,
            params_grid,
            spots,
            elapsed_steps,
            missed0_per_time,
            r,
            q,
            T,
            n_steps,
            n_paths,
            seed,
            z,
            antithetic,
            fixing,
            ki_hit0,
        )
    out: np.ndarray = rs.spot_vol_value_grid(
        spec,
        model_name,
        params_grid,
        spots,
        elapsed_steps,
        missed0_per_time,
        r,
        q,
        T,
        n_steps,
        n_paths,
        seed,
        z,
        antithetic,
        fixing,
        ki_hit0,
    )
    return out


def _anatomy_bricks_grid_rust(
    spec: NoteSpec,
    model: tuple[str, np.ndarray],
    spots: np.ndarray,
    elapsed_steps: np.ndarray,
    missed0_per_time: np.ndarray,
    r: float,
    q: float,
    funding_spread: float,
    T: float,
    n_steps: int,
    n_paths: int,
    seed: int,
    z: np.ndarray | None = None,
    antithetic: bool = False,
    fixing: float | None = None,
    ki_hit0: bool = False,
) -> np.ndarray:
    """Rust ``anatomy_bricks_grid`` with dynamic Numba fallback."""
    rs = _active_rust()
    if rs is None:
        return anatomy_bricks_grid_numba(
            spec,
            model,
            spots,
            elapsed_steps,
            missed0_per_time,
            r,
            q,
            funding_spread,
            T,
            n_steps,
            n_paths,
            seed,
            z,
            antithetic,
            fixing,
            ki_hit0,
        )
    out: np.ndarray = rs.anatomy_bricks_grid(
        spec,
        model,
        spots,
        elapsed_steps,
        missed0_per_time,
        r,
        q,
        funding_spread,
        T,
        n_steps,
        n_paths,
        seed,
        z,
        antithetic,
        fixing,
        ki_hit0,
    )
    return out


if _rust is None:
    price_note = price_note_numba
    price_note_issuer = price_note_issuer_numba
    book_payoffs = book_payoffs_numba
    delta_hedge = delta_hedge_numba
    spot_vol_value_grid = spot_vol_value_grid_numba
    anatomy_bricks_grid = anatomy_bricks_grid_numba
else:
    price_note = _price_note_rust
    price_note_issuer = _price_note_issuer_rust
    book_payoffs = _book_payoffs_rust
    delta_hedge = _delta_hedge_rust
    spot_vol_value_grid = _spot_vol_value_grid_rust
    anatomy_bricks_grid = _anatomy_bricks_grid_rust


def price_note_spot_ladder(
    spec: NoteSpec,
    model: tuple[str, np.ndarray],
    spots: Sequence[float] | np.ndarray,
    r: float,
    q: float,
    T: float,
    n_steps: int,
    n_paths: int,
    seed: int,
    z: np.ndarray | None = None,
    antithetic: bool = False,
    fixing: float | None = None,
    ki_hit0: bool = False,
    missed0: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    """Price ``spec`` across a grid of starting spots in one simulation pass.

    Returns ``(means, std_errors)`` of shape ``(len(spots),)``. Falls back to
    looping ``price_note`` when running on Numba or when ``decrement_mode == 2``
    (fixed-point decrement breaks log-homogeneity in ``s0``).
    """
    spots_arr = np.asarray(spots, dtype=np.float64)
    if spots_arr.ndim != 1:
        raise ValueError(f"spots must be 1-D, got shape {spots_arr.shape}")
    rs = _active_rust()
    if rs is not None and spec.decrement_mode != DECREMENT_POINTS:
        means, ses = rs.price_note_spot_ladder(
            spec,
            model,
            spots_arr,
            r,
            q,
            T,
            n_steps,
            n_paths,
            seed,
            z,
            antithetic,
            fixing,
            ki_hit0,
            missed0,
        )
        return means, ses

    if not np.all(np.isfinite(spots_arr) & (spots_arr > 0.0)):
        raise ValueError("spots must be positive and finite")
    fix = fixing if fixing is not None else (float(spots_arr[0]) if spots_arr.size else None)
    n_spots = spots_arr.shape[0]
    means = np.empty(n_spots, dtype=np.float64)
    ses = np.empty(n_spots, dtype=np.float64)
    inv_sqrt_n = 1.0 / math.sqrt(n_paths) if n_paths > 1 else 0.0
    for idx, s in enumerate(spots_arr):
        pv = price_note(
            spec,
            model,
            float(s),
            r,
            q,
            T,
            n_steps,
            n_paths,
            seed,
            z,
            antithetic,
            fix,
            ki_hit0,
            missed0,
        ).pv
        means[idx] = float(pv.mean()) if n_paths > 0 else 0.0
        ses[idx] = float(pv.std(ddof=1)) * inv_sqrt_n if n_paths > 1 else 0.0
    return means, ses


def delta_hedge_grid(
    z: np.ndarray,
    T: float,
    r: float,
    sigma: float,
    K: float,
    freqs: Sequence[int] | np.ndarray,
    costs: Sequence[float] | np.ndarray,
    premium: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Evaluate a multi-frequency, multi-cost Black-Scholes delta-hedge study.

    Returns ``(means, stds)`` arrays of shape ``(len(freqs), len(costs))`` with
    ``ddof=1`` standard deviation. Uses the affine Rust kernel when available and
    falls back to ``delta_hedge_numba`` otherwise.
    """
    freqs_arr = np.asarray(freqs, dtype=np.int64)
    costs_arr = np.asarray(costs, dtype=np.float64)
    if freqs_arr.ndim != 1 or costs_arr.ndim != 1:
        raise ValueError("freqs and costs must be 1-D sequences")
    rs = _active_rust()
    if rs is not None:
        means, stds = rs.delta_hedge_grid(
            z, T, r, sigma, K, freqs_arr, costs_arr, premium
        )
        return means, stds

    if np.any(freqs_arr < 1):
        raise ValueError("freqs entries must be >= 1")
    if not np.all(np.isfinite(costs_arr)):
        raise ValueError("costs entries must be finite")
    z_arr = np.ascontiguousarray(z, dtype=np.float64)
    n_paths = z_arr.shape[0]
    means = np.empty((freqs_arr.size, costs_arr.size), dtype=np.float64)
    stds = np.empty((freqs_arr.size, costs_arr.size), dtype=np.float64)
    for fi, reb in enumerate(freqs_arr):
        for ci, tc in enumerate(costs_arr):
            pnl = delta_hedge_numba(
                z_arr, T, r, sigma, K, int(reb), float(tc), float(premium)
            )
            means[fi, ci] = float(pnl.mean()) if n_paths > 0 else 0.0
            stds[fi, ci] = float(pnl.std(ddof=1)) if n_paths >= 2 else 0.0
    return means, stds


def design_surface_grid(
    kind_id: int,
    obs_steps: np.ndarray,
    obs_df: np.ndarray,
    mat_df: float,
    per_obs_unit: float,
    model: tuple[str, np.ndarray],
    r: float,
    q: float,
    T: float,
    n_steps: int,
    n_paths: int,
    seed: int,
    x_values: np.ndarray,
    y_values: np.ndarray,
    base_cb: float,
    memory: bool,
    ki_mode: int,
    first_call_step: int,
    decrement_mode: int,
    decrement_rate: float,
    target_margin: float,
    protection_level: float,
) -> np.ndarray | None:
    """Rayon-parallel Rust 3D structuring surface kernel, or None on Numba fallback."""
    rs = _active_rust()
    if rs is None:
        return None
    out: np.ndarray = rs.design_surface_grid(
        int(kind_id),
        obs_steps,
        obs_df,
        float(mat_df),
        float(per_obs_unit),
        model,
        float(r),
        float(q),
        float(T),
        int(n_steps),
        int(n_paths),
        int(seed),
        x_values,
        y_values,
        float(base_cb),
        bool(memory),
        int(ki_mode),
        int(first_call_step),
        int(decrement_mode),
        float(decrement_rate),
        float(target_margin),
        float(protection_level),
    )
    return out


def spot_paths(
    spec: NoteSpec,
    model: tuple[str, np.ndarray],
    s0: float,
    r: float,
    q: float,
    T: float,
    n_steps: int,
    n_paths: int,
    seed: int,
    *,
    fixing: float | None = None,
    ki_hit0: bool = False,
    missed0: int = 0,
) -> tuple[NotePaths, np.ndarray]:
    """Note outcome and the whole index path of every simulation, on the engine.

    Uses the native Rust ``index_paths`` kernel when available (5x faster and
    returns the exact decremented AR index trajectory ``I_t``). Falls back to
    ``book_payoffs`` + decrement transform on Numba.

    Returns
    -------
    tuple[NotePaths, np.ndarray]
        The note outcome (as ``price_note``) and the ``(n_paths, n_steps + 1)``
        index matrix, ``s0`` in column 0.
    """
    rs = _active_rust()
    if rs is not None:
        raw = rs.index_paths(
            spec,
            model,
            s0,
            r,
            q,
            T,
            n_steps,
            n_paths,
            seed,
            fixing,
            ki_hit0,
            missed0,
        )
        return _note_paths(raw[:6]), raw[6]
    fix = float(s0) if fixing is None else float(fixing)
    steps = np.arange(1, n_steps + 1, dtype=np.int64)
    paths, pay = book_payoffs(
        spec,
        model,
        s0,
        r,
        q,
        T,
        n_steps,
        n_paths,
        seed,
        np.zeros(n_steps),
        steps,
        np.ones(n_steps, dtype=bool),
        fixing=fix,
        ki_hit0=ki_hit0,
        missed0=missed0,
    )
    spots = np.empty((n_paths, n_steps + 1))
    spots[:, 0] = s0
    dt = T / n_steps
    spots[:, 1:] = pay * np.exp(r * steps * dt)
    if spec.decrement_mode == 1:
        spots[:, 1:] *= np.exp((q - spec.decrement_rate) * steps * dt)[None, :]
    elif spec.decrement_mode == 2:
        drag = spec.decrement_rate * fix * dt
        q_mult = float(np.exp(q * dt))
        idx = np.empty_like(spots)
        idx[:, 0] = s0
        for j in range(1, n_steps + 1):
            prev = spots[:, j - 1]
            safe_ratio = np.where(prev > 0.0, (spots[:, j] / np.where(prev > 0.0, prev, 1.0)) * q_mult, 0.0)
            idx[:, j] = np.maximum(idx[:, j - 1] * safe_ratio - drag, 0.0)
        spots = idx
    return paths, spots


def heston_sens_dual(
    spec: NoteSpec,
    theta: np.ndarray | Sequence[float],
    s0: float,
    r: float,
    q: float,
    T: float,
    n_steps: int,
    n_paths: int,
    seed: int,
    eps: float,
    fixing: float,
    bumps_rel: np.ndarray | Sequence[float],
    spot_bump_rel: float,
    n_blocks: int = 20,
    compute_gamma: bool = True,
    z1: np.ndarray | None = None,
    z2: np.ndarray | None = None,
) -> (
    tuple[
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray,
    ]
    | None
):
    """Fused tangent-mode + 14 CRN bumps Heston sensitivities, or ``None`` when Rust is inactive."""
    rs = _active_rust()
    if rs is None:
        return None
    raw = rs.heston_sens_dual(
        spec,
        np.asarray(theta, dtype=np.float64),
        float(s0),
        float(r),
        float(q),
        float(T),
        int(n_steps),
        int(n_paths),
        int(seed),
        float(eps),
        float(fixing),
        np.asarray(bumps_rel, dtype=np.float64),
        float(spot_bump_rel),
        int(n_blocks),
        bool(compute_gamma),
        z1,
        z2,
    )
    return (
        raw[0],
        raw[1],
        raw[2],
        raw[3],
        raw[4],
        raw[5],
        raw[6],
        raw[7],
        raw[8],
    )


def digital_sens_dual(
    eps_values: Sequence[float] | np.ndarray,
    s0: float,
    strike: float,
    T: float,
    r: float,
    sigma: float,
    n_steps: int,
    n_paths: int,
    seed: int,
    fd_bump_rel: float,
    z: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray] | None:
    """Digital call delta scene ``(values, std_errors)``, or ``None`` when Rust is inactive."""
    rs = _active_rust()
    if rs is None:
        return None
    return rs.digital_sens_dual(
        np.asarray(eps_values, dtype=np.float64),
        float(s0),
        float(strike),
        float(T),
        float(r),
        float(sigma),
        int(n_steps),
        int(n_paths),
        int(seed),
        float(fd_bump_rel),
        z,
    )


def sobol_normals_into(
    dim: int,
    n_points: int,
    seed: int,
    out: np.ndarray,
    *,
    scramble: bool = True,
    skip: int = 0,
    clip: float = 1e-12,
) -> bool:
    """Fill C-contiguous ``(n_points, dim)`` array via streaming Sobol' + ``ndtri``."""
    rs = _active_rust()
    if rs is None:
        return False
    rs.sobol_normals_into(
        int(dim),
        int(n_points),
        int(seed),
        out,
        bool(scramble),
        int(skip),
        float(clip),
    )
    return True


def price_note_sobol(
    spec: NoteSpec,
    model: tuple[str, np.ndarray],
    s0: float,
    r: float,
    q: float,
    T: float,
    n_steps: int,
    replicates: int,
    m: int,
    seed: int,
    antithetic: bool = False,
    clip: float = 1e-12,
    fixing: float | None = None,
    ki_hit0: bool = False,
    missed0: int = 0,
) -> tuple[NotePaths, float, float] | None:
    """Streaming scrambled Sobol' + ``ndtri`` simulation returning ``(NotePaths, sampling_s, engine_s)``."""
    rs = _active_rust()
    if rs is None:
        return None
    raw = rs.price_note_sobol(
        spec,
        model,
        float(s0),
        float(r),
        float(q),
        float(T),
        int(n_steps),
        int(replicates),
        int(m),
        int(seed),
        bool(antithetic),
        float(clip),
        fixing,
        bool(ki_hit0),
        int(missed0),
    )
    return _note_paths(raw[:6]), float(raw[6]), float(raw[7])

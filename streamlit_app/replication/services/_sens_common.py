"""
Shared helpers of the sensitivities service
===========================================

``SpecKey`` makes a ``NoteSpec`` (which holds arrays) usable as an
``lru_cache`` key, so compiled JAX functions are reused across calls for the
same note. ``SpecShape`` keys on the note's structure only (kind, observation
grid, memory, monitoring): its numbers (barriers, coupon, participation...)
then enter the compiled function as arguments (``spec_numbers``,
``bind_numbers``), so a new coupon or barrier reuses the compiled code instead
of tracing and compiling again. ``with_fixing`` pins the initial fixing of the note: the JAX payoff
reads performance as ``S / paths[:, 0]``, so without it a spot bump would move
the fixing too and every note would have a zero delta.

Author: Thomas Vaudescal
Created: 2026
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass

import numpy as np

from backend.engines.aad import enable_jax_x64

enable_jax_x64()

import jax
import jax.numpy as jnp

from backend.accel.note_spec import NoteSpec
from backend.utils.constants.replication import SENS_RANK_RTOL, SENS_STEPS_PER_YEAR

# Fields of a NoteSpec that shape the traced program (Python branches, static
# indices). Every other field is a number and may be traced.
_STRUCTURE_FIELDS: frozenset[str] = frozenset(
    {"kind_id", "obs_steps", "memory", "ki_every_step", "ki_at_maturity", "decrement_mode"}
)


@dataclass(frozen=True)
class SpecKey:
    """Hashable fingerprint of a ``NoteSpec`` (the spec rides along, uncompared)."""

    fingerprint: tuple
    spec: NoteSpec = dataclasses.field(compare=False, hash=False)

    @classmethod
    def of(cls, spec: NoteSpec) -> SpecKey:
        parts = []
        for f in dataclasses.fields(spec):
            value = getattr(spec, f.name)
            if isinstance(value, np.ndarray):
                value = (str(value.dtype), tuple(value.tolist()))
            parts.append((f.name, value))
        return cls(tuple(parts), spec)


@dataclass(frozen=True)
class SpecShape:
    """Hashable structure of a ``NoteSpec`` (``_STRUCTURE_FIELDS``).

    ``template`` rides along uncompared: a compiled function keyed on the shape
    rebuilds the note from it with ``bind_numbers``.
    """

    fingerprint: tuple
    template: NoteSpec = dataclasses.field(compare=False, hash=False)

    @classmethod
    def of(cls, spec: NoteSpec) -> SpecShape:
        parts = []
        for f in dataclasses.fields(spec):
            if f.name not in _STRUCTURE_FIELDS:
                continue
            value = getattr(spec, f.name)
            if isinstance(value, np.ndarray):
                value = (str(value.dtype), tuple(value.tolist()))
            parts.append((f.name, value))
        return cls(tuple(parts), spec)


def spec_numbers(spec: NoteSpec) -> dict[str, jax.Array]:
    """The numeric fields of ``spec``, as float64 arrays (jit arguments)."""
    return {
        f.name: jnp.asarray(getattr(spec, f.name), dtype=jnp.float64)
        for f in dataclasses.fields(spec)
        if f.name not in _STRUCTURE_FIELDS
    }


def bind_numbers(template: NoteSpec, numbers: dict[str, jax.Array]) -> NoteSpec:
    """``template`` with its numeric fields replaced by ``numbers`` (traced or not)."""
    return dataclasses.replace(template, **numbers)  # type: ignore[arg-type]


def with_fixing(paths: jax.Array, fixing: float) -> jax.Array:
    """Set column 0 (the reference level of the performance) to ``fixing``."""
    return paths.at[:, 0].set(fixing)


def n_steps_for(T: float) -> int:
    """AAD grid size of a note of maturity ``T`` (``SENS_STEPS_PER_YEAR``)."""
    return max(1, round(SENS_STEPS_PER_YEAR * T))


def numerical_rank(matrix: np.ndarray) -> int:
    """SVD rank with the relative threshold ``SENS_RANK_RTOL``."""
    sv = np.linalg.svd(np.atleast_2d(matrix), compute_uv=False)
    if sv.size == 0 or not sv[0] > 0.0:
        return 0
    return int(np.sum(sv > SENS_RANK_RTOL * sv[0]))


def block_se(samples: np.ndarray) -> np.ndarray:
    """Batch-means standard error of the mean over axis 0 (one row per block)."""
    samples = np.asarray(samples, dtype=np.float64)
    out: np.ndarray = samples.std(axis=0, ddof=1) / np.sqrt(samples.shape[0])
    return out


# --- method tags of the Greeks (shown by the UI, fixed vocabulary) ---
METHOD_AAD = "AAD"
METHOD_FD_OF_AAD = "Différences finies du delta AAD (CRN)"
METHOD_PDE = "EDP de pricing (dérivées AAD et CRN)"
METHOD_HESTON_TOTAL = (
    "AAD (S, r) + différences finies CRN (θ) + différentiation implicite"
)
METHOD_HESTON_VEGA = "Différences finies CRN (θ) + différentiation implicite"
# Merton, Bates, Heston-Nandi, NGARCH-Q (``_sens_kernel``).
METHOD_KERNEL_FD = "Différences finies CRN sur le noyau"
METHOD_KERNEL_TOTAL = "Différences finies CRN + jacobien de calibration (Gauss-Newton)"
METHOD_KERNEL_VEGA = (
    "Différences finies CRN (θ) + jacobien de calibration (Gauss-Newton)"
)
METHOD_KERNEL_PARALLEL = "Différences finies CRN d’un choc de vol parallèle"
METHOD_LABELS: tuple[str, ...] = (
    METHOD_AAD,
    METHOD_FD_OF_AAD,
    METHOD_PDE,
    METHOD_HESTON_TOTAL,
    METHOD_HESTON_VEGA,
    METHOD_KERNEL_FD,
    METHOD_KERNEL_TOTAL,
    METHOD_KERNEL_VEGA,
    METHOD_KERNEL_PARALLEL,
)

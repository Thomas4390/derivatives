"""
Optional Rust accelerator: engine selection
===========================================

``derivatives_rs`` (crate ``rust/derivatives_rs``, built with maturin) holds
Rust twins of the hottest Numba kernels. It is optional: the Streamlit
deployment mirror installs ``requirements.txt`` only, so every public kernel
keeps its Numba implementation and dispatches here at call time.

Selection, evaluated on each call (cheap: one environment lookup):

- ``DERIVATIVES_ENGINE=numba`` forces the Numba kernels.
- ``DERIVATIVES_ENGINE=rust`` requires the Rust wheel (raises ``RuntimeError`` if missing/stale).
- otherwise (``""`` / ``"auto"``) Rust runs when the wheel imports and matches
  ``RUST_ACCEL_VERSION``, Numba when it does not.

Simulators also accept ``rng="rust"``: the Rust kernel then draws its own
normals (one xoshiro256++ stream per path) instead of reading a NumPy array.
That is the large speed-up, but a different random stream from
``rng="numpy"`` for the same seed. Without the wheel it falls back to NumPy.

Build the wheel into the project venv with ``scripts/build_rust_accel.sh``.

Author: Thomas Vaudescal
Created: 2026
"""

from __future__ import annotations

import logging
from typing import Any, Final, Literal

from backend._rust_bridge import RustExtension, f64, rust_seed

ENGINE_ENV: Final[str] = "DERIVATIVES_ENGINE"
RUST_ACCEL_VERSION: Final[str] = "0.2.0"

_EXT: RustExtension[Any] = RustExtension(
    module_name="derivatives_rs",
    env_var=ENGINE_ENV,
    expected_version=RUST_ACCEL_VERSION,
    global_env_var=None,
    build_hint="Build it with scripts/build_rust_accel.sh.",
    missing_log_level=logging.DEBUG,
)

# Kept at module scope for backwards compatibility with tests that monkeypatch
# ``rust_accel._RS`` (e.g. to ``None`` or a spy wrapper).
_RS: Any = _EXT.raw_module()


def kernels() -> Any:
    """Return the Rust module when it is installed and not disabled, else ``None``."""
    selected = _EXT.mode()
    if selected == "numba":
        return None
    cached = _EXT.raw_module()
    if _RS is not cached:
        if _RS is None and selected == "rust":
            raise RuntimeError(
                f"{ENGINE_ENV}=rust requested, but derivatives_rs is unavailable."
            )
        return _RS
    return _EXT.module()


def engine() -> Literal["rust", "numba"]:
    """Name of the engine the next kernel call will use."""
    return "rust" if kernels() is not None else "numba"


RNG_CHOICES: Final[tuple[str, ...]] = ("numpy", "rust")


def check_rng(rng: str) -> str:
    """Validate a simulator ``rng`` option (``"numpy"`` or ``"rust"``)."""
    if rng not in RNG_CHOICES:
        raise ValueError(f"rng must be one of {RNG_CHOICES}, got {rng!r}")
    return rng


__all__ = [
    "ENGINE_ENV",
    "RNG_CHOICES",
    "RUST_ACCEL_VERSION",
    "check_rng",
    "engine",
    "f64",
    "kernels",
    "rust_seed",
]

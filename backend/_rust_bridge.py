"""
Unified typed Python↔Rust extension bridge
==========================================

Centralises wheel loading, version verification, environment-driven engine
selection, and common FFI input coercions shared by ``backend.rust_accel``
(``derivatives_rs``) and ``backend.accel`` (``replication_kernels``).

Engine selection (evaluated dynamically on each call):

- ``""`` / ``"auto"``: use the Rust extension when available and matching
  ``expected_version``, otherwise fall back to Numba (``None``).
- ``"numba"``: force the Numba fallback (``None``).
- ``"rust"``: require the Rust extension; raise ``RuntimeError`` if missing or
  stale (strict fail-fast mode for CI and benchmarks).
- When ``env_var`` is unset/empty and ``global_env_var`` is ``"numba"``,
  inherits ``"numba"``.
- Any other value logs a warning and falls back to ``"auto"``.

Author: Thomas Vaudescal
Created: 2026
"""

from __future__ import annotations

import importlib
import logging
import os
from typing import Literal, cast

import numpy as np

from backend.utils.logging import get_logger

logger = get_logger(__name__)

EngineMode = Literal["auto", "rust", "numba"]
EngineName = Literal["rust", "numba"]


class RustExtension[T]:
    """Cached, version-checked loader and runtime selector for a PyO3 wheel."""

    __slots__ = (
        "_loaded",
        "_module",
        "_unavailable_reason",
        "build_hint",
        "env_var",
        "expected_version",
        "global_env_var",
        "missing_log_level",
        "module_name",
    )

    def __init__(
        self,
        module_name: str,
        env_var: str,
        expected_version: str | None = None,
        global_env_var: str | None = "DERIVATIVES_ENGINE",
        build_hint: str = "",
        missing_log_level: int = logging.WARNING,
    ) -> None:
        self.module_name: str = module_name
        self.env_var: str = env_var
        self.expected_version: str | None = expected_version
        self.global_env_var: str | None = global_env_var
        self.build_hint: str = build_hint
        self.missing_log_level: int = missing_log_level
        self._loaded: bool = False
        self._module: T | None = None
        self._unavailable_reason: str | None = None

    def _ensure_loaded(self) -> None:
        if self._loaded:
            return
        self._loaded = True
        hint = f" {self.build_hint}" if self.build_hint else ""
        try:
            imported = importlib.import_module(self.module_name)
        except ImportError as exc:
            self._unavailable_reason = (
                f"Rust extension {self.module_name!r} is unavailable ({exc}).{hint}"
            )
            logger.log(
                self.missing_log_level,
                "Rust %s unavailable (%s), falling back to Numba.%s",
                self.module_name,
                exc,
                hint,
            )
            return

        version = getattr(imported, "__version__", None)
        if self.expected_version is not None and version != self.expected_version:
            self._unavailable_reason = (
                f"Rust extension {self.module_name!r} version {version!r} is stale "
                f"(expected {self.expected_version!r}).{hint}"
            )
            logger.warning(
                "Rust %s %s is stale (expected %s), falling back to Numba.%s",
                self.module_name,
                version,
                self.expected_version,
                hint,
            )
            return

        self._module = cast("T", imported)

    def mode(self) -> EngineMode:
        """Resolve the active engine mode from ``env_var`` / ``global_env_var``."""
        raw = os.environ.get(self.env_var)
        if raw is None or not raw.strip():
            if self.global_env_var is not None:
                global_raw = os.environ.get(self.global_env_var, "").strip().lower()
                if global_raw == "numba":
                    return "numba"
            return "auto"

        normalized = raw.strip().lower()
        if normalized == "auto":
            return "auto"
        if normalized == "rust":
            return "rust"
        if normalized == "numba":
            return "numba"

        logger.warning(
            "Invalid %s=%r (expected 'auto', 'rust', or 'numba'); falling back to 'auto'",
            self.env_var,
            raw,
        )
        return "auto"

    def raw_module(self) -> T | None:
        """Return the cached validated extension module, ignoring env overrides."""
        self._ensure_loaded()
        return self._module

    def module(self) -> T | None:
        """Return the Rust module for the active mode, ``None`` for Numba, or raise."""
        selected = self.mode()
        if selected == "numba":
            return None
        self._ensure_loaded()
        if self._module is not None:
            return self._module
        if selected == "rust":
            reason = (
                self._unavailable_reason
                or f"Rust extension {self.module_name!r} is unavailable."
            )
            raise RuntimeError(f"{self.env_var}=rust requested, but {reason}")
        return None

    def engine(self) -> EngineName:
        """Name of the engine the next kernel call will use (``"rust"`` or ``"numba"``)."""
        return "rust" if self.module() is not None else "numba"


def f64(arr: object) -> np.ndarray:
    """C-contiguous float64 view/copy, the layout the Rust kernels require."""
    if isinstance(arr, np.ndarray) and arr.dtype == np.float64 and arr.flags.c_contiguous:
        return arr
    return np.ascontiguousarray(arr, dtype=np.float64)


def rust_seed(seed: int | None) -> int:
    """Map a NumPy-style non-negative seed (or ``None``) to the u64 seed of the Rust RNG."""
    if seed is None:
        return int(np.random.SeedSequence().generate_state(1, np.uint64)[0])
    raw = int(seed)
    if raw < 0:
        raise ValueError(f"seed must be non-negative, got {seed!r}")
    return raw & 0xFFFF_FFFF_FFFF_FFFF


__all__ = [
    "EngineMode",
    "EngineName",
    "RustExtension",
    "f64",
    "rust_seed",
]

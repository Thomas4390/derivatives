"""Backward-compatibility shim — use ``backend.math_kernels.structured.autocall``."""

from __future__ import annotations

from backend.math_kernels.structured.autocall import (
    evaluate_autocallable_paths,
    evaluate_cmi_ac_paths,
    evaluate_generalized_ac_paths,
    evaluate_marathon_paths,
    evaluate_snowball_paths,
)

__all__ = [
    "evaluate_autocallable_paths",
    "evaluate_cmi_ac_paths",
    "evaluate_generalized_ac_paths",
    "evaluate_marathon_paths",
    "evaluate_snowball_paths",
]

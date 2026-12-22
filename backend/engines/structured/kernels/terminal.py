"""Backward-compatibility shim — use ``backend.math_kernels.structured.terminal``."""

from __future__ import annotations

from backend.math_kernels.structured.terminal import (
    evaluate_daily_barrier_paths,
    evaluate_fixings_call_paths,
    evaluate_lowpoint_forward_paths,
    evaluate_terminal_product_paths,
)

__all__ = [
    "evaluate_daily_barrier_paths",
    "evaluate_fixings_call_paths",
    "evaluate_lowpoint_forward_paths",
    "evaluate_terminal_product_paths",
]

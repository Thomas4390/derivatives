"""Backward-compatibility shim — use ``backend.math_kernels.structured.participation``."""

from __future__ import annotations

from backend.math_kernels.structured.participation import (
    evaluate_asian_participation_paths,
    evaluate_cliquet_paths,
    evaluate_geared_ki_put_paths,
    evaluate_knock_out_participation_paths,
    evaluate_lookback_participation_paths,
    evaluate_twin_win_paths,
)

__all__ = [
    "evaluate_asian_participation_paths",
    "evaluate_cliquet_paths",
    "evaluate_geared_ki_put_paths",
    "evaluate_knock_out_participation_paths",
    "evaluate_lookback_participation_paths",
    "evaluate_twin_win_paths",
]

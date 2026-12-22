"""
Estimation Module (ℙ-measure)
=============================

Statistical estimation of NGARCH parameters from historical returns under the
**physical measure (ℙ)**.

This module is distinct from :mod:`backend.calibration`, which fits model
parameters to the option-implied-volatility *surface* (risk-neutral measure ℚ).
Estimation runs (quasi-)maximum likelihood on realised log-returns; calibration
runs MLE/least-squares on traded option prices. The two share infrastructure:
``NGARCHEstimator`` delegates the QMLE to
:class:`backend.calibration.garch_calibrator.GARCHCalibrator`
(``garch_type="ngarch"``) rather than re-implementing it.

Naming convention: the leverage parameter is exposed as ``theta`` (θ),
identical to ``gamma`` in the codebase (``NGARCHModel.gamma``) and to
``c_param`` in the econometric literature (Duan, 1995).

Classes
-------
NGARCHFilter
    Conditional-variance filter for the NGARCH model on historical returns.
NGARCHEstimator
    QMLE estimator for NGARCH parameters (delegates to ``GARCHCalibrator``).
EstimationResult
    Immutable result container for a single estimation.
SequentialEstimator
    Rolling-window sequential estimation.
SequentialEstimationResult
    Result container for sequential estimation.
"""

from __future__ import annotations

from backend.estimation.ngarch_estimator import EstimationResult, NGARCHEstimator
from backend.estimation.ngarch_filter import NGARCHFilter
from backend.estimation.sequential import (
    SequentialEstimationResult,
    SequentialEstimator,
)

__all__ = [
    "NGARCHFilter",
    "NGARCHEstimator",
    "EstimationResult",
    "SequentialEstimator",
    "SequentialEstimationResult",
]

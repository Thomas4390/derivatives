"""
Sequential (Rolling-Window) NGARCH Estimation (ℙ-measure)
=========================================================

Re-estimate the NGARCH model on successive windows of a return series to obtain
a *time series* of parameter estimates — useful for studying parameter drift /
regime changes. Each window is fitted by reusing :class:`NGARCHEstimator`
(hence :class:`GARCHCalibrator`); the optimisation is not re-implemented here.

Author: Thomas Vaudescal
Created: 2026
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from backend.estimation.ngarch_estimator import EstimationResult, NGARCHEstimator
from backend.utils.logging import get_logger

logger = get_logger(__name__)

# HistoricalReturns requires at least 10 observations (market_data.py).
_MIN_WINDOW = 10


@dataclass(frozen=True)
class SequentialEstimationResult:
    """Immutable time series of rolling-window NGARCH estimates (ℙ-measure)."""

    window_end_indices: tuple[int, ...]
    results: tuple[EstimationResult, ...]
    window: int
    step: int

    def __len__(self) -> int:
        return len(self.results)

    @property
    def omega(self) -> np.ndarray:
        return np.array([r.omega for r in self.results])

    @property
    def alpha(self) -> np.ndarray:
        return np.array([r.alpha for r in self.results])

    @property
    def beta(self) -> np.ndarray:
        return np.array([r.beta for r in self.results])

    @property
    def theta(self) -> np.ndarray:
        return np.array([r.theta for r in self.results])

    @property
    def persistence(self) -> np.ndarray:
        return np.array([r.persistence for r in self.results])

    @property
    def log_likelihood(self) -> np.ndarray:
        return np.array([r.log_likelihood for r in self.results])


class SequentialEstimator:
    """Rolling-window sequential NGARCH estimation.

    Re-fits the NGARCH model on successive windows of length ``window`` advanced
    by ``step`` observations, reusing :class:`NGARCHEstimator` per window.

    Parameters
    ----------
    estimator : NGARCHEstimator or None, default None
        Estimator applied to each window. A default :class:`NGARCHEstimator`
        is created when ``None``.
    """

    def __init__(self, estimator: NGARCHEstimator | None = None) -> None:
        self._estimator = estimator if estimator is not None else NGARCHEstimator()

    def estimate_market(
        self,
        returns: np.ndarray,
        window: int,
        step: int = 1,
    ) -> SequentialEstimationResult:
        """Run rolling-window estimation.

        Parameters
        ----------
        returns : np.ndarray
            One-dimensional series of per-period log-returns.
        window : int
            Window length in observations (>= 10).
        step : int, default 1
            Number of observations to advance between consecutive windows.

        Returns
        -------
        SequentialEstimationResult
            One :class:`EstimationResult` per window, with the index of each
            window's last observation.
        """
        arr = np.ascontiguousarray(np.asarray(returns, dtype=np.float64))
        if arr.ndim != 1:
            raise ValueError(f"returns must be 1-D, got shape {arr.shape}")
        n = arr.shape[0]
        if window < _MIN_WINDOW:
            raise ValueError(
                f"window must be >= {_MIN_WINDOW} (HistoricalReturns minimum), "
                f"got {window}"
            )
        if window > n:
            raise ValueError(f"window={window} exceeds the series length {n}")
        if step < 1:
            raise ValueError(f"step must be >= 1, got {step}")

        ends: list[int] = []
        results: list[EstimationResult] = []
        for start in range(0, n - window + 1, step):
            sub = arr[start : start + window]
            res = self._estimator.estimate(sub)
            results.append(res)
            ends.append(start + window - 1)
            logger.debug(
                "window [%d:%d] persistence=%.4f logL=%.2f",
                start,
                start + window,
                res.persistence,
                res.log_likelihood,
            )

        return SequentialEstimationResult(
            window_end_indices=tuple(ends),
            results=tuple(results),
            window=window,
            step=step,
        )

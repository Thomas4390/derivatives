"""
NGARCH QMLE Estimator (ℙ-measure)
=================================

Estimate NGARCH(1,1) parameters from a series of historical log-returns by
(quasi-)maximum likelihood. This is the **physical-measure (ℙ)** counterpart of
option-surface calibration (ℚ-measure): it fits the variance dynamics to the
realised return process rather than to traded option prices.

The QMLE itself is **not re-implemented** — it is delegated to
:class:`backend.calibration.garch_calibrator.GARCHCalibrator` with
``garch_type="ngarch"`` (JAX-exact gradients via ``garch_nll``,
L-BFGS-B optimisation, optional BHHH standard errors). This module is a thin,
NumPy-friendly facade that converts a raw return array into the calibrator's
``HistoricalReturns`` input and re-scales the result back to the per-period
parameters consumed by :class:`backend.estimation.ngarch_filter.NGARCHFilter`.

Naming convention: ``theta`` (θ) is the leverage parameter, identical to
``gamma`` (code) and ``c_param`` (Duan 1995).

Author: Thomas Vaudescal
Created: 2026
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, cast

import numpy as np

from backend.calibration.garch_calibrator import GARCHCalibrator
from backend.calibration.market_data import HistoricalReturns
from backend.utils.logging import get_logger

if TYPE_CHECKING:
    from backend.models.garch import NGARCHModel

logger = get_logger(__name__)


@dataclass(frozen=True)
class EstimationResult:
    """Immutable result of an NGARCH QMLE estimation (ℙ-measure).

    All GARCH parameters are on the **per-period** scale (e.g. daily), matching
    :class:`NGARCHFilter`. ``persistence = alpha*(1+theta^2)+beta`` is
    dimensionless. The leverage parameter is exposed as ``theta`` with
    ``gamma``/``c_param`` aliases.
    """

    omega: float
    alpha: float
    beta: float
    theta: float
    mu: float
    log_likelihood: float
    persistence: float
    n_obs: int
    success: bool
    elapsed_seconds: float = 0.0
    sigma0: float | None = None
    diagnostics: dict[str, Any] = field(default_factory=dict)

    @property
    def gamma(self) -> float:
        """Alias for ``theta`` (codebase naming)."""
        return self.theta

    @property
    def c_param(self) -> float:
        """Alias for ``theta`` (Duan 1995 econometric naming)."""
        return self.theta

    def __repr__(self) -> str:
        status = "OK" if self.success else "FAILED"
        return (
            f"EstimationResult({status}, NGARCH: "
            f"omega={self.omega:.3e}, alpha={self.alpha:.4f}, "
            f"beta={self.beta:.4f}, theta={self.theta:.4f}, "
            f"persistence={self.persistence:.4f}, "
            f"logL={self.log_likelihood:.2f}, n={self.n_obs})"
        )


class NGARCHEstimator:
    """QMLE estimator for NGARCH parameters on historical returns (ℙ-measure).

    Delegates the optimisation to
    :class:`backend.calibration.garch_calibrator.GARCHCalibrator`
    (``garch_type="ngarch"``); it does **not** re-implement the likelihood.

    Parameters
    ----------
    frequency : str, default "daily"
        Return frequency passed through to ``HistoricalReturns``.
    annualization_factor : int, default 252
        Periods per year. Used only to convert the calibrator's annualised
        ``omega``/``sigma0`` back to the per-period scale.
    compute_uncertainty : bool, default False
        Whether to compute BHHH standard errors (costly; off by default — the
        sequential estimator re-fits many windows).
    max_nfev : int, default 500
        Maximum optimiser function evaluations.
    """

    def __init__(
        self,
        frequency: str = "daily",
        annualization_factor: int = 252,
        compute_uncertainty: bool = False,
        max_nfev: int = 500,
    ) -> None:
        self._frequency = frequency
        self._annualization_factor = int(annualization_factor)
        self._compute_uncertainty = bool(compute_uncertainty)
        self._max_nfev = int(max_nfev)

    def estimate(self, returns: np.ndarray) -> EstimationResult:
        """Estimate NGARCH parameters from a per-period log-return series.

        Parameters
        ----------
        returns : np.ndarray
            One-dimensional series of per-period log-returns (length >= 10).

        Returns
        -------
        EstimationResult
            Per-period NGARCH parameters and fit diagnostics.
        """
        arr = np.ascontiguousarray(np.asarray(returns, dtype=np.float64))
        if arr.ndim != 1:
            raise ValueError(f"returns must be 1-D, got shape {arr.shape}")

        market_data = HistoricalReturns(
            log_returns=arr,
            frequency=self._frequency,
            annualization_factor=self._annualization_factor,
        )
        calibrator = GARCHCalibrator(
            garch_type="ngarch",
            method="mle",
            compute_uncertainty=self._compute_uncertainty,
            max_nfev=self._max_nfev,
        )

        start = time.perf_counter()
        result = calibrator.calibrate(market_data)
        elapsed = time.perf_counter() - start

        model = cast("NGARCHModel", result.model)
        af = self._annualization_factor
        # GARCHCalibrator._build_model annualises omega (x af) and sigma0
        # (x sqrt(af)). Convert back to the per-period scale consumed by
        # NGARCHFilter; alpha/beta/theta are dimensionless and unchanged.
        omega_per_period = float(model.omega) / af
        sigma0_per_period = float(model.sigma0) / np.sqrt(af)
        diag = result.diagnostics

        return EstimationResult(
            omega=omega_per_period,
            alpha=float(model.alpha),
            beta=float(model.beta),
            theta=float(model.gamma),
            mu=0.0,  # garch_nll standardises returns with an implicit mu = 0
            log_likelihood=float(diag.get("log_likelihood", np.nan)),
            persistence=float(diag.get("persistence", np.nan)),
            n_obs=int(diag.get("n_obs", market_data.n_obs)),
            success=bool(result.success),
            elapsed_seconds=float(result.elapsed_seconds or elapsed),
            sigma0=sigma0_per_period,
            diagnostics=dict(diag),
        )

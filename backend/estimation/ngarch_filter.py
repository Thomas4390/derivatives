"""
NGARCH Conditional-Variance Filter (ℙ-measure)
==============================================

Run the NGARCH(1,1) variance recursion over an observed return series and
return the conditional-variance path ``sigma^2_t``. This is the data-driven
counterpart of the simulator in
``backend/simulation/models/ngarch.py`` — instead of *drawing* the standardised
innovations it *reconstructs* them from the data, ``z_t = (r_t - mu) / sigma_t``.

Variance recursion (per-period, NO dt):

    sigma^2_t = omega + alpha * sigma^2_{t-1} * (z_{t-1} - theta)^2
                + beta * sigma^2_{t-1}

Naming convention: ``theta`` (θ) is the leverage parameter, identical to
``gamma`` in the codebase (``NGARCHModel.gamma``) and to ``c_param`` in the
econometric literature (Duan, 1995).

References
----------
Engle, R.F. and Ng, V.K. (1993). "Measuring and Testing the Impact of News on
Volatility." Journal of Finance, 48(5), 1749-1778.

Author: Thomas Vaudescal
Created: 2026
"""

from __future__ import annotations

import numpy as np
from numba import njit

from backend.utils.constants.numerical import GARCH_VARIANCE_FLOOR
from backend.utils.logging import get_logger

logger = get_logger(__name__)

# Aliased locally so the kernel reads the centralised value at compile time.
_VARIANCE_FLOOR = GARCH_VARIANCE_FLOOR


@njit(cache=True, fastmath=True)
def _filter_ngarch_variance(
    returns: np.ndarray,
    omega: float,
    alpha: float,
    beta: float,
    theta: float,
    mu: float,
    var0: float,
) -> np.ndarray:
    """Numba kernel — NGARCH variance recursion over observed returns.

    Mirrors ``_simulate_ngarch_paths`` but reconstructs ``z_t`` from the data.
    ``var_series[t]`` is sigma^2_t, the conditional variance using information up
    to ``t-1`` (aligned 1:1 with ``returns``). The variance is floored at
    ``GARCH_VARIANCE_FLOOR`` so it stays strictly positive even on degenerate
    or non-stationary parameter candidates.
    """
    n = returns.shape[0]
    var_series = np.empty(n, dtype=np.float64)
    var_t = max(var0, _VARIANCE_FLOOR)

    for t in range(n):
        var_series[t] = var_t
        sigma_t = np.sqrt(var_t)
        z = (returns[t] - mu) / sigma_t
        shifted = z - theta
        var_next = omega + alpha * var_t * shifted * shifted + beta * var_t
        var_t = max(var_next, _VARIANCE_FLOOR)

    return var_series


class NGARCHFilter:
    """Conditional-variance filter for the NGARCH(1,1) model (ℙ-measure).

    Parameters
    ----------
    omega : float
        Variance-recursion intercept (per period; ``omega > 0``).
    alpha : float
        ARCH coefficient (``alpha >= 0``).
    beta : float
        GARCH coefficient (``beta >= 0``).
    theta : float
        Leverage parameter. Convention: ``theta`` ≡ ``gamma`` (code) ≡
        ``c_param`` (Duan 1995, econometric naming).
    mu : float, default 0.0
        Per-period mean used to standardise the returns
        (``z_t = (r_t - mu) / sigma_t``).
    sigma0 : float or None, default None
        Initial per-period volatility. When ``None``, ``sigma^2_0`` is set to the
        long-run unconditional variance ``omega / (1 - persistence)`` if the
        process is stationary and positive, otherwise to the sample variance of
        the input returns.

    Notes
    -----
    - Stationarity (informational only — NOT enforced): ``alpha*(1+theta^2)+beta < 1``.
    - The filter intentionally validates only ``omega > 0``, ``alpha >= 0`` and
      ``beta >= 0`` so it can still be evaluated on non-stationary candidate
      parameters during estimation.
    """

    def __init__(
        self,
        omega: float,
        alpha: float,
        beta: float,
        theta: float,
        mu: float = 0.0,
        sigma0: float | None = None,
    ) -> None:
        if omega <= 0.0:
            raise ValueError(f"omega must be positive, got {omega}")
        if alpha < 0.0:
            raise ValueError(f"alpha must be non-negative, got {alpha}")
        if beta < 0.0:
            raise ValueError(f"beta must be non-negative, got {beta}")
        if sigma0 is not None and sigma0 <= 0.0:
            raise ValueError(f"sigma0 must be positive when provided, got {sigma0}")

        self._omega = float(omega)
        self._alpha = float(alpha)
        self._beta = float(beta)
        self._theta = float(theta)
        self._mu = float(mu)
        self._sigma0 = None if sigma0 is None else float(sigma0)
        self._persistence = self._alpha * (1.0 + self._theta**2) + self._beta

    @property
    def persistence(self) -> float:
        """Return ``alpha*(1+theta^2)+beta``, the persistence of shocks."""
        return self._persistence

    def _initial_variance(self, returns: np.ndarray) -> float:
        """Choose ``sigma^2_0``: long-run variance if stationary, else sample var."""
        if self._sigma0 is not None:
            return self._sigma0 * self._sigma0
        if 0.0 < self._persistence < 1.0:
            long_run = self._omega / (1.0 - self._persistence)
            if long_run > 0.0:
                return long_run
        return float(np.var(returns))

    def filter_market(self, returns: np.ndarray) -> np.ndarray:
        """Return the conditional-variance series ``sigma^2_t``.

        Parameters
        ----------
        returns : np.ndarray
            One-dimensional series of per-period log-returns.

        Returns
        -------
        np.ndarray
            Conditional variances, same length as ``returns``, all strictly
            positive and finite.
        """
        arr = np.ascontiguousarray(np.asarray(returns, dtype=np.float64))
        if arr.ndim != 1:
            raise ValueError(f"returns must be 1-D, got shape {arr.shape}")
        if arr.size == 0:
            raise ValueError("returns must be non-empty")

        var0 = self._initial_variance(arr)
        variances = _filter_ngarch_variance(
            arr,
            self._omega,
            self._alpha,
            self._beta,
            self._theta,
            self._mu,
            var0,
        )
        return np.asarray(variances, dtype=np.float64)

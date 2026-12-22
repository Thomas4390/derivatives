"""
Synthetic Heston Market
=======================

A deterministic option surface generated from known "truth" Heston parameters,
so that calibration and replication results can be checked against the model
that produced the market.

Construction
------------
* Grid: 9 strikes (60 % to 140 % of the spot, steps of 10 %) by 20 quarterly
  maturities (0.25 to 5 years). The ATM strike is the middle column.
* Prices: the COS pricer of ``backend.engines.aad.calibration.cos_pricer``,
  the same pricer the AAD calibration uses (imported lazily inside
  :func:`make_synthetic_market` so importing ``backend.market`` never loads JAX).
* Implied volatilities: the existing ``backend.utils.math.implied_volatility``
  inverter applied to the **out-of-the-money** option of each strike, a put for
  ``K < spot`` and a call for ``K >= spot`` (spot-moneyness, so the choice does
  not depend on the maturity). OTM quotes are the liquid ones and carry the most
  vega per unit of price noise.
* Bid-ask: ``half_spread = max(0.002 S (1 + 2 |ln(K/S)|) sqrt(T), 0.01)``, a
  half-width in price, same shape as ``ivs``.

Nothing in the construction is random: the surface is a pure function of the
truth parameters, the spot and the grid. ``seed`` is accepted by
``make_synthetic_market`` for API stability and currently controls nothing.

Author: Thomas Vaudescal
Created: 2026
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from backend.core.market import MarketEnvironment
from backend.models.heston import HestonModel
from backend.utils.constants.replication import (
    HESTON_TRUTH_ALPHA,
    HESTON_TRUTH_KAPPA,
    HESTON_TRUTH_RHO,
    HESTON_TRUTH_THETA,
    HESTON_TRUTH_V0,
    SYNTH_COS_N,
    SYNTH_DIVIDEND_YIELD,
    SYNTH_HALF_SPREAD_BASE,
    SYNTH_HALF_SPREAD_FLOOR,
    SYNTH_HALF_SPREAD_SKEW_SLOPE,
    SYNTH_IV_PRICE_TOL,
    SYNTH_MATURITY_STEP,
    SYNTH_N_MATURITIES,
    SYNTH_RATE,
    SYNTH_SPOT,
    SYNTH_STRIKE_PCT_MAX,
    SYNTH_STRIKE_PCT_MIN,
    SYNTH_STRIKE_PCT_STEP,
)
from backend.utils.logging import get_logger
from backend.utils.math import implied_volatility

logger = get_logger(__name__)


@dataclass(frozen=True, eq=False)
class SyntheticMarket:
    """Implied-volatility surface and bid-ask model generated from a Heston truth.

    Arrays are read-only. ``ivs`` and ``half_spread`` have shape
    ``(n_maturities, n_strikes)``, row ``i`` being ``maturities[i]`` and column
    ``j`` being ``strikes[j]``. ``half_spread`` is a half-width in price units.
    Equality is by identity (the fields hold arrays).
    """

    spot: float
    rate: float
    dividend_yield: float
    strikes: np.ndarray
    maturities: np.ndarray
    ivs: np.ndarray
    half_spread: np.ndarray
    truth: HestonModel

    @property
    def market_env(self) -> MarketEnvironment:
        """Flat :class:`MarketEnvironment` matching spot, rate, and dividend yield."""
        return MarketEnvironment(
            spot=self.spot,
            rate=self.rate,
            dividend_yield=self.dividend_yield,
        )

    def quotes(self) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Flattened quotes ``(strikes, maturities, ivs, is_call)``.

        Row-major over ``(maturity, strike)``, so the vectors line up with
        ``ivs.ravel()``. Shape ``(n_T * n_K,)`` each, float64 except the boolean
        ``is_call`` (True for ``K >= spot``). These are the ``strikes``,
        ``maturities``, ``market_ivs`` and ``is_calls`` arguments of
        ``backend.engines.aad.calibration.pipeline.full_pipeline``. Fresh
        writable copies are returned on each call.
        """
        n_t, n_k = self.ivs.shape
        strikes = np.tile(self.strikes, n_t)
        maturities = np.repeat(self.maturities, n_k)
        return strikes, maturities, self.ivs.ravel().copy(), strikes >= self.spot

    def atm_vol(self, T: float) -> float:
        """ATM implied volatility at maturity ``T``.

        Linear interpolation in ``T`` of the at-the-money column (strike equal to
        the spot), clamped to the first and last grid values outside the grid.
        """
        if not T > 0.0:
            raise ValueError(f"maturity must be positive, got {T}")
        atm_col = int(np.argmin(np.abs(self.strikes - self.spot)))
        return float(np.interp(T, self.maturities, self.ivs[:, atm_col]))


def _read_only(array: np.ndarray) -> np.ndarray:
    array.setflags(write=False)
    return array


def _otm_prices(
    strikes: np.ndarray,
    tau: float,
    spot: float,
    rate: float,
    q: float,
    truth: HestonModel,
    *,
    jnp_mod: Any = None,
    cos_price_call_fn: Any = None,
    cos_price_put_fn: Any = None,
) -> np.ndarray:
    """COS price of the OTM option of each strike (put below the spot, call at or above)."""
    if jnp_mod is None or cos_price_call_fn is None or cos_price_put_fn is None:
        from backend.engines.aad import enable_jax_x64

        enable_jax_x64()
        import jax.numpy as jnp

        from backend.engines.aad.calibration.cos_pricer import (
            cos_price_call,
            cos_price_put,
        )

        jnp_mod = jnp
        cos_price_call_fn = cos_price_call
        cos_price_put_fn = cos_price_put
    args = (
        tau,
        spot,
        rate,
        q,
        truth.v0,
        truth.kappa,
        truth.theta,
        truth.alpha,
        truth.rho,
        SYNTH_COS_N,
    )
    jax_strikes = jnp_mod.asarray(strikes)
    calls = np.asarray(cos_price_call_fn(jax_strikes, *args))
    puts = np.asarray(cos_price_put_fn(jax_strikes, *args))
    return np.where(strikes >= spot, calls, puts)


def make_synthetic_market(seed: int = 7, spot: float = SYNTH_SPOT) -> SyntheticMarket:
    """Build the synthetic Heston market.

    Parameters
    ----------
    seed : int
        Accepted for API stability, **currently controls nothing**: the surface
        is a deterministic function of the truth parameters and the spot.
    spot : float
        Spot price. Strikes scale with it and the IVs do not (Heston is
        homogeneous in the spot).

    Returns
    -------
    SyntheticMarket
        Rate ``0.03``, dividend yield ``0``, truth
        ``HestonModel(0.04, 1.5, 0.05, 0.6, -0.7)``.

    Raises
    ------
    ValueError
        If ``spot`` is not positive, or if an OTM price cannot be inverted.
    """
    del seed  # nothing random in the construction, see the module docstring
    if not spot > 0.0:
        raise ValueError(f"spot must be positive, got {spot}")

    # Lazy JAX / COS import so importing backend.market stays JAX-free.
    from backend.engines.aad import enable_jax_x64

    enable_jax_x64()
    import jax.numpy as jnp

    from backend.engines.aad.calibration.cos_pricer import (
        cos_price_call,
        cos_price_put,
    )

    truth = HestonModel(
        v0=HESTON_TRUTH_V0,
        kappa=HESTON_TRUTH_KAPPA,
        theta=HESTON_TRUTH_THETA,
        alpha=HESTON_TRUTH_ALPHA,
        rho=HESTON_TRUTH_RHO,
    )
    pct = np.arange(
        SYNTH_STRIKE_PCT_MIN,
        SYNTH_STRIKE_PCT_MAX + SYNTH_STRIKE_PCT_STEP,
        SYNTH_STRIKE_PCT_STEP,
    )
    strikes = spot * pct / 100.0
    maturities = SYNTH_MATURITY_STEP * np.arange(1, SYNTH_N_MATURITIES + 1)
    is_call = strikes >= spot

    ivs = np.empty((maturities.size, strikes.size))
    for i, tau in enumerate(maturities):
        prices = _otm_prices(
            strikes,
            float(tau),
            spot,
            SYNTH_RATE,
            SYNTH_DIVIDEND_YIELD,
            truth,
            jnp_mod=jnp,
            cos_price_call_fn=cos_price_call,
            cos_price_put_fn=cos_price_put,
        )
        for j, (strike, price) in enumerate(zip(strikes, prices)):
            ivs[i, j] = implied_volatility(
                float(price),
                spot,
                float(strike),
                float(tau),
                SYNTH_RATE,
                bool(is_call[j]),
                SYNTH_DIVIDEND_YIELD,
                tol=SYNTH_IV_PRICE_TOL,
            )
    if not np.all(np.isfinite(ivs)):
        bad = np.argwhere(~np.isfinite(ivs))[0]
        raise ValueError(
            f"IV inversion failed at T={maturities[bad[0]]}, K={strikes[bad[1]]}"
        )

    half_spread = np.maximum(
        SYNTH_HALF_SPREAD_BASE
        * spot
        * (1.0 + SYNTH_HALF_SPREAD_SKEW_SLOPE * np.abs(np.log(strikes / spot)))[None, :]
        * np.sqrt(maturities)[:, None],
        SYNTH_HALF_SPREAD_FLOOR,
    )
    logger.debug(
        "synthetic market: %d x %d grid, IV in [%.4f, %.4f]",
        maturities.size,
        strikes.size,
        ivs.min(),
        ivs.max(),
    )
    return SyntheticMarket(
        spot=float(spot),
        rate=SYNTH_RATE,
        dividend_yield=SYNTH_DIVIDEND_YIELD,
        strikes=_read_only(strikes),
        maturities=_read_only(maturities),
        ivs=_read_only(ivs),
        half_spread=_read_only(half_spread),
        truth=truth,
    )

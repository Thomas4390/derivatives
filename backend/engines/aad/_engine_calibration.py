"""
AAD Engine — end-to-end calibrate-and-price pipeline (mixin)
============================================================

Method group extracted verbatim from ``AADEngine`` (behavior-preserving
code-movement): ``calibrate_and_price`` runs calibration-in-the-graph (implicit
diff through calibration + AAD through pricing) and returns all hedging Greeks in
one reverse pass. Stateful — it reads ``self.n_paths``/``self.seed`` and calls
``self._get_n_steps``/``self._select_payoff`` — so it lives on a mixin that
``AADEngine`` inherits (resolves on the instance via the MRO). See
``_engine_protocol._AADEngineCore`` for the typed view of ``self``.

Author: Thomas Vaudescal
Created: 2026
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np

from backend.core.interfaces import Instrument
from backend.core.market import MarketEnvironment

if TYPE_CHECKING:
    from backend.engines.aad._engine_protocol import _AADEngineCore

    _Base = _AADEngineCore
else:
    _Base = object


class _CalibrationMixin(_Base):
    """End-to-end calibrate-and-price method for ``AADEngine``."""

    def calibrate_and_price(
        self,
        market_data: Any,
        instrument: Instrument,
        market: MarketEnvironment,
        calibrator_config: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """End-to-end: calibrate from market data, price exotic, compute hedging Greeks.

        Uses calibration-in-the-graph: implicit diff through calibration
        + AAD through pricing. Returns all hedging Greeks in one reverse pass.

        Parameters
        ----------
        market_data : OptionMarketData
            Market quotes with spot, rate, dividend_yield, and option quotes.
        instrument : Instrument
            The exotic instrument to price.
        market : MarketEnvironment
            Market conditions (spot used for pricing, may differ from calibration spot).
        calibrator_config : dict, optional
            Override calibrator defaults (n_cos_terms, max_iter, etc.).

        Returns
        -------
        dict with keys:
            - "price": float
            - "calibrated_params": dict (v0, kappa, theta, alpha, rho)
            - "bucketed_vega": np.ndarray (dV/d(market_iv_i))
            - "total_delta": float (dV/dS including recalibration)
            - "total_rho": float (dV/dr including recalibration)
            - "total_div_sens": float (dV/dq including recalibration)
            - "gamma": float (d2V/dS2 via bump-on-AAD)
        """
        from backend.engines.aad.calibration.calibrator import (
            market_iv_data_from_option_market_data,
        )
        from backend.engines.aad.calibration.pipeline import (
            make_heston_vanilla_pricer,
            make_heston_exotic_pricer,
            pipeline_greeks,
        )

        # Convert OptionMarketData to JAX-traceable format
        jax_market_data = market_iv_data_from_option_market_data(market_data)

        # Build exotic pricer from instrument
        from backend.instruments.options import VanillaOption

        if isinstance(instrument, VanillaOption):
            exotic_pricer = make_heston_vanilla_pricer(
                strike=instrument.strike,
                maturity=instrument.maturity,
                is_call=instrument.is_call,
                n_paths=self.n_paths,
                n_steps=self._get_n_steps(instrument.maturity),
                seed=self.seed,
            )
        else:
            # For path-dependent exotics, build from payoff spec
            spec = self._select_payoff(instrument, market, None)
            exotic_pricer = make_heston_exotic_pricer(
                payoff_fn=spec.fn,
                maturity=instrument.maturity,
                path_dependent=spec.path_dependent,
                n_paths=self.n_paths,
                n_steps=self._get_n_steps(instrument.maturity),
                seed=self.seed,
            )

        # Run pipeline
        result = pipeline_greeks(
            jax_market_data.market_ivs,
            jax_market_data.strikes,
            jax_market_data.maturities,
            jax_market_data.is_calls,
            float(market.spot),
            float(market.rate),
            float(market.dividend_yield),
            exotic_pricer,
            jax_market_data.vega_weights,
            jax_market_data.market_prices,
            calibrator_config,
        )

        # Convert bucketed vega to numpy
        result["bucketed_vega"] = np.array(result["bucketed_vega"])

        return result

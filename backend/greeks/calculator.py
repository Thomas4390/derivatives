"""
Unified Greeks Calculator
=========================

High-level interface for Greeks calculation.

Dispatches to analytic or numerical methods based on model/engine.
Supports first, second, and third order Greeks.

Author: Thomas Vaudescal
Created: 2026
"""

from __future__ import annotations

import numpy as np

from backend.core.interfaces import Instrument, Model, Priceable, PricingEngine
from backend.core.market import MarketEnvironment
from backend.core.result_types import GreeksResult, PricingCapability
from backend.greeks.numerical import (
    GreeksBumpConfig,
    compute_numerical_higher_order_greeks,
)
from backend.greeks.strategies import (
    DEFAULT_STRATEGIES,
    GreeksStrategy,
)
from backend.utils.constants.greeks import VALID_GREEKS
from backend.utils.constants.monte_carlo import (
    DEFAULT_RATE_BUMP,
    DEFAULT_SPOT_BUMP,
    DEFAULT_TIME_BUMP_DAYS,
    DEFAULT_VOL_BUMP,
)
from backend.utils.logging import get_logger

logger = get_logger(__name__)


# =============================================================================
# Backward compatibility
# =============================================================================

# AllGreeksResult is now unified into GreeksResult (which includes a price field).
# Keep the alias for any external code that references AllGreeksResult.
AllGreeksResult = GreeksResult


# =============================================================================
# Unified Calculator
# =============================================================================


class GreeksCalculator:
    """
    Unified Greeks calculator.

    Automatically dispatches to analytic Greeks when available (BS engine),
    otherwise falls back to numerical finite differences.

    Parameters
    ----------
    prefer_analytic : bool
        Prefer analytic Greeks when available (default True)
    spot_bump : float
        Relative spot bump for numerical Greeks (default 1%)
    vol_bump : float
        Absolute vol bump for numerical Greeks (default 1%)
    time_bump_days : float
        Time bump in days for numerical theta (default 1 day)
    rate_bump : float
        Absolute rate bump for numerical rho (default 1bp)
    """

    def __init__(
        self,
        prefer_analytic: bool = True,
        spot_bump: float = DEFAULT_SPOT_BUMP,
        vol_bump: float = DEFAULT_VOL_BUMP,
        time_bump_days: float = DEFAULT_TIME_BUMP_DAYS,
        rate_bump: float = DEFAULT_RATE_BUMP,
    ):
        self.prefer_analytic = prefer_analytic
        self.spot_bump = spot_bump
        self.vol_bump = vol_bump
        self.time_bump_days = time_bump_days
        self.rate_bump = rate_bump

    def calculate(
        self,
        engine: PricingEngine,
        instrument: Priceable,
        model: Model,
        market: MarketEnvironment,
        include_higher_order: bool = True,
        method: str | None = None,
    ) -> GreeksResult:
        """
        Calculate Greeks for any priceable instrument.

        Uses the Strategy Pattern to dispatch to the best available method.
        Priority: analytic > AAD > numerical (bump-and-reprice).

        Parameters
        ----------
        engine : PricingEngine
            Pricing engine
        instrument : Priceable
            Any priceable contract (VanillaOption, Autocallable, etc.)
        model : Model
            Pricing model
        market : MarketEnvironment
            Market conditions
        include_higher_order : bool
            Include second and third order Greeks (default True)
        method : str, optional
            Force a specific strategy: "analytic", "aad", or "numerical".
            If None, auto-selects the best available strategy.

        Returns
        -------
        GreeksResult
            Greeks result (with price and all orders)

        Raises
        ------
        ValueError
            If the requested method cannot compute Greeks for this pair.
        """
        config = GreeksBumpConfig(
            spot_bump=self.spot_bump,
            vol_bump=self.vol_bump,
            time_bump_days=self.time_bump_days,
            rate_bump=self.rate_bump,
        )

        if method is not None:
            strategy = self._get_strategy_by_name(method)
            if not strategy.can_compute(instrument, model, engine):
                raise ValueError(
                    f"Strategy '{method}' cannot compute Greeks for "
                    f"{type(instrument).__name__} / {model.name}"
                )
            logger.debug(
                "Using %s Greeks (forced) for %s/%s",
                strategy.name,
                type(instrument).__name__,
                model.name,
            )
            return strategy.compute(
                engine, instrument, model, market, config, include_higher_order
            )

        # Auto-select: try strategies in priority order
        strategy = self._auto_select(instrument, model, engine)
        logger.debug(
            "Using %s Greeks (auto) for %s/%s",
            strategy.name,
            type(instrument).__name__,
            model.name,
        )
        return strategy.compute(
            engine, instrument, model, market, config, include_higher_order
        )

    def _auto_select(
        self,
        instrument: Priceable,
        model: Model,
        engine: PricingEngine,
    ) -> GreeksStrategy:
        """Select the best strategy for this instrument/model/engine combination."""
        for strategy in DEFAULT_STRATEGIES:
            if strategy.name == "analytic" and not self.prefer_analytic:
                continue
            # Skip AAD if engine is not AAD-capable
            if strategy.name == "aad" and engine.capability != PricingCapability.AAD:
                continue
            if strategy.can_compute(instrument, model, engine):
                return strategy
        # Should never reach here — NumericalGreeksStrategy always returns True
        return DEFAULT_STRATEGIES[-1]

    @staticmethod
    def _get_strategy_by_name(name: str) -> GreeksStrategy:
        """Look up a strategy by name."""
        for strategy in DEFAULT_STRATEGIES:
            if strategy.name == name:
                return strategy
        available = [s.name for s in DEFAULT_STRATEGIES]
        raise ValueError(f"Unknown Greeks method '{name}'. Available: {available}")

    def _numerical_higher_order_greeks(
        self,
        engine: PricingEngine,
        instrument: Priceable,
        model: Model,
        market: MarketEnvironment,
    ) -> dict[str, float]:
        """Calculate higher-order Greeks using numerical cross finite differences."""
        config = GreeksBumpConfig(
            spot_bump=self.spot_bump,
            vol_bump=self.vol_bump,
            time_bump_days=self.time_bump_days,
            rate_bump=self.rate_bump,
        )
        return compute_numerical_higher_order_greeks(
            engine, instrument, model, market, config
        )

    def calculate_surface(
        self,
        engine: PricingEngine,
        instrument: Instrument,
        model: Model,
        market: MarketEnvironment,
        spot_range: np.ndarray,
        greek: str = "delta",
    ) -> np.ndarray:
        """
        Calculate a Greek across spot prices.

        Parameters
        ----------
        engine : PricingEngine
            Pricing engine
        instrument : Instrument
            Option instrument
        model : Model
            Pricing model
        market : MarketEnvironment
            Base market conditions
        spot_range : np.ndarray
            Array of spot prices
        greek : str
            Which Greek to calculate

        Returns
        -------
        np.ndarray
            Greek values

        Raises
        ------
        ValueError
            If greek name is not valid
        """
        # Validate Greek name
        if greek not in VALID_GREEKS:
            raise ValueError(
                f"Unknown Greek '{greek}'. Valid values: {sorted(VALID_GREEKS)}"
            )

        # AAD fast path: use greeks_profile() which builds pricer once
        if engine.capability == PricingCapability.AAD and hasattr(
            engine, "greeks_profile"
        ):
            profile = engine.greeks_profile(instrument, model, market, spot_range)
            if greek in profile:
                return profile[greek]

        # Exotic analytic fast path: first-order Greeks over the whole spot range
        # in one parallel exotic_greeks_surface sweep instead of a per-spot
        # finite-difference repricing. greeks_surface() returns None for
        # registry-dispatched (Haug) exotics and unsupported cases, which then
        # keep the per-spot loop below.
        if greek in {"delta", "gamma", "vega", "theta", "rho"} and hasattr(
            engine, "greeks_surface"
        ):
            surface = engine.greeks_surface(instrument, model, market, spot_range)
            if surface is not None and greek in surface:
                return surface[greek]

        results = np.zeros(len(spot_range))

        higher_order_greeks = {
            "vanna",
            "volga",
            "charm",
            "veta",
            "speed",
            "zomma",
            "color",
            "ultima",
        }

        for i, spot in enumerate(spot_range):
            bumped_market = market.with_spot(spot)
            greeks = self.calculate(
                engine,
                instrument,
                model,
                bumped_market,
                include_higher_order=(greek in higher_order_greeks),
            )
            results[i] = getattr(greeks, greek)

        return results


# =============================================================================
# Convenience Function
# =============================================================================


def calculate_greeks(
    engine: PricingEngine,
    instrument: Instrument,
    model: Model,
    market: MarketEnvironment,
    include_higher_order: bool = False,
) -> GreeksResult:
    """
    Calculate Greeks for an instrument.

    Convenience function that creates a calculator and computes Greeks.

    Parameters
    ----------
    engine : PricingEngine
        Pricing engine
    instrument : Instrument
        Option instrument
    model : Model
        Pricing model
    market : MarketEnvironment
        Market conditions
    include_higher_order : bool
        Include second and third order Greeks

    Returns
    -------
    GreeksResult
        Greeks result (with price and all orders when include_higher_order=True)
    """
    calc = GreeksCalculator()
    return calc.calculate(engine, instrument, model, market, include_higher_order)


# =============================================================================
# Smoke Test
# =============================================================================

if __name__ == "__main__":
    print("=" * 50)
    print("Greeks Calculator Smoke Test")
    print("=" * 50)

    from backend.core.market import MarketEnvironment
    from backend.engines import BSAnalyticEngine
    from backend.instruments.options import VanillaOption
    from backend.models.gbm import GBMModel

    # Create components
    option = VanillaOption(strike=100.0, maturity=0.25, is_call=True)
    model = GBMModel(sigma=0.20)
    engine = BSAnalyticEngine()
    market = MarketEnvironment(spot=100.0, rate=0.05, dividend_yield=0.02)

    # Calculate Greeks
    calc = GreeksCalculator()
    greeks = calc.calculate(engine, option, model, market, include_higher_order=True)

    print("\nATM Call Greeks (S=K=100, T=0.25, sigma=20%):")
    print(f"  Price: ${greeks.price:.4f}")
    print("\n  First Order:")
    print(f"    Delta: {greeks.delta:.6f}")
    print(f"    Gamma: {greeks.gamma:.6f}")
    print(f"    Vega:  {greeks.vega:.6f}")
    print(f"    Theta: {greeks.theta:.6f}")
    print(f"    Rho:   {greeks.rho:.6f}")
    print("\n  Second Order:")
    print(f"    Vanna: {greeks.vanna:.6f}")
    print(f"    Volga: {greeks.volga:.6f}")
    print(f"    Charm: {greeks.charm:.6f}")
    print(f"    Veta:  {greeks.veta:.6f}")
    print("\n  Third Order:")
    print(f"    Speed:  {greeks.speed:.8f}")
    print(f"    Zomma:  {greeks.zomma:.8f}")
    print(f"    Color:  {greeks.color:.8f}")
    print(f"    Ultima: {greeks.ultima:.10f}")

    # Test convenience function
    print("\n--- Convenience Function ---")
    simple_greeks = calculate_greeks(engine, option, model, market)
    print(f"  Delta: {simple_greeks.delta:.6f}")

    print("\n" + "=" * 50)
    print("Greeks Calculator smoke test passed")
    print("=" * 50)

"""
FFT Pricing Engine
==================

Carr-Madan FFT pricing engine wrapper for the new architecture.

This engine wraps the generic CarrMadanFFTEngine and implements the
PricingEngine interface, bridging Instrument/Model/Market to the
underlying FFT machinery.

Author: Thomas Vaudescal
Created: 2026
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from backend.core.interfaces import (
    Instrument,
    Model,
    PricingEngine,
    eval_cf_vectorized,
)
from backend.core.market import MarketEnvironment
from backend.core.result_types import (
    ExerciseStyle,
    GreeksResult,
    PricingCapability,
    PricingResult,
)
from backend.engines.fourier.carr_madan import CarrMadanFFTEngine, FFTConfig
from backend.instruments.options import VanillaOption

# =============================================================================
# FFT ENGINE
# =============================================================================


@dataclass
class FFTEngine(PricingEngine):
    """
    FFT pricing engine using Carr-Madan method.

    Prices European options for any model that provides a characteristic
    function. The engine extracts the characteristic function from the
    model and delegates to the underlying CarrMadanFFTEngine.

    Supported Instruments
    ---------------------
    - European vanilla calls and puts (VanillaOption with ExerciseStyle.EUROPEAN)

    Supported Models
    ----------------
    - Any model with characteristic_function() method
    - GBMModel, HestonModel, BatesModel, MertonModel

    Parameters
    ----------
    config : FFTConfig, optional
        FFT configuration (alpha, n_fft, eta)

    Examples
    --------
    engine = FFTEngine()

    # Works with any model that has characteristic function
    option = VanillaOption(strike=100, maturity=0.5, is_call=True)
    model = HestonModel(v0=0.04, kappa=2.0, theta=0.04, alpha=0.3, rho=-0.7)
    market = MarketEnvironment(spot=100, rate=0.05)

    result = engine.price(option, model, market)
    """

    config: FFTConfig | None = None

    def __post_init__(self) -> None:
        """Initialize the underlying FFT engine."""
        if self.config is None:
            self.config = FFTConfig()
        self._fft_engine: CarrMadanFFTEngine = CarrMadanFFTEngine(self.config)

    @property
    def capability(self) -> PricingCapability:
        """This is an FFT engine."""
        return PricingCapability.FFT

    @property
    def supported_exercises(self) -> list[ExerciseStyle]:
        """Only European exercise supported by FFT."""
        return [ExerciseStyle.EUROPEAN]

    def can_price(self, instrument: Instrument, model: Model) -> bool:
        """
        Check if this engine can price the given combination.

        FFTEngine requires:
        - European exercise style
        - Instrument with fixed strike
        - Model supports FFT (has characteristic function)
        """
        if instrument.exercise_style != ExerciseStyle.EUROPEAN:
            return False

        # Only vanilla options — reject exotics (barrier, Asian, etc.)
        if not isinstance(instrument, VanillaOption):
            return False

        return PricingCapability.FFT in model.supported_engines

    def price(
        self,
        instrument: Instrument,
        model: Model,
        market: MarketEnvironment,
    ) -> PricingResult:
        """
        Price a European option using FFT.

        Parameters
        ----------
        instrument : VanillaOption
            European vanilla option
        model : Model
            Model with characteristic function
        market : MarketEnvironment
            Current market conditions

        Returns
        -------
        PricingResult
            FFT price
        """
        if not self.can_price(instrument, model):
            raise ValueError(
                f"FFTEngine cannot price {type(instrument).__name__} "
                f"with {type(model).__name__}"
            )

        # Extract option parameters
        option = instrument  # type: VanillaOption
        s0 = market.spot
        k = option.strike
        t = option.maturity
        r = market.rate
        q = market.dividend_yield

        # Build characteristic function closure
        def cf(u: np.ndarray) -> np.ndarray:
            """Characteristic function for FFT."""
            return eval_cf_vectorized(model, u, s0, t, r, q)

        # Price using FFT
        if option.is_call:
            price = self._fft_engine.price_call(
                characteristic_fn=cf, s0=s0, k=k, t=t, r=r, q=q
            )
        else:
            price = self._fft_engine.price_put(
                characteristic_fn=cf, s0=s0, k=k, t=t, r=r, q=q
            )

        return PricingResult(price=price, engine="FFTEngine", model=model.name)

    def price_strikes(
        self,
        instrument: Instrument,
        model: Model,
        market: MarketEnvironment,
        strikes: np.ndarray,
    ) -> np.ndarray:
        """
        Price multiple strikes efficiently with single FFT.

        Parameters
        ----------
        instrument : VanillaOption
            Template option (strike will be ignored)
        model : Model
            Model with characteristic function
        market : MarketEnvironment
            Current market conditions
        strikes : np.ndarray
            Array of strikes to price

        Returns
        -------
        np.ndarray
            Array of prices
        """
        if not self.can_price(instrument, model):
            raise ValueError(
                f"FFTEngine cannot price {type(instrument).__name__} "
                f"with {type(model).__name__}"
            )

        option = instrument  # type: VanillaOption
        s0 = market.spot
        t = option.maturity
        r = market.rate
        q = market.dividend_yield

        # Build characteristic function closure
        def cf(u: np.ndarray) -> np.ndarray:
            return eval_cf_vectorized(model, u, s0, t, r, q)

        # Price all strikes with single FFT
        return self._fft_engine.price_strikes(
            characteristic_fn=cf,
            s0=s0,
            strikes=strikes,
            t=t,
            r=r,
            is_call=option.is_call,
            q=q,
        )

    def greeks(
        self,
        instrument: Instrument,
        model: Model,
        market: MarketEnvironment,
    ) -> GreeksResult:
        """
        Calculate Greeks via numerical finite differences.

        Note: FFTEngine returns only first-order Greeks (delta, gamma, vega, theta, rho).
        For higher-order Greeks, use the GreeksCalculator class which can compute
        second-order (vanna, volga, charm, veta) and third-order (speed, zomma,
        color, ultima) Greeks numerically.

        Parameters
        ----------
        instrument : Instrument
            The option to calculate Greeks for
        model : Model
            The stochastic model
        market : MarketEnvironment
            Current market conditions

        Returns
        -------
        GreeksResult
            First-order Greeks only (delta, gamma, vega, theta, rho)
        """
        from backend.greeks.numerical import ModelNumericalGreeks

        price = self.price(instrument, model, market).price
        calc = ModelNumericalGreeks()
        num_greeks = calc.calculate(self, instrument, model, market)

        return GreeksResult(
            price=price,
            delta=num_greeks.delta,
            gamma=num_greeks.gamma,
            vega=num_greeks.vega,
            theta=num_greeks.theta,
            rho=num_greeks.rho,
        )

    def price_surface(
        self,
        model: Model,
        market: MarketEnvironment,
        strikes: np.ndarray,
        maturities: np.ndarray,
        is_call: bool = True,
    ) -> np.ndarray:
        """
        Price options across strike-maturity surface.

        Parameters
        ----------
        model : Model
            Model with characteristic function
        market : MarketEnvironment
            Current market conditions
        strikes : np.ndarray
            Array of strikes
        maturities : np.ndarray
            Array of maturities
        is_call : bool
            True for calls, False for puts

        Returns
        -------
        np.ndarray
            2D array of prices [n_strikes x n_maturities]
        """
        s0 = market.spot
        r = market.rate
        q = market.dividend_yield

        # Factory that creates CF for each maturity
        def cf_factory(t: float) -> Callable[[np.ndarray], np.ndarray]:
            def cf(u: np.ndarray) -> np.ndarray:
                return eval_cf_vectorized(model, u, s0, t, r, q)

            return cf

        return self._fft_engine.price_surface(
            characteristic_fn_factory=cf_factory,
            s0=s0,
            strikes=strikes,
            maturities=maturities,
            r=r,
            is_call=is_call,
            q=q,
        )


if __name__ == "__main__":
    from backend.core.market import MarketEnvironment
    from backend.engines import BSAnalyticEngine
    from backend.instruments.options import VanillaOption
    from backend.models.bates import BatesModel
    from backend.models.gbm import GBMModel
    from backend.models.heston import HestonModel
    from backend.models.merton import MertonModel

    print("=" * 50)
    print("FFTEngine Smoke Test")
    print("=" * 50)

    # Create components
    engine = FFTEngine()
    option = VanillaOption(strike=100, maturity=0.5, is_call=True)
    market = MarketEnvironment(spot=100, rate=0.05, dividend_yield=0.02)

    print("\n--- Setup ---")
    print(f"Option: K={option.strike}, T={option.maturity}, Call={option.is_call}")
    print(f"Market: S0={market.spot}, r={market.rate}, q={market.dividend_yield}")

    # Test with GBM (compare to analytical)
    print("\n--- GBM Model (vs Analytical) ---")
    gbm = GBMModel(sigma=0.20)
    fft_result = engine.price(option, gbm, market)
    print(f"FFT Price: ${fft_result.price:.4f}")

    bs_engine = BSAnalyticEngine()
    bs_result = bs_engine.price(option, gbm, market)
    print(f"BS Price: ${bs_result.price:.4f}")
    print(f"Difference: ${abs(fft_result.price - bs_result.price):.6f}")

    # Test with Heston
    print("\n--- Heston Model ---")
    heston = HestonModel(v0=0.04, kappa=2.0, theta=0.04, alpha=0.3, rho=-0.7)
    heston_result = engine.price(option, heston, market)
    print(f"Heston Price: ${heston_result.price:.4f}")
    print(f"Model: {heston_result.model}")

    # Test with Bates
    print("\n--- Bates Model ---")
    bates = BatesModel(
        v0=0.04,
        kappa=2.0,
        theta=0.04,
        alpha=0.3,
        rho=-0.7,
        lam=0.5,
        alpha_j=-0.1,
        sigma_j=0.2,
    )
    bates_result = engine.price(option, bates, market)
    print(f"Bates Price: ${bates_result.price:.4f}")

    # Test with Merton
    print("\n--- Merton Model ---")
    merton = MertonModel(sigma=0.20, lam=0.5, alpha_j=-0.1, sigma_j=0.2)
    merton_result = engine.price(option, merton, market)
    print(f"Merton Price: ${merton_result.price:.4f}")

    # Test put option
    print("\n--- Put Options ---")
    put_option = VanillaOption(strike=100, maturity=0.5, is_call=False)
    for model_name, model in [("GBM", gbm), ("Heston", heston), ("Bates", bates)]:
        put_result = engine.price(put_option, model, market)
        print(f"{model_name} Put: ${put_result.price:.4f}")

    # Test multiple strikes
    print("\n--- Multiple Strikes (Heston) ---")
    strikes = np.array([90, 95, 100, 105, 110])
    prices = engine.price_strikes(option, heston, market, strikes)
    for k, p in zip(strikes, prices):
        print(f"  K={k}: ${p:.4f}")

    # Test price surface
    print("\n--- Price Surface ---")
    maturities = np.array([0.25, 0.5, 1.0])
    surface = engine.price_surface(heston, market, strikes, maturities)
    print(f"Surface shape: {surface.shape}")
    print(f"ATM prices by maturity: {surface[2, :]}")

    # Test can_price
    print("\n--- Compatibility Check ---")
    print(f"Can price European call with Heston: {engine.can_price(option, heston)}")
    print(f"Can price European call with GBM: {engine.can_price(option, gbm)}")

    print("\n" + "=" * 50)
    print("FFTEngine smoke test passed")
    print("=" * 50)

"""
Exotic Analytical Engine
========================

Closed-form pricing engine for exotic options under GBM:
- Barrier Options (Reiner-Rubinstein 1991) -- all 8 types
- Asian Geometric Options (Kemna-Vorst 1990)
- Digital/Binary Options (cash-or-nothing)
- Lookback Options (Goldman-Sosin-Gatto 1979, Conze-Viswanathan 1991)
- Chooser Options (Rubinstein 1991)
- Asset-or-Nothing Options
- Power Options
- Gap Options
- Advanced Haug-catalog exotics registered in ``EXOTIC_PRICER_REGISTRY``

All pricing kernels are Numba-compiled for performance and dispatched uniformly
through ``EXOTIC_PRICER_REGISTRY``. Greeks are computed via central finite
differences aligned with ``GreeksBumpConfig`` defaults from
``backend.greeks.numerical``.

Author: Thomas Vaudescal
Created: 2026
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from backend.core.interfaces import (
    GreeksCapable,
    Instrument,
    Model,
    PricingEngine,
)
from backend.core.market import MarketEnvironment
from backend.core.result_types import (
    ExerciseStyle,
    GreeksResult,
    PricingCapability,
    PricingResult,
)
from backend.engines.exotic._greeks_kernels import (  # noqa: F401
    _exotic_price,
    exotic_calculate_greeks,
    exotic_greeks_batch,
    exotic_greeks_surface,
    exotic_price_param_sweep,
    exotic_price_surface,
)
from backend.engines.exotic._option_types import (  # noqa: F401
    ASIAN_GEO,
    ASSET_OR_NOTHING,
    BARRIER,
    CHOOSER,
    DIGITAL,
    GAP,
    LOOKBACK_FIXED,
    LOOKBACK_FLOATING,
    POWER,
)
from backend.engines.exotic._registry import (
    fd_greeks,
    lookup,
    registry_price,
)
from backend.models.gbm import GBMModel


# =============================================================================
# ENGINE CLASS
# =============================================================================


@dataclass(frozen=True)
class ExoticAnalyticEngine(PricingEngine):
    """
    Analytical pricing engine for exotic options under GBM.

    Dispatches all closed-form exotics (core + Haug catalog) uniformly through
    ``EXOTIC_PRICER_REGISTRY``. Non-GBM models are routed to the model-dependent
    numerical engines (``ExoticFourierEngine`` for terminal exotics under
    FFT-capable models, ``ExoticMonteCarloEngine`` otherwise).

    Examples
    --------
    engine = ExoticAnalyticEngine()
    gbm = GBMModel(sigma=0.25)
    market = MarketEnvironment(spot=100, rate=0.05)

    barrier = BarrierOption(100, 110, 0.25, is_call=True, is_up=True)
    result = engine.price(barrier, gbm, market)
    greeks = engine.greeks(barrier, gbm, market)
    """

    @property
    def capability(self) -> PricingCapability:
        return PricingCapability.ANALYTICAL

    @property
    def supported_exercises(self) -> list[ExerciseStyle]:
        return [ExerciseStyle.EUROPEAN]

    def _numerical_engine(
        self, instrument: Instrument, model: Model
    ) -> PricingEngine:
        """Pick the model-dependent route for a non-GBM exotic.

        Terminal exotics on a characteristic-function (FFT-capable) model take the
        fast Fourier/COS route; everything else (path-dependent exotics, or models
        without a CF such as GARCH) takes Monte-Carlo. Lazily imported so the
        package ``__init__`` never triggers an import cycle through these engines.
        """
        from backend.engines.exotic._fourier_terminal import ExoticFourierEngine
        from backend.engines.exotic.mc_engine import ExoticMonteCarloEngine

        fourier = ExoticFourierEngine()
        if fourier.can_price(instrument, model):
            return fourier
        return ExoticMonteCarloEngine()

    def can_price(self, instrument: Instrument, model: Model) -> bool:
        """
        Check if this engine can price the given combination.

        Under GBM the closed-form registry catalog is used. Under any other
        MC/FFT-capable model (Heston, Bates, Merton, GARCH...) the request is
        routed to the model-dependent numerical engine. For AsianOption, only
        geometric average is supported by the GBM closed form.
        """
        if instrument.exercise_style != ExerciseStyle.EUROPEAN:
            return False

        # Non-GBM models: closed forms are GBM-only, so route to the
        # model-dependent numerical engine (Fourier for terminal exotics, else MC).
        if not isinstance(model, GBMModel):
            return self._numerical_engine(instrument, model).can_price(
                instrument, model
            )

        spec = lookup(instrument)
        if spec is None:
            return False
        return spec.can_price(instrument) if spec.can_price is not None else True

    def price(
        self,
        instrument: Instrument,
        model: Model,
        market: MarketEnvironment,
    ) -> PricingResult:
        """
        Price an exotic option analytically (or via numerical route off-GBM).

        Parameters
        ----------
        instrument : Instrument
            Registered exotic option
        model : Model
            GBMModel for closed-form pricing, or another supported model
        market : MarketEnvironment
            Current market conditions

        Returns
        -------
        PricingResult
            Option price
        """
        if not self.can_price(instrument, model):
            raise ValueError(
                f"ExoticAnalyticEngine cannot price {type(instrument).__name__} "
                f"with {type(model).__name__}"
            )

        # Non-GBM models price through the model-dependent numerical route.
        if not isinstance(model, GBMModel):
            return self._numerical_engine(instrument, model).price(
                instrument, model, market
            )

        spec = lookup(instrument)
        if spec is None:
            raise ValueError(f"Unsupported instrument: {type(instrument).__name__}")

        return PricingResult(
            price=registry_price(spec, instrument, model, market),
            engine="ExoticAnalyticEngine",
            model=model.name,
        )

    def greeks_surface(
        self,
        instrument: Instrument,
        model: Model,
        market: MarketEnvironment,
        spot_range: np.ndarray,
    ) -> dict[str, np.ndarray] | None:
        """First-order Greeks over a spot range in one parallel kernel sweep.

        Returns ``{price, delta, gamma, vega, theta, rho}`` arrays computed by
        the ``@njit(parallel=True)`` ``exotic_greeks_surface`` kernel for specs
        exposing ``kernel_params`` — identical to the per-spot ``greeks()``
        path but paying one Numba dispatch across cores.

        Returns ``None`` for specs without a Numba batch kernel (advanced Haug
        exotics) or non-GBM / unsupported instruments; the caller then falls
        back to the per-spot loop.
        """
        if not isinstance(model, GBMModel) or not self.can_price(instrument, model):
            return None

        spec = lookup(instrument)
        if spec is None or spec.kernel_params is None:
            return None

        kp = spec.kernel_params(instrument)
        spots = np.ascontiguousarray(np.asarray(spot_range, dtype=np.float64))

        # M_min == M_max == 0 => kernel tracks running extreme per spot (= S),
        # matching greeks()'s per-spot M_min == M_max == S for lookbacks.
        matrix = exotic_greeks_surface(
            kp.option_type,
            spots,
            kp.strike,
            instrument.maturity,
            market.rate,
            market.dividend_yield,
            model.sigma,
            kp.is_call,
            kp.barrier,
            0.0,
            0.0,
            kp.is_knock_in,
            kp.is_up,
            kp.rebate,
            kp.payout,
            kp.extra1,
        )
        return {
            "price": matrix[:, 0],
            "delta": matrix[:, 1],
            "gamma": matrix[:, 2],
            "vega": matrix[:, 3],
            "theta": matrix[:, 4],
            "rho": matrix[:, 5],
        }

    def greeks(
        self,
        instrument: Instrument,
        model: Model,
        market: MarketEnvironment,
    ) -> GreeksResult:
        """
        Compute Greeks for exotic options via finite differences.

        Parameters
        ----------
        instrument : Instrument
            Exotic option
        model : Model
            GBM model (closed-form FD) or non-GBM model (Fourier / MC route)
        market : MarketEnvironment
            Current market conditions

        Returns
        -------
        GreeksResult
            Price and first-order Greeks (delta, gamma, vega, theta, rho)
        """
        if not self.can_price(instrument, model):
            raise ValueError(
                f"ExoticAnalyticEngine cannot compute Greeks for "
                f"{type(instrument).__name__} with {type(model).__name__}"
            )

        # Non-GBM models compute Greeks through the model-dependent numerical
        # route (CRN bump-and-reprice for MC, deterministic FD for Fourier).
        if not isinstance(model, GBMModel):
            num_engine = self._numerical_engine(instrument, model)
            if not isinstance(num_engine, GreeksCapable):
                raise TypeError(
                    f"{type(num_engine).__name__} does not implement GreeksCapable"
                )
            return num_engine.greeks(instrument, model, market)

        spec = lookup(instrument)
        if spec is None:
            raise ValueError(f"Unsupported instrument: {type(instrument).__name__}")

        if spec.kernel_params is not None:
            kp = spec.kernel_params(instrument)
            s0: float = market.spot
            m_min = s0 if kp.track_spot_extremes else 0.0
            m_max = s0 if kp.track_spot_extremes else 0.0
            price, delta, gamma, vega, theta, rho = exotic_calculate_greeks(
                option_type=kp.option_type,
                S=s0,
                K=kp.strike,
                T=instrument.maturity,
                r=market.rate,
                q=market.dividend_yield,
                sigma=model.sigma,
                is_call=kp.is_call,
                H=kp.barrier,
                M_min=m_min,
                M_max=m_max,
                is_knock_in=kp.is_knock_in,
                is_up=kp.is_up,
                rebate=kp.rebate,
                payout=kp.payout,
                extra1=kp.extra1,
            )
        else:
            price, delta, gamma, vega, theta, rho = fd_greeks(
                spec, instrument, model, market
            )

        return GreeksResult(
            price=price,
            delta=delta,
            gamma=gamma,
            vega=vega,
            theta=theta,
            rho=rho,
        )

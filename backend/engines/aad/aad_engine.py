"""
AAD Engine
==========

Pricing engine computing Greeks via Adjoint Algorithmic Differentiation.
Uses JAX for reverse-mode AD through Monte Carlo simulation.

Delegates to:
- ModelRegistry / ModelStrategy  (model dispatch)
- PricerFactory                  (pricer construction + cache)
- GreeksComputer                 (first/second-order Greeks via AAD)
- ErrorEstimator                 (MC standard error)

Author: Thomas Vaudescal
Created: 2026
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable

import jax
import jax.numpy as jnp
import numpy as np

from backend.core.interfaces import PricingEngine, Instrument, Model
from backend.core.market import MarketEnvironment
from backend.core.result_types import (
    ExerciseStyle,
    GreeksResult,
    PricingCapability,
    PricingResult,
)
from backend.engines.aad._engine_calibration import _CalibrationMixin
from backend.engines.aad._engine_helpers import (
    build_cached_gbm_pricer,
    compute_n_steps,
    extract_sigma,
    scaled_greeks_result,
)
from backend.engines.aad._engine_strip import _StripBatchMixin
from backend.engines.aad._engine_vol_greeks import _VolGreeksMixin
from backend.greeks.analytic import RHO_SCALE, THETA_SCALE, VEGA_SCALE


@dataclass
class AADEngine(PricingEngine, _StripBatchMixin, _VolGreeksMixin, _CalibrationMixin):
    """Pricing engine with Greeks via Adjoint Algorithmic Differentiation."""

    n_paths: int = 100_000
    n_steps: int | None = None
    use_sobol: bool = False
    use_antithetic: bool = False
    seed: int = 42
    sobol_dim_limit: int = 2048
    use_hessian: bool = False  # Use jax.hessian for 2nd-order Greeks (experimental)

    def __post_init__(self) -> None:
        from backend.engines.aad.model_strategy import ModelRegistry
        from backend.engines.aad.pricer_factory import PricerFactory
        from backend.engines.aad.greeks_computer import GreeksComputer
        from backend.engines.aad.error_estimator import ErrorEstimator

        self._registry = ModelRegistry()
        self._factory = PricerFactory(
            n_paths=self.n_paths,
            use_sobol=self.use_sobol,
            use_antithetic=self.use_antithetic,
            seed=self.seed,
            sobol_dim_limit=self.sobol_dim_limit,
        )
        self._greeks_computer = GreeksComputer()
        self._error_estimator = ErrorEstimator()
        # Memoise strategy lookup by value (model type + sorted parameters)
        # instead of raw id(model) to avoid address-reuse cache poisoning when
        # transient bumped models are garbage-collected.
        self._strategy_cache: dict[tuple[type, tuple[tuple[str, Any], ...]], Any] = {}

    def _get_strategy(self, model: Model) -> Any:
        """Cached :meth:`StrategyRegistry._get` keyed by model type and parameters."""
        try:
            params_key = tuple(sorted(model.get_parameters().items()))
            key = (type(model), params_key)
            hash(key)
        except TypeError:
            return self._registry._get(model)
        cached = self._strategy_cache.get(key)
        if cached is None:
            cached = self._registry._get(model)
            self._strategy_cache[key] = cached
        return cached

    def clear_cache(self) -> None:
        """Clear cached pricers and gradient functions."""
        self._factory.clear_cache()
        self._greeks_computer.clear_cache()
        self._strategy_cache.clear()

    @property
    def capability(self) -> PricingCapability:
        return PricingCapability.AAD

    @property
    def supported_exercises(self) -> list[ExerciseStyle]:
        return [ExerciseStyle.EUROPEAN]

    def can_price(self, instrument: Instrument, model: Model) -> bool:  # type: ignore[override]
        if PricingCapability.AAD not in model.supported_engines:
            return False
        try:
            from backend.core.structured_product import StructuredProduct

            if isinstance(instrument, StructuredProduct):
                return hasattr(instrument, "observation_schedule")
        except ImportError:
            pass
        from backend.instruments.options import (
            DigitalOption,
            BarrierOption,
            VanillaOption,
            AsianOption,
            LookbackOption,
        )

        if isinstance(
            instrument,
            (VanillaOption, DigitalOption, BarrierOption, AsianOption, LookbackOption),
        ):
            return (
                getattr(instrument, "exercise_style", None) in self.supported_exercises
            )
        return False

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _get_n_steps(self, T: float) -> int:
        return compute_n_steps(self.n_steps, T)

    def _select_payoff(
        self,
        instrument: Instrument,
        market: MarketEnvironment | None = None,
        model_or_strategy: Any = None,
    ) -> Any:
        from backend.engines.aad.discontinuity import DiscontinuityHandler

        handler = DiscontinuityHandler()
        S0_ref = float(market.spot) if market is not None else None
        # Accept both Model and ModelStrategy
        if model_or_strategy is not None:
            if hasattr(model_or_strategy, "is_gbm"):
                # It's a strategy
                is_gbm = model_or_strategy.is_gbm
            else:
                # It's a Model -- use cached lookup to check
                strategy = self._get_strategy(model_or_strategy)
                is_gbm = strategy.is_gbm
        else:
            is_gbm = True
        model_type = "gbm" if is_gbm else "non_gbm"
        return handler.build_payoff(instrument, S0_ref=S0_ref, model_type=model_type)

    def _engine_label(self, model: Model) -> str:  # type: ignore[override]
        strategy = self._get_strategy(model)
        name = strategy.name
        if name == "GBM":
            return "AAD Monte Carlo"
        return f"AAD Monte Carlo ({name})"

    def _validate_sobol_dims(self, total_dims: int) -> bool:  # type: ignore[override]
        """Check if Sobol dimension is within quality threshold.
        Returns True if Sobol acceptable, False to fall back to pseudo-random.
        """
        import warnings

        if total_dims > self.sobol_dim_limit:
            warnings.warn(
                f"Sobol dimension ({total_dims}) exceeds limit ({self.sobol_dim_limit}). "
                "Falling back to pseudo-random sampling.",
                stacklevel=3,
            )
            return False
        return True

    def _check_feller(self, strategy: Any, n_steps: int) -> None:
        """Emit Feller condition warning if violated (Heston/Bates)."""
        import warnings

        if not hasattr(strategy, "check_feller"):
            return
        adjusted = strategy.check_feller(n_steps)
        if adjusted > n_steps:
            warnings.warn(
                f"Feller condition violated for {strategy.name}. "
                f"n_steps increased from {n_steps} to {adjusted} for variance stability.",
                stacklevel=2,
            )

    def _emit_pricing_warnings(self, strategy: Any, n_steps: int) -> None:
        """Emit Sobol-fallback and Feller warnings for any pricing/greeks path.

        ``price()`` and ``greeks_profile()`` don't go through ``_build_pricer``
        (they call ``_factory.build_shared_simulation`` directly), so we route
        the warnings through this single helper to keep behaviour consistent.
        """
        if self.use_sobol:
            total_dims = strategy.n_dims * n_steps
            self._validate_sobol_dims(total_dims)
        self._check_feller(strategy, n_steps)

    def _build_pricer(
        self, instrument: Instrument, model: Model, market: MarketEnvironment
    ) -> Callable:
        strategy = self._get_strategy(model)
        spec = self._select_payoff(instrument, market, strategy)
        n_steps = self._get_n_steps(instrument.maturity)
        # Emit warnings for Sobol fallback and Feller violation
        if self.use_sobol:
            total_dims = strategy.n_dims * n_steps
            self._validate_sobol_dims(total_dims)
        self._check_feller(strategy, n_steps)
        return self._factory.build(strategy, spec, n_steps)

    def _build_cached_gbm_pricer(
        self,
        payoff_fn: Callable,
        n_steps: int,
        n_paths: int,
        key: jax.Array,
        S0_ref: float,
        sigma_ref: float,
        r_ref: float,
        q_ref: float,
        T_ref: float,
    ) -> Callable:
        """Build a cached pricer for terminal payoffs (delegates to
        ``build_cached_gbm_pricer``)."""
        return build_cached_gbm_pricer(
            payoff_fn, n_steps, n_paths, key, S0_ref, sigma_ref, r_ref, q_ref, T_ref
        )

    def _get_sigma(self, model: Model) -> float:
        """Extract the volatility parameter (delegates to ``extract_sigma``)."""
        return extract_sigma(model)

    def _build_extended_pricer(
        self, instrument: Instrument, model: Model, market: MarketEnvironment
    ) -> tuple[Callable, Any]:
        """Build extended pricer via PricerFactory for stochvol Greeks."""
        strategy = self._get_strategy(model)
        spec = self._select_payoff(instrument, market, strategy)
        n_steps = self._get_n_steps(instrument.maturity)
        return self._factory.build_extended(strategy, spec, n_steps), strategy

    def _sde_params(self, model: Model) -> dict[str, float]:
        """Extract SDE parameters from model for stochvol Greeks."""
        strategy = self._get_strategy(model)
        params = model.get_parameters()
        return {name: float(params[name]) for name in strategy.extended_param_names}

    # ------------------------------------------------------------------
    # Public API: greeks
    # ------------------------------------------------------------------

    def greeks(
        self,
        instrument: Instrument,
        model: Model,
        market: MarketEnvironment,
        compute_higher_order: bool = False,
    ) -> GreeksResult:
        """Compute price and Greeks via AAD.

        For Heston and Bates models, vega/vanna/volga are always 0.0
        because the pricer's sigma slot is unused -- volatility is
        stochastic and governed by SDE parameters (v0, alpha, kappa, rho)
        captured in the closure. Use dedicated sensitivity methods for
        vol-of-vol Greeks.

        Parameters
        ----------
        compute_higher_order : bool, default False
            When True, compute charm, veta, and speed via bump-on-AAD
            central differences. Adds ~6 extra pricer evaluations.
        """
        sigma = self._get_sigma(model)
        S0 = float(market.spot)
        r = float(market.rate)
        q = float(market.dividend_yield)
        T = float(instrument.maturity)

        strategy = self._get_strategy(model)
        use_stochastic_vol = strategy.name in ("Heston", "Bates")

        if use_stochastic_vol:
            # Delegate to GreeksComputer.stochvol_greeks_full()
            extended_pricer, _ = self._build_extended_pricer(instrument, model, market)
            sde_params = self._sde_params(model)
            (
                price_val,
                delta,
                vega,
                rho_greek,
                _div_sens,
                theta,
                gamma,
                vanna,
                volga,
                higher,
            ) = self._greeks_computer.stochvol_greeks_full(
                extended_pricer,
                S0,
                r,
                q,
                T,
                sde_params=sde_params,
                param_names=strategy.extended_param_names,
                compute_higher_order=compute_higher_order,
            )
            return scaled_greeks_result(
                price=price_val,
                delta=delta,
                gamma=gamma,
                vega=vega,
                theta=theta,
                rho=rho_greek,
                vanna=vanna,
                volga=volga,
                charm=higher["charm"],
                veta=higher["veta"],
                speed=higher["speed"],
            )

        # Non-stochvol path
        pricer = self._build_pricer(instrument, model, market)
        spec = self._select_payoff(instrument, market, strategy)

        if self.use_hessian:
            # Exact 2nd-order Greeks via jax.hessian (one pass)
            price_val, delta, vega, rho_greek, _div_sens, dv_dt = (
                self._greeks_computer._order1_aad(pricer, S0, sigma, r, q, T)
            )
            theta = -float(dv_dt)

            from backend.engines.aad.discontinuity import SmoothingMethod

            if spec.smoothing_method == SmoothingMethod.LRM and strategy.is_gbm:
                lrm_d, lrm_v = self._greeks_computer._lrm_greeks(
                    spec,
                    S0,
                    sigma,
                    r,
                    q,
                    T,
                    self.n_paths,
                    self._get_n_steps(T),
                    self.seed,
                )
                delta = lrm_d
                vega = lrm_v

            hessian_fn = jax.hessian(pricer, argnums=(0, 1))
            H = hessian_fn(S0, sigma, r, q, T)
            gamma = float(H[0][0])
            vanna = float(H[0][1])
            volga = float(H[1][1])
            price_val = float(price_val)

            # Higher-order via bump-on-AAD for hessian path
            if compute_higher_order:
                higher = self._greeks_computer._higher_order(
                    pricer,
                    S0,
                    sigma,
                    r,
                    q,
                    T,
                    strategy,
                )
            else:
                higher = {"charm": 0.0, "veta": 0.0, "speed": 0.0}

            return scaled_greeks_result(
                price=price_val,
                delta=delta,
                gamma=gamma,
                vega=vega,
                theta=theta,
                rho=rho_greek,
                vanna=vanna,
                volga=volga,
                charm=higher["charm"],
                veta=higher["veta"],
                speed=higher["speed"],
            )

        # Standard GreeksComputer path (non-hessian, non-stochvol)
        lrm_context = {
            "n_paths": self.n_paths,
            "n_steps": self._get_n_steps(T),
            "seed": self.seed,
        }
        result = self._greeks_computer.compute(
            pricer,
            S0,
            sigma,
            r,
            q,
            T,
            spec=spec,
            strategy=strategy,
            compute_higher_order=compute_higher_order,
            lrm_context=lrm_context,
        )
        return scaled_greeks_result(
            price=result.price,
            delta=result.delta,
            gamma=result.gamma,
            vega=result.vega,
            theta=result.theta,
            rho=result.rho,
            vanna=result.vanna,
            volga=result.volga,
            charm=result.charm,
            veta=result.veta,
            speed=result.speed,
        )

    # ------------------------------------------------------------------
    # Public API: greeks_profile
    # ------------------------------------------------------------------

    def greeks_profile(
        self,
        instrument: Instrument,
        model: Model,
        market: MarketEnvironment,
        spot_range: np.ndarray,
    ) -> dict[str, np.ndarray]:
        """Compute Greeks at each spot in spot_range.

        Builds pricer ONCE, reuses JIT-compiled function and Sobol samples.
        Evaluates at each spot via loop (vmap avoided to keep same Sobol
        samples across evaluations for consistent variance reduction).
        """
        sigma = self._get_sigma(model)
        r = float(market.rate)
        q = float(market.dividend_yield)
        T = float(instrument.maturity)

        pricer = self._build_pricer(instrument, model, market)

        value_and_grad_fn = jax.value_and_grad(pricer, argnums=(0, 1, 2, 3, 4))
        delta_fn = jax.grad(pricer, argnums=0)

        results = {k: [] for k in ["price", "delta", "gamma", "vega", "theta", "rho"]}

        for S0_val in spot_range:
            S0 = float(S0_val)
            price_val, (delta, vega, rho_greek, _div_sens, dv_dt) = value_and_grad_fn(
                S0, sigma, r, q, T
            )
            theta = -float(dv_dt)

            # Gamma via bump-on-delta
            h_s = max(abs(S0) * 0.001, 1e-8)
            delta_up = delta_fn(S0 + h_s, sigma, r, q, T)
            delta_dn = delta_fn(S0 - h_s, sigma, r, q, T)
            gamma = (delta_up - delta_dn) / (2.0 * h_s)

            results["price"].append(float(price_val))
            results["delta"].append(float(delta))
            results["gamma"].append(float(gamma))
            results["vega"].append(float(vega) / VEGA_SCALE)
            results["theta"].append(theta / THETA_SCALE)
            results["rho"].append(float(rho_greek) / RHO_SCALE)

        return {k: np.array(v) for k, v in results.items()}

    # ------------------------------------------------------------------
    # Public API: price_and_greeks, price
    # ------------------------------------------------------------------

    def price_and_greeks(
        self,
        instrument: Instrument,
        model: Model,
        market: MarketEnvironment,
    ) -> tuple[PricingResult, GreeksResult]:
        greeks_result = self.greeks(instrument, model, market)
        price_result = PricingResult(
            price=greeks_result.price,
            engine=self._engine_label(model),
            model=model.name,
        )
        return price_result, greeks_result

    def price(
        self,
        instrument: Instrument,
        model: Model,
        market: MarketEnvironment,
    ) -> PricingResult:
        if not self.can_price(instrument, model):
            raise ValueError(
                f"AADEngine cannot price {type(instrument).__name__} "
                f"with {model.name} model"
            )

        sigma = self._get_sigma(model)
        S0 = float(market.spot)
        r = float(market.rate)
        q = float(market.dividend_yield)
        T = float(instrument.maturity)

        # Single simulation: compute price + stderr from same payoffs
        strategy = self._get_strategy(model)
        spec = self._select_payoff(instrument, market, strategy)
        n_steps = self._get_n_steps(T)
        self._emit_pricing_warnings(strategy, n_steps)
        simulate_fn = self._factory.build_shared_simulation(strategy, n_steps)
        paths = simulate_fn(S0, sigma, r, q, T)

        from backend.engines.aad.pricer_factory import apply_payoff
        from backend.engines.aad.error_estimator import ErrorEstimator

        payoffs = apply_payoff(spec, paths)
        price_val = float(jnp.exp(-r * T) * jnp.mean(payoffs))
        stderr = ErrorEstimator.estimate_from_payoffs(payoffs, r, T, self.n_paths)

        return PricingResult(
            price=price_val,
            engine=self._engine_label(model),
            model=model.name,
            error=stderr,
        )


if __name__ == "__main__":
    print("=" * 50)
    print("AAD Engine Smoke Test")
    print("=" * 50)

    from backend.instruments.options import VanillaOption
    from backend.models.gbm import GBMModel
    from backend.core.market import MarketEnvironment

    engine = AADEngine(n_paths=50_000, seed=42)
    model = GBMModel(sigma=0.2)
    call = VanillaOption(strike=100, maturity=1.0, is_call=True)
    market = MarketEnvironment(spot=100, rate=0.05, dividend_yield=0.0)

    # Test 1: can_price
    print(f"\ncan_price: {engine.can_price(call, model)}")
    assert engine.can_price(call, model)

    # Test 2: price
    result = engine.price(call, model, market)
    print(f"Price: {result.price:.4f}")
    print(f"Engine: {result.engine}")
    print(f"Model: {result.model}")
    print(f"Stderr: {result.error:.4f}")
    assert result.price > 0
    assert result.error > 0

    # Test 3: greeks
    greeks = engine.greeks(call, model, market)
    print("\nGreeks:")
    print(f"  Delta: {greeks.delta:.4f}")
    print(f"  Gamma: {greeks.gamma:.6f}")
    print(f"  Vega:  {greeks.vega:.4f}")
    print(f"  Theta: {greeks.theta:.4f}")
    print(f"  Rho:   {greeks.rho:.4f}")
    assert 0 < greeks.delta < 1
    assert greeks.vega > 0

    # Test 4: price_strip
    instruments = [
        VanillaOption(strike=K, maturity=1.0, is_call=True) for K in [90, 100, 110]
    ]
    strip = engine.price_strip(instruments, model, market)
    print(f"\nStrip prices: {[f'{r.price:.2f}' for r in strip]}")
    assert strip[0].price > strip[1].price > strip[2].price  # call monotonicity

    # Test 5: capability
    from backend.core.result_types import PricingCapability

    print(f"\nCapability: {engine.capability}")
    assert engine.capability == PricingCapability.AAD

    print("\nAll smoke tests passed")

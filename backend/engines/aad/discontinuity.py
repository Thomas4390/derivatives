"""
Discontinuity Detector & Dispatch
==================================

Inspects instrument type and selects the appropriate smoothing strategy
for differentiable pricing via AAD.

Strategy mapping (model-aware):
    SMOOTH  -> Pure AAD (vanilla payoffs, no smoothing needed)
    DIGITAL -> LRM under GBM, sigmoid custom_vjp otherwise
    BARRIER -> Vibrato under GBM, sigmoid custom_vjp otherwise
    TRIGGER -> Sigmoid custom_vjp (autocallable observation logic)

References:
    - Vibrato: Giles (2008), analytical conditioning on S_{t-1}
    - LRM: Glasserman (2003), likelihood ratio / score function method
    - Sigmoid: Savine (2018), smooth indicator via normal CDF

Author: Thomas Vaudescal
Created: 2026
"""

from __future__ import annotations

import enum
import warnings
from typing import Any, Callable, NamedTuple


class SmoothingMethod(enum.Enum):
    """Smoothing strategy for the backward (gradient) pass."""

    NONE = "none"  # Payoffs lisses — pure AAD pathwise
    SIGMOID = "sigmoid"  # custom_vjp indicator (smooth backward)
    VIBRATO = "vibrato"  # Analytical conditioning on S_{t-1} (GBM barriers)
    LRM = "lrm"  # Likelihood ratio / score function (GBM digitals)


class PayoffSpec(NamedTuple):
    """Specification returned by DiscontinuityHandler.build_payoff.

    Attributes
    ----------
    fn : Callable
        Payoff function: fn(S_T) for terminal, fn(paths) for path-dependent.
    path_dependent : bool
        True when fn expects full paths (n_paths, n_steps+1) instead of S_T.
    smoothing_method : SmoothingMethod
        Which smoothing strategy the pricer should use for Greeks.
    instrument_params : dict or None
        Instrument-specific parameters (strike, barrier, etc.) needed by
        vibrato/LRM at pricer-build time.
    """

    fn: Callable
    path_dependent: bool = False
    smoothing_method: SmoothingMethod = SmoothingMethod.NONE
    instrument_params: dict | None = None
    cache_tag: str = ""


class DiscontinuityType(enum.Enum):
    SMOOTH = "smooth"
    BARRIER = "barrier"
    TRIGGER = "trigger"
    DIGITAL = "digital"


class DiscontinuityHandler:
    """Classifies instruments and builds the appropriate payoff function."""

    def classify(self, instrument: Any) -> DiscontinuityType:
        from backend.instruments.options import (
            VanillaOption,
            DigitalOption,
            BarrierOption,
        )

        if isinstance(instrument, DigitalOption):
            return DiscontinuityType.DIGITAL

        if isinstance(instrument, BarrierOption):
            return DiscontinuityType.BARRIER

        if isinstance(instrument, VanillaOption):
            return DiscontinuityType.SMOOTH

        from backend.instruments.options import AsianOption

        if isinstance(instrument, AsianOption):
            # Asian payoff has a kink at avg=K, but path averaging regularises
            # the distribution — smooth classification is acceptable for AAD.
            return DiscontinuityType.SMOOTH

        from backend.instruments.options import LookbackOption

        if isinstance(instrument, LookbackOption):
            # Lookback payoffs use jnp.min/jnp.max over the path. The gradient
            # is zero for all steps except the extremum, which can bias vega
            # estimates. However, the kink is on a measure-zero set and the
            # payoff itself is continuous, so SMOOTH classification is acceptable
            # for first-order Greeks. Second-order Greeks (gamma, volga) may
            # exhibit higher variance than for vanilla payoffs.
            return DiscontinuityType.SMOOTH

        try:
            from backend.core.structured_product import StructuredProduct

            if isinstance(instrument, StructuredProduct):
                return DiscontinuityType.TRIGGER
        except ImportError:
            pass

        warnings.warn(
            f"Unknown instrument type '{type(instrument).__name__}'"
            " — defaulting to SMOOTH (pure AAD).",
            stacklevel=2,
        )
        return DiscontinuityType.SMOOTH

    def build_payoff(
        self,
        instrument: Any,
        S0_ref: float | None = None,
        model_type: str = "gbm",
    ) -> PayoffSpec:
        """Build the appropriate payoff function for the instrument.

        Parameters
        ----------
        instrument : Instrument or StructuredProduct
            The instrument to build a payoff for.
        S0_ref : float, optional
            Reference spot price from market data, used for barrier levels
            in autocallable products. When provided, barrier levels remain
            stable during gradient computation (spot bumps).
        model_type : str, default "gbm"
            Model type hint for smoothing method selection. "gbm" enables
            Vibrato (barriers) and LRM (digitals). Any other value falls
            back to sigmoid smoothing for all discontinuities.

        Returns
        -------
        PayoffSpec
            Named tuple with (fn, path_dependent, smoothing_method,
            instrument_params) fields.
        """
        disc_type = self.classify(instrument)
        use_gbm = model_type == "gbm"

        if disc_type == DiscontinuityType.SMOOTH:
            from backend.instruments.options import AsianOption

            if isinstance(instrument, AsianOption):
                return self._build_asian_payoff(instrument)
            from backend.instruments.options import LookbackOption

            if isinstance(instrument, LookbackOption):
                return self._build_lookback_payoff(instrument)
            return self._build_vanilla_payoff(instrument)
        if disc_type == DiscontinuityType.DIGITAL:
            return self._build_digital_payoff(instrument, use_gbm=use_gbm)
        if disc_type == DiscontinuityType.BARRIER:
            return self._build_barrier_payoff(instrument, use_gbm=use_gbm)
        if disc_type == DiscontinuityType.TRIGGER:
            return self._build_trigger_payoff(instrument, S0_ref=S0_ref)

        raise ValueError(
            f"Unhandled DiscontinuityType: {disc_type!r}. "
            "Add a branch to build_payoff()."
        )

    def _build_vanilla_payoff(self, instrument: Any) -> PayoffSpec:
        from backend.engines.aad.payoffs import european_call, european_put

        K = instrument.strike
        if instrument.is_call:
            return PayoffSpec(
                fn=lambda S_T: european_call(S_T, K), cache_tag=f"call_K{K}"
            )
        return PayoffSpec(fn=lambda S_T: european_put(S_T, K), cache_tag=f"put_K{K}")

    def _build_digital_payoff(
        self, instrument: Any, use_gbm: bool = True
    ) -> PayoffSpec:
        from backend.engines.aad.payoffs import digital_call, digital_put

        payout = getattr(instrument, "payout", 1.0)
        if instrument.is_call:

            def fn(S_T):
                return payout * digital_call(S_T, instrument.strike)
        else:

            def fn(S_T):
                return payout * digital_put(S_T, instrument.strike)

        if use_gbm:
            # LRM: score function method — unbiased Greeks for digitals
            return PayoffSpec(
                fn=fn,
                smoothing_method=SmoothingMethod.LRM,
                cache_tag=f"digital_{'call' if instrument.is_call else 'put'}_K{instrument.strike}",
                instrument_params={
                    "strike": instrument.strike,
                    "is_call": instrument.is_call,
                    "payout": payout,
                },
            )
        # Non-GBM: fall back to sigmoid custom_vjp (current behaviour)
        return PayoffSpec(
            fn=fn,
            smoothing_method=SmoothingMethod.SIGMOID,
            cache_tag=f"digital_{'call' if instrument.is_call else 'put'}_K{instrument.strike}_sig",
        )

    def _build_barrier_payoff(
        self, instrument: Any, use_gbm: bool = True
    ) -> PayoffSpec:
        from backend.engines.aad.payoffs import barrier_payoff

        def fn(paths):
            return barrier_payoff(
                paths,
                instrument.strike,
                instrument.barrier,
                instrument.is_up,
                instrument.is_knock_in,
                instrument.is_call,
            )

        if use_gbm:
            # Vibrato: analytical conditioning on S_{t-1} per step
            return PayoffSpec(
                fn=fn,
                path_dependent=True,
                smoothing_method=SmoothingMethod.VIBRATO,
                instrument_params={
                    "strike": instrument.strike,
                    "barrier": instrument.barrier,
                    "is_up": instrument.is_up,
                    "is_knock_in": instrument.is_knock_in,
                    "is_call": instrument.is_call,
                },
            )
        # Non-GBM: fall back to sigmoid custom_vjp
        return PayoffSpec(
            fn=fn,
            path_dependent=True,
            smoothing_method=SmoothingMethod.SIGMOID,
        )

    def _build_asian_payoff(self, instrument: Any) -> PayoffSpec:
        from backend.engines.aad.payoffs import asian_call_payoff, asian_put_payoff

        if instrument.is_call:
            return PayoffSpec(
                fn=lambda paths: asian_call_payoff(paths, instrument.strike),
                path_dependent=True,
            )
        return PayoffSpec(
            fn=lambda paths: asian_put_payoff(paths, instrument.strike),
            path_dependent=True,
        )

    def _build_lookback_payoff(self, instrument: Any) -> PayoffSpec:
        from backend.engines.aad.payoffs import (
            lookback_floating_call,
            lookback_floating_put,
        )

        if instrument.is_call:
            return PayoffSpec(fn=lookback_floating_call, path_dependent=True)
        return PayoffSpec(fn=lookback_floating_put, path_dependent=True)

    def _build_trigger_payoff(
        self, instrument: Any, S0_ref: float | None = None
    ) -> PayoffSpec:
        from backend.engines.aad.payoffs import autocallable_payoff
        import jax.numpy as jnp

        obs_schedule = instrument.observation_schedule
        autocall_barrier = getattr(instrument, "autocall_trigger", 1.0)
        coupon_barrier = getattr(instrument, "coupon_barrier", autocall_barrier)
        coupon_rate = getattr(instrument, "coupon_rate", 0.05)
        ki_barrier = getattr(instrument, "ki_barrier", 0.6)
        notional = instrument.notional

        # Capture S0_ref as a stable constant from market data, not from paths
        captured_S0_ref = S0_ref

        def payoff_fn(paths):
            n_steps = paths.shape[1] - 1
            # Use market-sourced S0_ref if available, else fall back to paths
            ref = captured_S0_ref if captured_S0_ref is not None else paths[0, 0]
            # Map observation times to step indices proportionally
            obs_indices = jnp.array(
                [
                    int(round(t / instrument.maturity * n_steps))
                    for t in obs_schedule.times
                ],
                dtype=jnp.int32,
            )
            # Clamp indices to valid range
            obs_indices = jnp.clip(obs_indices, 1, n_steps)
            return autocallable_payoff(
                paths,
                obs_indices,
                autocall_barrier=autocall_barrier,
                coupon_barrier=coupon_barrier,
                coupon_rate=coupon_rate,
                ki_barrier=ki_barrier,
                notional=notional,
                S0_ref=ref,
            )

        return PayoffSpec(
            fn=payoff_fn,
            path_dependent=True,
            smoothing_method=SmoothingMethod.SIGMOID,
        )


# =============================================================================
# Smoke Test
# =============================================================================

if __name__ == "__main__":
    print("=" * 50)
    print("Discontinuity Handler Smoke Test")
    print("=" * 50)

    from backend.instruments.options import (
        VanillaOption,
        DigitalOption,
        BarrierOption,
        AsianOption,
        LookbackOption,
    )

    handler = DiscontinuityHandler()

    # --- Classify instruments ---
    print("\nTest 1: Classify VanillaOption")
    vanilla = VanillaOption(strike=100, maturity=1.0, is_call=True)
    result = handler.classify(vanilla)
    print(f"  VanillaOption -> {result}")
    assert result == DiscontinuityType.SMOOTH, f"Expected SMOOTH, got {result}"

    print("\nTest 2: Classify DigitalOption")
    digital = DigitalOption(strike=100, maturity=1.0, is_call=True)
    result = handler.classify(digital)
    print(f"  DigitalOption -> {result}")
    assert result == DiscontinuityType.DIGITAL, f"Expected DIGITAL, got {result}"

    print("\nTest 3: Classify BarrierOption")
    barrier = BarrierOption(
        strike=100,
        barrier=120,
        maturity=1.0,
        is_call=True,
        is_up=True,
        is_knock_in=False,
    )
    result = handler.classify(barrier)
    print(f"  BarrierOption -> {result}")
    assert result == DiscontinuityType.BARRIER, f"Expected BARRIER, got {result}"

    print("\nTest 4: Classify AsianOption")
    asian = AsianOption(strike=100, maturity=1.0, is_call=True)
    result = handler.classify(asian)
    print(f"  AsianOption -> {result}")
    assert result == DiscontinuityType.SMOOTH, f"Expected SMOOTH, got {result}"

    print("\nTest 5: Classify LookbackOption")
    lookback = LookbackOption(maturity=1.0, is_call=True)
    result = handler.classify(lookback)
    print(f"  LookbackOption -> {result}")
    assert result == DiscontinuityType.SMOOTH, f"Expected SMOOTH, got {result}"

    # --- build_payoff: terminal payoffs ---
    print("\nTest 6: build_payoff for VanillaOption (not path-dependent)")
    spec = handler.build_payoff(vanilla)
    print(f"  PayoffSpec.path_dependent = {spec.path_dependent}")
    print(f"  PayoffSpec.smoothing_method = {spec.smoothing_method}")
    assert not spec.path_dependent, "Vanilla payoff must not be path-dependent"
    assert callable(spec.fn), "PayoffSpec.fn must be callable"
    assert spec.smoothing_method == SmoothingMethod.NONE, "Vanilla must be NONE"

    print("\nTest 7: build_payoff for DigitalOption (GBM -> LRM)")
    spec_d = handler.build_payoff(digital, model_type="gbm")
    print(f"  PayoffSpec.smoothing_method = {spec_d.smoothing_method}")
    assert not spec_d.path_dependent, "Digital payoff must not be path-dependent"
    assert spec_d.smoothing_method == SmoothingMethod.LRM, "Digital+GBM must be LRM"
    assert spec_d.instrument_params is not None, "LRM needs instrument_params"

    print("\nTest 7b: build_payoff for DigitalOption (non-GBM -> SIGMOID)")
    spec_d2 = handler.build_payoff(digital, model_type="non_gbm")
    print(f"  PayoffSpec.smoothing_method = {spec_d2.smoothing_method}")
    assert spec_d2.smoothing_method == SmoothingMethod.SIGMOID, (
        "Digital+non-GBM must be SIGMOID"
    )

    print("\nTest 8: build_payoff for BarrierOption (GBM -> VIBRATO)")
    spec_b = handler.build_payoff(barrier, model_type="gbm")
    print(f"  PayoffSpec.smoothing_method = {spec_b.smoothing_method}")
    assert spec_b.path_dependent, "Barrier payoff must be path-dependent"
    assert spec_b.smoothing_method == SmoothingMethod.VIBRATO, (
        "Barrier+GBM must be VIBRATO"
    )
    assert spec_b.instrument_params is not None, "Vibrato needs instrument_params"

    print("\nTest 8b: build_payoff for BarrierOption (non-GBM -> SIGMOID)")
    spec_b2 = handler.build_payoff(barrier, model_type="non_gbm")
    print(f"  PayoffSpec.smoothing_method = {spec_b2.smoothing_method}")
    assert spec_b2.smoothing_method == SmoothingMethod.SIGMOID, (
        "Barrier+non-GBM must be SIGMOID"
    )

    print("\nTest 9: build_payoff for AsianOption (path-dependent)")
    spec_a = handler.build_payoff(asian)
    print(f"  PayoffSpec.path_dependent = {spec_a.path_dependent}")
    assert spec_a.path_dependent, "Asian payoff must be path-dependent"
    assert spec_a.smoothing_method == SmoothingMethod.NONE, "Asian must be NONE"

    print("\nTest 10: build_payoff for LookbackOption (path-dependent)")
    spec_lb = handler.build_payoff(lookback)
    print(f"  PayoffSpec.path_dependent = {spec_lb.path_dependent}")
    assert spec_lb.path_dependent, "Lookback payoff must be path-dependent"
    assert spec_lb.smoothing_method == SmoothingMethod.NONE, "Lookback must be NONE"

    # --- Functional check: vanilla payoff fn produces correct values ---
    print("\nTest 11: VanillaOption payoff fn correctness")
    import jax.numpy as jnp

    S_T = jnp.array([110.0, 90.0, 100.0])
    payoffs_out = spec.fn(S_T)
    print(f"  vanilla call payoffs({S_T}): {payoffs_out}")
    assert float(payoffs_out[0]) == 10.0, "ITM call: 110 - 100 = 10"
    assert float(payoffs_out[1]) == 0.0, "OTM call: max(90-100,0) = 0"
    assert float(payoffs_out[2]) == 0.0, "ATM call: max(100-100,0) = 0"

    # --- Unknown instrument defaults to SMOOTH with a warning ---
    print("\nTest 12: Unknown instrument defaults to SMOOTH (with warning)")
    import warnings

    class _FakeInstrument:
        pass

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        result_unknown = handler.classify(_FakeInstrument())
    print(f"  Unknown instrument -> {result_unknown}")
    assert result_unknown == DiscontinuityType.SMOOTH, "Unknown must default to SMOOTH"
    assert len(caught) == 1, "Must emit exactly one warning"
    assert issubclass(caught[0].category, UserWarning)

    print("\n✓ All smoke tests passed")

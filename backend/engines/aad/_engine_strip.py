"""
AAD Engine — strip / batch portfolio convenience (mixin)
========================================================

Method group extracted verbatim from ``AADEngine`` (behavior-preserving
code-movement): price/greeks a *strip* of same-maturity instruments on one
shared simulation, and batch pricing grouped by maturity.

These methods are stateful — they read ``self.n_paths``/``self.seed`` and call
``self._factory``/``self._greeks_computer``/``self._get_strategy`` etc. — so they
live on a mixin that ``AADEngine`` inherits; every method still resolves on the
engine instance via the MRO with zero call-site changes. See
``_engine_protocol._AADEngineCore`` for the typed view of ``self``.

Author: Thomas Vaudescal
Created: 2026
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import jax
import jax.numpy as jnp

from backend.core.interfaces import Instrument, Model
from backend.core.market import MarketEnvironment
from backend.core.result_types import GreeksResult, PricingResult
from backend.engines.aad._engine_helpers import scaled_greeks_result

if TYPE_CHECKING:
    from backend.engines.aad._engine_protocol import _AADEngineCore

    _Base = _AADEngineCore
else:
    _Base = object


class _StripBatchMixin(_Base):
    """Strip/batch pricing & Greeks convenience methods for ``AADEngine``."""

    def price_strip(
        self,
        instruments: list[Instrument],
        model: Model,
        market: MarketEnvironment,
    ) -> list[PricingResult]:
        """Price multiple instruments sharing same maturity/model/market.
        Single simulation, multiple payoff evaluations.
        Precondition: all instruments must have the same maturity.
        """
        if not instruments:
            return []

        # Validate uniform maturity
        maturities = {inst.maturity for inst in instruments}
        if len(maturities) > 1:
            raise ValueError(
                "price_strip requires all instruments to have the same maturity"
            )

        strategy = self._get_strategy(model)
        n_steps = self._get_n_steps(instruments[0].maturity)

        sigma = self._get_sigma(model)
        S0 = float(market.spot)
        r = float(market.rate)
        q = float(market.dividend_yield)
        T = float(instruments[0].maturity)

        # Simulate once via factory shared simulation
        simulate_fn = self._factory.build_shared_simulation(strategy, n_steps)
        spot_paths = simulate_fn(S0, sigma, r, q, T)

        # Evaluate each instrument's payoff
        from backend.engines.aad.pricer_factory import apply_payoff

        results = []
        for inst in instruments:
            spec = self._select_payoff(inst, market, strategy)
            payoffs = apply_payoff(spec, spot_paths)
            price_val = float(jnp.exp(-r * T) * jnp.mean(payoffs))
            results.append(
                PricingResult(
                    price=price_val,
                    engine=self._engine_label(model),
                    model=model.name,
                )
            )

        return results

    def greeks_strip(
        self,
        instruments: list,
        model: Model,
        market: MarketEnvironment,
    ) -> list[GreeksResult]:
        """Compute Greeks for a strip of instruments (same maturity/model).

        Uses a single shared simulation for all instruments. Each instrument
        gets its own payoff evaluated on the shared paths, with AAD gradients
        computed per-payoff.

        Precondition: all instruments must have the same maturity.
        """
        if not instruments:
            return []

        maturities = {inst.maturity for inst in instruments}
        if len(maturities) > 1:
            raise ValueError(
                "greeks_strip requires all instruments to have the same maturity"
            )

        strategy = self._get_strategy(model)
        n_steps = self._get_n_steps(instruments[0].maturity)

        sigma = self._get_sigma(model)
        S0 = float(market.spot)
        r = float(market.rate)
        q = float(market.dividend_yield)
        T = float(instruments[0].maturity)

        simulate_fn = self._factory.build_shared_simulation(strategy, n_steps)

        results = []
        for inst in instruments:
            spec = self._select_payoff(inst, market, strategy)
            _payoff_fn = spec.fn
            _pd = spec.path_dependent

            @jax.jit
            def pricer(S0, sigma, r, q, T, __pf=_payoff_fn, __pd=_pd):
                paths = simulate_fn(S0, sigma, r, q, T)
                payoffs = __pf(paths) if __pd else __pf(paths[:, -1])
                return jnp.exp(-r * T) * jnp.mean(payoffs)

            lrm_context = {
                "n_paths": self.n_paths,
                "n_steps": n_steps,
                "seed": self.seed,
            }
            raw = self._greeks_computer.compute(
                pricer,
                S0,
                sigma,
                r,
                q,
                T,
                spec=spec,
                strategy=strategy,
                compute_higher_order=False,
                lrm_context=lrm_context,
            )
            results.append(
                scaled_greeks_result(
                    price=raw.price,
                    delta=raw.delta,
                    gamma=raw.gamma,
                    vega=raw.vega,
                    theta=raw.theta,
                    rho=raw.rho,
                    vanna=raw.vanna,
                    volga=raw.volga,
                    charm=raw.charm,
                    veta=raw.veta,
                    speed=raw.speed,
                )
            )

        return results

    def price_batch(
        self,
        instruments: list[Instrument],
        model: Model,
        market: MarketEnvironment,
    ) -> list[PricingResult]:
        """Price instruments, grouping by maturity for efficiency.

        Instruments with the same maturity share a single simulation.
        """
        from collections import defaultdict

        # Group by maturity
        groups = defaultdict(list)
        for i, inst in enumerate(instruments):
            groups[inst.maturity].append((i, inst))

        results = [None] * len(instruments)
        for _, group in groups.items():
            group_instruments = [inst for _, inst in group]
            group_results = self.price_strip(group_instruments, model, market)
            for (orig_idx, _), res in zip(group, group_results):
                results[orig_idx] = res

        return results

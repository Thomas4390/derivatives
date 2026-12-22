"""
Pricer Factory
==============

Generic pricer builder that replaces the 7 duplicated ``_build_*_pricer()``
methods in AADEngine with a single ``PricerFactory.build()`` method.

The factory delegates simulation to a :class:`ModelStrategy` and payoff
evaluation to a :class:`PayoffSpec`, handling Sobol/antithetic variance
reduction and vibrato smoothing transparently.

Author: Thomas Vaudescal
Created: 2026
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Callable

import jax
import jax.numpy as jnp

from backend.engines.aad.discontinuity import PayoffSpec, SmoothingMethod
from backend.engines.aad.variance_reduction import (
    antithetic_paths,
    sobol_normal_samples,
)

if TYPE_CHECKING:
    from backend.engines.aad.model_strategy import ModelStrategy


# =============================================================================
# Module-level helper
# =============================================================================


def apply_payoff(spec: PayoffSpec, paths: jax.Array) -> jax.Array:
    """Apply the payoff function from *spec* to simulated *paths*.

    Parameters
    ----------
    spec : PayoffSpec
        Payoff specification (fn, path_dependent flag, etc.).
    paths : jnp.ndarray
        Simulated price paths of shape ``(n_paths, n_steps+1)``.

    Returns
    -------
    jnp.ndarray
        Payoff values of shape ``(n_paths,)``.
    """
    if spec.path_dependent:
        return spec.fn(paths)
    return spec.fn(paths[:, -1])


# =============================================================================
# PricerFactory
# =============================================================================


class PricerFactory:
    """Build JIT-compiled pricer closures for any ModelStrategy + PayoffSpec.

    Handles:
    * Sobol quasi-random / pseudo-random path generation
    * Antithetic variates (1-D and multi-dim)
    * Feller condition adjustment (delegated to strategy)
    * Vibrato smoothing for barrier payoffs under GBM
    * Simple dict cache keyed on (strategy, spec, n_steps)

    Parameters
    ----------
    n_paths : int
        Number of Monte Carlo paths.
    use_sobol : bool
        Whether to prefer Sobol quasi-random sampling.
    use_antithetic : bool
        Whether to double paths via antithetic variates.
    seed : int
        Seed for Sobol scrambling / PRNG key generation.
    sobol_dim_limit : int
        Maximum total Sobol dimensions before falling back to pseudo-random.
    """

    def __init__(
        self,
        n_paths: int,
        use_sobol: bool,
        use_antithetic: bool,
        seed: int,
        sobol_dim_limit: int = 2048,
    ) -> None:
        self._n_paths = n_paths
        self._use_sobol = use_sobol
        self._use_antithetic = use_antithetic
        self._seed = seed
        self._sobol_dim_limit = sobol_dim_limit
        self._cache: dict[tuple, Callable] = {}

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def build(
        self,
        strategy: ModelStrategy,
        spec: PayoffSpec,
        n_steps: int,
    ) -> Callable:
        """Build (or retrieve from cache) a JIT-compiled pricer closure.

        The returned callable has signature::

            pricer(S0, sigma, r, q, T) -> float

        Parameters
        ----------
        strategy : ModelStrategy
            Encapsulates model-specific simulation logic.
        spec : PayoffSpec
            Payoff function, path_dependent flag, smoothing method,
            and optional instrument parameters.
        n_steps : int
            Number of time steps per path.

        Returns
        -------
        Callable
            JIT-compiled pricer function.
        """
        payoff_key = spec.cache_tag or spec.fn
        cache_key = (
            strategy.name,
            strategy.params_hash(),
            payoff_key,
            n_steps,
        )
        if cache_key in self._cache:
            return self._cache[cache_key]

        # Let the strategy adjust n_steps (e.g. Feller condition)
        n_steps = strategy.check_feller(n_steps)

        # Determine whether Sobol is feasible
        total_sobol_dims = strategy.n_dims * n_steps
        use_sobol = self._use_sobol and (total_sobol_dims <= self._sobol_dim_limit)

        # Build the pricer
        if use_sobol:
            pricer = self._build_sobol_pricer(strategy, spec, n_steps)
        else:
            pricer = self._build_pseudorandom_pricer(strategy, spec, n_steps)

        self._cache[cache_key] = pricer
        return pricer

    def build_shared_simulation(
        self,
        strategy: ModelStrategy,
        n_steps: int,
    ) -> Callable:
        """Build a JIT function that returns paths only (no payoff).

        Useful for ``price_strip`` where multiple payoffs share the same
        simulation.

        Parameters
        ----------
        strategy : ModelStrategy
            Model-specific simulation logic.
        n_steps : int
            Number of time steps per path.

        Returns
        -------
        Callable
            ``simulate_fn(S0, sigma, r, q, T) -> paths``
            where paths has shape ``(n_paths, n_steps+1)``.
        """
        n_steps = strategy.check_feller(n_steps)
        total_sobol_dims = strategy.n_dims * n_steps
        use_sobol = self._use_sobol and (total_sobol_dims <= self._sobol_dim_limit)

        if use_sobol:
            Z = self._generate_normals(strategy.n_dims, n_steps)

            @jax.jit
            def simulate_fn(S0, sigma, r, q, T):
                return strategy.simulate_from_normals(Z, S0, r, q, sigma, T, n_steps)
        else:
            key = jax.random.PRNGKey(self._seed)
            n_paths = self._n_paths

            @jax.jit
            def simulate_fn(S0, sigma, r, q, T):
                return strategy.simulate(key, S0, r, q, sigma, T, n_steps, n_paths)

        return simulate_fn

    def build_extended(
        self,
        strategy: ModelStrategy,
        spec: PayoffSpec,
        n_steps: int,
    ) -> Callable:
        """Build a JIT-compiled extended pricer for stochvol SDE sensitivities.

        The returned callable has signature::

            pricer(S0, r, q, T, v0, kappa, theta, alpha, rho[, lam, alpha_j, sigma_j]) -> float

        All SDE parameters are explicit positional arguments so ``jax.grad``
        can differentiate through them in a single reverse pass.

        Parameters
        ----------
        strategy : ModelStrategy
            Must implement ``simulate_extended()`` (Heston or Bates).
        spec : PayoffSpec
            Payoff function and path_dependent flag.
        n_steps : int
            Number of time steps per path.

        Returns
        -------
        Callable
            JIT-compiled extended pricer.
        """
        payoff_key = spec.cache_tag or spec.fn
        cache_key = (
            "extended",
            strategy.name,
            strategy.params_hash(),
            payoff_key,
            n_steps,
        )
        if cache_key in self._cache:
            return self._cache[cache_key]

        n_steps = strategy.check_feller(n_steps)
        key = jax.random.PRNGKey(self._seed)
        n_paths = self._n_paths
        path_dependent = spec.path_dependent
        payoff_fn = spec.fn

        @jax.jit
        def pricer(S0, r, q, T, *sde_args):
            paths = strategy.simulate_extended(
                key,
                S0,
                r,
                q,
                T,
                n_steps,
                n_paths,
                *sde_args,
            )
            if path_dependent:
                payoffs = payoff_fn(paths)
            else:
                payoffs = payoff_fn(paths[:, -1])
            return jnp.exp(-r * T) * jnp.mean(payoffs)

        self._cache[cache_key] = pricer
        return pricer

    def clear_cache(self) -> None:
        """Remove all cached pricers."""
        self._cache.clear()

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _generate_normals(self, n_dims: int, n_steps: int) -> jax.Array:
        """Generate Sobol normal samples with optional antithetic doubling.

        Returns
        -------
        jnp.ndarray
            Shape ``(n_paths, n_steps)`` for 1-D models, or
            ``(n_paths, n_steps, n_dims)`` for multi-dim models.
            If antithetic is enabled, n_paths is doubled.
        """
        Z = sobol_normal_samples(
            self._n_paths,
            n_steps,
            n_dims=n_dims,
            seed=self._seed,
        )
        if self._use_antithetic:
            if Z.ndim == 3:
                # Multi-dim: concatenate Z and -Z along the paths axis
                Z = jnp.concatenate([Z, -Z], axis=0)
            else:
                Z = antithetic_paths(Z)
        return Z

    def _build_sobol_pricer(
        self,
        strategy: ModelStrategy,
        spec: PayoffSpec,
        n_steps: int,
    ) -> Callable:
        """Build a Sobol-based pricer (pre-generated normals)."""
        Z = self._generate_normals(strategy.n_dims, n_steps)

        use_vibrato = (
            spec.smoothing_method == SmoothingMethod.VIBRATO
            and spec.instrument_params is not None
        )

        if use_vibrato:
            return self._build_vibrato_pricer_from_normals(
                strategy,
                spec,
                n_steps,
                Z,
            )

        @jax.jit
        def pricer(S0, sigma, r, q, T):
            paths = strategy.simulate_from_normals(Z, S0, r, q, sigma, T, n_steps)
            payoffs = apply_payoff(spec, paths)
            return jnp.exp(-r * T) * jnp.mean(payoffs)

        return pricer

    def _build_pseudorandom_pricer(
        self,
        strategy: ModelStrategy,
        spec: PayoffSpec,
        n_steps: int,
    ) -> Callable:
        """Build a pseudo-random pricer (PRNG key)."""
        key = jax.random.PRNGKey(self._seed)
        n_paths = self._n_paths

        use_vibrato = (
            spec.smoothing_method == SmoothingMethod.VIBRATO
            and spec.instrument_params is not None
        )

        if use_vibrato:
            return self._build_vibrato_pricer_from_key(
                strategy,
                spec,
                n_steps,
                key,
                n_paths,
            )

        @jax.jit
        def pricer(S0, sigma, r, q, T):
            paths = strategy.simulate(key, S0, r, q, sigma, T, n_steps, n_paths)
            payoffs = apply_payoff(spec, paths)
            return jnp.exp(-r * T) * jnp.mean(payoffs)

        return pricer

    def _build_vibrato_pricer_from_normals(
        self,
        strategy: ModelStrategy,
        spec: PayoffSpec,
        n_steps: int,
        Z: jax.Array,
    ) -> Callable:
        """Build a vibrato barrier pricer using pre-generated normals."""
        from backend.engines.aad.payoffs import vibrato_barrier_payoff

        p = spec.instrument_params

        @jax.jit
        def pricer(S0, sigma, r, q, T):
            dt = T / n_steps
            paths = strategy.simulate_from_normals(Z, S0, r, q, sigma, T, n_steps)
            payoffs = vibrato_barrier_payoff(
                paths,
                p["strike"],
                p["barrier"],
                p["is_up"],
                p["is_knock_in"],
                p["is_call"],
                r,
                q,
                sigma,
                dt,
            )
            return jnp.exp(-r * T) * jnp.mean(payoffs)

        return pricer

    def _build_vibrato_pricer_from_key(
        self,
        strategy: ModelStrategy,
        spec: PayoffSpec,
        n_steps: int,
        key: jax.Array,
        n_paths: int,
    ) -> Callable:
        """Build a vibrato barrier pricer using a PRNG key."""
        from backend.engines.aad.payoffs import vibrato_barrier_payoff

        p = spec.instrument_params

        @jax.jit
        def pricer(S0, sigma, r, q, T):
            dt = T / n_steps
            paths = strategy.simulate(key, S0, r, q, sigma, T, n_steps, n_paths)
            payoffs = vibrato_barrier_payoff(
                paths,
                p["strike"],
                p["barrier"],
                p["is_up"],
                p["is_knock_in"],
                p["is_call"],
                r,
                q,
                sigma,
                dt,
            )
            return jnp.exp(-r * T) * jnp.mean(payoffs)

        return pricer


# =============================================================================
# Smoke Test
# =============================================================================

if __name__ == "__main__":
    print("=" * 50)
    print("PricerFactory Smoke Test")
    print("=" * 50)

    from backend.engines.aad.model_strategy import GBMStrategy, HestonStrategy
    from backend.engines.aad.payoffs import european_call

    # --- Test 1: GBM vanilla call ---
    print("\nTest 1: GBM vanilla call (pseudo-random)")
    factory = PricerFactory(
        n_paths=50_000,
        use_sobol=False,
        use_antithetic=False,
        seed=42,
    )
    strategy = GBMStrategy()
    spec = PayoffSpec(fn=lambda S_T: european_call(S_T, 100.0))
    pricer = factory.build(strategy, spec, n_steps=50)
    price = float(pricer(100.0, 0.2, 0.05, 0.0, 1.0))
    print(f"  Price: {price:.4f} (BS ~ 10.45)")
    assert 7.0 < price < 15.0, f"Price {price} out of range"

    # --- Test 2: Cache hit ---
    print("\nTest 2: Cache hit")
    pricer2 = factory.build(strategy, spec, n_steps=50)
    assert pricer is pricer2, "Cache miss"
    print("  OK: same object returned")

    # --- Test 3: Sobol + antithetic ---
    print("\nTest 3: GBM vanilla call (Sobol + antithetic)")
    factory_sobol = PricerFactory(
        n_paths=10_000,
        use_sobol=True,
        use_antithetic=True,
        seed=42,
    )
    pricer_s = factory_sobol.build(strategy, spec, n_steps=50)
    price_s = float(pricer_s(100.0, 0.2, 0.05, 0.0, 1.0))
    print(f"  Price: {price_s:.4f}")
    assert 7.0 < price_s < 15.0

    # --- Test 4: Heston ---
    print("\nTest 4: Heston vanilla call")
    h_strategy = HestonStrategy(
        v0=0.04,
        kappa=2.0,
        theta=0.04,
        alpha=0.3,
        rho=-0.7,
    )
    pricer_h = factory.build(h_strategy, spec, n_steps=50)
    price_h = float(pricer_h(100.0, 0.2, 0.05, 0.0, 1.0))
    print(f"  Price: {price_h:.4f}")
    assert 3.0 < price_h < 20.0

    # --- Test 5: Shared simulation ---
    print("\nTest 5: build_shared_simulation")
    sim_fn = factory.build_shared_simulation(strategy, n_steps=20)
    paths = sim_fn(100.0, 0.2, 0.05, 0.0, 1.0)
    print(f"  Paths shape: {paths.shape}")
    assert paths.shape[1] == 21

    # --- Test 6: clear_cache ---
    print("\nTest 6: clear_cache")
    factory.clear_cache()
    assert len(factory._cache) == 0
    print("  OK: cache empty")

    print("\n" + chr(10003) + " All smoke tests passed")

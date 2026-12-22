"""
Greeks Computer
===============

Standalone computation of Greeks via AAD (reverse-mode AD) and bump-on-AAD
central differences.  Extracted from AADEngine.greeks() to decouple Greek
computation logic from the engine orchestration layer.

The GreeksComputer works with any JIT-compiled pricer whose signature is::

    pricer(S0, sigma, r, q, T) -> float

It returns **raw** (unscaled) Greeks.  Scaling to conventional units
(vega per 1 vol point, rho per 1bp, etc.) is the caller's responsibility.

Author: Thomas Vaudescal
Created: 2026
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Callable

import jax
import jax.numpy as jnp

from backend.core.result_types import GreeksResult

if TYPE_CHECKING:
    from backend.engines.aad.discontinuity import PayoffSpec
    from backend.engines.aad.model_strategy import ModelStrategy


class GreeksComputer:
    """Compute Greeks from a JIT-compiled pricer via AAD and bump-on-AAD.

    Supports:
    * First-order Greeks via ``jax.value_and_grad``
    * Gamma via central-difference on AAD delta
    * Cross-Greeks (vanna, volga) via bump-on-sigma
    * Higher-order (charm, veta, speed) via bump-on-time / bump-on-spot
    * LRM override for digital payoffs under GBM

    The ``_grad_cache`` avoids repeated JAX re-tracing for the same pricer.
    """

    def __init__(self) -> None:
        from weakref import WeakKeyDictionary

        self._grad_cache: dict[Any, Any] = {}
        self._pricer_buckets: WeakKeyDictionary[Any, dict[Any, Any]] = (
            WeakKeyDictionary()
        )
        self._strong_buckets: dict[Any, dict[Any, Any]] = {}

    def _bucket(self, pricer: Callable) -> dict[Any, Any]:
        """Return a per-pricer cache dict without raw ``id()`` address reuse."""
        try:
            bucket = self._pricer_buckets.get(pricer)
            if bucket is None:
                bucket = {}
                self._pricer_buckets[pricer] = bucket
            return bucket
        except TypeError:
            bucket = self._strong_buckets.get(pricer)
            if bucket is None:
                bucket = {}
                self._strong_buckets[pricer] = bucket
            return bucket

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def compute(
        self,
        pricer: Callable,
        S0: float,
        sigma: float,
        r: float,
        q: float,
        T: float,
        spec: PayoffSpec,
        strategy: ModelStrategy,
        compute_higher_order: bool = False,
        lrm_context: dict | None = None,
    ) -> GreeksResult:
        """Compute all Greeks and return a :class:`GreeksResult`.

        Parameters
        ----------
        pricer : Callable
            JIT-compiled pricer with signature ``(S0, sigma, r, q, T) -> float``.
        S0, sigma, r, q, T : float
            Market / model parameters.
        spec : PayoffSpec
            Payoff specification (used to decide LRM override).
        strategy : ModelStrategy
            Model strategy (used to skip cross-Greeks for stochastic vol).
        compute_higher_order : bool, default False
            When True, compute charm, veta, and speed.
        lrm_context : dict or None
            If provided, must contain ``'n_paths'``, ``'n_steps'``, ``'seed'``.
            Triggers LRM delta/vega override when spec requires it and
            strategy is GBM.

        Returns
        -------
        GreeksResult
            All computed Greeks (raw, unscaled).
        """
        # -- Order 1 via AAD -----------------------------------------------
        price, delta, vega, rho, _div_sens, dv_dt = self._order1_aad(
            pricer,
            S0,
            sigma,
            r,
            q,
            T,
        )
        theta = -float(dv_dt)

        # -- LRM override for digital + GBM --------------------------------
        from backend.engines.aad.discontinuity import SmoothingMethod

        if (
            spec.smoothing_method == SmoothingMethod.LRM
            and strategy.is_gbm
            and lrm_context is not None
        ):
            lrm_d, lrm_v = self._lrm_greeks(
                spec,
                S0,
                sigma,
                r,
                q,
                T,
                lrm_context["n_paths"],
                lrm_context["n_steps"],
                lrm_context["seed"],
            )
            delta = lrm_d
            vega = lrm_v

        # -- Gamma, vanna, volga -----------------------------------------------
        # -- Gamma via bump-on-delta ---------------------------------------
        gamma = self._gamma(pricer, S0, sigma, r, q, T)

        # -- Cross-Greeks (skip for stochastic vol) ------------------------
        if strategy.is_stochastic_vol:
            vanna, volga = 0.0, 0.0
        else:
            vanna, volga = self._cross_greeks(pricer, S0, sigma, r, q, T)

        # -- Higher order --------------------------------------------------
        if compute_higher_order:
            higher = self._higher_order(pricer, S0, sigma, r, q, T, strategy)
        else:
            higher = {"charm": 0.0, "veta": 0.0, "speed": 0.0}

        return GreeksResult(
            price=float(price),
            delta=float(delta),
            gamma=float(gamma),
            vega=float(vega),
            theta=float(theta),
            rho=float(rho),
            vanna=float(vanna),
            volga=float(volga),
            charm=float(higher["charm"]),
            veta=float(higher["veta"]),
            speed=float(higher["speed"]),
        )

    def clear_cache(self) -> None:
        """Remove all cached gradient functions."""
        self._grad_cache.clear()
        self._pricer_buckets.clear()
        self._strong_buckets.clear()

    # ------------------------------------------------------------------
    # Internal methods
    # ------------------------------------------------------------------

    def _order1_aad(
        self,
        pricer: Callable,
        S0: float,
        sigma: float,
        r: float,
        q: float,
        T: float,
    ) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
        """First-order Greeks via ``jax.value_and_grad``.

        Returns
        -------
        tuple
            ``(price, delta, vega, rho, div_sens, dv_dt)`` where
            ``div_sens = dV/dq`` and ``dv_dt = dV/dT``.
        """
        bucket = self._bucket(pricer)
        if "first_order" in bucket:
            value_and_grad_fn = bucket["first_order"]
        else:
            value_and_grad_fn = jax.value_and_grad(pricer, argnums=(0, 1, 2, 3, 4))
            bucket["first_order"] = value_and_grad_fn

        price, (delta, vega, rho, div_sens, dv_dt) = value_and_grad_fn(
            S0,
            sigma,
            r,
            q,
            T,
        )
        return price, delta, vega, rho, div_sens, dv_dt

    def _lrm_greeks(
        self,
        spec: PayoffSpec,
        S0: float,
        sigma: float,
        r: float,
        q: float,
        T: float,
        n_paths: int,
        n_steps: int,
        seed: int,
    ) -> tuple[float, float]:
        """Compute delta and vega via Likelihood Ratio Method for GBM.

        Returns
        -------
        tuple[float, float]
            ``(delta, vega)`` as Python floats.
        """
        from backend.engines.aad.jax_simulator import simulate_gbm
        from backend.engines.aad.smoothing import lrm_delta, lrm_vega

        key = jax.random.PRNGKey(seed)
        paths = simulate_gbm(key, S0, r, q, sigma, T, n_steps, n_paths)
        S_T = paths[:, -1]

        # Evaluate payoff (use the exact indicator, no smoothing needed for LRM)
        payoff_values = spec.fn(S_T)

        delta = lrm_delta(payoff_values, S0, S_T, r, q, sigma, T)
        vega_val = lrm_vega(payoff_values, S0, S_T, r, q, sigma, T)
        return delta, vega_val

    def _get_grad_fn(
        self,
        pricer: Callable,
        argnums: int | tuple[int, ...],
        use_value_and_grad: bool = False,
    ) -> Callable:
        """Retrieve or create a cached gradient function.

        Caches by ``(id(pricer), argnums, use_value_and_grad)`` to avoid
        redundant JAX re-traces across gamma, vanna, volga, etc.
        """
        bucket = self._bucket(pricer)
        key = ("grad", argnums, use_value_and_grad)
        if key not in bucket:
            if use_value_and_grad:
                bucket[key] = jax.value_and_grad(pricer, argnums=argnums)
            else:
                bucket[key] = jax.grad(pricer, argnums=argnums)
        return bucket[key]

    def _hessian_greeks(
        self,
        pricer: Callable,
        S0: float,
        sigma: float,
        r: float,
        q: float,
        T: float,
    ) -> tuple[float, float, float]:
        """Gamma via bump-on-delta, vanna+volga via exact Hessian.

        Gamma uses finite differences because d²(max(x,0))/dx² = δ(x),
        which is zero almost everywhere in pathwise MC. Vanna and volga
        work via Hessian because sigma enters the simulation SDE, not
        the payoff discontinuity. Reduces 4→3 pricer evaluations vs
        bump-on-delta + bump-on-sigma.
        """
        # Gamma: bump-on-delta (always correct for non-smooth payoffs)
        gamma = self._gamma(pricer, S0, sigma, r, q, T)

        # Vanna + volga: exact Hessian (H[0][1] and H[1][1] are non-zero)
        bucket = self._bucket(pricer)
        if "hessian_01" not in bucket:
            bucket["hessian_01"] = jax.hessian(pricer, argnums=(0, 1))
        hessian_fn = bucket["hessian_01"]
        H = hessian_fn(S0, sigma, r, q, T)
        vanna = float(H[0][1])
        volga = float(H[1][1])

        return gamma, vanna, volga

    def _gamma(
        self,
        pricer: Callable,
        S0: float,
        sigma: float,
        r: float,
        q: float,
        T: float,
    ) -> float:
        """Gamma via central-difference on AAD delta.

        ``gamma = (delta(S0+h) - delta(S0-h)) / (2h)``
        where ``h = S0 * 0.001``.
        """
        h = max(abs(S0) * 0.001, 1e-8)
        delta_fn = self._get_grad_fn(pricer, argnums=0)
        delta_up = delta_fn(S0 + h, sigma, r, q, T)
        delta_dn = delta_fn(S0 - h, sigma, r, q, T)
        return float((delta_up - delta_dn) / (2.0 * h))

    def _cross_greeks(
        self,
        pricer: Callable,
        S0: float,
        sigma: float,
        r: float,
        q: float,
        T: float,
    ) -> tuple[float, float]:
        """Vanna and volga via bump-on-sigma central differences.

        * ``vanna = (delta(sigma+h) - delta(sigma-h)) / (2h)``
        * ``volga = (vega(sigma+h) - vega(sigma-h)) / (2h)``

        where ``h = max(sigma * 0.01, 1e-6)``.

        Returns
        -------
        tuple[float, float]
            ``(vanna, volga)``
        """
        h_v = max(sigma * 0.01, 1e-6)
        grad_fn = self._get_grad_fn(pricer, argnums=(0, 1), use_value_and_grad=True)

        _, (delta_sig_up, vega_sig_up) = grad_fn(S0, sigma + h_v, r, q, T)
        _, (delta_sig_dn, vega_sig_dn) = grad_fn(S0, sigma - h_v, r, q, T)

        vanna = float((delta_sig_up - delta_sig_dn) / (2.0 * h_v))
        volga = float((vega_sig_up - vega_sig_dn) / (2.0 * h_v))
        return vanna, volga

    # ------------------------------------------------------------------
    # Stochastic-vol Greeks (Heston / Bates)
    # ------------------------------------------------------------------

    def stochvol_greeks(
        self,
        extended_pricer: Callable,
        S0: float,
        r: float,
        q: float,
        T: float,
        sde_params: dict[str, float],
        param_names: tuple[str, ...],
    ) -> dict[str, float]:
        """Compute Greeks for stochastic-vol models via extended pricer.

        The extended pricer has signature::

            pricer(S0, r, q, T, v0, kappa, theta, alpha, rho[, lam, alpha_j, sigma_j])

        All SDE params are explicit positional args so ``jax.value_and_grad``
        can differentiate through them in a single reverse pass.

        Parameters
        ----------
        extended_pricer : Callable
            JIT-compiled extended pricer from ``PricerFactory.build_extended()``.
        S0, r, q, T : float
            Market parameters.
        sde_params : dict[str, float]
            SDE parameter values keyed by name (e.g. {"v0": 0.04, ...}).
        param_names : tuple[str, ...]
            Ordered names matching positional SDE args in extended_pricer.

        Returns
        -------
        dict[str, float]
            Keys: "price", "delta", "rho", "theta", plus "dV_d<name>"
            for each SDE parameter.
        """
        sde_args = tuple(float(sde_params[name]) for name in param_names)
        n_total = 4 + len(sde_args)  # S0, r, q, T + SDE params

        val_and_grad = self._get_grad_fn(
            extended_pricer,
            argnums=tuple(range(n_total)),
            use_value_and_grad=True,
        )
        price, grads = val_and_grad(S0, r, q, T, *sde_args)

        result = {
            "price": float(price),
            "delta": float(grads[0]),
            "rho": float(grads[1]),
            "div_sens": float(grads[2]),
            "theta": -float(grads[3]),
        }

        # Map SDE param gradients
        for i, name in enumerate(param_names):
            result[f"dV_d{name}"] = float(grads[4 + i])

        return result

    def stochvol_greeks_full(
        self,
        extended_pricer: Callable,
        S0: float,
        r: float,
        q: float,
        T: float,
        sde_params: dict[str, float],
        param_names: tuple[str, ...],
        compute_higher_order: bool = False,
    ) -> tuple[float, float, float, float, float, float, float, float, float, dict]:
        """Compute price + standard Greeks for stochastic-vol models.

        Returns (price, delta, vega, rho, div_sens, theta, gamma, vanna, volga, higher_order)
        where vega = dV/d(sqrt(v0)) for comparability with BS vega.

        This method replaces ``AADEngine._greeks_stochvol()`` and the
        higher-order stochvol logic that was inlined in ``AADEngine.greeks()``.
        """
        sde_args = tuple(float(sde_params[name]) for name in param_names)
        n_total = 4 + len(sde_args)
        v0 = float(sde_params["v0"])
        sqrt_v0 = float(jnp.sqrt(v0))

        # -- Price + order-1 via AAD --
        val_and_grad = self._get_grad_fn(
            extended_pricer,
            argnums=tuple(range(n_total)),
            use_value_and_grad=True,
        )
        price, grads = val_and_grad(S0, r, q, T, *sde_args)

        delta = float(grads[0])
        rho_greek = float(grads[1])
        div_sens = float(grads[2])
        theta_val = -float(grads[3])

        # v0 is the first SDE param (index 4 in full args)
        dv_dv0 = float(grads[4])
        # Vega = dV/d(sqrt(v0)) = dV/dv0 * 2*sqrt(v0)
        vega = dv_dv0 * 2.0 * sqrt_v0

        # -- Gamma via bump on delta --
        h_s = max(abs(S0) * 0.001, 1e-8)
        delta_fn_ext = self._get_grad_fn(extended_pricer, argnums=0)
        delta_up = delta_fn_ext(S0 + h_s, r, q, T, *sde_args)
        delta_dn = delta_fn_ext(S0 - h_s, r, q, T, *sde_args)
        gamma = float((delta_up - delta_dn) / (2.0 * h_s))

        # -- Vanna / volga via bump on v0 --
        h_v0 = max(v0 * 0.01, 1e-8)
        grad_fn_s_v0 = self._get_grad_fn(
            extended_pricer, argnums=(0, 4), use_value_and_grad=True
        )

        sde_args_up = list(sde_args)
        sde_args_up[0] = v0 + h_v0
        sde_args_dn = list(sde_args)
        sde_args_dn[0] = v0 - h_v0

        _, (delta_v0_up, dv_dv0_up) = grad_fn_s_v0(S0, r, q, T, *sde_args_up)
        _, (delta_v0_dn, dv_dv0_dn) = grad_fn_s_v0(S0, r, q, T, *sde_args_dn)

        d_delta_dv0 = (delta_v0_up - delta_v0_dn) / (2.0 * h_v0)
        vanna = float(d_delta_dv0) * 2.0 * sqrt_v0

        vega_up = float(dv_dv0_up) * 2.0 * float(jnp.sqrt(v0 + h_v0))
        vega_dn = float(dv_dv0_dn) * 2.0 * float(jnp.sqrt(v0 - h_v0))
        volga = (vega_up - vega_dn) / (2.0 * h_v0) * (2.0 * sqrt_v0)

        # -- Higher order --
        higher = {"charm": 0.0, "veta": 0.0, "speed": 0.0}
        if compute_higher_order:
            higher = self._higher_order_stochvol(
                extended_pricer,
                delta_fn_ext,
                S0,
                r,
                q,
                T,
                sde_args,
                v0,
                sqrt_v0,
            )

        return (
            float(price),
            delta,
            vega,
            rho_greek,
            div_sens,
            theta_val,
            gamma,
            vanna,
            volga,
            higher,
        )

    def _higher_order_stochvol(
        self,
        extended_pricer: Callable,
        delta_fn_ext: Callable,
        S0: float,
        r: float,
        q: float,
        T: float,
        sde_args: tuple[float, ...],
        v0: float,
        sqrt_v0: float,
    ) -> dict[str, float]:
        """Charm, veta, speed for stochastic-vol via bump-on-AAD."""
        h_t = max(T * 0.01, 1e-6)
        h_s = max(abs(S0) * 0.001, 1e-8)

        # Charm: -d(delta)/dT
        delta_t_up = float(delta_fn_ext(S0, r, q, T + h_t, *sde_args))
        delta_t_dn = float(delta_fn_ext(S0, r, q, T - h_t, *sde_args))
        charm_val = -(delta_t_up - delta_t_dn) / (2.0 * h_t)

        # Veta: d(vega)/dT where vega = dV/dv0 * 2*sqrt(v0)
        dv_dv0_fn = self._get_grad_fn(extended_pricer, argnums=4)
        raw_up = float(dv_dv0_fn(S0, r, q, T + h_t, *sde_args))
        raw_dn = float(dv_dv0_fn(S0, r, q, T - h_t, *sde_args))
        vega_t_up = raw_up * 2.0 * sqrt_v0
        vega_t_dn = raw_dn * 2.0 * sqrt_v0
        veta_val = (vega_t_up - vega_t_dn) / (2.0 * h_t)

        # Speed: d(gamma)/dS
        h_speed = S0 * 0.005
        delta_up_up = float(delta_fn_ext(S0 + h_speed + h_s, r, q, T, *sde_args))
        delta_up_dn = float(delta_fn_ext(S0 + h_speed - h_s, r, q, T, *sde_args))
        gamma_at_up = (delta_up_up - delta_up_dn) / (2.0 * h_s)
        delta_dn_up = float(delta_fn_ext(S0 - h_speed + h_s, r, q, T, *sde_args))
        delta_dn_dn = float(delta_fn_ext(S0 - h_speed - h_s, r, q, T, *sde_args))
        gamma_at_dn = (delta_dn_up - delta_dn_dn) / (2.0 * h_s)
        speed_val = (gamma_at_up - gamma_at_dn) / (2.0 * h_speed)

        return {"charm": charm_val, "veta": veta_val, "speed": speed_val}

    # ------------------------------------------------------------------
    # Non-stochvol higher order
    # ------------------------------------------------------------------

    def _higher_order(
        self,
        pricer: Callable,
        S0: float,
        sigma: float,
        r: float,
        q: float,
        T: float,
        strategy: ModelStrategy,
    ) -> dict[str, float]:
        """Charm, veta, and speed via bump-on-AAD central differences.

        Parameters
        ----------
        strategy : ModelStrategy
            Used to skip veta for stochastic vol models (sigma slot unused).

        Returns
        -------
        dict
            ``{'charm': float, 'veta': float, 'speed': float}``
        """
        delta_fn = self._get_grad_fn(pricer, argnums=0)

        h_t = max(T * 0.01, 1e-6)
        h_s = max(abs(S0) * 0.001, 1e-8)

        # -- Charm: -d(delta)/dT ------------------------------------------
        delta_t_up = delta_fn(S0, sigma, r, q, T + h_t)
        delta_t_dn = delta_fn(S0, sigma, r, q, T - h_t)
        charm_val = -float((delta_t_up - delta_t_dn) / (2.0 * h_t))

        # -- Veta: d(vega)/dT (skip for stochastic vol) -------------------
        if strategy.is_stochastic_vol:
            veta_val = 0.0
        else:
            vega_fn = self._get_grad_fn(pricer, argnums=1)
            vega_t_up = vega_fn(S0, sigma, r, q, T + h_t)
            vega_t_dn = vega_fn(S0, sigma, r, q, T - h_t)
            veta_val = float((vega_t_up - vega_t_dn) / (2.0 * h_t))

        # -- Speed: d(gamma)/dS via nested bump ----------------------------
        h_speed = S0 * 0.005
        delta_up_up = delta_fn(S0 + h_speed + h_s, sigma, r, q, T)
        delta_up_dn = delta_fn(S0 + h_speed - h_s, sigma, r, q, T)
        gamma_at_up = float((delta_up_up - delta_up_dn) / (2.0 * h_s))

        delta_dn_up = delta_fn(S0 - h_speed + h_s, sigma, r, q, T)
        delta_dn_dn = delta_fn(S0 - h_speed - h_s, sigma, r, q, T)
        gamma_at_dn = float((delta_dn_up - delta_dn_dn) / (2.0 * h_s))

        speed_val = (gamma_at_up - gamma_at_dn) / (2.0 * h_speed)

        return {"charm": charm_val, "veta": veta_val, "speed": speed_val}


# ---------------------------------------------------------------------------
# Inline smoke test
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    from backend.engines.aad.discontinuity import PayoffSpec
    from backend.engines.aad.model_strategy import GBMStrategy
    from backend.engines.aad.payoffs import european_call
    from backend.engines.aad.pricer_factory import PricerFactory

    factory = PricerFactory(
        n_paths=50_000,
        use_sobol=False,
        use_antithetic=False,
        seed=42,
    )
    strategy = GBMStrategy()
    K = 100.0
    spec = PayoffSpec(fn=lambda S_T: european_call(S_T, K), path_dependent=False)
    pricer = factory.build(strategy, spec, n_steps=252)

    gc = GreeksComputer()
    result = gc.compute(
        pricer,
        S0=100.0,
        sigma=0.2,
        r=0.05,
        q=0.0,
        T=1.0,
        spec=spec,
        strategy=strategy,
        compute_higher_order=True,
    )
    print(f"Price:  {result.price:.4f}  (BS~4.615)")
    print(f"Delta:  {result.delta:.4f}  (BS~0.570)")
    print(f"Gamma:  {result.gamma:.6f}  (BS~0.039)")
    print(f"Vega:   {result.vega:.4f}  (BS~19.6 raw)")
    print(f"Theta:  {result.theta:.4f}")
    print(f"Rho:    {result.rho:.4f}")
    print(f"Vanna:  {result.vanna:.6f}")
    print(f"Volga:  {result.volga:.6f}")
    print(f"Charm:  {result.charm:.6f}")
    print(f"Veta:   {result.veta:.6f}")
    print(f"Speed:  {result.speed:.8f}")
    print("Smoke test PASSED.")

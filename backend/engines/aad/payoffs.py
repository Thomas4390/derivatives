"""
JAX-Compatible Payoffs
======================

Pure-functional payoffs differentiable via jax.grad.
Uses jax.custom_vjp to keep forward pass exact and backward pass smooth.

Author: Thomas Vaudescal
Created: 2026
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import jax.scipy.stats


from backend.utils.constants.numerical import SMOOTHING_EPS


# --- Smooth indicator via custom_vjp ---


@jax.custom_vjp
def indicator(S: jax.Array, B: float) -> jax.Array:
    """1_{S>B} with smooth backward pass."""
    return jnp.where(S > B, 1.0, 0.0)


def _indicator_fwd(S: jax.Array, B: float) -> tuple[jax.Array, tuple[jax.Array, float]]:
    return indicator(S, B), (S, B)


def _indicator_bwd(
    res: tuple[jax.Array, float], g: jax.Array
) -> tuple[jax.Array, jax.Array]:
    S, B = res
    arg = jnp.log(S / B) / SMOOTHING_EPS
    pdf_val = jax.scipy.stats.norm.pdf(arg)
    dVdS = pdf_val / (S * SMOOTHING_EPS)
    dVdB = -pdf_val / (B * SMOOTHING_EPS)
    return (dVdS * g, dVdB * g)


indicator.defvjp(_indicator_fwd, _indicator_bwd)


# --- Vanilla payoffs ---


def european_call(S_T: jax.Array, K: float) -> jax.Array:
    """European call payoff: max(S_T - K, 0)."""
    return jnp.maximum(S_T - K, 0.0)


def european_put(S_T: jax.Array, K: float) -> jax.Array:
    """European put payoff: max(K - S_T, 0)."""
    return jnp.maximum(K - S_T, 0.0)


# --- Exotic payoffs ---


def digital_call(S_T: jax.Array, K: float) -> jax.Array:
    """Digital call payoff: 1_{S_T > K} with smooth backward."""
    return jax.vmap(lambda s: indicator(s, K))(S_T)


def digital_put(S_T: jax.Array, K: float) -> jax.Array:
    """Digital put payoff: 1_{S_T <= K} with smooth backward."""
    return jax.vmap(lambda s: 1.0 - indicator(s, K))(S_T)


def barrier_payoff(
    paths: jax.Array,
    K: float,
    B: float,
    is_up: bool,
    is_knock_in: bool,
    is_call: bool,
) -> jax.Array:
    """Generic barrier option payoff for all 8 types.

    Supports: up/down x knock-in/knock-out x call/put.
    Uses smooth indicator (custom_vjp) for differentiable barrier crossing.

    Parameters
    ----------
    paths : jnp.ndarray
        Price paths of shape (n_paths, n_steps+1).
    K : float
        Strike price.
    B : float
        Barrier level.
    is_up : bool
        True for up-barrier (max >= B), False for down-barrier (min <= B).
    is_knock_in : bool
        True for knock-in, False for knock-out.
    is_call : bool
        True for call payoff, False for put payoff.
    """
    # Barrier crossing detection with smooth backward
    if is_up:
        extreme = jnp.max(paths[:, 1:], axis=1)
        # barrier_hit = 1 if max >= B, i.e. indicator(extreme, B)
        barrier_hit = jax.vmap(lambda x: indicator(x, B))(extreme)
    else:
        extreme = jnp.min(paths[:, 1:], axis=1)
        # barrier_hit = 1 if min <= B, i.e. indicator(B, extreme)
        barrier_hit = jax.vmap(lambda x: indicator(B, x))(extreme)

    # Knock-in vs knock-out
    if is_knock_in:
        activation = barrier_hit
    else:
        activation = 1.0 - barrier_hit

    # Terminal payoff
    S_T = paths[:, -1]
    if is_call:
        intrinsic = jnp.maximum(S_T - K, 0.0)
    else:
        intrinsic = jnp.maximum(K - S_T, 0.0)

    return activation * intrinsic


def autocallable_payoff(
    paths: jax.Array,
    obs_indices: jax.Array,
    autocall_barrier: float,
    coupon_barrier: float,
    coupon_rate: float,
    ki_barrier: float,
    notional: float,
    S0_ref: float,
    r: float = 0.0,
    obs_times=None,
) -> jax.Array:
    """Autocallable structured product payoff.

    Uses smooth indicators (custom_vjp) for all discontinuous nodes.
    Cashflows at each observation date are discounted to present value
    using ``exp(-r * obs_t)`` when ``r > 0`` and ``obs_times`` is provided.

    Parameters
    ----------
    paths : jnp.ndarray
        Price paths (n_paths, n_steps+1).
    obs_indices : jnp.ndarray
        Step indices for observation dates.
    autocall_barrier : float
        Autocall trigger as fraction of S0 (e.g. 1.0 = 100%).
    coupon_barrier : float
        Coupon payment threshold as fraction of S0.
    coupon_rate : float
        Coupon rate per observation period.
    ki_barrier : float
        Knock-in barrier as fraction of S0.
    notional : float
        Face value.
    S0_ref : float
        Reference spot for barrier levels.
    r : float, optional
        Risk-free rate used to discount cashflows to present value.
        Default 0.0 (no discounting) preserves backward compatibility.
    obs_times : jnp.ndarray or None, optional
        Observation times in years (same length as obs_indices).
        When None, all discount factors are 1.0 (no discounting).
    """
    n_obs = obs_indices.shape[0]
    if obs_times is None:
        obs_times = jnp.zeros(n_obs)
    else:
        obs_times = jnp.asarray(obs_times, dtype=jnp.float32)

    def single_path_payoff(path):
        carry = (0.0, 0.0)  # (payoff_so_far, already_called)

        def obs_step(carry, inputs):
            i, obs_t = inputs
            payoff_so_far, already_called = carry
            obs_idx = obs_indices[i]
            S_obs = path[obs_idx]
            perf = S_obs / S0_ref

            is_autocalled = indicator(perf, autocall_barrier)
            coupon = coupon_rate * (i + 1) * notional

            new_called = jnp.maximum(already_called, is_autocalled)
            discount = jnp.exp(-r * obs_t)
            autocall_pv = (
                is_autocalled * (1.0 - already_called) * (notional + coupon) * discount
            )

            new_payoff = payoff_so_far + autocall_pv
            return (new_payoff, new_called), None

        scan_inputs = (jnp.arange(n_obs), obs_times)
        (final_payoff, was_called), _ = jax.lax.scan(obs_step, carry, scan_inputs)

        # Terminal payoff if never autocalled — discounted to t=0 at maturity
        S_T = path[-1]
        perf_T = S_T / S0_ref

        # KI check
        min_perf = jnp.min(path[1:] / S0_ref)
        ki_hit = indicator(ki_barrier, min_perf)

        terminal_if_ki = perf_T * notional
        terminal_no_ki = notional + coupon_rate * n_obs * notional * indicator(
            perf_T, coupon_barrier
        )
        terminal = ki_hit * terminal_if_ki + (1.0 - ki_hit) * terminal_no_ki
        terminal_discount = jnp.exp(-r * obs_times[-1])

        total = final_payoff + (1.0 - was_called) * terminal * terminal_discount
        return total

    return jax.vmap(single_path_payoff)(paths)


# --- Asian payoffs ---


def asian_call_payoff(paths: jax.Array, K: float) -> jax.Array:
    """Asian call payoff: max(avg(path) - K, 0).
    Average excludes initial spot S0 (observation-based averaging).
    """
    avg = jnp.mean(paths[:, 1:], axis=1)
    return jnp.maximum(avg - K, 0.0)


def asian_put_payoff(paths: jax.Array, K: float) -> jax.Array:
    """Asian put payoff: max(K - avg(path), 0)."""
    avg = jnp.mean(paths[:, 1:], axis=1)
    return jnp.maximum(K - avg, 0.0)


# --- Lookback payoffs ---


def lookback_floating_call(paths: jax.Array) -> jax.Array:
    """Floating-strike lookback call: S_T - min(path)."""
    return paths[:, -1] - jnp.min(paths[:, 1:], axis=1)


def lookback_floating_put(paths: jax.Array) -> jax.Array:
    """Floating-strike lookback put: max(path) - S_T."""
    return jnp.max(paths[:, 1:], axis=1) - paths[:, -1]


# --- Vibrato barrier payoff ---


def vibrato_barrier_payoff(
    paths: jax.Array,
    K: float,
    B: float,
    is_up: bool,
    is_knock_in: bool,
    is_call: bool,
    r: float,
    q: float,
    sigma: float,
    dt: float,
) -> jax.Array:
    """Barrier option payoff using Vibrato Monte Carlo (Giles, 2008).

    Replaces the hard indicator 1_{max>B} with a product of per-step
    conditional crossing probabilities via analytical conditioning on
    S_{t-1}. The resulting payoff is C-infinity, so standard AAD
    (jax.grad) produces stable Greeks without custom_vjp.

    The smoothing width is sigma*sqrt(dt) (physical) rather than an
    arbitrary epsilon, giving lower-bias Greeks than sigmoid smoothing.

    Parameters
    ----------
    paths : jnp.ndarray
        Price paths of shape (n_paths, n_steps+1).
    K, B : float
        Strike and barrier levels.
    is_up, is_knock_in, is_call : bool
        Barrier type flags.
    r : float
        Risk-free rate (annualised).
    q : float
        Continuous dividend yield.
    sigma : float
        GBM volatility (annualised).
    dt : float
        Time step size (T / n_steps).
    """
    from backend.engines.aad.smoothing import vibrato_barrier

    n_paths = paths.shape[0]
    n_steps = paths.shape[1] - 1

    def step_fn(log_survival, t):
        S_prev = paths[:, t]
        if is_up:
            # P(S_{t+1} > B | S_t) via vibrato conditioning
            p_cross = vibrato_barrier(S_prev, B, r, q, sigma, dt)
        else:
            # P(S_{t+1} < B | S_t) = 1 - P(S_{t+1} > B | S_t)
            p_cross = 1.0 - vibrato_barrier(S_prev, B, r, q, sigma, dt)
        # Clamp to avoid log(0) singularity when p_cross → 1
        # (gradient of log(1-p) diverges as p→1; tiny bias ≤ 1e-7)
        p_cross = jnp.clip(p_cross, 0.0, 1.0 - 1e-7)
        log_survival = log_survival + jnp.log1p(-p_cross)
        return log_survival, None

    log_surv, _ = jax.lax.scan(step_fn, jnp.zeros(n_paths), jnp.arange(n_steps))
    barrier_hit = 1.0 - jnp.exp(log_surv)

    activation = barrier_hit if is_knock_in else (1.0 - barrier_hit)

    S_T = paths[:, -1]
    intrinsic = jnp.maximum(S_T - K, 0.0) if is_call else jnp.maximum(K - S_T, 0.0)
    return activation * intrinsic


# =============================================================================
# Smoke Test
# =============================================================================

if __name__ == "__main__":
    print("=" * 50)
    print("AAD Payoffs Smoke Test")
    print("=" * 50)

    S_T = jnp.array([110.0, 90.0, 100.0, 120.0])
    K = 100.0

    # --- European call / put ---
    print("\nTest 1: European call")
    call_payoff = european_call(S_T, K)
    print(f"  european_call({S_T}, {K}): {call_payoff}")
    assert float(call_payoff[0]) == 10.0, "ITM call must be 10.0"
    assert float(call_payoff[1]) == 0.0, "OTM call must be 0.0"
    assert float(call_payoff[2]) == 0.0, "ATM call must be 0.0"
    assert float(call_payoff[3]) == 20.0, "Deep-ITM call must be 20.0"

    print("\nTest 2: European put")
    put_payoff = european_put(S_T, K)
    print(f"  european_put({S_T}, {K}): {put_payoff}")
    assert float(put_payoff[0]) == 0.0, "ITM stock -> OTM put"
    assert float(put_payoff[1]) == 10.0, "OTM stock -> ITM put"
    assert float(put_payoff[2]) == 0.0, "ATM put must be 0.0"

    # --- Digital call / put ---
    print("\nTest 3: Digital call")
    dcall = digital_call(S_T, K)
    print(f"  digital_call: {dcall}")
    assert float(dcall[0]) == 1.0, "ITM digital call must be 1.0"
    assert float(dcall[1]) == 0.0, "OTM digital call must be 0.0"

    print("\nTest 4: Digital put")
    dput = digital_put(S_T, K)
    print(f"  digital_put: {dput}")
    assert float(dput[0]) == 0.0, "ITM stock -> OTM digital put"
    assert float(dput[1]) == 1.0, "OTM stock -> ITM digital put"

    # --- Barrier payoff ---
    print("\nTest 5: Barrier payoff (up-and-out call, barrier=115)")
    # 2 paths x 3 steps: one breaches barrier, one does not
    B = 115.0
    paths_barrier = jnp.array(
        [
            [100.0, 120.0, 110.0],  # breaches 115 -> knocked out
            [100.0, 108.0, 112.0],  # stays below 115 -> survives
        ]
    )
    bp = barrier_payoff(
        paths_barrier, K, B, is_up=True, is_knock_in=False, is_call=True
    )
    print(f"  barrier_payoff: {bp}")
    assert float(bp[0]) == 0.0, "Knocked-out path must pay 0"
    assert float(bp[1]) == 12.0, "Surviving path must pay max(112-100,0)=12"

    # --- Asian payoffs ---
    print("\nTest 6: Asian call / put")
    # 2 paths x 4 cols (S0 + 3 steps); avg of steps [105, 95, 100] = 100
    paths_asian = jnp.array(
        [
            [100.0, 105.0, 95.0, 100.0],  # avg = 100.0 -> call = 0, put = 0
            [100.0, 110.0, 115.0, 105.0],  # avg = 110.0 -> call = 10, put = 0
        ]
    )
    ac = asian_call_payoff(paths_asian, K)
    ap = asian_put_payoff(paths_asian, K)
    print(f"  asian_call_payoff: {ac}")
    print(f"  asian_put_payoff:  {ap}")
    assert float(ac[0]) == 0.0, "ATM asian call must be 0"
    assert float(ac[1]) == 10.0, "ITM asian call must be 10"
    assert float(ap[0]) == 0.0, "ATM asian put must be 0"
    assert float(ap[1]) == 0.0, "ITM stock -> OTM asian put must be 0"

    # --- Lookback payoffs ---
    print("\nTest 7: Lookback floating call / put")
    # 2 paths x 4 cols
    paths_lb = jnp.array(
        [
            [
                100.0,
                90.0,
                95.0,
                105.0,
            ],  # S_T=105, min(steps)=90 -> call=15; max=105 -> put=0
            [
                100.0,
                110.0,
                108.0,
                102.0,
            ],  # S_T=102, min=102 -> call=0; max=110 -> put=8
        ]
    )
    lbc = lookback_floating_call(paths_lb)
    lbp = lookback_floating_put(paths_lb)
    print(f"  lookback_floating_call: {lbc}")
    print(f"  lookback_floating_put:  {lbp}")
    assert float(lbc[0]) == 15.0, "Lookback call path0: 105 - 90 = 15"
    assert float(lbc[1]) == 0.0, "Lookback call path1: 102 - 102 = 0"
    assert float(lbp[0]) == 0.0, "Lookback put path0: 105 - 105 = 0"
    assert float(lbp[1]) == 8.0, "Lookback put path1: 110 - 102 = 8"

    # --- indicator custom_vjp ---
    print("\nTest 8: indicator (forward pass)")
    ind_above = indicator(jnp.array(105.0), 100.0)
    ind_below = indicator(jnp.array(95.0), 100.0)
    print(f"  indicator(105, 100) = {ind_above}  (expected 1.0)")
    print(f"  indicator(95,  100) = {ind_below}  (expected 0.0)")
    assert float(ind_above) == 1.0, "105 > 100 -> indicator must be 1"
    assert float(ind_below) == 0.0, "95 < 100  -> indicator must be 0"

    # --- Vibrato barrier payoff ---
    print("\nTest 9: Vibrato barrier payoff (up-and-out call)")
    B_vib = 115.0
    paths_vib = jnp.array(
        [
            [100.0, 120.0, 110.0],  # breaches 115 -> more likely knocked out
            [100.0, 108.0, 112.0],  # stays below 115 -> more likely survives
        ]
    )
    r_vib, q_vib, sigma_vib, dt_vib = 0.05, 0.0, 0.2, 0.5
    vbp = vibrato_barrier_payoff(
        paths_vib,
        K,
        B_vib,
        is_up=True,
        is_knock_in=False,
        is_call=True,
        r=r_vib,
        q=q_vib,
        sigma=sigma_vib,
        dt=dt_vib,
    )
    print(f"  vibrato_barrier_payoff (up-out call): {vbp}")
    # Vibrato is smooth: breaching path has LOWER payoff than surviving path
    # (not exactly 0 / intrinsic because smoothing width = sigma*sqrt(dt))
    assert float(vbp[0]) < float(vbp[1]), (
        "Breaching path must have lower payoff than surviving path"
    )
    assert float(vbp[0]) >= 0.0, "Payoff must be non-negative"
    assert float(vbp[1]) > 0.0, "Surviving path must have positive payoff"

    print("\nTest 10: Vibrato barrier payoff is differentiable via jax.grad")

    def _vibrato_price(S0):
        paths_test = jnp.array([[S0, S0 * 1.05, S0 * 1.02]])
        return jnp.mean(
            vibrato_barrier_payoff(
                paths_test,
                K,
                B_vib,
                is_up=True,
                is_knock_in=False,
                is_call=True,
                r=r_vib,
                q=q_vib,
                sigma=sigma_vib,
                dt=dt_vib,
            )
        )

    grad_val = jax.grad(_vibrato_price)(100.0)
    print(f"  d(vibrato_payoff)/dS0 = {grad_val}")
    assert jnp.isfinite(grad_val), "Vibrato gradient must be finite"

    print("\n✓ All smoke tests passed")

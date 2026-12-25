"""
Surface Pricing Loop
=====================

Factored surface-pricing routine used by all option-surface calibrators
(Heston, Merton, Bates). Replaces ~40 lines duplicated across the three
legacy calibrators with a single, well-tested helper.

Semantics
---------
`price_surface` takes a model, a market environment, an option surface
(OptionMarketData), and a Fourier/FFT pricing engine, and returns a
vector of model prices aligned with `market_data.quotes`.

Edge cases handled:
- Mixed call/put quotes at the same maturity: calls and puts are priced by
  two separate FFT passes (calls with positive damping, puts with the direct
  negative-damping Carr-Madan transform), so deep-OTM puts stay accurate
  instead of being recovered by a catastrophic call+parity subtraction.
- Non-positive prices: clamped to 0 (arbitrage violation near deep OTM).

Author: Thomas Vaudescal
Created: 2026
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, Protocol

import numpy as np

from backend import rust_accel
from backend.calibration.market_data import OptionMarketData
from backend.core.interfaces import eval_cf_vectorized
from backend.core.market import MarketEnvironment
from backend.engines.fourier.carr_madan import CarrMadanFFTEngine
from backend.instruments.options import VanillaOption
from backend.utils.constants.numerical import GARCH_CALIBRATION_VARIANCE_FLOOR
from backend.utils.logging import get_logger

_logger = get_logger(__name__)


class SurfaceEngine(Protocol):
    """Any engine exposing vectorized `price_strikes` over strikes."""

    def price_strikes(
        self,
        template: VanillaOption,
        model,  # noqa: ANN001 -- duck-typed across Heston/Merton/Bates
        market: MarketEnvironment,
        strikes: np.ndarray,
    ) -> np.ndarray: ...


class MCTerminalSimulator(Protocol):
    """Risk-neutral simulator exposing terminal prices for a single maturity."""

    def terminals(
        self,
        s0: float,
        r: float,
        t: float,
        *,
        n_paths: int,
        rng: np.random.Generator,
        antithetic: bool = ...,
        q: float = ...,
    ) -> np.ndarray: ...


class NoiseReplayTerminalSimulator(MCTerminalSimulator, Protocol):
    """Terminal simulator whose innovations can be pre-drawn and replayed.

    Lets a calibration objective draw the (parameter-independent) common
    random numbers once and reuse them across optimizer evaluations instead
    of re-drawing the identical innovations at every call.
    """

    def draw_terminal_noise(
        self,
        t: float,
        *,
        n_paths: int,
        rng: np.random.Generator,
        antithetic: bool = ...,
    ) -> np.ndarray: ...

    def terminals(  # noqa: D102 -- widens the base protocol with ``noise``
        self,
        s0: float,
        r: float,
        t: float,
        *,
        n_paths: int,
        rng: np.random.Generator,
        antithetic: bool = ...,
        noise: np.ndarray | None = ...,
        q: float = ...,
    ) -> np.ndarray: ...


def price_surface(
    model,  # noqa: ANN001
    market_data: OptionMarketData,
    engine: SurfaceEngine,
) -> np.ndarray:
    """Price every quote of an option surface under a given model.

    Parameters
    ----------
    model : Any
        Fourier-pricable model exposing a characteristic function.
    market_data : OptionMarketData
        Observed option surface.
    engine : SurfaceEngine
        Pricing engine (typically FFTEngine).

    Returns
    -------
    np.ndarray
        Model prices aligned 1-to-1 with `market_data.quotes`.
        Shape: (market_data.n_quotes,).

    Raises
    ------
    ValueError, FloatingPointError, RuntimeError
        Propagated from the engine when pricing fails at a given
        maturity. Callers performing calibration typically catch these
        and return a large penalty instead.
    """
    market = MarketEnvironment(
        spot=market_data.spot,
        rate=market_data.rate,
        dividend_yield=market_data.dividend_yield,
    )

    prices_out = np.empty(market_data.n_quotes)
    idx = 0
    for T in market_data.unique_maturities:
        quotes = market_data.quotes_for_maturity(float(T))
        strikes = np.array([q.strike for q in quotes])
        is_call = np.array([q.is_call for q in quotes], dtype=bool)

        # Two FFT passes per maturity (calls and puts). The put pass uses the
        # engine's direct negative-damping transform, so deep-OTM puts are exact
        # rather than reconstructed by a catastrophic call+parity subtraction.
        prices_T = np.empty(len(quotes))
        for want_call in (True, False):
            mask = is_call == want_call
            if not mask.any():
                continue
            template = VanillaOption(
                strike=float(strikes[mask][0]),
                maturity=float(T),
                is_call=bool(want_call),
            )
            prices_T[mask] = engine.price_strikes(
                template, model, market, strikes[mask]
            )

        prices_out[idx : idx + len(quotes)] = np.maximum(prices_T, 0.0)
        idx += len(quotes)

    return prices_out


def price_surface_safe(
    model,  # noqa: ANN001
    market_data: OptionMarketData,
    engine: SurfaceEngine,
    fail_value: float = np.inf,
) -> np.ndarray:
    """Non-raising variant: returns a vector of `fail_value` on engine errors.

    Useful inside calibration objectives/residual functions to avoid
    exception handling at every evaluation.
    """
    try:
        return price_surface(model, market_data, engine)
    except (ValueError, FloatingPointError, RuntimeError, ArithmeticError) as exc:
        # Silent fallback is intentional for optimization loops, but record
        # the cause at DEBUG level so real bugs are traceable when needed.
        _logger.debug("price_surface_safe fallback to %s: %r", fail_value, exc)
        return np.full(market_data.n_quotes, fail_value)


def price_residuals(
    model,  # noqa: ANN001
    market_data: OptionMarketData,
    engine: SurfaceEngine,
) -> np.ndarray:
    """Return the residual vector (model_price - market_price) per quote.

    Intended for `scipy.optimize.least_squares` (Levenberg-Marquardt).
    """
    return price_surface(model, market_data, engine) - market_data.market_prices


def price_surface_mc(
    simulator: MCTerminalSimulator,
    market_data: OptionMarketData,
    *,
    n_paths: int = 30_000,
    mc_seed: int = 12_345,
    noise_cache: dict[tuple[int, int, float], np.ndarray] | None = None,
) -> np.ndarray:
    """Monte-Carlo counterpart of :func:`price_surface` for nonaffine models.

    Prices every quote of an option surface under a risk-neutral GARCH simulator
    (Duan NGARCH-Q, physical-GARCH model-implied surface) by simulating terminal
    prices once per maturity (with **antithetic variates**) and reusing them across
    that maturity's strikes. A single ``Generator(mc_seed)`` drives the whole
    surface so the result is reproducible across optimizer evaluations (common
    random numbers) — the key to a smooth objective for the derivative-free /
    finite-difference solvers the NGARCH-Q calibrator uses.

    ``noise_cache`` (opt-in; requires a :class:`NoiseReplayTerminalSimulator`)
    stores the per-maturity innovations across calls: the CRN design re-draws
    bit-identical normals at every objective evaluation, and for the GARCH-Q
    kernels that draw dominates the evaluation cost. Within one optimization the
    cache keys are stable, so every call is either all-misses (first evaluation,
    draws sequential from ``Generator(mc_seed)`` exactly as without the cache)
    or all-hits — the returned prices are bit-identical either way. The caller
    owns the dict and its lifetime (clear it to release ~8 bytes × n_paths/2 ×
    total steps).

    Returns model prices aligned 1-to-1 with ``market_data.quotes``.
    """
    fused = _fused_garch_q(simulator)
    if fused is not None:
        noises = _terminal_noises(simulator, market_data, n_paths, mc_seed, noise_cache)
        return fused(_kernel_rows([simulator]), noises, market_data, n_paths)[0]
    rng = np.random.default_rng(mc_seed)
    prices_out = np.empty(market_data.n_quotes)
    idx = 0
    for T in market_data.unique_maturities:
        quotes = market_data.quotes_for_maturity(float(T))
        strikes = np.array([q.strike for q in quotes], dtype=float)
        is_call = np.array([q.is_call for q in quotes], dtype=bool)
        if noise_cache is not None:
            key = (mc_seed, n_paths, float(T))
            noise = noise_cache.get(key)
            if noise is None:
                noise = simulator.draw_terminal_noise(  # type: ignore[attr-defined]
                    float(T), n_paths=n_paths, rng=rng, antithetic=True
                )
                noise_cache[key] = noise
            terminals = simulator.terminals(
                market_data.spot,
                market_data.rate,
                float(T),
                n_paths=n_paths,
                rng=rng,
                antithetic=True,
                noise=noise,  # type: ignore[call-arg]
                q=market_data.dividend_yield,
            )
        else:
            terminals = simulator.terminals(
                market_data.spot,
                market_data.rate,
                float(T),
                n_paths=n_paths,
                rng=rng,
                antithetic=True,
                q=market_data.dividend_yield,
            )
        disc = float(np.exp(-market_data.rate * float(T)))
        calls = disc * np.maximum(terminals[:, None] - strikes[None, :], 0.0).mean(0)
        puts = disc * np.maximum(strikes[None, :] - terminals[:, None], 0.0).mean(0)
        prices_out[idx : idx + len(quotes)] = np.where(is_call, calls, puts)
        idx += len(quotes)
    return prices_out


# =============================================================================
# Batched pricing: many models / simulators on one surface (loss landscape)
# =============================================================================

#: Models per stacked FFT block (bounds the (chunk, n_fft) complex temporaries).
_FFT_BATCH_CHUNK = 64

_PRICING_ERRORS = (ValueError, FloatingPointError, RuntimeError, ArithmeticError)


def _maturity_layout(
    market_data: OptionMarketData,
) -> list[tuple[float, np.ndarray, np.ndarray, np.ndarray]]:
    """Per maturity ``(T, quote positions, strikes, is_call)`` in quote order.

    Same walk as :func:`price_surface` / :func:`price_surface_mc`, so batch
    rows align 1-to-1 with ``market_data.quotes``.
    """
    layout = []
    idx = 0
    for t in market_data.unique_maturities:
        quotes = market_data.quotes_for_maturity(float(t))
        pos = np.arange(idx, idx + len(quotes))
        strikes = np.array([q.strike for q in quotes], dtype=float)
        is_call = np.array([q.is_call for q in quotes], dtype=bool)
        layout.append((float(t), pos, strikes, is_call))
        idx += len(quotes)
    return layout


def price_surface_batch(
    models: Sequence[Any | None],
    market_data: OptionMarketData,
    engine: SurfaceEngine,
) -> np.ndarray:
    """:func:`price_surface` for many models at once, shape ``(n_models, n_quotes)``.

    With the Carr-Madan :class:`~backend.engines.fft_engine.FFTEngine` the
    parameter-independent arrays (Simpson weights, phase, damping, strike
    interpolation weights) are built once, each model's characteristic
    function is evaluated once per maturity and damping (the per-model loop
    evaluates the call transform twice when puts are quoted), and the rows of
    a block go through one 2-D FFT. Prices equal the per-model loop to
    floating-point round-off. Other engines fall back to that loop.

    A ``None`` model, or one whose pricing raises, yields an all-NaN row.
    """
    out = np.full((len(models), market_data.n_quotes), np.nan)
    carr_madan = getattr(engine, "_fft_engine", None)
    if not isinstance(carr_madan, CarrMadanFFTEngine):
        for m, model in enumerate(models):
            if model is not None:
                try:
                    out[m] = price_surface(model, market_data, engine)
                except _PRICING_ERRORS:
                    pass
        return out

    valid = [m for m, model in enumerate(models) if model is not None]
    layout = _maturity_layout(market_data)
    plan = _CarrMadanPlan(carr_madan, market_data, layout)
    for start in range(0, len(valid), _FFT_BATCH_CHUNK):
        rows = valid[start : start + _FFT_BATCH_CHUNK]
        block, ok = plan.price([models[m] for m in rows])
        for k, m in enumerate(rows):
            if ok[k]:
                out[m] = block[k]
    return out


class _CarrMadanPlan:
    """Parameter-independent Carr-Madan arrays for one surface (see above)."""

    def __init__(
        self,
        cm: CarrMadanFFTEngine,
        market_data: OptionMarketData,
        layout: list[tuple[float, np.ndarray, np.ndarray, np.ndarray]],
    ) -> None:
        cfg = cm.config
        self.s0 = float(market_data.spot)
        self.r = float(market_data.rate)
        self.q = float(market_data.dividend_yield)
        self.layout = layout
        self.n_quotes = market_data.n_quotes
        self.n_fft = cfg.n_fft
        self.v = cm._v_grid
        log_s0 = np.log(self.s0)
        # Same operand order as CarrMadanFFTEngine._fft_transform.
        self.weights_phase = (cm._simpson, np.exp(-1j * self.v * (-log_s0)))
        self.log_strikes = -log_s0 + cm._lambda_spacing * np.arange(cfg.n_fft)
        self.alpha_call = cfg.alpha
        self.alpha_put = -cfg.alpha - 1.0
        self.interp = []
        for _t, _pos, strikes, _is_call in layout:
            log_k = np.log(strikes)
            idx = ((log_k + log_s0) / cm._lambda_spacing).astype(np.int64)
            idx = np.clip(idx, 0, cfg.n_fft - 2)
            w = np.clip((log_k - self.log_strikes[idx]) / cm._lambda_spacing, 0.0, 1.0)
            self.interp.append((idx, w))

    def _damped(
        self, models: list, ok: np.ndarray, t: float, alpha: float
    ) -> np.ndarray:
        """Damped prices on the log-strike grid, one row per model."""
        u = self.v - (alpha + 1) * 1j
        denominator = alpha**2 + alpha - self.v**2 + 1j * (2 * alpha + 1) * self.v
        cf = np.zeros((len(models), self.n_fft), dtype=complex)
        for k, model in enumerate(models):
            if not ok[k]:
                continue
            try:
                cf[k] = eval_cf_vectorized(
                    model, u, self.s0, t, self.r, self.q
                )
            except _PRICING_ERRORS:
                ok[k] = False
        with np.errstate(invalid="ignore", divide="ignore", over="ignore"):
            integrand = np.exp(-self.r * t) * cf / denominator
        integrand = np.nan_to_num(integrand, nan=0.0, posinf=0.0, neginf=0.0)
        simpson, phase = self.weights_phase
        fft = np.fft.fft(integrand * simpson * phase, axis=-1)
        return np.exp(-alpha * self.log_strikes) / np.pi * np.real(fft)

    def price(self, models: list) -> tuple[np.ndarray, np.ndarray]:
        ok = np.ones(len(models), dtype=bool)
        out = np.empty((len(models), self.n_quotes))
        for (t, pos, strikes, is_call), (idx, w) in zip(
            self.layout, self.interp, strict=True
        ):
            calls_damped = self._damped(models, ok, t, self.alpha_call)
            calls = (1.0 - w) * calls_damped[:, idx] + w * calls_damped[:, idx + 1]
            calls = np.maximum(calls, 0.0)
            prices = calls
            if not is_call.all():
                put_damped = self._damped(models, ok, t, self.alpha_put)
                puts = (1.0 - w) * put_damped[:, idx] + w * put_damped[:, idx + 1]
                parity = (
                    calls
                    - self.s0 * np.exp(-self.q * t)
                    + strikes * np.exp(-self.r * t)
                )
                puts = np.where(np.isfinite(puts), puts, parity)
                puts = np.maximum(
                    np.nan_to_num(puts, nan=0.0, posinf=0.0, neginf=0.0), 0.0
                )
                prices = np.where(is_call, calls, puts)
            out[:, pos] = np.maximum(prices, 0.0)
        return out, ok


# -----------------------------------------------------------------------------
# GARCH-Q Monte-Carlo: shared noise tape + fused Rust kernel
# -----------------------------------------------------------------------------


def _terminal_noises(
    simulator: Any,
    market_data: OptionMarketData,
    n_paths: int,
    mc_seed: int,
    noise_cache: dict[tuple[int, int, float], np.ndarray] | None,
) -> list[np.ndarray]:
    """Per-maturity innovations, in the order :func:`price_surface_mc` draws them."""
    rng = np.random.default_rng(mc_seed)
    noises = []
    for t in market_data.unique_maturities:
        key = (mc_seed, n_paths, float(t))
        noise = None if noise_cache is None else noise_cache.get(key)
        if noise is None:
            noise = simulator.draw_terminal_noise(
                float(t), n_paths=n_paths, rng=rng, antithetic=True
            )
            if noise_cache is not None:
                noise_cache[key] = noise
        noises.append(rust_accel.f64(noise))
    return noises


def _kernel_rows(simulators: Sequence[Any]) -> np.ndarray:
    """``(n, 6)`` rows ``[variant, omega, alpha, beta, gamma, h0]`` for Rust."""
    return rust_accel.f64([s.kernel_params() for s in simulators])


def _fused_garch_q(simulator: Any):  # noqa: ANN202 -- private closure factory
    """Rust fused pricer for a GARCH-Q simulator, or ``None`` (fallback)."""
    rs = rust_accel.kernels()
    if rs is None or not callable(getattr(simulator, "kernel_params", None)):
        return None
    spy = int(simulator.steps_per_year)

    def fused(
        rows: np.ndarray, noises: list[np.ndarray], md: OptionMarketData, n_paths: int
    ) -> np.ndarray:
        layout = _maturity_layout(md)
        strikes = np.concatenate([lay[2] for lay in layout])
        is_call = np.concatenate([lay[3] for lay in layout])
        quote_mat = np.concatenate(
            [np.full(len(lay[1]), k, dtype=np.int64) for k, lay in enumerate(layout)]
        )
        discounts = rust_accel.f64([np.exp(-md.rate * lay[0]) for lay in layout])
        return np.asarray(
            rs.garch_q_surface_prices(
                rows,
                noises,
                int(n_paths),
                float(np.log(md.spot)),
                float(md.rate - md.dividend_yield) / spy,
                discounts,
                rust_accel.f64(strikes),
                np.ascontiguousarray(is_call),
                np.ascontiguousarray(quote_mat),
                GARCH_CALIBRATION_VARIANCE_FLOOR,
            )
        )

    return fused


def price_surface_mc_batch(
    simulators: Sequence[Any | None],
    market_data: OptionMarketData,
    *,
    n_paths: int = 30_000,
    mc_seed: int = 12_345,
    noise_cache: dict[tuple[int, int, float], np.ndarray] | None = None,
) -> np.ndarray:
    """:func:`price_surface_mc` for many simulators, shape ``(n, n_quotes)``.

    Every row uses the same common random numbers (``mc_seed``), drawn once
    for the whole batch instead of once per simulator. With the Rust wheel
    and GARCH-Q simulators sharing one step grid, one fused call simulates
    all rows. Otherwise each row runs :func:`price_surface_mc` on the shared
    noise tape, bit-identical to the unbatched call. A ``None`` simulator, or
    one whose pricing raises, yields an all-NaN row.
    """
    out = np.full((len(simulators), market_data.n_quotes), np.nan)
    valid = [k for k, s in enumerate(simulators) if s is not None]
    if not valid:
        return out
    cache: dict[tuple[int, int, float], np.ndarray] = (
        {} if noise_cache is None else noise_cache
    )
    first = simulators[valid[0]]
    fused = _fused_garch_q(first)
    same_grid = all(
        callable(getattr(simulators[k], "kernel_params", None))
        and simulators[k].steps_per_year == first.steps_per_year
        for k in valid
    )
    if fused is not None and same_grid:
        noises = _terminal_noises(first, market_data, n_paths, mc_seed, cache)
        rows = _kernel_rows([simulators[k] for k in valid])
        out[valid] = fused(rows, noises, market_data, n_paths)
        return out
    for k in valid:
        sim = simulators[k]
        replay = cache if callable(getattr(sim, "draw_terminal_noise", None)) else None
        try:
            out[k] = price_surface_mc(
                sim, market_data, n_paths=n_paths, mc_seed=mc_seed, noise_cache=replay
            )
        except _PRICING_ERRORS:
            pass
    return out

"""
Replay of one path of the replication app
=========================================

Pure service (no Streamlit): one path of the replay model, the note's events
on it, and at each frame (monthly, at most ``REPLAY_MAX_FRAMES`` intervals,
observation dates included) the note value, its delta, the value of the
hedge's vanillas and three desk P&L.

Conventions
-----------
- The path uses the kernels' scheme (``backend.accel.numba_kernels``) on the
  pricing grid, driven by explicit normals drawn from the trajectory seed,
  ``MODEL_NORMALS_PER_STEP`` a step in the kernels' order, under the six models
  (Merton and Bates jumps by Poisson inversion, GARCH daily). Its variance state
  is the kernels' ``var_stop``: ``sigma^2`` (GBM, Merton), ``v`` (Heston,
  Bates), ``252 h`` (Heston-Nandi, NGARCH-Q). A revaluation restarts from it.
- Note value at a frame: the value just before the flow paid at that frame
  (coupon, call or redemption included), so ``note_value[0]`` is the price and
  ``note_value[-1]`` the final flow. The remaining life is priced by
  ``price_note`` started in mid-life (``REPLAY_N_PATHS`` paths, same seed at
  every frame, so the normals are common between frames and bumps).
- Delta: central difference on ``s0`` at fixed fixing, same seed.
- Vanillas: ``hedge_value(model, S, var, tau, ...)``, Black-Scholes at the
  model vol under GBM (not the quoted IV, so the static book does not start at
  exactly zero), COS under Heston at the current variance: one call per
  maturity, type and frame, for the spot and its two delta bumps at once.
  Merton, Bates and Heston-Nandi: ``backend.hedging.vanilla_state.vanilla_values``
  at the current state (Merton's series, COS). NGARCH-Q has no characteristic
  function: a Monte-Carlo estimate (``ngarch_vanilla_prices``, the stress's
  ``STRESS_N_PATHS`` paths and seed, one simulation a frame for the three
  spots), an approximation whose error, about 1 % of an ATM price, enters the
  vanilla value.
- P&L, discounted to t = 0, desk short the note. Non couvert: premium minus
  note value minus flows paid. Statique: plus the vanillas (kept after a call
  until their expiry) and the fixed underlying of the book, sold when the note
  dies (``backend.hedging.backtest`` convention, so the final value equals the
  backtest P&L of this path). Delta rebalancé: the underlying follows
  ``u = Δnote - sum q_i Δ_i`` (positive = buy, as ``bucket_hedges``) at each
  frame, its carry at ``r - q`` counted, and the vanillas are sold at their
  model value at the call.

Author: Thomas Vaudescal
Created: 2026
"""

from __future__ import annotations

import dataclasses
import math
import time
from collections.abc import Sequence

import jax.numpy as jnp
import numpy as np

from backend.accel import norm_cdf_scalar, poisson_count, price_note_spot_ladder
from backend.accel.note_spec import NoteSpec, note_spec_from_product
from backend.core.interfaces import Model
from backend.engines.aad import enable_jax_x64
from backend.engines.aad.calibration.cos_pricer import cos_price_call, cos_price_put
from backend.hedging import (
    VOL_FLOOR,
    HedgeInstrument,
    HedgePortfolio,
    grid_steps,
    instrument_steps,
    kernel_model,
    ngarch_vanilla_prices,
    vanilla_values,
)

enable_jax_x64()
from backend.market.synthetic import SyntheticMarket
from backend.models.bates import BatesModel
from backend.models.heston import HestonModel
from backend.models.heston_nandi import HestonNandiGARCHModel
from backend.models.merton import MertonModel
from backend.models.ngarch_q import NGARCHRiskNeutralModel
from backend.rust_accel import f64 as _f64
from backend.rust_accel import kernels as _rust_kernels
from backend.utils.constants.numerical import GARCH_CALIBRATION_VARIANCE_FLOOR
from backend.utils.constants.replication import (
    DECREMENT_PERCENT,
    DECREMENT_POINTS,
    GARCH_KERNEL_STEPS_PER_YEAR,
    MODEL_NORMALS_PER_STEP,
    NOTE_KIND_CAPITAL_PROTECTED,
    NOTE_KIND_PHOENIX,
    NOTE_KIND_REVERSE_CONVERTIBLE,
    REPRICE_COS_N,
    STRESS_DELTA_BUMP_REL,
    SYNTH_COS_N,
)
from backend.utils.logging import get_logger
from backend.utils.math import bs_price
from streamlit_app.replication.services.termsheet import TermSheet

logger = get_logger(__name__)

__all__ = [
    "REPLAY_N_PATHS",
    "SCENARIOS",
    "ObservationEvent",
    "Replay",
    "find_seed",
    "hedge_value",
    "replay",
    "simulate_path",
]

REPLAY_N_PATHS = 4096
REPLAY_VALUE_SEED = 7
REPLAY_FRAMES_PER_YEAR = 12
REPLAY_MAX_FRAMES = 60
REPLAY_SEARCH_TRIES = 500
REPLAY_EARLY_FRACTION = 0.5
REPLAY_MIN_TAU = 1.0 / 252.0
_COS_SPOTS = 3  # spot and its two delta bumps, priced in one COS call
# Vanillas by ``vanilla_values`` at the path's variance state (series or COS).
_STATE_MODELS = (MertonModel, BatesModel, HestonNandiGARCHModel)
SCENARIOS: tuple[str, ...] = (
    "Aléatoire",
    "Rappelée tôt",
    "Barrière KI touchée",
    "Jusqu’à l’échéance",
)


@dataclasses.dataclass(frozen=True)
class ObservationEvent:
    """State of the note after one observation date."""

    t: float
    step: int
    spot: float
    coupon_paid: float
    coupon_missed: bool
    called: bool
    ki_hit: bool
    missed: int


@dataclasses.dataclass(frozen=True)
class PathOutcome:
    """One path on the pricing grid and the note's events on it."""

    spot: np.ndarray
    var: np.ndarray
    flows: np.ndarray
    events: tuple[ObservationEvent, ...]
    ki_step: int | None
    stop_step: int
    called: bool
    ki_state: np.ndarray
    missed_state: np.ndarray
    spot_mkt: np.ndarray = dataclasses.field(
        default_factory=lambda: np.zeros(0, dtype=np.float64)
    )

    @property
    def market_spot(self) -> np.ndarray:
        return self.spot_mkt


@dataclasses.dataclass(frozen=True, eq=False)
class Replay:
    """Series of one replayed path (module docstring), per frame."""

    times: np.ndarray
    steps: np.ndarray
    spot: np.ndarray
    variance: np.ndarray
    path_times: np.ndarray
    path_spot: np.ndarray
    note_value: np.ndarray
    note_delta: np.ndarray
    vanilla_value: np.ndarray
    underlying: np.ndarray
    pnl_unhedged: np.ndarray
    pnl_static: np.ndarray
    pnl_dynamic: np.ndarray
    events: tuple[ObservationEvent, ...]
    ki_time: float | None
    stop_time: float
    called: bool
    flows_pv: float
    premium: float
    fixing: float
    notional: float
    levels: dict[str, float]
    seed: int
    elapsed_s: float
    obs_times: np.ndarray = dataclasses.field(default_factory=lambda: np.zeros(0))
    kind: str = "phoenix"
    first_call_time: float = 0.0
    barrier_monitoring: str = "continuous"


# --- one path ----------------------------------------------------------------------


def _normals(seed: int, width: int) -> np.ndarray:
    return np.random.default_rng([REPLAY_VALUE_SEED, seed]).standard_normal(width)


def _jump_path(
    name: str,
    params: np.ndarray,
    s0: float,
    mu: float,
    dt: float,
    n: int,
    z: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Merton and Bates: the diffusion step (GBM or Heston) at the compensated
    drift, then the step's jumps, count by Poisson inversion, then size."""
    merton = name == "merton"
    j0 = 1 if merton else 5
    lam, mu_j, sigma_j = (float(x) for x in params[j0 : j0 + 3])
    kj = math.exp(mu_j + 0.5 * sigma_j * sigma_j) - 1.0
    mu_eff = mu - lam * kj
    lam_dt = lam * dt
    e_lam = math.exp(-lam_dt)
    sigma = float(params[0])
    drift = (mu_eff - 0.5 * sigma**2) * dt
    diffusion = sigma * math.sqrt(dt)
    kappa, theta, alpha, rho = (0.0,) * 4 if merton else (float(x) for x in params[1:5])
    srho = math.sqrt(1.0 - rho * rho)
    kz = MODEL_NORMALS_PER_STEP[name]
    ls, v = 0.0, sigma * sigma if merton else sigma
    spot, var = np.empty(n + 1), np.empty(n + 1)
    spot[0], var[0] = s0, v
    for j in range(1, n + 1):
        zj = z[kz * (j - 1) : kz * j]
        if merton:
            ls += drift + diffusion * zj[0]
            zc, zs = zj[1], zj[2]
        else:
            vp = max(v, 0.0)
            sq = math.sqrt(vp * dt)
            ls += (mu_eff - 0.5 * vp) * dt + sq * zj[0]
            v += kappa * (theta - vp) * dt + alpha * sq * (rho * zj[0] + srho * zj[1])
            zc, zs = zj[2], zj[3]
        n_jumps = poisson_count(norm_cdf_scalar(float(zc)), e_lam, lam_dt)
        if n_jumps > 0:
            ls += n_jumps * mu_j + math.sqrt(n_jumps) * sigma_j * zs
        spot[j], var[j] = s0 * math.exp(ls), v
    return spot, var


def _garch_path(
    name: str,
    params: np.ndarray,
    s0: float,
    mu: float,
    dt: float,
    n: int,
    z: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Heston-Nandi and NGARCH-Q, one normal a trading day. The variance state
    is the kernels' ``var_stop``: ``252 h``, ``h`` that of the next return."""
    omega, g_alpha, beta, gamma, v = (float(x) for x in params)
    r_step = mu * dt
    scale = float(GARCH_KERNEL_STEPS_PER_YEAR)
    ls = 0.0
    spot, var = np.empty(n + 1), np.empty(n + 1)
    spot[0], var[0] = s0, v * scale
    for j in range(1, n + 1):
        z1 = float(z[j - 1])
        if name == "heston_nandi":
            sqrt_h = math.sqrt(max(v, 0.0))
            ls += r_step - 0.5 * v + sqrt_h * z1
            d = z1 - gamma * sqrt_h
            v = omega + beta * v + g_alpha * (d * d)
        else:
            v = max(v, GARCH_CALIBRATION_VARIANCE_FLOOR)
            sqrt_h = math.sqrt(v)
            ls += r_step - 0.5 * v + sqrt_h * z1
            d = z1 - gamma
            v = omega + g_alpha * v * d * d + beta * v
        spot[j], var[j] = s0 * math.exp(ls), v * scale
    return spot, var


def _spot_path(
    km: tuple[str, np.ndarray], s0: float, r: float, q: float, T: float, n: int, z
) -> tuple[np.ndarray, np.ndarray]:
    """Spot and variance state on the grid, the kernels' scheme and their
    ``var_stop`` convention (``backend.accel.numba_kernels``)."""
    name, params = km
    dt = T / n
    mu = r - q
    if name in ("merton", "bates"):
        return _jump_path(name, params, s0, mu, dt, n, z)
    if name in ("heston_nandi", "ngarch_q"):
        return _garch_path(name, params, s0, mu, dt, n, z)
    if name == "gbm":
        sigma = float(params[0])
        drift = (mu - 0.5 * sigma**2) * dt
        ls = np.concatenate([[0.0], np.cumsum(drift + sigma * math.sqrt(dt) * z)])
        return s0 * np.exp(ls), np.full(n + 1, sigma * sigma)
    v0, kappa, theta, alpha, rho = (float(x) for x in params)
    srho = math.sqrt(1.0 - rho * rho)
    ls, v = 0.0, v0
    spot, var = np.empty(n + 1), np.empty(n + 1)
    spot[0], var[0] = s0, v0
    for j in range(1, n + 1):
        z1, z2 = z[2 * (j - 1)], z[2 * (j - 1) + 1]
        vp = max(v, 0.0)
        sq = math.sqrt(vp * dt)
        ls += (mu - 0.5 * vp) * dt + sq * z1
        v += kappa * (theta - vp) * dt + alpha * sq * (rho * z1 + srho * z2)
        spot[j], var[j] = s0 * math.exp(ls), v
    return spot, var


def _events(spec: NoteSpec, spot: np.ndarray, r: float, T: float) -> PathOutcome:
    """Walk the note on the path in the kernels' order (coupon, then call)."""
    n = spot.size - 1
    dt = T / n
    fixing = spot[0]
    ki_level = spec.ki_barrier * fixing
    amt = spec.coupon_per_obs * spec.notional
    flows = np.zeros(n + 1)
    ki_state = np.zeros(n + 1, dtype=bool)
    missed_state = np.zeros(n + 1, dtype=np.int64)
    breached = (not spec.ki_at_maturity) and spec.ki_every_step and spot[0] <= ki_level
    ki_step = 0 if breached else None
    missed, alive, stop, called = 0, True, n, False
    obs = {int(s): k for k, s in enumerate(spec.obs_steps)}
    events = []
    for j in range(1, n + 1):
        s = spot[j]
        if alive:
            if (
                (not spec.ki_at_maturity)
                and spec.ki_every_step
                and s <= ki_level
                and not breached
            ):
                breached, ki_step = True, j
            if j in obs:
                if (
                    (not spec.ki_at_maturity)
                    and (not spec.ki_every_step)
                    and s <= ki_level
                    and not breached
                ):
                    breached, ki_step = True, j
                perf = s / fixing
                paid, miss, call = 0.0, False, False
                if spec.kind_id == NOTE_KIND_PHOENIX:
                    if perf >= spec.coupon_barrier:
                        paid = amt * ((missed + 1) if spec.memory else 1)
                        missed = 0
                    else:
                        miss = True
                        missed = missed + 1 if spec.memory else 0
                    if j >= spec.first_call_step and perf >= spec.autocall:
                        flows[j] += spec.notional
                        called = j < n
                        alive, stop, call = False, j, called
                elif spec.kind_id == NOTE_KIND_REVERSE_CONVERTIBLE:
                    paid = amt
                flows[j] += paid
                events.append(
                    ObservationEvent(j * dt, j, s, paid, miss, call, breached, missed)
                )
            if alive and j == n:
                if spec.ki_at_maturity and s <= ki_level and not breached:
                    breached, ki_step = True, j
                if spec.kind_id == NOTE_KIND_CAPITAL_PROTECTED:
                    up = min(max(s / fixing - 1.0, 0.0), spec.cap - 1.0)
                    flows[j] += spec.notional * (
                        spec.protection + spec.participation * up
                    )
                elif breached:
                    flows[j] += spec.notional * min(s / fixing, 1.0)
                else:
                    flows[j] += spec.notional
        ki_state[j], missed_state[j] = breached, missed
    ki_state[0] = (
        (not spec.ki_at_maturity) and spot[0] <= ki_level and spec.ki_every_step
    )
    return PathOutcome(
        spot,
        np.zeros(0),
        flows,
        tuple(events),
        ki_step,
        stop,
        called,
        ki_state,
        missed_state,
    )


def _apply_decrement_1d(
    spot: np.ndarray,
    spec: NoteSpec,
    q: float,
    dt: float,
) -> np.ndarray:
    """Transform a 1-D market spot path into the note's AR index trajectory."""
    if spec.decrement_mode == DECREMENT_PERCENT:
        steps = np.arange(spot.size, dtype=np.float64)
        return spot * np.exp((q - spec.decrement_rate) * steps * dt)
    if spec.decrement_mode == DECREMENT_POINTS:
        out = np.empty_like(spot)
        out[0] = spot[0]
        drag = spec.decrement_rate * spot[0] * dt
        q_mult = math.exp(q * dt)
        for j in range(1, spot.size):
            out[j] = max(out[j - 1] * (spot[j] / spot[j - 1]) * q_mult - drag, 0.0)
        return out
    return spot


def simulate_path(
    ts: TermSheet, market: SyntheticMarket, model: Model, seed: int
) -> tuple[PathOutcome, np.ndarray]:
    """The path of ``seed`` with its events, and the normals that drive it."""
    T = float(ts.maturity)
    n = grid_steps(T)
    km = kernel_model(model)
    width = n * MODEL_NORMALS_PER_STEP[km[0]]
    z = _normals(seed, width)
    spot_mkt, var = _spot_path(
        km, market.spot, market.rate, market.dividend_yield, T, n, z
    )
    spec = note_spec_from_product(ts.build_note(), n, market.rate)
    spot = _apply_decrement_1d(spot_mkt, spec, market.dividend_yield, T / n)
    out = _events(spec, spot, market.rate, T)
    return dataclasses.replace(out, var=var, spot_mkt=spot_mkt), z


def _matches(scenario: str, out: PathOutcome, n: int) -> bool:
    if scenario == SCENARIOS[1]:
        return out.called and out.stop_step <= REPLAY_EARLY_FRACTION * n
    if scenario == SCENARIOS[2]:
        return out.ki_step is not None
    if scenario == SCENARIOS[3]:  # untouched, else it repeats the knock-in case
        return out.stop_step == n and out.ki_step is None
    return True


def find_seed(
    ts: TermSheet,
    market: SyntheticMarket,
    model: Model,
    scenario: str,
    start: int = 0,
    tries: int = REPLAY_SEARCH_TRIES,
) -> int | None:
    """First seed from ``start`` whose path produces ``scenario``, else None."""
    if scenario not in SCENARIOS:
        raise ValueError(f"Scénario inconnu « {scenario} ».")
    n = grid_steps(float(ts.maturity))
    for seed in range(start, start + tries):
        out, _ = simulate_path(ts, market, model, seed)
        if _matches(scenario, out, n):
            return seed
    return None


# --- hedge valuation ---------------------------------------------------------------


def hedge_value(
    model: Model,
    S: float,
    var: float,
    tau: np.ndarray,
    instruments: Sequence[HedgeInstrument],
    market: SyntheticMarket,
) -> np.ndarray:
    """Value of each vanilla at spot ``S``, variance ``var``, remaining ``tau``.

    The single valuation point of the replay: GBM Black-Scholes at
    ``sqrt(var)``, Heston COS with ``v0 = var`` (floored), Merton, Bates and
    Heston-Nandi ``backend.hedging.vanilla_state.vanilla_values`` at the state
    ``var``, NGARCH-Q a Monte-Carlo estimate (``_ngarch_values``). Under
    ``REPLAY_MIN_TAU`` the intrinsic value is used.
    """
    values: np.ndarray = _hedge_values(
        model, np.array([S]), var, tau, instruments, market
    )[0]
    return values


def _ngarch_values(
    model: NGARCHRiskNeutralModel,
    spots: np.ndarray,
    var: float,
    tau: np.ndarray,
    instruments: Sequence[HedgeInstrument],
    market: SyntheticMarket,
) -> np.ndarray:
    """NGARCH-Q vanillas at several spots, an approximation: no characteristic
    function, so ``ngarch_vanilla_prices`` estimates them by Monte-Carlo (its
    defaults, those of the stress: ``STRESS_N_PATHS`` paths, the same seed at
    every frame) from ``h0 = var / 252`` over the remaining lives ``tau``. One
    simulation serves every spot: the GARCH returns do not depend on the level,
    so a vanilla at spot ``S`` is ``S / S_0`` times the vanilla of strike
    ``K S_0 / S`` at ``S_0``."""
    s0 = float(spots[0])
    start = dataclasses.replace(model, h0=var / GARCH_KERNEL_STEPS_PER_YEAR)
    book = [
        dataclasses.replace(inst, strike=inst.strike * s0 / float(s), maturity=float(t))
        for s in spots
        for inst, t in zip(instruments, tau)
    ]
    prices = ngarch_vanilla_prices(book, market, start, s0)
    values: np.ndarray = (
        prices.reshape(spots.size, len(instruments)) * (spots / s0)[:, None]
    )
    return values


def _hedge_values(
    model: Model,
    spots: np.ndarray,
    var: float,
    tau: np.ndarray,
    instruments: Sequence[HedgeInstrument],
    market: SyntheticMarket,
) -> np.ndarray:
    """``hedge_value`` at several spots (rows), one column per vanilla.

    Under Heston, one COS call per (maturity, type) group. The COS price is
    homogeneous of degree one in (S, K), so the other spots become scaled
    strikes at ``spots[0]``. The strikes are padded to one length per hedge,
    so JAX compiles once per hedge size, not once per group size.
    """
    spots = np.asarray(spots, dtype=np.float64)
    out = np.zeros((spots.size, len(instruments)))
    rs = _rust_kernels()
    if rs is not None and isinstance(
        model, HestonModel | BatesModel | HestonNandiGARCHModel
    ):
        cos_idxs: list[int] = []
        for k, inst in enumerate(instruments):
            t = float(tau[k])
            if t <= 0.0:
                continue
            if t < REPLAY_MIN_TAU:
                sign = 1.0 if inst.is_call else -1.0
                out[:, k] = np.maximum(sign * (spots - inst.strike), 0.0)
            else:
                cos_idxs.append(k)
        if cos_idxs:
            if isinstance(model, HestonModel):
                kind = 0
                params = _f64(
                    [
                        max(float(var), VOL_FLOOR**2),
                        model.kappa,
                        model.theta,
                        model.alpha,
                        model.rho,
                    ]
                )
                n_cos, spy, analytic, hn_q = SYNTH_COS_N, 252, True, True
            elif isinstance(model, BatesModel):
                kind = 1
                params = _f64(
                    [
                        max(float(var), 0.0),
                        model.kappa,
                        model.theta,
                        model.alpha,
                        model.rho,
                        model.lam,
                        model.alpha_j,
                        model.sigma_j,
                    ]
                )
                n_cos, spy, analytic, hn_q = REPRICE_COS_N, 252, False, False
            else:
                kind = 2
                params = _f64(
                    [
                        model.omega,
                        model.alpha,
                        model.beta,
                        model.gamma,
                        max(float(var), 0.0) / model.steps_per_year,
                    ]
                )
                n_cos, spy, analytic, hn_q = (
                    REPRICE_COS_N,
                    int(model.steps_per_year),
                    False,
                    False,
                )
            out[:, cos_idxs] = rs.cos_price_grid_spots(
                kind,
                params,
                _f64(spots),
                _f64([instruments[k].strike for k in cos_idxs]),
                _f64([float(tau[k]) for k in cos_idxs]),
                np.asarray([instruments[k].is_call for k in cos_idxs], dtype=bool),
                float(market.rate),
                float(market.dividend_yield),
                n_cos,
                spy,
                analytic,
                hn_q,
            )
        return out
    groups: dict[tuple[float, bool], list[int]] = {}
    garch: list[int] = []
    for k, inst in enumerate(instruments):
        t = float(tau[k])
        if t <= 0.0:
            continue
        if t < REPLAY_MIN_TAU:
            sign = 1.0 if inst.is_call else -1.0
            out[:, k] = np.maximum(sign * (spots - inst.strike), 0.0)
        elif isinstance(model, HestonModel):
            groups.setdefault((t, inst.is_call), []).append(k)
        elif isinstance(model, _STATE_MODELS):
            out[:, k] = vanilla_values(
                model,
                spots,
                np.full(spots.size, var),
                t,
                inst.strike,
                inst.is_call,
                market.rate,
                market.dividend_yield,
            ).price
        elif isinstance(model, NGARCHRiskNeutralModel):
            garch.append(k)
        else:
            vol = max(math.sqrt(max(var, 0.0)), VOL_FLOOR)
            for i, s in enumerate(spots):
                out[i, k] = bs_price(
                    float(s),
                    inst.strike,
                    t,
                    market.rate,
                    vol,
                    inst.is_call,
                    market.dividend_yield,
                )
    if garch and isinstance(model, NGARCHRiskNeutralModel):
        out[:, garch] = _ngarch_values(
            model, spots, var, tau[garch], [instruments[k] for k in garch], market
        )
    if not groups or not isinstance(model, HestonModel):
        return out
    s0 = float(spots[0])
    width = _COS_SPOTS * len(instruments)
    v0 = max(var, VOL_FLOOR**2)
    for (t, is_call), ks in groups.items():
        strikes = np.array([instruments[k].strike for k in ks])
        scaled = (strikes[None, :] * s0 / spots[:, None]).ravel()
        padded = np.full(max(width, scaled.size), scaled[0])
        padded[: scaled.size] = scaled
        fn = cos_price_call if is_call else cos_price_put
        prices = np.asarray(
            fn(
                jnp.asarray(padded),
                t,
                s0,
                market.rate,
                market.dividend_yield,
                v0,
                model.kappa,
                model.theta,
                model.alpha,
                model.rho,
                SYNTH_COS_N,
            )
        )[: scaled.size]
        out[:, ks] = prices.reshape(spots.size, len(ks)) * (spots / s0)[:, None]
    return out


# --- replay --------------------------------------------------------------------------


def _frames(n: int, T: float, spec: NoteSpec, stop: int) -> np.ndarray:
    step = max(
        round(n / (REPLAY_FRAMES_PER_YEAR * T)), math.ceil(n / REPLAY_MAX_FRAMES)
    )
    grid = set(range(0, n + 1, max(step, 1))) | {n, stop}
    grid |= {int(s) for s in spec.obs_steps}
    return np.array(sorted(grid), dtype=np.int64)


def _remaining(spec: NoteSpec, j: int, n: int, r: float, dt: float) -> NoteSpec:
    keep = spec.obs_steps > j
    steps = spec.obs_steps[keep] - j
    return dataclasses.replace(
        spec,
        obs_steps=steps.astype(np.int64),
        obs_df=np.exp(-r * steps * dt),
        first_call_step=max(0, spec.first_call_step - j),
    )


def _absorbed_note_pv(
    spec: NoteSpec,
    j: int,
    n: int,
    r: float,
    dt: float,
    ki_hit0: bool,
    missed0: int,
) -> float:
    """Exact remaining PV when a points-decrement index has been absorbed at 0."""
    if j >= n:
        return 0.0
    rem_t = (n - j) * dt
    df_mat = math.exp(-r * rem_t)
    if spec.kind_id == NOTE_KIND_CAPITAL_PROTECTED:
        return float(spec.protection * spec.notional * df_mat)
    amt = spec.coupon_per_obs * spec.notional
    pv = 0.0
    breached = bool(ki_hit0)
    missed = int(missed0)
    if (not spec.ki_at_maturity) and spec.ki_every_step and 0.0 <= spec.ki_barrier:
        breached = True
    called_early = False
    for step in spec.obs_steps:
        s = int(step)
        if s <= j:
            continue
        df = math.exp(-r * (s - j) * dt)
        if (
            (not spec.ki_at_maturity)
            and (not spec.ki_every_step)
            and 0.0 <= spec.ki_barrier
        ):
            breached = True
        if spec.kind_id == NOTE_KIND_PHOENIX:
            if 0.0 >= spec.coupon_barrier:
                pv += amt * ((missed + 1) if spec.memory else 1) * df
                missed = 0
            elif spec.memory:
                missed += 1
            if s >= spec.first_call_step and 0.0 >= spec.autocall:
                pv += spec.notional * df
                called_early = True
                break
        elif spec.kind_id == NOTE_KIND_REVERSE_CONVERTIBLE:
            pv += amt * df
    if not called_early:
        if spec.ki_at_maturity and 0.0 <= spec.ki_barrier:
            breached = True
        pv += (0.0 if breached else spec.notional) * df_mat
    return float(pv)


def replay(
    ts: TermSheet,
    market: SyntheticMarket,
    model: Model,
    hedge: HedgePortfolio,
    premium: float,
    seed: int,
    *,
    n_paths: int = REPLAY_N_PATHS,
) -> Replay:
    """Replay ``hedge`` against the short note on the path of ``seed``."""
    start = time.perf_counter()
    T = float(ts.maturity)
    n = grid_steps(T)
    dt = T / n
    r, q, s0 = market.rate, market.dividend_yield, market.spot
    out, _ = simulate_path(ts, market, model, seed)
    spec = note_spec_from_product(ts.build_note(), n, r)
    name, params = kernel_model(model)
    frames = _frames(n, T, spec, out.stop_step)
    insts = hedge.instruments
    qty = np.asarray(hedge.quantities, dtype=np.float64)
    expiry = np.maximum(instrument_steps(insts, T, n), 1) if insts else np.zeros(0)
    sign = np.array([1.0 if i.is_call else -1.0 for i in insts])
    strikes = np.array([i.strike for i in insts])
    spot_mkt = out.spot_mkt if out.spot_mkt.size == out.spot.size else out.spot
    pay = np.array(
        [
            max(sign[k] * (spot_mkt[e] - strikes[k]), 0.0) * math.exp(-r * e * dt)
            for k, e in enumerate(expiry)
        ]
    )
    disc_flows = out.flows * np.exp(-r * np.arange(n + 1) * dt)
    mid = float(qty @ np.array([i.price for i in insts])) if insts else 0.0

    def note_ex_many(j: int, spots: Sequence[float]) -> np.ndarray:
        if j >= out.stop_step or j >= n:
            return np.zeros(len(spots), dtype=np.float64)
        p = params.copy()
        if name in ("heston", "bates"):
            p[0] = max(float(out.var[j]), 0.0)
        elif name in ("heston_nandi", "ngarch_q"):
            p[4] = max(float(out.var[j]), 0.0) / GARCH_KERNEL_STEPS_PER_YEAR
        if j == 0:
            means, _ = price_note_spot_ladder(
                spec,
                (name, p),
                spots,
                r,
                q,
                T,
                n,
                n_paths,
                REPLAY_VALUE_SEED,
                fixing=s0,
            )
            return means
        sub = _remaining(spec, j, n, r, dt)
        means, _ = price_note_spot_ladder(
            sub,
            (name, p),
            spots,
            r,
            q,
            (n - j) * dt,
            n - j,
            n_paths,
            REPLAY_VALUE_SEED,
            fixing=s0,
            ki_hit0=bool(out.ki_state[j]),
            missed0=int(out.missed_state[j]),
        )
        return means

    def vanillas(j: int, spots: list[float]) -> np.ndarray:
        tau = (expiry - j) * dt
        return _hedge_values(
            model, np.array(spots), float(out.var[j]), tau, insts, market
        )

    m = frames.size
    value, delta = np.zeros(m), np.zeros(m)
    van, u_dyn = np.zeros(m), np.zeros(m)
    unh, stat, dyn = np.zeros(m), np.zeros(m), np.zeros(m)
    gain, unwind = 0.0, None
    stop = out.stop_step
    for i, j in enumerate(frames):
        j = int(j)
        s_idx = float(out.spot[j])
        s_mkt = float(spot_mkt[j])
        t = j * dt
        df = math.exp(-r * t)
        h_idx = STRESS_DELTA_BUMP_REL * s_idx
        h_mkt = STRESS_DELTA_BUMP_REL * s_mkt
        live = j < stop and j < n
        if live and s_idx <= 0.0:
            ex = _absorbed_note_pv(
                spec, j, n, r, dt, bool(out.ki_state[j]), int(out.missed_state[j])
            )
            value[i] = ex + out.flows[j]
            delta[i] = 0.0
        elif j == 0:
            # Anchor t = 0 cleanly on the book's initial premium so pnl_unhedged[0] == 0.
            ex = float(premium) - float(out.flows[0])
            value[i] = float(premium)
            if live and h_idx > 0.0 and h_mkt > 0.0:
                bumps = note_ex_many(0, [s_idx + h_idx, s_idx - h_idx])
                delta[i] = (float(bumps[0]) - float(bumps[1])) / (2.0 * h_mkt)
        else:
            note_vals = note_ex_many(
                j,
                [s_idx, s_idx + h_idx, s_idx - h_idx]
                if live and h_idx > 0.0
                else [s_idx],
            )
            ex = float(note_vals[0])
            value[i] = ex + out.flows[j]
            if live and h_idx > 0.0 and h_mkt > 0.0:
                # Market delta dV/dS_mkt = (V(I(1+eps)) - V(I(1-eps))) / (2 eps S_mkt).
                delta[i] = (float(note_vals[1]) - float(note_vals[2])) / (2.0 * h_mkt)
        alive_v = expiry > j
        grid = (
            vanillas(j, [s_mkt, s_mkt + h_mkt, s_mkt - h_mkt] if live else [s_mkt])
            if insts
            else None
        )
        vals = grid[0] if grid is not None else np.zeros(0)
        van[i] = float(qty[alive_v] @ vals[alive_v]) if insts else 0.0
        expired = float(qty[~alive_v] @ pay[~alive_v]) if insts else 0.0
        paid = float(disc_flows[: j + 1].sum())
        unh[i] = premium - df * ex - paid
        t_u = min(j, stop) * dt
        under = hedge.underlying_qty * (
            math.exp(-(r - q) * t_u) * float(spot_mkt[min(j, stop)]) - s0
        )
        stat[i] = unh[i] - mid - hedge.cost + df * van[i] + expired + under
        # rebalanced book: underlying gain since the previous frame
        if i > 0:
            jp = int(frames[i - 1])
            if jp < stop:
                gain += (
                    u_dyn[i - 1]
                    * math.exp(-r * jp * dt)
                    * (math.exp(-(r - q) * (j - jp) * dt) * s_mkt - float(spot_mkt[jp]))
                )
        if unwind is None:
            book = df * van[i] + expired
            if j >= stop and out.called:
                unwind = book
        else:
            book = unwind
        dyn[i] = unh[i] - mid - hedge.cost + book + gain
        if live and grid is not None and h_mkt > 0.0:
            up, dn = grid[1], grid[2]
            v_delta = float(qty[alive_v] @ ((up - dn)[alive_v] / (2.0 * h_mkt)))
            u_dyn[i] = delta[i] - v_delta
        elif live:
            u_dyn[i] = delta[i]
    ki_t = None if out.ki_step is None else out.ki_step * dt
    res = Replay(
        times=frames * dt,
        steps=frames,
        spot=out.spot[frames],
        variance=out.var[frames],
        path_times=np.arange(n + 1) * dt,
        path_spot=out.spot,
        note_value=value,
        note_delta=delta,
        vanilla_value=van,
        underlying=u_dyn,
        pnl_unhedged=unh,
        pnl_static=stat,
        pnl_dynamic=dyn,
        events=out.events,
        ki_time=ki_t,
        stop_time=stop * dt,
        called=out.called,
        flows_pv=float(disc_flows.sum()),
        premium=float(premium),
        fixing=s0,
        notional=float(ts.notional),
        levels={
            "ki": spec.ki_barrier * s0,
            "coupon": spec.coupon_barrier * s0,
            "autocall": spec.autocall * s0,
        },
        seed=seed,
        elapsed_s=time.perf_counter() - start,
        obs_times=spec.obs_steps.astype(np.float64) * dt,
        kind=ts.kind,
        first_call_time=float(ts.first_call_time),
        barrier_monitoring=ts.barrier_monitoring,
    )
    logger.debug("replay seed %d: %d frames in %.2f s", seed, m, res.elapsed_s)
    return res

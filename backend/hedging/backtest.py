"""
Residual P&L Backtest and Stress of a Hedged Note
=================================================

The desk sells a structured note and holds a static hedge
(``backend.hedging.optimizer.HedgePortfolio``, sign convention there: ``q > 0``
= buy, hedge ≈ + note exposure). ``run_backtest`` replays that book on
simulated paths of a model, ``stress`` reprices it after an instantaneous
market shock. Pure backend: products and ``Model`` objects in, no term sheet.

Book replay (``run_backtest``)
------------------------------
Every amount is **discounted to t = 0** at the flat rate ``r`` (cash earns
``r``, so financing nets out). Per path, the desk's P&L is

``pnl = note_price - note_pv - (sum q_i price_i + sum h_i |q_i|)
+ sum q_i hedge_pv_i + u (exp(-(r - q) t_stop) S_stop - S0)``

- ``+ note_price``: premium received when the note is sold, at the price of
  the model the hedge was **built** in (the caller passes it).
- ``- note_pv``: the note's discounted cash flows on the path (coupons,
  autocall redemption or final redemption), ``NotePaths.pv``.
- ``- sum q_i price_i - sum h_i |q_i|``: set-up of the vanilla book at mid plus
  the half-spread (``HedgePortfolio.cost``).
- ``+ sum q_i hedge_pv_i``: by default (``unwind_at_call=False``) each
  vanilla is held to its own expiry (at most the note maturity) and
  cash-settled, ``book_payoffs``' discounted payoff computed on the full path
  whether or not the note was called. No vanilla is marked to market in
  between.
- ``u (...)``: ``underlying_qty`` shares bought at ``S0`` and sold when the
  note dies (autocall date or maturity), dividends at yield ``q`` reinvested in
  the share, hence ``exp(q t_stop)``. Its expectation is zero under any
  risk-neutral replay model.

``unhedged_pnl = note_price - note_pv``. Replaying in the build model with an
empty hedge gives a mean P&L of zero up to Monte-Carlo noise. A vanilla bought
at its market quote and replayed in another model shifts the mean by the
mispricing between the quote and that model: reported, not corrected.

Unwind at the call (``unwind_at_call=True``)
--------------------------------------------
Held to expiry, the vanillas outlive a called note and leave the desk with a
naked position. With the flag, on each path called strictly before maturity
(``stop_step = j < n``), every vanilla still alive (expiry step ``k_i > j``)
is sold at the call, at its value in the replay model at the path's state,
discounted to 0. With ``t_j = j dt`` and ``tau_i = (k_i - j) dt`` (grid
times, the kernel pays on the grid)::

    hedge_pv_i  ->  exp(-r t_j) V_i(s_stop, var_stop, tau_i)

``V_i`` is ``backend.hedging.vanilla_state.vanilla_values`` (Black-Scholes,
Merton series or COS, per model), one call per instrument over the alive
paths, grouped there by exact ``tau``, hence by call date. Vanillas expired
at or before the call keep their payoff, uncalled paths are unchanged. Per
path the gain of the unwind is ``unwind = sum q_i (exp(-r t_j) V_i -
hedge_pv_i)`` over the alive vanillas, and ``pnl_unwound = pnl_held +
unwind``. By the tower property ``E[hedge_pv_i | F_{t_j}] = exp(-r t_j) V_i``
in the replay model, so ``E[unwind] = 0``: both books have the same mean
(up to Monte-Carlo noise and the bias of the scheme against the pricer),
while the unwound one drops the vanillas' noise after the call.

NGARCH-Q has no characteristic function. ``V_i`` is then estimated by
``conditional_value_regression``: on each call date, the realised discounted
payoffs of the alive vanillas (``sum q_i hedge_pv_i``, one regression for the
whole book) are regressed on the states ``(s_stop, var_stop)`` of the paths
called at that date. This is an approximation: the fit is in sample (it sees
the payoffs it estimates, so its mean gain is zero by construction) and biased
where the value is not polynomial. A call date with fewer than
``_REGRESSION_MIN_PATHS`` paths keeps its payoffs. The message says so.

VaR and CVaR are **positive losses**: ``var[a] = -`` the ``(1 - a)``
quantile of the P&L, ``cvar[a] = -`` the mean of the P&L strictly beyond it
(``backend.portfolio.compute_risk_metrics_core``), so ``cvar >= var``.

Stress (``stress``)
-------------------
Instantaneous repricing at t = 0 in the **build** model, the note's fixing
staying at the original spot. ``Δ = after - before`` with the same pricer on
both sides, ``net = - Δnote + Δhedge`` (the desk is short the note). Shocks:

- ``"vol_parallel"`` in vol points. GBM: ``sigma + x/100`` for the note, every
  vanilla's quoted IV ``+ x/100``. Heston: ``sqrt(v0)`` and ``sqrt(theta)``
  both move by ``x/100``. The ATM implied vol is close to the root of the
  average expected variance, which lies between ``v0`` and ``theta``, so it
  moves by about ``x/100`` at every maturity (checked by COS in the tests).
  The four other models go through ``_repricing.vol_shifted`` (details
  there): Merton moves its diffusion vol ``sigma``, jumps unchanged. Bates
  moves ``sqrt(v0)`` and ``sqrt(theta)`` as Heston, jumps unchanged.
  Heston-Nandi and NGARCH-Q move the annualised vol of the start variance
  ``h0`` and of the long-run variance by ``x/100`` (``omega`` rescaled at
  fixed persistence), so their ATM vol moves by about ``x/100`` (NGARCH-Q:
  about 60 % to 70 % of it on the default market).
- ``"skew_steepen"`` in vol points per unit of log-moneyness ``s``: the IVs
  rotate around the ATM, ``Δσ(K) = s/100 · ln(K/S0)``, so a negative ``s``
  steepens a negative skew. GBM has one flat vol: the note does not move, only
  the quoted vanillas do. Heston: ``rho`` moves so that the COS implied-vol
  slope between ``STRESS_SKEW_STRIKES`` at the note maturity moves by
  ``s/100`` (one Newton step on a central difference in ``rho``, ``rho`` kept
  inside ``±STRESS_RHO_MAX``). The four other models have no parameter that
  rotates the smile alone (their skew mixes jumps, or the GARCH leverage
  with the vol of vol): the shock raises a ``ValueError`` in French there.
- ``"spot_jump"`` in %: ``S0 → S0 (1 + x/100)``. The underlying leg moves by
  ``u S0 x/100``.

Vanillas: closed form under GBM (Black-Scholes at each instrument's own
quoted IV, recovered from its mid price, shocked as above), COS under Heston
(``SYNTH_COS_N`` terms, calibrated parameters), in the model for the four
others (``_repricing.vanilla_prices``: Merton's series, COS, Monte-Carlo on
fixed normals under NGARCH-Q). The note: Monte-Carlo with common random
numbers, the same explicit normals before and after
(``MODEL_NORMALS_PER_STEP`` a step, drawn in chunks of at most
``PRICING_CHUNK_BYTES``), the same as ``backend.hedging.stress_grid``. A spot
jump starts the path from ``S0 (1 + j)`` against a fixing at ``S0``. Under
GBM and Heston it shifts the first asset normal by ``ln(1 + j) / (σ
sqrt(dt))`` (Heston: ``sqrt(v0 dt)``, and the variance normal by ``- rho c /
sqrt(1 - rho^2)``, which leaves the variance path unchanged), as the stress
grid does on these two models (its axes must reproduce this stress). The
four others pass the jumped spot and the kernel's ``fixing`` on unchanged
normals: shifting a normal would also move the next GARCH variance, and the
fixing needs no per-model map. ``note_delta`` uses the same devices. Vanilla repricing and the
shock maps live in ``backend.hedging._repricing`` (re-exported here).

Author: Thomas Vaudescal
Created: 2026
"""

from __future__ import annotations

import dataclasses
import math
import time
from collections.abc import Mapping, Sequence

import numpy as np
import pandas as pd

from backend.accel import NotePaths, book_payoffs, price_note, price_note_spot_ladder
from backend.accel.note_spec import NoteSpec, note_spec_from_product
from backend.core.interfaces import Model
from backend.core.structured_product import StructuredProduct
from backend.hedging._repricing import (
    VOL_FLOOR,
    heston_skew_shift,
    heston_vol_shift,
    vanilla_deltas,
    vanilla_prices,
    vol_shifted,
)
from backend.hedging.optimizer import HedgeInstrument, HedgePortfolio, instrument_steps
from backend.hedging.vanilla_state import conditional_value_regression, vanilla_values
from backend.market.synthetic import SyntheticMarket
from backend.models.bates import BatesModel
from backend.models.gbm import GBMModel
from backend.models.heston import HestonModel
from backend.models.heston_nandi import HestonNandiGARCHModel
from backend.models.merton import MertonModel
from backend.models.ngarch_q import NGARCHRiskNeutralModel
from backend.portfolio import compute_risk_metrics_core
from backend.rust_accel import f64 as _f64
from backend.rust_accel import kernels as _rust_kernels
from backend.utils.constants.replication import (
    BACKTEST_N_PATHS,
    BACKTEST_QUANTILES,
    BACKTEST_SEED,
    BACKTEST_VAR_LEVELS,
    DECREMENT_PERCENT,
    DECREMENT_POINTS,
    MODEL_NORMALS_PER_STEP,
    NOTE_KIND_CAPITAL_PROTECTED,
    NOTE_KIND_REVERSE_CONVERTIBLE,
    PRICING_CHUNK_BYTES,
    PRICING_STEPS_PER_YEAR,
    REPRICE_COS_N,
    STRESS_N_PATHS,
    STRESS_SEED,
)
from backend.utils.logging import get_logger

logger = get_logger(__name__)

__all__ = [
    "SHIFTED_FAMILIES",
    "SHOCK_NAMES",
    "VOL_FLOOR",
    "BacktestResult",
    "book_payoffs_with_market_spot",
    "grid_steps",
    "heston_skew_shift",
    "heston_vol_shift",
    "kernel_model",
    "note_delta",
    "note_values",
    "run_backtest",
    "shift_first_step",
    "stress",
    "vanilla_deltas",
    "vanilla_prices",
    "vol_shifted",
]

SHOCK_NAMES: tuple[str, ...] = ("vol_parallel", "skew_steepen", "spot_jump")
# Kernel families whose spot jump shifts the first normals (module docstring).
SHIFTED_FAMILIES: frozenset[str] = frozenset({"gbm", "heston"})
_SHIFTED_FAMILIES: frozenset[str] = SHIFTED_FAMILIES
_MATURITY_TOL = 1e-12
# Antithetic CRN delta of discontinuous autocall/barrier notes: 100 000 paths
# with a 1 % central bump cuts jump/barrier MC noise by ~4-5x while keeping
# curvature bias below 5e-4 on smooth vanilla payoffs.
_NOTE_DELTA_N_PATHS = 100_000
_NOTE_DELTA_BUMP_REL = 0.01
# NGARCH-Q unwind: a call date needs this many paths for its regression (ten per
# coefficient of the default cubic basis in (ln S, var)), else it keeps its payoffs.
_REGRESSION_MIN_PATHS = 100
_REGRESSION_NOTE = (
    " Débouclage au rappel estimé par régression sur les trajectoires "
    "(approximation, NGARCH-Q n’a pas de fonction caractéristique)."
)
_MODEL_LABELS: dict[type, str] = {
    MertonModel: "Merton",
    BatesModel: "Bates",
    HestonNandiGARCHModel: "Heston-Nandi",
    NGARCHRiskNeutralModel: "NGARCH-Q",
}
_SKEW_REFUSED = (
    "La pentification du skew n’est définie que sous GBM et Heston : le modèle "
    "{model} n’a pas de paramètre qui fasse tourner le smile seul. Choisissez "
    "GBM ou Heston, ou retirez ce choc."
)


@dataclasses.dataclass(frozen=True, eq=False)
class BacktestResult:
    """Distribution of the desk's discounted P&L (module docstring).

    Attributes
    ----------
    pnl : np.ndarray
        Hedged book P&L per path, discounted to t = 0.
    mean, std : float
        Mean and standard deviation of ``pnl``.
    quantiles : dict[float, float]
        ``BACKTEST_QUANTILES`` (1 %, 5 %, 50 %, 95 %, 99 %) of ``pnl``.
    var, cvar : dict[float, float]
        VaR and CVaR at 95 % and 99 %, positive numbers are losses.
    unhedged_pnl : np.ndarray
        ``note_price - note_pv`` per path, same paths.
    message : str
        Short French note for display (provenance of the hedge, if any).
    called : np.ndarray
        bool per path, True when the note was autocalled strictly before its
        maturity: the vanillas still alive then outlive the note.
    terms : dict[str, float]
        Mean of each term of the P&L algebra, summing to ``mean``:
        ``"premium"`` (``note_price - note_pv``), ``"half_spread"``
        (``- cost``), ``"vanilla_gap"`` (``mean(sum q_i hedge_pv_i) - sum q_i
        price_i``, the replay model's value of the vanillas against their mid
        quotes), ``"unwind"`` (mean gain of the unwind at the call against the
        held payoffs, 0 when the vanillas are held) and ``"underlying"`` (the
        underlying leg, zero in expectation).
    unhedged_var, unhedged_cvar : dict[float, float]
        VaR and CVaR of ``unhedged_pnl``, same estimator as ``var``/``cvar``.
    unwind : np.ndarray
        Gain of the unwind at the call per path, discounted to t = 0 (module
        docstring), zeros when the vanillas are held. ``pnl - unwind`` is the
        held book on the same paths.
    final_level_pct : np.ndarray
        Underlying index level at the path's stop step, in % of ``market.spot``.
    outcome : np.ndarray
        Classification per path: ``"called"`` (early autocall before maturity),
        ``"touched_par"`` (barrier breached before maturity, then redeemed at
        par), ``"loss"`` (capital redemption below par at maturity), or
        ``"intact"``.
    notional : float
        Notional of the replayed note, used to normalise display values in %
        of nominal.
    """

    pnl: np.ndarray
    mean: float
    std: float
    quantiles: dict[float, float]
    var: dict[float, float]
    cvar: dict[float, float]
    unhedged_pnl: np.ndarray
    message: str = ""
    called: np.ndarray = dataclasses.field(
        default_factory=lambda: np.zeros(0, dtype=bool)
    )
    terms: dict[str, float] = dataclasses.field(default_factory=dict)
    unhedged_var: dict[float, float] = dataclasses.field(default_factory=dict)
    unhedged_cvar: dict[float, float] = dataclasses.field(default_factory=dict)
    unwind: np.ndarray = dataclasses.field(default_factory=lambda: np.zeros(0))
    final_level_pct: np.ndarray = dataclasses.field(
        default_factory=lambda: np.zeros(0, dtype=float)
    )
    outcome: np.ndarray = dataclasses.field(
        default_factory=lambda: np.array([], dtype=object)
    )
    notional: float = 100.0


# --- shared helpers -----------------------------------------------------------------


def kernel_model(model: Model) -> tuple[str, np.ndarray]:
    """``(name, params)`` tuple of ``backend.accel`` for a model of the app.

    Parameter order, the kernels' contract: ``gbm [sigma]``, ``heston [v0,
    kappa, theta, alpha, rho]``, ``merton [sigma, lam, mu_j, sigma_j]``,
    ``bates`` the Heston five then ``[lam, mu_j, sigma_j]`` (``mu_j`` is the
    models' ``alpha_j``, mean log-jump), ``heston_nandi`` and ``ngarch_q``
    ``[omega, alpha, beta, gamma, h0]``, per trading day. The GARCH kernels step
    on the daily pricing grid, so a GARCH model must use that many steps a year.
    """
    if isinstance(model, GBMModel):
        return "gbm", np.array([model.sigma], dtype=np.float64)
    if isinstance(model, BatesModel):
        return "bates", np.array(
            [
                model.v0,
                model.kappa,
                model.theta,
                model.alpha,
                model.rho,
                model.lam,
                model.alpha_j,
                model.sigma_j,
            ],
            dtype=np.float64,
        )
    if isinstance(model, HestonModel):
        return "heston", np.array(
            [model.v0, model.kappa, model.theta, model.alpha, model.rho],
            dtype=np.float64,
        )
    if isinstance(model, MertonModel):
        return "merton", np.array(
            [model.sigma, model.lam, model.alpha_j, model.sigma_j], dtype=np.float64
        )
    if isinstance(model, HestonNandiGARCHModel | NGARCHRiskNeutralModel):
        if model.steps_per_year != PRICING_STEPS_PER_YEAR:
            raise ValueError(
                f"GARCH kernels step daily: steps_per_year must be "
                f"{PRICING_STEPS_PER_YEAR}, got {model.steps_per_year}"
            )
        name = (
            "heston_nandi" if isinstance(model, HestonNandiGARCHModel) else "ngarch_q"
        )
        return name, np.array(
            [model.omega, model.alpha, model.beta, model.gamma, model.h0],
            dtype=np.float64,
        )
    raise TypeError(f"Unsupported model: {type(model).__name__}")


def grid_steps(T: float) -> int:
    """Simulation steps of a note of maturity ``T`` (pricing grid, 252 per year)."""
    return max(1, round(PRICING_STEPS_PER_YEAR * T))


def _check_instruments(instruments: Sequence[HedgeInstrument], T: float) -> None:
    late = [i for i in instruments if i.maturity > T + _MATURITY_TOL]
    if late:
        raise ValueError(
            f"{len(late)} hedge instrument(s) expire after the note maturity {T:g}"
        )


# ``compute_risk_metrics_core`` returns ``(mean, std, var_95, var_99, cvar_95, cvar_99,
# ...)``: it only knows these two levels, at these tuple positions.
_CORE_VAR_LEVELS: tuple[float, ...] = (0.95, 0.99)
_CORE_VAR_AT, _CORE_CVAR_AT = 2, 4


def _risk_stats(
    pnl: np.ndarray,
) -> tuple[dict[float, float], dict[float, float], dict[float, float]]:
    unknown = [lvl for lvl in BACKTEST_VAR_LEVELS if lvl not in _CORE_VAR_LEVELS]
    if unknown:
        raise ValueError(
            f"BACKTEST_VAR_LEVELS asks for {unknown}, but compute_risk_metrics_core "
            f"only computes {list(_CORE_VAR_LEVELS)}"
        )
    if pnl.size == 0:
        return (
            {float(a): math.nan for a in BACKTEST_QUANTILES},
            {float(lvl): math.nan for lvl in BACKTEST_VAR_LEVELS},
            {float(lvl): math.nan for lvl in BACKTEST_VAR_LEVELS},
        )
    qs = np.quantile(pnl, BACKTEST_QUANTILES)
    quantiles = {float(a): float(v) for a, v in zip(BACKTEST_QUANTILES, qs)}
    core = compute_risk_metrics_core(np.ascontiguousarray(pnl, dtype=np.float64))
    at = {lvl: _CORE_VAR_LEVELS.index(lvl) for lvl in BACKTEST_VAR_LEVELS}
    var = {lvl: -float(core[_CORE_VAR_AT + i]) for lvl, i in at.items()}
    cvar = {lvl: -float(core[_CORE_CVAR_AT + i]) for lvl, i in at.items()}
    return quantiles, var, cvar


# --- backtest -----------------------------------------------------------------------


def _unwind_gain(
    paths: NotePaths,
    pay: np.ndarray,
    hedge: HedgePortfolio,
    steps: np.ndarray,
    replay_model: Model,
    market: SyntheticMarket,
    dt: float,
) -> np.ndarray:
    """Per-path gain of selling the alive vanillas at the call (module docstring).

    ``steps`` are the vanillas' expiry steps on the note grid. A path whose
    stop step is past every expiry (uncalled, or called late) has nothing alive.
    """
    q = np.asarray(hedge.quantities, dtype=np.float64)
    gain = np.zeros(pay.shape[0])
    stop = paths.stop_step
    if isinstance(replay_model, NGARCHRiskNeutralModel):
        states = np.column_stack([paths.s_stop, paths.var_stop])
        for j in np.unique(stop):
            live = (steps > j) & (q != 0.0)
            rows = np.flatnonzero(stop == j)
            if rows.size < _REGRESSION_MIN_PATHS or not live.any():
                continue
            held = pay[np.ix_(rows, np.flatnonzero(live))] @ q[live]
            fit = conditional_value_regression(states[rows], held)
            gain[rows] = fit.price - held
        return gain
    if isinstance(replay_model, HestonModel | BatesModel | HestonNandiGARCHModel):
        rs = _rust_kernels()
        if rs is not None:
            if not hedge.instruments:
                return gain
            if isinstance(replay_model, HestonModel):
                kind = 0
                params = _f64(
                    [
                        replay_model.v0,
                        replay_model.kappa,
                        replay_model.theta,
                        replay_model.alpha,
                        replay_model.rho,
                    ]
                )
                spy = 252
            elif isinstance(replay_model, BatesModel):
                kind = 1
                params = _f64(
                    [
                        replay_model.v0,
                        replay_model.kappa,
                        replay_model.theta,
                        replay_model.alpha,
                        replay_model.rho,
                        replay_model.lam,
                        replay_model.alpha_j,
                        replay_model.sigma_j,
                    ]
                )
                spy = 252
            else:
                kind = 2
                params = _f64(
                    [
                        replay_model.omega,
                        replay_model.alpha,
                        replay_model.beta,
                        replay_model.gamma,
                        replay_model.h0,
                    ]
                )
                spy = int(replay_model.steps_per_year)
            return np.asarray(
                rs.cos_vanilla_state_book(
                    kind,
                    params,
                    _f64(paths.s_stop),
                    np.maximum(_f64(paths.var_stop), 0.0),
                    np.asarray(stop, dtype=np.int64),
                    _f64([inst.strike for inst in hedge.instruments]),
                    np.asarray(steps, dtype=np.int64),
                    np.asarray(
                        [inst.is_call for inst in hedge.instruments], dtype=bool
                    ),
                    _f64(q),
                    _f64(pay),
                    float(dt),
                    float(market.rate),
                    float(market.dividend_yield),
                    REPRICE_COS_N,
                    spy,
                ),
                dtype=np.float64,
            )
    disc = np.exp(-market.rate * stop * dt)
    for i, inst in enumerate(hedge.instruments):
        alive = steps[i] > stop
        if q[i] == 0.0 or not alive.any():
            continue
        value = vanilla_values(
            replay_model,
            paths.s_stop[alive],
            paths.var_stop[alive],
            (steps[i] - stop[alive]) * dt,
            inst.strike,
            inst.is_call,
            market.rate,
            market.dividend_yield,
        )
        gain[alive] += q[i] * (disc[alive] * value.price - pay[alive, i])
    return gain


def book_payoffs_with_market_spot(
    spec: NoteSpec,
    model: Model | tuple[str, np.ndarray],
    market: SyntheticMarket,
    T: float,
    n: int,
    n_paths: int,
    seed: int,
    strikes: np.ndarray,
    steps: np.ndarray,
    is_call: np.ndarray,
) -> tuple[NotePaths, np.ndarray, np.ndarray]:
    """Run ``book_payoffs`` and reconstruct the tradeable market spot ``s_mkt_stop``.

    For ``DECREMENT_PERCENT`` the AR index differs from the market spot by a
    deterministic exponential factor. For ``DECREMENT_POINTS`` zero-strike call
    probes are appended at ``obs_steps ∪ {n}`` so ``s_mkt_stop`` is recovered in
    the same single Rust/Numba pass.
    """
    km = model if isinstance(model, tuple) else kernel_model(model)
    n_inst = int(strikes.size)
    if spec.decrement_mode == DECREMENT_POINTS:
        probe_steps = np.unique(np.append(spec.obs_steps, n)).astype(np.int64)
        call_strikes = np.concatenate([strikes, np.zeros(probe_steps.size)])
        call_steps = np.concatenate([steps, probe_steps])
        call_is_call = np.concatenate([is_call, np.ones(probe_steps.size, dtype=bool)])
    else:
        probe_steps = np.zeros(0, dtype=np.int64)
        call_strikes, call_steps, call_is_call = strikes, steps, is_call
    paths, raw_pay = book_payoffs(
        spec,
        km,
        market.spot,
        market.rate,
        market.dividend_yield,
        T,
        n,
        n_paths,
        seed,
        call_strikes,
        call_steps,
        call_is_call,
    )
    pay = raw_pay[:, :n_inst]
    t_stop = paths.stop_step * (T / n)
    if spec.decrement_mode == DECREMENT_PERCENT:
        s_mkt_stop = paths.s_stop * np.exp(
            (spec.decrement_rate - market.dividend_yield) * t_stop
        )
    elif spec.decrement_mode == DECREMENT_POINTS:
        probe_pay = raw_pay[:, n_inst:]
        col = np.searchsorted(probe_steps, paths.stop_step)
        s_mkt_stop = probe_pay[np.arange(n_paths), col] * np.exp(market.rate * t_stop)
    else:
        s_mkt_stop = paths.s_stop
    return paths, pay, np.asarray(s_mkt_stop, dtype=np.float64)


def run_backtest(
    product: StructuredProduct,
    market: SyntheticMarket,
    hedge: HedgePortfolio,
    replay_model: Model,
    note_price: float,
    n_paths: int = BACKTEST_N_PATHS,
    seed: int = BACKTEST_SEED,
    message: str = "",
    unwind_at_call: bool = False,
) -> BacktestResult:
    """Replay the short note plus ``hedge`` under ``replay_model``.

    Parameters
    ----------
    product : StructuredProduct
        The note sold (Phoenix, Reverse Convertible or CPN).
    market : SyntheticMarket
        Spot, rate and dividend yield.
    hedge : HedgePortfolio
        Static book, vanillas expiring at or before the note maturity.
    replay_model : Model
        Any of the six models of ``kernel_model``, the world the book is
        replayed in.
    note_price : float
        Premium received for the note (the build model's price).
    n_paths, seed : int
        Monte-Carlo size and seed of the replay.
    message : str
        Copied to ``BacktestResult.message`` (plus a note on the regression
        when NGARCH-Q unwinds).
    unwind_at_call : bool
        Sell the vanillas still alive when the note is called, at their value
        in ``replay_model`` (module docstring), instead of holding them.
    """
    T = float(product.maturity)
    insts = hedge.instruments
    _check_instruments(insts, T)
    n = grid_steps(T)
    spec = note_spec_from_product(product, n, market.rate)
    steps = np.maximum(instrument_steps(insts, T, n), 1)
    strikes = np.array([i.strike for i in insts], dtype=np.float64)
    is_call = np.array([i.is_call for i in insts], dtype=bool)
    start = time.perf_counter()
    paths, pay, s_mkt_stop = book_payoffs_with_market_spot(
        spec,
        replay_model,
        market,
        T,
        n,
        n_paths,
        seed,
        strikes,
        steps,
        is_call,
    )
    q = np.asarray(hedge.quantities, dtype=np.float64)
    dt = T / n
    t_stop = paths.stop_step * dt
    carry = np.exp(-(market.rate - market.dividend_yield) * t_stop)
    underlying = carry * s_mkt_stop - market.spot
    mid = float(q @ np.array([i.price for i in insts]))
    unhedged = note_price - paths.pv
    vanillas = pay @ q
    under_leg = hedge.underlying_qty * underlying
    called_mask = np.asarray(paths.stop_step < n, dtype=bool)
    unwind = np.zeros(n_paths)
    if unwind_at_call and insts:
        paths_mkt = (
            dataclasses.replace(paths, s_stop=s_mkt_stop)
            if spec.decrement_mode != 0
            else paths
        )
        unwind = _unwind_gain(paths_mkt, pay, hedge, steps, replay_model, market, dt)
        if isinstance(replay_model, NGARCHRiskNeutralModel) and bool(called_mask.any()):
            message += _REGRESSION_NOTE
    pnl = unhedged - mid - hedge.cost + vanillas + unwind + under_leg
    quantiles, var, cvar = _risk_stats(pnl)
    _, unhedged_var, unhedged_cvar = _risk_stats(unhedged)
    terms = {
        "premium": float(unhedged.mean()),
        "half_spread": -float(hedge.cost),
        "vanilla_gap": float(vanillas.mean()) - mid,
        "unwind": float(unwind.mean()),
        "underlying": float(under_leg.mean()),
    }
    logger.debug(
        "backtest %s%s, %d paths in %.3f s: mean %.4f std %.4f (unhedged %.4f)",
        type(replay_model).__name__,
        " (unwind at call)" if unwind_at_call else "",
        n_paths,
        time.perf_counter() - start,
        pnl.mean(),
        pnl.std(),
        unhedged.std(),
    )
    final_level_pct = (
        100.0 * np.asarray(paths.s_stop, dtype=np.float64) / float(market.spot)
    )
    capital_pv = np.asarray(paths.pv, dtype=np.float64) - np.asarray(
        paths.coupon_pv, dtype=np.float64
    )
    par_pv = float(spec.notional) * math.exp(-float(market.rate) * T)
    tol = 1e-6 * float(spec.notional)
    loss_mask = (~called_mask) & (capital_pv < par_pv - tol)
    touched_par_mask = np.zeros(n_paths, dtype=bool)
    if (
        spec.kind_id != NOTE_KIND_CAPITAL_PROTECTED
        and not spec.ki_at_maturity
        and spec.ki_barrier > 0.0
        and par_pv > 0.0
    ):
        cand_mask = (~called_mask) & (~loss_mask)
        if bool(cand_mask.any()):
            scale_f = 1000.0
            probe_spec = dataclasses.replace(
                spec,
                kind_id=NOTE_KIND_REVERSE_CONVERTIBLE,
                coupon_per_obs=0.0,
                autocall=math.inf,
                coupon_barrier=0.0,
                ki_barrier=spec.ki_barrier / scale_f,
                memory=False,
                decrement_rate=(
                    spec.decrement_rate / scale_f
                    if spec.decrement_mode == DECREMENT_POINTS
                    else spec.decrement_rate
                ),
            )
            probe = price_note(
                probe_spec,
                kernel_model(replay_model),
                market.spot,
                market.rate,
                market.dividend_yield,
                T,
                n,
                n_paths,
                seed,
                fixing=scale_f * market.spot,
            )
            touched_par_mask = cand_mask & (
                np.asarray(probe.pv, dtype=np.float64) < 0.99 * par_pv
            )
    outcome = np.where(
        called_mask,
        "called",
        np.where(
            loss_mask,
            "loss",
            np.where(touched_par_mask, "touched_par", "intact"),
        ),
    ).astype(object)
    return BacktestResult(
        pnl=pnl,
        mean=float(pnl.mean()),
        std=float(pnl.std()),
        quantiles=quantiles,
        var=var,
        cvar=cvar,
        unhedged_pnl=unhedged,
        message=message,
        called=called_mask,
        terms=terms,
        unhedged_var=unhedged_var,
        unhedged_cvar=unhedged_cvar,
        unwind=unwind,
        final_level_pct=final_level_pct,
        outcome=outcome,
        notional=float(spec.notional),
    )


# --- note values with common random numbers ------------------------------------------


def shift_first_step(
    z: np.ndarray, name: str, params: np.ndarray, jump: float, dt: float
) -> np.ndarray:
    """Normals whose first step adds ``ln(1 + jump)`` to the log-spot (docstring)."""
    if jump == 0.0:
        return z
    if jump <= -1.0 or not (dt > 0.0 and math.isfinite(dt)):
        raise ValueError(f"jump must be > -1 and dt > 0, got jump={jump}, dt={dt}")
    shift = math.log1p(jump)
    out = z.copy()
    if name == "gbm":
        sigma = float(params[0])
        if not (sigma > 0.0 and math.isfinite(sigma)):
            raise ValueError(f"GBM sigma must be positive, got {sigma}")
        out[:, 0] += shift / (sigma * math.sqrt(dt))
        return out
    v0, rho = float(params[0]), float(params[4])
    if not (v0 > 0.0 and math.isfinite(v0)) or abs(rho) >= 1.0:
        raise ValueError(
            f"Heston shift_first_step requires v0 > 0 and |rho| < 1, got v0={v0}, rho={rho}"
        )
    c = shift / math.sqrt(v0 * dt)
    out[:, 0] += c
    out[:, 1] -= rho * c / math.sqrt(1.0 - rho * rho)
    return out


_shift_first_step = shift_first_step


def note_values(
    product: StructuredProduct,
    market: SyntheticMarket,
    scenarios: Sequence[tuple[Model, float]],
    n_paths: int = STRESS_N_PATHS,
    seed: int = STRESS_SEED,
) -> np.ndarray:
    """Monte-Carlo note value per ``(model, spot_jump)`` scenario, same normals.

    Every scenario is priced on the same explicit normals (common random
    numbers, ``MODEL_NORMALS_PER_STEP`` a step), so differences between
    scenarios carry little noise. The models must share one family, any of the
    six. ``spot_jump`` is relative (``0.1`` = +10 %), starting every model
    uniformly from ``market.spot * (1 + spot_jump)`` against ``fixing =
    market.spot`` so instantaneous continuous knock-in barriers and non-linear
    spot moves are exact without 1-step Euler distortion.
    """
    if not scenarios:
        return np.zeros(0)
    kms = [kernel_model(m) for m, _ in scenarios]
    names = {name for name, _ in kms}
    if len(names) != 1:
        raise ValueError("scenarios must share one model family")
    T = float(product.maturity)
    n = grid_steps(T)
    spec: NoteSpec = note_spec_from_product(product, n, market.rate)
    width = n * MODEL_NORMALS_PER_STEP[kms[0][0]]
    rows = max(1, PRICING_CHUNK_BYTES // (8 * width))
    totals = np.zeros(len(scenarios))
    for start in range(0, n_paths, rows):
        m = min(rows, n_paths - start)
        z = np.random.default_rng([seed, start]).standard_normal((m, width))
        for k, ((name, params), (_, jump)) in enumerate(zip(kms, scenarios)):
            paths = price_note(
                spec,
                (name, params),
                market.spot * (1.0 + jump),
                market.rate,
                market.dividend_yield,
                T,
                n,
                m,
                seed,
                z=z,
                fixing=None if jump == 0.0 else market.spot,
            )
            totals[k] += paths.pv.sum()
    return totals / n_paths


def note_delta(
    product: StructuredProduct,
    market: SyntheticMarket,
    model: Model,
    n_paths: int = _NOTE_DELTA_N_PATHS,
    seed: int = STRESS_SEED,
    bump: float = _NOTE_DELTA_BUMP_REL,
) -> float:
    """dV/dS0 at fixed model parameters and fixing, antithetic CRN central diff."""
    T = float(product.maturity)
    n = grid_steps(T)
    spec = note_spec_from_product(product, n, market.rate)
    s0 = float(market.spot)
    h = float(bump) * s0
    n_even = max(2, int(n_paths) - int(n_paths) % 2)
    means, _ = price_note_spot_ladder(
        spec,
        kernel_model(model),
        np.array([s0 + h, s0 - h], dtype=np.float64),
        float(market.rate),
        float(market.dividend_yield),
        T,
        n,
        n_even,
        int(seed),
        antithetic=True,
        fixing=s0,
    )
    return float((means[0] - means[1]) / (2.0 * h))


# --- stress -------------------------------------------------------------------------


def _shocked(
    name: str,
    size: float,
    model: Model,
    market: SyntheticMarket,
    T: float,
) -> tuple[Model, float, dict[str, float]]:
    """Note model, spot jump and vanilla shock arguments of one shock."""
    x = size / 100.0
    if name == "spot_jump":
        return model, x, {"spot": market.spot * (1.0 + x)}
    if isinstance(model, HestonModel):
        if name == "vol_parallel":
            return heston_vol_shift(model, x), 0.0, {}
        return heston_skew_shift(model, market, T, x), 0.0, {}
    if not isinstance(model, GBMModel):
        if name == "vol_parallel":
            return vol_shifted(model, x), 0.0, {}
        label = _MODEL_LABELS.get(type(model), type(model).__name__)
        raise ValueError(_SKEW_REFUSED.format(model=label))
    if name == "vol_parallel":
        sigma = max(model.sigma + x, VOL_FLOOR)
        return dataclasses.replace(model, sigma=sigma), 0.0, {"vol_shift": x}
    return model, 0.0, {"skew": x}  # a flat vol does not see the skew


def stress(
    product: StructuredProduct,
    market: SyntheticMarket,
    hedge: HedgePortfolio,
    build_model: Model,
    shocks: Mapping[str, float],
    n_paths: int = STRESS_N_PATHS,
    seed: int = STRESS_SEED,
) -> pd.DataFrame:
    """Instantaneous repricing of the book after each shock (module docstring).

    Parameters
    ----------
    shocks : Mapping[str, float]
        ``SHOCK_NAMES`` keys: ``vol_parallel`` (vol points), ``skew_steepen``
        (vol points per unit of ``ln(K/S0)``), ``spot_jump`` (%).

    Returns
    -------
    pd.DataFrame
        One row per shock, columns ``shock``, ``note_value_change``,
        ``hedge_value_change``, ``net`` (``- Δnote + Δhedge``, the desk's P&L).
    """
    unknown = set(shocks) - set(SHOCK_NAMES)
    if unknown:
        raise ValueError(
            f"Unknown shock(s) {sorted(unknown)}, expected {list(SHOCK_NAMES)}"
        )
    T = float(product.maturity)
    insts = hedge.instruments
    _check_instruments(insts, T)
    q = np.asarray(hedge.quantities, dtype=np.float64)
    names = list(shocks)
    plans = [_shocked(nm, float(shocks[nm]), build_model, market, T) for nm in names]
    values = note_values(
        product,
        market,
        [(build_model, 0.0)] + [(m, j) for m, j, _ in plans],
        n_paths,
        seed,
    )
    base_vanillas = vanilla_prices(insts, market, build_model)
    rows = []
    for k, (nm, (model_k, jump, kw)) in enumerate(zip(names, plans)):
        vanillas = vanilla_prices(insts, market, model_k, **kw)
        d_hedge = float(q @ (vanillas - base_vanillas))
        d_hedge += hedge.underlying_qty * market.spot * jump
        d_note = float(values[k + 1] - values[0])
        rows.append(
            {
                "shock": nm,
                "note_value_change": d_note,
                "hedge_value_change": d_hedge,
                "net": -d_note + d_hedge,
            }
        )
    return pd.DataFrame(
        rows, columns=["shock", "note_value_change", "hedge_value_change", "net"]
    )

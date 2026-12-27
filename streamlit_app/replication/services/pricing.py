"""
Pricing service of the replication app
======================================

Pure service (no Streamlit): calibrates the six models of ``services.models``
(GBM, Heston, Merton, Bates, Heston-Nandi, NGARCH-Q) on the synthetic market,
prices a ``TermSheet`` by Monte-Carlo through the accelerated engine
(``backend.accel``, Rust or Numba), splits the price into bricks, solves the
fair coupon and produces the convergence and closed-form validation tables.
Sampling and estimators live in ``_pricing_mc``.

Simulation grid: ``n_steps = round(252 T)`` (``PRICING_STEPS_PER_YEAR``), so
every observation frequency falls on the grid. The two GARCH models step one
trading day at a time: their kernels need ``T / n_steps = 1/252`` exactly, which
every valid term sheet meets (its maturity is a whole number of months, 21
days each). ``_simulation`` checks it and raises a French error otherwise.

Variance reduction under the six models
---------------------------------------
The three switches stay valid in every kernel, nothing is rejected:

- ``control_variate``: the control ``S_tau exp(-(r - q) tau)`` needs a
  discrete-time martingale. Each step of every kernel has conditional mean one:
  the log-Euler step of GBM and Heston (and Bates' diffusion), the compensated
  jumps of Merton and Bates (``E[exp(J)] = 1 + k`` against the drift
  ``- lam k``, the jump count capped at ``MERTON_MAX_JUMPS_PER_STEP``, a mass
  below 1e-300 at ``lam dt`` of the calibrated models), and the GARCH step
  ``- h/2 + sqrt(h) z`` with ``h`` known at the start of the step (Heston-Nandi
  keeps ``h >= 0`` since ``omega``, ``alpha``, ``beta`` are non-negative,
  NGARCH-Q floors it before use). Optional stopping then gives ``E[X] = S0``.
- ``antithetic``: the kernels negate every normal of a pair, jump count and
  size included. The count inverts the Poisson law at ``Phi(z)``, so the mirror
  uses ``1 - u``, still uniform: the pair mean stays unbiased.
- ``sobol``: Owen-scrambled points stay uniform in every coordinate, the
  replicates give an honest standard error whatever the payoff. The jump count
  is a step function of its coordinate, so the gain over plain Monte-Carlo is
  smaller under Merton and Bates. The only limit is the dimension,
  ``n_steps * MODEL_NORMALS_PER_STEP`` at most 21 201 (Bates: 4 normals a step,
  a 5-year note needs 5 040), with a French error from ``_pricing_mc`` beyond.

Bricks
------
The bricks follow the note's ``components`` and are computed on the same
simulated paths as the price (common normals):

- ``Zéro-coupon``: the bond that repays the notional at maturity,
  ``N exp(-r T)`` (``protection * N exp(-r T)`` for the capital protected note,
  its ``BondFloor``). Deterministic.
- ``Coupons``: the ``ConditionalCoupon`` or ``FixedCoupon`` leg. The engine
  returns the discounted coupons of each path (``NotePaths.coupon_pv``) in the
  same pass as the note. Call and knock-in events do not depend on the coupon,
  so the note minus that leg is the note without its coupons, path by path.
- ``Options``: everything else, the note without coupons minus the zero-coupon.
  For the Phoenix and the Reverse Convertible it is the short down-and-in put
  (``KnockInPut``) plus, for the Phoenix, the value of early redemption
  (``AutocallTrigger``). For the capital protected note it is the capped call
  (``UpsideParticipation``).
- ``Marge émetteur``: **not priced**. It is ``notional - price``, the gap
  between the issue price at par and the model value. The four bricks
  therefore add up to the notional, the three priced ones add up to the price.

``StructuredProductMCEngine`` is not used for the split: its Phoenix fast path
reports zero bond and option legs, and its Reverse Convertible puts the
knocked-in put inside the bond leg.

Issuer view
-----------
``issuer_view`` adds the issuer's funding. The note is the issuer's debt, so its
estimated value discounts every cash flow at the funding rate ``r + spread``,
while the paths keep the risk-neutral drift ``r``. Only the discount factors
change: a second ``NoteSpec`` built at ``r + spread`` runs on the normals of
``price``. The engine pays the redemption of a note alive at maturity with
``exp(-r T)`` from the drift rate, not with ``obs_df``, so that cash flow is
moved onto the funding rate path by path. The cascade then reads: cost of
replication (risk-free value) minus the funding advantage gives the estimated
value, plus the issuer margin gives the issue price.

Author: Thomas Vaudescal
Created: 2026
"""

from __future__ import annotations

import dataclasses
import math
import threading
import time
from collections.abc import Iterator, Mapping

import numpy as np
import pandas as pd

from backend.accel import ENGINE, book_payoffs, price_note, price_note_issuer
from backend.accel.note_spec import NoteSpec, note_spec_from_product
from backend.core.interfaces import Model
from backend.engines.exotic.discrete_barrier import discrete_barrier_price
from backend.hedging.backtest import kernel_model
from backend.market.synthetic import SyntheticMarket
from backend.utils.constants.replication import (
    FAIR_COUPON_MAX_RATE,
    GARCH_KERNEL_DT_ATOL,
    GARCH_KERNEL_STEPS_PER_YEAR,
    ISSUER_FUNDING_SPREAD_DEFAULT,
    NOTE_KIND_CAPITAL_PROTECTED,
    PRICING_SEED,
    PRICING_SOBOL_MAX_PATHS,
    PRICING_STEPS_PER_YEAR,
    PRICING_Z_95,
)
from backend.utils.logging import get_logger
from backend.utils.math import bs_price
from streamlit_app.replication.services._pricing_mc import (
    VARIANCE_REDUCTIONS,
    Samples,
    Simulation,
    check_variance_reduction,
    estimate,
    simulate,
)
from streamlit_app.replication.services.models import (
    ALL_MODEL_NAMES,
    DEFAULT_MODEL_PAIR,
    calibrated_model,
)
from streamlit_app.replication.services.termsheet import TermSheet

logger = get_logger(__name__)

__all__ = [
    "BRICK_NAMES",
    "DISPLAY_MODEL_NAMES",
    "MODEL_NAMES",
    "VARIANCE_REDUCTIONS",
    "IssuerView",
    "PriceResult",
    "calibrate_models",
    "closed_form_checks",
    "convergence_curve",
    "fair_coupon",
    "fair_coupon_from_price",
    "fair_coupon_from_view",
    "issuer_view",
    "paired_std_error",
    "price",
]

MODEL_NAMES: tuple[str, ...] = ALL_MODEL_NAMES
# What the tabs show until each tab has its model selector: the default pair.
DISPLAY_MODEL_NAMES: tuple[str, ...] = tuple(DEFAULT_MODEL_PAIR)
BRICK_NAMES: tuple[str, ...] = ("Zéro-coupon", "Coupons", "Options", "Marge émetteur")
# Default paths of ``price``, ``fair_coupon`` and ``closed_form_checks`` (the
# backtest premium comes from it). The Pricer tab displays ``PRICER_DEFAULT_PATHS``
# and keeps its own ``DEFAULT_N_PATHS``: two different numbers, two names.
SERVICE_DEFAULT_PATHS = 100_000
DEFAULT_SIZES: tuple[int, ...] = (1_000, 4_000, 16_000, 64_000, 256_000)


@dataclasses.dataclass(frozen=True)
class PriceResult:
    """Monte-Carlo price of a note under one model.

    Attributes
    ----------
    model : str
        One of ``MODEL_NAMES``.
    price : float
        Note value, same units as the notional.
    std_error : float
        Monte-Carlo standard error of ``price``.
    bricks : dict[str, float]
        ``BRICK_NAMES`` in order (see the module docstring). The first three add
        up to ``price``, all four to the notional.
    autocall_prob_by_date : np.ndarray
        Probability of an autocall at each observation date (zeros for notes
        without autocall).
    elapsed_s : float
        Wall time of the simulation and estimation (calibration excluded).
    engine : str
        Active engine, ``backend.accel.ENGINE``.
    n_paths : int
        Paths actually simulated (Sobol' floors to a power of two, antithetic
        to an even count).
    sampling_s : float
        Part of ``elapsed_s`` spent drawing explicit normals (Sobol' only).
    engine_s : float
        Part of ``elapsed_s`` spent inside the engine.
    option_bricks : dict[str, float]
        Disaggregated option components adding up to ``bricks["Options"]``:
        ``{"Rappel anticipé", "Put KI vendu"}`` for a Phoenix,
        ``{"Put KI vendu"}`` for a Reverse Convertible,
        ``{"Call acheté", "Call plafond vendu"}`` (or ``{"Call acheté"}``
        without cap) for a Capital Protected Note.
    """

    model: str
    price: float
    std_error: float
    bricks: dict[str, float]
    autocall_prob_by_date: np.ndarray
    elapsed_s: float
    engine: str
    n_paths: int
    sampling_s: float = 0.0
    engine_s: float = 0.0
    option_bricks: dict[str, float] = dataclasses.field(default_factory=dict)
    unit_residuals: np.ndarray | None = None
    crn_key: tuple[int, tuple[str, ...]] | None = None


@dataclasses.dataclass(frozen=True)
class IssuerView:
    """Issue price, estimated value and margin of a note at a funding spread.

    All amounts are in units of the notional (``% du nominal`` for the presets).

    Attributes
    ----------
    model : str
        One of ``MODEL_NAMES``.
    funding_spread : float
        Issuer funding spread over the risk-free rate (0.01 is 100 bp).
    issue_price : float
        The notional: the note is sold at par.
    risk_free_value : float
        Cost of replication, cash flows discounted at the risk-free rate. Equal
        to ``price(...).price`` on the same seed and size.
    estimated_value : float
        Cash flows discounted at the funding rate ``r + funding_spread``.
    funding_benefit : float
        ``risk_free_value - estimated_value``: what the issuer gains by
        borrowing through the note rather than at the risk-free rate.
    issuer_margin : float
        ``issue_price - estimated_value``.
    risk_free_std_error, estimated_std_error : float
        Monte-Carlo standard errors of the two values.
    coupon_free_value : float
        Estimated value of the note without its coupons.
    coupon_leg_per_rate : float
        Estimated value of the coupon leg per unit of annual coupon rate (zero
        for the capital protected note). The estimated value is
        ``coupon_free_value + c * coupon_leg_per_rate`` at coupon ``c``.
    n_paths : int
        Paths simulated.
    """

    model: str
    funding_spread: float
    issue_price: float
    risk_free_value: float
    estimated_value: float
    funding_benefit: float
    issuer_margin: float
    risk_free_std_error: float
    estimated_std_error: float
    coupon_free_value: float
    coupon_leg_per_rate: float
    n_paths: int


# --- models -------------------------------------------------------------------


class _CalibratedModels(Mapping[str, Model]):
    """``MODEL_NAMES`` -> model, each one calibrated on its first lookup only.

    Outside the default market the calibrations are fits (Heston-Nandi takes
    minutes), so asking for GBM must not fit the five others.
    """

    def __init__(self, market: SyntheticMarket, T: float) -> None:
        self._market = market
        self._T = T
        self._done: dict[str, Model] = {}
        self._lock = threading.Lock()

    def __getitem__(self, name: str) -> Model:
        with self._lock:
            if name not in self._done:
                if name not in MODEL_NAMES:
                    raise KeyError(name)
                self._done[name] = calibrated_model(name, self._market, T=self._T)
            return self._done[name]

    def __iter__(self) -> Iterator[str]:
        return iter(MODEL_NAMES)

    def __len__(self) -> int:
        return len(MODEL_NAMES)


def calibrate_models(market: SyntheticMarket, T: float) -> Mapping[str, Model]:
    """The six models of ``MODEL_NAMES`` calibrated on ``market``, built on lookup.

    Each value is ``services.models.calibrated_model(name, market, T=T)``: GBM
    at the ATM implied vol of maturity ``T``, the five others fitted on the
    whole surface, memoised per market and shipped for the default synthetic
    market (``SYNTH_<MODEL>_CALIBRATED``, ruling R32). The mapping is lazy: a
    model is calibrated the first time it is looked up.
    """
    return _CalibratedModels(market, T)


def _n_steps(T: float) -> int:
    return max(1, round(PRICING_STEPS_PER_YEAR * T))


def _check_garch_grid(model_name: str, kernel: str, T: float, n_steps: int) -> None:
    """French error when a GARCH model would not step exactly one trading day."""
    if kernel not in ("heston_nandi", "ngarch_q"):
        return
    if abs(T / n_steps - 1.0 / GARCH_KERNEL_STEPS_PER_YEAR) > GARCH_KERNEL_DT_ATOL:
        raise ValueError(
            f"Le modèle {model_name} avance d’un jour de bourse à la fois : la "
            f"maturité ({T:g} an) doit compter un nombre entier de jours, "
            f"{GARCH_KERNEL_STEPS_PER_YEAR} par an."
        )


def _simulation(ts: TermSheet, market: SyntheticMarket, model_name: str) -> Simulation:
    if model_name not in MODEL_NAMES:
        raise ValueError(
            f"Modèle inconnu « {model_name} » (valeurs admises : "
            f"{', '.join(MODEL_NAMES)})."
        )
    km = kernel_model(calibrated_model(model_name, market, T=ts.maturity))
    n_steps = _n_steps(ts.maturity)
    _check_garch_grid(model_name, km[0], ts.maturity, n_steps)
    return Simulation(
        model=km,
        s0=market.spot,
        r=market.rate,
        q=market.dividend_yield,
        T=ts.maturity,
        n_steps=n_steps,
    )


def _spec(ts: TermSheet, sim: Simulation) -> NoteSpec:
    return note_spec_from_product(ts.build_note(), sim.n_steps, sim.r)


def _zero_coupon(spec: NoteSpec, sim: Simulation) -> float:
    level = spec.protection if spec.kind_id == NOTE_KIND_CAPITAL_PROTECTED else 1.0
    return spec.notional * level * math.exp(-sim.r * sim.T)


def _option_bricks(
    ts: TermSheet,
    spec: NoteSpec,
    sim: Simulation,
    samples: Samples,
    pv_no_coupon: np.ndarray,
    zero_coupon: float,
    options: float,
) -> dict[str, float]:
    """Disaggregate ``bricks['Options']`` path by path into signed economic legs."""
    diff = pv_no_coupon - zero_coupon
    if ts.kind == "phoenix":
        early_called = samples.called & (samples.stop_step < sim.n_steps)
        early_call = estimate(np.where(early_called, diff, 0.0), samples)[0]
        ki_put = estimate(np.where(early_called, 0.0, diff), samples)[0]
        return {"Rappel anticipé": early_call, "Put KI vendu": ki_put}
    if ts.kind == "reverse_convertible":
        return {"Put KI vendu": options}
    if ts.cap is not None and samples.s_stop is not None:
        df_t = math.exp(-sim.r * sim.T)
        short_cap_paths = (
            -spec.notional
            * spec.participation
            * np.maximum(samples.s_stop / sim.s0 - ts.cap, 0.0)
            * df_t
        )
        long_call = estimate(diff - short_cap_paths, samples)[0]
        short_cap = estimate(short_cap_paths, samples)[0]
        return {"Call acheté": long_call, "Call plafond vendu": short_cap}
    return {"Call acheté": options}


def _unit_residuals(y: np.ndarray, samples: Samples) -> np.ndarray:
    """Centered sampling-unit means (float32) for paired CRN SE across models."""
    arr = np.asarray(y, dtype=np.float64)
    if samples.control is not None:
        x = samples.control
        xc = x - x.mean()
        var_x = float(xc @ xc)
        beta = float((arr - arr.mean()) @ xc) / var_x if var_x > 0.0 else 0.0
        arr = arr - beta * (x - samples.control_mean)
    units = arr.reshape(-1, samples.unit_size).mean(axis=1)
    return np.asarray(units - units.mean(), dtype=np.float32)


def paired_std_error(res_a: PriceResult, res_b: PriceResult) -> float:
    """Standard error of ``res_b.price - res_a.price``, using CRN pairing when valid.

    When both results share the same seed, variance-reduction switches and
    sampling-unit layout, computes the paired sample standard error of the
    per-unit differences so common-random-number correlation is accounted for.
    Otherwise falls back to independent quadrature ``hypot(se_a, se_b)``.
    """
    ra = getattr(res_a, "unit_residuals", None)
    rb = getattr(res_b, "unit_residuals", None)
    ka = getattr(res_a, "crn_key", None)
    kb = getattr(res_b, "crn_key", None)
    if (
        ra is not None
        and rb is not None
        and ka is not None
        and ka == kb
        and ra.shape == rb.shape
        and ra.size > 1
    ):
        diff = rb.astype(np.float64) - ra.astype(np.float64)
        return float(diff.std(ddof=1) / math.sqrt(diff.size))
    return math.hypot(res_a.std_error, res_b.std_error)


# --- pricing ------------------------------------------------------------------


def price(
    ts: TermSheet,
    market: SyntheticMarket,
    model_name: str,
    n_paths: int = SERVICE_DEFAULT_PATHS,
    variance_reduction: frozenset[str] = frozenset(),
    seed: int = PRICING_SEED,
) -> PriceResult:
    """Monte-Carlo price, bricks and autocall probabilities of a term sheet.

    Parameters
    ----------
    ts : TermSheet
        A valid term sheet (``ValueError`` otherwise).
    market : SyntheticMarket
        Spot, rate, dividend yield and the surface the models calibrate on.
    model_name : str
        One of ``MODEL_NAMES``.
    n_paths : int
        Requested number of paths.
    variance_reduction : frozenset[str]
        Subset of ``{"antithetic", "sobol", "control_variate"}``.
    seed : int
        Base seed. The same seed gives the same normals.
    """
    check_variance_reduction(variance_reduction)
    sim = _simulation(ts, market, model_name)
    spec = _spec(ts, sim)
    start = time.perf_counter()
    samples = simulate([spec], sim, n_paths, seed, variance_reduction)

    pv = samples.pv[0]
    pv_no_coupon = pv - samples.coupon_pv
    value, std_error = estimate(pv, samples)
    residuals = _unit_residuals(pv, samples)
    crn_key = (int(seed), tuple(sorted(variance_reduction)))
    zero_coupon = _zero_coupon(spec, sim)
    coupons = estimate(samples.coupon_pv, samples)[0] if spec.coupon_per_obs else 0.0
    options = estimate(pv_no_coupon, samples)[0] - zero_coupon
    opt_bricks = _option_bricks(
        ts, spec, sim, samples, pv_no_coupon, zero_coupon, options
    )
    if spec.obs_steps.size == 0:
        autocall_probs = np.zeros(0, dtype=np.float64)
    else:
        early_called = samples.called & (samples.stop_step < sim.n_steps)
        called_steps = samples.stop_step[early_called]
        if called_steps.size == 0:
            autocall_probs = np.zeros(spec.obs_steps.size, dtype=np.float64)
        else:
            idx = np.searchsorted(spec.obs_steps, called_steps)
            valid = (idx < spec.obs_steps.size) & (
                spec.obs_steps[np.minimum(idx, spec.obs_steps.size - 1)] == called_steps
            )
            autocall_probs = (
                np.bincount(idx[valid], minlength=spec.obs_steps.size).astype(
                    np.float64
                )
                / samples.n_paths
            )
    elapsed = time.perf_counter() - start

    bricks = dict(
        zip(
            BRICK_NAMES,
            (zero_coupon, coupons, options, ts.notional - value),
            strict=True,
        )
    )
    logger.debug(
        "%s %s: %.4f ± %.4f (%d paths, %s, %.3f s)",
        ts.kind,
        model_name,
        value,
        std_error,
        samples.n_paths,
        ENGINE,
        elapsed,
    )
    return PriceResult(
        model=model_name,
        price=value,
        std_error=std_error,
        bricks=bricks,
        autocall_prob_by_date=autocall_probs,
        elapsed_s=elapsed,
        engine=ENGINE,
        n_paths=samples.n_paths,
        sampling_s=samples.sampling_s,
        engine_s=samples.engine_s,
        option_bricks=opt_bricks,
        unit_residuals=residuals,
        crn_key=crn_key,
    )


def fair_coupon(
    ts: TermSheet,
    market: SyntheticMarket,
    model_name: str,
    target_price: float,
    n_paths: int = SERVICE_DEFAULT_PATHS,
    variance_reduction: frozenset[str] = frozenset(),
    seed: int = PRICING_SEED,
) -> float:
    """Annual coupon rate that prices the note at ``target_price``.

    Call and knock-in never depend on the coupon, so on fixed normals the note
    is affine in ``coupon_rate``: ``V(c) = V_0 + c / c_max * L`` with ``V_0`` the
    coupon-free note and ``L`` the coupon leg at ``c_max = FAIR_COUPON_MAX_RATE``
    (``NotePaths.coupon_pv``). ``price``'s estimator is linear in the per-path
    values, so one simulation at ``c_max`` gives both and the solution in
    closed form, on the same normals (same seed) as ``price``: ``price`` at the
    returned coupon equals the target to rounding.

    Raises
    ------
    ValueError
        For a note without coupon (capital protected), or when the target lies
        outside the prices reachable with a coupon in the bracket.
    """
    if ts.kind == "capital_protected":
        raise ValueError("La note à capital protégé ne verse pas de coupon à ajuster.")
    check_variance_reduction(variance_reduction)
    sim = _simulation(ts, market, model_name)
    spec = _spec(dataclasses.replace(ts, coupon_rate=FAIR_COUPON_MAX_RATE), sim)
    samples = simulate([spec], sim, n_paths, seed, variance_reduction)
    base = estimate(samples.pv[0] - samples.coupon_pv, samples)[0]
    leg = estimate(samples.coupon_pv, samples)[0]

    _check_reachable(target_price, base, base + leg)
    if base == target_price:
        return 0.0
    return float(FAIR_COUPON_MAX_RATE * (target_price - base) / leg)


def _check_reachable(target_price: float, low: float, high: float) -> None:
    """Raise the French error of ``fair_coupon`` when the target is out of reach.

    ``low`` and ``high`` are the note values at a zero coupon and at
    ``FAIR_COUPON_MAX_RATE``.
    """
    from streamlit_app.replication.components.format import fr_num, fr_pct

    if low > target_price:
        raise ValueError(
            f"Prix cible {fr_num(target_price, 4)} inatteignable\u202f: sans coupon, "
            f"la note vaut déjà {fr_num(low, 4)}."
        )
    if high < target_price:
        raise ValueError(
            f"Prix cible {fr_num(target_price, 4)} inatteignable avec un coupon annuel "
            f"inférieur à {fr_pct(FAIR_COUPON_MAX_RATE, 0)}."
        )


def fair_coupon_from_price(
    ts: TermSheet,
    result: PriceResult,
    target_price: float,
    market: SyntheticMarket,
    variance_reduction: frozenset[str] = frozenset(),
    seed: int = PRICING_SEED,
) -> float:
    """Fair coupon read off ``result``, the ``price`` of ``ts``, without a new run.

    The note is affine in the coupon rate on fixed normals (see
    ``fair_coupon``), and ``result`` holds both terms: the coupon-free note is
    ``price - coupons`` and the coupon leg at rate ``c`` is the ``Coupons``
    brick, so ``c* = c (target - base) / coupons``. Same answer as
    ``fair_coupon`` on the same paths, seed and variance reduction. A sheet with
    a zero coupon has no leg to scale: it falls back to ``fair_coupon`` with
    ``result``'s size, ``seed`` and ``variance_reduction`` (pass those ``price``
    used).
    """
    if ts.kind == "capital_protected":
        raise ValueError("La note à capital protégé ne verse pas de coupon à ajuster.")
    leg = result.bricks["Coupons"]
    if ts.coupon_rate <= 0.0 or leg == 0.0:
        return fair_coupon(
            ts,
            market,
            result.model,
            target_price,
            n_paths=result.n_paths,
            variance_reduction=variance_reduction,
            seed=seed,
        )
    base = result.price - leg
    per_rate = leg / ts.coupon_rate
    _check_reachable(target_price, base, base + FAIR_COUPON_MAX_RATE * per_rate)
    if base == target_price:
        return 0.0
    return float((target_price - base) / per_rate)


# --- issuer view ----------------------------------------------------------------


def issuer_view(
    ts: TermSheet,
    market: SyntheticMarket,
    model_name: str,
    funding_spread: float = ISSUER_FUNDING_SPREAD_DEFAULT,
    n_paths: int = SERVICE_DEFAULT_PATHS,
    seed: int = PRICING_SEED,
) -> IssuerView:
    """Cost of replication, estimated value and issuer margin of a term sheet.

    Two specs run on the normals of ``price`` (same seed, no variance
    reduction): the note at the risk-free rate, and the note at the funding
    rate ``r + funding_spread`` with its coupon set to ``FAIR_COUPON_MAX_RATE``.
    The value is affine in the coupon on fixed normals (see ``fair_coupon``),
    so the second run gives the estimated value at the sheet's coupon and the
    funded coupon leg per unit of rate that ``fair_coupon_from_view`` needs,
    even for a zero coupon.

    Raises
    ------
    ValueError
        For a negative or non-finite spread.
    """
    if not math.isfinite(funding_spread) or funding_spread < 0.0:
        raise ValueError(
            f"Spread de financement invalide ({funding_spread}) : il doit être positif "
            "ou nul."
        )
    if n_paths < 2:
        raise ValueError(f"n_paths must be >= 2, got {n_paths}")
    sim = _simulation(ts, market, model_name)
    coupon_note = ts.kind != "capital_protected"
    solved = (
        dataclasses.replace(ts, coupon_rate=FAIR_COUPON_MAX_RATE) if coupon_note else ts
    )
    spec_rf = _spec(ts, sim)
    funded = note_spec_from_product(
        solved.build_note(), sim.n_steps, sim.r + funding_spread
    )
    rf_paths, redemption, funded_cpn = price_note_issuer(
        spec_rf,
        sim.model,
        sim.s0,
        sim.r,
        sim.q,
        sim.T,
        sim.n_steps,
        n_paths,
        seed,
        funded.obs_df,
        funded.coupon_per_obs,
        funding_spread,
    )

    scale = ts.coupon_rate / FAIR_COUPON_MAX_RATE if coupon_note else 0.0
    est_paths = redemption + scale * funded_cpn
    sqrt_n = math.sqrt(n_paths)
    risk_free = float(rf_paths.pv.mean())
    risk_free_se = float(rf_paths.pv.std(ddof=1) / sqrt_n)
    estimated = float(est_paths.mean())
    estimated_se = float(est_paths.std(ddof=1) / sqrt_n)
    coupon_free = float(redemption.mean())
    leg = float(funded_cpn.mean()) if coupon_note else 0.0
    logger.debug(
        "%s %s issuer view: rf %.4f, estimated %.4f at %.0f bp",
        ts.kind,
        model_name,
        risk_free,
        estimated,
        1e4 * funding_spread,
    )
    return IssuerView(
        model=model_name,
        funding_spread=float(funding_spread),
        issue_price=float(ts.notional),
        risk_free_value=risk_free,
        estimated_value=estimated,
        funding_benefit=risk_free - estimated,
        issuer_margin=ts.notional - estimated,
        risk_free_std_error=risk_free_se,
        estimated_std_error=estimated_se,
        coupon_free_value=coupon_free,
        coupon_leg_per_rate=leg / FAIR_COUPON_MAX_RATE,
        n_paths=int(rf_paths.pv.shape[0]),
    )


def fair_coupon_from_view(
    ts: TermSheet, view: IssuerView, target_margin: float
) -> float:
    """Annual coupon whose estimated value leaves ``target_margin`` to the issuer.

    Solves ``coupon_free_value + c * coupon_leg_per_rate = N (1 - target_margin)``
    in closed form, on the paths of ``view`` (no new simulation).
    ``target_margin`` is a fraction of the notional (0.02 is 2 %).

    Raises
    ------
    ValueError
        For a note without coupon (capital protected), or when the target lies
        outside the values reachable with a coupon in the bracket.
    """
    if ts.kind == "capital_protected":
        raise ValueError("La note à capital protégé ne verse pas de coupon à ajuster.")
    target = view.issue_price * (1.0 - target_margin)
    base, per_rate = view.coupon_free_value, view.coupon_leg_per_rate
    _check_reachable(target, base, base + FAIR_COUPON_MAX_RATE * per_rate)
    if base == target:
        return 0.0
    return float((target - base) / per_rate)


def convergence_curve(
    ts: TermSheet,
    market: SyntheticMarket,
    model_name: str,
    sizes: tuple[int, ...] = DEFAULT_SIZES,
    variance_reduction: frozenset[str] = frozenset(),
    seed: int = PRICING_SEED,
) -> pd.DataFrame:
    """Price, standard error, 95 % interval and time against the number of paths.

    Columns ``n_paths`` (simulated), ``price``, ``std_error``, ``ci_low``,
    ``ci_high``, ``elapsed_s``. With Sobol', sizes above
    ``PRICING_SOBOL_MAX_PATHS`` are capped to it (duplicates dropped), since the
    explicit normals are drawn in Python.
    """
    if "sobol" in variance_reduction:
        sizes = tuple(dict.fromkeys(min(n, PRICING_SOBOL_MAX_PATHS) for n in sizes))
    rows = []
    for n in sizes:
        res = price(ts, market, model_name, n, variance_reduction, seed)
        half = PRICING_Z_95 * res.std_error
        rows.append(
            {
                "n_paths": res.n_paths,
                "price": res.price,
                "std_error": res.std_error,
                "ci_low": res.price - half,
                "ci_high": res.price + half,
                "elapsed_s": res.elapsed_s,
            }
        )
    return pd.DataFrame(rows)


# --- closed-form validation -----------------------------------------------------


def _z_score(diff: float, std_error: float, scale: float) -> float:
    """``diff / std_error``, with a deterministic sample (zero-coupon) read as exact."""
    tiny = 1e-12 * max(abs(scale), 1.0)
    if std_error > tiny:
        return diff / std_error
    return 0.0 if abs(diff) <= tiny else math.inf


def _rc_option_column(
    ts: TermSheet,
    spec: NoteSpec,
    sim: Simulation,
    n_paths: int,
    seed: int,
    sigma: float,
) -> tuple[str, np.ndarray, float]:
    """Per-path ``Options`` brick of a Reverse Convertible and its closed form."""
    s0 = sim.s0
    no_coupon = dataclasses.replace(spec, coupon_per_obs=0.0)
    pv = price_note(
        no_coupon, sim.model, s0, sim.r, sim.q, sim.T, sim.n_steps, n_paths, seed
    ).pv
    barrier = ts.ki_barrier * s0
    q_eff = spec.decrement_rate if spec.decrement_mode == 1 else sim.q
    if spec.ki_at_maturity:
        # European maturity barrier: exact Put(K=B) + (S0 - B) * DigitalPut(K=B).
        put_b = float(bs_price(s0, barrier, sim.T, sim.r, sigma, False, q_eff))
        vol_t = sigma * math.sqrt(sim.T)
        d2 = (
            math.log(s0 / barrier) + (sim.r - q_eff - 0.5 * sigma * sigma) * sim.T
        ) / vol_t
        n_minus_d2 = 0.5 * math.erfc(d2 / math.sqrt(2.0))
        dip = put_b + (s0 - barrier) * math.exp(-sim.r * sim.T) * n_minus_d2
        label = (
            f"Put européen + digital vendus, barrière {ts.ki_barrier:.0%} "
            "(composante Options)"
        )
    else:
        monitoring = sim.n_steps if spec.ki_every_step else len(spec.obs_steps)
        dip = float(
            discrete_barrier_price(
                s0,
                s0,
                barrier,
                sim.T,
                sim.r,
                q_eff,
                sigma,
                False,
                True,
                False,
                monitoring,
            )
        )
        label = f"Put down-and-in vendu, barrière {ts.ki_barrier:.0%} (composante Options)"
    return label, pv - _zero_coupon(spec, sim), -spec.notional / s0 * dip


def closed_form_checks(
    ts: TermSheet,
    market: SyntheticMarket,
    n_paths: int = SERVICE_DEFAULT_PATHS,
    seed: int = PRICING_SEED,
) -> pd.DataFrame:
    """Monte-Carlo against closed forms under GBM, on the note's grid and engine.

    Rows: the zero-coupon of the note, the discounted underlying (zero-strike
    call, worth ``S0 exp(-q T)``), the ATM call and put, the put struck at the
    knock-in barrier (Phoenix, Reverse Convertible) or the call struck at the cap
    (capital protected note). Vanillas expire at the note's maturity and use the
    GBM volatility (ATM implied vol at ``T``).

    For the Reverse Convertible, one more row checks the ``Options`` brick (the
    note without coupons minus the zero-coupon) against the short down-and-in
    put it is: ``-(N / S0) DIP(K=S0, H=B S0)``, Reiner-Rubinstein with the
    Broadie-Glasserman-Kou shift ``H exp(-0.5826 sigma sqrt(T / m))`` for ``m``
    monitoring dates (every grid step when monitored continuously, else the
    observation dates).

    Columns ``instrument``, ``mc_price``, ``closed_form``, ``std_error`` and
    ``z_score`` (Monte-Carlo minus formula, in standard errors).
    """
    sim = _simulation(ts, market, "GBM")
    sigma = float(sim.model[1][0])
    s0, r, q, T = sim.s0, sim.r, sim.q, sim.T
    spec = _spec(ts, sim)
    # The bond alone: a capital protected note without participation.
    bond_protection = spec.protection if ts.kind == "capital_protected" else 1.0
    bond = dataclasses.replace(
        spec,
        kind_id=NOTE_KIND_CAPITAL_PROTECTED,
        coupon_per_obs=0.0,
        autocall=math.inf,
        coupon_barrier=0.0,
        ki_barrier=0.0,
        memory=False,
        ki_every_step=False,
        participation=0.0,
        cap=math.inf,
        protection=bond_protection,
    )
    vanillas: list[tuple[str, float, bool]] = [
        ("Sous-jacent actualisé", 0.0, True),
        ("Call ATM", s0, True),
        ("Put ATM", s0, False),
    ]
    if ts.kind != "capital_protected" and ts.ki_barrier > 0.0:
        vanillas.append(
            (f"Put à la barrière ({ts.ki_barrier:.0%})", ts.ki_barrier * s0, False)
        )
    if ts.kind == "capital_protected" and ts.cap is not None:
        vanillas.append((f"Call au plafond ({ts.cap:.0%})", ts.cap * s0, True))

    strikes = np.array([k for _, k, _ in vanillas])
    paths, payoffs = book_payoffs(
        bond,
        sim.model,
        s0,
        r,
        q,
        T,
        sim.n_steps,
        n_paths,
        seed,
        strikes,
        np.full(len(vanillas), sim.n_steps, dtype=np.int64),
        np.array([c for _, _, c in vanillas]),
    )
    rows = []
    zc = ts.notional * bond_protection * math.exp(-r * T)
    columns = [("Zéro-coupon", paths.pv, zc)]
    for j, (label, strike, is_call) in enumerate(vanillas):
        formula = (
            s0 * math.exp(-q * T)
            if strike == 0.0
            else bs_price(s0, strike, T, r, sigma, is_call, q)
        )
        columns.append((label, payoffs[:, j], float(formula)))
    # BGK is an O(1/m) asymptotic approximation valid for frequent monitoring
    # (daily or >= 52 dates) or exact European maturity barriers.
    rc_cf_valid = spec.ki_at_maturity or spec.ki_every_step or len(spec.obs_steps) >= 52
    if ts.kind == "reverse_convertible" and spec.decrement_mode != 2 and rc_cf_valid:
        columns.append(_rc_option_column(ts, spec, sim, n_paths, seed, sigma))
    for label, sample, formula in columns:
        mc = float(sample.mean())
        se = float(sample.std(ddof=1) / math.sqrt(sample.size))
        rows.append(
            {
                "instrument": label,
                "mc_price": mc,
                "closed_form": formula,
                "std_error": se,
                "z_score": _z_score(mc - formula, se, formula),
            }
        )
    return pd.DataFrame(rows)

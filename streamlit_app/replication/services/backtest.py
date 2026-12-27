"""
Backtest service of the replication app
=======================================

Pure service (no Streamlit): term-sheet wrappers around
``backend.hedging.backtest`` (book replay and stress, conventions there) and
the model-risk matrix, which builds one hedge per model and replays every
hedge under every model. Every entry point takes any of the six models of
``MODEL_NAMES``, except the ``skew_steepen`` shock of ``stress`` (GBM and
Heston only, a French ``ValueError`` otherwise).

Hedge of a model (``build_hedge``)
----------------------------------
Each model hedges with its own sensitivities (spec §10.2):

- ``"buckets"`` (default): vanillas by ``match_buckets`` on the model's
  bucketed vega (``sensitivities.compute``, vanilla buckets by
  ``instrument_bucket_vega``, at the note's flat vol under GBM), then the
  underlying neutralises the remaining delta in the same model:
  ``u = Δnote - sum q_i Δ_i``, with ``Δnote`` the note delta at fixed model
  parameters (``backend.hedging.backtest.note_delta``, common normals) and
  ``Δ_i`` the vanilla deltas of that model.
- ``"variance"``: ``min_variance`` regression of the note on the vanillas and
  the underlying held to the note's stop date, on paths of the model drawn
  with ``BACKTEST_FIT_SEED``. The fit is in-sample on those paths, so the
  replay always uses another seed (``BACKTEST_SEED``): the backtest is out of
  sample, and the hedge message says so.

``ridge``, ``cost_weight`` and ``max_instruments`` pass through to the
optimizer. ``bucket_hedges`` builds one bucket hedge per cost weight on shared
inputs (the Couvrir tab's cost sweep), ``hedge_buckets`` the vanilla buckets
in the note's layout (the residual of a min-variance book).

Split by autocall (``split_by_call``)
-------------------------------------
Hedged and unhedged P&L statistics on the paths where the note is autocalled
strictly before maturity (``BacktestResult.called``) and on the others. Held
to their own expiry, the vanillas outlive a called note: on those paths the
hedge is a naked position, where a static hedge of an autocallable loses its
grip (Ruling R20).

Three books (``three_books``)
-----------------------------
On the same replay paths (one simulation): the unhedged note, the static book
held to the vanillas' expiry, and the same book unwound at the call (the alive
vanillas sold at their replay-model value when the note is called,
``unwind_at_call`` of ``backend.hedging.backtest``). Mean, standard deviation,
VaR 99 % and CVaR 99 % of each. Both static books have the same expected P&L,
the unwound one drops the naked position left after the call. Memoised with an
``lru_cache`` keyed on the sheet and on the identity of the market and the
hedge (both ``eq=False``), as the calibration of ``_calibration``. The arrays
are read-only and shared between calls.

Model-risk matrix (``model_risk_matrix``)
-----------------------------------------
Rows: build model (the hedge and the premium, its price). Columns: replay
model. Value: standard deviation of the hedged P&L. Read it by column: in a
given world (replay model), the diagonal is the hedge built with the right
model, the off-diagonal one built with the wrong model. Default mode
``"variance"``: on the Phoenix the bucket hedge built under GBM, which only
sees the term structure of vol, does worse than the Heston one even in the GBM
world, so the matrix would mostly show the weakness of that hedge.

Author: Thomas Vaudescal
Created: 2026
"""

from __future__ import annotations

import dataclasses
from collections.abc import Mapping, Sequence
from functools import lru_cache
from typing import Literal

import numpy as np
import pandas as pd

from backend.accel import price_note_spot_ladder
from backend.accel.note_spec import note_spec_from_product
from backend.hedging import (
    HedgeInstrument,
    HedgePortfolio,
    hedge_universe,
    instrument_steps,
    match_buckets,
    min_variance,
    vanilla_price_grid,
)
from backend.hedging import backtest as _bt
from backend.hedging import stress_grid as _grid
from backend.hedging.backtest import BacktestResult
from backend.market.synthetic import SyntheticMarket
from backend.models.gbm import GBMModel
from backend.models.heston import HestonModel
from backend.utils.constants.replication import (
    BACKTEST_FIT_SEED,
    BACKTEST_N_PATHS,
    BACKTEST_SEED,
    HEDGE_COST_WEIGHT,
    HEDGE_MAX_INSTRUMENTS,
    HEDGE_QTY_ZERO_TOL,
    HEDGE_RIDGE,
    STRESS_GRID_N,
    STRESS_N_PATHS,
    STRESS_SEED,
    STRESS_SPOT_RANGE_PCT,
    STRESS_VOL_RANGE_PTS,
    SURFACE_N_PATHS,
)
from backend.utils.logging import get_logger
from backend.utils.math import bs_price
from streamlit_app.replication.services.pricing import (
    DISPLAY_MODEL_NAMES,
    MODEL_NAMES,
    calibrate_models,
    price,
)
from streamlit_app.replication.services.sensitivities import (
    Sensitivities,
    compute,
    instrument_bucket_vega,
)
from streamlit_app.replication.services.termsheet import TermSheet

logger = get_logger(__name__)

__all__ = [
    "BOOKS",
    "BOOK_LABELS",
    "BacktestResult",
    "HedgeMode",
    "HedgeSpotProfile",
    "ManualLeg",
    "StressGrid",
    "ThreeBooks",
    "backtest_with_books",
    "bucket_hedges",
    "build_hedge",
    "hedge_buckets",
    "hedge_spot_profile",
    "manual_hedge",
    "model_risk_matrix",
    "run_backtest",
    "skew_rho",
    "split_by_call",
    "stress",
    "stress_axes",
    "stress_grid",
    "three_books",
]

HedgeMode = Literal["buckets", "variance"]


def _model(ts: TermSheet, market: SyntheticMarket, model_name: str):
    if model_name not in MODEL_NAMES:
        raise ValueError(
            f"Modèle inconnu « {model_name} » (valeurs admises : {', '.join(MODEL_NAMES)})."
        )
    return calibrate_models(market, ts.maturity)[model_name]


def hedge_buckets(
    ts: TermSheet,
    market: SyntheticMarket,
    model_name: str,
    instruments: Sequence[HedgeInstrument],
) -> np.ndarray:
    """Bucketed vega of ``instruments`` in the note's layout, flattened.

    Same convention as ``build_hedge``: under GBM the vanillas are valued at
    the note's calibrated flat vol, so note and book live in one model. The
    residual of a hedge is ``sens.bucket_vega.ravel() - q @ hedge_buckets(...)``.
    """
    model = _model(ts, market, model_name)
    sigma = model.sigma if isinstance(model, GBMModel) else None
    return instrument_bucket_vega(market, model_name, instruments, gbm_sigma=sigma)


def bucket_hedges(
    ts: TermSheet,
    market: SyntheticMarket,
    model_name: str,
    cost_weights: Sequence[float],
    *,
    ridge: float = HEDGE_RIDGE,
    max_instruments: int = HEDGE_MAX_INSTRUMENTS,
    sens: Sensitivities | None = None,
) -> tuple[HedgePortfolio, ...]:
    """One bucket-matching hedge per cost weight, sharing every costly input.

    The note's buckets (``sens``, computed when not given), the universe's
    buckets and the note delta are computed once, then ``match_buckets`` runs
    per weight and the underlying neutralises the delta of each book.
    """
    model = _model(ts, market, model_name)
    uni = hedge_universe(market, ts.maturity)
    if sens is None:
        sens = compute(ts, market, model_name)
    a = hedge_buckets(ts, market, model_name, uni)
    note_d = _bt.note_delta(ts.build_note(), market, model)
    out = []
    for weight in cost_weights:
        hp = match_buckets(
            sens.bucket_vega,
            a,
            uni,
            ridge=ridge,
            cost_weight=float(weight),
            max_instruments=max_instruments,
            target_se=sens.bucket_se,
        )
        opt_d = float(hp.quantities @ _bt.vanilla_deltas(hp.instruments, market, model))
        u = note_d - opt_d
        out.append(
            dataclasses.replace(
                hp,
                underlying_qty=u,
                message=hp.message
                + f" Sous-jacent {u:+.3f} pour neutraliser le delta.",
            )
        )
    return tuple(out)


@dataclasses.dataclass(frozen=True)
class ManualLeg:
    """One listed vanilla picked by hand: a cell of the quote grid.

    ``strike_idx`` and ``maturity_idx`` index ``market.strikes`` and
    ``market.maturities``. ``quantity > 0`` buys (module docstring).
    """

    is_call: bool
    strike_idx: int
    maturity_idx: int
    quantity: float


def manual_hedge(
    ts: TermSheet,
    market: SyntheticMarket,
    model_name: str,
    legs: Sequence[ManualLeg],
    *,
    neutralize_delta: bool = True,
    underlying_qty: float = 0.0,
    sens: Sensitivities | None = None,
) -> HedgePortfolio:
    """The hedge a student builds by hand, in the shape the optimiser returns.

    Each leg is priced at the mid of its quote (Black-Scholes at the quoted
    implied vol) and costs its half-spread. The residual buckets are the note's
    buckets minus those of the legs, as in ``build_hedge``. With
    ``neutralize_delta`` the underlying takes the note delta left by the
    options, otherwise ``underlying_qty`` is used as given.

    Raises
    ------
    ValueError
        If a leg expires after the note: the replay holds a vanilla until its
        own expiry, within the note's life.
    """
    instruments = []
    for leg in legs:
        T = float(market.maturities[leg.maturity_idx])
        if T > ts.maturity + 1e-12:
            raise ValueError(
                f"L’échéance d’une jambe ({T:g} an) dépasse celle de la note "
                f"({ts.maturity:g} an)."
            )
        K = float(market.strikes[leg.strike_idx])
        price = bs_price(
            market.spot,
            K,
            T,
            market.rate,
            float(market.ivs[leg.maturity_idx, leg.strike_idx]),
            bool(leg.is_call),
            market.dividend_yield,
        )
        half = float(market.half_spread[leg.maturity_idx, leg.strike_idx])
        instruments.append(HedgeInstrument(K, T, bool(leg.is_call), float(price), half))
    q = np.array([leg.quantity for leg in legs], dtype=np.float64)
    if sens is None:
        sens = compute(ts, market, model_name)
    target = np.asarray(sens.bucket_vega, dtype=np.float64)
    residual = target.copy()
    if instruments:
        a = hedge_buckets(ts, market, model_name, instruments)
        residual = (target.ravel() - q @ a).reshape(target.shape)
    u = float(underlying_qty)
    if neutralize_delta:
        model = _model(ts, market, model_name)
        note_d = _bt.note_delta(ts.build_note(), market, model)
        opt_d = (
            float(q @ _bt.vanilla_deltas(tuple(instruments), market, model))
            if instruments
            else 0.0
        )
        u = note_d - opt_d
    cost = float(sum(i.half_spread * abs(x) for i, x in zip(instruments, q)))
    return HedgePortfolio(
        instruments=tuple(instruments),
        quantities=q,
        underlying_qty=u,
        cost=cost,
        residual_buckets=residual,
        mode="manual",
        message=f"Couverture manuelle, {len(instruments)} options.",
    )


def build_hedge(
    ts: TermSheet,
    market: SyntheticMarket,
    model_name: str,
    mode: HedgeMode = "buckets",
    *,
    ridge: float = HEDGE_RIDGE,
    cost_weight: float = HEDGE_COST_WEIGHT,
    max_instruments: int = HEDGE_MAX_INSTRUMENTS,
    sens: Sensitivities | None = None,
    fit_seed: int = BACKTEST_FIT_SEED,
    n_paths: int = BACKTEST_N_PATHS,
) -> HedgePortfolio:
    """Vanillas plus underlying hedging ``ts`` in ``model_name`` (module docstring).

    ``ridge`` and ``max_instruments`` act in both modes, ``cost_weight`` in
    ``"buckets"`` only (``backend.hedging.optimizer``). ``sens`` reuses the
    note's sensitivities under ``model_name`` (``"buckets"`` only), at the
    default smoothing width.
    """
    model = _model(ts, market, model_name)
    if mode == "buckets":
        return bucket_hedges(
            ts,
            market,
            model_name,
            (cost_weight,),
            ridge=ridge,
            max_instruments=max_instruments,
            sens=sens,
        )[0]
    if mode != "variance":
        raise ValueError(f"mode must be 'buckets' or 'variance', got {mode!r}")
    if fit_seed == BACKTEST_SEED:
        raise ValueError("fit_seed must differ from the backtest seed")
    note = ts.build_note()
    uni = hedge_universe(market, ts.maturity)
    T = ts.maturity
    n = _bt.grid_steps(T)
    spec = note_spec_from_product(note, n, market.rate)
    paths, pay, s_mkt_stop = _bt.book_payoffs_with_market_spot(
        spec,
        model,
        market,
        T,
        n,
        n_paths,
        fit_seed,
        np.array([i.strike for i in uni], dtype=np.float64),
        np.maximum(instrument_steps(uni, T, n), 1),
        np.array([i.is_call for i in uni], dtype=bool),
    )
    t_stop = paths.stop_step * (T / n)
    under = np.exp(-(market.rate - market.dividend_yield) * t_stop) * s_mkt_stop
    hp = min_variance(
        paths.pv,
        pay,
        uni,
        ridge=ridge,
        max_instruments=max_instruments,
        underlying_pv=under,
    )
    return dataclasses.replace(
        hp,
        message=hp.message
        + f" Ajustée sur la graine {fit_seed}, backtestée sur une autre graine.",
    )


def run_backtest(
    ts: TermSheet,
    market: SyntheticMarket,
    hedge: HedgePortfolio,
    model_name: str,
    *,
    build_model_name: str | None = None,
    note_price: float | None = None,
    n_paths: int = BACKTEST_N_PATHS,
    seed: int = BACKTEST_SEED,
) -> BacktestResult:
    """Replay ``hedge`` under ``model_name``.

    The premium is ``note_price`` when given, else the price of the note under
    ``build_model_name`` (default ``model_name``) from the pricing service.
    """
    replay = _model(ts, market, model_name)
    if note_price is None:
        note_price = price(ts, market, build_model_name or model_name).price
    return _bt.run_backtest(
        ts.build_note(),
        market,
        hedge,
        replay,
        note_price,
        n_paths,
        seed,
        message=hedge.message,
    )


def stress(
    ts: TermSheet,
    market: SyntheticMarket,
    hedge: HedgePortfolio,
    model_name: str,
    shocks: Mapping[str, float],
    *,
    n_paths: int = STRESS_N_PATHS,
    seed: int = STRESS_SEED,
) -> pd.DataFrame:
    """Instantaneous stress of the book in the build model ``model_name``."""
    return _bt.stress(
        ts.build_note(),
        market,
        hedge,
        _model(ts, market, model_name),
        shocks,
        n_paths,
        seed,
    )


@dataclasses.dataclass(frozen=True)
class StressGrid:
    """Combined stress of the book, rows = vol shocks, columns = spot jumps.

    Attributes
    ----------
    spot_shocks : np.ndarray
        Spot jumps in % (``STRESS_GRID_N`` points over the slider range).
    vol_shocks : np.ndarray
        Parallel vol shocks in vol points.
    net : np.ndarray
        Desk P&L ``- Δnote + Δhedge`` in % of the notional,
        shape ``(vol_shocks.size, spot_shocks.size)``.
    note_change, hedge_change : np.ndarray
        Its two legs, in % of the notional.
    std_error : np.ndarray
        Monte-Carlo standard error of ``net``, in points of %.
    n_paths : int
        Note Monte-Carlo size.
    model : str
        Build model of the repricing.
    """

    spot_shocks: np.ndarray
    vol_shocks: np.ndarray
    net: np.ndarray
    note_change: np.ndarray
    hedge_change: np.ndarray
    std_error: np.ndarray
    n_paths: int
    model: str


def stress_axes() -> tuple[np.ndarray, np.ndarray]:
    """Spot jumps (%) and vol shocks (pts) of the grid, aligned on preset nodes."""
    if (
        STRESS_GRID_N == 9
        and STRESS_SPOT_RANGE_PCT == 30
        and STRESS_VOL_RANGE_PTS == 10
    ):
        spot = np.array(
            [-30.0, -20.0, -10.0, -5.0, 0.0, 5.0, 10.0, 20.0, 30.0],
            dtype=np.float64,
        )
        vol = np.array(
            [-10.0, -8.0, -5.0, -2.0, 0.0, 2.0, 5.0, 8.0, 10.0],
            dtype=np.float64,
        )
        return spot, vol
    spot = np.linspace(-STRESS_SPOT_RANGE_PCT, STRESS_SPOT_RANGE_PCT, STRESS_GRID_N)
    vol = np.linspace(-STRESS_VOL_RANGE_PTS, STRESS_VOL_RANGE_PTS, STRESS_GRID_N)
    return spot, vol


def stress_grid(
    ts: TermSheet,
    market: SyntheticMarket,
    hedge: HedgePortfolio,
    model_name: str,
    *,
    n_paths: int = STRESS_N_PATHS,
    seed: int = STRESS_SEED,
) -> StressGrid:
    """Spot jump × parallel vol shock repricing of the book (``stress`` combined).

    With the same ``n_paths`` and ``seed``, a row or column at zero of the other
    shock equals the one-shock ``stress`` to rounding (same normals).
    """
    spot, vol = stress_axes()
    values = _grid.stress_grid(
        ts.build_note(),
        market,
        hedge,
        _model(ts, market, model_name),
        spot,
        vol,
        n_paths,
        seed,
    )
    scale = 100.0 / ts.notional
    return StressGrid(
        spot_shocks=spot,
        vol_shocks=vol,
        net=scale * values.net,
        note_change=scale * values.note_change,
        hedge_change=scale * values.hedge_change,
        std_error=scale * values.note_std_error,
        n_paths=n_paths,
        model=model_name,
    )


def model_risk_matrix(
    ts: TermSheet,
    market: SyntheticMarket,
    models: Sequence[str] = DISPLAY_MODEL_NAMES,
    mode: HedgeMode = "variance",
    *,
    n_paths: int = BACKTEST_N_PATHS,
    seed: int = BACKTEST_SEED,
) -> pd.DataFrame:
    """Std of the hedged P&L, rows = build model, columns = replay model."""
    out = pd.DataFrame(index=list(models), columns=list(models), dtype=float)
    out.index.name, out.columns.name = "construction", "rejeu"
    scale = 100.0 / float(ts.notional) if ts.notional > 0.0 else 1.0
    for build in models:
        hedge = build_hedge(ts, market, build, mode)
        premium = price(ts, market, build).price
        for replay in models:
            res = run_backtest(
                ts,
                market,
                hedge,
                replay,
                note_price=premium,
                n_paths=n_paths,
                seed=seed,
            )
            out.loc[build, replay] = scale * res.std
    logger.debug("model risk matrix (%s, %s):\n%s", ts.kind, mode, out)
    return out


def split_by_call(result: BacktestResult) -> pd.DataFrame:
    """P&L statistics on called (before maturity) and non-called paths.

    One row per subset (``"called"``, ``"not_called"``): ``share`` of the
    paths, then ``std`` and ``mean`` of the hedged and unhedged P&L. An empty
    subset has a zero share and NaN statistics.
    """
    called = np.asarray(result.called, dtype=bool)
    if called.shape != result.pnl.shape:
        raise ValueError("BacktestResult.called must hold one flag per path")
    rows = []
    for name, mask in (("called", called), ("not_called", ~called)):
        hit = bool(mask.any())
        hedged, unhedged = result.pnl[mask], result.unhedged_pnl[mask]
        rows.append(
            {
                "subset": name,
                "share": float(mask.mean()),
                "std_hedged": float(hedged.std()) if hit else np.nan,
                "std_unhedged": float(unhedged.std()) if hit else np.nan,
                "mean_hedged": float(hedged.mean()) if hit else np.nan,
                "mean_unhedged": float(unhedged.mean()) if hit else np.nan,
            }
        )
    return pd.DataFrame(rows)


BOOKS: tuple[str, ...] = ("unhedged", "held", "unwound")
BOOK_LABELS: dict[str, str] = {
    "unhedged": "Non couvert",
    "held": "Statique tenu",
    "unwound": "Statique débouclé au rappel",
}
_VAR_LEVEL = 0.99


@dataclasses.dataclass(frozen=True, eq=False)
class ThreeBooks:
    """Unhedged, held and unwound books on the same paths (module docstring).

    Attributes
    ----------
    pnl : dict[str, np.ndarray]
        P&L per path of each book of ``BOOKS``, discounted to t = 0, read-only.
    stats : pd.DataFrame
        Index ``BOOKS``, columns ``mean``, ``std``, ``var_99``, ``cvar_99``
        (VaR and CVaR as positive losses, ``BacktestResult`` convention).
    called : np.ndarray
        bool per path, True when the note was called before its maturity.
    message : str
        The replay's message (hedge provenance, regression note under NGARCH-Q).
    """

    pnl: dict[str, np.ndarray]
    stats: pd.DataFrame
    called: np.ndarray
    message: str = ""
    notional: float = 100.0


def _read_only(a: np.ndarray) -> np.ndarray:
    out = np.array(a, copy=True)
    out.setflags(write=False)
    return out


@dataclasses.dataclass(frozen=True)
class _HedgeKey:
    """Content-based hashable wrapper for ``HedgePortfolio(eq=False)``."""

    fingerprint: tuple
    hedge: HedgePortfolio = dataclasses.field(compare=False, hash=False)

    @classmethod
    def of(cls, hp: HedgePortfolio) -> _HedgeKey:
        return cls(
            (
                hp.instruments,
                tuple(np.asarray(hp.quantities, dtype=np.float64).tolist()),
                float(hp.underlying_qty),
                float(hp.cost),
                hp.mode,
                hp.message,
            ),
            hp,
        )


@lru_cache(maxsize=8)
def _three_books(
    ts: TermSheet,
    market: SyntheticMarket,
    hedge_key: _HedgeKey,
    model_name: str,
    build_model_name: str | None,
    note_price: float | None,
    n_paths: int,
    seed: int,
) -> ThreeBooks:
    hedge = hedge_key.hedge
    replay = _model(ts, market, model_name)
    if note_price is None:
        note_price = price(ts, market, build_model_name or model_name).price
    res = _bt.run_backtest(
        ts.build_note(),
        market,
        hedge,
        replay,
        note_price,
        n_paths,
        seed,
        message=hedge.message,
        unwind_at_call=True,
    )
    pnl = {
        "unhedged": _read_only(res.unhedged_pnl),
        "held": _read_only(res.pnl - res.unwind),
        "unwound": _read_only(res.pnl),
    }
    rows = []
    for book in BOOKS:
        _, var, cvar = _bt._risk_stats(pnl[book])
        rows.append(
            {
                "mean": float(pnl[book].mean()),
                "std": float(pnl[book].std()),
                "var_99": var[_VAR_LEVEL],
                "cvar_99": cvar[_VAR_LEVEL],
            }
        )
    stats = pd.DataFrame(rows, index=pd.Index(BOOKS, name="book"))
    logger.debug("three books (%s, %s):\n%s", ts.kind, model_name, stats)
    return ThreeBooks(
        pnl=pnl,
        stats=stats,
        called=_read_only(res.called),
        message=res.message,
        notional=float(ts.notional),
    )


def three_books(
    ts: TermSheet,
    market: SyntheticMarket,
    hedge: HedgePortfolio,
    model_name: str,
    *,
    build_model_name: str | None = None,
    note_price: float | None = None,
    n_paths: int = BACKTEST_N_PATHS,
    seed: int = BACKTEST_SEED,
) -> ThreeBooks:
    """Unhedged, held and unwound-at-call books of ``hedge`` under ``model_name``.

    Premium as in ``run_backtest``. One replay with ``unwind_at_call``: the held
    book is ``pnl - unwind`` on the same paths. Memoised (module docstring),
    the returned ``pnl`` dict and ``stats`` are copies, the arrays are shared.
    """
    out = _three_books(
        ts,
        market,
        _HedgeKey.of(hedge),
        model_name,
        build_model_name,
        note_price,
        n_paths,
        seed,
    )
    return dataclasses.replace(out, pnl=dict(out.pnl), stats=out.stats.copy())


def backtest_with_books(
    ts: TermSheet,
    market: SyntheticMarket,
    hedge: HedgePortfolio,
    model_name: str,
    *,
    build_model_name: str | None = None,
    note_price: float | None = None,
    n_paths: int = BACKTEST_N_PATHS,
    seed: int = BACKTEST_SEED,
) -> tuple[BacktestResult, ThreeBooks]:
    """Compute both the held ``BacktestResult`` and ``ThreeBooks`` in one simulation.

    Runs ``_bt.run_backtest(..., unwind_at_call=True)`` once and derives the held
    book from ``res_unw.pnl - res_unw.unwind``.
    """
    replay = _model(ts, market, model_name)
    if note_price is None:
        note_price = price(ts, market, build_model_name or model_name).price
    res_unw = _bt.run_backtest(
        ts.build_note(),
        market,
        hedge,
        replay,
        note_price,
        n_paths,
        seed,
        message=hedge.message,
        unwind_at_call=True,
    )
    held_pnl = res_unw.pnl - res_unw.unwind
    q_h, var_h, cvar_h = _bt._risk_stats(held_pnl)
    held_res = dataclasses.replace(
        res_unw,
        pnl=held_pnl,
        mean=float(held_pnl.mean()),
        std=float(held_pnl.std()),
        quantiles=q_h,
        var=var_h,
        cvar=cvar_h,
        message=hedge.message,
        terms={**res_unw.terms, "unwind": 0.0},
        unwind=np.zeros_like(res_unw.unwind),
    )
    pnl = {
        "unhedged": _read_only(res_unw.unhedged_pnl),
        "held": _read_only(held_pnl),
        "unwound": _read_only(res_unw.pnl),
    }
    rows = []
    for book in BOOKS:
        _, var, cvar = _bt._risk_stats(pnl[book])
        rows.append(
            {
                "mean": float(pnl[book].mean()),
                "std": float(pnl[book].std()),
                "var_99": var[_VAR_LEVEL],
                "cvar_99": cvar[_VAR_LEVEL],
            }
        )
    stats = pd.DataFrame(rows, index=pd.Index(BOOKS, name="book"))
    books = ThreeBooks(
        pnl=pnl,
        stats=stats,
        called=_read_only(res_unw.called),
        message=res_unw.message,
        notional=float(ts.notional),
    )
    return held_res, books


def skew_rho(
    ts: TermSheet, market: SyntheticMarket, model_name: str, size: float
) -> tuple[float, float] | None:
    """``(rho before, rho after)`` of a ``skew_steepen`` shock of ``size``.

    ``None`` outside Heston: GBM's flat vol has no skew to move, and the stress
    refuses the shock under the four other models. Under Heston the
    shocked ``rho`` stays inside ``±STRESS_RHO_MAX``, so a large shock is only
    partly reached.
    """
    model = _model(ts, market, model_name)
    if not isinstance(model, HestonModel):
        return None
    shocked = _bt.heston_skew_shift(model, market, ts.maturity, size / 100.0)
    return float(model.rho), float(shocked.rho)


@dataclasses.dataclass(frozen=True)
class HedgeSpotProfile:
    """Spot profile of rebased value and delta for the sold note vs. hedge book."""

    spots_pct: np.ndarray
    note_values: np.ndarray
    hedge_values: np.ndarray
    note_delta: np.ndarray
    hedge_delta: np.ndarray
    option_strikes_pct: np.ndarray
    model: str
    n_paths: int


def hedge_spot_profile(
    ts: TermSheet,
    market: SyntheticMarket,
    hp: HedgePortfolio,
    model_name: str,
    *,
    spots_pct: Sequence[float] | np.ndarray | None = None,
    n_paths: int = SURFACE_N_PATHS,
    seed: int = STRESS_SEED,
    spot_bump_rel: float = 0.02,
) -> HedgeSpotProfile:
    """Rebased value ``V(S) − V(S0)`` and CRN central-FD delta for note vs. hedge."""
    model = _model(ts, market, model_name)
    n_even = max(2, int(n_paths) - int(n_paths) % 2)
    s_fix = float(market.spot)
    active_strikes = [
        100.0 * inst.strike / s_fix
        for inst, q in zip(hp.instruments, hp.quantities, strict=True)
        if abs(float(q)) > HEDGE_QTY_ZERO_TOL
    ]
    strikes_pct = (
        np.unique(np.round(active_strikes, 6))
        if active_strikes
        else np.zeros(0, dtype=np.float64)
    )
    if spots_pct is None:
        upper = 130.0
        if ts.kind == "capital_protected" and ts.cap is not None:
            upper = max(upper, 100.0 * float(ts.cap) + 10.0)
        if active_strikes:
            upper = max(upper, max(active_strikes))
        upper = float(np.ceil(upper / 10.0) * 10.0)
        n_grid = max(33, round((upper - 50.0) / 2.5) + 1)
        spots = np.linspace(50.0, upper, n_grid)
    else:
        spots = np.asarray(spots_pct, dtype=np.float64)
    if spots.size == 0:
        empty = np.zeros(0, dtype=np.float64)
        return HedgeSpotProfile(
            spots_pct=spots,
            note_values=empty,
            hedge_values=empty,
            note_delta=empty,
            hedge_delta=empty,
            option_strikes_pct=strikes_pct,
            model=model_name,
            n_paths=n_even,
        )

    T = float(ts.maturity)
    n_steps = _bt.grid_steps(T)
    spec = note_spec_from_product(ts.build_note(), n_steps, market.rate)
    km = _bt.kernel_model(model)
    r = float(market.rate)
    q = float(market.dividend_yield)
    scale = 100.0 / float(ts.notional)
    h_s = float(spot_bump_rel) * s_fix

    spot_arr = np.maximum((spots / 100.0) * s_fix, 1e-4)
    h_effs = np.minimum(h_s, 0.5 * spot_arr)
    s0_hit = np.flatnonzero(np.isclose(spots, 100.0))
    n = spots.size
    spot_parts = [spot_arr, spot_arr + h_effs, spot_arr - h_effs]
    if not s0_hit.size:
        spot_parts.append(np.array([s_fix], dtype=np.float64))
    all_note_spots = np.concatenate(spot_parts)
    note_means, _ = price_note_spot_ladder(
        spec,
        km,
        all_note_spots,
        r,
        q,
        T,
        n_steps,
        n_even,
        seed,
        antithetic=True,
        fixing=s_fix,
    )
    v0_note = note_means[:n]
    vp_note = note_means[n : 2 * n]
    vm_note = note_means[2 * n : 3 * n]
    pct_scale = s_fix / 100.0
    raw_note_delta = (vp_note - vm_note) / (2.0 * h_effs)
    if (
        ts.kind != "capital_protected"
        and ts.barrier_monitoring == "continuous"
        and ts.ki_barrier > 0.0
    ):
        # Avoid stepping across the t = 0 continuous KI discontinuity.
        ki_abs = float(ts.ki_barrier) * s_fix
        eps = 1e-9 * s_fix
        cross_up = (spot_arr <= ki_abs + eps) & (spot_arr + h_effs > ki_abs + eps)
        cross_dn = (spot_arr > ki_abs + eps) & (spot_arr - h_effs <= ki_abs + eps)
        raw_note_delta = np.where(
            cross_up,
            (v0_note - vm_note) / h_effs,
            np.where(cross_dn, (vp_note - v0_note) / h_effs, raw_note_delta),
        )
    note_delta = scale * pct_scale * raw_note_delta
    v_note_s0 = (
        float(v0_note[int(s0_hit[0])]) if s0_hit.size else float(note_means[3 * n])
    )
    note_values = scale * (v0_note - v_note_s0)

    if not active_strikes:
        opt_v = np.zeros(spots.size, dtype=np.float64)
        opt_d = np.zeros(spots.size, dtype=np.float64)
        opt_v_s0 = 0.0
    else:
        qty = np.asarray(hp.quantities, dtype=np.float64)
        query = [spot_arr, spot_arr + h_effs, spot_arr - h_effs]
        if not s0_hit.size:
            query.append(np.array([s_fix], dtype=np.float64))
        grid = vanilla_price_grid(hp.instruments, market, model, np.concatenate(query))
        vals = grid @ qty
        n = spots.size
        opt_v = vals[:n]
        opt_vp = vals[n : 2 * n]
        opt_vm = vals[2 * n : 3 * n]
        opt_d = (opt_vp - opt_vm) / (2.0 * h_effs)
        opt_v_s0 = float(opt_v[int(s0_hit[0])]) if s0_hit.size else float(vals[3 * n])

    u = float(hp.underlying_qty)
    hedge_values = scale * ((opt_v - opt_v_s0) + u * (spot_arr - s_fix))
    hedge_delta = scale * pct_scale * (opt_d + u)

    return HedgeSpotProfile(
        spots_pct=spots,
        note_values=note_values,
        hedge_values=hedge_values,
        note_delta=note_delta,
        hedge_delta=hedge_delta,
        option_strikes_pct=strikes_pct,
        model=model_name,
        n_paths=n_even,
    )

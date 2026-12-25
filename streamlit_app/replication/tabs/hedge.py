"""
Onglet « Couvrir »
==================

Static hedge of the measured note with vanillas of the synthetic surface plus
the underlying, in three modes (hand-built challenge, bucket matching, minimum
variance), distilled to three complementary pedagogical charts:

1. **Stepwise hedge build-up (``hedge_buckets_chart``)**: replays every option
   added one by one (in manual addition order, or greedy marginal-reduction
   order for optimiser books), showing which position enters, its vega
   footprint, and the evolution of the total residual. Under 2D smile models a
   collapsed display menu also offers the animated K × T residual map and the
   3D before/after relief.
2. **4-Greek balance & spot profile (``hedge_profile_chart``)**: pairs the
   standardized P&L-equivalent balance at ``S0`` (Delta, Gamma, Vega, Theta in
   % of notional) with a switchable spot profile (Gamma, Delta, Vega, Value)
   comparing the sold note against the constructed hedge.
3. **Book architecture & shield survival (``hedge_sweep_chart``)**: displays
   the ``K × T`` bubble map over the optional 2D note vega backdrop alongside
   the shield survival staircase over ``t in [0, T]``, keeping the optimizer
   cost-residual frontier accessible as a secondary display view.

Each chart ships with its « Comment lire » tooltip, a live computed « Exemple »
line, its table-view twin, and a dedicated pedagogical guide card, closed by
collapsible theory boxes.

Author: Thomas Vaudescal
Created: 2026
"""

from __future__ import annotations

import dataclasses
import math
import time

import numpy as np
import pandas as pd
import streamlit as st

from backend.hedging import HedgePortfolio, hedge_universe
from backend.utils.constants.replication import (
    BACKTEST_N_PATHS,
    HEDGE_COST_VOL_REF,
    HEDGE_COST_WEIGHT,
    HEDGE_MAX_INSTRUMENTS,
    HEDGE_QTY_ZERO_TOL,
    HEDGE_RIDGE,
)
from backend.utils.logging import get_logger
from streamlit_app.replication.charts import viz
from streamlit_app.replication.charts.hedge import (
    CHALLENGE_MAX_OPTIONS,
    POSITIONS_FORMATS,
    SWEEP_FORMATS,
    Criterion,
    challenge_checks,
    challenge_table,
    frontier_book_example,
    pick_corrige,
    positions_table,
    residual_reduction,
    sweep_example,
    sweep_figure,
    sweep_table,
)
from streamlit_app.replication.charts.hedge_diagnostics import (
    ARCH_VIEWS,
    GREEK_PROFILE_METRICS,
    HEDGE_ARCH_FORMATS,
    HEDGE_GREEKS_FORMATS,
    hedge_architecture_example,
    hedge_architecture_figure,
    hedge_architecture_table,
    hedge_greeks_profile_example,
    hedge_greeks_profile_figure,
    hedge_greeks_profile_table,
)
from streamlit_app.replication.charts.hedge_stepwise import (
    STEPWISE_FORMATS,
    HedgeStep,
    build_stepwise_trace,
    stepwise_example,
    stepwise_figure,
    stepwise_heatmap_figure,
    stepwise_surface_figure,
    stepwise_table,
)
from streamlit_app.replication.components.chart_help import plot_chart
from streamlit_app.replication.components.format import (
    NNBSP,
    fr_num,
    fr_pct,
    fr_signed,
    fr_trim,
    fr_years,
)
from streamlit_app.replication.components.hedge_pedagogy import (
    render_frontier_guide,
    render_hedge_overview,
    render_profile_guide,
    render_stepwise_guide,
)
from streamlit_app.replication.components.leg_builder import (
    SEED_KEY,
    leg_builder,
    leg_quote,
    legs_from_portfolio,
    set_legs,
)
from streamlit_app.replication.components.predict import reading_line
from streamlit_app.replication.components.sidebar import panel, panel_note
from streamlit_app.replication.components.stat_strip import Stat, stat_strip
from streamlit_app.replication.components.stepper import render_stale_banner
from streamlit_app.replication.components.table_view import formatted_frame, table_view
from streamlit_app.replication.components.theory import theory_box
from streamlit_app.replication.components.view_toggle import (
    MAP,
    RELIEF,
    STEPWISE,
    stepwise_bucket_view,
)
from streamlit_app.replication.components.viewpoint import note_sign, sign_label
from streamlit_app.replication.config.styles import section_header_html
from streamlit_app.replication.services import backtest, hedge_diagnostics
from streamlit_app.replication.services.resources import get_market
from streamlit_app.replication.services.sensitivities import Sensitivities
from streamlit_app.replication.services.state import ReplicationState, fingerprint
from streamlit_app.replication.services.termsheet import TermSheet
from streamlit_app.replication.tabs.measure import MeasureResult

logger = get_logger(__name__)

__all__ = [
    "ALL_MODE_LABELS",
    "POSITIONS_WIDTHS_PX",
    "HedgeResult",
    "ManualInputs",
    "bridge_text",
    "frontier_reading",
    "render",
    "stage_hash",
]

_KEY = "hedge_"
MODE_LABELS: dict[str, str] = {
    "buckets": "Appariement des buckets",
    "variance": "Variance minimale",
}
# The radio of this tab opens on the hand-built hedge. The model-risk matrix of
# Backtester rebuilds its hedges with the optimiser, so it keeps MODE_LABELS.
ALL_MODE_LABELS: dict[str, str] = {"manual": "Construction manuelle", **MODE_LABELS}
_MODE_CAPTIONS: tuple[str, ...] = (
    "Ajouter vos options une à une",
    "Optimiser les buckets de vega",
    "Régresser le P&L sur trajectoires",
)
RIDGES: tuple[float, ...] = (0.0, 1e-4, 1e-3, 1e-2, 1e-1)
COST_WEIGHTS: tuple[float, ...] = (0.0, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0)
MAX_OPTIONS = 12
_COST_TOL = 1e-9  # % of the nominal: below this the set-up cost has not moved
# Cost weights the corrigé tries, at the challenge's cap on the options.
# Includes weights below 0.25 so notes with small L1 vega (e.g. CPN 5y GBM)
# can reach the 70 % reduction target well below the 0.30 % cost ceiling.
CORRIGE_WEIGHTS: tuple[float, ...] = (
    0.02,
    0.05,
    0.10,
    0.15,
    0.20,
    *(float(w) for w in np.geomspace(0.25, 16.0, 25)),
)
_CORRIGE_KEY = _KEY + "corrige_shown"
_RECALIBRATED_DELTA_MODELS: frozenset[str] = frozenset(
    {"Heston", "Merton", "Bates", "Heston-Nandi"}
)


@dataclasses.dataclass(frozen=True, eq=False)
class HedgeResult:
    """Value stored for the « hedge » stage (Backtester reads ``portfolio``)."""

    term_sheet: TermSheet
    model: str
    mode: str
    ridge: float
    cost_weight: float
    max_instruments: int
    portfolio: HedgePortfolio
    before: np.ndarray
    after: np.ndarray
    bucket_se: np.ndarray


@dataclasses.dataclass(frozen=True)
class ManualInputs:
    """The hand-built hedge: legs, delta neutralisation, underlying by hand."""

    legs: tuple[backtest.ManualLeg, ...]
    neutralize_delta: bool
    underlying_qty: float


def stage_hash(
    model: str,
    mode: str,
    ridge: float,
    cost_weight: float,
    max_instruments: int,
    manual: ManualInputs | None = None,
) -> str:
    """What Backtester consumes: the hedge inputs (cost weight in bucket mode
    only, the legs in manual mode only)."""
    if mode == "manual":
        return fingerprint("hedge", model, mode, manual)
    cost = float(cost_weight) if mode == "buckets" else None
    return fingerprint("hedge", model, mode, float(ridge), cost, int(max_instruments))


def frontier_reading(w0: float, w1: float, cost_now: float, cost_doubled: float) -> str:
    """The reading under the cost-residual frontier: what doubling the cost
    weight does to the set-up cost, and why.

    The cost moves whatever the cap: the number of options can stay pinned at
    the cap while the optimiser still trades buckets for cheaper quotes.
    """
    move = f"de {fr_num(cost_now, 3)} à {fr_num(cost_doubled, 3)}{NNBSP}% du nominal"
    lead = (
        f"Passer le poids du coût de 0 à {fr_trim(w1, 2)} "
        if w0 <= 0.0
        else f"Doubler le poids du coût, de {fr_trim(w0, 2)} à {fr_trim(w1, 2)}, "
    )
    base = "L’optimiseur échange du résidu contre des positions moins coûteuses."
    if abs(cost_doubled - cost_now) <= _COST_TOL:
        return (
            f"{lead}laisse le coût de mise en place inchangé. {base} Ici aucune "
            "cotation moins chère ne retire assez de vega pour changer le book."
        )
    if cost_doubled < cost_now:
        return (
            f"{lead}fait baisser le coût de mise en place, {move}. {base} Un coût "
            "qui pèse plus lui fait accepter plus de résidu pour payer moins de "
            "demi-fourchette."
        )
    return (
        f"{lead}fait monter le coût de mise en place, {move}. {base} Sous le "
        "plafond d’options, il choisit aussi quelles cotations garder. En "
        "changeant de jeu d’options, le book peut coûter un peu plus que le "
        "précédent."
    )


# --- cached computations ---------------------------------------------------------


@st.cache_data(show_spinner=False, max_entries=64)
def _hedge(
    key: str,
    _ts: TermSheet,
    _sens: Sensitivities,
    model: str,
    mode: str,
    ridge: float,
    cost_weight: float,
    max_instruments: int,
) -> tuple[HedgePortfolio, np.ndarray]:
    """The hedge and the residual buckets, memoised on the sheet and the inputs."""
    market = get_market()
    weights = _sweep_weights(cost_weight)[2]
    if mode == "buckets" and cost_weight in weights:
        books = _bucket_books(key, _ts, _sens, model, ridge, max_instruments, weights)
        hp = books[weights.index(cost_weight)]
    else:
        hp = backtest.build_hedge(
            _ts,
            market,
            model,
            mode,  # type: ignore[arg-type]
            ridge=ridge,
            cost_weight=cost_weight,
            max_instruments=max_instruments,
            sens=_sens,
        )
    target = np.asarray(_sens.bucket_vega, dtype=np.float64)
    if hp.residual_buckets.size:
        return hp, np.asarray(hp.residual_buckets).reshape(target.shape)
    if not hp.instruments:
        return hp, target.copy()
    a = backtest.hedge_buckets(_ts, market, model, hp.instruments)
    return hp, (target.ravel() - hp.quantities @ a).reshape(target.shape)


@st.cache_data(show_spinner=False, max_entries=32)
def _bucket_books(
    key: str,
    _ts: TermSheet,
    _sens: Sensitivities,
    model: str,
    ridge: float,
    max_instruments: int,
    weights: tuple[float, ...],
) -> tuple[HedgePortfolio, ...]:
    """One bucket hedge per cost weight (``services.backtest.bucket_hedges``)."""
    del key
    return backtest.bucket_hedges(
        _ts,
        get_market(),
        model,
        weights,
        ridge=ridge,
        max_instruments=max_instruments,
        sens=_sens,
    )


def _sweep(
    key: str,
    _ts: TermSheet,
    _sens: Sensitivities,
    model: str,
    ridge: float,
    max_instruments: int,
    weights: tuple[float, ...],
) -> pd.DataFrame:
    """Bucket hedges over ``weights``: options kept, cost (% nominal), relative residual."""
    hps = _bucket_books(key, _ts, _sens, model, ridge, max_instruments, weights)
    norm = float(np.linalg.norm(_sens.bucket_vega)) or 1.0
    cost_scale = 100.0 / float(_ts.notional)
    return pd.DataFrame(
        {
            "cost_weight": weights,
            "n_options": [len(hp.instruments) for hp in hps],
            "cost": [cost_scale * hp.cost for hp in hps],
            "residual": [
                float(np.linalg.norm(hp.residual_buckets)) / norm for hp in hps
            ],
        }
    )


@st.cache_data(show_spinner=False, max_entries=64)
def _stepwise(
    key: str,
    _ts: TermSheet,
    _sens: Sensitivities,
    _hp: HedgePortfolio,
    model: str,
    preserve_order: bool,
) -> tuple[HedgeStep, ...]:
    """Stepwise build-up trace for the active hedge portfolio."""
    del key
    market = get_market()
    target = np.asarray(_sens.bucket_vega, dtype=np.float64)
    a = (
        backtest.hedge_buckets(_ts, market, model, _hp.instruments)
        if _hp.instruments
        else None
    )
    return build_stepwise_trace(
        target,
        a,
        _hp.instruments,
        _hp.quantities,
        market.spot,
        preserve_order=preserve_order,
        notional=_ts.notional,
    )


@st.cache_data(show_spinner=False, max_entries=16)
def _universe(maturity: float) -> tuple[int, int]:
    """Tradeable vanillas up to ``maturity`` and quotes excluded (half-spread ≥ price)."""
    market = get_market()
    n_mats = int(np.sum(np.asarray(market.maturities) <= maturity + 1e-12))
    n_ok = len(hedge_universe(market, maturity))
    return n_ok, n_mats * int(np.asarray(market.strikes).size) - n_ok


# --- controls and universe -------------------------------------------------------


_MODE_HELP = (
    "Appariement des buckets\u202f: moindres carrés bornés sur les buckets de vega de "
    "la note, puis le sous-jacent neutralise le delta. Variance minimale\u202f: "
    "régression du payoff de la note sur ceux des vanilles et du sous-jacent, "
    f"sur {fr_num(BACKTEST_N_PATHS, 0)} trajectoires d’une graine dédiée. "
    "Construction manuelle\u202f: vous choisissez les vanilles et leurs quantités."
)


@st.cache_data(show_spinner=False, max_entries=64)
def _manual(
    key: str, _ts: TermSheet, _sens: Sensitivities, model: str, manual: ManualInputs
) -> HedgePortfolio:
    """The hand-built hedge, memoised on the sheet, the model and the legs."""
    del key
    return backtest.manual_hedge(
        _ts,
        get_market(),
        model,
        manual.legs,
        neutralize_delta=manual.neutralize_delta,
        underlying_qty=manual.underlying_qty,
        sens=_sens,
    )


def _seed_from_optimiser(
    measure: MeasureResult, ridge: float, cost: float, max_n: int
) -> None:
    """« Partir de l’optimiseur »: load the bucket-matching book as legs."""
    if not st.session_state.pop(SEED_KEY, False):
        return
    ts, model, sens = measure.term_sheet, measure.model, measure.sens
    key = fingerprint(ts, model, measure.eps, sens.bucket_vega)
    hp, _ = _hedge(key, ts, sens, model, "buckets", ridge, cost, max_n)
    set_legs(legs_from_portfolio(hp, get_market()))


def _optimiser_sliders(mode: str, ts: TermSheet | None) -> tuple[float, float, int]:
    """Render the three optimiser sliders and the tradeable universe note."""
    ridge = st.select_slider(
        "Ridge",
        options=list(RIDGES),
        value=HEDGE_RIDGE,
        format_func=lambda v: "0" if v == 0 else f"10{_sup(v)}",
        key=_KEY + "ridge",
        help="Pénalité sur la taille de chaque position, mesurée en vega. Elle "
        "rend le problème bien posé sur les modèles à smile 2D (Heston, Merton, "
        "Bates, Heston-Nandi), où les buckets n’ont que quelques directions.",
    )
    cost = st.select_slider(
        "Poids du coût",
        options=list(COST_WEIGHTS),
        value=HEDGE_COST_WEIGHT,
        format_func=lambda v: fr_trim(v, 2),
        key=_KEY + "cost_weight",
        disabled=mode == "variance",
        help="Appariement des buckets seulement. Pénalité quadratique sur le "
        "coût total en demi-fourchette, (Σ h·|q| / "
        f"({fr_num(HEDGE_COST_VOL_REF, 2)}·‖t‖₁))². À 1, une couverture dont "
        "le coût égale le P&L de la note pour un choc de 3 points de vol pèse "
        "autant que ne pas couvrir.",
    )
    max_n = st.slider(
        "Options au plus",
        1,
        MAX_OPTIONS,
        HEDGE_MAX_INSTRUMENTS,
        key=_KEY + "max_instruments",
        help="Plafond du nombre d’options. Le sous-jacent ne compte pas.",
    )
    if ts is not None:
        _universe_note(ts)
    return float(ridge), float(cost), int(max_n)


def _controls(
    measure: MeasureResult | None,
) -> tuple[str, float, float, int, ManualInputs | None]:
    """Hedge settings, in the sidebar panel « Couvrir »."""
    ts = measure.term_sheet if measure is not None else None
    with panel("hedge"):
        mode = st.radio(
            "Mode de couverture",
            list(ALL_MODE_LABELS),
            format_func=ALL_MODE_LABELS.__getitem__,
            captions=list(_MODE_CAPTIONS),
            key=_KEY + "mode",
            help=_MODE_HELP,
        )
        manual = None
        if mode == "manual":
            seed_ridge = float(st.session_state.get(_KEY + "ridge", HEDGE_RIDGE))
            seed_cost = float(
                st.session_state.get(_KEY + "cost_weight", HEDGE_COST_WEIGHT)
            )
            seed_max = int(
                st.session_state.get(_KEY + "max_instruments", HEDGE_MAX_INSTRUMENTS)
            )
            if measure is not None:
                _seed_from_optimiser(measure, seed_ridge, seed_cost, seed_max)
            legs, neutral, underlying = leg_builder(
                get_market(),
                ts.maturity if ts is not None else None,
                ki_barrier=ts.ki_barrier if ts is not None else 0.0,
                quote=(
                    leg_quote(measure.term_sheet, measure.model, measure.sens)
                    if measure is not None
                    else None
                ),
            )
            manual = ManualInputs(legs, neutral, underlying)
            with st.expander("Réglages de l’optimiseur", expanded=False):
                ridge, cost, max_n = _optimiser_sliders(str(mode), ts)
        else:
            with st.container(key="rep_hedge_cfg_optim"):
                st.markdown(
                    '<div class="rep-cfg-head">'
                    '<span class="rep-cfg-title">Réglages de l’optimiseur</span>'
                    "</div>",
                    unsafe_allow_html=True,
                )
                ridge, cost, max_n = _optimiser_sliders(str(mode), ts)
    return str(mode), ridge, cost, max_n, manual


def _sup(value: float) -> str:
    return str(round(np.log10(value))).translate(
        str.maketrans("-0123456789", "⁻⁰¹²³⁴⁵⁶⁷⁸⁹")
    )


def _universe_note(ts: TermSheet) -> None:
    """The tradeable universe, one line under the optimiser settings."""
    n_ok, n_out = _universe(ts.maturity)
    market = get_market()
    k = 100.0 * np.asarray(market.strikes) / market.spot
    panel_note(
        f"Univers\u202f: {fr_num(n_ok, 0)} vanilles hors de la monnaie, strikes de "
        f"{fr_num(k.min(), 0)} à {fr_num(k.max(), 0)}{NNBSP}%, échéance au plus "
        f"{fr_years(ts.maturity)}. {fr_num(n_out, 0)} cotations exclues "
        "(demi-fourchette ≥ prix)."
    )


# --- hedge result ------------------------------------------------------------------


def _stats(result: HedgeResult, sens: Sensitivities | None = None) -> None:
    """The four key figures of the hedge on one line, the bridge under them."""
    hp = result.portfolio
    ts = result.term_sheet
    market = get_market()
    cost_scale = 100.0 / float(ts.notional)
    cost_pct = cost_scale * float(hp.cost)
    spot_pct = cost_scale * float(market.spot)
    red = residual_reduction(result.before, result.after)
    n_active = int(
        np.count_nonzero(
            np.abs(np.asarray(hp.quantities, dtype=np.float64)) > HEDGE_QTY_ZERO_TOL
        )
    )
    if result.mode == "manual":
        options = Stat(
            "Options",
            f"{n_active}",
            "Jambes actives de la couverture construite à la main.",
        )
    else:
        options = Stat(
            "Options retenues",
            f"{n_active} sur {result.max_instruments}",
            "Options gardées par l’optimiseur, sous le plafond.",
        )
    unit = "unité" if abs(hp.underlying_qty) == 1.0 else "unités"
    delta_help = (
        "Unités de sous-jacent achetées (positif) ou vendues. Une unité vaut "
        f"{fr_trim(spot_pct, 2)}{NNBSP}% du nominal."
    )
    if result.model in _RECALIBRATED_DELTA_MODELS:
        delta_help += (
            f" Sous {result.model}, le sous-jacent neutralise le delta à "
            "paramètres figés (∂V/∂S), distinct du delta total recalibré "
            "affiché dans Mesurer tant que le vega par bucket reste ouvert."
        )
    stat_strip(
        [
            options,
            Stat(
                "Sous-jacent",
                f"{fr_signed(hp.underlying_qty, 3)} {unit}",
                delta_help,
            ),
            Stat(
                "Coût de mise en place",
                f"{fr_num(cost_pct, 3)}{NNBSP}%",
                "Σ demi-fourchette × |quantité| des options, en\u202f% du nominal.",
            ),
            Stat(
                "Réduction du résidu",
                fr_pct(red, 0),
                "1 − ‖buckets après‖ / ‖buckets de la note‖, buckets de vega du "
                f"modèle {result.model}.",
                "loss" if red <= -0.005 else "neutral",
            ),
        ]
    )
    st.caption(bridge_text(red))
    if (
        sens is not None
        and result.model in _RECALIBRATED_DELTA_MODELS
        and n_active == 0
        and abs(hp.underlying_qty) > HEDGE_QTY_ZERO_TOL
    ):
        tab3_delta = (
            cost_scale * (float(market.spot) / 100.0) * float(sens.greeks["delta"])
        )
        tab4_delta = (
            cost_scale * (float(market.spot) / 100.0) * float(hp.underlying_qty)
        )
        if abs(tab3_delta - tab4_delta) >= 0.02:
            sign = note_sign()
            st.caption(
                f"Régime de delta sous {result.model}{NNBSP}: l’onglet Mesurer "
                f"affiche le delta total recalibré ({fr_signed(sign * tab3_delta, 3)}"
                f"{NNBSP}%/pt), tandis que Couvrir neutralise le delta à paramètres "
                f"figés ({fr_signed(sign * tab4_delta, 3)}{NNBSP}%/pt). Les deux "
                "se rejoignent une fois les buckets de vega couverts."
            )


def bridge_text(reduction: float) -> str:
    """The bridge to Backtester under the stat strip and its « Réduction du résidu »."""
    if math.isfinite(reduction) and reduction >= 0.005:
        share = fr_pct(reduction, 0)
        if share != f"0{NNBSP}%":
            return (
                f"La couverture retire {share} du vega par bucket à t = 0. Ce n’est pas "
                f"{share} du risque sur la vie de la note\u202f: le Backtester le montre."
            )
    if math.isfinite(reduction) and reduction <= -0.005:
        extra = fr_pct(-reduction, 0)
        if extra != f"0{NNBSP}%":
            return (
                f"La couverture augmente le résiduel de vega par bucket de {extra} "
                "à t = 0. Le Backtester montre le risque de la note sur toute sa vie."
            )
    return (
        "La couverture ne retire aucun vega par bucket à t = 0. Le Backtester "
        "montre le risque de la note sur toute sa vie."
    )


def bucket_layout(buckets: np.ndarray) -> str:
    """Layout key of the bucket charts: 2D grid (Heston), 1D intervals (GBM),
    or single parallel vega (NGARCH-Q)."""
    if np.size(buckets) == 1:
        return "parallel"
    return "Heston" if np.ndim(buckets) == 2 else "GBM"


def _stepwise_chart(result: HedgeResult, steps: tuple[HedgeStep, ...]) -> str:
    """Chart 1: stepwise vega build-up and residual evolution (3D default on 2D grids)."""
    ts, market = result.term_sheet, get_market()
    sign = note_sign()
    layout = bucket_layout(result.before)
    view = RELIEF if layout == "Heston" else STEPWISE
    if layout == "Heston":
        with st.expander("⚙️ Paramètres d’affichage des buckets", expanded=False):
            view = stepwise_bucket_view(_KEY + "bucket_view")

    if layout == "Heston" and view == RELIEF:
        fig = stepwise_surface_figure(
            steps,
            market,
            sign=sign,
            show_challenge_target=result.mode == "manual",
            notional=ts.notional,
        )
    elif layout == "Heston" and view == MAP:
        fig = stepwise_heatmap_figure(
            steps,
            result.bucket_se,
            market,
            ts.maturity,
            sign=sign,
            notional=ts.notional,
        )
    else:
        fig = stepwise_figure(
            steps,
            market,
            ts.maturity,
            layout,
            sign=sign,
            sign_text=sign_label(),
            show_challenge_target=result.mode == "manual",
            notional=ts.notional,
        )

    plot_chart(
        fig,
        key=_KEY + "buckets_chart",
        example=stepwise_example(steps),
        **viz.STREAMLIT_CHART_KWARGS,
    )
    table_view(stepwise_table(steps), formats=STEPWISE_FORMATS)
    order_note = (
        "En mode manuel, les étapes suivent l’ordre d’ajout de vos positions."
        if result.mode == "manual"
        else "En mode optimiseur, les positions sont classées par réduction "
        "marginale décroissante du résiduel."
    )
    sign_rule = (
        "Résiduel = note + book (les jambes gardent leur signe réel pour le desk)."
        if sign < 0.0
        else "Résiduel = note − book (le book réplique la note)."
    )
    st.caption(
        f"Vega par point de vol, en\u202f% du nominal, en {sign_label()}. "
        f"{sign_rule} {order_note}"
        + (
            " En variance minimale, la régression vise le P&L, pas les buckets, "
            "et Backtester l’évalue hors échantillon."
            if result.mode == "variance"
            else ""
        )
    )
    return view


# Compact pixel widths (Streamlit ≥ 1.53 takes an int): « Sous-jacent » fits in
# Type, and Type to Sens stay on screen at 1024 px, sidebar open.
POSITIONS_WIDTHS_PX: dict[str, int] = {
    "Type": 100,
    "Strike (% spot)": 100,
    "Échéance (années)": 120,
    "Quantité": 80,
    "Sens": 60,
    "Prix (%)": 70,
    "Demi-fourchette (%)": 130,
    "Coût (%)": 70,
}


def _positions(
    hp: HedgePortfolio,
    title: str = "Positions",
    *,
    notional: float = 100.0,
) -> None:
    spot = get_market().spot
    table = positions_table(hp, spot, notional=notional)
    st.markdown(f"##### {title}")
    st.dataframe(
        formatted_frame(table, POSITIONS_FORMATS),
        hide_index=True,
        width="stretch",
        column_config={
            col: st.column_config.TextColumn(width=px)
            for col, px in POSITIONS_WIDTHS_PX.items()
        },
    )
    scale = 100.0 / float(notional)
    value = scale * (
        float(hp.quantities @ [i.price for i in hp.instruments])
        + hp.underlying_qty * spot
    )
    st.caption(
        "En\u202f% du nominal. Quantités du desk, quel que soit le point de vue\u202f: "
        "> 0 = achat. Valeur du book au mid "
        f"{fr_signed(value, 2)}{NNBSP}%\u202f: vanilles et sous-jacent ne reproduisent "
        "que la partie optionnelle, pas le zéro-coupon."
    )


@st.cache_data(show_spinner=False, max_entries=32)
def _greeks_diagnostic(
    key: str,
    _ts: TermSheet,
    _hp: HedgePortfolio,
    model: str,
) -> hedge_diagnostics.HedgeGreeksDiagnostic:
    """4-Greek balance at S0 and spot Greek profiles, memoised per portfolio."""
    del key
    return hedge_diagnostics.hedge_greeks_diagnostic(_ts, get_market(), _hp, model)


@st.cache_data(show_spinner=False, max_entries=32)
def _architecture(
    key: str,
    _ts: TermSheet,
    _hp: HedgePortfolio,
    model: str,
    _sens: Sensitivities,
) -> hedge_diagnostics.HedgeArchitecture:
    """K × T book architecture and shield survival calendar."""
    del key
    return hedge_diagnostics.hedge_architecture(_ts, get_market(), _hp, model, _sens)


def _profile_section(
    result: HedgeResult,
    sens: Sensitivities,
    ts_key: str,
    *,
    neutralize_delta: bool,
) -> None:
    """Chart 2: 4-Greek P&L balance at S0 and switchable spot profile."""
    ts, hp = result.term_sheet, result.portfolio
    hp_key = fingerprint(
        ts_key,
        result.model,
        hp.instruments,
        tuple(float(q) for q in hp.quantities),
        float(hp.underlying_qty),
    )
    st.markdown(
        section_header_html("📈", "Bilan des Grecs et profil de couverture selon le spot"),
        unsafe_allow_html=True,
    )
    metric = (
        st.segmented_control(
            "Profil spot affiché",
            list(GREEK_PROFILE_METRICS),
            default=GREEK_PROFILE_METRICS[0],
            key=_KEY + "profile_metric",
            help="Métrique tracée en bas selon le spot (Gamma, Delta, Vega ou "
            "Valeur rebasée). Le bilan des 4 Grecs en S₀ reste affiché en haut.",
        )
        or GREEK_PROFILE_METRICS[0]
    )
    sign = note_sign()
    with st.spinner(f"Bilan des Grecs et profil spot sous {result.model}…"):
        diag = _greeks_diagnostic(hp_key, ts, hp, result.model)
    plot_chart(
        hedge_greeks_profile_figure(diag, ts, metric=metric, sign=sign),
        key=_KEY + "profile_chart",
        example=hedge_greeks_profile_example(diag, metric=metric, sign=sign),
        **viz.STREAMLIT_CHART_KWARGS,
    )
    table_view(hedge_greeks_profile_table(diag), formats=HEDGE_GREEKS_FORMATS)
    parts = [
        (
            f"En haut\u202f: impacts P&L étalons en S₀ (% du nominal, {sign_label()}, "
            "Note + Couverture = Résiduel net). En bas\u202f: profil spot en orientation "
            "réplication (losanges noirs aux strikes du book)."
        )
    ]
    spots = np.asarray(diag.spots_pct, dtype=np.float64)
    if spots.size:
        i100 = int(np.argmin(np.abs(spots - 100.0)))
        nd100 = float(diag.note_delta[i100])
        hd100 = float(diag.hedge_delta[i100])
        res100 = hd100 - nd100
        parts.append(
            f"En S₀, delta résiduel = {fr_signed(res100, 3)}{NNBSP}%/pt "
            f"(couverture {fr_signed(hd100, 3)} contre passif {fr_signed(nd100, 3)})."
        )
        if result.model in _RECALIBRATED_DELTA_MODELS:
            market = get_market()
            tab3_d = (
                (100.0 / float(ts.notional))
                * (float(market.spot) / 100.0)
                * float(sens.greeks["delta"])
            )
            if abs(tab3_d - nd100) >= 0.02:
                parts.append(
                    f"Delta à paramètres figés ({fr_signed(nd100, 3)}{NNBSP}%/pt), "
                    f"contre {fr_signed(tab3_d, 3)}{NNBSP}%/pt en delta total "
                    "recalibré dans Mesurer."
                )
    st.caption(" ".join(parts))
    render_profile_guide(
        ts, neutralize_delta=neutralize_delta, mode=result.mode, metric=metric
    )


def _sweep_weights(
    w: float, *, include_challenge: bool = False
) -> tuple[float, float, tuple[float, ...]]:
    if w > 0.0:
        w0, w1 = w, 2.0 * w
        base = {0.25 * w0, 0.5 * w0, w0, w1, 4.0 * w0}
    else:
        w0, w1 = 0.0, HEDGE_COST_WEIGHT
        base = {0.0, 0.25 * w1, 0.5 * w1, w1, 2.0 * w1, 4.0 * w1}
    if include_challenge:
        base |= {0.25, 0.5, 1.0, 2.0, 4.0, 8.0, 16.0}
    return w0, w1, tuple(sorted(base))


def _cost_frontier(
    result: HedgeResult,
    sens: Sensitivities,
    ts_key: str,
    steps: tuple[HedgeStep, ...],
    *,
    opt_ridge: float,
    opt_cost: float,
    opt_max: int,
) -> None:
    """Chart 3: Book architecture & shield survival (secondary: cost-residual frontier)."""
    st.markdown(
        section_header_html("🗺️", "Architecture du book et survie du bouclier"),
        unsafe_allow_html=True,
    )
    with st.expander("⚙️ Paramètres d’affichage de l’architecture", expanded=False):
        view = (
            st.segmented_control(
                "Vue de l’architecture",
                list(ARCH_VIEWS),
                default=ARCH_VIEWS[0],
                key=_KEY + "arch_view",
                label_visibility="collapsed",
                help="Carte K × T et calendrier de survie par défaut, ou frontière "
                "coût–résidu de l’optimiseur.",
            )
            or ARCH_VIEWS[0]
        )

    ts, hp = result.term_sheet, result.portfolio
    if view == ARCH_VIEWS[0]:
        arch_key = fingerprint(
            ts_key,
            result.model,
            hp.instruments,
            tuple(float(q) for q in hp.quantities),
            float(hp.underlying_qty),
            sens.bucket_vega,
        )
        arch = _architecture(arch_key, ts, hp, result.model, sens)
        plot_chart(
            hedge_architecture_figure(arch, ts, sign=note_sign()),
            key=_KEY + "sweep_chart",
            example=hedge_architecture_example(arch, ts),
            **viz.STREAMLIT_CHART_KWARGS,
        )
        table_view(hedge_architecture_table(arch), formats=HEDGE_ARCH_FORMATS)
        st.caption(
            "À gauche\u202f: positionnement K × T des options actives (taille "
            "proportionnelle au poids en vega, fond discret du vega de la note "
            "sous modèles à smile 2D). À droite\u202f: part du bouclier vega "
            "encore vivante au fil du temps face aux dates clés de la note."
        )
        render_frontier_guide(result.mode, view=view)
        return

    is_manual = result.mode == "manual"
    is_buckets = result.mode == "buckets"
    w_ref = result.cost_weight if is_buckets else opt_cost
    w0, w1, weights = _sweep_weights(w_ref, include_challenge=is_manual)
    cap = CHALLENGE_MAX_OPTIONS if is_manual else opt_max
    ridge = opt_ridge if is_manual else result.ridge
    args = (
        fingerprint(ts_key, result.model, sens.bucket_vega),
        ts,
        sens,
        result.model,
        ridge,
    )
    with st.spinner("Couvertures pour chaque poids du coût…"):
        df = _sweep(*args, cap, weights)
    if is_buckets:
        cost_map = dict(zip(df.cost_weight, df.cost, strict=True))
        reading_line(frontier_reading(w0, w1, float(cost_map[w0]), float(cost_map[w1])))

    book_steps = tuple(
        (s.step, s.cum_cost, s.residual_ratio, s.position_label) for s in steps
    )
    fig = sweep_figure(
        df,
        w0,
        cap,
        book_steps=book_steps,
        show_challenge_zone=is_manual,
        highlight_weights=is_buckets,
    )
    cost_scale = 100.0 / float(ts.notional)
    example = (
        sweep_example(df, w0)
        if is_buckets
        else frontier_book_example(
            df,
            book_cost=cost_scale * float(hp.cost),
            book_residual=float(steps[-1].residual_ratio),
            n_options=max(len(steps) - 1, 0),
            mode=result.mode,
        )
    )
    plot_chart(
        fig,
        key=_KEY + "sweep_chart",
        example=example,
        **viz.STREAMLIT_CHART_KWARGS,
    )
    table_view(sweep_table(df), formats=SWEEP_FORMATS)
    render_frontier_guide(result.mode, view=view)


# --- challenge and corrigé (hand-built mode) --------------------------------------


def _switch_mode(mode: str) -> None:
    """Callback of the mode buttons: set the sidebar radio « Mode de couverture »."""
    st.session_state[_KEY + "mode"] = mode


def _challenge(
    result: HedgeResult, sens: Sensitivities, ts_key: str, ridge: float
) -> None:
    """The challenge box: three criteria checked live, then the corrigé on demand."""
    hp = result.portfolio
    cost_pct = (100.0 / float(result.term_sheet.notional)) * float(hp.cost)
    mine = challenge_checks(result.before, result.after, hp.quantities, cost_pct)
    with st.container(border=True, key="rep_hedge_challenge"):
        lines = [
            "**Défi.** Couvrez la note à la main. Chaque critère se vérifie en direct."
        ]
        lines += [
            f"{'✓' if c.ok else '✗'} {c.label}\u202f: **{c.value}**" for c in mine
        ]
        if all(c.ok for c in mine):
            lines.append(":green[**Défi relevé.**] Le Backtester rejoue votre book.")
        st.markdown("  \n".join(lines))
        shown = bool(st.session_state.get(_CORRIGE_KEY, False))
        left, right = st.columns(2)
        left.button(
            "Optimiser automatiquement",
            key=_KEY + "optimise",
            type="primary",
            on_click=_switch_mode,
            args=("buckets",),
            help="Passe en appariement des buckets\u202f: l’optimiseur construit le book "
            "aux réglages du panneau «\u00a0Couvrir\u00a0».",
            width="stretch",
        )
        right.button(
            "Masquer le corrigé" if shown else "Voir le corrigé",
            key=_KEY + "corrige",
            on_click=lambda: st.session_state.__setitem__(_CORRIGE_KEY, not shown),
            help="Le corrigé est le book de l’optimiseur sous les mêmes contraintes.",
            width="stretch",
        )
        if shown:
            _corrige(result, sens, ts_key, ridge, mine)


def _mode_bar(mode: str) -> None:
    """Compact action bar in optimiser modes to switch back to manual build."""
    label = ALL_MODE_LABELS[mode]
    desc = (
        "L’optimiseur appaire les buckets de vega sous contrainte de coût et de plafond."
        if mode == "buckets"
        else "La régression ajuste les vanilles et le sous-jacent pour minimiser la "
        "variance du P&L."
    )
    with st.container(border=True, key="rep_hedge_mode_bar"):
        left, right = st.columns([3, 1], vertical_alignment="center")
        left.markdown(f"**Mode actif\u202f: {label}.** {desc}")
        right.button(
            "Couvrir à la main",
            key=_KEY + "to_manual",
            on_click=_switch_mode,
            args=("manual",),
            help="Revient à la construction manuelle et à son défi.",
            width="stretch",
        )


def _corrige(
    result: HedgeResult,
    sens: Sensitivities,
    ts_key: str,
    ridge: float,
    mine: tuple[Criterion, ...],
) -> None:
    """The optimiser's book at the challenge's cap, against the student's."""
    ts, model = result.term_sheet, result.model
    with st.spinner("Corrigé\u202f: couvertures de l’optimiseur…"):
        books = _bucket_books(
            fingerprint(ts_key, model, sens.bucket_vega),
            ts,
            sens,
            model,
            ridge,
            CHALLENGE_MAX_OPTIONS,
            CORRIGE_WEIGHTS,
        )
    i = pick_corrige(books, result.before, notional=ts.notional)
    best = books[i]
    after = np.asarray(best.residual_buckets)
    best_cost_pct = (100.0 / float(ts.notional)) * float(best.cost)
    theirs = challenge_checks(result.before, after, best.quantities, best_cost_pct)
    st.dataframe(challenge_table(mine, theirs), hide_index=True, width="stretch")
    lead = (
        f"Corrigé\u202f: appariement des buckets sous {model}, "
        f"{CHALLENGE_MAX_OPTIONS} options au plus, poids du coût "
        f"{fr_num(CORRIGE_WEIGHTS[i], 2)}, le meilleur des "
        f"{len(CORRIGE_WEIGHTS)} poids essayés."
    )
    if all(c.ok for c in theirs):
        st.caption(lead)
    else:
        st.caption(
            f"{lead} Aucun de ces poids ne remplit les trois critères. L’optimiseur "
            "pénalise le coût sans le plafonner, et un book construit à la main "
            "peut faire mieux."
        )
    _positions(best, "Positions du corrigé", notional=ts.notional)


def _empty_basket_note(hp: HedgePortfolio, manual: ManualInputs) -> None:
    """Say what the Backtester replays when the basket holds no option."""
    if np.count_nonzero(hp.quantities):
        return
    if manual.neutralize_delta:
        st.info(
            "Panier vide\u202f: aucune option. Le Backtester rejoue la note sans "
            "couverture en options, avec le seul sous-jacent qui neutralise le delta."
        )
    elif hp.underlying_qty == 0.0:
        st.info("Panier vide\u202f: le Backtester rejoue la note sans couverture.")
    else:
        st.info(
            "Panier vide\u202f: aucune option. Le Backtester rejoue la note couverte "
            "par le seul sous-jacent saisi à la main."
        )


def _theory_section() -> None:
    """Collapsible mathematical references closing the tab."""
    st.markdown(
        section_header_html("📘", "Fondements théoriques de la couverture"),
        unsafe_allow_html=True,
    )
    theory_box("bucket_vega")
    theory_box("hedge_optimization")
    theory_box("static_replication")
    theory_box("delta_hedging")


# --- entry point --------------------------------------------------------------------


def render(state: ReplicationState) -> None:
    """Render the « Couvrir » tab."""
    measure = state.get("measure")
    mode, ridge, cost_weight, max_n, manual = _controls(
        measure if isinstance(measure, MeasureResult) else None
    )
    if not isinstance(measure, MeasureResult):
        st.info("Mesurez d’abord la note dans l’onglet «\u00a0Mesurer\u00a0».")
        return
    recompute = False
    if state.stale_reason("hedge") == "chain":
        render_stale_banner(state, "hedge")
        if not state.chain_ready("measure"):
            verb = "Corrigez" if state.status("measure") == "invalid" else "Recalculez"
            st.info(f"{verb} d’abord l’onglet «\u00a0Mesurer\u00a0», puis revenez ici.")
            return
        if not st.button(
            "Recalculer sur les sensibilités actuelles",
            key=_KEY + "recompute",
            type="primary",
        ):
            return
        recompute = True

    ts, model, sens = measure.term_sheet, measure.model, measure.sens
    ts_key = fingerprint(ts)
    sens_key = fingerprint(ts_key, model, measure.eps, sens.bucket_vega)
    start = time.perf_counter()
    opt_ridge, opt_cost, opt_max = ridge, cost_weight, max_n
    if manual is not None:
        try:
            with st.spinner(f"Buckets de la couverture manuelle sous {model}…"):
                hp = _manual(sens_key, ts, sens, model, manual)
        except ValueError as exc:  # a leg outlives the note
            state.mark_invalid("hedge", [str(exc)])
            st.warning(str(exc))
            return
        after = np.asarray(hp.residual_buckets).reshape(np.shape(sens.bucket_vega))
        ridge, cost_weight, max_n = 0.0, 0.0, len(manual.legs)
    else:
        with st.spinner(f"Optimisation de la couverture sous {model}…"):
            hp, after = _hedge(
                sens_key, ts, sens, model, mode, ridge, cost_weight, max_n
            )
    result = HedgeResult(
        ts,
        model,
        mode,
        ridge,
        cost_weight,
        max_n,
        hp,
        np.asarray(sens.bucket_vega),
        after,
        np.asarray(sens.bucket_se),
    )
    state.put(
        "hedge", result, stage_hash(model, mode, ridge, cost_weight, max_n, manual)
    )
    if recompute:
        st.rerun()
    render_stale_banner(state, "hedge")  # invalid sheet: last valid hedge

    if manual is not None:
        _challenge(result, sens, ts_key, opt_ridge)
        _empty_basket_note(hp, manual)
    else:
        _mode_bar(mode)

    render_hedge_overview(ts)

    steps_key = fingerprint(
        ts_key,
        model,
        mode,
        hp.instruments,
        tuple(float(q) for q in hp.quantities),
    )
    steps = _stepwise(steps_key, ts, sens, hp, model, preserve_order=mode == "manual")

    st.markdown(
        section_header_html("🎯", "Construction pas à pas de la couverture"),
        unsafe_allow_html=True,
    )
    _stats(result, sens)
    active_view = _stepwise_chart(result, steps)
    _positions(result.portfolio, notional=ts.notional)
    render_stepwise_guide(model, mode, view=active_view)

    neutralize_delta = (
        manual.neutralize_delta if manual is not None else (mode != "variance")
    )
    _profile_section(result, sens, ts_key, neutralize_delta=neutralize_delta)
    _cost_frontier(
        result,
        sens,
        ts_key,
        steps,
        opt_ridge=opt_ridge,
        opt_cost=opt_cost,
        opt_max=opt_max,
    )
    _theory_section()
    logger.debug("hedge tab rendered in %.3f s", time.perf_counter() - start)

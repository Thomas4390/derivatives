"""
Onglet « Backtester »
=====================

The book (short note plus the stored hedge of « Couvrir », never rebuilt) is
replayed on ``BACKTEST_N_PATHS`` paths of the hedge's model
(``services.backtest.backtest_with_books``, premium = that model's price):

1. Summary KPI strip of the hedged vs unhedged books (std, VaR/CVaR 99 %,
   risk reduction),
2. 3D stress hero (``tabs/surfaces.py``): synchronized Before / After spot × vol
   stress reliefs, hedged contour view, or isolated shocks,
3. Unified P&L distribution and book-risk synthesis (``charts/backtest_distribution.py``),
   with scatter by final underlying level and called vs non-called split views,
   plus collapsed risk and mean-P&L decomposition tables,
4. Animated single-path replay (``services/replay.py`` & ``charts/replay.py``),
   filtering scenarios to those structurally reachable for the active note,
5. Theory boxes (VaR/CVaR and delta hedging).

Staleness and stage hash
------------------------
Same gate as Couvrir: the « à recalculer » banner after an upstream change,
« Recalculer » only once Couvrir is itself up to date. Backtester is the last
stage, so its ``inputs_hash`` only names the replay model.

Author: Thomas Vaudescal
Created: 2026
"""

from __future__ import annotations

import dataclasses
import time

import numpy as np
import pandas as pd
import streamlit as st

from backend.hedging import HedgePortfolio
from backend.hedging.backtest import _REGRESSION_NOTE, BacktestResult
from backend.utils.constants.replication import BACKTEST_N_PATHS
from backend.utils.logging import get_logger
from streamlit_app.replication.charts import viz
from streamlit_app.replication.charts.backtest import (
    BOOKS_FORMATS,
    RISK_FORMATS,
    SCATTER_FORMATS,
    SPLIT_FORMATS,
    TERMS_FORMATS,
    books_reading,
    risk_table,
    scatter_example,
    scatter_figure,
    scatter_table,
    split_example,
    split_figure,
    split_table,
    tail_change,
    terms_table,
)
from streamlit_app.replication.charts.backtest_distribution import (
    DIST_VIEW_COMBINED,
    DIST_VIEW_SCATTER,
    DIST_VIEW_SPLIT,
    distribution_and_books_example,
    distribution_and_books_figure,
    distribution_and_books_table,
)
from streamlit_app.replication.charts.replay import (
    replay_example,
    replay_figure,
    replay_reading,
    replay_table,
)
from streamlit_app.replication.components.backtest_pedagogy import (
    render_backtest_overview,
    render_distribution_guide,
    render_replay_guide,
    static_hedge_worsening_warning,
)
from streamlit_app.replication.components.chart_help import plot_chart
from streamlit_app.replication.components.format import (
    NNBSP,
    fr_num,
    fr_signed,
    fr_years,
)
from streamlit_app.replication.components.predict import reading_line
from streamlit_app.replication.components.sidebar import panel, panel_note
from streamlit_app.replication.components.stat_strip import Stat, stat_strip
from streamlit_app.replication.components.stepper import render_stale_banner
from streamlit_app.replication.components.table_view import formatted_frame, table_view
from streamlit_app.replication.components.theory import theory_box
from streamlit_app.replication.config.styles import section_header_html
from streamlit_app.replication.services import backtest
from streamlit_app.replication.services.pricing import (
    SERVICE_DEFAULT_PATHS,
    calibrate_models,
    price,
)
from streamlit_app.replication.services.replay import (
    REPLAY_SEARCH_TRIES,
    SCENARIOS,
    Replay,
    find_seed,
    replay,
)
from streamlit_app.replication.services.resources import get_market
from streamlit_app.replication.services.state import ReplicationState, fingerprint
from streamlit_app.replication.services.termsheet import TermSheet
from streamlit_app.replication.tabs import price as price_tab
from streamlit_app.replication.tabs.backtest_studies import (
    book_summary_card,
    stress_controls_card,
)
from streamlit_app.replication.tabs.hedge import ALL_MODE_LABELS, HedgeResult
from streamlit_app.replication.tabs.surfaces import stress_surface_section

logger = get_logger(__name__)

__all__ = [
    "CALLED_OPTIONS",
    "MATRIX_OPTIONS",
    "BacktestTabResult",
    "called_answer",
    "called_why",
    "matrix_answer",
    "matrix_why",
    "render",
    "stage_hash",
    "tail_warning",
]

_KEY = "backtest_"
CALLED_OPTIONS: tuple[str, ...] = ("Oui, elle le réduit", "Non, elle l’augmente")
MATRIX_OPTIONS: tuple[str, ...] = ("Mieux", "Moins bien")


@dataclasses.dataclass(frozen=True, eq=False)
class BacktestTabResult:
    """Value stored for the « backtest » stage."""

    term_sheet: TermSheet
    model: str
    portfolio: HedgePortfolio
    result: BacktestResult
    split: pd.DataFrame


def stage_hash(model: str) -> str:
    """What the stage depends on locally: the replay model (= the hedge's)."""
    return fingerprint("backtest", model)


def called_answer(split: pd.DataFrame) -> str:
    """Option of ``CALLED_OPTIONS`` matching the split on the called paths."""
    row = split.set_index("subset").loc["called"]
    return CALLED_OPTIONS[0 if row.std_hedged < row.std_unhedged else 1]


def called_why(split: pd.DataFrame, answer: str, *, notional: float = 100.0) -> str:
    """« Pourquoi » of the call card: the note dies at the call, the vanillas do
    not, with the std of each group of paths. True for either answer."""
    scale = 100.0 / float(notional) if float(notional) > 0.0 else 1.0
    s = split.set_index("subset")
    c, n = s.loc["called"], s.loc["not_called"]
    head = (
        "La note s’éteint au rappel, les vanilles non. Le desk garde une position "
        "nue jusqu’à leur échéance"
    )
    if answer == CALLED_OPTIONS[1]:
        head += ", et cette position ajoute du risque."
    else:
        head += (
            ". Ici, le risque que les vanilles retirent avant le rappel l’emporte "
            "sur celui qu’elles ajoutent après."
        )
    text = (
        f"{head} Écart type sur les trajectoires rappelées : "
        f"{fr_num(scale * c.std_hedged, 1)} couvert contre "
        f"{fr_num(scale * c.std_unhedged, 1)} non couvert."
    )
    if np.isfinite(n.std_hedged):
        text += (
            f" Non rappelées : {fr_num(scale * n.std_hedged, 1)} contre "
            f"{fr_num(scale * n.std_unhedged, 1)}."
        )
    return text


_PAIR = ("Heston", "GBM")


def _matrix_pair(matrix: pd.DataFrame) -> tuple[str, str]:
    """``(world, other)`` the reading compares: Heston against the GBM hedge
    for the two-model pair, else the last world against its best other hedge
    (itself when it is the only model)."""
    if set(matrix.columns) == set(_PAIR):
        return _PAIR
    world = str(matrix.columns[-1])
    others = matrix[world].drop(world)
    return world, str(others.idxmin()) if others.size else world


def matrix_answer(matrix: pd.DataFrame) -> str:
    """``MATRIX_OPTIONS[0]`` when the other hedge of ``_matrix_pair`` beats the
    world's own hedge in that world, else ``MATRIX_OPTIONS[1]``."""
    world, other = _matrix_pair(matrix)
    better = matrix.loc[other, world] < matrix.loc[world, world]
    return MATRIX_OPTIONS[0 if better else 1]


def _diagonal_why(matrix: pd.DataFrame, answer: str) -> str:
    """Reading of any models: the worlds whose own hedge wins (the diagonal
    against the rest), then the pair of ``_matrix_pair`` in numbers."""
    world, other = _matrix_pair(matrix)
    if other == world:
        return (
            f"Un seul modèle choisi{NNBSP}: la couverture {world} rejouée dans son "
            f"propre monde a un écart type de {fr_num(matrix.loc[world, world], 2)}"
            f"{NNBSP}% du nominal, sans autre couverture à comparer."
        )
    n = len(matrix.columns)
    wins = sum(matrix.loc[c, c] <= matrix[c].min() + 1e-12 for c in matrix.columns)
    count = (
        "dans aucun monde"
        if wins == 0
        else f"dans {wins} monde{'s' if wins > 1 else ''} sur {n}"
    )
    head = (
        "Une couverture calibrée dans un monde rate les dynamiques des autres"
        f"{NNBSP}: la couverture construite avec le bon modèle l’emporte {count}."
    )
    stds = (
        f"écart type {fr_num(matrix.loc[other, world], 2)} pour la couverture "
        f"{other} contre {fr_num(matrix.loc[world, world], 2)} pour la couverture "
        f"{world}"
    )
    if answer == MATRIX_OPTIONS[1]:
        return f"{head} Dans le monde {world}, {stds}."
    return (
        f"{head} Dans le monde {world}, la couverture {other} l’emporte pourtant"
        f"{NNBSP}: {stds}. Le risque de modèle ne joue pas toujours dans le sens "
        "attendu."
    )


def matrix_why(matrix: pd.DataFrame, answer: str) -> str:
    """« Pourquoi » of the matrix card: a hedge built in one world misses the
    dynamics of the other, with the two stds replayed under Heston. Any other
    set of models than the GBM and Heston pair: the generic reading of
    ``_diagonal_why``."""
    if _matrix_pair(matrix) != _PAIR:
        return _diagonal_why(matrix, answer)
    gbm, heston = matrix.loc["GBM", "Heston"], matrix.loc["Heston", "Heston"]
    head = (
        "Une couverture calibrée dans un monde rate les dynamiques de l’autre : "
        "GBM ignore le skew et la vol de vol que Heston rejoue."
    )
    stds = (
        f"écart type {fr_num(gbm, 2)} pour la couverture GBM contre "
        f"{fr_num(heston, 2)} pour la couverture Heston"
    )
    if answer == MATRIX_OPTIONS[1]:
        return f"{head} Dans le monde Heston, {stds}."
    return (
        f"{head} Sur cette note, la couverture GBM l’emporte pourtant : {stds}. "
        "Le risque de modèle ne joue pas toujours dans le sens attendu."
    )


def tail_warning(res: BacktestResult, callable_note: bool) -> str | None:
    """Text of the box under the histogram when the hedge fattens the 99 % tail.

    It names the fact and points to the split section without giving the
    answer of its card. None when the tail is no worse than unhedged.
    """
    if tail_change(res) is None:
        return None
    scale = 100.0 / float(res.notional) if float(res.notional) > 0.0 else 1.0
    var = scale * (res.var[0.99] - res.unhedged_var[0.99])
    cvar = scale * (res.cvar[0.99] - res.unhedged_cvar[0.99])
    text = (
        f"La queue s’alourdit : VaR 99 % {fr_signed(var, 2)} pt et "
        f"CVaR 99 % {fr_signed(cvar, 2)} pt contre le book non couvert. "
        "L’écart type ne résume pas les pertes extrêmes."
    )
    if callable_note:
        text += (
            " La vue «\u00a0Rappelées vs non rappelées\u00a0» et le book "
            "débouclé au rappel montrent d’où vient cette queue."
        )
    return text


def _cached_note_price(
    state: ReplicationState, ts: TermSheet, ts_key: str, model: str
) -> float:
    """Reuse the Pricer tab's stored price when valid for ``(ts, model)``, else memoise."""
    pr = state.get("price")
    if (
        isinstance(pr, price_tab.PricerResult)
        and state.status("price") != "invalid"
        and pr.term_sheet == ts
        and model in pr.results
    ):
        return float(pr.results[model].price)
    return float(price_tab._price(ts_key, ts, model, SERVICE_DEFAULT_PATHS, ()).price)


@st.cache_data(show_spinner=False, max_entries=32)
def _backtest(
    key: str,
    _ts: TermSheet,
    _hp: HedgePortfolio,
    model: str,
    note_price: float | None = None,
) -> BacktestResult:
    """The replay, memoised on the sheet, the model and the hedge's content."""
    del key
    return backtest.run_backtest(_ts, get_market(), _hp, model, note_price=note_price)


@st.cache_data(show_spinner=False, max_entries=32)
def _backtest_and_books(
    key: str,
    _ts: TermSheet,
    _hp: HedgePortfolio,
    model: str,
    note_price: float | None = None,
) -> tuple[BacktestResult, backtest.ThreeBooks]:
    """Both held ``BacktestResult`` and ``ThreeBooks`` in one cached simulation."""
    del key
    return backtest.backtest_with_books(
        _ts, get_market(), _hp, model, note_price=note_price
    )


def _pct(value: float, decimals: int = 1) -> str:
    return f"{fr_num(value, decimals)}{NNBSP}%"


# --- sections ------------------------------------------------------------------------


def _book_caption(hedge: HedgeResult) -> None:
    hp = hedge.portfolio
    fit = ", hors échantillon" if hedge.mode == "variance" else ""
    st.caption(
        f"Book rejoué sous {hedge.model} : note vendue plus couverture "
        f"({ALL_MODE_LABELS[hedge.mode].lower()}{fit}, {len(hp.instruments)} options), "
        f"{fr_num(BACKTEST_N_PATHS, 0)} trajectoires. P&L actualisé à t = 0, en % "
        "du nominal."
    )


def _books_strip(books: backtest.ThreeBooks, notional: float = 100.0) -> None:
    """Five summary KPIs of the hedged vs unhedged books on one strip."""
    scale = 100.0 / float(notional) if float(notional) > 0.0 else 1.0
    unh, held, unw = (books.stats.loc[b] for b in backtest.BOOKS)
    show_unwound = bool(np.any(books.called)) or any(
        abs(float(held[c]) - float(unw[c])) > 1e-9
        for c in ("mean", "std", "var_99", "cvar_99")
        if c in books.stats.columns
    )
    red = (
        0.0
        if float(unh["std"]) == 0.0
        else 1.0 - float(held["std"]) / float(unh["std"])
    )
    whole = round(100.0 * red)
    red_str = f"0{NNBSP}%" if whole == 0 else f"{fr_signed(float(whole), 0)}{NNBSP}%"
    red_tone = "gain" if whole > 0 else ("loss" if whole < 0 else "neutral")
    red_noun = "Baisse" if red >= 0 else "Hausse"
    var_val = scale * float(held.var_99)
    cvar_val = scale * float(held.cvar_99)
    var_tone = "loss" if var_val > 0.0 else ("gain" if var_val < 0.0 else "neutral")
    cvar_tone = "loss" if cvar_val > 0.0 else ("gain" if cvar_val < 0.0 else "neutral")
    unw_std_txt = (
        f", statique débouclé au rappel{NNBSP}: {_pct(scale * float(unw['std']))}"
        if show_unwound
        else ""
    )
    unw_var_txt = (
        f", statique débouclé au rappel{NNBSP}: {_pct(scale * float(unw.var_99))}"
        if show_unwound
        else ""
    )
    unw_cvar_txt = (
        f", statique débouclé au rappel{NNBSP}: {_pct(scale * float(unw.cvar_99))}"
        if show_unwound
        else ""
    )
    unw_red_txt = (
        f", contre {_pct(scale * float(unw['std']))} en statique débouclé au rappel"
        if show_unwound
        else ""
    )
    stat_strip(
        [
            Stat(
                "Écart type couvert",
                _pct(scale * float(held["std"])),
                f"Statique tenu{NNBSP}: {_pct(scale * float(held['std']))}{unw_std_txt}, "
                f"non couvert{NNBSP}: {_pct(scale * float(unh['std']))}.",
            ),
            Stat(
                "Écart type non couvert",
                _pct(scale * float(unh["std"])),
                f"Note vendue seule, sans couverture (écart type "
                f"{_pct(scale * float(unh['std']))} contre {_pct(scale * float(held['std']))} "
                "en statique tenu).",
            ),
            Stat(
                f"VaR 99{NNBSP}% couverte",
                _pct(var_val),
                f"Statique tenu{NNBSP}: {_pct(var_val)}{unw_var_txt}, "
                f"non couvert{NNBSP}: {_pct(scale * float(unh.var_99))}.",
                var_tone,
            ),
            Stat(
                f"CVaR 99{NNBSP}% couverte",
                _pct(cvar_val),
                f"Statique tenu{NNBSP}: {_pct(cvar_val)}{unw_cvar_txt}, "
                f"non couvert{NNBSP}: {_pct(scale * float(unh.cvar_99))}.",
                cvar_tone,
            ),
            Stat(
                "Réduction du risque",
                red_str,
                f"{red_noun} de l’écart type du statique tenu ({_pct(scale * float(held['std']))}) "
                f"face au non couvert ({_pct(scale * float(unh['std']))}){unw_red_txt}.",
                red_tone,
            ),
        ]
    )


def _distribution_section(
    books: backtest.ThreeBooks,
    res: BacktestResult,
    split: pd.DataFrame,
    ts: TermSheet,
    hp: HedgePortfolio,
    model: str,
    mode: str,
    callable_note: bool,
) -> None:
    """Chart 2: unified P&L distribution & 3-book risk + scatter / split views."""
    st.markdown(
        section_header_html("📊", "Distribution du résultat et risque de queue"),
        unsafe_allow_html=True,
    )
    options = (
        [DIST_VIEW_COMBINED, DIST_VIEW_SCATTER, DIST_VIEW_SPLIT]
        if callable_note
        else [DIST_VIEW_COMBINED, DIST_VIEW_SCATTER]
    )
    dist_key = _KEY + "dist_view"
    if dist_key in st.session_state and st.session_state[dist_key] not in options:
        st.session_state[dist_key] = DIST_VIEW_COMBINED
    with st.expander("⚙️ Paramètres d’affichage de la distribution", expanded=False):
        dist_kwargs: dict[str, object] = {
            "key": dist_key,
            "label_visibility": "collapsed",
            "help": (
                "Distribution logarithmique + synthèse des 3 books par défaut, "
                "nuage selon le spot final ou partage rappelées vs non rappelées."
            ),
        }
        if dist_key not in st.session_state:
            dist_kwargs["default"] = DIST_VIEW_COMBINED
        view = str(
            st.segmented_control("Vue de la distribution", options, **dist_kwargs)
            or DIST_VIEW_COMBINED
        )

    if view == DIST_VIEW_COMBINED:
        fig = distribution_and_books_figure(res, books, model)
        example = distribution_and_books_example(res, books)
        table = distribution_and_books_table(books)
        formats = BOOKS_FORMATS
    elif view == DIST_VIEW_SCATTER:
        fig = scatter_figure(res, ts, model)
        example = scatter_example(res, ts)
        table = scatter_table(res, ts)
        formats = SCATTER_FORMATS
    else:
        fig = split_figure(split, notional=ts.notional)
        example = split_example(split, notional=ts.notional)
        table = split_table(split, notional=ts.notional)
        formats = SPLIT_FORMATS

    plot_chart(
        fig,
        key=_KEY + "hist_chart",
        example=example,
        **viz.STREAMLIT_CHART_KWARGS,
    )
    if view == DIST_VIEW_SPLIT:
        reading_line(called_why(split, called_answer(split), notional=ts.notional))
    elif view == DIST_VIEW_SCATTER:
        reading_line(
            "Chaque point place une trajectoire selon le niveau final du sous-jacent"
            f"{NNBSP}: les écarts loin de zéro révèlent les zones où la couverture "
            "statique décroche de la note."
        )
    else:
        reading_line(
            books_reading(
                books.stats, callable_note=callable_note, notional=ts.notional
            )
        )
    if view == DIST_VIEW_COMBINED:
        warning = tail_warning(res, callable_note)
        if warning is not None:
            st.warning(warning)
        mismatch_warn = static_hedge_worsening_warning(res, hp, ts, mode)
        if mismatch_warn is not None:
            st.warning(mismatch_warn)
        if callable_note and "régression" in books.message:
            st.info(_REGRESSION_NOTE.strip())
    gain = None
    if callable_note:
        mean = books.stats["mean"]
        gain = float(mean["unwound"] - mean["held"])
    with st.expander("Voir les données et tableaux détaillés", expanded=False):
        t_view, t_risk, t_terms = st.tabs(
            [
                "Données de la vue",
                "Tableau de risque détaillé",
                "Décomposition du P&L moyen",
            ]
        )
        with t_view:
            st.dataframe(
                formatted_frame(table, formats), hide_index=True, width="stretch"
            )
        with t_risk:
            st.dataframe(
                formatted_frame(risk_table(res), RISK_FORMATS),
                hide_index=True,
                width="stretch",
            )
        with t_terms:
            st.dataframe(
                formatted_frame(terms_table(res, gain), TERMS_FORMATS),
                hide_index=True,
                width="stretch",
            )

    render_distribution_guide(ts, callable_note)


@st.cache_data(show_spinner=False, max_entries=64)
def _replay_seed(
    key: str, _ts: TermSheet, model: str, scenario: str, start: int
) -> int | None:
    """First seed from ``start`` whose path produces ``scenario``, memoised."""
    del key
    market = get_market()
    return find_seed(
        _ts, market, calibrate_models(market, _ts.maturity)[model], scenario, start
    )


@st.cache_data(show_spinner=False, max_entries=16)
def _replay(
    key: str,
    _ts: TermSheet,
    _hp: HedgePortfolio,
    model: str,
    seed: int,
    note_price: float | None = None,
) -> Replay:
    """One replayed path, memoised on the sheet, the model, the hedge and the seed."""
    del key
    market = get_market()
    m = calibrate_models(market, _ts.maturity)[model]
    premium = note_price if note_price is not None else price(_ts, market, model).price
    return replay(_ts, market, m, _hp, premium, seed)


def _replay_section(
    ts: TermSheet,
    hp: HedgePortfolio,
    model: str,
    ts_key: str,
    hedge_key: str,
    callable_note: bool,
    note_price: float | None = None,
) -> None:
    """Chart 3: one path of the hedged book, animated, with inline scenario pills."""
    st.markdown(
        section_header_html("🎬", "Vivre la note\u202f: une trajectoire"),
        unsafe_allow_html=True,
    )
    if ts.kind == "capital_protected":
        sc_options = [SCENARIOS[0], SCENARIOS[3]]
    elif ts.kind == "reverse_convertible":
        sc_options = [SCENARIOS[0], SCENARIOS[2], SCENARIOS[3]]
    else:
        sc_options = list(SCENARIOS)
    sc_key = _KEY + "replay_scenario"
    if sc_key in st.session_state and st.session_state[sc_key] not in sc_options:
        st.session_state[sc_key] = sc_options[0]
    c_sc, c_btn = st.columns([3.2, 1.3], vertical_alignment="bottom")
    with c_sc:
        scenario = str(
            st.radio(
                "Scénario rejoué",
                sc_options,
                horizontal=True,
                key=_KEY + "replay_scenario",
                help="Choisissez un type de parcours pour comparer statique et delta-hedging.",
            )
        )
    with c_btn:
        other = st.button(
            "↻ Autre trajectoire",
            key=_KEY + "replay_other",
            width="stretch",
        )
    starts = st.session_state.setdefault(_KEY + "replay_starts", {})
    seed_key = ts_key + model
    if st.session_state.get(_KEY + "replay_starts_key") != seed_key:
        starts.clear()
        st.session_state[_KEY + "replay_starts_key"] = seed_key
    start = int(starts.get(scenario, 0))
    seed = _replay_seed(seed_key, ts, model, scenario, start)
    if other and seed is not None:
        seed = _replay_seed(seed_key, ts, model, scenario, seed + 1)
        if seed is None:  # past the search window: back to the first path
            seed = _replay_seed(seed_key, ts, model, scenario, 0)
        starts[scenario] = 0 if seed is None else seed
    if seed is None:
        st.caption(
            f"Aucune des {fr_num(REPLAY_SEARCH_TRIES, 0)} trajectoires cherchées ne "
            f"donne le scénario «\u00a0{scenario}\u00a0» sur cette note."
        )
        return
    with st.spinner("Rejeu d’une trajectoire…"):
        res = _replay(hedge_key, ts, hp, model, seed, note_price)
    scale = 100.0 / float(ts.notional)
    plot_chart(
        replay_figure(res, ts),
        key=_KEY + "replay_chart",
        example=replay_example(res),
        **viz.STREAMLIT_CHART_KWARGS,
    )
    stat_strip(
        [
            Stat("Fin de la note", fr_years(round(res.stop_time, 2))),
            Stat(
                "P&L non couvert",
                f"{fr_signed(scale * res.pnl_unhedged[-1], 1)}{NNBSP}%",
                "P&L final du desk vendeur de la note, actualisé, en pourcentage du nominal.",
            ),
            Stat(
                "P&L statique",
                f"{fr_signed(scale * res.pnl_static[-1], 1)}{NNBSP}%",
                "Note vendue plus la couverture de «\u00a0Couvrir\u00a0», tenue "
                "jusqu’à l’échéance des vanilles.",
            ),
            Stat(
                "P&L statique + delta",
                f"{fr_signed(scale * res.pnl_dynamic[-1], 1)}{NNBSP}%",
                "Le même book, plus le sous-jacent rebalancé en delta à chaque "
                "image, vanilles revendues au rappel.",
            ),
        ]
    )
    reading_line(replay_reading(res))
    table_view(replay_table(res))
    render_replay_guide(ts, callable_note)


# --- entry point --------------------------------------------------------------------


def render(state: ReplicationState) -> None:
    """Render the « Backtester » tab (3 pedagogical charts, 3D stress hero first)."""
    hedge = state.get("hedge")
    active_model = hedge.model if isinstance(hedge, HedgeResult) else "GBM"
    with panel("backtest"):
        if isinstance(hedge, HedgeResult):
            cost_pct = 100.0 * hedge.portfolio.cost / float(hedge.term_sheet.notional)
            book_summary_card(
                hedge.model,
                ALL_MODE_LABELS[hedge.mode],
                len(hedge.portfolio.instruments),
                cost_pct,
                underlying_qty=float(hedge.portfolio.underlying_qty),
            )
        else:
            panel_note(
                "La couverture rejouée se règle dans l’onglet «\u00a0Couvrir\u00a0»."
            )
        shocks = stress_controls_card(active_model)
    st.markdown(
        section_header_html("📉", "Rejouer le book couvert"),
        unsafe_allow_html=True,
    )
    if not isinstance(hedge, HedgeResult):
        st.info("Couvrez d’abord la note dans l’onglet «\u00a0Couvrir\u00a0».")
        return
    recompute = False
    if state.stale_reason("backtest") == "chain":
        render_stale_banner(state, "backtest")
        if not state.chain_ready("hedge"):
            verb = "Corrigez" if state.status("hedge") == "invalid" else "Recalculez"
            st.info(f"{verb} d’abord l’onglet «\u00a0Couvrir\u00a0», puis revenez ici.")
            return
        if not st.button(
            "Recalculer sur la couverture actuelle",
            key=_KEY + "recompute",
            type="primary",
        ):
            return
        recompute = True

    ts, model, hp = hedge.term_sheet, hedge.model, hedge.portfolio
    ts_key = fingerprint(ts)
    hedge_key = fingerprint(ts, model, hp)
    premium = _cached_note_price(state, ts, ts_key, model)
    start = time.perf_counter()
    with st.spinner(f"Rejeu du book sur {fr_num(BACKTEST_N_PATHS, 0)} trajectoires…"):
        res, books = _backtest_and_books(hedge_key, ts, hp, model, premium)
    split = backtest.split_by_call(res)
    state.put(
        "backtest", BacktestTabResult(ts, model, hp, res, split), stage_hash(model)
    )
    if recompute:
        st.rerun()
    render_stale_banner(state, "backtest")  # invalid sheet: last valid replay
    callable_note = bool(split.set_index("subset").loc["called", "share"] > 0.0)
    _book_caption(hedge)
    render_backtest_overview(ts)
    _books_strip(books, notional=ts.notional)
    stress_surface_section(ts, hp, model, hedge_key, ts_key=ts_key, shocks=shocks)
    _distribution_section(books, res, split, ts, hp, model, hedge.mode, callable_note)
    _replay_section(ts, hp, model, ts_key, hedge_key, callable_note, note_price=premium)
    st.markdown(
        section_header_html("📘", "Fondements théoriques du backtest"),
        unsafe_allow_html=True,
    )
    theory_box("var_cvar")
    theory_box("delta_hedging")
    logger.debug("backtest tab rendered in %.3f s", time.perf_counter() - start)

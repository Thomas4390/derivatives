"""
« Comment vit la note », the first section of Structurer
========================================================

From the concrete to the abstract, in three animated figures:

1. the typical path of every outcome on one time axis, with what the
   investor has received, then what each outcome means and why it happens
   (``charts.journeys.cases_figure``, ``services.journey_texts.explain``),
2. the first N paths of a pool of 2 000 over time, coloured by outcome
   (``fan_figure``),
3. the decomposed profile under the simulated payoffs, point by point as the
   notes stop (``charts.journey_payoffs.payoff_figure``).

A segmented view selector sits directly above the chart to switch between
the three figures. Figures 2 and 3 also show a collapsed « Paramètres
d’affichage des trajectoires » menu just above them: N, the opacity and
the call stars, plus the P10–P90 envelope on figure 2. Figure 1 draws one
path per outcome and has no display-settings menu.

The pool depends on the term sheet and the model only: N is a display
choice, out of the stage fingerprint, so moving it never marks the later
stages stale.

Author: Thomas Vaudescal
Created: 2026
"""

from __future__ import annotations

import html
from dataclasses import dataclass

import numpy as np
import streamlit as st

from streamlit_app.i18n import t
from streamlit_app.replication.charts import viz
from streamlit_app.replication.charts.journey_payoffs import (
    decomposition_example,
    decomposition_table,
    payoff_example,
    payoff_figure,
)
from streamlit_app.replication.charts.journeys import (
    LEDGER_FORMATS,
    OUTCOME_COLORS,
    Case,
    cases_example,
    cases_figure,
    cases_table,
    fan_example,
    fan_figure,
    fan_table,
)
from streamlit_app.replication.charts.structure import (
    OUTCOME_FORMATS,
    outcome_example,
    outcome_figure,
    outcome_table,
)
from streamlit_app.replication.components.chart_help import plot_chart
from streamlit_app.replication.components.format import fr_num, fr_pct
from streamlit_app.replication.components.pedagogy import (
    render_structure_journeys_guide,
)
from streamlit_app.replication.components.predict import reading_line
from streamlit_app.replication.components.table_view import table_view
from streamlit_app.replication.config.styles import section_header_html
from streamlit_app.replication.services.investor import InvestorView
from streamlit_app.replication.services.journey_texts import Explanation, explain
from streamlit_app.replication.services.journeys import (
    JOURNEY_DEFAULT_N,
    JOURNEY_MIN_N,
    JOURNEY_POOL_SIZE,
    JOURNEY_STEP_N,
    OUTCOMES,
    JourneyPool,
    ledger,
    simulate_pool,
    typical_index,
)
from streamlit_app.replication.services.resources import get_market, get_models
from streamlit_app.replication.services.termsheet import TermSheet, redemption_profile

__all__ = [
    "JOURNEY_VIEWS",
    "N_KEY",
    "journeys_section",
    "n_paths_slider",
    "outcomes_html",
]

_KEY = "structure_journey_"
N_KEY = _KEY + "n"
_PROFILE_LEVELS = np.linspace(0.2, 1.8, 321)
JOURNEY_VIEW_CASES = "Trajectoires types"
JOURNEY_VIEW_FAN = "Faisceau de N chemins"
JOURNEY_VIEW_PAYOFF = "Payoffs simulés et profil"
JOURNEY_VIEW_OUTCOMES = "Probabilités d’issues"
JOURNEY_VIEWS: tuple[str, str, str, str] = (
    JOURNEY_VIEW_CASES,
    JOURNEY_VIEW_FAN,
    JOURNEY_VIEW_PAYOFF,
    JOURNEY_VIEW_OUTCOMES,
)


@st.cache_resource(show_spinner=False, max_entries=8)
def _pool(key: str, _ts: TermSheet, model: str) -> JourneyPool:
    """The pool of the note under ``model``, kept once per (sheet, model).

    A resource, not data: the pool holds 2 000 paths, and ``cache_data`` would
    copy them at every rerun. ``JourneyPool`` is frozen, never mutated.
    """
    del key
    models = get_models(float(_ts.maturity))
    return simulate_pool(_ts, get_market(), models[model], model)


def n_paths_slider() -> int:
    """Sidebar slider of the number of paths drawn (call inside the panel)."""
    return int(
        st.slider(
            "Trajectoires dessinées",
            min_value=JOURNEY_MIN_N,
            max_value=JOURNEY_POOL_SIZE,
            value=JOURNEY_DEFAULT_N,
            step=JOURNEY_STEP_N,
            key=N_KEY,
            help="Nombre de trajectoires des graphiques de trajectoires et de "
            "payoffs. Les parts de chaque issue se lisent sur ces trajectoires, "
            "avec leur intervalle de confiance à 95 %. Un N plus grand ajoute "
            "des trajectoires sans changer les premières.",
        )
    )


@dataclass(frozen=True)
class PathView:
    """The display choices of one chart, read from its own menu."""

    n: int
    opacity_scale: float
    show_envelope: bool
    show_stars: bool


def _cases(ts: TermSheet, pool: JourneyPool) -> list[Case]:
    """The typical path of every outcome present in the pool, and its ledger."""
    out = []
    for k in range(len(OUTCOMES[ts.kind])):
        seed = typical_index(pool, k)
        if seed is not None:
            out.append((k, seed, ledger(ts, pool, seed)))
    return out


def outcomes_html(items: tuple[Explanation, ...]) -> str:
    """The outcome key: one row per outcome, shared by the three charts.

    Swatch, short name and share (the colour key of the charts), then when it
    happens, why, and what the investor receives.
    """
    head = (
        "<thead><tr><th>Issue</th><th>Quand</th><th>Pourquoi</th>"
        "<th>L’investisseur reçoit</th></tr></thead>"
    )
    lbl_when = html.escape(t("When · ", "Quand · "))
    lbl_why = html.escape(t("Why · ", "Pourquoi · "))
    lbl_gets = html.escape(t("Receives · ", "Reçoit · "))
    rows = []
    for e in items:
        absent = ' class="rep-key-absent"' if e.share == 0.0 else ""
        rows.append(
            f"<tr{absent}>"
            '<td class="rep-key-name"><div class="rep-key-label">'
            f'<span class="rep-key-dot" style="background:{OUTCOME_COLORS[e.key]}">'
            "</span>"
            f"<span>{html.escape(e.label)}</span>"
            f'<span class="rep-key-share">{html.escape(fr_pct(e.share))}</span>'
            "</div></td>"
            f'<td data-label="{lbl_when}">{html.escape(e.when)}</td>'
            f'<td data-label="{lbl_why}">{html.escape(e.why)}</td>'
            f'<td data-label="{lbl_gets}">{html.escape(e.gets)}</td>'
            "</tr>"
        )
    table = f'<table class="rep-key">{head}<tbody>{"".join(rows)}</tbody></table>'
    return f'<div class="rep-key-wrap">{table}</div>'


def journeys_section(
    ts: TermSheet,
    model: str,
    key: str,
    inv: InvestorView | None = None,
    *,
    loss_reading: str | None = None,
) -> None:
    """« Comment vit la note »: one chart slot switching between cases, fan,
    simulated payoffs and outcome probabilities."""
    st.markdown(
        section_header_html("🧭", "Comment vit la note"), unsafe_allow_html=True
    )
    with st.spinner(f"Simulation de {fr_num(JOURNEY_POOL_SIZE, 0)} trajectoires…"):
        pool = _pool(key, ts, model)

    items = explain(ts, pool)
    with st.expander(
        f"Définition des {len(items)} issues possibles "
        f"({fr_num(JOURNEY_POOL_SIZE, 0)} notes simulées sous {model})",
        expanded=False,
    ):
        st.caption(
            "Les quatre vues ci-dessous reprennent ces issues avec les mêmes "
            "couleurs."
        )
        st.markdown(outcomes_html(items), unsafe_allow_html=True)

    available_views = (
        list(JOURNEY_VIEWS)
        if inv is not None
        else [v for v in JOURNEY_VIEWS if v != JOURNEY_VIEW_OUTCOMES]
    )
    view = str(
        st.segmented_control(
            "Vue des trajectoires",
            available_views,
            default=JOURNEY_VIEW_CASES,
            key=_KEY + "view",
            label_visibility="collapsed",
            help=(
                "Trajectoires types animées par défaut, faisceau des N "
                "chemins simulés, nuage des payoffs sur le profil, ou "
                "probabilités de chaque issue (rappel, pair, perte)."
            ),
        )
        or JOURNEY_VIEW_CASES
    )
    pv: PathView | None = None
    if view in (JOURNEY_VIEW_FAN, JOURNEY_VIEW_PAYOFF):
        envelope = view == JOURNEY_VIEW_FAN
        prefix = _KEY if envelope else _KEY + "payoff_"
        with st.expander("⚙️ Paramètres d’affichage des trajectoires", expanded=False):
            c_n, c_op, c_tog = st.columns([2, 1.5, 1.5])
            with c_n:
                n_val = int(
                    st.slider(
                        "Trajectoires affichées",
                        min_value=JOURNEY_MIN_N,
                        max_value=JOURNEY_POOL_SIZE,
                        value=JOURNEY_DEFAULT_N,
                        step=JOURNEY_STEP_N,
                        key=prefix + "n",
                        help=(
                            "Nombre de trajectoires dessinées sur ce graphique. "
                            "Réduire ce nombre rend chaque chemin plus lisible."
                            if envelope
                            else "Nombre de notes simulées dessinées sur ce "
                            "graphique, une par point."
                        ),
                    )
                )
            with c_op:
                opacity_pct = int(
                    st.slider(
                        "Opacité des chemins (%)",
                        min_value=30,
                        max_value=200,
                        value=100,
                        step=10,
                        key=prefix + "opacity",
                        help=(
                            "Ajuste la transparence des courbes simulées "
                            "(100\u202f% = réglage automatique)."
                            if envelope
                            else "Ajuste la transparence des points et de "
                            "l’histogramme (100\u202f% = réglage par défaut)."
                        ),
                    )
                )
            with c_tog:
                show_env = envelope and st.toggle(
                    "Enveloppe P10–P90 et médiane",
                    value=True,
                    key=prefix + "show_envelope",
                    help="Affiche la bande P10–P90 et la médiane des notes encore en vie.",
                )
                show_stars = st.toggle(
                    "Étoiles de rappel (★)",
                    value=False,
                    key=prefix + "show_stars",
                    help=(
                        "Affiche un marqueur ★ aux points de rappel anticipé."
                        if envelope
                        else "Remplace par un marqueur ★ le point de chaque note rappelée."
                    ),
                )
            pv = PathView(n_val, opacity_pct / 100.0, bool(show_env), bool(show_stars))

    if view == JOURNEY_VIEW_FAN and pv is not None:
        plot_chart(
            fan_figure(
                ts,
                pool,
                pv.n,
                show_envelope=pv.show_envelope,
                show_stars=pv.show_stars,
                opacity_scale=pv.opacity_scale,
            ),
            key=_KEY + "cases_chart",
            example=fan_example(ts, pool, pv.n),
            **viz.STREAMLIT_CHART_KWARGS,
        )
        table_view(
            fan_table(ts, pool, pv.n),
            formats={"Part (%)": "fixed:1", "± IC 95\u202f% (pts)": "fixed:1"},
        )
    elif view == JOURNEY_VIEW_PAYOFF and pv is not None:
        sim_lv = pool.final_level[: pv.n] / 100.0
        lo = min(0.2, float(np.floor(10.0 * float(np.min(sim_lv))) / 10.0))
        hi = max(1.8, float(np.ceil(10.0 * float(np.max(sim_lv))) / 10.0))
        lo = max(0.05, lo)
        if ts.kind != "capital_protected":
            lo = min(lo, max(0.05, ts.ki_barrier - 0.1))
        levels = np.linspace(lo, hi, max(321, round(200 * (hi - lo)) + 1))
        profile = redemption_profile(ts, levels)
        plot_chart(
            payoff_figure(
                ts,
                pool,
                pv.n,
                levels,
                profile,
                show_stars=pv.show_stars,
                opacity_scale=pv.opacity_scale,
            ),
            key=_KEY + "cases_chart",
            example=(
                f"{payoff_example(ts, pool, pv.n)} Sur la référence, "
                f"{decomposition_example(ts, levels, profile)}"
            ),
            **viz.STREAMLIT_CHART_KWARGS,
        )
        table_view(decomposition_table(ts, levels, profile), decimals=1)
    elif view == JOURNEY_VIEW_OUTCOMES and inv is not None:
        protected = ts.kind == "capital_protected"
        calls = (inv.call_times, inv.call_prob_by_date)
        plot_chart(
            outcome_figure(
                *calls,
                inv.par_probability,
                inv.loss_probability,
                inv.model,
                protected=protected,
                first_call_time=ts.first_call_time,
                maturity=ts.maturity,
            ),
            key=_KEY + "cases_chart",
            example=outcome_example(
                *calls,
                inv.par_probability,
                inv.loss_probability,
                inv.mean_loss_given_loss,
                ts.maturity,
                protected=protected,
            ),
            **viz.STREAMLIT_CHART_KWARGS,
        )
        table_view(
            outcome_table(
                *calls,
                inv.par_probability,
                inv.loss_probability,
                protected=protected,
                first_call_time=ts.first_call_time,
                maturity=ts.maturity,
            ),
            formats=OUTCOME_FORMATS,
        )
    else:
        cases = _cases(ts, pool)
        plot_chart(
            cases_figure(ts, pool, cases),
            key=_KEY + "cases_chart",
            example=cases_example(ts, cases),
            **viz.STREAMLIT_CHART_KWARGS,
        )
        table_view(cases_table(ts, cases), formats=LEDGER_FORMATS)

    if loss_reading:
        reading_line(loss_reading)
    render_structure_journeys_guide(ts)

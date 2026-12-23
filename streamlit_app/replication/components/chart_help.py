"""
Tooltips of the charts
======================

Every chart of the app opens with one muted line, « ⓘ Comment lire ce
graphique », whose tooltip says in three short parts what the chart shows,
how to read it and what to take away. ``plot_chart`` draws that line, then
the chart. The texts live in ``CHART_HELP``, keyed by the chart's Streamlit
key, so a test checks that every chart has one.

Author: Thomas Vaudescal
Created: 2026
"""

from __future__ import annotations

import html
from typing import Any

import streamlit as st

from streamlit_app.replication.components.glossary import (
    CHART_GLOSSARY,
    render_chart_glossary,
)
from streamlit_app.replication.services.termsheet import TermSheet

__all__ = ["CHART_HELP", "HELP_LABEL", "chart_help_text", "plot_chart"]

HELP_LABEL = "ⓘ Comment lire ce graphique"


def _help(shows: str, read: str, keep: str) -> str:
    return f"**Montre** : {shows}\n\n**Lire** : {read}\n\n**À retenir** : {keep}"


CHART_HELP: dict[str, str] = {
    # --- Structurer (3 graphiques) ------------------------------------------------
    "structure_surface_chart": _help(
        "la valeur 3D V(S, τ) de la note selon le spot et le temps restant, "
        "ou le compromis de structuration 3D entre deux clauses du term sheet "
        "(via les paramètres d’affichage).",
        "à gauche le relief 3D à tourner à la souris, à droite la même grille "
        "en courbes de niveau. Le losange ou la ligne marque le niveau critique "
        "du term sheet actuel.",
        "près de l’échéance, la valeur chute d’un coup sous la barrière KI, et "
        "protéger davantage le capital réduit directement le coupon finançable.",
    ),
    "structure_journey_cases_chart": _help(
        "la vie dynamique de la note dans le temps\u202f: trajectoires types "
        "animées par défaut, faisceau des N chemins simulés, nuage des "
        "payoffs sur le profil, ou probabilités de chaque issue.",
        "▶ Lecture part de la date 0. ★ marque un rappel anticipé et ◆ la "
        "touche de la barrière KI. Les boutons au-dessus changent de vue, et "
        "les paramètres d’affichage règlent N, l’opacité et les repères.",
        "l’issue dépend de toute la trajectoire et non du seul niveau final. "
        "La vue Probabilités d’issues synthétise les rappels par date et le "
        "risque de perte en capital.",
    ),
    "structure_waterfall_chart": _help(
        "l’anatomie de la note en trois briques (obligation + options et "
        "coupons = note), la cascade émetteur désagrégée, la balance "
        "financement ou la trajectoire temporelle, ainsi que la comparaison "
        "multi-scénarios pilotée par le spot courant Sₜ.",
        "de gauche à droite, les courbes s’additionnent sur la même échelle "
        "et convergent vers le payoff pointillé à l’échéance (bleu ajoute de la "
        "valeur, rouge en retire). ▶ Lecture et le curseur rejouent la vie de "
        "la note, et le mode Comparer superpose les scénarios et leurs écarts.",
        "le scénario d’état (barrière intacte ou touchée, mémoire, plafond) "
        "et le temps restant transforment chaque brique, distinguant la marge "
        "initiale à t = 0 de l’écart au pair en cours de vie.",
    ),
    # --- Pricer (3 graphiques) ----------------------------------------------------
    "price_model_risk_surface_chart": _help(
        "l’écart de valorisation ΔV(S, τ) entre deux modèles (ou la dispersion "
        "max − min de tous les modèles actifs) selon le spot et le temps restant τ.",
        "relief 3D à gauche et carte de courbes de niveau à droite (rouge quand "
        "le modèle B cote au-dessus de A, bleu en dessous). Le point noir "
        "marque aujourd’hui (S₀, T).",
        "un faible écart à t = 0 peut masquer un fort risque de modèle près des "
        "barrières ou à courte maturité restante.",
    ),
    "price_convergence_chart": _help(
        "le prix Monte-Carlo de la note pour chaque modèle sélectionné selon "
        "le nombre de trajectoires.",
        "la bande colorée est l’intervalle de confiance à 95\u202f%. Elle se "
        "resserre comme 1 / √N.",
        "quand deux bandes ne se chevauchent plus, l’écart entre les modèles "
        "n’est plus du bruit numérique.",
    ),
    "price_attribution_chart": _help(
        "l’écart de prix de chaque modèle face au modèle de référence, "
        "décomposé entre la brique Options et la brique Coupons (en\u202f% du nominal).",
        "les barres empilées montrent la contribution des options (rouge) et "
        "des coupons (bleu). Le losange noir donne l’écart net et son "
        "intervalle de confiance à 95\u202f%.",
        "le zéro-coupon est identique sous tous les modèles. Le risque de "
        "modèle vient donc uniquement des options et des coupons.",
    ),
    # --- Mesurer (3 graphiques visibles + variante comparaison) -------------------
    "measure_spot_greeks_chart": _help(
        "le delta, le gamma, le vega ou la valeur de la note sur la grille "
        "spot × choc de volatilité Δσ, animée dans le temps pour le scénario "
        "d’état sélectionné.",
        "surface 3D interactive à gauche et courbes de niveau à droite (bleu "
        "négatif, rouge positif pour les sensibilités, prune pour la valeur), "
        "avec lecture temporelle et curseur.",
        "les sensibilités changent de régime selon l’état acquis (barrière "
        "intacte ou touchée, coupons en mémoire) et se raidissent près des "
        "seuils critiques à l’approche des dates clés.",
    ),
    "measure_spot_greeks_compare_chart": _help(
        "la comparaison synchronisée dans le temps de plusieurs scénarios "
        "d’état sur le même Greek et la même échelle (reliefs 3D, cartes 2D, "
        "surface d’écart B − A ou coupes 2D superposées).",
        "tous les scénarios partagent la même grille et les mêmes tirages "
        "Monte-Carlo (CRN). En vue Écart, le rouge indique B supérieur à A "
        "et le bleu B inférieur à A.",
        "l’écart isole l’effet pur d’un franchissement de barrière, d’une "
        "accumulation de coupons en mémoire ou d’un plafond sur la sensibilité.",
    ),
    "measure_buckets_chart": _help(
        "la sensibilité de la note à chaque cotation de volatilité (relief 3D "
        "ou carte K × T, barres de vol forward sous GBM), ou le déplacement du "
        "vega par strike après un choc du term sheet dans les paramètres.",
        "bleu pour un vega négatif, rouge pour un vega positif. En vue Choc "
        "sur le term sheet, les barres grises (avant) et violettes (après) "
        "partagent la même échelle.",
        "la couverture devra placer des vanilles là où le relief est marqué, "
        "souvent près de la barrière KI.",
    ),
    "measure_vol_surface_chart": _help(
        "la volatilité implicite du marché synthétique selon le strike et l’échéance.",
        "relief 3D à gauche, courbes de niveau à droite.",
        "les strikes bas portent plus de vol (le skew), surtout aux courtes "
        "échéances. GBM n’en voit qu’un plan plat.",
    ),
    # --- Couvrir ------------------------------------------------------------------
    "hedge_buckets_chart": _help(
        "la construction pas à pas de la couverture, position après position\u202f: "
        "le relief 3D (ou le profil par maturité sous GBM) avant et après "
        "chaque option ajoutée, accompagné de la courbe d’évolution du résiduel total.",
        "le bouton Lecture et le curseur rejouent l’ajout de chaque position "
        "(0 = note seule, 1, 2…). Le marqueur sarcelle situe la position "
        "ajoutée à l’étape courante et la courbe suit le résiduel qui baisse "
        "à mesure que le relief s’aplatit.",
        "chaque option agit sur son strike et sa maturité. Les premières "
        "positions retirent l’essentiel du vega, tandis qu’une option prise "
        "dans le mauvais sens fait remonter le résiduel.",
    ),
    "hedge_profile_chart": _help(
        "en haut le bilan en\u202f% du nominal des 4 Grecs en S₀ (Delta, Gamma, "
        "Vega, Theta, signe du desk), et en bas le profil selon le spot "
        "commutable entre Gamma, Delta, Vega et Valeur rebasée.",
        "en haut, Note + Couverture = Résiduel net pour des chocs étalons "
        "(+5\u202f% S, ±10\u202f% S, +5 pts σ, 1 mois). En bas, la zone ombrée "
        "mesure l’écart résiduel et les losanges noirs situent les strikes du book.",
        "neutraliser Delta et Vega en S₀ ne supprime ni le risque de convexité "
        "(Gamma) près des barrières ni le portage temporel mensuel (Theta).",
    ),
    "hedge_sweep_chart": _help(
        "par défaut l’architecture K × T du book (bulles pondérées en vega) "
        "et l’escalier de survie du bouclier de 0 à T, ou la frontière "
        "coût–résidu de l’optimiseur dans les paramètres d’affichage.",
        "à gauche chaque bulle situe une option (sarcelle achat, orange vente, "
        "cercle call, losange put). À droite l’escalier part de 100\u202f% et "
        "chute à chaque échéance de vanille face aux observations et au premier rappel.",
        "couvrir une note exige aussi de caler les échéances du book\u202f: une "
        "vanille expirée avant T cesse de protéger, créant les marches de "
        "dissipation visibles dans le Backtester.",
    ),
    # --- Backtester ---------------------------------------------------------------
    "backtest_stress_surface_chart": _help(
        "l’évolution dans le temps de la résistance du book couvert face à la "
        "note seule sous chocs combinés spot × volatilité (double relief 3D "
        "animé et courbe de dissipation, contours 2D ou chocs isolés).",
        "les deux surfaces partagent une échelle verrouillée (rouge = perte, "
        "bleu = gain). ▶ Lecture anime le temps t, les repères pointillés "
        "marquent les expirations de vanilles et les paramètres basculent le "
        "régime de barrière KI.",
        "le plateau initial à t = 0 se dissipe par paliers dès que les "
        "vanilles courtes expirent (Tₘ ≤ t), exposant progressivement le book "
        "comme la note seule.",
    ),
    "backtest_hist_chart": _help(
        "à gauche la distribution logarithmique du P&L du desk (non couvert, "
        "statique tenu et statique débouclé au rappel), à droite la synthèse "
        "Écart type, VaR 99\u202f% et CVaR 99\u202f% des trois books.",
        "l’échelle logarithmique met en évidence les pertes rares. Les paramètres "
        "d’affichage donnent aussi le nuage P&L selon le spot final et le partage "
        "rappelées contre non rappelées.",
        "ne jugez jamais une couverture sur son seul écart type. Sur une note "
        "rappelable, déboucler les vanilles au rappel coupe la queue à 99\u202f%.",
    ),
    "backtest_replay_chart": _help(
        "une trajectoire de marché rejouée date par date\u202f: en haut le spot "
        "face aux barrières, en bas la valeur de la note et le P&L des books "
        "non couvert, statique et statique + delta.",
        "le bouton Lecture anime la vie de la note (✓ coupon, ✗ manqué, ◆ KI, "
        "★ rappel) et les pilules au-dessus changent le type de scénario.",
        "au rappel la note s’éteint mais pas les vanilles statiques. Le book "
        "rebalancé en delta reste nettement plus proche de zéro.",
    ),
}


def chart_help_text(key: str) -> str:
    """Tooltip text of the chart ``key``.

    Raises
    ------
    KeyError
        If the chart has no entry in ``CHART_HELP``.
    """
    return CHART_HELP[key]


def _resolve_glossary_ts(glossary_ts: TermSheet | None) -> TermSheet | None:
    """Resolve the active ``TermSheet`` from an explicit argument or session state."""
    if isinstance(glossary_ts, TermSheet):
        return glossary_ts
    session = getattr(st, "session_state", None)
    if session is None:
        return None
    try:
        state = session.get("replication")
    except (AttributeError, KeyError, RuntimeError, TypeError):
        return None
    if state is None or not hasattr(state, "get"):
        return None
    try:
        candidate = state.get("structure")
    except (AttributeError, KeyError, RuntimeError, TypeError):
        return None
    return candidate if isinstance(candidate, TermSheet) else None


def plot_chart(
    fig: Any,
    *,
    key: str,
    example: str | None = None,
    glossary_ts: TermSheet | None = None,
    show_glossary: bool = True,
    **kwargs: Any,
) -> None:
    """The « Comment lire » line with its tooltip, the chart, example and glossary.

    ``example`` reads ONE point of the chart as drawn, with its numbers (for a
    3D surface or a heatmap: one cell, its coordinates and its value, and what
    that value means for the desk or the investor). It is appended to the
    tooltip and shown in clear under the chart, so the student sees how to
    read a point without opening anything. When ``show_glossary`` is True and
    ``key`` has entries in ``CHART_GLOSSARY``, a collapsed glossary expander is
    rendered directly below.
    """
    text = chart_help_text(key)
    if example:
        text += f"\n\n**Exemple**\u202f: {example}"
    st.caption(HELP_LABEL, help=text)
    st.plotly_chart(fig, key=key, **kwargs)
    if example:
        st.markdown(
            '<p class="rep-example"><strong>Exemple.</strong> '
            f"{html.escape(example)}</p>",
            unsafe_allow_html=True,
        )
    if show_glossary and key in CHART_GLOSSARY:
        render_chart_glossary(key, ts=_resolve_glossary_ts(glossary_ts))

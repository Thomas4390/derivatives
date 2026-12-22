"""
Pedagogical explanations for the « Backtester » tab
===================================================

Structured, student-facing explanations paired with the three charts of the
« Backtester » tab:

1. Opening overview: gap between local sensitivities at t = 0 and realised
   results over the note's life, the books compared, and the three risk
   measures (std, 99 % VaR, 99 % CVaR).
2. Chart 1 guide (3D combined spot × vol stress, Before vs. After): reading
   the flattening of the loss surface, residual gamma and vanna / crash risk.
3. Chart 2 guide (P&L distribution & 3 books): log-scale tails, the autocall
   paradox (held vs. unwound static vanillas), and bid-ask mean drag.
4. Chart 3 guide (animated single-path replay): path events, static drift
   versus dynamic delta rebalancing, and operational trade-offs.

Every displayed string obeys French typography (no semicolons, narrow no-break
spaces before ``:``, ``%``, ``?``, ``!``, typographic apostrophes).

Author: Thomas Vaudescal
Created: 2026
"""

from __future__ import annotations

import streamlit as st

from streamlit_app.replication.components.format import NNBSP
from streamlit_app.replication.components.pedagogy import (
    pedagogy_card_html as _card_html,
)
from streamlit_app.replication.services.termsheet import TermSheet

__all__ = [
    "render_backtest_overview",
    "render_distribution_guide",
    "render_replay_guide",
    "render_stress_3d_guide",
]


def render_backtest_overview(ts: TermSheet) -> None:
    """Three-pillar introduction to backtesting the active hedged book."""
    if ts.kind == "capital_protected":
        note_focus = (
            "Sur un billet à capital protégé, la couverture statique suit la "
            "hausse jusqu’à l’échéance sans extinction anticipée. Le backtest "
            "teste surtout sa tenue près du strike de départ et du plafond."
        )
    elif ts.kind == "reverse_convertible":
        note_focus = (
            "Sur un reverse convertible, il n’y a pas de rappel anticipé mais "
            "une falaise brutale à la barrière KI. Le backtest mesure la "
            "résistance du book quand le sous-jacent traverse cette barrière."
        )
    else:
        note_focus = (
            "Sur un Phénix autocallable, la date de fin de la note est "
            "aléatoire. Le backtest vérifie à la fois l’amortissement des chocs "
            "de marché et le risque laissé par les vanilles après un rappel."
        )

    cols = (
        ("Des Grecs locaux au résultat réalisé", note_focus),
        (
            "Les livres comparés",
            (
                "Le même marché rejoue la note seule (non couvert), la "
                "couverture statique tenue jusqu’à l’échéance des vanilles, la "
                "même couverture débouclée au rappel, puis une version "
                "rebalancée en delta sur une trajectoire."
            ),
        ),
        (
            "Lire les trois mesures de risque",
            (
                "L’écart type mesure la dispersion habituelle du résultat. La "
                f"VaR 99{NNBSP}% fixe le seuil de perte dépassé dans 1{NNBSP}% "
                f"des cas, et la CVaR 99{NNBSP}% donne la perte moyenne dans ce "
                "pire centile."
            ),
        ),
    )
    st.markdown(
        _card_html(
            "Comprendre le backtest d’une couverture structurée",
            cols,
            root_class="rep-pedagogy-intro",
        ),
        unsafe_allow_html=True,
    )


def render_stress_3d_guide(model: str, ts: TermSheet) -> None:
    """Pedagogical card below Chart 1 (3D combined spot × vol stress)."""
    if ts.kind == "capital_protected":
        corner_note = (
            "Les zones rouges apparaissent lorsque le spot franchit fortement "
            "le plancher ou le plafond de participation en même temps qu’un "
            "choc de volatilité déforme la convexité des calls."
        )
    else:
        corner_note = (
            "Le coin le plus exigeant est le scénario de krach (spot en forte "
            "baisse et volatilité en hausse simultanée)"
            f"{NNBSP}: la note se rapproche "
            "de la barrière KI pendant que le gamma et le vanna s’emballent."
        )

    cols = (
        (
            "Voir la couverture aplatir le relief",
            (
                "Les deux surfaces 3D partagent exactement la même échelle "
                "verticale et les mêmes couleurs (rouge = perte du desk, bleu = "
                "gain). Plus le relief de droite s’aplatit autour de 0"
                f"{NNBSP}% face à la note seule, plus la couverture absorbe les "
                "chocs locaux."
            ),
        ),
        ("Lire le gamma et l’effet krach", corner_note),
        (
            "Piloter le point noir depuis la barre latérale",
            (
                f"Les boutons de crise et curseurs à gauche déplacent le point "
                f"noir sur les deux reliefs sous {model}. Les paramètres "
                "d’affichage permettent aussi de passer aux courbes de niveau "
                "2D ou aux chocs isolés (dont la pente du skew)."
            ),
        ),
    )
    takeaway = (
        "Point clé pour le desk"
        f"{NNBSP}: une couverture neutre en delta et en vega à t = 0 reste "
        "exposée aux mouvements combinés extrêmes. Le relief 3D révèle d’un "
        "coup d’œil où s’arrête la zone de sécurité locale."
    )
    st.markdown(
        _card_html(
            "Guide de lecture · Stress combiné 3D (spot × volatilité)",
            cols,
            takeaway,
        ),
        unsafe_allow_html=True,
    )


def render_distribution_guide(ts: TermSheet, callable_note: bool) -> None:
    """Pedagogical card below Chart 2 (P&L distribution & 3-book bars)."""
    if callable_note:
        paradox = (
            "Lors d’un rappel anticipé, la note s’éteint mais les vanilles "
            "statiques survivent si on ne les revend pas. Le book statique tenu "
            "porte alors une position nue qui peut alourdir la VaR 99"
            f"{NNBSP}%, alors que le débouclage au rappel coupe cette queue."
        )
    elif ts.kind == "capital_protected":
        paradox = (
            "Sans rappel anticipé, statique tenu et statique débouclé "
            "coïncident exactement. L’écart résiduel vient surtout de la "
            "discrétisation des strikes autour du plancher et du plafond."
        )
    else:
        paradox = (
            "Sans rappel anticipé, statique tenu et statique débouclé "
            "coïncident. Les pertes de queue se concentrent sur les scénarios "
            "où le sous-jacent franchit la barrière KI juste avant l’échéance."
        )

    cols = (
        (
            "Pourquoi une échelle logarithmique",
            (
                "Une échelle linéaire écraserait les événements rares contre "
                "l’axe horizontal. L’échelle logarithmique rend visibles les "
                "queues extrêmes où se jouent la VaR et la CVaR à 99"
                f"{NNBSP}%."
            ),
        ),
        ("Effet du rappel et des trois books", paradox),
        (
            "Moyenne contre dispersion",
            (
                "Sous le modèle du prix, la prime et les flux espérés se "
                "compensent en moyenne. Le coût de demi-fourchette décale "
                "légèrement la moyenne à gauche en échange d’un résultat bien "
                "moins dispersé."
            ),
        ),
    )
    takeaway = (
        "Point clé pour le desk"
        f"{NNBSP}: ne jugez jamais une couverture sur son seul écart type. "
        "Comparer les trois books sur la VaR et la CVaR 99"
        f"{NNBSP}% montre si les pertes extrêmes sont réellement maîtrisées."
    )
    st.markdown(
        _card_html(
            "Guide de lecture · Distribution du résultat et risque de queue",
            cols,
            takeaway,
        ),
        unsafe_allow_html=True,
    )


def render_replay_guide(ts: TermSheet, callable_note: bool) -> None:
    """Pedagogical card below Chart 3 (animated single-path replay)."""
    if callable_note:
        drift_note = (
            "Regardez ce qui se produit juste après une étoile de rappel ★"
            f"{NNBSP}: "
            "la courbe statique continue de dériver avec les vanilles encore "
            "vivantes, alors que la courbe statique + delta se fige près de "
            "zéro une fois la position débouclée."
        )
    elif ts.kind == "capital_protected":
        drift_note = (
            "Quand le sous-jacent oscille autour du niveau de départ ou du "
            "plafond, le rebalancement en delta ajuste en continu le nombre "
            "d’actions pour maintenir le résultat net près de l’équilibre."
        )
    else:
        drift_note = (
            "Après une touche de la barrière KI ◆, le profil de la note change "
            "brutalement de régime. Le rebalancement en delta s’adapte au "
            "nouveau delta alors que la couverture statique figée décroche."
        )

    cols = (
        (
            "Suivre les événements de la note",
            (
                "Le panneau supérieur suit le sous-jacent face aux niveaux du "
                "term sheet (✓ coupon payé, ✗ manqué, ◆ touche KI, ★ rappel). "
                "Le panneau inférieur compare au même instant l’évolution du "
                "résultat des trois stratégies."
            ),
        ),
        ("Statique contre rebalancé en delta", drift_note),
        (
            "Le compromis du rebalancement",
            (
                "Rebalancer en delta rapproche nettement le résultat final de "
                "zéro, mais exige des ajustements réguliers en actions. En "
                "pratique, le desk arbitre entre erreur de suivi et frais de "
                "transaction."
            ),
        ),
    )
    takeaway = (
        "Point clé pour le desk"
        f"{NNBSP}: la réplication réelle d’une note structurée combine "
        "presque toujours des vanilles statiques (pour le vega et le gamma) "
        "et un rebalancement dynamique en sous-jacent (pour le delta)."
    )
    st.markdown(
        _card_html(
            "Guide de lecture · Rejeu d’une trajectoire (statique contre delta)",
            cols,
            takeaway,
        ),
        unsafe_allow_html=True,
    )

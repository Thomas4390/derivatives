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

import math

import numpy as np
import streamlit as st

from backend.hedging import HedgePortfolio
from backend.hedging.backtest import BacktestResult
from streamlit_app.replication.components.format import NNBSP, fr_num, fr_years
from streamlit_app.replication.components.pedagogy import (
    pedagogy_card_html as _card_html,
)
from streamlit_app.replication.services.termsheet import TermSheet

__all__ = [
    "render_backtest_overview",
    "render_distribution_guide",
    "render_replay_guide",
    "render_stress_3d_guide",
    "static_hedge_worsening_warning",
]


def static_hedge_worsening_warning(
    res: BacktestResult,
    hp: HedgePortfolio,
    ts: TermSheet,
    mode: str,
) -> str | None:
    """Alert when a static hedge materially degrades P&L dispersion vs. unhedged."""
    if res.unhedged_pnl.size == 0 or not math.isfinite(res.std):
        return None
    unh_std = float(np.std(res.unhedged_pnl))
    if unh_std <= 1e-9 or res.std <= 1.15 * unh_std:
        return None
    scale = 100.0 / float(ts.notional) if float(ts.notional) > 0.0 else 1.0
    hed_pct = scale * float(res.std)
    unh_pct = scale * unh_std
    var_note = ""
    if 0.99 in res.var and 0.99 in res.unhedged_var:
        hed_v = scale * float(res.var[0.99])
        unh_v = scale * float(res.unhedged_var[0.99])
        if hed_v > unh_v + 0.05:
            var_note = (
                f" et la VaR 99{NNBSP}% de {fr_num(unh_v, 1)}{NNBSP}% "
                f"à {fr_num(hed_v, 1)}{NNBSP}%"
            )
    short_mats = [
        float(inst.maturity)
        for inst in hp.instruments
        if float(inst.maturity) < 0.75 * float(ts.maturity) - 1e-9
    ]
    if short_mats:
        shortest = fr_years(min(short_mats))
        cause = (
            f"Décalage d’échéance{NNBSP}: des options courtes (dès {shortest}) "
            f"expirent bien avant la note ({fr_years(ts.maturity)}) alors que le "
            "sous-jacent statique reste ouvert jusqu’à la fin, créant une "
            "exposition directionnelle nue."
        )
    else:
        cause = (
            "L’appariement local à t = 0 (buckets de vega et delta figés) "
            "laisse un décalage d’échéance et de convexité sans rebalancement."
        )
    mode_hint = (
        " Testez le mode «\u00a0Variance minimale\u00a0» ou le rebalancement en "
        "delta ci-dessous pour comparer."
        if mode == "buckets"
        else " Comparez avec le rebalancement en delta ci-dessous."
    )
    return (
        f"Couverture statique contre-productive{NNBSP}: l’écart type du P&L passe "
        f"de {fr_num(unh_pct, 2)}{NNBSP}% (non couvert) à {fr_num(hed_pct, 2)}"
        f"{NNBSP}%{var_note}. {cause}{mode_hint}"
    )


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
    """Pedagogical card below Chart 1 (time-animated 3D spot × vol stress)."""
    has_ki_regime = (
        ts.kind != "capital_protected" and ts.barrier_monitoring != "maturity"
    )
    if ts.kind == "capital_protected":
        regime_note = (
            "L’animation sous "
            f"{model} montre comment la convexité autour du plancher et du "
            "plafond se raidit à l’approche de l’échéance. Les paramètres "
            "d’affichage permettent aussi d’ouvrir les contours 2D ou les "
            "chocs isolés."
        )
    elif has_ki_regime:
        regime_note = (
            f"Les boutons de crise à gauche pilotent le point noir sous {model}. "
            "Dans les paramètres d’affichage, basculez entre «\u00a0Barrière KI "
            "intacte\u00a0» et «\u00a0Barrière KI déjà touchée\u00a0» pour voir "
            "la rupture de régime du hedge statique une fois le put activé."
        )
    else:
        regime_note = (
            f"Les boutons de crise à gauche pilotent le point noir sous {model}. "
            "Sur barrière KI européenne (observée à l’échéance), la falaise "
            "se raidit brutalement dans les derniers mois avant maturité."
        )

    cols = (
        (
            "Du plateau initial à la dissipation dans le temps",
            (
                "À t = 0, les deux surfaces partagent la même échelle verrouillée "
                "(rouge = perte du desk, bleu = gain) et le book couvert reste "
                f"plat autour de 0{NNBSP}%. Lancez l’animation pour observer la "
                "courbe du bas suivre la perte de résistance au fil du temps t."
            ),
        ),
        (
            "Marches d’expiration des vanilles courtes",
            (
                "Chaque repère vertical pointillé signale l’échéance d’options "
                "du book (Tₘ ≤ t). Une fois expirée, une vanille n’amortit plus "
                "aucun choc futur et la surface couverte reprend par paliers la "
                "forme de la note seule."
            ),
        ),
        ("Scénario actif et régime de barrière KI", regime_note),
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

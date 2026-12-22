"""
Pedagogical explanations for the « Couvrir » tab
================================================

Structured, student-facing explanations paired with the three charts of the
« Couvrir » tab:

1. Opening overview: what the desk holds, the two-stage hedge (vanillas for
   bucket vega and curvature, underlying for residual delta), and the static
   hedging limit.
2. Chart 1 guide (stepwise bucket vega & residual evolution): why bucketed vega
   matters, how each added option reshapes the profile, and how to read the
   residual curve across models.
3. Chart 2 guide (spot profile & delta): local delta neutrality vs. global
   convexity (gamma) risk near barriers and triggers.
4. Chart 3 guide (cost-residual frontier & book path): bid-ask friction,
   efficiency frontier analogy, and manual vs. optimizer trade-offs.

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
from streamlit_app.replication.components.view_toggle import MAP, RELIEF
from streamlit_app.replication.services.termsheet import TermSheet

__all__ = [
    "render_frontier_guide",
    "render_hedge_overview",
    "render_profile_guide",
    "render_stepwise_guide",
]


def render_hedge_overview(ts: TermSheet) -> None:
    """Three-pillar introduction to static hedging of the active note."""
    if ts.kind == "capital_protected":
        if ts.cap is not None:
            note_risk = (
                "Sur un billet à capital protégé plafonné, l’investisseur détient une "
                "exposition haussière plafonnée. Le desk est donc vendeur de cette "
                "optionnalité et achète des vanilles pour reproduire la hausse "
                "encadrée."
            )
        else:
            note_risk = (
                "Sur un billet à capital protégé sans plafond, l’investisseur détient "
                "une exposition haussière illimitée (call financé par le zéro-coupon). "
                "Le desk est donc vendeur de cette optionnalité et achète des vanilles "
                "pour reproduire la hausse."
            )
    elif ts.kind == "reverse_convertible":
        note_risk = (
            "Sur un reverse convertible, l’investisseur vend un put à barrière "
            "qui finance le coupon. Le desk détient la position miroir (acheteur "
            "du put barrière) et vend des vanilles liquides pour en neutraliser "
            "le risque de volatilité."
        )
    else:
        note_risk = (
            "Sur un Phénix autocallable, l’investisseur vend un put à barrière "
            "et reçoit des coupons conditionnels jusqu’au rappel. Le desk porte "
            "le miroir exact de ces flux et réplique ses sensibilités avec des "
            "vanilles liquides."
        )

    cols = (
        ("Position du desk", note_risk),
        (
            "Couverture en deux étages",
            (
                "Les options vanilles couvrent d’abord le risque non linéaire (vega "
                "par bucket et une partie de la courbure gamma). Le sous-jacent "
                "ajuste ensuite le delta résiduel en S₀, sans modifier le vega ni "
                "le gamma du book."
            ),
        ),
        (
            "Limite de la couverture statique",
            (
                "Ce portefeuille est calibré aujourd’hui (t = 0). Il absorbe bien "
                "les petits chocs locaux, mais une couverture figée ne suit ni un "
                "rappel anticipé ni un saut brutal près d’une barrière, ce que "
                "vérifie l’onglet Backtester."
            ),
        ),
    )
    st.markdown(
        _card_html(
            "Comprendre la couverture d’une note structurée",
            cols,
            root_class="rep-pedagogy-intro",
        ),
        unsafe_allow_html=True,
    )


def render_stepwise_guide(
    model: str, mode: str, *, view: str | None = None
) -> None:
    """Pedagogical card below Chart 1 (stepwise vega & residual evolution)."""
    if model == "GBM":
        axis_text = (
            "Sous GBM, la volatilité est plate en strike mais varie par "
            "intervalle d’échéance (volatilité forward). Chaque paire de barres "
            "correspond à un intervalle temporel jusqu’à la maturité de la note."
        )
    elif model == "NGARCH-Q":
        axis_text = (
            "Sous NGARCH-Q, la sensibilité de volatilité est mesurée par un "
            "seul vega parallèle global. Chaque position ajoutée déplace "
            "directement ce vega unique vers zéro."
        )
    else:
        axis_text = (
            f"Sous {model}, le smile de volatilité varie selon le strike et "
            "l’échéance. La vue par défaut affiche le relief 3D avant et après "
            "couverture avec le marqueur de chaque option ajoutée, et les "
            "paramètres d’affichage donnent aussi la Carte K × T et le Profil 2D."
        )

    if mode == "manual":
        order_text = (
            "En construction manuelle, les étapes 1, 2, 3… suivent exactement "
            "l’ordre dans lequel vous ajoutez vos positions à gauche. Si une "
            "option est prise dans le mauvais sens, la courbe du résiduel monte "
            "immédiatement au-dessus de l’étape précédente."
        )
    else:
        order_text = (
            "En mode optimiseur, les options du book final sont rejouées par "
            "impact marginal décroissant. Les deux ou trois premières positions "
            "retirent l’essentiel du vega, puis chaque option supplémentaire "
            "n’apporte qu’un gain de plus en plus faible."
        )

    if view == RELIEF:
        read_col = (
            "Interpréter le relief 3D et le résiduel",
            (
                "En haut, les deux reliefs 3D partagent la même échelle"
                f"{NNBSP}: la note seule à gauche et le résiduel à droite, avec un "
                "losange sarcelle sur l’option ajoutée. En bas, la courbe part de "
                f"100{NNBSP}% et tend vers 0{NNBSP}% à mesure que le relief s’aplatit."
            ),
        )
    elif view == MAP:
        read_col = (
            "Interpréter la carte K × T",
            (
                "Les deux cartes 2D partagent une même échelle symétrique autour de "
                "zéro (bleu négatif, rouge positif). Un losange noir repère la "
                "cellule (K, T) de l’option ajoutée, dont le vega blanchit les "
                "zones couvertes sur le panneau de droite."
            ),
        )
    else:
        read_col = (
            "Interpréter la courbe du résiduel",
            (
                "À gauche, une barre sarcelle montre l’empreinte vega de la "
                "position qui vient d’entrer, tandis que les barres violettes "
                "mesurent le résiduel restant. À droite, la courbe part de 100"
                f"{NNBSP}% (note seule) et tend vers 0{NNBSP}% quand la couverture "
                "épouse la note."
            ),
        )

    cols = (
        ("Pourquoi couvrir par buckets", axis_text),
        ("Lire l’ajout position par position", order_text),
        read_col,
    )
    takeaway = (
        "Point clé pour le desk"
        f"{NNBSP}: un vega global nul ne suffit pas. Deux options de strikes ou "
        "d’échéances différents peuvent annuler le vega total tout en laissant "
        "une exposition massive au skew ou à la pente de la courbe de volatilité."
    )
    st.markdown(
        _card_html(
            "Guide de lecture · Couverture pas à pas du vega",
            cols,
            takeaway,
        ),
        unsafe_allow_html=True,
    )


def render_profile_guide(
    ts: TermSheet, neutralize_delta: bool, *, mode: str = "buckets"
) -> None:
    """Pedagogical card below Chart 2 (spot value & delta profile)."""
    if ts.kind == "capital_protected":
        if ts.cap is not None:
            barrier_note = (
                "Sur un billet à capital protégé plafonné, la courbure change autour "
                "du strike de départ et du plafond de participation. Des calls placés "
                "près de ces deux niveaux reproduisent l’inflexion de la note."
            )
        else:
            barrier_note = (
                "Sur un billet à capital protégé sans plafond, la courbure se "
                f"concentre autour du strike de départ (100{NNBSP}%). Un call placé "
                "près de ce niveau reproduit l’inflexion haussière de la note."
            )
    elif ts.kind == "reverse_convertible":
        barrier_note = (
            "À l’approche de la barrière KI, la valeur de la note chute plus "
            "vite et le delta se raidit. Placer un put près de ce niveau courbe "
            "la couverture pour limiter l’écart de convexité à la baisse."
        )
    else:
        barrier_note = (
            "Sur un Phénix, deux zones créent une forte convexité"
            f"{NNBSP}: la barrière KI à la baisse (risque en capital) et le "
            "seuil de rappel à la hausse (extinction anticipée de la note). Les "
            "losanges noirs situent les strikes choisis face à ces deux seuils."
        )

    if mode == "variance":
        delta_note = (
            "En mode variance minimale, la régression ajuste le sous-jacent et les "
            "vanilles pour réduire la dispersion globale du P&L sur toute la "
            f"distribution, sans imposer une tangence locale exacte en S₀ (100{NNBSP}%). "
            "Un léger écart de delta au départ est donc normal."
        )
    elif neutralize_delta:
        delta_note = (
            "Avec la neutralisation du delta active, les deux courbes de valeur "
            "sont tangentes en S₀ (100"
            f"{NNBSP}%) et les deux courbes de delta s’y croisent. L’écart qui "
            "s’ouvre dès que le spot s’éloigne vient uniquement du gamma et des "
            "ordres supérieurs."
        )
    else:
        delta_note = (
            "La neutralisation automatique du delta est désactivée. Un écart "
            "de pente dès S₀ (100"
            f"{NNBSP}%) signale une exposition directionnelle immédiate, avant "
            "même que le risque de gamma n’intervienne."
        )

    cols = (
        ("Neutralité locale contre couverture globale", delta_note),
        ("Lire le risque de gamma", barrier_note),
        (
            "Comment utiliser ce graphique",
            (
                "La zone ombrée en haut mesure le résultat instantané non couvert si le "
                "sous-jacent saute brusquement. En bas, l’écart entre les deux "
                "courbes de delta indique la quantité de sous-jacent qu’il faudra "
                "acheter ou vendre pour rebalancer le book."
            ),
        ),
    )
    takeaway = (
        "Point clé pour le desk"
        f"{NNBSP}: le sous-jacent a une courbe de valeur parfaitement droite "
        "(gamma nul). Seules les options apportent la courbure nécessaire pour "
        "suivre une note structurée au-delà d’un voisinage étroit de S₀."
    )
    st.markdown(
        _card_html(
            "Guide de lecture · Profil spot, delta et risque de gamma",
            cols,
            takeaway,
        ),
        unsafe_allow_html=True,
    )


def render_frontier_guide(mode: str) -> None:
    """Pedagogical card below Chart 3 (cost-residual frontier & book path)."""
    if mode == "manual":
        mode_col = (
            "Votre parcours dans le plan coût–résidu",
            (
                "Votre trajectoire sarcelle part de (0"
                f"{NNBSP}%, 100{NNBSP}%) et progresse à chaque position ajoutée "
                "(1, 2, 3…). Une bonne option fait chuter le résidu presque "
                "verticalement pour un faible coût, vers la zone verte du défi."
            ),
        )
    elif mode == "variance":
        mode_col = (
            "Pourquoi la variance minimale s’écarte de la frontière",
            (
                "La frontière violette optimise les buckets de vega à t = 0, alors "
                "que le mode variance minimale régresse le payoff terminal sur des "
                "trajectoires simulées. Son losange orange peut donc se placer au-"
                "dessus de la frontière vega tout en réduisant mieux la dispersion "
                "du résultat."
            ),
        )
    else:
        mode_col = (
            "Rôle du poids du coût",
            (
                "Chaque point de la courbe violette correspond à une pénalité "
                "différente sur la demi-fourchette. Augmenter le poids du coût "
                "déplace le book vers la gauche (moins cher) au prix d’un résidu "
                "un peu plus élevé (vers le haut)."
            ),
        )

    cols = (
        (
            "Origine du coût de mise en place",
            (
                "Acheter ou vendre une option liquide coûte sa demi-fourchette "
                "bid-ask, pondérée par la quantité absolue |q|. Les options très "
                "hors de la monnaie ou à longue échéance affichent des fourchettes "
                "plus larges, qui rognent directement la marge d’émission."
            ),
        ),
        mode_col,
        (
            "Lire l’efficience comme en gestion de portefeuille",
            (
                "Tout book situé au-dessus et à droite de la courbe violette est "
                "dominé"
                f"{NNBSP}: l’optimiseur atteint un résidu plus faible pour le même "
                "budget, ou le même résidu pour moins cher. L’objectif n’est jamais "
                "un résidu de 0"
                f"{NNBSP}% à n’importe quel prix."
            ),
        ),
    )
    takeaway = (
        "Point clé pour le desk"
        f"{NNBSP}: la couverture réelle est toujours un arbitrage économique "
        "entre précision des sensibilités et coûts de transaction. Le dernier "
        "décile de vega coûte souvent plus cher en fourchette qu’il ne protège "
        "en risque."
    )
    st.markdown(
        _card_html(
            "Guide de lecture · Arbitrage coût de mise en place contre résiduel",
            cols,
            takeaway,
        ),
        unsafe_allow_html=True,
    )

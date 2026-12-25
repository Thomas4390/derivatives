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
3. Chart 2 guide (4-Greek P&L balance & spot profile): standardized P&L shocks
   at S0, Gamma/Theta carry trade-off, and spot profiles (Gamma, Delta, Vega,
   Value) near barriers and triggers.
4. Chart 3 guide (book architecture & shield survival, or cost-residual
   frontier): K × T positioning, shield expiry calendar mismatch, bridge to
   Backtester's dynamic 3D stress, and secondary bid-ask efficiency frontier.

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
                "Sur un billet à capital protégé plafonné, l’investisseur détient "
                "un call spread (achat du call de départ et vente du call plafond). "
                "Le desk porte le miroir exact de ce spread\u202f: il achète et vend "
                "des vanilles pour répliquer ces deux jambes. Selon la pente du smile "
                "et la proximité du plafond, le call plafond peut dominer le vega et "
                "rendre la note courte en vega (donc le desk net long en vega)."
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


def render_stepwise_guide(model: str, mode: str, *, view: str | None = None) -> None:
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
                "À gauche, une barre sarcelle montre l’empreinte vega réelle du "
                "desk sur la position ajoutée (même signe que la carte à gauche), "
                "tandis que les barres violettes mesurent le résiduel restant. À "
                f"droite, la courbe part de 100{NNBSP}% (note seule) et tend vers "
                f"0{NNBSP}% quand la couverture neutralise la note."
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
    ts: TermSheet,
    neutralize_delta: bool,
    *,
    mode: str = "buckets",
    metric: str = "Gamma",
) -> None:
    """Pedagogical card below Chart 2 (4-Greek P&L balance & spot profile)."""
    if ts.kind == "capital_protected":
        if ts.cap is not None:
            barrier_note = (
                "Sur un billet à capital protégé plafonné, la convexité change "
                "de signe entre le strike initial (gamma positif) et le plafond "
                "(gamma négatif). Les calls placés près de ces niveaux modèlent "
                "ce profil de gamma et son coût de theta."
            )
        else:
            barrier_note = (
                "Sur un billet à capital protégé sans plafond, la courbure se "
                f"concentre autour du strike de départ (100{NNBSP}%). Des calls "
                "acheteurs compensent le gamma et le vega en contrepartie d’un "
                "theta négatif sur les options."
            )
    elif ts.kind == "reverse_convertible":
        barrier_note = (
            "À l’approche de la barrière KI, la falaise du put activant "
            "engendre un pic de gamma et un basculement de vega. Placer des "
            "puts près de ce seuil courbe la couverture face à un choc baissier."
        )
    else:
        barrier_note = (
            "Sur un Phénix, deux zones concentrent la convexité"
            f"{NNBSP}: la barrière KI à la baisse (risque en capital) et le "
            "seuil de rappel à la hausse (extinction anticipée). Les losanges "
            "noirs situent vos strikes face à ces deux zones critiques."
        )

    if mode == "variance":
        balance_note = (
            "Les 4 barres du haut mettent Delta (+5"
            f"{NNBSP}% S), Gamma (±10{NNBSP}% S), Vega (+5 pts σ) et Theta "
            "(1 mois) sur la même échelle en\u202f% du nominal (Note + "
            "Couverture = Net). En variance minimale, la régression vise le "
            "P&L global sans forcer un delta nul en S₀."
        )
    elif neutralize_delta:
        balance_note = (
            "Les 4 barres du haut mettent Delta (+5"
            f"{NNBSP}% S), Gamma (±10{NNBSP}% S), Vega (+5 pts σ) et Theta "
            "(1 mois) sur la même échelle en\u202f% du nominal (Note + "
            "Couverture = Net). Le sous-jacent annule la barre Delta en S₀ "
            "(à paramètres figés), révélant le gamma résiduel et le portage "
            "mensuel (Theta)."
        )
    else:
        balance_note = (
            "Les 4 barres du haut mettent Delta (+5"
            f"{NNBSP}% S), Gamma (±10{NNBSP}% S), Vega (+5 pts σ) et Theta "
            "(1 mois) sur la même échelle en\u202f% du nominal. La "
            "neutralisation automatique du delta est coupée, laissant une "
            "exposition directionnelle immédiate en S₀."
        )

    metric_notes: dict[str, str] = {
        "Gamma": (
            "La courbe du bas trace le Gamma selon le spot. Un écart marqué "
            "près d’une barrière indique où le delta du book décrochera vite "
            "si le marché accélère."
        ),
        "Delta": (
            "La courbe du bas trace le Delta selon le spot. L’écart entre "
            "Note vendue et Couverture construite indique la quantité de "
            "sous-jacent à traiter pour rebalancer le book."
        ),
        "Vega": (
            "La courbe du bas trace le Vega selon le spot (effet vanna). Même "
            "si le vega est annulé en S₀, une baisse vers la barrière KI peut "
            "rouvrir une forte exposition à la volatilité."
        ),
        "Valeur": (
            "La courbe du bas compare la variation de valeur V(S) − V(S₀). La "
            "zone ombrée mesure le P&L instantané non couvert si le spot saute "
            "sans variation de volatilité."
        ),
    }
    profile_col = metric_notes.get(metric, metric_notes["Gamma"])

    cols = (
        ("Bilan des 4 Grecs en S₀", balance_note),
        ("Zones de convexité et arbitrage Gamma–Theta", barrier_note),
        (f"Lire le profil spot ({metric})", profile_col),
    )
    takeaway = (
        "Point clé pour le desk"
        f"{NNBSP}: neutraliser Delta et Vega en S₀ ne supprime ni le risque "
        "de convexité (Gamma) ni le portage temporel (Theta). Acheter de la "
        "convexité protège contre les grands mouvements mais se paie chaque "
        "mois en Theta."
    )
    st.markdown(
        _card_html(
            "Guide de lecture · Bilan des Grecs et profil spot",
            cols,
            takeaway,
        ),
        unsafe_allow_html=True,
    )


def render_frontier_guide(
    mode: str, *, view: str = "Architecture & survie"
) -> None:
    """Pedagogical card below Chart 3 (architecture & survival, or frontier)."""
    if view == "Frontière coût–résidu":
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
                    "La frontière violette optimise les buckets de vega à t = 0, "
                    "alors que le mode variance minimale régresse le payoff terminal "
                    "sur des trajectoires simulées. Son losange orange peut donc se "
                    "placer au-dessus de la frontière vega tout en réduisant mieux "
                    "la dispersion du résultat."
                ),
            )
        else:
            mode_col = (
                "Rôle du poids du coût",
                (
                    "Chaque point de la courbe violette correspond à une pénalité "
                    "différente sur la demi-fourchette. Augmenter le poids du coût "
                    "déplace le book vers la gauche (moins cher) au prix d’un "
                    "résidu un peu plus élevé (vers le haut)."
                ),
            )

        cols = (
            (
                "Origine du coût de mise en place",
                (
                    "Acheter ou vendre une option liquide coûte sa demi-fourchette "
                    "bid-ask, pondérée par la quantité absolue |q|. Les options "
                    "très hors de la monnaie ou à longue échéance affichent des "
                    "fourchettes plus larges, qui rognent la marge d’émission."
                ),
            ),
            mode_col,
            (
                "Lire l’efficience comme en gestion de portefeuille",
                (
                    "Tout book situé au-dessus et à droite de la courbe violette "
                    "est dominé"
                    f"{NNBSP}: l’optimiseur atteint un résidu plus faible pour le "
                    "même budget, ou le même résidu pour moins cher. L’objectif "
                    "n’est jamais un résidu de 0"
                    f"{NNBSP}% à n’importe quel prix."
                ),
            ),
        )
        takeaway = (
            "Point clé pour le desk"
            f"{NNBSP}: la couverture réelle est toujours un arbitrage économique "
            "entre précision des sensibilités et coûts de transaction. Le dernier "
            "décile de vega coûte souvent plus cher en fourchette qu’il ne "
            "protège en risque."
        )
        st.markdown(
            _card_html(
                "Guide de lecture · Arbitrage coût de mise en place contre résiduel",
                cols,
                takeaway,
            ),
            unsafe_allow_html=True,
        )
        return

    if mode == "manual":
        calendar_note = (
            "L’escalier violet à droite part de 100"
            f"{NNBSP}% en t = 0 et chute à chaque échéance de vos jambes "
            "manuelles. Choisir des échéances trop courtes laisse la note nue "
            "en fin de vie, alors que des options trop longues survivent à un "
            "rappel anticipé."
        )
    elif mode == "variance":
        calendar_note = (
            "En variance minimale, la régression sélectionne les maturités qui "
            "expliquent le mieux le P&L simulé. L’escalier violet montre "
            "précisément quand ce bouclier s’éteint face aux observations et "
            "au premier rappel de la note."
        )
    else:
        calendar_note = (
            "L’optimiseur par buckets place souvent des vanilles sur plusieurs "
            "échéances intermédiaires pour épouser la structure par terme du "
            "vega. Chaque marche à droite marque la date exacte où une partie "
            "du bouclier expire (décalage de maturité)."
        )

    cols = (
        (
            "Lire la carte K × T du book",
            (
                "Chaque bulle place une option par strike (% du spot) et par "
                "échéance"
                f"{NNBSP}: sarcelle pour un achat, orange pour une vente, "
                "cercle pour un call, losange pour un put, et diamètre "
                "proportionnel au poids en vega. Sous modèles à smile 2D, le "
                "fond discret signale où se concentre le vega de la note."
            ),
        ),
        ("Survie du bouclier et décalage de maturité", calendar_note),
        (
            "Pont vers le Backtester 3D dynamique",
            (
                "Les dates de chute de l’escalier annoncent exactement les "
                "marches de dissipation visibles dans l’onglet Backtester"
                f"{NNBSP}: dès qu’une vanille expire (Tₘ ≤ t), elle ne protège "
                "plus contre un choc ultérieur de spot ou de volatilité."
            ),
        ),
    )
    takeaway = (
        "Point clé pour le desk"
        f"{NNBSP}: couvrir une note structurée n’est pas seulement choisir "
        "les bons strikes à t = 0, c’est aussi gérer le calendrier d’expiration "
        "des vanilles face aux dates de rappel et à l’échéance finale."
    )
    st.markdown(
        _card_html(
            "Guide de lecture · Architecture du book et survie du bouclier",
            cols,
            takeaway,
        ),
        unsafe_allow_html=True,
    )

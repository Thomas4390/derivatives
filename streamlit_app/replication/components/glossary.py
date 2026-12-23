"""
Collapsible per-chart financial glossary for the replication app
================================================================

Defines every important financial and visual term appearing across all 16
charts of the five tabs (Structurer, Pricer, Mesurer, Couvrir, Backtester).
Each entry pairs a rigorous French definition with a concrete explanation of
how that element behaves in its specific chart, optionally filtered by product
kind and dynamically enriched with the active ``TermSheet`` clauses.

``plot_chart`` calls ``render_chart_glossary`` automatically under every chart
so the collapsed expander appears uniformly throughout the application.

Author: Thomas Vaudescal
Created: 2026
"""

from __future__ import annotations

import html
from collections.abc import Sequence
from dataclasses import dataclass

import streamlit as st

from streamlit_app.replication.components.format import (
    NNBSP,
    fr_pct_trim,
    fr_years,
)
from streamlit_app.replication.services.termsheet import TermSheet

__all__ = [
    "CHART_GLOSSARY",
    "GLOSSARY_EXPANDER_LABEL",
    "GlossaryEntry",
    "glossary_entries_for",
    "glossary_html",
    "render_chart_glossary",
]

GLOSSARY_EXPANDER_LABEL = "📖 Définitions des termes de ce graphique"

_FREQ_LABELS: dict[str, str] = {
    "monthly": "mensuelle",
    "quarterly": "trimestrielle",
    "semi_annual": "semestrielle",
    "annual": "annuelle",
}

_MONITORING_LABELS: dict[str, str] = {
    "continuous": "suivi continu",
    "discrete": "suivi discret aux dates d’observation",
    "maturity": "suivi européen à l’échéance",
}


@dataclass(frozen=True)
class GlossaryEntry:
    """One glossary card: term name, general definition, and chart behavior."""

    term: str
    definition: str
    behavior: str
    kinds: tuple[str, ...] | None = None


def _entry(
    term: str,
    definition: str,
    behavior: str,
    *,
    kinds: tuple[str, ...] | None = None,
) -> GlossaryEntry:
    return GlossaryEntry(
        term=term,
        definition=definition,
        behavior=behavior,
        kinds=kinds,
    )


CHART_GLOSSARY: dict[str, tuple[GlossaryEntry, ...]] = {
    # --- Tab 1: Structurer (3 charts) --------------------------------------------
    "structure_waterfall_chart": (
        _entry(
            "Obligation zéro-coupon",
            "Titre obligataire qui ne verse aucun coupon intermédiaire et "
            "rembourse le capital garanti à l’échéance, valorisé par "
            "actualisation au taux sans risque.",
            "C’est la brique socle du panneau 1, plate en fonction du spot "
            "courant Sₜ et identique sous tous les modèles. Quand le temps t "
            "avance vers l’échéance T, sa valeur remonte régulièrement vers "
            "son remboursement final (effet pull-to-par).",
        ),
        _entry(
            "Put down-and-in / Put vanille activé",
            "Option de vente à barrière vendue par l’investisseur, qui ne "
            "l’expose à la baisse du sous-jacent sous S₀ que si la barrière KI "
            "est franchie. Une fois la barrière touchée, elle devient un put "
            "vanille ATM activé.",
            "Sa contribution est négative (courbe ou barre rouge) car "
            "l’investisseur cède ce risque de baisse pour financer les coupons. "
            "Près de l’échéance, la transition en KI se raidit en falaise, "
            "tandis que dans le scénario barrière déjà touchée la brique passe "
            "en «\u00a0Put vanille activé\u00a0» avec une pente lisse sous "
            f"100{NNBSP}%.",
            kinds=("phoenix", "reverse_convertible"),
        ),
        _entry(
            "Rappel anticipé (avance en capital)",
            "Mécanisme d’autocall qui rembourse le nominal par anticipation "
            "dès que le sous-jacent atteint ou dépasse le seuil de rappel à une "
            "date d’observation autorisée.",
            "Sa contribution apparaît en bleu positif car recevoir le pair "
            "plus tôt économise l’actualisation entre la date de rappel et "
            "l’échéance finale. Les coupons futurs perdus en cas de rappel "
            "sont déjà déduits dans la brique Coupons, ce qui évite toute "
            "confusion de signe.",
            kinds=("phoenix",),
        ),
        _entry(
            "Coupons conditionnels et mémoire",
            "Flux périodiques versés à chaque date d’observation où le "
            "sous-jacent clôture au-dessus du seuil de coupon. L’effet mémoire "
            "met en réserve les coupons manqués pour les rattraper dès le "
            "prochain franchissement.",
            "La brique bleue décroît par paliers sur la trajectoire temporelle "
            "à chaque détachement passé. Au-dessus du seuil de rappel, la "
            "probabilité de sortie anticipée réduit le nombre de coupons "
            "restants espérés, tandis que des coupons en mémoire relèvent "
            "nettement la courbe.",
            kinds=("phoenix",),
        ),
        _entry(
            "Coupons fixes",
            "Intérêts périodiques garantis versés à chaque date prévue jusqu’à "
            "l’échéance, quel que soit le niveau du sous-jacent.",
            "La courbe bleue reste horizontale en fonction du spot courant Sₜ, "
            "puis descend par marches régulières sur la trajectoire temporelle "
            "à chaque paiement détaché. Sa valeur est financée en grande "
            "partie par la prime du put KI vendu.",
            kinds=("reverse_convertible",),
        ),
        _entry(
            "Call ATM et call plafond",
            "Le call acheté à la monnaie (ATM, strike S₀) délivre la "
            "participation à la hausse du sous-jacent. Lorsqu’un plafond "
            "existe, un call vendu au strike plafond forme un call spread qui "
            "borne le gain maximal.",
            "Dans le panneau 2, le call acheté (bleu) ajoute de la valeur et "
            "forme un coude en S₀ à l’échéance. Le call plafond vendu (rouge) "
            "en retranche au-dessus du plafond pour abaisser le coût de "
            "l’option et financer une participation plus élevée.",
            kinds=("capital_protected",),
        ),
        _entry(
            "Coût de réplication",
            "Somme exacte des briques valorisées au taux sans risque "
            "(obligation zéro-coupon, options et coupons), représentant le "
            "coût théorique de fabrication de la note pour le desk.",
            "C’est la courbe noire pleine du panneau 3 et de la trajectoire "
            "temporelle, ainsi que le premier sous-total de la cascade. Elle "
            "vérifie à chaque instant t et chaque spot Sₜ l’identité exacte "
            "avec les briques élémentaires.",
        ),
        _entry(
            "Financement émetteur (spread)",
            "Avantage d’actualisation issu du spread de crédit de la banque "
            "émettrice, qui actualise sa dette structurée au taux sans risque "
            "augmenté de son spread de financement.",
            "Il ouvre l’écart visible entre le coût de réplication sans risque "
            "et la valeur estimée (bande entre les deux courbes en panneau 3 "
            "et vue trajectoire, barre rouge en cascade). Cet écart diminue "
            f"régulièrement avec le temps restant et s’annule à 0{NNBSP}% à "
            "l’échéance T.",
        ),
        _entry(
            "Valeur estimée",
            "Juste valeur de marché de la note en tant que dette émetteur, "
            "égale au coût de réplication diminué de l’avantage de financement "
            "(flux actualisés à r + spread).",
            "C’est la courbe nette en panneau 3, la barre encadrée de la "
            "cascade et la grandeur comparée en mode multi-scénarios. En cours "
            "de vie, la balance financement la présente comme valeur de marché "
            "(dette émetteur) face aux briques actives.",
        ),
        _entry(
            "Marge émetteur et écart au pair",
            f"À l’émission (t = 0, S = 100{NNBSP}%), la marge émetteur "
            f"(100{NNBSP}% − valeur estimée) rémunère structuration, "
            "distribution et couverture. En cours de vie (t > 0), l’écart au "
            "pair mesure la décote ou surcote de la valeur estimée face au "
            "nominal.",
            "La dernière phase de la cascade distingue la marge initiale à "
            "t = 0 de l’écart au pair en cours de vie (signé comme Δ pair en "
            "panneau 3). La vue Comparer montre en outre la différence directe "
            "de valeur entre plusieurs scénarios d’état.",
        ),
        _entry(
            "Barrière KI, seuil coupon et seuil de rappel",
            "Niveaux contractuels exprimés en pourcentage du fixing S₀ qui "
            "régissent l’activation de la perte en capital (KI), le versement "
            "des coupons et le remboursement anticipé.",
            "Les repères verticaux séparent les régimes sur l’axe du spot. En "
            "suivi continu avec barrière intacte, la bande grisée S ≤ KI est "
            "exclue car un spot courant sur ou sous la barrière aurait déjà "
            "activé le put.",
            kinds=("phoenix", "reverse_convertible"),
        ),
        _entry(
            "Spot courant Sₜ et décrément AR",
            "Le spot courant Sₜ (en pourcentage de S₀) fixe la coupe "
            "verticale analysée. Un indice à rendement ajusté (AR) réinvestit "
            "les dividendes puis soustrait un décrément annuel fixe en "
            "pourcentage ou en points.",
            "Déplacer Sₜ dans la barre latérale met à jour le repère vertical "
            "de l’équation ainsi que les montants exacts de la cascade, de la "
            "balance et de la trajectoire temporelle. Un décrément AR abaisse "
            "la dérive risque neutre et renchérit la protection baissière.",
        ),
    ),
    "structure_journey_cases_chart": (
        _entry(
            "Trajectoires sous mesure risque neutre Q",
            "Scénarios de marché simulés sous la probabilité de valorisation "
            "Q, où la dérive espérée du sous-jacent vaut le taux sans risque "
            "net des dividendes ou du décrément.",
            "Toutes les courbes, compteurs et probabilités d’issues reflètent "
            "le coût de réplication du desk sous Q, et non une prévision de "
            "rendement historique réel.",
        ),
        _entry(
            "Trajectoire type et dépendance au chemin",
            "Chemin représentatif (médian en flux total) illustrant chaque "
            "issue possible et montrant que l’ordre des événements compte "
            "autant que le niveau final.",
            "Le panneau du haut suit le niveau du sous-jacent face aux "
            "barrières et celui du bas cumule en escalier coupons et capital. "
            "Chaque courbe se fige dès que sa note se termine.",
        ),
        _entry(
            "Seuil de rappel (★) et période non rappelable",
            "Niveau d’autocall déclenchant le remboursement anticipé du "
            "nominal à une date de constatation, éventuellement précédé d’une "
            "fenêtre initiale non rappelable.",
            "L’étoile ★ repère l’instant exact du rappel anticipé qui éteint "
            "la note avant l’échéance. La zone grisée à gauche rappelle que le "
            "rappel reste désactivé durant la période non rappelable.",
            kinds=("phoenix",),
        ),
        _entry(
            "Barrière KI (◆) et mode de suivi",
            "Seuil activant la perte conditionnelle en capital, surveillé en "
            "continu, aux dates d’observation discrètes ou uniquement à "
            "l’échéance finale (barrière européenne).",
            "Le losange ◆ indique la touche de la barrière KI. En barrière "
            "européenne, la porte rouge verticale en t = T montre que seuls "
            "les niveaux finaux sous la KI entraînent une perte en capital.",
            kinds=("phoenix", "reverse_convertible"),
        ),
        _entry(
            "Plancher garanti et plafond de participation",
            "Protection minimale du capital à l’échéance associée à une "
            "participation à la hausse au-dessus du fixing S₀, limitée par un "
            "plafond lorsqu’il est prévu.",
            "Les bandes colorées distinguent les zones Protection, "
            "Participation et Plafond. Les baisses intermédiaires n’affectent "
            "jamais le remboursement minimal à l’échéance.",
            kinds=("capital_protected",),
        ),
        _entry(
            "Faisceau des N chemins et enveloppe P10–P90",
            "Superposition des N premières simulations colorées par issue "
            "finale, résumée par la médiane et la bande des 10ᵉ et 90ᵉ "
            "centiles des notes encore en vie.",
            "En vue Faisceau, le curseur dévoile progressivement les chemins "
            "et met à jour les compteurs d’issues ainsi que leur marge "
            f"d’incertitude statistique à 95{NNBSP}%.",
        ),
        _entry(
            "Nuage des payoffs et flux cumulés non actualisés",
            "Total brut des coupons et du capital encaissés jusqu’à la date "
            "courante, tracé en fonction du niveau du sous-jacent figé à "
            "l’arrêt de chaque note.",
            f"Les points partent de (100{NNBSP}%, 0{NNBSP}%), montent par "
            "paliers à chaque coupon puis se posent sur le profil de capital à "
            "l’échéance. L’histogramme à droite résume ces flux bruts, qui ne "
            "sont pas actualisés et ne constituent pas le prix.",
        ),
        _entry(
            "Probabilités d’issues",
            "Répartition en pourcentage des trajectoires entre chaque date de "
            "rappel anticipé, le remboursement au pair ou protégé et la perte "
            "en capital à l’échéance.",
            f"En vue Probabilités d’issues, les barres somment à 100{NNBSP}% "
            "et synthétisent directement la durée de vie espérée ainsi que la "
            "fréquence de perte en capital sous Q.",
        ),
    ),
    "structure_surface_chart": (
        _entry(
            "Surface de valeur V(S, τ)",
            "Valorisation de la note en pourcentage du nominal en fonction du "
            "spot S (en pourcentage de S₀) et du temps restant τ jusqu’à "
            "l’échéance.",
            "Le relief 3D à gauche donne l’intuition des pentes et des zones "
            "courbes, tandis que la carte 2D à droite partage la même échelle "
            "de couleur pour lire des niveaux exacts sans perspective.",
        ),
        _entry(
            "Temps restant τ",
            "Durée résiduelle avant l’échéance finale, égale à τ = T − t (en "
            "années).",
            "Quand τ est grand, la valeur temps adoucit le profil. Lorsque τ "
            "tend vers 0, la surface épouse le payoff terminal et chaque seuil "
            "devient nettement plus abrupt.",
        ),
        _entry(
            "Falaise de la barrière KI",
            "Rupture de valeur autour de la barrière activante KI lorsque le "
            "remboursement bascule entre le pair et la baisse du sous-jacent.",
            "La ligne noire tracée sur le relief et sur la carte 2D suit la "
            "barrière KI. À courte maturité restante, les courbes de niveau "
            "s’y écrasent en falaise verticale, concentrant delta et gamma.",
            kinds=("phoenix", "reverse_convertible"),
        ),
        _entry(
            "Plancher de protection et plafond",
            "Valeur minimale actualisée assurée par le zéro-coupon sous S₀ et "
            "coude de participation haussière jusqu’au plafond éventuel.",
            "Sous S₀, le relief repose sur le plancher obligataire qui remonte "
            "vers le niveau garanti quand τ diminue. Au-dessus de S₀, la pente "
            "suit la participation puis s’aplatit au plafond.",
            kinds=("capital_protected",),
        ),
        _entry(
            "Compromis de structuration 3D",
            "Grille 3D faisant varier simultanément deux clauses du term sheet "
            "(barrières, marge visée ou participation et plafond) pour calculer "
            "le coupon équitable ou la valeur correspondante.",
            "Accessible dans les paramètres d’affichage, cette vue marque la "
            "fiche active par un point et un losange noirs afin de mesurer "
            "directement le coût en coupon d’une protection plus forte.",
        ),
        _entry(
            "Courbes de niveau (iso-valeurs)",
            "Lignes joignant les points de la grille qui produisent exactement "
            "la même valeur de note ou le même coupon équitable.",
            "Des courbes très rapprochées sur le panneau de droite signalent "
            "une forte sensibilité locale, tandis qu’un espacement large "
            "indique une zone presque insensible.",
        ),
    ),
    # --- Tab 2: Pricer (3 charts) ------------------------------------------------
    "price_model_risk_surface_chart": (
        _entry(
            "Risque de modèle ΔV(S, τ)",
            "Différence de valorisation entre deux modèles pourtant calibrés "
            "sur les mêmes options vanilles du marché, due à leurs hypothèses "
            "distinctes sur la dynamique future du spot et de la volatilité.",
            "En mode Paire (B − A), le rouge indique que B cote au-dessus de A "
            "et le bleu qu’il cote en dessous. Les crêtes révèlent où les "
            "modèles divergent dès que le marché s’écarte du fixing initial.",
        ),
        _entry(
            "Dispersion multi-modèles (max − min)",
            "Écart maximal à chaque coordonnée (S, τ) entre le modèle le plus "
            "cher et le modèle le moins cher parmi tous les modèles actifs.",
            "En mode Dispersion, la teinte prune foncée localise les zones de "
            "spot et de maturité restante où l’incertitude de modèle culmine.",
        ),
        _entry(
            "Point d’émission (S₀, T)",
            f"Coordonnée d’aujourd’hui, au spot initial S = 100{NNBSP}% et à "
            "la maturité pleine τ = T.",
            "Le point noir étiqueté «\u00a0t = 0\u00a0» relie la surface aux "
            "écarts affichés en tête de l’onglet Pricer. Un écart modéré en ce "
            "point peut masquer un risque important près des seuils.",
        ),
        _entry(
            "Nombres aléatoires communs (CRN)",
            "Méthode utilisant les mêmes tirages aléatoires sous-jacents pour "
            "évaluer deux modèles afin de réduire le bruit Monte-Carlo dans "
            "leur différence.",
            "Les CRN font ressortir la différence pure de dynamique (skew, "
            "sauts, volatilité stochastique) et permettent à la surface de "
            "s’aplatir proprement dans les zones linéaires.",
        ),
        _entry(
            "Dynamiques de modèles (skew, sauts, vol stochastique)",
            f"Hypothèses propres à chaque famille{NNBSP}: volatilité plate (GBM), "
            "volatilité stochastique corrélée (Heston), sauts de prix (Merton, "
            "Bates) ou variance discrète persistante (GARCH).",
            "Opposer GBM à un modèle à skew ou sauts fait apparaître des "
            "vallées et des crêtes autour des barrières ou des plafonds, "
            "particulièrement vives à courte maturité restante.",
        ),
        _entry(
            "Seuils contractuels et aplatissement aux extrêmes",
            "Barrières KI, seuils de coupon, seuils de rappel ou plafond qui "
            "concentrent la convexité, par contraste avec les extrêmes où le "
            "payoff devient linéaire ou quasi certain.",
            "Les lignes verticales pointillées repèrent les zones de relief "
            "maximal. Aux extrêmes, la propriété de martingale fait converger "
            "tous les modèles vers le même prix et ramène ΔV vers zéro.",
        ),
    ),
    "price_convergence_chart": (
        _entry(
            "Prix Monte-Carlo",
            "Estimation numérique du prix de la note par moyenne des flux "
            "actualisés sur N trajectoires simulées sous la mesure risque "
            "neutre Q.",
            "Chaque ligne suit le prix estimé d’un modèle à mesure que N "
            "augmente sur l’axe horizontal logarithmique.",
        ),
        _entry(
            f"Intervalle de confiance à 95{NNBSP}%",
            "Fourchette de ± 1,96 erreur type autour du prix estimé, qui "
            f"encadre la vraie espérance théorique dans 95{NNBSP}% des "
            "simulations indépendantes.",
            "La bande colorée autour de chaque courbe mesure le bruit "
            "numérique. Tant que deux bandes se recouvrent, l’écart entre "
            "modèles n’est pas statistiquement établi.",
        ),
        _entry(
            "Décroissance en 1 / √N",
            "Loi statistique selon laquelle l’erreur type d’un estimateur "
            "Monte-Carlo standard diminue comme l’inverse de la racine carrée "
            "du nombre de trajectoires.",
            "Sur l’axe logarithmique, chaque bande forme un entonnoir "
            "régulier. Diviser la largeur de l’intervalle par deux demande "
            "quatre fois plus de trajectoires standard.",
        ),
        _entry(
            "Réduction de variance (antithétiques, Sobol, contrôle)",
            f"Techniques qui diminuent la variance sans biaiser le prix{NNBSP}: "
            "paires de tirages opposés (antithétiques), séquences quasi "
            "aléatoires (Sobol) ou ancrage sur un prix connu (variable de "
            "contrôle).",
            "Activer ces options dans le panneau gauche resserre les bandes "
            "plus tôt vers la gauche, rendant l’écart entre modèles lisible "
            "avec moins de trajectoires.",
        ),
        _entry(
            "Séparation des bandes et risque de modèle",
            "Seuil où la distance entre deux prix dépasse nettement leur "
            "erreur type combinée, prouvant une divergence due aux modèles et "
            "non au hasard numérique.",
            "Dès que deux bandes colorées ne se chevauchent plus, augmenter N "
            f"ne supprimera plus l’écart{NNBSP}: c’est du vrai risque de modèle.",
        ),
    ),
    "price_attribution_chart": (
        _entry(
            "Modèle de référence (ligne zéro)",
            "Modèle servant de base de comparaison (GBM par défaut lorsqu’il "
            "est sélectionné) par rapport auquel chaque écart est mesuré.",
            "La ligne verticale pointillée en 0 marque la référence. À droite, "
            "le modèle valorise plus haut que la référence, et à gauche plus "
            "bas.",
        ),
        _entry(
            "Zéro-coupon invariant",
            "Brique obligataire qui ne dépend que du taux sans risque et de "
            "l’échéance, et conserve donc exactement la même valeur sous tous "
            "les modèles.",
            "Son écart face à la référence vaut toujours zéro. Il s’annule "
            "entièrement, laissant tout le risque de modèle aux options et aux "
            "coupons.",
        ),
        _entry(
            "Contribution Δ Options",
            "Écart de valeur de la brique optionnelle entre le modèle analysé "
            "et la référence, exprimé en pourcentage du nominal.",
            "Les barres rouges isolent l’impact du skew, des sauts et de la "
            "volatilité stochastique sur les options intégrées à la note.",
        ),
        _entry(
            "Contribution Δ Coupons",
            "Écart de valeur actuelle des coupons espérés entre le modèle "
            "analysé et la référence, en pourcentage du nominal.",
            "Les barres bleues sont actives quand les coupons dépendent de la "
            "trajectoire et du rappel anticipé (Phénix), et restent nulles "
            "pour des coupons fixes ou un produit sans coupon.",
        ),
        _entry(
            f"Écart net Δ Prix et IC 95{NNBSP}% (losange noir)",
            "Somme algébrique de Δ Options et Δ Coupons assortie de sa barre "
            f"d’erreur à 95{NNBSP}% calculée à partir des erreurs types "
            "combinées.",
            "Un losange noir près de zéro peut cacher deux barres rouge et "
            "bleue opposées et importantes. Cette compensation à t = 0 se "
            "brise dès que le marché bouge.",
        ),
    ),
    # --- Tab 3: Mesurer (4 charts) -----------------------------------------------
    "measure_spot_greeks_chart": (
        _entry(
            "Delta (∂V / ∂S)",
            "Variation de la valeur de la note pour une hausse de 1 point du "
            "sous-jacent, exprimée en pourcentage du nominal par point de "
            "spot.",
            "Le delta indique la pente locale de la note et fixe la position "
            "en sous-jacent à détenir pour se couvrir. Ses pics se concentrent "
            "autour des barrières à l’approche des dates d’observation.",
        ),
        _entry(
            "Gamma (∂²V / ∂S²)",
            "Taux de variation du delta par rapport au spot (convexité de la "
            "note), exprimé en pourcentage du nominal par point de spot au "
            "carré.",
            "Des pics aigus rouges ou bleus signalent le risque de pin près "
            f"d’une barrière ou d’un plafond{NNBSP}: le delta change alors très vite "
            "et la couverture doit être réajustée fréquemment.",
        ),
        _entry(
            "Vega (∂V / ∂σ)",
            "Sensibilité de la valeur de la note à une hausse parallèle de 1 "
            "point de la volatilité implicite, en pourcentage du nominal par "
            "point de vol.",
            "Selon la position du spot face aux barrières, au rappel ou au "
            "plafond, le vega peut changer de signe sur la surface, expliquant "
            "pourquoi un seul chiffre global ne suffit pas.",
        ),
        _entry(
            "Choc de volatilité Δσ et vanna",
            "Décalage parallèle de la volatilité de marché (en points de vol) "
            "autour de la ligne pointillée «\u00a0Vol marché\u00a0» (Δσ = 0). "
            "La pente du delta selon Δσ reflète le vanna (∂²V / ∂S ∂σ).",
            "Lire le relief le long de Δσ montre comment une hausse de "
            "volatilité étale les falaises de barrière et déplace le delta "
            "directionnel du book.",
        ),
        _entry(
            "Scénario d’état et zone S ≤ KI exclue",
            "Conditionnement sur le passé déjà réalisé à l’instant t (barrière "
            "intacte ou touchée, coupons accumulés en mémoire, ou variante "
            "sans plafond).",
            "L’état acquis transforme la géométrie des Greeks (disparition de "
            "la falaise KI dès qu’elle est touchée). En suivi continu intact, "
            "la bande grisée S ≤ KI est exclue car incompatible avec l’état.",
        ),
        _entry(
            "Point de vue et volatilité stochastique à v₀",
            "Convention de signe entre le desk (vendeur) et l’investisseur "
            "(détenteur), ainsi que l’ancrage de la variance instantanée en "
            "cours de vie pour les modèles stochastiques.",
            "Changer le point de vue inverse bleu (négatif) et rouge (positif) "
            "sur les Greeks sans changer la valeur. Pour les coupes en cours "
            "de vie des modèles à vol stochastique, la variance initiale reste "
            "maintenue à v₀ (décalée de Δσ).",
        ),
    ),
    "measure_spot_greeks_compare_chart": (
        _entry(
            "Échelle synchronisée multi-scénarios",
            "Verrouillage d’une même borne verticale et d’une même palette "
            "centrée sur zéro pour tous les scénarios comparés à chaque date t.",
            "En vues Reliefs 3D et Cartes 2D, des couleurs identiques "
            "correspondent exactement aux mêmes amplitudes, évitant tout "
            "biais d’échelle entre panneaux.",
        ),
        _entry(
            "Surface d’écart (B − A)",
            "Différence exacte point par point entre la sensibilité du "
            "scénario B et celle du scénario de référence A sur toute la "
            "grille spot × Δσ.",
            "En vue Écart, le rouge indique B supérieur à A, le bleu B "
            "inférieur à A et le blanc l’absence d’effet local du changement "
            "de scénario.",
        ),
        _entry(
            "Coupes 2D superposées à Δσ choisi",
            "Tranches en fonction du spot extraites à un niveau fixe de choc "
            "de volatilité (par défaut Δσ = 0), doublées des courbes d’écart "
            "Scénario − Référence.",
            "Le panneau du haut superpose les courbes de chaque scénario et "
            "celui du bas trace directement leur écart pour lire précisément "
            "les ruptures près des seuils.",
        ),
        _entry(
            "Nombres aléatoires communs (CRN)",
            "Réutilisation des mêmes tirages aléatoires pour simuler tous les "
            "scénarios comparés sur la même grille.",
            "Les CRN éliminent le bruit numérique dans B − A afin que chaque "
            "relief mesure l’effet pur d’un franchissement de barrière, de la "
            "mémoire de coupons ou d’un plafond.",
        ),
        _entry(
            "Effet d’état acquis (KI, mémoire, plafond)",
            "Changement de régime des Greeks causé par un événement de chemin "
            "déjà survenu ou par la suppression d’une clause de plafonnement.",
            "Opposer barrière intacte et barrière touchée isole la disparition "
            "du pic de gamma en KI, tandis que les coupons en mémoire "
            "amplifient la sensibilité autour du seuil de coupon.",
        ),
    ),
    "measure_buckets_chart": (
        _entry(
            "Vega par bucket (K × T)",
            "Sensibilité de la note à un choc de +1 point appliqué à une seule "
            "cotation de volatilité implicite de strike K et d’échéance T, en "
            "pourcentage du nominal par point de vol.",
            "Les reliefs rouges (vega positif) et bleus (vega négatif) "
            "localisent exactement quels strikes et maturités portent le "
            "risque de volatilité à couvrir dans l’onglet Couvrir.",
        ),
        _entry(
            "Jacobien de calibration",
            "Matrice reliant les paramètres internes d’un modèle (Heston, "
            "Merton, Bates, Heston-Nandi) aux cotations vanilles de marché "
            "utilisées pour sa calibration.",
            "Il projette les sensibilités paramétriques de la note sur chaque "
            "case K × T de la surface, avec un rang maximal borné par le "
            "nombre de paramètres du modèle.",
        ),
        _entry(
            "Volatilité forward et lecture sous GBM",
            "Volatilité implicite propre à chaque tranche d’échéance future, "
            "utilisée sous GBM qui suppose une volatilité indépendante du "
            "strike.",
            "Sous GBM, le graphique affiche des barres par intervalle de "
            f"maturité (avec erreurs types){NNBSP}: le modèle voit la structure par "
            "terme mais ignore le skew. Sous NGARCH-Q, seul un vega parallèle "
            "global est mesuré.",
        ),
        _entry(
            "Choc sur le term sheet",
            "Déplacement contrôlé d’une clause du produit (barrière KI décalée "
            "de 10 points, ou plafond et participation) pour observer la "
            "redistribution du vega par strike.",
            "Activée dans les paramètres d’affichage, cette vue compare les "
            "barres grises (avant) et violettes (après) sur la même échelle "
            "pour montrer comment le risque de vol suit les seuils du contrat.",
        ),
        _entry(
            "Signe du vega et cible de couverture",
            "Convention distinguant un vega acheteur (positif) d’un vega "
            "vendeur (négatif) selon le point de vue actif.",
            "Deux modèles affichant le même vega total peuvent concentrer "
            "leurs pics sur des strikes différents, imposant des choix "
            "d’options vanilles distincts pour la réplication.",
        ),
    ),
    "measure_vol_surface_chart": (
        _entry(
            "Volatilité implicite σ(K, T)",
            "Volatilité unique à injecter dans la formule de Black-Scholes "
            "pour égaler le prix de marché d’une option vanille de strike K "
            "et d’échéance T.",
            "Cette surface du marché synthétique fixe le prix de chaque "
            "option vanille liquide et ancre la calibration commune de tous "
            "les modèles de l’application.",
        ),
        _entry(
            "Skew (asymétrie en strike)",
            "Hausse de la volatilité implicite lorsque le strike baisse sous "
            "le spot, reflétant la cherté des puts protecteurs et la "
            "corrélation négative entre spot et volatilité.",
            "Sur le relief 3D comme sur les courbes de niveau, l’aile gauche "
            "(strikes bas) s’élève nettement au-dessus de la monnaie.",
        ),
        _entry(
            "Structure par terme",
            "Évolution de la volatilité implicite et de la pente du skew "
            "lorsque l’échéance T s’allonge.",
            "Le skew est très raide aux courtes maturités (sensibles aux "
            "chocs brusques) puis s’aplatit progressivement vers les "
            "échéances longues jusqu’à 5 ans.",
        ),
        _entry(
            "Strike relatif (% du spot) et monnaie (ATM)",
            f"Prix d’exercice exprimé en pourcentage du spot courant (100{NNBSP}% "
            f"à la monnaie, inférieur à 100{NNBSP}% pour les strikes baissiers, "
            f"supérieur à 100{NNBSP}% pour les strikes haussiers).",
            "Cette normalisation permet de lire directement la volatilité "
            "implicite au voisinage immédiat de la barrière KI, du fixing ou "
            "du plafond de la note.",
        ),
        _entry(
            "Plan plat GBM contre surface calibrée",
            "Contraste entre un modèle à volatilité constante (GBM) qui ne "
            "lit qu’un niveau plat à la monnaie et les modèles calibrés sur "
            "toute la nappe.",
            "Ignorer la pente du skew conduit GBM à sous-estimer le prix des "
            "options basses qui gouvernent le risque de barrière.",
        ),
    ),
    # --- Tab 4: Couvrir (3 charts) -----------------------------------------------
    "hedge_buckets_chart": (
        _entry(
            "Couverture statique par options vanilles",
            "Panier d’options européennes liquides (calls et puts) choisi pour "
            "compenser l’exposition en vega par bucket de la note vendue.",
            "Le relief Avant (note seule) et le relief Après (résiduel) "
            f"partagent la même échelle{NNBSP}: une couverture efficace aplatit "
            "progressivement le relief de droite étape après étape.",
        ),
        _entry(
            "Résiduel de vega (norme L2)",
            "Pourcentage de la norme euclidienne du vecteur de vega par bucket "
            "qui subsiste après ajout des positions du book.",
            f"La courbe du bas part de 100{NNBSP}% à l’étape 0 (note seule) "
            "et baisse à chaque option pertinente. Une option ajoutée dans le "
            "mauvais sens fait remonter le résiduel.",
        ),
        _entry(
            "Position ajoutée (marqueur sarcelle)",
            "Option vanille (sens achat ou vente, quantité, strike K et "
            "maturité T) qui entre dans le portefeuille à l’étape courante.",
            "Le marqueur sarcelle pointe le strike et l’échéance de l’option "
            "sur le relief résiduel, montrant que chaque vanille agit "
            "prioritairement dans sa zone locale.",
        ),
        _entry(
            "Rendements décroissants des positions",
            "Propriété selon laquelle les premières options piliers éliminent "
            "la majeure partie du vega tandis que les suivantes apportent des "
            "gains marginaux plus modestes.",
            "En mode optimiseur, les positions sont classées par réduction "
            "marginale du résiduel, révélant une chute rapide dès les "
            "premières étapes suivie d’un aplatissement.",
        ),
        _entry(
            "Objectif du défi manuel",
            f"Repère pédagogique visant à retirer au moins 70{NNBSP}% du vega "
            f"(résiduel sous 30{NNBSP}%) avec 3 options au plus et un coût "
            f"inférieur à 0,30{NNBSP}% du nominal.",
            "En construction manuelle, la ligne horizontale pointillée situe "
            f"le seuil des 30{NNBSP}% de résiduel à franchir vers le bas.",
        ),
    ),
    "hedge_profile_chart": (
        _entry(
            "Bilan des 4 Grecs en S₀ (chocs étalons)",
            f"Impacts P&L comparables en pourcentage du nominal à S₀ pour "
            f"Delta (+5{NNBSP}% spot), Gamma (±10{NNBSP}% spot), Vega (+5 pts "
            "vol) et Theta (1 mois), en signe du desk.",
            "Le panneau supérieur affiche Note vendue, Couverture et Résiduel "
            "net (Note + Couverture = Net) sur une échelle unique afin de "
            "repérer immédiatement le risque résiduel dominant.",
        ),
        _entry(
            "Arbitrage Gamma–Theta (convexité contre portage)",
            "Relation fondamentale selon laquelle acheter de la convexité "
            "(gamma positif) protège contre les grands écarts de spot mais "
            "coûte du portage temporel (theta négatif) chaque mois.",
            "Comparer les barres Gamma et Theta en haut révèle si le book "
            "paie ou encaisse du portage temporel pour amortir la courbure "
            "de la note structurée.",
        ),
        _entry(
            "Profil spot commutable (Gamma, Delta, Vega, Valeur)",
            "Coupe selon le niveau du sous-jacent comparant la note vendue et "
            "la couverture construite sur le Gamma, le Delta, le Vega (vanna) "
            "ou la valeur rebasée V(S) − V(S₀).",
            "Le panneau inférieur suit la métrique choisie au-dessus du "
            "graphique. La zone ombrée entre les deux courbes visualise "
            "l’écart résiduel qui s’ouvre loin de S₀.",
        ),
        _entry(
            "Strikes du book (losanges noirs)",
            "Prix d’exercice des options vanilles effectivement présentes "
            "dans le portefeuille de couverture actif.",
            "Les losanges noirs et leurs repères verticaux situent les coudes "
            "de la couverture face aux seuils clés de la fiche produit.",
        ),
        _entry(
            "Neutralité locale en S₀ contre risque de barrière",
            "Annulation du Delta et du Vega au spot initial S₀, qui ne "
            "garantit pas l’alignement des sensibilités lorsque le spot se "
            "rapproche d’une barrière ou d’un plafond.",
            "Même quand la barre Delta en haut vaut zéro, un écart marqué sur "
            "le profil Gamma ou Vega près d’un seuil indique où la couverture "
            "décrochera en cas de mouvement brusque.",
        ),
    ),
    "hedge_sweep_chart": (
        _entry(
            "Carte du book (K × T) et poids en vega",
            "Positionnement de chaque option active par strike (% du spot) et "
            "échéance (années), avec un diamètre proportionnel à sa "
            "contribution au bouclier vega.",
            "Sur le panneau gauche, sarcelle désigne un achat, orange une "
            "vente, un cercle un call et un losange un put. Sous modèles à "
            "smile 2D, le fond discret situe le vega de la note.",
        ),
        _entry(
            "Escalier de survie du bouclier vega",
            "Courbe en marches mesurant, pour chaque instant t entre 0 et T, "
            "la fraction du poids vega initial encore portée par des options "
            "non expirées.",
            f"Sur le panneau droit, l’escalier part de 100{NNBSP}% en t = 0 "
            "et recule à chaque échéance de vanille, révélant les périodes où "
            "la note reste partiellement ou totalement nue.",
        ),
        _entry(
            "Décalage de maturité et calendrier de la note",
            "Écart entre les échéances des vanilles choisies pour couvrir les "
            "buckets et le calendrier réel de la note (dates d’observation, "
            "premier rappel et maturité finale T).",
            "Les repères verticaux pointillés et la zone grisée avant le "
            "premier rappel montrent si les options expirent trop tôt avant T "
            "ou risquent de survivre à un rappel anticipé.",
        ),
        _entry(
            "Frontière efficace coût–résidu (vue secondaire)",
            "Courbe de Pareto regroupant les portefeuilles de l’optimiseur "
            "qui atteignent le plus faible résiduel de vega pour chaque "
            "niveau de coût en demi-fourchettes.",
            "Accessible dans les paramètres d’affichage de l’architecture, "
            "elle situe le book courant face aux portefeuilles optimaux et au "
            f"cadre du défi manuel (coût sous 0,30{NNBSP}%, résiduel sous "
            f"30{NNBSP}%).",
        ),
        _entry(
            "Coût de mise en place (demi-fourchettes)",
            "Coût de transaction supporté à l’ouverture du book, somme des "
            "demi-fourchettes achat-vente pondérées par la quantité absolue "
            "de chaque option négociée.",
            "Indiqué au survol de chaque bulle et dans le tableau des lignes, "
            "ce coût pèse directement sur la marge d’émission et guide "
            "l’arbitrage sur la frontière coût–résidu.",
        ),
    ),
    # --- Tab 5: Backtester (3 charts) --------------------------------------------
    "backtest_stress_surface_chart": (
        _entry(
            "Stress combiné 3D animé dans le temps",
            "Choc simultané du spot et de la volatilité implicite évalué à "
            "plusieurs instants t jusqu’à l’échéance, sur la note seule et le "
            "book couvert (% du nominal).",
            "Les deux surfaces 3D partagent une échelle verticale et des "
            "couleurs verrouillées (rouge = perte du desk, bleu = gain) sur "
            "toute l’animation afin de suivre la perte de résistance.",
        ),
        _entry(
            "Dissipation du bouclier au choc actif",
            "Courbe inférieure mesurant, au scénario de crise actif, "
            "l’évolution du P&L net couvert face à la note seule au fil du "
            "temps écoulé t.",
            "À t = 0, le book couvert amortit le choc. À mesure que le temps "
            "avance, le marqueur sarcelle suit la convergence progressive de "
            "la courbe couverte vers la note seule.",
        ),
        _entry(
            "Expiration des vanilles courtes (Tₘ ≤ t)",
            "Extinction définitive d’une option du book dès que le temps "
            "écoulé atteint sa maturité Tₘ, retirant immédiatement sa "
            "protection contre les chocs ultérieurs.",
            "Les traits verticaux pointillés («\u00a0exp. N opt.\u00a0») "
            "localisent chaque palier de dissipation sur la courbe du bas et "
            "expliquent les décrochages soudains du relief couvert.",
        ),
        _entry(
            "Régime de barrière KI (intacte contre touchée)",
            "Bascule entre une barrière KI encore intacte en cours de vie et "
            "un état où la barrière a déjà été franchie, transformant le put "
            "barrière en put vanille activé.",
            "Accessible dans les paramètres d’affichage du stress sur les "
            "notes à barrière continue ou discrète, ce sélecteur montre la "
            "rupture de tenue du hedge statique après touche KI.",
            kinds=("phoenix", "reverse_convertible"),
        ),
        _entry(
            "Convexité autour du plancher et du plafond",
            "Variation de la courbure d’un billet à capital protégé entre le "
            "strike initial (gamma positif) et le plafond éventuel (gamma "
            "négatif) au fil du temps restant.",
            "À mesure que l’échéance approche, les pentes autour du plancher "
            "et du plafond se raidissent sur le relief 3D, testant la tenue "
            "des calls statiques du book.",
            kinds=("capital_protected",),
        ),
        _entry(
            "Scénario actif, contours 2D et chocs isolés",
            "Point de crise (saut du spot, Δσ) piloté depuis la barre "
            "latérale et vues alternatives en courbes de niveau 2D ou en "
            "coupes par facteur isolé à t = 0.",
            "Le point noir suit le scénario choisi sur les deux surfaces 3D, "
            "tandis que les vues Contours et Chocs isolés séparent le risque "
            "directionnel du risque de volatilité.",
        ),
    ),
    "backtest_hist_chart": (
        _entry(
            "Distribution logarithmique du P&L du desk",
            "Répartition sur les trajectoires simulées du P&L net actualisé "
            "du desk vendeur (en pourcentage du nominal), tracée avec un axe "
            "vertical logarithmique.",
            "L’échelle logarithmique amplifie les queues rares à gauche afin "
            "que les pertes extrêmes ne disparaissent pas derrière le pic "
            "central.",
        ),
        _entry(
            "Écart type du P&L",
            "Mesure moyenne de la dispersion des résultats autour de la "
            "moyenne sur l’ensemble des trajectoires simulées.",
            "Présenté dans le premier groupe de barres à droite, il résume la "
            "volatilité courante du book mais ne suffit jamais à juger le "
            "risque extrême.",
        ),
        _entry(
            f"VaR 99{NNBSP}% (Value at Risk)",
            f"Niveau de perte qui n’est dépassé que dans 1{NNBSP}% des pires "
            "scénarios simulés, exprimé en perte positive (% du nominal).",
            "Repérée par un trait vertical sur l’histogramme (en −VaR) et par "
            "le deuxième groupe de barres à droite, elle mesure le seuil "
            "d’entrée dans la queue de perte.",
        ),
        _entry(
            f"CVaR 99{NNBSP}% (Expected Shortfall)",
            f"Perte moyenne observée dans le pire 1{NNBSP}% des scénarios "
            f"simulés, toujours supérieure ou égale à la VaR 99{NNBSP}%.",
            "Placée le plus à gauche sur la distribution et à droite dans la "
            "synthèse, elle quantifie la sévérité moyenne des pires pertes du "
            "desk.",
        ),
        _entry(
            "Non couvert, statique tenu et statique débouclé au rappel",
            f"Trois books comparés sur les mêmes trajectoires{NNBSP}: note seule, "
            "vanilles tenues jusqu’à leur propre échéance, ou vanilles "
            "revendues au prix de marché dès un rappel anticipé.",
            "Sur une note rappelable, conserver les vanilles après un rappel "
            "crée une position nue qui gonfle la queue à 99"
            f"{NNBSP}%. Les déboucler au rappel (courbe tiretée et barres "
            "claires) réduit nettement la VaR et la CVaR.",
        ),
        _entry(
            "Nuage spot final et partage rappelées vs non rappelées",
            "Vues complémentaires reliant le P&L au niveau final du "
            "sous-jacent ou séparant la dispersion des trajectoires rappelées "
            "de celles allant à maturité.",
            "Disponibles dans les paramètres d’affichage, elles distinguent "
            "les pertes dues à une chute sous la barrière KI de celles dues à "
            "la survie des vanilles après un rappel.",
        ),
    ),
    "backtest_replay_chart": (
        _entry(
            "Événements de trajectoire (✓, ✗, ◆, ★)",
            f"Glyphes marquant les dates clés vécues par la note{NNBSP}: coupon "
            "payé (✓), coupon manqué (✗), touche de la barrière KI (◆) et "
            "rappel anticipé (★).",
            "Affichés sur le panneau supérieur face aux niveaux du contrat, "
            "ils expliquent instantanément chaque saut ou décrochage visible "
            "dans le panneau inférieur.",
        ),
        _entry(
            "Valeur de la note (courbe noire)",
            "Valorisation mark-to-market de la note à chaque date du scénario "
            "rejoué, en pourcentage du nominal.",
            "Ses amples oscillations au fil du spot et des barrières servent "
            "de référence pour juger combien les books couverts restent "
            "proches de zéro.",
        ),
        _entry(
            "P&L non couvert",
            "Résultat cumulé du desk vendeur qui porte la note sans aucune "
            "couverture optionnelle ni en sous-jacent.",
            "Il évolue en miroir de la note et encaisse intégralement les "
            "chocs de marché et les franchissements de barrière.",
        ),
        _entry(
            "Book statique et survie des vanilles au rappel",
            "Couverture initiale (vanilles et sous-jacent) mise en place à "
            "t = 0 puis laissée figée sans réajustement ni débouclage.",
            "Elle suit la note en moyenne tant qu’elle reste vivante, mais "
            "après un rappel anticipé (★) la note s’éteint tandis que les "
            "vanilles restent ouvertes et exposent le desk au marché seul.",
        ),
        _entry(
            "Book statique + delta (rebalancement et débouclage)",
            "Gestion dynamique qui réajuste périodiquement la position en "
            "sous-jacent pour neutraliser le delta courant et revend les "
            "vanilles dès qu’un rappel anticipé éteint la note.",
            "La courbe tiretée reste nettement plus proche de zéro tout au "
            "long du scénario et se fige immédiatement au rappel (★), "
            "supprimant toute dérive ultérieure.",
        ),
    ),
}


def _cap_clause(ts: TermSheet) -> str:
    if ts.cap is not None:
        return f"plafond à {fr_pct_trim(ts.cap)}"
    return "sans plafond"


def _monitoring_clause(ts: TermSheet) -> str:
    return _MONITORING_LABELS.get(ts.barrier_monitoring, ts.barrier_monitoring)


def _freq_clause(ts: TermSheet) -> str:
    return _FREQ_LABELS.get(ts.observation_frequency, ts.observation_frequency)


def _decrement_clause(ts: TermSheet) -> str:
    if ts.decrement_mode == "percent":
        return f"décrément AR en pourcentage ({fr_pct_trim(ts.decrement_rate)} par an)"
    if ts.decrement_mode == "points":
        return (
            f"décrément AR en points fixes ({fr_pct_trim(ts.decrement_rate)} "
            "du spot initial par an)"
        )
    return "aucun décrément AR actif"


def _thresholds_clause(ts: TermSheet) -> str:
    if ts.kind == "phoenix":
        return (
            f"KI à {fr_pct_trim(ts.ki_barrier)} ({_monitoring_clause(ts)}), "
            f"coupon à {fr_pct_trim(ts.coupon_barrier)}, "
            f"rappel à {fr_pct_trim(ts.autocall_trigger)}"
        )
    if ts.kind == "reverse_convertible":
        return (
            f"barrière KI à {fr_pct_trim(ts.ki_barrier)} "
            f"({_monitoring_clause(ts)})"
        )
    return (
        f"protection à {fr_pct_trim(ts.protection_level)}, "
        f"participation à {fr_pct_trim(ts.participation_rate)}, "
        f"{_cap_clause(ts)}"
    )


def _dynamic_note(term: str, ts: TermSheet) -> str | None:
    """Concise French clause note tied to the active ``TermSheet``."""
    mat = fr_years(ts.maturity)
    if term == "Obligation zéro-coupon":
        if ts.kind == "capital_protected":
            return (
                f"Note active{NNBSP}: maturité {mat}, plancher garanti de "
                f"{fr_pct_trim(ts.protection_level)} à l’échéance."
            )
        return (
            f"Note active{NNBSP}: maturité {mat}, remboursement nominal de "
            f"100{NNBSP}% à l’échéance."
        )
    if term in (
        "Put down-and-in / Put vanille activé",
        "Barrière KI (◆) et mode de suivi",
        "Falaise de la barrière KI",
        "Régime de barrière KI (intacte contre touchée)",
    ):
        return (
            f"Note active{NNBSP}: barrière KI à {fr_pct_trim(ts.ki_barrier)} "
            f"({_monitoring_clause(ts)})."
        )
    if term in (
        "Rappel anticipé (avance en capital)",
        "Seuil de rappel (★) et période non rappelable",
    ):
        base = (
            f"Note active{NNBSP}: seuil de rappel à "
            f"{fr_pct_trim(ts.autocall_trigger)}"
        )
        if ts.first_call_time > 1e-6:
            base += f", non rappelable avant {fr_years(ts.first_call_time)}"
        return base + "."
    if term == "Coupons conditionnels et mémoire":
        mem = "avec effet mémoire" if ts.memory_coupon else "sans effet mémoire"
        return (
            f"Note active{NNBSP}: coupon de {fr_pct_trim(ts.coupon_rate)} par an "
            f"(observation {_freq_clause(ts)}), seuil à "
            f"{fr_pct_trim(ts.coupon_barrier)}, {mem}."
        )
    if term == "Coupons fixes":
        return (
            f"Note active{NNBSP}: coupon fixe de {fr_pct_trim(ts.coupon_rate)} "
            f"par an (fréquence {_freq_clause(ts)})."
        )
    if term in (
        "Call ATM et call plafond",
        "Plancher garanti et plafond de participation",
        "Plancher de protection et plafond",
        "Convexité autour du plancher et du plafond",
    ):
        return (
            f"Note active{NNBSP}: protection à "
            f"{fr_pct_trim(ts.protection_level)}, participation à "
            f"{fr_pct_trim(ts.participation_rate)}, {_cap_clause(ts)}."
        )
    if term == "Spot courant Sₜ et décrément AR":
        return f"Note active{NNBSP}: {_decrement_clause(ts)}."
    if term in (
        "Barrière KI, seuil coupon et seuil de rappel",
        "Seuils contractuels et aplatissement aux extrêmes",
        "Scénario d’état et zone S ≤ KI exclue",
        "Choc sur le term sheet",
        "Strike relatif (% du spot) et monnaie (ATM)",
        "Strikes du book (losanges noirs)",
        "Événements de trajectoire (✓, ✗, ◆, ★)",
    ):
        return f"Note active{NNBSP}: {_thresholds_clause(ts)}."
    if term in (
        "Surface de valeur V(S, τ)",
        "Point d’émission (S₀, T)",
        "Décalage de maturité et calendrier de la note",
    ):
        return f"Note active{NNBSP}: maturité initiale {mat}."
    if term == "Contribution Δ Options":
        return f"Note active{NNBSP}: {_thresholds_clause(ts)}."
    if term == "Contribution Δ Coupons":
        if ts.kind == "phoenix":
            mem = "avec mémoire" if ts.memory_coupon else "sans mémoire"
            return (
                f"Note active{NNBSP}: coupons conditionnels de "
                f"{fr_pct_trim(ts.coupon_rate)} par an (seuil "
                f"{fr_pct_trim(ts.coupon_barrier)}, {mem})."
            )
        if ts.kind == "reverse_convertible":
            return (
                f"Note active{NNBSP}: coupons fixes de "
                f"{fr_pct_trim(ts.coupon_rate)} par an, invariants au modèle."
            )
        return f"Note active{NNBSP}: billet sans coupon, écart porté par les options."
    if term == "Non couvert, statique tenu et statique débouclé au rappel":
        if ts.kind == "phoenix":
            return (
                f"Note active{NNBSP}: Phénix rappelable au seuil "
                f"{fr_pct_trim(ts.autocall_trigger)}."
            )
        return (
            f"Note active{NNBSP}: note sans rappel anticipé (books non couvert "
            "et statique tenu uniquement)."
        )
    return None


def glossary_entries_for(
    key: str, ts: TermSheet | None = None
) -> list[GlossaryEntry]:
    """Entries for chart ``key``, filtered by ``ts.kind`` and dynamically enriched."""
    raw = CHART_GLOSSARY.get(key, ())
    out: list[GlossaryEntry] = []
    for entry in raw:
        if ts is not None and entry.kinds is not None and ts.kind not in entry.kinds:
            continue
        if ts is not None:
            note = _dynamic_note(entry.term, ts)
            if note:
                entry = GlossaryEntry(
                    term=entry.term,
                    definition=entry.definition,
                    behavior=f"{entry.behavior} {note}",
                    kinds=entry.kinds,
                )
        out.append(entry)
    return out


def glossary_html(entries: Sequence[GlossaryEntry]) -> str:
    """Build an HTML-escaped responsive 2-column grid of glossary cards."""
    items = "".join(
        '<div class="rep-glossary-item">'
        f'<div class="rep-glossary-term">{html.escape(e.term)}</div>'
        '<p class="rep-glossary-line">'
        f'<span class="rep-glossary-kicker">Définition{NNBSP}:</span> '
        f"{html.escape(e.definition)}"
        "</p>"
        '<p class="rep-glossary-line rep-glossary-behavior">'
        f'<span class="rep-glossary-kicker">Dans ce graphique{NNBSP}:</span> '
        f"{html.escape(e.behavior)}"
        "</p>"
        "</div>"
        for e in entries
    )
    return (
        '<div class="rep-glossary-wrap">'
        f'<div class="rep-glossary-grid">{items}</div>'
        "</div>"
    )


def render_chart_glossary(key: str, *, ts: TermSheet | None = None) -> None:
    """Render the collapsed per-chart glossary expander below a chart."""
    entries = glossary_entries_for(key, ts=ts)
    if not entries:
        return
    with st.expander(GLOSSARY_EXPANDER_LABEL, expanded=False):
        st.markdown(glossary_html(entries), unsafe_allow_html=True)

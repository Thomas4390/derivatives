"""
Unified pedagogical cards for all five tabs of the replication app
==================================================================

Single shared rendering engine (``pedagogy_card_html`` / ``render_pedagogy_card``)
used by Structurer, Pricer, Mesurer, Couvrir and Backtester so every tab speaks
with the exact same visual rhythm:

- 3-pillar opening overview (``rep-pedagogy-intro``),
- 3-column reading guide below each chart (``rep-pedagogy-card``) with an
  optional formula/unit badge and a desk takeaway strip,
- strict French typography (no semicolons, narrow no-break spaces before
  ``:``, ``%``, ``?``, ``!``, typographic apostrophes).

Author: Thomas Vaudescal
Created: 2026
"""

from __future__ import annotations

import html
from collections.abc import Sequence

import streamlit as st

from streamlit_app.replication.components.format import NNBSP
from streamlit_app.replication.services.termsheet import TermSheet

__all__ = [
    "pedagogy_card_html",
    "render_measure_buckets_guide",
    "render_measure_overview",
    "render_measure_vol_surface_guide",
    "render_pedagogy_card",
    "render_price_attribution_guide",
    "render_price_convergence_guide",
    "render_price_overview",
    "render_price_surface_guide",
    "render_structure_3d_guide",
    "render_structure_journeys_guide",
    "render_structure_overview",
    "render_structure_value_guide",
]


def pedagogy_card_html(
    title: str,
    columns: Sequence[tuple[str, str]],
    takeaway: str | None = None,
    *,
    root_class: str = "rep-pedagogy-card",
    formula: str | None = None,
    unit: str | None = None,
    definition: str | None = None,
) -> str:
    """Build an escaped 3-column pedagogical card with optional formula badge."""
    badges = ""
    if formula or unit:
        parts = []
        if formula:
            parts.append(
                f'<span class="rep-pedagogy-formula">{html.escape(formula)}</span>'
            )
        if unit:
            parts.append(f'<span class="rep-pedagogy-unit">{html.escape(unit)}</span>')
        badges = f'<span class="rep-pedagogy-badges">{"".join(parts)}</span>'
    head = (
        '<div class="rep-pedagogy-head">'
        f'<div class="rep-pedagogy-title">{html.escape(title)}</div>'
        f"{badges}"
        "</div>"
    )
    def_html = (
        f'<p class="rep-pedagogy-def">{html.escape(definition)}</p>'
        if definition
        else ""
    )
    cols = "".join(
        '<div class="rep-pedagogy-col">'
        f'<div class="rep-pedagogy-col-title">{html.escape(col_title)}</div>'
        f"<p>{html.escape(body)}</p>"
        "</div>"
        for col_title, body in columns
    )
    foot = (
        f'<div class="rep-pedagogy-takeaway">{html.escape(takeaway)}</div>'
        if takeaway
        else ""
    )
    return (
        f'<div class="{root_class}">'
        f"{head}"
        f"{def_html}"
        f'<div class="rep-pedagogy-grid">{cols}</div>'
        f"{foot}"
        "</div>"
    )


def render_pedagogy_card(
    title: str,
    columns: Sequence[tuple[str, str]],
    takeaway: str | None = None,
    *,
    root_class: str = "rep-pedagogy-card",
    formula: str | None = None,
    unit: str | None = None,
    definition: str | None = None,
) -> None:
    """Render a unified pedagogical card via ``st.markdown``."""
    st.markdown(
        pedagogy_card_html(
            title,
            columns,
            takeaway,
            root_class=root_class,
            formula=formula,
            unit=unit,
            definition=definition,
        ),
        unsafe_allow_html=True,
    )


# --- Tab 1: Structurer ------------------------------------------------------------


def render_structure_overview(ts: TermSheet) -> None:
    """Three-pillar introduction to structuring the active note."""
    if ts.kind == "capital_protected":
        if ts.cap is not None:
            arch = (
                "Un zéro-coupon garantit le plancher de capital à l’échéance, et le "
                "budget restant achète une option haussière plafonnée qui délivre la "
                "participation."
            )
        else:
            arch = (
                "Un zéro-coupon garantit le plancher de capital à l’échéance, et le "
                "budget restant achète un call haussier sans plafond qui délivre la "
                "participation."
            )
    elif ts.kind == "reverse_convertible":
        if ts.barrier_monitoring == "maturity":
            arch = (
                "Un zéro-coupon assure le nominal en l’absence de crise, tandis que "
                "l’investisseur vend un put à barrière européenne sur la barrière KI "
                "pour financer un coupon fixe élevé."
            )
        else:
            arch = (
                "Un zéro-coupon assure le nominal en l’absence de crise, tandis que "
                "l’investisseur vend un put down-and-in sur la barrière KI pour "
                "financer un coupon fixe élevé."
            )
    elif ts.barrier_monitoring == "maturity":
        arch = (
            "La note combine une obligation, des coupons conditionnels avec "
            "rappel anticipé (autocall) et un put à barrière européenne vendu "
            "par l’investisseur sous la barrière KI à l’échéance."
        )
    else:
        arch = (
            "La note combine une obligation, des coupons conditionnels avec "
            "rappel anticipé (autocall) et un put down-and-in vendu par "
            "l’investisseur sous la barrière KI."
        )
    cols = (
        ("Architecture du billet", arch),
        (
            "Double lecture émetteur et investisseur",
            (
                "L’investisseur regarde sa durée de vie espérée, son rendement et "
                "sa probabilité de perte en capital. L’émetteur compare le prix "
                "d’émission (100"
                f"{NNBSP}%) à la valeur estimée pour calibrer sa marge."
            ),
        ),
        (
            "Un term sheet qui pilote toute la chaîne",
            (
                "Chaque réglage du panneau gauche met à jour la fiche produit "
                "partagée par Pricer, Mesurer, Couvrir et Backtester. Le modèle "
                "d’aperçu choisi ici n’invalide jamais les étapes suivantes."
            ),
        ),
    )
    render_pedagogy_card(
        "Comprendre la structuration d’une note",
        cols,
        root_class="rep-pedagogy-intro",
    )


def render_structure_3d_guide(ts: TermSheet) -> None:
    """Pedagogical card below Chart 2 of Structurer (3D value / design surface)."""
    if ts.kind == "capital_protected":
        if ts.cap is not None:
            cliff = (
                "Loin de l’échéance, la valeur repose sur le plancher actualisé du "
                "zéro-coupon. Quand le temps restant τ tend vers zéro, la surface "
                "épouse le coude de départ puis le plafond de participation."
            )
        else:
            cliff = (
                "Loin de l’échéance, la valeur repose sur le plancher actualisé du "
                "zéro-coupon. Quand le temps restant τ tend vers zéro, la surface "
                "épouse le coude de départ en S₀ puis suit la pente de participation."
            )
    else:
        cliff = (
            "Plus le temps restant τ se réduit, plus la transition autour de la "
            "barrière KI se transforme en discontinuité verticale. C’est cette zone qui "
            "concentre le delta et le gamma extrêmes du desk."
        )
    cols = (
        ("Lire la surface V(S, τ)", cliff),
        (
            "Explorer le compromis de structuration",
            (
                "Dans les paramètres d’affichage, la vue Compromis 3D fait varier "
                "deux clauses du term sheet à la fois pour visualiser l’arbitrage "
                "direct entre protection du capital, marge émetteur et coupon."
            ),
        ),
        (
            "Relier surface 3D et courbes de niveau",
            (
                "La surface de gauche donne l’intuition géométrique des zones "
                "pentues et la carte de droite permet une lecture chiffrée sans "
                "perspective. Les deux panneaux partagent exactement la même échelle."
            ),
        ),
    )
    takeaway = (
        "Point clé pour le structureur"
        f"{NNBSP}: toute protection supplémentaire (barrière plus basse, capital "
        "garanti) réduit la prime optionnelle disponible et abaisse mécaniquement "
        "le coupon ou la participation finançable."
    )
    render_pedagogy_card(
        "Guide de lecture · Surface 3D et compromis de structuration",
        cols,
        takeaway,
    )


def render_structure_journeys_guide(ts: TermSheet) -> None:
    """Pedagogical card below Chart 2 of Structurer (how the note lives)."""
    if ts.kind == "phoenix":
        path_txt = (
            "Un Phénix dépend de toute la trajectoire et non du seul niveau "
            "final. Un franchissement précoce du seuil de rappel éteint la note "
            "avant même que la barrière KI ne puisse jouer."
        )
    elif ts.kind == "reverse_convertible":
        if ts.barrier_monitoring == "maturity":
            path_txt = (
                "Sans rappel anticipé et avec une barrière KI européenne, seule "
                "la clôture à l’échéance décide du capital remboursé. Les "
                "passages sous la barrière en cours de vie n’ont aucun effet."
            )
        else:
            path_txt = (
                "Sans rappel anticipé, la note vit jusqu’à l’échéance. Ce qui décide "
                "du capital remboursé est la touche éventuelle de la barrière KI en "
                "cours de vie combinée au niveau final."
            )
    else:
        path_txt = (
            "Sur un billet à capital protégé, la trajectoire intermédiaire ne "
            "met jamais le capital en danger. Seule la hausse finale au-dessus "
            "de S₀, jusqu’au plafond éventuel, détermine le gain."
        )
    cols = (
        ("Dépendance au chemin", path_txt),
        (
            "Quatre angles dans un seul graphique",
            (
                "Les boutons au-dessus du graphique passent des trajectoires types "
                "animées au faisceau des N notes simulées, au nuage des payoffs "
                "puis aux probabilités d’issues par date de rappel et à l’échéance."
            ),
        ),
        (
            "Précaution sur la mesure risque neutre",
            (
                "Les trajectoires sont tirées sous la mesure Q (dérive au taux "
                "sans risque) qui sert au pricing. Elles reflètent le coût de "
                "réplication du desk, pas une prévision de rendement historique."
            ),
        ),
    )
    takeaway = (
        "Point clé pour le structureur"
        f"{NNBSP}: suivez une trajectoire type avant d’ouvrir le faisceau de N "
        "chemins. Comprendre quand un coupon tombe ou quand une barrière s’active "
        "explique ensuite toute la forme des Greeks."
    )
    render_pedagogy_card(
        "Guide de lecture · Comment vit la note au fil du temps",
        cols,
        takeaway,
    )


def render_structure_value_guide(ts: TermSheet) -> None:
    """Pedagogical card below Chart 1 of Structurer (anatomy, cascade & balance)."""
    if ts.kind == "capital_protected":
        brick_txt = (
            "Le zéro-coupon garantit le plancher de capital et le budget restant "
            "achète le call ATM. Si un plafond existe, vendre le call "
            "au plafond réduit ce coût et permet d’augmenter la participation."
        )
    elif ts.kind == "reverse_convertible":
        if ts.barrier_monitoring == "maturity":
            brick_txt = (
                "L’obligation assure le pair sans crise, tandis que le put à "
                "barrière européenne vendu (en rouge) retire de la valeur à la "
                "note et finance directement les coupons fixes (en bleu)."
            )
        else:
            brick_txt = (
                "L’obligation assure le pair sans crise, tandis que le put down-and-in "
                "vendu (en rouge) retire de la valeur à la note et finance directement "
                "les coupons fixes (en bleu)."
            )
    elif ts.barrier_monitoring == "maturity":
        brick_txt = (
            "Séparer le put à barrière européenne vendu (rouge) de l’avance liée "
            "au rappel anticipé (bleu) clarifie les signes"
            f"{NNBSP}: le rappel est positif car le capital est rendu plus tôt, "
            "tandis que les coupons futurs perdus sont déjà retranchés dans la "
            "composante Coupons."
        )
    else:
        brick_txt = (
            "Séparer le put down-and-in vendu (rouge) de l’avance liée au rappel "
            "anticipé (bleu) clarifie les signes"
            f"{NNBSP}: le rappel est positif car le capital est rendu plus tôt, "
            "tandis que les coupons futurs perdus sont déjà retranchés dans la "
            "composante Coupons."
        )
    cols = (
        ("Lire l’équation Obligation + Options = Note", brick_txt),
        (
            "Effet du financement émetteur",
            (
                "Une note structurée est une dette de la banque. Actualiser ses "
                "flux au taux de financement (taux sans risque + spread) abaisse "
                "la valeur estimée sous le coût de réplication sans risque, avec "
                "un écart qui se résorbe jusqu’à zéro à l’échéance."
            ),
        ),
        (
            "Quatre vues et comparaison de scénarios",
            (
                "Les boutons au-dessus passent de la décomposition à la "
                "cascade émetteur, à la balance financement puis à la trajectoire "
                "dans le temps, ou activent le mode Comparer sur plusieurs "
                "scénarios. Le spot courant Sₜ se règle depuis la barre latérale "
                "gauche."
            ),
        ),
    )
    if ts.kind == "capital_protected":
        takeaway = (
            "Point clé pour le structureur"
            f"{NNBSP}: ajustez la participation dans le panneau "
            "gauche pour caler la marge émetteur visée pour le spread de "
            "financement retenu."
        )
    else:
        takeaway = (
            "Point clé pour le structureur"
            f"{NNBSP}: le bouton Appliquer ce coupon dans le panneau gauche résout "
            "le taux qui cale exactement la marge émetteur visée pour le spread de "
            "financement retenu."
        )
    render_pedagogy_card(
        "Guide de lecture · Décomposition, cascade et financement",
        cols,
        takeaway,
    )


# --- Tab 2: Pricer ----------------------------------------------------------------


def render_price_overview(n_models: int) -> None:
    """Three-pillar introduction to multi-model Monte-Carlo pricing."""
    lead = (
        "Le modèle actif est calibré sur les cotations d’options vanilles du "
        "marché. Sélectionnez au moins deux modèles pour comparer leurs "
        "dynamiques et mesurer le risque de modèle."
        if n_models == 1
        else (
            f"Les {n_models} modèles actifs sont calibrés sur les mêmes "
            "cotations d’options vanilles. Ils s’accordent sur les lois "
            "marginales mais diffèrent sur la trajectoire et la volatilité "
            "future."
        )
    )
    cols = (
        ("Même marché, dynamiques différentes", lead),
        (
            "Incertitude numérique contre risque de modèle",
            (
                "Chaque prix s’affiche avec son intervalle de confiance à 95"
                f"{NNBSP}%. Un écart qui dépasse largement 2 erreurs types "
                "combinées signale un vrai risque de modèle et non du bruit "
                "Monte-Carlo."
            ),
        ),
        (
            "Accélérer la convergence",
            (
                "Les options du panneau gauche (antithétiques, Sobol, variable "
                "de contrôle) resserrent l’intervalle de confiance sans jamais "
                "déplacer la vraie valeur espérée de la note."
            ),
        ),
    )
    render_pedagogy_card(
        "Comprendre le pricing multi-modèles et le risque de modèle",
        cols,
        root_class="rep-pedagogy-intro",
    )


def render_price_surface_guide(ts: TermSheet) -> None:
    """Pedagogical card below Chart 1 of Pricer (3D model-risk surface)."""
    models_col = (
        "Comparer les familles de modèles",
        (
            "Bates − Heston reste plat sur ce marché synthétique (même "
            "dynamique sans sauts). À l’inverse, opposer GBM à Heston isole "
            "le skew, Merton isole les sauts à courte maturité, et les GARCH "
            "testent la variance initiale et sa persistance."
        ),
    )
    if ts.kind == "capital_protected":
        if ts.cap is not None:
            col1 = (
                "Vallée sous S₀, crête près du plafond",
                (
                    "Un billet plafonné combine un call acheté à S₀ et un call "
                    "vendu au plafond. Comme le skew négatif abaisse la "
                    "volatilité implicite des strikes hauts, le call acheté "
                    "vaut moins sous S₀ (vallée bleue) tandis que le plafond "
                    "vendu coûte moins cher près du cap (crête rouge)."
                ),
            )
            flat_txt = (
                "Très sous S₀, la note converge vers le plancher du "
                "zéro-coupon, identique sous tous les modèles. Très au-dessus "
                "du plafond, le gain maximal est verrouillé et la dynamique "
                "n’influence presque plus le prix."
            )
        else:
            col1 = (
                "Effet du skew autour du fixing S₀",
                (
                    "Sans barrière ni plafond, l’écart se concentre près du "
                    "strike de départ S₀ où la convexité du call acheté est "
                    "maximale. Le skew négatif abaisse la volatilité implicite "
                    "à la hausse face à la volatilité plate de GBM."
                ),
            )
            flat_txt = (
                "Très sous S₀ ou près de l’échéance, la note rejoint le "
                "plancher du zéro-coupon, identique sous tous les modèles. "
                "Au-dessus de S₀, l’écart de modèle reste sensible tant que "
                "le temps restant τ est long (notamment avec un décrément AR "
                "qui ramène le forward vers S₀) et ne s’efface vraiment que "
                "très loin ITM ou près de l’échéance."
            )
        col2 = ("Pourquoi la surface s’aplatit aux extrêmes", flat_txt)
    else:
        col1 = (
            "Pourquoi une crête longe la barrière KI",
            (
                "Loin au-dessus de la barrière, le skew négatif (volatilité "
                "plus forte à la baisse) renchérit le put vendu et creuse une "
                "vallée bleue. Juste au bord de la barrière, le signe "
                "s’inverse en crête rouge"
                f"{NNBSP}: les scénarios calmes ou un rebond apaisé sauvent la "
                "note, surtout sous Merton (diffusion calme entre sauts rares)."
            ),
        )
        if ts.kind == "reverse_convertible":
            if ts.barrier_monitoring == "maturity":
                flat_txt = (
                    "En barrière européenne (observée uniquement à l’échéance), "
                    "un passage sous la KI en cours de vie ne verrouille pas "
                    "la perte et la surface reste marquée de part et d’autre de "
                    "la barrière. La surface ne s’aplatit qu’aux extrêmes."
                )
            else:
                flat_txt = (
                    "Sous la barrière KI en suivi continu, la barrière "
                    "activante s’efface mais la note conserve un put ATM vendu "
                    f"à 100{NNBSP}%. L’écart ne retombe vraiment à zéro que "
                    "très bas sous la barrière (où le payoff devient linéaire) "
                    "ou près de l’échéance."
                )
        elif ts.barrier_monitoring == "maturity":
            flat_txt = (
                "En barrière européenne à l’échéance, la perte n’est actée "
                "qu’au fixing final et l’écart reste actif de part et d’autre "
                "de la KI. Très au-dessus du rappel anticipé, la sortie au "
                "pair devient presque certaine et l’écart retombe à zéro."
            )
        else:
            flat_txt = (
                "Même sous la barrière KI en suivi continu, la note ne "
                "devient pas linéaire"
                f"{NNBSP}: le put ATM activé à 100{NNBSP}% et les chances de "
                "rebond vers les coupons ou le rappel maintiennent un écart "
                "entre modèles. La surface ne s’efface vraiment que très bas "
                "(rebond improbable) ou très au-dessus du rappel anticipé "
                "(sortie au pair quasi certaine)."
            )
        col2 = ("Pourquoi la surface s’aplatit à zéro", flat_txt)

    definition = (
        f"Rouge{NNBSP}: le modèle B cote au-dessus de A. Bleu{NNBSP}: B cote "
        "en dessous. Grâce aux tirages communs (CRN), chaque surface mesure la "
        "dynamique des modèles et s’efface dès que le payoff devient linéaire "
        "ou certain."
    )
    takeaway = (
        "Point clé pour le desk"
        f"{NNBSP}: un faible écart au point noir (S₀, T) peut tromper. Si une "
        "crête se dresse près d’une barrière ou d’un plafond, les "
        "valorisations mark-to-market et les coûts de couverture divergeront "
        "dès que le marché s’en approchera."
    )
    render_pedagogy_card(
        "Guide de lecture · Surface 3D de risque de modèle ΔV(S, τ)",
        (col1, col2, models_col),
        takeaway,
        definition=definition,
    )


def render_price_convergence_guide() -> None:
    """Pedagogical card below Chart 2 of Pricer (Monte-Carlo convergence)."""
    cols = (
        (
            "Décroissance en 1 / √N",
            (
                "L’axe horizontal est logarithmique. Diviser par deux la largeur "
                "de la bande de confiance exige quatre fois plus de trajectoires "
                "en Monte-Carlo standard."
            ),
        ),
        (
            "Séparation des bandes de confiance",
            (
                "Tant que deux bandes se recouvrent, la différence reste du "
                "bruit de simulation. Dès qu’elles se séparent nettement "
                "(au-delà de 2 erreurs types combinées), l’écart reflète un "
                "vrai risque de modèle qu’aucun nombre de trajectoires ne "
                "supprimera."
            ),
        ),
        (
            "Effet des techniques de réduction de variance",
            (
                "Activez les antithétiques, Sobol ou la variable de contrôle dans "
                "le panneau gauche pour observer les bandes se resserrer plus tôt "
                "à nombre de trajectoires égal."
            ),
        ),
    )
    takeaway = (
        "Point clé pour le desk"
        f"{NNBSP}: un prix Monte-Carlo sans erreur type n’est pas exploitable. "
        "Vérifiez toujours que la précision numérique est nettement inférieure à "
        "la marge commerciale de la note."
    )
    render_pedagogy_card(
        "Guide de lecture · Convergence Monte-Carlo et précision",
        cols,
        takeaway,
    )


def render_price_attribution_guide(ts: TermSheet) -> None:
    """Pedagogical card below Chart 3 of Pricer (model-risk attribution)."""
    if ts.kind == "capital_protected":
        cpn_note = (
            "Sur un billet à capital protégé sans coupon, toute la divergence "
            "vient exclusivement de la composante Options."
        )
        col3 = (
            "Lire le losange net et son IC",
            (
                "Sans composante Coupons, le losange noir coïncide avec la barre "
                "Options et sa barre horizontale mesure l’intervalle de "
                f"confiance à 95{NNBSP}% autour de l’écart net."
            ),
        )
    elif ts.kind == "reverse_convertible":
        cpn_note = (
            "Sur un Reverse Convertible à coupons fixes inconditionnels, la "
            "composante Coupons ne dépend pas du modèle et toute la divergence "
            "provient du put barrière (composante Options)."
        )
        col3 = (
            "Lire le losange net et son IC",
            (
                "Avec des coupons fixes, le losange noir coïncide avec la barre "
                "Options et sa barre horizontale mesure l’intervalle de "
                f"confiance à 95{NNBSP}% autour de l’écart net."
            ),
        )
    else:
        cpn_note = (
            "Un changement de dynamique déplace à la fois la valeur du put "
            "barrière (composante Options) et la probabilité de toucher ou de "
            "rappeler les coupons (composante Coupons)."
        )
        col3 = (
            "Le piège des compensations cachées",
            (
                "Un losange noir proche de zéro peut masquer deux barres rouge "
                "et bleue importantes de signes opposés (ex. put moins cher "
                "mais coupons réduits). Cette compensation fortuite à t = 0 se "
                "brise dès que le marché bouge, ce que révèle la surface 3D."
            ),
        )
    cols = (
        (
            "Zéro-coupon invariant",
            (
                "L’obligation zéro-coupon ne dépend que de la courbe des taux. "
                "Elle vaut exactement le même montant sous tous les modèles et "
                "s’annule donc dans chaque écart face à la référence."
            ),
        ),
        ("Options contre Coupons", cpn_note),
        col3,
    )
    takeaway = (
        "Point clé pour le desk"
        f"{NNBSP}: deux effets opposés (options et coupons) peuvent produire un "
        "écart net faible à t = 0 tout en créant une forte sensibilité au modèle "
        "sur chaque jambe prise séparément."
    )
    render_pedagogy_card(
        "Guide de lecture · Attribution du risque de modèle par composante",
        cols,
        takeaway,
    )


# --- Tab 3: Mesurer ---------------------------------------------------------------


def render_measure_overview(ts: TermSheet) -> None:
    """Three-pillar introduction to sensitivities & bucketed vega."""
    if ts.kind == "capital_protected":
        barrier = (
            "autour du strike de départ et du plafond de participation"
            if ts.cap is not None
            else "autour du strike de départ S₀"
        )
    elif ts.kind == "reverse_convertible":
        barrier = "près de la barrière KI"
    else:
        barrier = "près de la barrière KI et du seuil de rappel"
    cols = (
        (
            "Sensibilités locales contre régimes 3D",
            (
                "Les cinq Greeks en tête résument la pente locale aujourd’hui. La "
                "surface 3D animée montre comment ces sensibilités basculent en "
                f"cours de vie, en particulier {barrier}."
            ),
        ),
        (
            "Décomposer le vega sur toute la surface",
            (
                "Un vega global unique suppose un choc parallèle de volatilité. "
                "Les buckets K × T identifient précisément quels strikes et "
                "quelles échéances portent le risque du book."
            ),
        ),
        (
            "Préparer l’onglet Couvrir",
            (
                "Le modèle retenu dans le panneau gauche fixe le vecteur de vega "
                "transmis à l’onglet Couvrir. Changer le point de vue Desk / "
                "Investisseur inverse simplement le signe affiché."
            ),
        ),
    )
    render_pedagogy_card(
        "Comprendre la mesure des sensibilités et du vega par bucket",
        cols,
        root_class="rep-pedagogy-intro",
    )


def render_measure_buckets_guide(model: str, ts: TermSheet) -> None:
    """Pedagogical card below Chart 2 of Mesurer (bucket vega + shock view)."""
    if model == "GBM":
        struct_txt = (
            "Sous GBM, la volatilité est plate en strike mais découpée par "
            "intervalle d’échéance (vol forward). Le modèle voit la structure "
            "par terme mais reste aveugle au skew."
        )
    elif model == "NGARCH-Q":
        struct_txt = (
            "Sous NGARCH-Q, sans jacobien de calibration fermé sur la grille "
            "K × T, seul un vega parallèle global est mesuré. L’option Choc sur "
            "le term sheet illustre tout de même le déplacement par strike sous "
            "Heston."
        )
    else:
        struct_txt = (
            f"Sous {model}, le jacobien de calibration projette la sensibilité "
            "aux paramètres internes sur chaque cotation K × T. Le rang maximal "
            "reste borné par le nombre de paramètres du modèle."
        )
    if ts.kind == "capital_protected":
        action_shock = (
            "déplacer le plafond"
            if ts.cap is not None
            else f"ajouter un plafond à 140{NNBSP}%"
        )
    else:
        action_shock = "déplacer la barrière KI de 10 points"
    shock_txt = (
        "Dans les paramètres d’affichage, la vue Choc sur le term sheet montre "
        f"comment {action_shock} déplace la concentration du vega le long des "
        "strikes."
    )
    cols = (
        ("Ce que voit le modèle", struct_txt),
        ("Surface 3D, Carte et Choc sur le term sheet", shock_txt),
        (
            "Lien direct avec la couverture",
            (
                "Chaque pic positif ou négatif désigne une zone où le desk devra "
                "placer des options vanilles liquides dans l’onglet Couvrir pour "
                "aplatir son exposition au smile."
            ),
        ),
    )
    takeaway = (
        "Point clé pour le desk"
        f"{NNBSP}: deux modèles donnant le même vega total peuvent répartir ce "
        "risque sur des strikes très différents. Regardez toujours le profil "
        "par bucket avant de choisir vos vanilles de couverture."
    )
    render_pedagogy_card(
        "Guide de lecture · Vega par bucket et déplacement du risque",
        cols,
        takeaway,
    )


def render_measure_vol_surface_guide(model: str) -> None:
    """Pedagogical card below Chart 3 of Mesurer (market implied vol surface)."""
    if model == "GBM":
        model_eye = (
            "GBM ne lit qu’un seul niveau plat ATM (σ ATM). Il ignore "
            "la pente du skew sur les strikes bas et sous-estime la cherté des "
            "puts protecteurs."
        )
    else:
        model_eye = (
            f"{model}, calibré sur l’ensemble de ces cotations, capte la forme "
            "du skew et de la structure par terme afin de refléter le prix réel "
            "des vanilles de couverture."
        )
    cols = (
        (
            "Pourquoi le skew monte aux strikes bas",
            (
                "Sur les indices actions, la demande de protection à la baisse et "
                "la corrélation négative spot-vol rendent la volatilité implicite "
                "nettement plus élevée pour les strikes inférieurs au spot."
            ),
        ),
        (
            "Effet de la maturité",
            (
                "Le skew est très raide aux courtes échéances (risque de saut "
                "brutal) puis s’aplatit progressivement quand l’échéance s’allonge "
                "jusqu’à 5 ans."
            ),
        ),
        (f"Lecture sous {model}", model_eye),
    )
    takeaway = (
        "Point clé pour le desk"
        f"{NNBSP}: cette surface fixe le prix de marché de chaque option vanille "
        "disponible pour la réplication. C’est la référence commune qui ancre "
        "tous les modèles calibrés de l’application."
    )
    render_pedagogy_card(
        "Guide de lecture · Surface de volatilité implicite du marché",
        cols,
        takeaway,
    )

"""
Collapsible theory boxes of the replication app
===============================================

``theory_box(key)`` renders one ``THEORY`` entry: a formula (``st.latex``), a
short French explanation and the matching entries of the bibliography of
``docs/replication_app/replication_app.pdf`` (section 6, numbered ``[1]`` to
``[9]``, BibTeX keys in ``docs/replication_app/references.bib``). Topics with no
dedicated bibliography entry point to the section of the PDF instead.

Author: Thomas Vaudescal
Created: 2026
"""

from __future__ import annotations

from dataclasses import dataclass

import streamlit as st

__all__ = ["REFERENCES", "THEORY", "Reference", "TheoryEntry", "theory_box"]


@dataclass(frozen=True)
class Reference:
    """One entry of the PDF bibliography (section 6)."""

    bib_key: str
    citation: str


@dataclass(frozen=True)
class TheoryEntry:
    """Content of one theory box."""

    title: str
    latex: str
    text: str
    refs: tuple[int, ...] = ()
    pdf_section: str | None = None


REFERENCES: dict[int, Reference] = {
    1: Reference(
        "giles_glasserman_2006",
        "Giles et Glasserman (2006), *Smoking Adjoints: Fast Monte Carlo Greeks*, Risk",
    ),
    2: Reference(
        "capriotti_2011",
        "Capriotti (2011), *Fast Greeks by Algorithmic Differentiation*, "
        "Journal of Computational Finance",
    ),
    3: Reference(
        "giles_2008_vibrato",
        "Giles (2008), *Vibrato Monte Carlo Sensitivities*, MC & QMC Methods 2008",
    ),
    4: Reference(
        "derman_ergener_kani_1995",
        "Derman, Ergener et Kani (1995), *Static Options Replication*, "
        "Journal of Derivatives",
    ),
    5: Reference(
        "breeden_litzenberger_1978",
        "Breeden et Litzenberger (1978), *Prices of State-Contingent Claims "
        "Implicit in Option Prices*, Journal of Business",
    ),
    6: Reference(
        "carr_madan_1999",
        "Carr et Madan (1999), *Option Valuation Using the Fast Fourier Transform*, "
        "Journal of Computational Finance",
    ),
    7: Reference(
        "castagna_mercurio_2007",
        "Castagna et Mercurio (2007), *The Vanna-Volga Method for Implied "
        "Volatilities*, Risk",
    ),
    8: Reference(
        "glasserman_2003",
        "Glasserman (2003), *Monte Carlo Methods in Financial Engineering*, Springer",
    ),
    9: Reference(
        "savine_2018",
        "Savine (2018), *Modern Computational Finance: AAD and Parallel "
        "Simulations*, Wiley",
    ),
}


THEORY: dict[str, TheoryEntry] = {
    "decomposition": TheoryEntry(
        title="Décomposition d’une note",
        latex=(
            r"V_0^{\text{RC}} = \underbrace{N e^{-rT}}_{\text{zéro-coupon}}"
            r" + \underbrace{c N \sum_{j} \Delta t_j\, e^{-r t_j}}_{\text{coupons}}"
            r" - \underbrace{\frac{N}{S_0}\,\mathrm{Put}^{\mathrm{DI}}(K = S_0, B)}"
            r"_{\text{put vendu}}"
        ),
        text=(
            "Une note structurée se lit comme un portefeuille. Une obligation "
            "zéro-coupon rend le capital, des coupons rémunèrent l’investisseur, et "
            "une option qu’il vend finance ces coupons. Pour un reverse convertible à "
            "barrière, l’investisseur est vendeur d’un put down-and-in, et c’est la "
            "prime de ce put qui paie le coupon élevé. Cette décomposition guide "
            "ensuite le pricing et la couverture, brique par brique."
        ),
        refs=(5,),
        pdf_section="section 3, « Atelier de structuration »",
    ),
    "monte_carlo": TheoryEntry(
        title="Pricing par Monte-Carlo",
        latex=(
            r"\hat V_M = \frac{1}{M}\sum_{i=1}^{M} D\,\Pi\big(S^{(i)}\big),"
            r"\qquad \text{erreur type} = \frac{\hat\sigma}{\sqrt{M}}"
        ),
        text=(
            "Le prix est l’espérance risque-neutre du flux actualisé. Monte-Carlo "
            "l’estime par la moyenne sur $M$ trajectoires simulées. Par le théorème "
            "central limite, l’erreur type décroît en $1/\\sqrt{M}$ : diviser "
            "l’erreur par deux coûte quatre fois plus de trajectoires. Un prix "
            "Monte-Carlo s’affiche donc toujours avec son intervalle de confiance."
        ),
        refs=(8,),
    ),
    "variance_reduction": TheoryEntry(
        title="Réduction de variance",
        latex=(
            r"\hat V_{\text{anti}} = \frac{1}{M}\sum_{i=1}^{M}"
            r"\frac{\Pi\big(Z^{(i)}\big) + \Pi\big(-Z^{(i)}\big)}{2},"
            r"\qquad \hat V_{\text{cv}} = \hat V - \beta\big(\hat C - C\big)"
        ),
        text=(
            "Les variables antithétiques apparient chaque trajectoire à son miroir "
            "$-Z$. Elles réduisent la variance quand le payoff est monotone dans les "
            "chocs. Les suites à discrépance faible (Sobol) couvrent l’espace des "
            "chocs plus régulièrement que le hasard pur. Une variable de contrôle "
            "corrige l’estimateur de l’erreur commise sur un produit de prix connu "
            "$C$. Aucune de ces techniques ne change le prix visé, seulement la "
            "largeur de l’intervalle de confiance."
        ),
        refs=(8,),
    ),
    "aad": TheoryEntry(
        title="Différentiation adjointe (AAD)",
        latex=(
            r"\nabla_\theta V = \Big(\frac{\partial V}{\partial \theta_1}, \dots,"
            r"\frac{\partial V}{\partial \theta_n}\Big),"
            r"\qquad \text{coût}(\nabla_\theta V) \approx 3 \text{ à } 4"
            r"\times \text{coût}(V)"
        ),
        text=(
            "La différentiation adjointe parcourt le calcul à l’envers, de la sortie "
            "vers les entrées. Un seul passage arrière fournit toutes les dérivées du "
            "prix, quel que soit le nombre $n$ de paramètres. Son coût reste de "
            "l’ordre de trois à quatre pricings, là où les différences finies "
            "demandent un pricing de plus par paramètre. C’est le même mécanisme que "
            "la rétropropagation des réseaux de neurones."
        ),
        refs=(1, 2, 9),
    ),
    "vibrato": TheoryEntry(
        title="Payoffs discontinus et Vibrato",
        latex=(
            r"\frac{\partial}{\partial \theta}\,"
            r"\mathbb{E}\big[f(S_T) \,\big|\, \widehat{S}\,\big]"
            r" = \mathbb{E}\Big[f(S_T)\,"
            r"\frac{\partial \log p_\theta\big(S_T \,\big|\, \widehat{S}\,\big)}"
            r"{\partial \theta} \,\Big|\, \widehat{S}\,\Big],"
            r"\qquad \widehat{S} = S_{T-\Delta t}"
        ),
        text=(
            "Un payoff discontinu, comme une digitale ou un rappel d’autocall, a une "
            "dérivée nulle presque partout. La dérivée trajectorielle naïve vaut donc "
            "zéro, alors que le vrai delta ne l’est pas. Le lissage remplace "
            "l’indicatrice par une fonction douce, au prix d’un biais qui croît avec "
            "la largeur de lissage. Vibrato garde la dérivée trajectorielle "
            "jusqu’à $T-\\Delta t$, puis traite le dernier pas, "
            "gaussien conditionnellement au passé, par la méthode du rapport de "
            "vraisemblance. On dérive alors la densité $p_\\theta$ de ce pas, et non "
            "le payoff, ce qui donne un estimateur sans biais. Pour une digitale, "
            "l’espérance conditionnelle vaut même $\\Phi(d)$ en forme fermée, ce qui "
            "illustre pourquoi le conditionnement sur le dernier pas élimine le "
            "bruit de discontinuité."
        ),
        refs=(3,),
    ),
    "bucket_vega": TheoryEntry(
        title="Vegas par bucket",
        latex=(
            r"\mathcal{V}_{ij} = \frac{\partial V}"
            r"{\partial \sigma_{\text{impl}}(K_i, T_j)}"
        ),
        text=(
            "Un vega unique suppose que toute la surface de volatilité bouge d’un "
            "bloc. Les vegas par bucket mesurent la sensibilité du prix à chaque "
            "point $(K_i, T_j)$ de la surface. Sous Heston, ils passent par la "
            "calibration, par différentiation implicite, et ne vivent donc que dans "
            "cinq directions au plus, une par paramètre du modèle. Couvrir bucket "
            "par bucket revient à choisir des vanilles dont les vegas compensent "
            "ceux de la note."
        ),
        refs=(1, 7),
    ),
    "hedge_optimization": TheoryEntry(
        title="Optimisation de la couverture par buckets",
        latex=(
            r"\min_{q}\,\frac{\|W(t - A^\top q)\|_2^2}{\|W t\|_2^2}"
            r" + \lambda \sum_j \tilde q_j^2"
            r" + w_{\text{coût}}\left(\frac{\sum_j h_j |q_j|}"
            r"{\Delta\sigma_{\text{réf}}\,\|t\|_1}\right)^2,"
            r"\qquad u = \Delta_{\text{note}} - \sum_j q_j \Delta_j"
        ),
        text=(
            "L’appariement des buckets choisit les quantités $q_j$ d’options "
            "vanilles pour rapprocher leur vecteur de vega $A^\\top q$ de celui "
            "de la note $t$, tout en pénalisant la taille des positions (terme "
            "ridge $\\lambda$) et le coût total en demi-fourchette "
            "$\\sum_j h_j |q_j|$. Un élagage final garde au plus $N_{\\max}$ "
            "options afin de limiter la complexité du book. Le sous-jacent $u$ "
            "neutralise ensuite exactement le delta résiduel sans modifier les "
            "buckets de vega ni le gamma."
        ),
        refs=(4, 7),
        pdf_section="section 3, «\u00a0Atelier de couverture\u00a0»",
    ),
    "static_replication": TheoryEntry(
        title="Réplication statique",
        latex=(r"\frac{\partial^2 C}{\partial K^2}(K, T) = e^{-rT}\, q_T(K)"),
        text=(
            "Les prix des vanilles d’échéance $T$ fixent la densité risque-neutre "
            "$q_T$ de $S_T$. Tout payoff européen se réplique donc par un "
            "portefeuille statique de calls et de puts. Pour une option à barrière, "
            "Derman, Ergener et Kani choisissent des vanilles qui annulent la valeur "
            "du portefeuille sur la barrière, à une série de dates. Plus on ajoute "
            "de vanilles, plus l’erreur sur la barrière diminue, sans aucun "
            "rebalancement."
        ),
        refs=(4, 5),
    ),
    "delta_hedging": TheoryEntry(
        title="Couverture en delta",
        latex=(
            r"\text{P\&L}_{\text{vendeur}} \approx \frac{1}{2}\sum_{k}"
            r"\Gamma_{t_k} S_{t_k}^2 \big(\sigma^2 - \hat\sigma^2\big)\Delta t"
            r" - \sum_{k} \text{coûts}_k"
        ),
        text=(
            "Le vendeur d’une option la réplique en détenant delta actions, "
            "rebalancées à dates discrètes. Ici $\\Gamma > 0$ est le gamma de "
            "l’option vendue, et le vendeur est donc court en gamma. Entre deux "
            "dates, il gagne quand la volatilité réalisée $\\hat\\sigma$ reste sous "
            "la volatilité implicite $\\sigma$ encaissée dans la prime, et il perd "
            "dans le cas contraire. Rebalancer plus souvent réduit la dispersion "
            "de ce P&L, mais chaque transaction coûte une demi-fourchette. Le bon "
            "réglage est donc un compromis entre fréquence et frottements."
        ),
        pdf_section="section 3, « Atelier de couverture »",
    ),
    "var_cvar": TheoryEntry(
        title="VaR et CVaR",
        latex=(
            r"\mathbb{P}\big(\text{P\&L} < -\mathrm{VaR}_\alpha\big) = 1 - \alpha,"
            r"\qquad \mathrm{CVaR}_\alpha = -\,\mathbb{E}\big[\text{P\&L}"
            r"\,\big|\, \text{P\&L} \le -\mathrm{VaR}_\alpha\big]"
        ),
        text=(
            "La VaR à 99 % est la perte que le book ne dépasse que dans 1 % des "
            "scénarios. Elle ne dit rien de la taille des pertes au-delà de ce "
            "seuil. La CVaR, ou expected shortfall, fait la moyenne de ces pertes "
            "extrêmes, et c’est une mesure de risque cohérente. Sur un book couvert, "
            "les deux se lisent sur la distribution du P&L résiduel."
        ),
        refs=(8,),
        pdf_section="section 3, « Backtest et risque »",
    ),
    "model_risk": TheoryEntry(
        title="Risque de modèle",
        latex=(
            r"C^{\text{GBM}}(K, T) \approx C^{\text{Heston}}(K, T)"
            r"\quad \not\Rightarrow \quad "
            r"V^{\text{GBM}}_{\text{note}} = V^{\text{Heston}}_{\text{note}}"
        ),
        text=(
            "Les prix des vanilles ne fixent que la loi de $S_T$ échéance par "
            "échéance. Une note path-dependent dépend de la loi jointe de toute la "
            "trajectoire, que deux modèles calibrés peuvent décrire différemment. "
            "La matrice de risque de modèle croise le modèle qui construit la "
            "couverture et le modèle qui rejoue le marché. Une couverture optimale "
            "sous un modèle ne l’est plus nécessairement sous un autre."
        ),
        refs=(5,),
        pdf_section="section 3, « Backtest et risque »",
    ),
}


def _reference_line(entry: TheoryEntry) -> str:
    parts = [f"[{i}] {REFERENCES[i].citation}" for i in entry.refs]
    if entry.pdf_section:
        parts.append(f"PDF, {entry.pdf_section}")
    return "Références du PDF (bibliographie, section 6) : " + " · ".join(parts)


def theory_box(key: str, *, expanded: bool = False) -> None:
    """Render the collapsible theory box ``THEORY[key]``.

    Raises
    ------
    KeyError
        If ``key`` is not a known topic.
    """
    entry = THEORY[key]
    with st.expander(f"Théorie · {entry.title}", expanded=expanded):
        st.latex(entry.latex)
        st.markdown(entry.text)
        st.caption(_reference_line(entry))

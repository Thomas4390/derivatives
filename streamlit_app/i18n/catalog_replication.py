"""
Curated French → English translation catalog for App 4 (Structured Note Replication)
====================================================================================

Covers every tab, sidebar panel, stepper, viewpoint banner, KPI card, chart
(titles, subtitles, axes, legends, play buttons, sliders, annotations, hover
templates, and dynamic worked examples), table view, tooltip, and theory box of
``streamlit_app/replication/``.

Author: Thomas Vaudescal
Created: 2026
"""

from __future__ import annotations

import re

from streamlit_app.i18n.core import Translator, _normalize_key

# Common regex building blocks (tolerate French NBSP/NNBSP, curly apostrophes,
# typographic minus signs, and HTML-escaped ampersands).
_SP = r"[\s\u00a0\u202f]*"
_SP1 = r"[\s\u00a0\u202f]+"
_AP = r"['’]"
_NUM = r"[+\-−]?\d+(?:[\u202f\u00a0 ]\d{3})*(?:,\d+)?"
_PCT = rf"{_NUM}{_SP}%"
_PNL = r"P&(?:amp;)?L"
_QUOT_L = r"«[\s\u00a0\u202f]*"
_QUOT_R = r"[\s\u00a0\u202f]*»"
_YEAR_U = r"an(?:s|\(s\))?"

_STAGE_MAP: dict[str, str] = {
    "Structurer": "Structure",
    "Pricer": "Price",
    "Mesurer": "Measure",
    "Couvrir": "Hedge",
    "Backtester": "Backtest",
}

_ACTOR_MAP: dict[str, str] = {
    "le desk": "the desk",
    "l'investisseur": "the investor",
    "l’investisseur": "the investor",
}

_FREQ_MAP: dict[str, str] = {
    "mensuelle": "monthly",
    "trimestrielle": "quarterly",
    "semestrielle": "semi-annual",
    "annuelle": "annual",
}

_BOOK_SHORT_MAP: dict[str, str] = {
    "non couvert": "unhedged",
    "tenu": "held",
    "débouclé": "unwound",
}

_OUTCOME_LOWER_MAP: dict[str, str] = {
    "rappel anticipé": "early call",
    "barrière intacte": "barrier intact",
    "pair à l’échéance": "par at maturity",
    "pair à l'échéance": "par at maturity",
    "touchée, capital rendu": "touched, par returned",
    "perte en capital": "capital loss",
    "perte couverte": "covered loss",
    "capital protégé": "capital protected",
    "hausse partagée": "shared upside",
    "hausse plafonnée": "capped upside",
}

_SCENARIO_MAP: dict[str, str] = {
    "Aléatoire": "Random",
    "Rappelée tôt": "Called early",
    "Barrière KI touchée": "KI barrier touched",
    "Jusqu’à l’échéance": "Held to maturity",
    "Jusqu'à l'échéance": "Held to maturity",
}

_MODE_LOWER_MAP: dict[str, str] = {
    "construction manuelle": "manual build",
    "appariement des buckets": "bucket matching",
    "bucket matching": "bucket matching",
    "variance minimale": "minimum variance",
}


def _tr_stage(name: str) -> str:
    return _STAGE_MAP.get(name.strip(), name.strip())


def _tr_actor(name: str) -> str:
    return _ACTOR_MAP.get(name.strip(), name.strip())


def _tr_outcome_lower(name: str) -> str:
    return _OUTCOME_LOWER_MAP.get(name.strip().lower(), name.strip())


def _tr_years(raw: str) -> str:
    """Convert ``'1,5 an'`` / ``'3 ans'`` / ``'0,25 an(s)'`` to ``'1.5 yr'`` / ``'3 yrs'``."""
    m = re.match(rf"({_NUM})\s*({_YEAR_U})$", raw.strip())
    if not m:
        return raw
    num_s, unit = m.group(1), m.group(2)
    if unit == "an(s)":
        return f"{num_s} yr(s)"
    return f"{num_s} {'yrs' if unit == 'ans' else 'yr'}"


def _tr_model_list(raw: str) -> str:
    return re.sub(r"\s+et\s+", " and ", raw)


def _tr_greek_reading(text: str) -> str:
    """Translate a single ``greek_reading(...)`` sentence inside a KPI tooltip."""
    m = re.match(
        rf"^((?:Delta|Gamma|Vega|Rho|Thêta)) sous deux erreurs types{_SP}:{_SP1}"
        r"on ne peut pas conclure sur son signe\.$",
        text,
    )
    if m:
        lbl = "Theta" if m.group(1) == "Thêta" else m.group(1)
        return f"{lbl} is below two std errors: its sign cannot be concluded."
    specs = (
        (
            rf"^Si le spot monte de 1{_SP}%, (le desk|l{_AP}investisseur) (gagne|perd) ({_PCT}) du nominal\.$",
            lambda r: f"If spot rises 1%, {_tr_actor(r.group(1))} {'gains' if r.group(2) == 'gagne' else 'loses'} {r.group(3)} of notional.",
        ),
        (
            (rf"^Si le spot bouge de 1{_SP}%, à la hausse comme à la baisse, (le desk|l{_AP}investisseur) "
            rf"(gagne|perd) ({_PCT}) du nominal en plus de l{_AP}effet du delta\.$"),
            lambda r: f"If spot moves 1% up or down, {_tr_actor(r.group(1))} {'gains' if r.group(2) == 'gagne' else 'loses'} {r.group(3)} of notional on top of delta.",
        ),
        (
            rf"^Si la vol monte de 1 pt, (le desk|l{_AP}investisseur) (gagne|perd) ({_PCT}) du nominal\.$",
            lambda r: f"If vol rises 1 pt, {_tr_actor(r.group(1))} {'gains' if r.group(2) == 'gagne' else 'loses'} {r.group(3)} of notional.",
        ),
        (
            rf"^Si les taux montent de 1 pt, (le desk|l{_AP}investisseur) (gagne|perd) ({_PCT}) du nominal\.$",
            lambda r: f"If rates rise 1 pt, {_tr_actor(r.group(1))} {'gains' if r.group(2) == 'gagne' else 'loses'} {r.group(3)} of notional.",
        ),
        (
            (rf"^Chaque jour qui passe, à marché inchangé, (le desk|l{_AP}investisseur) "
            rf"(gagne|perd) ({_PCT}) du nominal\.$"),
            lambda r: f"Each calendar day, all else equal, {_tr_actor(r.group(1))} {'gains' if r.group(2) == 'gagne' else 'loses'} {r.group(3)} of notional.",
        ),
    )
    for rx, fn in specs:
        hit = re.match(rx, text)
        if hit:
            return fn(hit)
    return text


def _tr_greek_kpi_help(
    unit: str, err: str, badge: str, method: str, reading: str
) -> str:
    en_unit = _EXACT.get(unit.strip(), unit.strip())
    en_badge = _EXACT.get(badge.strip(), badge.strip())
    en_method = _EXACT.get(method.strip(), method.strip())
    en_reading = _tr_greek_reading(reading.strip())
    return f"{en_unit} · Std error: ± {err} · {en_badge} ({en_method}). {en_reading}"


# ---------------------------------------------------------------------------
# 1. Exact matches (checked first on full strings & HTML text segments)
# ---------------------------------------------------------------------------
_EXACT: dict[str, str] = {
    # --- App header, tabs, footer, sidebar, stepper ---
    "Réplication de notes structurées": "Structured Note Replication",
    "Structurer une note, la pricer, mesurer ses sensibilités, la couvrir par des vanilles, puis rejouer le book couvert.": (
        "Structure a note, price it, measure its sensitivities, hedge it with vanillas, and backtest the hedged book."
    ),
    "Outil pédagogique": "Teaching tool",
    "Outil pédagogique : structurer, pricer, mesurer, couvrir, backtester": (
        "Teaching tool: structure, price, measure, hedge, backtest"
    ),
    "Moteur de simulation : Rust": "Simulation engine: Rust",
    "Moteur de simulation : Numba (repli)": "Simulation engine: Numba (fallback)",
    "1 · Structurer": "1 · Structure",
    "2 · Pricer": "2 · Price",
    "3 · Mesurer": "3 · Measure",
    "4 · Couvrir": "4 · Hedge",
    "5 · Backtester": "5 · Backtest",
    "Réplication": "Replication",
    "Configuration de la note": "Note configuration",
    "Produit et modèle": "Product & model",
    "Structurer": "Structure",
    "Pricer": "Price",
    "Mesurer": "Measure",
    "Couvrir": "Hedge",
    "Backtester": "Backtest",
    "Note active": "Active note",
    "Étapes": "Stages",
    "à faire": "pending",
    "à jour": "up to date",
    "à recalculer": "recompute",
    "entrées invalides": "invalid inputs",
    "term sheet invalide": "invalid term sheet",
    "Le term sheet affiché est invalide. Les résultats ci-dessous portent sur le dernier term sheet valide.": (
        "The displayed term sheet is invalid. The results below refer to the last valid term sheet."
    ),
    # --- Viewpoint toggle, banner & intro ---
    "Point de vue": "Point of view",
    "🏦 Desk": "🏦 Desk",
    "👤 Investisseur": "👤 Investor",
    "A vendu la note et la couvre": "Sold the note and hedges it",
    "Détient la note et touche le coupon": "Holds the note and earns the coupon",
    "Change le signe des Greeks et des vegas affichés. Le P&L du Backtester reste toujours celui du desk.": (
        "Flips the sign of displayed Greeks and vegas. Backtest P&L is always from the desk's perspective."
    ),
    "Point de vue de l’investisseur : il détient la note, soit une obligation et des options. Sur un Phénix ou un reverse convertible, il est vendeur d’un put down-and-in, et le coupon est la prime de ce put.": (
        "Investor's point of view: holds the note—a bond plus options. On a Phoenix or reverse convertible, "
        "the investor is short a down-and-in put, and the coupon is the premium of that put."
    ),
    "Point de vue du desk : il a vendu la note et détient la position miroir de l’investisseur. Sur un Phénix ou un reverse convertible, il est acheteur du put down-and-in, et il couvre ce risque avec des vanilles.": (
        "Desk's point of view: sold the note and holds the mirror position of the investor. On a Phoenix or "
        "reverse convertible, the desk is long the down-and-in put and hedges this risk with vanillas."
    ),
    "Comprendre le point de vue : desk ou investisseur": "Understanding the point of view: desk vs. investor",
    (
        "**Deux contreparties, une seule note.** La banque émet la note, et son desk "
        "de dérivés la vend à l’investisseur. L’investisseur paie 100 et reçoit des "
        "coupons et un remboursement conditionnels. Les deux tiennent la même note, "
        "chacun de son côté.\n\n"
        "**Ce que détient l’investisseur.** La note se décompose en une obligation "
        "zéro-coupon et des options. Sur un Phénix ou un reverse convertible, "
        "l’investisseur est vendeur d’un put down-and-in : le coupon est la prime de "
        "ce put, et il perd sous la barrière à l’échéance. Sa question est simple : "
        "combien je gagne, et combien je peux perdre ?\n\n"
        "**Ce que détient le desk.** Le desk tient la position miroir : il est "
        "acheteur du put. Il encaisse la marge à l’émission (le prix payé moins la "
        "valeur estimée de la note), puis il couvre le risque restant avec des "
        "vanilles. Sa question : quel risque je porte, et combien coûte sa "
        "couverture ?\n\n"
        "**Ce que change la bascule.** Elle change le signe des Greeks et des vegas "
        "affichés. Exemple : un delta de la note de +0,21 pour l’investisseur se lit "
        "−0,21 pour le desk. Les prix ne changent pas. Le Backtester montre toujours "
        "le P&L du desk, car c’est le desk qui couvre."
    ): (
        "**Two counterparties, one note.** The bank issues the note, and its derivatives desk "
        "sells it to the investor. The investor pays 100 and receives conditional coupons and "
        "redemption. Both hold the same note, each from their own side.\n\n"
        "**What the investor holds.** The note decomposes into a zero-coupon bond and options. "
        "On a Phoenix or reverse convertible, the investor is short a down-and-in put: the "
        "coupon is that put's premium, and the investor loses below the barrier at maturity. "
        "Their question is simple: how much can I earn, and how much can I lose?\n\n"
        "**What the desk holds.** The desk holds the mirror position: it is long the put. It "
        "earns the upfront margin at issuance (issue price minus estimated value), then hedges "
        "the remaining risk with vanillas. Its question: what risk am I carrying, and how much "
        "does it cost to hedge?\n\n"
        "**What the toggle changes.** It flips the sign of displayed Greeks and vegas. Example: "
        "a note delta of +0.21 for the investor reads -0.21 for the desk. Prices do not change. "
        "The Backtest tab always reports the desk's P&L, because the desk is the one hedging."
    ),
    "signe de l’investisseur": "investor sign",
    "signe du desk": "desk sign",
    # --- Shared UI Chrome ---
    "ⓘ Comment lire ce graphique": "ⓘ How to read this chart",
    "Voir les données": "Show data",
    "Exemple.": "Example.",
    "Lecture.": "Takeaway.",
    "n. d.": "N/A",
    "aucune": "none",
    "aucun": "none",
    "Vue des buckets": "Bucket view",
    "Relief 3D": "3D relief",
    "Carte": "2D map",
    "Relief 3D pour la forme, carte pour lire chaque cotation.": (
        "3D relief for overall shape, 2D map to read each quote."
    ),
    "Choisir des modèles": "Choose models",
    "▶ / ❚❚ Lecture": "▶ / ❚❚ Play",
    "Cliquer pour filtrer": "Click to filter",
    "Issues": "Outcomes",
    "<b>Issues</b><br><sup>Cliquer pour filtrer</sup>": "<b>Outcomes</b><br><sup>Click to filter</sup>",
    # --- Presets & note kinds ---
    "Phénix 3 ans": "Phoenix 3Y",
    "Reverse Convertible 1 an, barrière 70 %": "Reverse Convertible 1Y, 70% barrier",
    "Capital Protégé 5 ans, participation 80 %": "Capital Protected 5Y, 80% participation",
    "BNC · Phénix à mémoire 5 ans (NBC34410)": "NBC · 5Y Memory Phoenix (NBC34410)",
    "BNC · Phénix 5 ans, coupon mensuel (NBC34831)": "NBC · 5Y Monthly-Coupon Phoenix (NBC34831)",
    "BNC · Phénix 5 ans, haut coupon 14,70 % (NBC34924)": "NBC · 5Y High-Coupon 14.70% Phoenix (NBC34924)",
    "BNC · Coupon fixe 5 ans, barrière 70 % (NBC25544)": "NBC · 5Y Fixed Coupon, 70% Barrier (NBC25544)",
    "BNC · Coupon fixe 5 ans, mensuel, barrière 60 % (NBC25545)": "NBC · 5Y Monthly Fixed Coupon, 60% Barrier (NBC25545)",
    "BNC · Capital protégé 4 ans, plafond 40 % (NBC32373)": "NBC · 4Y Capital Protected, 40% Cap (NBC32373)",
    "BNC · Capital protégé 5 ans, sans plafond (NBC32485)": "NBC · 5Y Capital Protected, Uncapped (NBC32485)",
    # --- KI barrier monitoring ---
    "Suivi barrière KI": "KI barrier monitoring",
    "Continue (chaque jour)": "Continuous (daily)",
    "Aux dates d’observation": "Observation dates",
    "À l’échéance (européenne)": "At maturity (European)",
    "Continue : chaque jour. Dates d’observation : aux dates de coupon. Échéance : barrière européenne (standard BNC).": (
        "Continuous: daily. Observation dates: on coupon dates. At maturity: European barrier (NBC standard)."
    ),
    # --- Non-call & AR decrement ---
    "Premier rappel (ans)": "First call (years)",
    "Période initiale sans rappel anticipé (0 : rappel possible dès la première date d’observation).": (
        "Initial non-call period (0: callable from the first observation date)."
    ),
    "Indice / Décrément AR": "Index / AR decrement",
    "Standard (sans décrément)": "Standard (no decrement)",
    "Décrément en pourcentage (AR)": "Percentage decrement (AR)",
    "Décrément en points fixes (AR)": "Fixed-point decrement (AR)",
    "Un indice à rendement ajusté (AR) réinvestit les dividendes puis soustrait un décrément fixe annuel, en pourcentage ou en points fixes.": (
        "An adjusted return (AR) index reinvests dividends and deducts a fixed annual decrement, either as a percentage or in fixed index points."
    ),
    "Décrément annuel (%)": "Annual decrement (%)",
    "Déduction annuelle de l’indice AR, exprimée en % du niveau courant (pourcentage) ou en % du spot initial S₀ (points fixes).": (
        "Annual AR index deduction, expressed in % of the current level (percentage mode) or in % of the initial spot S₀ (fixed-point mode)."
    ),
    "Le taux de décrément annuel doit être compris entre 0 % et 25 %.": (
        "The annual decrement rate must be between 0% and 25%."
    ),
    # --- Simulated path display controls & period axis labels ---
    "⚙️ Paramètres d’affichage des trajectoires": "⚙️ Path display settings",
    "Trajectoires affichées": "Displayed paths",
    "Nombre de trajectoires dessinées sur ce graphique. Réduire ce nombre rend chaque chemin plus lisible.": (
        "Number of paths drawn on this chart. Lowering it makes individual paths easier to read."
    ),
    "Nombre de notes simulées dessinées sur ce graphique, une par point.": (
        "Number of simulated notes drawn on this chart, one per dot."
    ),
    "Opacité des chemins (%)": "Path opacity (%)",
    "Ajuste la transparence des courbes simulées (100 % = réglage automatique selon le nombre de trajectoires).": (
        "Adjusts simulated path transparency (100% = automatic scaling based on path count)."
    ),
    "Ajuste la transparence des points et de l’histogramme (100 % = réglage par défaut).": (
        "Adjusts the transparency of the dots and the histogram (100% = default)."
    ),
    "Enveloppe P10–P90 et médiane": "P10–P90 band & median",
    "Affiche la bande P10–P90 et la médiane des notes encore en vie.": (
        "Shows the P10–P90 band and median of still-alive notes."
    ),
    "Étoiles de rappel (★)": "Autocall stars (★)",
    "Affiche un marqueur ★ aux points de rappel anticipé.": (
        "Draws a ★ marker at early autocall points."
    ),
    "Remplace par un marqueur ★ le point de chaque note rappelée.": (
        "Replaces the dot of each called note with a ★ marker."
    ),
    "Non rappelable": "Non-call",
    "Périodes de rappel et d’observation": "Autocall & observation periods",
    "Périodes d’observation": "Observation periods",
    "Périodes de rappel": "Autocall periods",
    "Périodes de rappel, puis échéance": "Autocall periods, then maturity",
    "Issue à l’échéance": "Outcome at maturity",
    "1 an": "1 yr",
    "2 ans": "2 yrs",
    "3 ans": "3 yrs",
    "4 ans": "4 yrs",
    "5 ans": "5 yrs",
    "Coupon conditionnel, rappel anticipé, capital exposé sous la barrière KI.": (
        "Conditional coupon, early autocall, capital at risk below the KI barrier."
    ),
    "Coupon fixe, capital exposé si la barrière KI est touchée.": (
        "Fixed coupon, capital at risk if the KI barrier is touched."
    ),
    "Nominal rendu à maturité, plus une participation plafonnée.": (
        "Principal repaid at maturity, plus capped upside participation."
    ),
    # --- Frequencies ---
    "mensuelle": "monthly",
    "trimestrielle": "quarterly",
    "semestrielle": "semi-annual",
    "annuelle": "annual",
    # --- Outcomes & Ledger events ---
    "Rappel anticipé": "Early call",
    "Barrière intacte": "Barrier intact",
    "Touchée, capital rendu": "Touched, par returned",
    "Perte en capital": "Capital loss",
    "Perte couverte": "Covered loss",
    "Capital protégé": "Capital protected",
    "Hausse partagée": "Shared upside",
    "Hausse plafonnée": "Capped upside",
    "Touche barrière KI": "KI barrier touch",
    "Touche barrière KI (obs.)": "KI barrier touch (obs.)",
    "Touche KI": "KI touch",
    "Touche KI (obs.)": "KI touch (obs.)",
    "KI franchie à l’échéance": "KI breached at maturity",
    "KI (échéance)": "KI (maturity)",
    "KI évaluée à l’échéance": "KI checked at maturity",
    "Barrière KI franchie à l’échéance": "KI barrier breached at maturity",
    "Barrière KI touchée (observation)": "KI barrier touched (observation)",
    "Rappel": "Autocall",
    "Note en vie": "Note alive",
    "Note arrêtée": "Note stopped",
    "P10–P90 (en vie)": "P10–P90 (alive)",
    "Médiane (en vie)": "Median (alive)",
    "Médiane": "Median",
    "Rappel, nominal remboursé avec le coupon": "Autocall, par repaid with coupon",
    "Rappel, nominal remboursé": "Autocall, par repaid",
    "Coupon payé avec mémoire, remboursement final": "Coupon paid with memory, final redemption",
    "Coupon payé avec mémoire": "Coupon paid with memory",
    "Coupon payé, remboursement final": "Coupon paid, final redemption",
    "Coupon payé": "Coupon paid",
    "Coupon manqué, remboursement final": "Coupon missed, final redemption",
    "Coupon manqué": "Coupon missed",
    "Observation, remboursement final": "Observation, final redemption",
    "Observation": "Observation",
    "Barrière KI touchée": "KI barrier touched",
    "Barrière KI non touchée": "KI barrier not touched",
    "Remboursement à maturité": "Redemption at maturity",
    "Remboursement final": "Final redemption",
    "Sans touche": "Untouched",
    "Touchée": "Touched",
    # --- Tab 1: Structurer widgets, headers, KPIs, labels ---
    "Préréglage": "Preset",
    "Modèle de pricing": "Pricing model",
    "Spread de financement de l’émetteur (pb)": "Issuer funding spread (bp)",
    "Écart entre le taux auquel l’émetteur emprunte et le taux sans risque. La note est une dette de l’émetteur : il actualise ses flux à ce taux, ce qui donne la valeur estimée, plus basse que le coût de réplication. 100 pb par défaut.": (
        "Spread between the issuer's borrowing rate and the risk-free rate. The note is a debt obligation of "
        "the issuer: discounting cash flows at this rate gives the estimated value, lower than the replication "
        "cost. Default 100 bp."
    ),
    "Marge visée (% du nominal)": "Target margin (% of notional)",
    "Part du prix d’émission que l’émetteur garde : distribution, couverture et profit. Le structureur la fixe, puis cherche le coupon.": (
        "Share of the issue price retained by the issuer for distribution, hedging, and profit. The structurer "
        "sets this target and solves for the fair coupon."
    ),
    "Maturité (ans)": "Maturity (yrs)",
    "Grille trimestrielle, de 0,25 à 5 ans, comme la surface de volatilité.": (
        "Quarterly grid from 0.25 to 5 years, matching the volatility surface."
    ),
    "Fréquence des dates d’observation (coupon, rappel).": (
        "Frequency of observation dates (coupon, autocall)."
    ),
    "Coupon annuel (%)": "Annual coupon (%)",
    "Taux annuel, versé au prorata de la période.": "Annual rate, paid pro rata per observation period.",
    "Rappel (% spot)": "Autocall (% spot)",
    "La note est remboursée par anticipation si le sous-jacent finit une date d’observation au-dessus de ce seuil.": (
        "The note is redeemed early if the underlying closes above this threshold on an observation date."
    ),
    "Seuil coupon (% spot)": "Coupon barrier (% spot)",
    "Le coupon de la date est versé si le sous-jacent est au-dessus de ce niveau.": (
        "The period coupon is paid if the underlying closes above this level."
    ),
    "Barrière KI (% spot)": "KI barrier (% spot)",
    "Sous cette barrière, le put down-and-in vendu par l’investisseur s’active.": (
        "Below this barrier, the down-and-in put sold by the investor knocks in."
    ),
    "Participation (%)": "Participation (%)",
    "Part de la hausse du sous-jacent reversée à maturité, jusqu’au plafond.": (
        "Share of the underlying's upside paid at maturity, up to the cap."
    ),
    "Coupon à mémoire": "Memory coupon",
    "Un coupon manqué est rattrapé à la première date où la barrière de coupon est franchie.": (
        "Any missed coupon is caught up on the first subsequent observation date above the coupon barrier."
    ),
    "Trajectoires dessinées": "Displayed paths",
    "Nombre de trajectoires des graphiques de trajectoires et de payoffs. Les parts de chaque issue se lisent sur ces trajectoires, avec leur intervalle de confiance à 95 %. Un N plus grand ajoute des trajectoires sans changer les premières.": (
        "Number of paths drawn in the trajectory and payoff charts. Outcome shares and their 95% confidence "
        "intervals are measured on these paths. Increasing N adds paths without altering the first ones."
    ),
    "Appliquer ce coupon": "Apply this coupon",
    "Écrit ce coupon, arrondi au centième de point, dans le term sheet ci-dessus.": (
        "Writes this coupon, rounded to two decimal places, into the term sheet above."
    ),
    "Rien n’est recalculé tant que le term sheet est invalide. Les étapes suivantes restent sur le dernier term sheet valide.": (
        "Nothing is recomputed while the term sheet is invalid. Downstream stages keep the last valid term sheet."
    ),
    "Pricing Monte-Carlo de la note…": "Monte-Carlo pricing of the note…",
    "Comment vit la note": "How the note behaves",
    "Les trois graphiques ci-dessous reprennent ces issues avec les mêmes couleurs.": (
        "The three charts below reuse these outcomes with the same color coding."
    ),
    "Issue": "Outcome",
    "Quand": "When",
    "Pourquoi": "Why",
    "L’investisseur reçoit": "Investor receives",
    "Le billet vu par l’investisseur": "Investor perspective",
    "Valeur et décomposition": "Value & decomposition",
    "Surface de structuration 3D": "3D structuring surface",
    "Valeur selon le spot et le temps restant": "Value by spot and remaining time",
    "Durée de vie espérée": "Expected life",
    "Durée moyenne de la note jusqu’au rappel anticipé ou à l’échéance.": (
        "Average life of the note until early autocall or maturity."
    ),
    "Rendement annuel moyen": "Mean annual return",
    "Moyenne, sur les trajectoires, du rendement annualisé simple : (coupons + remboursement) / nominal − 1, divisé par la durée de vie. Non actualisé, sous la mesure risque neutre, une hypothèse prudente pour un indice actions dont la dérive réelle porte une prime de risque.": (
        "Path average of simple annualized return: (coupons + redemption) / notional - 1, divided by life. "
        "Undiscounted, under the risk-neutral measure—a conservative assumption for an equity index whose "
        "real-world drift carries a risk premium."
    ),
    "Probabilité de perte": "Loss probability",
    "Probabilité que le capital remboursé soit inférieur au nominal, coupons non compris.": (
        "Probability that repaid principal falls below par, excluding coupons."
    ),
    "Perte moyenne si perte": "Mean loss given loss",
    "Perte moyenne de capital, en % du nominal, sur les seules trajectoires qui perdent.": (
        "Average principal loss (% of notional) conditional on losing paths."
    ),
    "Valeur estimée": "Estimated value",
    "Marge émetteur": "Issuer margin",
    "Prix d’émission − valeur estimée, en % du nominal. Elle paie la distribution, la couverture et le profit de l’émetteur. Négative, la note vaut plus que son prix.": (
        "Issue price minus estimated value (% of notional). Covers distribution, hedging, and issuer profit. "
        "If negative, the note is worth more than its issue price."
    ),
    "Coupon équitable": "Fair coupon",
    "Coût de réplication": "Replication cost",
    "Valeur des briques actualisées au taux sans risque, en % du nominal : ce que coûte la note au desk qui la réplique.": (
        "Value of the note's building blocks discounted at the risk-free rate (% of notional): the desk's "
        "replication cost."
    ),
    "Financement": "Funding",
    "IC à 95 %": "95% CI",
    "Demi-largeur de l’intervalle de confiance à 95 % de la valeur estimée, 1,96 erreur type, en points de % du nominal.": (
        "Half-width of the 95% confidence interval of the estimated value (1.96 std errors, in % of notional)."
    ),
    "Cette note ne verse pas de coupon : la marge se règle par la participation.": (
        "This note pays no coupon: issuer margin is set via the participation rate."
    ),
    # --- Waterfall, journeys, payoff & structure charts ---
    "Zéro-<br>coupon": "Zero-<br>coupon",
    "Zéro-coupon": "Zero-coupon",
    "Coupons": "Coupons",
    "Options": "Options",
    "Coût de<br>réplication": "Replication<br>cost",
    "Coût de réplication (taux sans risque)": "Replication cost (risk-free rate)",
    "Finan-<br>cement": "Funding",
    "Financement émetteur": "Issuer funding",
    "Valeur<br>estimée": "Estimated<br>value",
    "Valeur<br>modèle": "Model<br>value",
    "Marge<br>émetteur": "Issuer<br>margin",
    "Marge<br>nominal −<br>valeur": "Margin<br>par -<br>value",
    "Prix<br>d’émission": "Issue<br>price",
    "Prix d’émission": "Issue price",
    "Nominal": "Notional",
    "Brique": "Building block",
    "Brique de la note": "Note building block",
    "Montant (% du nominal)": "Amount (% of notional)",
    "Montant (% nominal)": "Amount (% notional)",
    "1. Réplication sans risque": "1. Risk-free replication",
    "2. Financement": "2. Funding",
    "3. Marge et émission": "3. Margin & issue",
    "Comment la note peut se terminer : une trajectoire par issue": (
        "How the note can end: one typical path per outcome"
    ),
    "Ce que chaque note a rendu, au fil du temps": "What each note has paid out over time",
    "Niveau du sous-jacent (% du fixing), figé à l’arrêt de la note": (
        "Underlying level (% of fixing), frozen when the note stops"
    ),
    "Reçu jusqu’ici (% du nominal)": "Received so far (% of notional)",
    "Reçu (% du nominal)": "Received (% of notional)",
    "% du fixing": "% of fixing",
    "% du nominal": "% of notional",
    "% nominal": "% notional",
    "Temps (années)": "Time (years)",
    "Instant : ": "Time: ",
    "Trajectoires : ": "Paths: ",
    "Itération : ": "Iteration: ",
    "Zone de rappel": "Autocall zone",
    "Sous la barrière": "Below barrier",
    "Sous la barrière (obs.)": "Below barrier (obs.)",
    "Capital protégé par la barrière": "Principal protected by barrier",
    "Capital protégé à l’échéance": "Principal protected at maturity",
    "Protection": "Protection",
    "Participation": "Participation",
    "Plafond": "Cap",
    "Obligation": "Bond",
    "Obligation zéro-coupon": "Zero-coupon bond",
    "Call acheté": "Long call",
    "Put vendu": "Short put",
    "Put down-and-in vendu, si la barrière est touchée": "Short down-and-in put (if barrier touched)",
    "Put européen + digital vendus (barrière à l’échéance)": "Short European put + digital (maturity barrier)",
    "Capital si barrière touchée": "Capital if barrier touched",
    "Capital à l’échéance": "Principal at maturity",
    "Capital de la note": "Note principal",
    "Capital, barrière jamais touchée": "Principal, barrier untouched",
    "Capital, barrière touchée": "Principal, barrier touched",
    "Barrière KI européenne franchie à l’échéance : le put vendu, qui finance le coupon, est exercé.": (
        "European KI barrier breached at maturity: the short put financing the coupon is exercised."
    ),
    "Barrière KI européenne franchie à l’échéance : la baisse dépasse ce que les coupons rapportent.": (
        "European KI barrier breached at maturity: the loss exceeds coupon income."
    ),
    "Les coupons, versés quoi qu’il arrive, dépassent la baisse constatée à l’échéance.": (
        "Unconditional coupons exceed the loss observed at maturity."
    ),
    "Aux dates d’observation, le marché reste entre la barrière et le seuil de rappel.": (
        "On observation dates, the market stays between the barrier and the autocall trigger."
    ),
    "Cas": "Case",
    "Date (années)": "Date (years)",
    "Niveau (% du fixing)": "Level (% of fixing)",
    "Niveau final (% du fixing)": "Final level (% of fixing)",
    "Niveau final (% du spot initial)": "Final level (% of initial spot)",
    "niveau final": "final level",
    "Niveau final S<sub>T</sub>/S<sub>0</sub> (% du spot initial)": "Final level S<sub>T</sub>/S<sub>0</sub> (% of initial spot)",
    "Événement": "Event",
    "Coupon (% du nominal)": "Coupon (% of notional)",
    "Capital (% du nominal)": "Principal (% of notional)",
    "Cumul reçu (% du nominal)": "Cumulative received (% of notional)",
    "Part (%)": "Share (%)",
    "± IC 95 % (pts)": "± 95% CI (pts)",
    "Obligation (% du nominal)": "Bond (% of notional)",
    "Note (% du nominal)": "Note (% of notional)",
    "Pair": "Par",
    "Pair ou +": "Par or +",
    "Perte": "Loss",
    "<br>Perte": "<br>Loss",
    "Pair à l’échéance": "Par at maturity",
    "Pair ou plus à l’échéance": "Par or above at maturity",
    "Perte à l’échéance": "Loss at maturity",
    "Probabilité (%)": "Probability (%)",
    "Issue (date de rappel en années, puis échéance)": "Outcome (autocall date in years, then maturity)",
    "Briques de la note, en % du nominal": "Note building blocks (% of notional)",
    "bleu : ajoute de la valeur, rouge : en retire": "blue: adds value, red: subtracts value",
    "À l’échéance": "At maturity",
    "Date non rappelable": "Non-call date",
    "rouge : rendement négatif": "red: negative return",
    "rappel à": "called at",
    "niveau": "level",
    "reçu": "received",
    "Observation à": "Observation at",
    "poids du coût": "cost weight",
    "intervalle": "interval",
    "itération": "iteration",
    "construit sous": "built under",
    ", rejoué sous": ", replayed under",
    "Rendement": "Return",
    "erreur type": "std error",
    "couvert, P&L près de": "hedged, P&L near",
    "non couvert, P&L près de": "unhedged, P&L near",
    "P&L près de": "P&L near",
    "Sous la barrière, le capital suit l’indice": "Below the barrier, principal tracks the index",
    "Remboursement du capital à maturité (hors coupons)": "Principal repayment at maturity (excluding coupons)",
    "Remboursement (% du nominal)": "Redemption (% of notional)",
    "Rendement annualisé (% par an)": "Annualized return (% p.a.)",
    "Rendement annualisé, centre de classe (% par an)": "Annualized return, bin center (% p.a.)",
    "Part des trajectoires (%)": "Share of paths (%)",
    "Part des trajectoires": "Share of paths",
    # --- 3D Surfaces (Structurer, Mesurer, Backtester) ---
    "Protéger plus bas réduit le coupon financé": "Lower barrier reduces the funded coupon",
    "Une barrière plus basse réduit le coupon": "A lower barrier reduces the coupon",
    "Plus de participation hausse la valeur": "Higher participation increases value",
    "Barrière KI (% du fixing)": "KI barrier (% of fixing)",
    "Seuil de rappel (% du fixing)": "Autocall trigger (% of fixing)",
    "Coupon équitable (%)": "Fair coupon (%)",
    "Barrière KI (%)": "KI barrier (%)",
    "Rappel (%)": "Autocall (%)",
    "Coupon (%)": "Coupon (%)",
    "Marge (%)": "Margin (%)",
    "Plafond (% du fixing)": "Cap (% of fixing)",
    "Valeur estimée (% du nominal)": "Estimated value (% of notional)",
    "Plafond (%)": "Cap (%)",
    "Valeur (%)": "Value (%)",
    "Term sheet actuel": "Current term sheet",
    "Actuel": "Current",
    "Aucun couple de la grille n’atteint la marge visée avec un coupon positif.": (
        "No grid pair reaches the target margin with a positive coupon."
    ),
    "Abaisser la barrière KI protège davantage le capital mais réduit la valeur du put vendu, donc le coupon finançable. Déplacer le seuil de rappel change la durée de vie espérée et le nombre de coupons payés.": (
        "Lowering the KI barrier provides more principal protection but reduces the short put value and thus "
        "the funded coupon. Moving the autocall trigger changes the expected life and number of coupons paid."
    ),
    "Plus la barrière KI est basse, moins le put vendu rapporte, ce qui abaisse le coupon équitable. Une marge émetteur plus élevée se paie directement par une baisse de coupon.": (
        "The lower the KI barrier, the less the short put earns, lowering the fair coupon. A higher issuer "
        "margin directly reduces the coupon."
    ),
    "La valeur estimée monte avec la participation et le plafond, mais se tasse dès que le plafond s’éloigne car la probabilité d’atteindre les hausses extrêmes diminue.": (
        "Estimated value rises with participation and cap, but flattens as the cap moves higher because the "
        "probability of reaching extreme rallies declines."
    ),
    "Le plancher tient, la hausse paie à maturité": "Floor holds; upside pays at maturity",
    "La falaise KI se raidit quand τ tend vers 0": "The KI cliff steepens as τ approaches 0",
    "Valeur en % du nominal, selon le spot et τ": "Value (% of notional) by spot and τ",
    "Spot (% de S₀)": "Spot (% of S₀)",
    "Temps restant τ (années)": "Remaining time τ (years)",
    "τ (années)": "τ (years)",
    "Valeur (% du nominal)": "Value (% of notional)",
    "V (% du nominal)": "V (% of notional)",
    "Erreur type (pt)": "Std error (pt)",
    "Erreur type": "Std error",
    "Skew marqué, qui s’aplatit avec l’échéance": "Steep skew that flattens with maturity",
    "Vol implicite du marché synthétique, strike × échéance": "Synthetic market implied vol, strike × maturity",
    "Strike (% du spot)": "Strike (% of spot)",
    "Strike (% spot)": "Strike (% spot)",
    "K (% spot)": "K (% spot)",
    "Échéance (années)": "Maturity (years)",
    "Échéance (mois / ans)": "Maturity (months / yrs)",
    "T (années)": "T (years)",
    "T (ans)": "T (yrs)",
    "Vol implicite (%)": "Implied vol (%)",
    "Cotations du marché synthétique : 9 strikes de 60 à 140 % du spot, 20 échéances de 0,25 à 5 ans.": (
        "Synthetic market quotes: 9 strikes from 60% to 140% of spot, 20 maturities from 0.25 to 5 years."
    ),
    "Les strikes bas portent plus de vol, surtout aux courtes échéances (le skew). Heston, calibré sur toute la surface, en reproduit la forme.": (
        "Low strikes carry higher vol, especially at short maturities (the skew). Heston, calibrated to the "
        "full surface, reproduces this shape."
    ),
    "Stress combiné, spot × vol": "Combined stress: spot × vol",
    "Grille de stress spot × vol…": "Spot × vol stress grid…",
    "Le book couvert ne perd sur aucun choc": "Hedged book loses on no shock",
    "Plat au centre, la couverture cède aux bords": "Flat at center; hedge breaks at the edges",
    "Le book perd déjà près de l’origine": "Book already loses near the origin",
    "Saut du spot (%)": "Spot jump (%)",
    "Choc de vol (pts)": "Vol shock (pts)",
    "P&L net (% du nominal)": "Net P&L (% of notional)",
    # --- Tab 2: Pricer ---
    "Prix de la note selon le modèle": "Note price by model",
    "Définissez d’abord une note valide dans l’onglet « Structurer ».": (
        'First define a valid note in the "Structure" tab.'
    ),
    "Recalculer sur le term sheet actuel": "Recompute on current term sheet",
    "Modèles": "Models",
    "Trajectoires": "Paths",
    "Nombre de trajectoires des prix affichés.": "Number of paths for displayed prices.",
    "Antithétiques": "Antithetic",
    "Sobol": "Sobol",
    "Variable de contrôle": "Control variate",
    "Standard": "Standard",
    "Les trois": "All three",
    "Chaque trajectoire est appariée à son miroir −Z.": "Each path is paired with its mirror -Z.",
    "Le sous-jacent actualisé à la date d’arrêt, d’espérance connue S0, corrige l’estimateur.": (
        "The discounted underlying at stopping time (known expectation S0) corrects the estimator."
    ),
    "Écart entre modèles": "Model spread",
    "Prix au taux sans risque : le coût de réplication du desk, sans le financement de l’émetteur (voir Structurer).": (
        "Risk-free price: the desk's replication cost, excluding issuer funding (see Structure)."
    ),
    "Convergence": "Convergence",
    "Courbes de convergence…": "Convergence curves…",
    "Prix ± IC à 95 % selon le nombre de trajectoires": "Price ± 95% CI vs. number of paths",
    "Nombre de trajectoires (échelle log)": "Number of paths (log scale)",
    "Prix (% du nominal)": "Price (% of notional)",
    "IC bas (% du nominal)": "CI low (% of notional)",
    "IC haut (% du nominal)": "CI high (% of notional)",
    "Attribution du risque de modèle": "Model-risk attribution",
    "Surface de risque de modèle 3D": "3D model-risk surface",
    "Lecture du risque de modèle": "Model-risk view",
    "Paire (B − A)": "Pair (B − A)",
    "Dispersion (max − min)": "Dispersion (max − min)",
    "Écart signé entre deux modèles (B − A) ou dispersion totale (max − min) sur tous les modèles actifs.": (
        "Signed price gap between two models (B − A) or total dispersion (max − min) across all active models."
    ),
    "Modèle B": "Model B",
    "Modèle évalué au numérateur de l’écart B − A.": "Model on the left of the B − A gap.",
    "Modèle A (référence)": "Model A (reference)",
    "Modèle de référence soustrait dans B − A.": "Reference model subtracted in B − A.",
    "Min modèles (%)": "Models min (%)",
    "Max modèles (%)": "Models max (%)",
    "Dispersion (%)": "Dispersion (%)",
    "Écart (%)": "Spread (%)",
    "τ (ans)": "τ (yrs)",
    "Dispersion<br>max − min<br>(% nominal)": "Dispersion<br>max − min<br>(% notional)",
    "Aujourd’hui (S₀, T)": "Today (S₀, T)",
    "Δ Prix ± IC 95 %": "Δ Price ± 95% CI",
    "Écart total (% du nominal)": "Total gap (% of notional)",
    "Δ Options (% du nominal)": "Δ Options (% of notional)",
    "Δ Coupons (% du nominal)": "Δ Coupons (% of notional)",
    "Méthode Monte-Carlo": "Monte-Carlo methodology",
    "Comparaison des techniques de réduction de variance : 2 à 4 s au premier calcul…": (
        "Comparing variance-reduction techniques: 2 to 4 s on first run…"
    ),
    "Comparaison des techniques de réduction de variance…": "Comparing variance-reduction techniques…",
    "**Réduction de variance, erreur type et temps par technique**": (
        "**Variance reduction, standard error, and runtime by technique**"
    ),
    "**Validation par formules fermées**": "**Closed-form validation**",
    "Contrôles par formules fermées…": "Closed-form validation checks…",
    "Modèle": "Model",
    "Technique": "Technique",
    "Variance ÷": "Variance ÷",
    "Moteur (ms)": "Engine (ms)",
    "Tirage (ms)": "Sampling (ms)",
    "Tirage Python (ms)": "Python sampling (ms)",
    "Gain moteur (×)": "Engine efficiency (×)",
    "Facteur de réduction de variance (×)": "Variance reduction factor (×)",
    "Facteur de variance (×)": "Variance factor (×)",
    "Standard = 1": "Standard = 1",
    "Temps de calcul par technique": "Computation time by technique",
    "Temps de calcul (ms)": "Runtime (ms)",
    "Modèle et technique": "Model & technique",
    "Moteur": "Engine",
    "Tirage Python": "Python sampling",
    "Contrôle": "Check",
    "Référence": "Reference",
    "Écart": "Diff",
    "Statut": "Status",
    "identité": "identity",
    "déterministe": "deterministic",
    "Zéro-coupon (contrôle d’actualisation)": "Zero-coupon (discounting check)",
    "Sous-jacent actualisé": "Discounted underlying",
    "✓ Conforme": "✓ Pass",
    "⚠ À surveiller": "⚠ Watch",
    "✗ Écart notable": "✗ Notable gap",
    "✗ Rejeté": "✗ Fail",
    "✓ Significatif": "✓ Significant",
    "⚠ Non significatif": "⚠ Not significant",
    # --- Tab 3: Mesurer ---
    "Modèle des Greeks": "Greeks model",
    "Largeur de lissage ε": "Smoothing width ε",
    "Largeur de la sigmoïde qui remplace l’indicatrice, en log-moneyness.": (
        "Width of the sigmoid replacing the indicator function, in log-moneyness."
    ),
    "AAD, différences finies sur normales communes ou EDP, selon le Greek.": (
        "AAD, common-random-numbers finite differences, or PDE, depending on the Greek."
    ),
    "Calculer les sensibilités": "Compute sensitivities",
    "Pricez d’abord la note dans l’onglet « Pricer ».": 'First price the note in the "Price" tab.',
    "Recalculez d’abord l’onglet « Pricer », puis revenez ici.": (
        'Recompute the "Price" tab first, then return here.'
    ),
    "Greeks de la note": "Note Greeks",
    "Profil des Greeks selon le spot": "Spot profile of Greeks",
    "Relief 3D animé des Greeks": "Animated 3D Greeks relief",
    "Mode d’analyse": "Analysis mode",
    "Un scénario": "Single scenario",
    "Comparer des scénarios": "Compare scenarios",
    "Explorez un scénario seul ou comparez plusieurs scénarios en parallèle sur le même Greek et la même échelle.": (
        "Explore a single scenario or compare multiple scenarios side by side on the same Greek and shared scale."
    ),
    "Scénarios à comparer (le 1er sert de référence A)": "Scenarios to compare (1st is baseline A)",
    "Sélectionnez de 2 à 4 scénarios. Le premier sert de référence A pour les écarts (B − A).": (
        "Select 2 to 4 scenarios. The first acts as baseline A for (B − A) differences."
    ),
    "Vue comparative": "Comparison view",
    "Reliefs 3D": "3D reliefs",
    "Cartes 2D": "2D contours",
    "Écart (B − A)": "Difference (B − A)",
    "Coupes 2D": "2D slices",
    "Reliefs 3D ou cartes 2D sur la même échelle, surface d’écart (B − A), ou coupes 2D superposées selon le spot.": (
        "3D reliefs or 2D contours on a shared scale, difference surface (B − A), or superposed 2D spot slices."
    ),
    "Sélectionnez au moins deux scénarios pour afficher la comparaison.": (
        "Select at least two scenarios to display the comparison."
    ),
    "Choc de volatilité Δσ de la coupe": "Vol shock Δσ of the slice",
    "Choisissez le régime de volatilité de la coupe superposée.": (
        "Choose the volatility regime for the superposed spot slice."
    ),
    "0 pt (vol marché)": "0 pt (market vol)",
    "Écart maximal (B − A)": "Peak difference (B − A)",
    "Écart moyen absolu": "Mean absolute diff",
    "Écart à la monnaie (Δσ = 0)": "ATM difference (Δσ = 0)",
    "S ≤ KI<br>Exclu": "S ≤ KI<br>Excluded",
    "Exclu": "Excluded",
    "S ≤ KI<br>Zone exclue": "S ≤ KI<br>Excluded zone",
    "S ≤ KI<br>Non comparable": "S ≤ KI<br>Not comparable",
    "Zone exclue": "Excluded zone",
    "Non comparable": "Not comparable",
    "Scénarios": "Scenarios",
    "<b>Scénarios</b>": "<b>Scenarios</b>",
    "Aucun point commun entre ces deux scénarios.": "No common grid points between these two scenarios.",
    "Delta — Sensibilité directionnelle au spot": "Delta — Directional spot sensitivity",
    "Gamma — Convexité et risque de pin": "Gamma — Convexity and pin risk",
    "Vega — Sensibilité au régime de volatilité": "Vega — Volatility regime sensitivity",
    "Valeur — Prix mark-to-market de la note": "Value — Mark-to-market note price",
    "% nominal / pt²": "% notional / pt²",
    "Axe Spot (S)": "Spot axis (S)",
    "Axe Volatilité (Δσ)": "Volatility axis (Δσ)",
    "Dynamique (temps t)": "Time dynamics (t)",
    "Sur ce scénario :": "On this scenario:",
    "Comparaison :": "Comparison:",
    "Variation de la valeur de la note pour un mouvement de +1 % du spot initial. C’est le ratio d’actions à détenir pour neutraliser le risque directionnel.": (
        "Change in note value for a +1% move in initial spot. This is the equity hedge ratio needed to neutralize directional risk."
    ),
    "Situe les zones de forte exposition actions (falaise KI, seuils de coupon) et les zones plates où la note est rappelée ou plafonnée.": (
        "Highlights high equity-exposure zones (KI cliff, coupon thresholds) and flat zones where the note is called or capped."
    ),
    "La pente selon Δσ révèle le vanna (∂Δ / ∂σ) : une volatilité plus haute étale et adoucit les transitions autour des barrières.": (
        "The slope along Δσ reveals vanna (∂Δ / ∂σ): higher volatility spreads out and softens barrier transitions."
    ),
    "L’animation dans le temps montre le charm (∂Δ / ∂t) : à l’approche des dates clés et de l’échéance, le delta se concentre en mur étroit.": (
        "Time playback reveals charm (∂Δ / ∂t): approaching key dates and maturity, delta sharpens into a narrow wall."
    ),
    "En signe du desk (position courte sur la note), un delta bleu (négatif) indique qu’une hausse du spot fait perdre de la valeur au desk, qu’il couvre en achetant le sous-jacent.": (
        "In desk sign (short the note), blue (negative) delta means a spot rally hurts the desk, which hedges by buying the underlying."
    ),
    "En signe de l’investisseur (position longue), un delta rouge (positif) mesure le gain en % du nominal pour une hausse de 1 % du spot initial.": (
        "In investor sign (long the note), red (positive) delta measures the gain in % of notional for a +1% initial spot move."
    ),
    "Vitesse à laquelle le delta change lorsque le spot bouge. Un gamma élevé impose de réajuster fréquemment la couverture en actions.": (
        "Rate of change of delta as spot moves. High gamma forces frequent rebalancing of the equity delta hedge."
    ),
    "Repère les crêtes positives (rouge) et les fossés négatifs (bleu) autour des barrières, où le delta bascule brutalement.": (
        "Pinpoints positive ridges (red) and negative troughs (blue) around barriers where delta flips abruptly."
    ),
    "La variation selon Δσ illustre le zomma (∂Γ / ∂σ) : une baisse de volatilité aiguise les pics de gamma, une hausse les aplatit.": (
        "Variation along Δσ shows zomma (∂Γ / ∂σ): lower volatility sharpens gamma spikes while higher volatility flattens them."
    ),
    "La lecture temporelle révèle le color (∂Γ / ∂t) : le gamma explose juste avant les observations et l’échéance (pin risk).": (
        "Time playback reveals color (∂Γ / ∂t): gamma spikes sharply just before observations and maturity (pin risk)."
    ),
    "En signe du desk, une zone bleue (gamma négatif) signale un coût de rebalancement lors de grands mouvements. Une zone rouge (gamma positif) protège le desk contre les sauts du spot.": (
        "In desk sign, blue (negative gamma) signals rebalancing bleed on large moves; red (positive gamma) cushions spot jumps."
    ),
    "En signe de l’investisseur, un gamma rouge (positif) est une convexité favorable, tandis qu’un gamma bleu (négatif) traduit une concavité défavorable près d’une barrière ou d’un plafond.": (
        "In investor sign, red (positive gamma) is favorable convexity, whereas blue (negative gamma) marks concavity near a barrier or cap."
    ),
    "Impact sur la valeur de la note d’un choc parallèle de +1 point de volatilité implicite sur toute la surface.": (
        "Impact on note value of a +1 vol point parallel shift across the implied volatility surface."
    ),
    "Met en évidence les inversions de signe du vega (ex. « peak vega » sur autocall) où une couverture statique change d’efficacité.": (
        'Exposes vega sign flips (e.g. autocall "peak vega") where a static hedge changes sign and effectiveness.'
    ),
    "La pente selon Δσ montre le volga / vomma (∂ν / ∂σ) : le niveau de volatilité déplace le point d’inflexion et déforme l’exposition.": (
        "The slope along Δσ shows volga / vomma (∂ν / ∂σ): volatility level shifts the inflection point and reshapes exposure."
    ),
    "L’animation révèle le veta (∂ν / ∂t) : la valeur temps s’érode avec le temps restant et le vega s’éteint près de l’échéance.": (
        "Time playback reveals veta (∂ν / ∂t): time value decays with remaining maturity and vega vanishes near expiry."
    ),
    "En signe du desk, une zone rouge (vega positif, long vega) gagne si la volatilité implicite monte. Une zone bleue (court vega) perd en cas de choc de volatilité haussier.": (
        "In desk sign, red (positive / long vega) gains when implied volatility rises; blue (short vega) loses on a vol spike."
    ),
    "En signe de l’investisseur, un vega bleu (négatif) signifie que la note perd de la valeur quand la volatilité monte (options vendues), et inversement en zone rouge.": (
        "In investor sign, blue (negative vega) means the note loses value when volatility rises (short options), and the opposite in red."
    ),
    "Valeur actualisée de la note en pourcentage du nominal (toujours positive, indépendante du point de vue desk ou investisseur).": (
        "Discounted value of the note in percent of notional (always positive, independent of desk or investor viewpoint)."
    ),
    "La pente locale selon le spot donne le delta, et la courbure donne directement le gamma (creux concave ou bosse convexe).": (
        "The local slope along spot is delta, and curvature directly gives gamma (concave dip or convex bulge)."
    ),
    "La pente selon Δσ matérialise le vega : une surface qui descend quand Δσ augmente traduit un produit vendeur de volatilité.": (
        "The slope along Δσ is vega: a surface dropping as Δσ rises indicates a short-volatility payoff."
    ),
    "En avançant le temps (thêta, ∂V / ∂t), la surface se raidit et converge exactement vers le profil de remboursement à l’échéance.": (
        "Advancing time (theta, ∂V / ∂t) steepens the surface until it converges to the terminal redemption payoff."
    ),
    "La palette prune mesure un niveau positif en % du nominal, jamais un signe de P&L. Utilisez Delta, Gamma ou Vega pour lire le signe du book.": (
        "The plum ramp measures a positive level in % of notional, never P&L sign. Switch to Delta, Gamma, or Vega for book sign."
    ),
    "Vue du profil spot": "Spot profile view",
    "Profil 2D (t = 0)": "2D profile (t = 0)",
    "Relief 3D animé": "Animated 3D surface",
    "Profil 2D rapide à t = 0 ou relief 3D (spot × choc de vol) animé dans le temps, scénario par scénario.": (
        "Fast 2D profile at t = 0 or time-animated 3D surface (spot × vol shock), one scenario at a time."
    ),
    "Scénario d’état de la note": "Note state scenario",
    "État acquis en cours de vie, non anticipatif. Seul le scénario choisi est calculé.": (
        "Non-anticipative mid-life state. Only the selected scenario is computed."
    ),
    "Sensibilité affichée": "Displayed sensitivity",
    "Toutes les sensibilités partagent le même tenseur mis en cache.": (
        "All sensitivities share the same cached tensor."
    ),
    "Note active (avec plafond)": "Active note (capped)",
    "Avec plafond": "Capped",
    "Comparatif sans plafond (Call nu)": "Uncapped comparison (naked Call)",
    "Sans plafond": "Uncapped",
    "Note active (sans plafond)": "Active note (uncapped)",
    "Barrière européenne (à l’échéance)": "European barrier (at maturity)",
    "Barrière européenne": "European barrier",
    "Barrière KI intacte": "KI barrier intact",
    "KI intacte": "KI intact",
    "Barrière KI déjà touchée": "KI barrier already hit",
    "KI touchée": "KI hit",
    "KI intacte + mém.": "KI intact + mem.",
    "KI touchée + mém.": "KI hit + mem.",
    "Choc de vol Δσ (pts)": "Vol shock Δσ (pts)",
    "Instant t (ans)": "Time t (years)",
    "Temps restant τ (ans)": "Remaining time τ (years)",
    "Instant t : ": "Time t: ",
    "Vol marché": "Market vol",
    "Surface vide sur ce scénario.": "Empty surface for this scenario.",
    "Delta<br>% nominal<br>/ pt spot": "Delta<br>% notional<br>/ spot pt",
    "Gamma<br>% nominal<br>/ pt²": "Gamma<br>% notional<br>/ pt²",
    "Vega<br>% nominal<br>/ pt vol": "Vega<br>% notional<br>/ vol pt",
    "Valeur<br>(% nominal)": "Value<br>(% notional)",
    "Delta (%/pt)": "Delta (%/pt)",
    "Gamma (%/pt²)": "Gamma (%/pt²)",
    "Vega (%/pt)": "Vega (%/pt)",
    "Spot (% S₀)": "Spot (% S₀)",
    "Spot (% du spot initial)": "Spot (% of initial spot)",
    "Spot (% spot)": "Spot (% spot)",
    "Delta (% / pt)": "Delta (% / pt)",
    "Gamma (% / pt²)": "Gamma (% / pt²)",
    "Vega (% / pt)": "Vega (% / pt)",
    "Vega (% / pt vol)": "Vega (% / vol pt)",
    "Sensibilités": "Sensitivities",
    "<b>Sensibilités</b><br><sup>Cliquer pour filtrer</sup>": "<b>Sensitivities</b><br><sup>Click to filter</sup>",
    "Méthodes": "Methods",
    "<b>Méthodes</b><br><sup>Cliquer pour filtrer</sup>": "<b>Methods</b><br><sup>Click to filter</sup>",
    "<b>Choc</b><br><sup>Cliquer pour filtrer</sup>": "<b>Shock</b><br><sup>Click to filter</sup>",
    "Vega par strike : avant vs après choc": "Vega by strike: before vs. after shock",
    "Vega par strike : avant et après choc": "Vega by strike: before and after shock",
    "Méthodes numériques": "Numerical methods",
    "Surface de volatilité implicite du marché": "Market implied volatility surface",
    "⚙️ Paramètres d’affichage des buckets": "⚙️ Bucket display settings",
    "⚙️ Paramètres d’affichage de la digitale": "⚙️ Digital display settings",
    "Profil vide.": "Empty profile.",
    "Vega par bucket": "Bucketed vega",
    "Valeur": "Value",
    "Lecture": "Reading",
    "Méthode": "Method",
    "Unité": "Unit",
    "Thêta": "Theta",
    "% nominal / pt de spot": "% notional / spot pt",
    "% nominal / pt de spot²": "% notional / spot pt²",
    "% nominal / pt de vol": "% notional / vol pt",
    "% nominal / pt de taux": "% notional / rate pt",
    "% nominal / an": "% notional / yr",
    "DF du delta AAD": "FD of AAD delta",
    "EDP de pricing": "Pricing PDE",
    "AAD + DF + implicite": "AAD + FD + implicit diff",
    "DF + implicite": "FD + implicit diff",
    "DF sur le noyau": "Kernel FD",
    "DF + jacobien": "FD + Jacobian",
    "DF (θ) + jacobien": "FD (θ) + Jacobian",
    "DF, choc parallèle": "FD, parallel shock",
    "Vega<br>% nominal<br>/ pt de vol": "Vega<br>% notional<br>/ vol pt",
    "Vega (% nominal / pt)": "Vega (% notional / pt)",
    "Vega (% nominal / pt de vol)": "Vega (% notional / vol pt)",
    "Échéance de la note": "Note maturity",
    "Intervalle (années)": "Interval (years)",
    "Vega en vol forward par intervalle, ± 1 erreur type": "Forward-vol vega by interval, ± 1 std error",
    "Maturité (années), une barre par intervalle": "Maturity (years), one bar per interval",
    "Vega parallèle": "Parallel vega",
    "Buckets": "Buckets",
    "Tous les buckets valent zéro : la note ne dépend d’aucune cotation.": (
        "All buckets are zero: the note does not depend on any volatility quote."
    ),
    "Tous les intervalles valent zéro : la note ne dépend d’aucune vol forward.": (
        "All intervals are zero: the note does not depend on any forward vol."
    ),
    "Le choc ne déplace le vega d’aucun strike.": "The shock does not move vega at any strike.",
    "Avant le choc": "Before shock",
    "Après le choc": "After shock",
    "Greeks de la note choquée…": "Greeks of the shocked note…",
    "Pas de question sur ce term sheet : aucun choc valide.": (
        "No shock comparison available for this term sheet: no valid shock."
    ),
    "Le vega par strike avant et après le choc s’affiche après la réponse.": (
        "Vega by strike before and after the shock is shown below."
    ),
    "Lancer le banc": "Run benchmark",
    "Chronométrage AAD contre différences finies…": "Timing AAD vs. finite differences…",
    "AAD lissé": "Smoothed AAD",
    "différences finies": "finite differences",
    "naïf": "naive",
    "AAD (ms)": "AAD (ms)",
    "Diff. finies (ms)": "Finite diff. (ms)",
    "Diff. finies / AAD (×)": "Finite diff. / AAD (×)",
    "Écart max (% nominal / vol)": "Max diff (% notional / vol)",
    "Temps du vega par bucket, à chaud, mêmes normales": "Warm bucketed-vega runtime, common normals",
    "Nombre de buckets de vol": "Number of vol buckets",
    "Temps (ms)": "Runtime (ms)",
    "Scène de la digitale…": "Digital option scene…",
    "Écart à l’analytique": "Gap vs. analytic",
    "Écart au delta analytique par méthode": "Deviation from analytic delta by method",
    "Écart au delta analytique, barres ± 2 erreurs types": "Deviation from analytic delta, ± 2 std error bars",
    "Écart au delta analytique (× 10⁻⁴)": "Deviation from analytic delta (× 10⁻⁴)",
    "delta analytique": "analytic delta",
    "Aucun point lissé dans la scène.": "No smoothed point in the scene.",
    # --- Tab 4: Couvrir & Leg Builder ---
    "Mode de couverture": "Hedge mode",
    "Construction manuelle": "Manual build",
    "Appariement des buckets": "Bucket matching",
    "Variance minimale": "Minimum variance",
    "Ajouter vos options une à une": "Add your options one by one",
    "Optimiser les buckets de vega": "Optimize vega buckets",
    "Régresser le P&L sur trajectoires": "Regress P&L across paths",
    "Réglages de l’optimiseur": "Optimizer settings",
    "Jambes de la couverture": "Hedge legs",
    "Sous-jacent et delta": "Underlying & delta",
    "+ Call": "+ Call",
    "+ Put": "+ Put",
    "Ajoute un call à la monnaie à l’échéance maximale cotée.": (
        "Adds an at-the-money call at the longest listed maturity."
    ),
    "Ajoute un put à la monnaie à l’échéance maximale cotée.": (
        "Adds an at-the-money put at the longest listed maturity."
    ),
    "+ Ajouter la stratégie": "+ Add strategy",
    "Charge les options de l’appariement des buckets, aux réglages de l’optimiseur, pour les modifier ensuite.": (
        "Loads the bucket-matching optimizer's options (at the optimizer settings) as a starting point to edit."
    ),
    "Vider": "Clear",
    "Retire toutes les options du panier.": "Removes all options from the basket.",
    "Optimiser automatiquement": "Optimize automatically",
    "Couvrir à la main": "Hedge manually",
    "Profil 2D": "2D profile",
    "Vue de la couverture": "Hedge view",
    "Relief 3D animé par défaut, carte K × T ou profil 2D par strike.": (
        "Animated 3D relief by default, K × T map, or 2D strike profile."
    ),
    "Construction pas à pas de la couverture": "Step-by-step hedge construction",
    "Profil spot, delta et risque de gamma": "Spot profile, delta & gamma risk",
    "Fondements théoriques de la couverture": "Theoretical foundations of hedging",
    "Optimisation de la couverture par buckets": "Bucket-matching hedge optimization",
    "Note seule (aucune option)": "Note alone (no option)",
    "Position ajoutée": "Added position",
    "Résiduel": "Residual",
    "Note seule": "Note alone",
    "Book cumulé": "Cumulative book",
    "Trajectoire complète": "Full trajectory",
    "Évolution du résiduel": "Residual evolution",
    "Étape courante": "Current step",
    "Positions ajoutées": "Added positions",
    "Résiduel (% de la note)": "Residual (% of note)",
    "Résiduel (% note)": "Residual (% of note)",
    "Réduction cumulée": "Cumulative reduction",
    "Variation résiduel (pts)": "Residual change (pts)",
    "Coût cumulé (%)": "Cumulative cost (%)",
    "Profil de vega (note, ajout, résiduel)": "Vega profile (note, added leg, residual)",
    "Résiduel total par position ajoutée": "Total residual by added position",
    "Exposition": "Exposure",
    "vega parallèle": "parallel vega",
    "du vega initial": "of initial vega",
    "étape": "step",
    "variation": "change",
    "pts · coût": "pts · cost",
    "Ajoutez une option à gauche pour suivre la baisse du résiduel": (
        "Add an option on the left to track residual reduction"
    ),
    "Ajoutez une option à gauche<br>pour suivre la baisse du résiduel": (
        "Add an option on the left<br>to track residual reduction"
    ),
    "Frontière optimiseur": "Optimizer frontier",
    "Trajectoire du book": "Book trajectory",
    "Book actuel": "Current book",
    "Zone du défi": "Challenge zone",
    "Frontière coût–résiduel et votre book": "Cost–residual frontier & your book",
    "Position du book face à la frontière": "Book position vs. frontier",
    "Frontière de l’optimiseur et étapes d’ajout du book": (
        "Optimizer frontier and stepwise book trajectory"
    ),
    "Aucune option dans le book : le résiduel reste à 100 % du vega de la note. Ajoutez une position à gauche pour suivre son effet.": (
        "No options in the book: residual stays at 100% of note vega. Add a leg on the left to observe its effect."
    ),
    # --- Tab 4: Pedagogical guides ---
    "Comprendre la couverture d’une note structurée": "Understanding structured-note hedging",
    "Position du desk": "Desk position",
    "Couverture en deux étages": "Two-stage hedge",
    "Limite de la couverture statique": "Limit of static hedging",
    "Sur un billet à capital protégé, l’investisseur détient une exposition haussière plafonnée. Le desk est donc vendeur de cette optionnalité et achète des vanilles pour reproduire la hausse encadrée.": (
        "On a capital-protected note, the investor holds capped upside optionality. The desk is short that optionality and buys vanillas to replicate the capped upside."
    ),
    "Sur un reverse convertible, l’investisseur vend un put à barrière qui finance le coupon. Le desk détient la position miroir (acheteur du put barrière) et vend des vanilles liquides pour en neutraliser le risque de volatilité.": (
        "On a reverse convertible, the investor sells a barrier put to finance the coupon. The desk holds the mirror position (long the barrier put) and sells liquid vanillas to neutralize volatility risk."
    ),
    "Sur un Phénix autocallable, l’investisseur vend un put à barrière et reçoit des coupons conditionnels jusqu’au rappel. Le desk porte le miroir exact de ces flux et réplique ses sensibilités avec des vanilles liquides.": (
        "On an autocallable Phoenix, the investor sells a barrier put and receives conditional coupons until autocall. The desk carries the exact mirror of those cash flows and replicates its sensitivities using liquid vanillas."
    ),
    "Les options vanilles couvrent d’abord le risque non linéaire (vega par bucket et une partie de la courbure gamma). Le sous-jacent ajuste ensuite le delta résiduel en S₀, sans modifier le vega ni le gamma du book.": (
        "Vanilla options first hedge non-linear risk (bucketed vega and part of gamma curvature). The underlying then neutralizes residual delta at S₀ without changing the book's vega or gamma."
    ),
    "Ce portefeuille est calibré aujourd’hui (t = 0). Il absorbe bien les petits chocs locaux, mais une couverture figée ne suit ni un rappel anticipé ni un saut brutal près d’une barrière, ce que vérifie l’onglet Backtester.": (
        "This portfolio is calibrated today (t = 0). It absorbs small local shocks well, but a frozen hedge cannot follow an early autocall or a sharp jump near a barrier, as verified in the Backtest tab."
    ),
    "Guide de lecture · Couverture pas à pas du vega": "Reading guide · Step-by-step vega hedge",
    "Pourquoi couvrir par buckets": "Why hedge by buckets",
    "Lire l’ajout position par position": "Reading each added position",
    "Interpréter la courbe du résiduel": "Interpreting the residual curve",
    "Sous GBM, la volatilité est plate en strike mais varie par intervalle d’échéance (volatilité forward). Chaque paire de barres correspond à un intervalle temporel jusqu’à la maturité de la note.": (
        "Under GBM, volatility is flat across strikes but varies by maturity interval (forward volatility). Each pair of bars corresponds to one time bucket up to the note's maturity."
    ),
    "Sous NGARCH-Q, la sensibilité de volatilité est mesurée par un seul vega parallèle global. Chaque position ajoutée déplace directement ce vega unique vers zéro.": (
        "Under NGARCH-Q, volatility sensitivity is measured by a single parallel vega. Each added leg moves that single vega directly toward zero."
    ),
    "En construction manuelle, les étapes 1, 2, 3… suivent exactement l’ordre dans lequel vous ajoutez vos positions à gauche. Si une option est prise dans le mauvais sens, la courbe du résiduel monte immédiatement au-dessus de l’étape précédente.": (
        "In manual mode, steps 1, 2, 3… follow the exact order in which you add legs on the left. If an option is traded on the wrong side, the residual curve jumps above the previous step immediately."
    ),
    "En mode optimiseur, les options du book final sont rejouées par impact marginal décroissant. Les deux ou trois premières positions retirent l’essentiel du vega, puis chaque option supplémentaire n’apporte qu’un gain de plus en plus faible.": (
        "In optimizer mode, the final book's legs are replayed in decreasing marginal-impact order. The first two or three positions remove most of the vega, after which extra legs bring diminishing returns."
    ),
    "À gauche, une barre sarcelle montre l’empreinte vega de la position qui vient d’entrer, tandis que les barres violettes mesurent le résiduel restant. À droite, la courbe part de 100 % (note seule) et tend vers 0 % quand la couverture épouse la note.": (
        "On the left, a teal bar shows the vega footprint of the newly added leg while violet bars measure remaining residual vega. On the right, the curve starts at 100% (note alone) and approaches 0% as the hedge matches the note."
    ),
    "À gauche, une barre sarcelle montre l’empreinte vega réelle du desk sur la position ajoutée (même signe que la carte à gauche), tandis que les barres violettes mesurent le résiduel restant. À droite, la courbe part de 100 % (note seule) et tend vers 0 % quand la couverture neutralise la note.": (
        "On the left, a teal bar shows the desk's actual vega footprint on the added leg (same sign as the card "
        "on the left), while purple bars show the remaining residual. On the right, the curve starts at 100% "
        "(unhedged note) and approaches 0% as the hedge neutralizes the note."
    ),
    "Point clé pour le desk : un vega global nul ne suffit pas. Deux options de strikes ou d’échéances différents peuvent annuler le vega total tout en laissant une exposition massive au skew ou à la pente de la courbe de volatilité.": (
        "Desk takeaway: zero aggregate vega is not enough. Two options at different strikes or maturities can cancel total vega while leaving massive exposure to volatility skew or term-structure tilt."
    ),
    "Guide de lecture · Profil spot, delta et risque de gamma": "Reading guide · Spot profile, delta & gamma risk",
    "Neutralité locale contre couverture globale": "Local neutrality vs. global hedge",
    "Lire le risque de gamma": "Reading gamma risk",
    "Comment utiliser ce graphique": "How to use this chart",
    "Sur un billet à capital protégé, la courbure change autour du strike de départ et du plafond de participation. Des calls placés près de ces deux niveaux reproduisent l’inflexion de la note.": (
        "On a capital-protected note, curvature bends near the initial strike and the participation cap. Calls placed near those two levels replicate the note's inflection."
    ),
    "À l’approche de la barrière KI, la valeur de la note chute plus vite et le delta se raidit. Placer un put près de ce niveau courbe la couverture pour limiter l’écart de convexité à la baisse.": (
        "Near the KI barrier, note value drops faster and delta steepens. Placing a put near that level bends the hedge to limit downside convexity mismatch."
    ),
    "Sur un Phénix, deux zones créent une forte convexité : la barrière KI à la baisse (risque en capital) et le seuil de rappel à la hausse (extinction anticipée de la note). Les losanges noirs situent les strikes choisis face à ces deux seuils.": (
        "On a Phoenix, two zones generate strong convexity: the downside KI barrier (capital risk) and the upside autocall trigger (early redemption). Black diamonds locate the chosen strikes against both thresholds."
    ),
    "Avec la neutralisation du delta active, les deux courbes de valeur sont tangentes en S₀ (100 %) et les deux courbes de delta s’y croisent. L’écart qui s’ouvre dès que le spot s’éloigne vient uniquement du gamma et des ordres supérieurs.": (
        "With delta neutralization active, both value curves are tangent at S₀ (100%) and both delta curves intersect there. Any gap opening as spot moves away comes purely from gamma and higher-order risks."
    ),
    "Avec la neutralisation du delta active, le sous-jacent neutralise le delta à paramètres figés en S₀ (100 %). Les deux courbes de valeur sont tangentes en S₀ et les deux courbes de delta s’y rejoignent à l’écart Monte-Carlo près. L’écart qui s’ouvre lorsque le spot s’éloigne vient du gamma et des ordres supérieurs.": (
        "With delta neutralization enabled, the underlying neutralizes fixed-parameter delta at S₀ (100%). "
        "Both value curves are tangent at S₀ and both delta curves meet there within Monte-Carlo error. "
        "The gap opening as spot moves away comes from gamma and higher-order terms."
    ),
    "La neutralisation automatique du delta est désactivée. Un écart de pente dès S₀ (100 %) signale une exposition directionnelle immédiate, avant même que le risque de gamma n’intervienne.": (
        "Automatic delta neutralization is off. A slope mismatch right at S₀ (100%) signals immediate directional exposure even before gamma risk kicks in."
    ),
    "La zone ombrée en haut mesure le résultat instantané non couvert si le sous-jacent saute brusquement. En bas, l’écart entre les deux courbes de delta indique la quantité de sous-jacent qu’il faudra acheter ou vendre pour rebalancer le book.": (
        "The shaded area on top measures instantaneous unhedged P&L if spot jumps sharply. Below, the gap between the two delta curves shows how much underlying must be bought or sold to rebalance the book."
    ),
    "Point clé pour le desk : le sous-jacent a une courbe de valeur parfaitement droite (gamma nul). Seules les options apportent la courbure nécessaire pour suivre une note structurée au-delà d’un voisinage étroit de S₀.": (
        "Desk takeaway: the underlying has a straight value line (zero gamma). Only options supply the curvature needed to track a structured note beyond a narrow neighborhood of S₀."
    ),
    "Guide de lecture · Arbitrage coût de mise en place contre résiduel": (
        "Reading guide · Set-up cost vs. residual trade-off"
    ),
    "Origine du coût de mise en place": "Source of set-up cost",
    "Votre parcours dans le plan coût–résidu": "Your path in the cost–residual plane",
    "Pourquoi la variance minimale s’écarte de la frontière": (
        "Why minimum variance departs from the frontier"
    ),
    "Rôle du poids du coût": "Role of cost weight",
    "Lire l’efficience comme en gestion de portefeuille": (
        "Reading efficiency like portfolio theory"
    ),
    "Acheter ou vendre une option liquide coûte sa demi-fourchette bid-ask, pondérée par la quantité absolue |q|. Les options très hors de la monnaie ou à longue échéance affichent des fourchettes plus larges, qui rognent directement la marge d’émission.": (
        "Buying or selling a liquid option costs its bid-ask half-spread weighted by |q|. Deep out-of-the-money or long-dated options carry wider spreads that directly erode issuance margin."
    ),
    "Acheter ou vendre une option liquide coûte sa demi-fourchette bid-ask, pondérée par la quantité absolue |q|. Les options très hors de la monnaie ou à longue échéance affichent des fourchettes plus larges, qui rognent la marge d’émission.": (
        "Buying or selling a liquid option costs its bid-ask half-spread weighted by |q|. Deep out-of-the-money or long-dated options carry wider spreads that directly erode issuance margin."
    ),
    # --- Tab 4: 4-Greek balance & spot profile + Book architecture & shield survival ---
    "Bilan des Grecs et profil de couverture selon le spot": "Greek balance & spot hedge profile",
    "Profil spot affiché": "Displayed spot profile",
    "Métrique tracée en bas selon le spot (Gamma, Delta, Vega ou Valeur rebasée). Le bilan des 4 Grecs en S₀ reste affiché en haut.": (
        "Metric plotted along spot below (Gamma, Delta, Vega, or Rebased value). The 4-Greek S₀ balance remains on top."
    ),
    "Bilan des 4 Grecs et profil gamma": "4-Greek balance & gamma profile",
    "Bilan des 4 Grecs et profil delta": "4-Greek balance & delta profile",
    "Bilan des 4 Grecs et profil vega": "4-Greek balance & vega profile",
    "Bilan des 4 Grecs et profil valeur": "4-Greek balance & value profile",
    "Bilan des 4 Grecs en S₀ (% du nominal, signe du desk)": "4-Greek balance at S₀ (% of notional, desk sign)",
    "Bilan des 4 Grecs en S₀ (% du nominal, signe de l’investisseur)": "4-Greek balance at S₀ (% of notional, investor sign)",
    "Note détenue": "Held note",
    "Profil Gamma selon le spot (orientation réplication)": "Gamma profile vs. spot (replication sign)",
    "Profil Delta selon le spot (orientation réplication)": "Delta profile vs. spot (replication sign)",
    "Profil Vega selon le spot (orientation réplication)": "Vega profile vs. spot (replication sign)",
    "Profil Valeur selon le spot (orientation réplication)": "Value profile vs. spot (replication sign)",
    "Couverture": "Hedge",
    "Résiduel net": "Net residual",
    "Bilan S₀ (barres)": "S₀ balance (bars)",
    "Profil spot": "Spot profile",
    "Impact P&L (% nominal)": "P&L impact (% notional)",
    "Gamma (% nominal / pt²)": "Gamma (% notional / pt²)",
    "Delta (% nominal / pt)": "Delta (% notional / pt)",
    "Vega (% nominal / pt vol)": "Vega (% notional / vol pt)",
    "Gamma note (% / pt²)": "Note gamma (% / pt²)",
    "Gamma couverture (% / pt²)": "Hedge gamma (% / pt²)",
    "Vega note (% / pt)": "Note vega (% / pt)",
    "Vega couverture (% / pt)": "Hedge vega (% / pt)",
    "Part vega (%)": "Vega share (%)",
    "Delta (+5 % S)": "Delta (+5% S)",
    "Gamma (±10 % S)": "Gamma (±10% S)",
    "Vega (+5 pts σ)": "Vega (+5 pts σ)",
    "Theta (1 mois)": "Theta (1 month)",
    "Impact linéaire d’un saut spot de +5 % (Δ × 5)": "Linear impact of a +5% spot jump (Δ × 5)",
    "Terme de convexité sur ±10 % de spot (½ Γ × 10²)": "Convexity term over ±10% spot (½ Γ × 10²)",
    "Choc parallèle de volatilité de +5 pts (V × 5)": "Parallel volatility shock of +5 pts (V × 5)",
    "Portage temporel pur sur 1 mois (∂V/∂t × 1/12)": "Pure 1-month time carry (∂V/∂t × 1/12)",
    "· Couv.": "· Hedge",
    "En haut : impacts P&L étalons en S₀ (% du nominal, signe du desk, Note + Couverture = Résiduel net). En bas : profil spot en orientation réplication (losanges noirs aux strikes du book).": (
        "Top: standardized P&L shocks at S₀ (% of notional, desk sign, Note + Hedge = Net residual). Bottom: spot profile in replication orientation (black diamonds at book strikes)."
    ),
    "En haut : impacts P&L étalons en S₀ (% du nominal, signe de l’investisseur, Note + Couverture = Résiduel net). En bas : profil spot en orientation réplication (losanges noirs aux strikes du book).": (
        "Top: standardized P&L shocks at S₀ (% of notional, investor sign, Note + Hedge = Net residual). Bottom: spot profile in replication orientation (black diamonds at book strikes)."
    ),
    "Architecture du book et survie du bouclier": "Book architecture & shield survival",
    "⚙️ Paramètres d’affichage de l’architecture": "⚙️ Architecture display settings",
    "Vue de l’architecture": "Architecture view",
    "Architecture & survie": "Architecture & survival",
    "Frontière coût–résidu": "Cost–residual frontier",
    "Carte K × T et calendrier de survie par défaut, ou frontière coût–résidu de l’optimiseur.": (
        "K × T map and shield survival calendar by default, or the optimizer's cost–residual frontier."
    ),
    "Book vide : aucune option active": "Empty book: no active options",
    "Carte du book (K × T)": "Book map (K × T)",
    "Survie du bouclier dans le temps": "Shield survival over time",
    "Bouclier vega vivant": "Live vega shield",
    "Bouclier vega vivant (% initial)": "Live vega shield (% initial)",
    "Temps écoulé t (années)": "Elapsed time t (years)",
    "Aucune option (sous-jacent seul)": "No options (underlying only)",
    "Bouclier nul (0 option)": "Zero shield (0 options)",
    "1er rappel": "1st call",
    "% du bouclier": "% of shield",
    "% · coût": "% · cost",
    "an<br>part bouclier": "yr<br>shield share",
    "an<br>": "yr<br>",
    "an<br>0 option active": "yr<br>0 active options",
    "option(s) active(s)": "active option(s)",
    "Aucune option active dans le book : le bouclier vega reste à 0 % sur toute la vie de la note.": (
        "No active options in the book: the vega shield stays at 0% throughout the note's life."
    ),
    "À gauche : positionnement K × T des options actives (taille proportionnelle au poids en vega, fond discret du vega de la note sous modèles à smile 2D). À droite : part du bouclier vega encore vivante au fil du temps face aux dates clés de la note.": (
        "Left: K × T positioning of active options (diameter proportional to vega weight, subtle note vega backdrop under 2D smile models). Right: share of the vega shield still alive over time against key note dates."
    ),
    "Guide de lecture · Bilan des Grecs et profil spot": "Reading guide · Greek balance & spot profile",
    "Bilan des 4 Grecs en S₀": "4-Greek balance at S₀",
    "Zones de convexité et arbitrage Gamma–Theta": "Convexity zones & Gamma–Theta trade-off",
    "Lire le profil spot (Gamma)": "Reading the spot profile (Gamma)",
    "Lire le profil spot (Delta)": "Reading the spot profile (Delta)",
    "Lire le profil spot (Vega)": "Reading the spot profile (Vega)",
    "Lire le profil spot (Valeur)": "Reading the spot profile (Value)",
    "Sur un billet à capital protégé plafonné, la convexité change de signe entre le strike initial (gamma positif) et le plafond (gamma négatif). Les calls placés près de ces niveaux modèlent ce profil de gamma et son coût de theta.": (
        "On a capped capital-protected note, convexity flips sign between the initial strike (positive gamma) and the cap (negative gamma). Calls placed near those levels shape this gamma profile and its theta cost."
    ),
    "Sur un billet à capital protégé sans plafond, la courbure se concentre autour du strike de départ (100 %). Des calls acheteurs compensent le gamma et le vega en contrepartie d’un theta négatif sur les options.": (
        "On an uncapped capital-protected note, curvature concentrates around the starting strike (100%). Long calls offset gamma and vega in exchange for negative option theta."
    ),
    "À l’approche de la barrière KI, la falaise du put activant engendre un pic de gamma et un basculement de vega. Placer des puts près de ce seuil courbe la couverture face à un choc baissier.": (
        "Near the KI barrier, the knock-in put cliff creates a gamma spike and a vega flip. Placing puts near that threshold bends the hedge against a downside shock."
    ),
    "Sur un Phénix, deux zones concentrent la convexité : la barrière KI à la baisse (risque en capital) et le seuil de rappel à la hausse (extinction anticipée). Les losanges noirs situent vos strikes face à ces deux zones critiques.": (
        "On a Phoenix, two zones concentrate convexity: the downside KI barrier (capital risk) and the upside autocall trigger (early call). Black diamonds locate your strikes relative to both critical zones."
    ),
    "Les 4 barres du haut mettent Delta (+5 % S), Gamma (±10 % S), Vega (+5 pts σ) et Theta (1 mois) sur la même échelle en % du nominal (Note + Couverture = Net). En variance minimale, la régression vise le P&L global sans forcer un delta nul en S₀.": (
        "The 4 top bars put Delta (+5% S), Gamma (±10% S), Vega (+5 pts σ), and Theta (1 month) on the same % of notional scale (Note + Hedge = Net). In minimum variance, regression targets global P&L without forcing zero delta at S₀."
    ),
    "Les 4 barres du haut mettent Delta (+5 % S), Gamma (±10 % S), Vega (+5 pts σ) et Theta (1 mois) sur la même échelle en % du nominal (Note + Couverture = Net). Le sous-jacent annule la barre Delta en S₀, révélant le gamma résiduel et le portage mensuel (Theta).": (
        "The 4 top bars put Delta (+5% S), Gamma (±10% S), Vega (+5 pts σ), and Theta (1 month) on the same % of notional scale (Note + Hedge = Net). The underlying zeroes the Delta bar at S₀, exposing residual gamma and monthly carry (Theta)."
    ),
    "Les 4 barres du haut mettent Delta (+5 % S), Gamma (±10 % S), Vega (+5 pts σ) et Theta (1 mois) sur la même échelle en % du nominal (Note + Couverture = Net). Le sous-jacent annule la barre Delta en S₀ (à paramètres figés), révélant le gamma résiduel et le portage mensuel (Theta).": (
        "The 4 top bars put Delta (+5% S), Gamma (±10% S), Vega (+5 pts σ), and Theta (1 month) on the same % of notional scale (Note + Hedge = Net). The underlying zeroes the fixed-parameter Delta bar at S₀, exposing residual gamma and monthly carry (Theta)."
    ),
    # --- Theory boxes LaTeX formulas (U-05, translated via st.latex wrapper) ---
    (
        r"V_0^{\text{RC}} = \underbrace{N e^{-rT}}_{\text{zéro-coupon}}"
        r" + \underbrace{c N \sum_{j} \Delta t_j\, e^{-r t_j}}_{\text{coupons}}"
        r" - \underbrace{\frac{N}{S_0}\,\mathrm{Put}^{\mathrm{DI}}(K = S_0, B)}"
        r"_{\text{put vendu}}"
    ): (
        r"V_0^{\text{RC}} = \underbrace{N e^{-rT}}_{\text{zero-coupon}}"
        r" + \underbrace{c N \sum_{j} \Delta t_j\, e^{-r t_j}}_{\text{coupons}}"
        r" - \underbrace{\frac{N}{S_0}\,\mathrm{Put}^{\mathrm{DI}}(K = S_0, B)}"
        r"_{\text{short put}}"
    ),
    (
        r"\hat V_M = \frac{1}{M}\sum_{i=1}^{M} D\,\Pi\big(S^{(i)}\big),"
        r"\qquad \text{erreur type} = \frac{\hat\sigma}{\sqrt{M}}"
    ): (
        r"\hat V_M = \frac{1}{M}\sum_{i=1}^{M} D\,\Pi\big(S^{(i)}\big),"
        r"\qquad \text{std. error} = \frac{\hat\sigma}{\sqrt{M}}"
    ),
    (
        r"\nabla_\theta V = \Big(\frac{\partial V}{\partial \theta_1}, \dots,"
        r"\frac{\partial V}{\partial \theta_n}\Big),"
        r"\qquad \text{coût}(\nabla_\theta V) \approx 3 \text{ à } 4"
        r"\times \text{coût}(V)"
    ): (
        r"\nabla_\theta V = \Big(\frac{\partial V}{\partial \theta_1}, \dots,"
        r"\frac{\partial V}{\partial \theta_n}\Big),"
        r"\qquad \text{cost}(\nabla_\theta V) \approx 3 \text{ to } 4"
        r"\times \text{cost}(V)"
    ),
    (
        r"\min_{q}\,\frac{\|W(t - A^\top q)\|_2^2}{\|W t\|_2^2}"
        r" + \lambda \sum_j \tilde q_j^2"
        r" + w_{\text{coût}}\left(\frac{\sum_j h_j |q_j|}"
        r"{\Delta\sigma_{\text{réf}}\,\|t\|_1}\right)^2,"
        r"\qquad u = \Delta_{\text{note}} - \sum_j q_j \Delta_j"
    ): (
        r"\min_{q}\,\frac{\|W(t - A^\top q)\|_2^2}{\|W t\|_2^2}"
        r" + \lambda \sum_j \tilde q_j^2"
        r" + w_{\text{cost}}\left(\frac{\sum_j h_j |q_j|}"
        r"{\Delta\sigma_{\text{ref}}\,\|t\|_1}\right)^2,"
        r"\qquad u = \Delta_{\text{note}} - \sum_j q_j \Delta_j"
    ),
    (
        r"\text{P\&L}_{\text{vendeur}} \approx \frac{1}{2}\sum_{k}"
        r"\Gamma_{t_k} S_{t_k}^2 \big(\sigma^2 - \hat\sigma^2\big)\Delta t"
        r" - \sum_{k} \text{coûts}_k"
    ): (
        r"\text{P\&L}_{\text{seller}} \approx \frac{1}{2}\sum_{k}"
        r"\Gamma_{t_k} S_{t_k}^2 \big(\sigma^2 - \hat\sigma^2\big)\Delta t"
        r" - \sum_{k} \text{costs}_k"
    ),
    "Les 4 barres du haut mettent Delta (+5 % S), Gamma (±10 % S), Vega (+5 pts σ) et Theta (1 mois) sur la même échelle en % du nominal. La neutralisation automatique du delta est coupée, laissant une exposition directionnelle immédiate en S₀.": (
        "The 4 top bars put Delta (+5% S), Gamma (±10% S), Vega (+5 pts σ), and Theta (1 month) on the same % of notional scale. Automatic delta neutralization is off, leaving immediate directional exposure at S₀."
    ),
    "La courbe du bas trace le Gamma selon le spot. Un écart marqué près d’une barrière indique où le delta du book décrochera vite si le marché accélère.": (
        "The bottom curve plots Gamma against spot. A wide gap near a barrier shows where the book's delta will drift quickly if the market accelerates."
    ),
    "La courbe du bas trace le Delta selon le spot. L’écart entre Note vendue et Couverture construite indique la quantité de sous-jacent à traiter pour rebalancer le book.": (
        "The bottom curve plots Delta against spot. The gap between Sold note and Constructed hedge shows how much underlying must be traded to rebalance the book."
    ),
    "La courbe du bas trace le Vega selon le spot (effet vanna). Même si le vega est annulé en S₀, une baisse vers la barrière KI peut rouvrir une forte exposition à la volatilité.": (
        "The bottom curve plots Vega against spot (vanna effect). Even when vega is zeroed at S₀, a drop toward the KI barrier can reopen large volatility exposure."
    ),
    "La courbe du bas compare la variation de valeur V(S) − V(S₀). La zone ombrée mesure le P&L instantané non couvert si le spot saute sans variation de volatilité.": (
        "The bottom curve compares rebased value V(S) - V(S₀). The shaded gap measures instantaneous unhedged P&L if spot jumps with unchanged volatility."
    ),
    "Point clé pour le desk : neutraliser Delta et Vega en S₀ ne supprime ni le risque de convexité (Gamma) ni le portage temporel (Theta). Acheter de la convexité protège contre les grands mouvements mais se paie chaque mois en Theta.": (
        "Desk takeaway: neutralizing Delta and Vega at S₀ removes neither convexity risk (Gamma) nor monthly time carry (Theta). Buying convexity cushions large moves at the price of monthly Theta bleed."
    ),
    "Guide de lecture · Architecture du book et survie du bouclier": "Reading guide · Book architecture & shield survival",
    "Lire la carte K × T du book": "Reading the book's K × T map",
    "Survie du bouclier et décalage de maturité": "Shield survival & maturity mismatch",
    "Pont vers le Backtester 3D dynamique": "Bridge to the dynamic 3D Backtester",
    "Chaque bulle place une option par strike (% du spot) et par échéance : sarcelle pour un achat, orange pour une vente, cercle pour un call, losange pour un put, et diamètre proportionnel au poids en vega. Sous modèles à smile 2D, le fond discret signale où se concentre le vega de la note.": (
        "Each bubble locates an option by strike (% of spot) and maturity: teal for buy, orange for sell, circle for call, diamond for put, with diameter proportional to vega weight. Under 2D smile models, the subtle backdrop highlights where note vega concentrates."
    ),
    "L’escalier violet à droite part de 100 % en t = 0 et chute à chaque échéance de vos jambes manuelles. Choisir des échéances trop courtes laisse la note nue en fin de vie, alors que des options trop longues survivent à un rappel anticipé.": (
        "The violet staircase on the right starts at 100% at t = 0 and drops at each manual leg's expiry. Choosing maturities that are too short leaves the note naked late in life, while overly long options outlive an early call."
    ),
    "En variance minimale, la régression sélectionne les maturités qui expliquent le mieux le P&L simulé. L’escalier violet montre précisément quand ce bouclier s’éteint face aux observations et au premier rappel de la note.": (
        "In minimum variance, regression picks the maturities that best explain simulated P&L. The violet staircase shows exactly when that shield expires relative to observations and the note's first call."
    ),
    "L’optimiseur par buckets place souvent des vanilles sur plusieurs échéances intermédiaires pour épouser la structure par terme du vega. Chaque marche à droite marque la date exacte où une partie du bouclier expire (décalage de maturité).": (
        "The bucket optimizer often spreads vanillas across intermediate maturities to match the vega term structure. Each step on the right marks the exact date when part of the shield expires (maturity mismatch)."
    ),
    "Les dates de chute de l’escalier annoncent exactement les marches de dissipation visibles dans l’onglet Backtester : dès qu’une vanille expire (Tₘ ≤ t), elle ne protège plus contre un choc ultérieur de spot ou de volatilité.": (
        "The staircase drop dates foreshadow the exact dissipation steps seen in the Backtest tab: once a vanilla expires (Tₘ ≤ t), it no longer cushions any subsequent spot or volatility shock."
    ),
    "Point clé pour le desk : couvrir une note structurée n’est pas seulement choisir les bons strikes à t = 0, c’est aussi gérer le calendrier d’expiration des vanilles face aux dates de rappel et à l’échéance finale.": (
        "Desk takeaway: hedging a structured note is not just picking the right strikes at t = 0—it also means managing the vanilla expiry calendar against autocall dates and final maturity."
    ),
    "Votre trajectoire sarcelle part de (0 %, 100 %) et progresse à chaque position ajoutée (1, 2, 3…). Une bonne option fait chuter le résidu presque verticalement pour un faible coût, vers la zone verte du défi.": (
        "Your teal trajectory starts at (0%, 100%) and advances with each added position (1, 2, 3…). An effective leg pulls the residual sharply downward at low cost toward the green challenge zone."
    ),
    "La frontière violette optimise les buckets de vega à t = 0, alors que le mode variance minimale régresse le payoff terminal sur des trajectoires simulées. Son losange orange peut donc se placer au-dessus de la frontière vega tout en réduisant mieux la dispersion du résultat.": (
        "The violet frontier optimizes t = 0 vega buckets, whereas minimum variance regresses terminal payoff over simulated paths. Its orange diamond can therefore sit above the vega frontier while achieving lower P&L dispersion."
    ),
    "Chaque point de la courbe violette correspond à une pénalité différente sur la demi-fourchette. Augmenter le poids du coût déplace le book vers la gauche (moins cher) au prix d’un résidu un peu plus élevé (vers le haut).": (
        "Each point on the violet curve corresponds to a different half-spread penalty. Raising the cost weight shifts the book left (cheaper) at the price of a slightly higher residual (upward)."
    ),
    "Tout book situé au-dessus et à droite de la courbe violette est dominé : l’optimiseur atteint un résidu plus faible pour le même budget, ou le même résidu pour moins cher. L’objectif n’est jamais un résidu de 0 % à n’importe quel prix.": (
        "Any book above and to the right of the violet curve is dominated: the optimizer achieves a lower residual for the same budget, or the same residual for less cost. The goal is never 0% residual at any price."
    ),
    "Point clé pour le desk : la couverture réelle est toujours un arbitrage économique entre précision des sensibilités et coûts de transaction. Le dernier décile de vega coûte souvent plus cher en fourchette qu’il ne protège en risque.": (
        "Desk takeaway: real-world hedging is always an economic trade-off between sensitivity precision and transaction costs. Eliminating the last 10% of vega often costs more in spread than the risk it removes."
    ),
    (
        "L’appariement des buckets choisit les quantités $q_j$ d’options "
        "vanilles pour rapprocher leur vecteur de vega $A^\\top q$ de celui "
        "de la note $t$, tout en pénalisant la taille des positions (terme "
        "ridge $\\lambda$) et le coût total en demi-fourchette "
        "$\\sum_j h_j |q_j|$. Un élagage final garde au plus $N_{\\max}$ "
        "options afin de limiter la complexité du book. Le sous-jacent $u$ "
        "neutralise ensuite exactement le delta résiduel sans modifier les "
        "buckets de vega ni le gamma."
    ): (
        "Bucket matching chooses vanilla quantities $q_j$ to match their vega "
        "vector $A^\\top q$ to the note's buckets $t$, while penalizing position "
        "size (ridge $\\lambda$) and total half-spread cost $\\sum_j h_j |q_j|$. "
        "A final pruning step keeps at most $N_{\\max}$ options to limit book "
        "complexity. The underlying $u$ then neutralizes residual delta exactly "
        "without altering vega buckets or gamma."
    ),
    "Pénalité sur la taille de chaque position, mesurée en vega. Elle rend le problème bien posé sous Heston, où les buckets n’ont que cinq directions.": (
        "Penalty on each position size measured in vega. Makes the problem well-posed under Heston, where "
        "buckets span at most five directions."
    ),
    "Poids du coût": "Cost weight",
    "Options au plus": "Max options",
    "Plafond du nombre d’options. Le sous-jacent ne compte pas.": (
        "Maximum number of options. The underlying does not count."
    ),
    "**Jambes de la couverture**": "**Hedge legs**",
    "Les jambes se construisent une fois la note mesurée.": "Legs can be built once the note is measured.",
    "Ajouter une stratégie": "Add a strategy",
    "Strikes de la grille cotée. Put : à la barrière KI. Put spread : achat à la monnaie, vente à la barrière. Straddle : à la monnaie. Strangle, collar et risk reversal : un pas de grille de part et d’autre de la monnaie. Échéance : la dernière cotée avant celle de la note. « Vente » inverse chaque jambe.": (
        'Strikes on the quote grid. Put: at KI barrier. Put spread: long ATM, short at barrier. Straddle: ATM. '
        'Strangle, collar, and risk reversal: one grid step on each side of ATM. Expiry: latest listed before '
        'note maturity. "Sell" flips every leg.'
    ),
    "➕ Ajouter la stratégie": "➕ Add strategy",
    "↺ Partir de l’optimiseur": "↺ Seed from optimizer",
    "Charge les options de l’appariement des buckets, aux réglages ci-dessus, pour les modifier ensuite.": (
        "Loads the bucket-matching optimizer's options (at the settings above) as a starting point to edit."
    ),
    "Sens": "Side",
    "Achat": "Buy",
    "Vente": "Sell",
    "achat": "buy",
    "vente": "sell",
    "Achat ou vente par le desk, qui a vendu la note.": "Buy or sell by the desk, which is short the note.",
    "Quantité": "Quantity",
    "Nombre d’options par note de nominal 100. Le sens dit achat ou vente.": (
        "Number of options per 100-notional note. Side specifies buy or sell."
    ),
    "Retirer cette jambe.": "Remove this leg.",
    "Delta et vega de chaque jambe pour le desk (quantité signée × valeur unitaire), dans le modèle de la mesure. Prix unitaire au mid, en % du nominal.": (
        "Desk delta and vega of each leg (signed quantity × unit value) in the measurement model. Unit price "
        "at mid, in % of notional."
    ),
    "Delta et vega de chaque jambe pour le desk (quantité signée × valeur unitaire). Prix unitaire au mid en % du nominal. Sous GBM, prix, delta et vega utilisent la même vol implicite cotée.": (
        "Desk delta and vega per leg (signed quantity × unit value). Unit mid price in % of notional. "
        "Under GBM, price, delta, and vega use the same quoted implied vol."
    ),
    "Seules les cotations négociables (demi-fourchette < prix mid) sont proposées.": (
        "Only tradeable quotes (half-spread < mid price) are listed."
    ),
    "Aucune jambe : ajoutez un call, un put ou une stratégie.": "No legs yet: add a call, put, or strategy.",
    "Sous-jacent neutralise le delta": "Underlying neutralizes delta",
    "Le sous-jacent prend le delta de la note laissé par les options.": (
        "The underlying absorbs the residual note delta left by the options."
    ),
    "Sous-jacent (unités)": "Underlying (units)",
    "Puts sur la barrière (DEK)": "Barrier puts (DEK)",
    "Nombre d’options de la bande DEK, pour le détail par intervalle.": (
        "Number of puts in the DEK strip for the per-interval breakdown."
    ),
    "Mesurez d’abord la note dans l’onglet « Mesurer ».": 'First measure the note in the "Measure" tab.',
    "Recalculez d’abord l’onglet « Mesurer », puis revenez ici.": (
        'Recompute the "Measure" tab first, then return here.'
    ),
    "Recalculer sur les sensibilités actuelles": "Recompute on current sensitivities",
    "⚙️ Optimiser la couverture": "⚙️ Optimize hedge",
    "Passe en appariement des buckets : l’optimiseur construit le book aux réglages du panneau « Couvrir ».": (
        'Switches to bucket matching: the optimizer builds the book using the "Hedge" panel settings.'
    ),
    "Voir le corrigé": "Show solution",
    "Masquer le corrigé": "Hide solution",
    "Le corrigé est le book de l’optimiseur sous les mêmes contraintes.": (
        "The reference solution is the optimizer's book under the same constraints."
    ),
    "Corrigé : couvertures de l’optimiseur…": "Reference solution: optimizer hedges…",
    "✋ Couvrir à la main": "✋ Hedge manually",
    "Revient à la construction manuelle et à son défi.": "Returns to manual hedging and its challenge.",
    "Critère": "Criterion",
    "Votre book": "Your book",
    "Corrigé": "Solution",
    "Positions du corrigé": "Solution positions",
    "##### Positions": "##### Positions",
    "##### Positions du corrigé": "##### Solution positions",
    "Panier vide : aucune option. Le Backtester rejoue la note sans couverture en options, avec le seul sous-jacent qui neutralise le delta.": (
        "Empty basket: no options. The Backtest replays the note without option hedges, using only the "
        "delta-neutralizing underlying."
    ),
    "Panier vide : le Backtester rejoue la note sans couverture.": (
        "Empty basket: the Backtest replays the unhedged note."
    ),
    "Panier vide : aucune option. Le Backtester rejoue la note couverte par le seul sous-jacent saisi à la main.": (
        "Empty basket: no options. The Backtest replays the note hedged only by the manually entered underlying."
    ),
    "Buckets avant et après la couverture": "Buckets before and after hedging",
    "Options retenues": "Selected options",
    "Jambes de la couverture construite à la main.": "Legs of the hand-built hedge.",
    "Options gardées par l’optimiseur, sous le plafond.": "Options kept by the optimizer, within the cap.",
    "Sous-jacent": "Underlying",
    "Coût de mise en place": "Set-up cost",
    "Σ demi-fourchette × |quantité| des options, en % du nominal.": (
        "Σ half-spread × |quantity| across options, in % of notional."
    ),
    "Réduction du résidu": "Residual reduction",
    "La couverture ne retire aucun vega par bucket à t = 0. Le Backtester montre le risque de la note sur toute sa vie.": (
        "The hedge removes no bucketed vega at t = 0. The Backtest tab shows the note's lifetime risk."
    ),
    "Vega de la note": "Note vega",
    "Vega résiduel": "Residual vega",
    "Avant (note seule)": "Before (note only)",
    "Après (résiduel)": "After (residual)",
    "avant": "before",
    "après": "after",
    "Même échelle. Résiduel plat = couverture réussie": "Same scale. Flat residual = effective hedge",
    "Vega par cotation K×T, même échelle. Bleu : négatif": "Vega by K×T quote, shared scale. Blue: negative",
    "La couverture ne retire aucun vega par bucket": "Hedge removes no bucketed vega",
    "Maturité (années), une paire de barres par intervalle": "Maturity (years), one pair of bars per interval",
    "Prix (%)": "Price (%)",
    "Demi-fourchette (%)": "Half-spread (%)",
    "Coût (%)": "Cost (%)",
    "Coût (% nominal)": "Cost (% notional)",
    "Résidu (% note)": "Residual (% of note)",
    "Résidu contre coût, un point par poids du coût": "Residual vs. cost, one point per cost weight",
    "Coût de mise en place (% du nominal)": "Set-up cost (% of notional)",
    "Résidu (% de la norme des buckets)": "Residual (% of bucket norm)",
    "Couvertures pour chaque poids du coût…": "Computing hedges across cost weights…",
    "Comment l’optimiseur converge": "How the optimizer converges",
    "Itérations de l’optimiseur…": "Optimizer iterations…",
    "Aucune itération : la note n’a pas de vega à couvrir.": "No iterations: the note has no vega to hedge.",
    "L’optimiseur converge vers le book final": "Optimizer converges to final book",
    "Itération": "Iteration",
    "Étape": "Step",
    "Étape :": "Step:",
    "Δ Prix": "Δ Price",
    "Écart =": "Spread =",
    "Dispersion =": "Dispersion =",
    "Point clé pour le structureur : ajustez la participation ou le plafond dans le panneau gauche pour caler la marge émetteur visée pour le spread de financement retenu.": (
        "Key takeaway for the structurer: adjust participation or cap in the left panel to calibrate the target issuer margin for the chosen funding spread."
    ),
    "Point clé pour le structureur : ajustez la participation dans le panneau gauche pour caler la marge émetteur visée pour le spread de financement retenu.": (
        "Key takeaway for the structurer: adjust participation in the left panel to calibrate the target issuer margin for the chosen funding spread."
    ),
    "Le modèle actif est calibré sur les cotations d’options vanilles du marché. Sélectionnez au moins deux modèles pour comparer leurs dynamiques et mesurer le risque de modèle.": (
        "The active model is calibrated to market vanilla option quotes. Select at least two models to compare their dynamics and measure model risk."
    ),
    "Désactivée sur décrément en points (indice non martingale).": (
        "Disabled on points-decrement notes (non-martingale index)."
    ),
    "En barrière européenne (observée uniquement à l’échéance), un passage sous la KI en cours de vie ne verrouille pas la perte et le relief reste marqué de part et d’autre de la barrière. La surface ne s’aplatit qu’aux extrêmes.": (
        "With a European barrier (checked at maturity only), breaching KI during the note's life does not lock in a loss and the spread remains elevated on both sides of the barrier. The surface only flattens at the extremes."
    ),
    "Sous la barrière KI en suivi continu, la barrière activante s’efface mais la note conserve un put ATM vendu à 100 %. L’écart ne retombe vraiment à zéro que très bas sous la barrière (où le payoff devient linéaire) ou près de l’échéance.": (
        "Below KI under continuous monitoring, the knock-in barrier disappears while the note still embeds a short ATM put at 100%. The spread only vanishes deep below the barrier (where the payoff becomes linear) or near maturity."
    ),
    "En barrière européenne à l’échéance, la perte n’est actée qu’au fixing final et l’écart reste actif de part et d’autre de la KI. Très au-dessus du rappel anticipé, la sortie au pair devient presque certaine et l’écart retombe à zéro.": (
        "With a European maturity barrier, any loss is only locked in at final fixing and the spread remains active on both sides of KI. Far above the autocall trigger, par redemption becomes nearly certain and the spread drops to zero."
    ),
    "Tirage Sobol": "Sobol sampling",
    "KI, coupon & rappel": "KI, coupon & call",
    "Coupon & rappel": "Coupon & call",
    "moins de 100 %": "under 100%",
    "Tirage Sobol (ms)": "Sobol sampling (ms)",
    "Rouge = perte du desk.": "Red = desk loss.",
    "Saut :": "Jump:",
    "Parallèle": "Parallel",
    "Options actives": "Active options",
    "Objectif": "Objective",
    "Résidu": "Residual",
    "Résidu restant": "Remaining residual",
    "Itération courante": "Current iteration",
    "Relatif au book vide": "Relative to empty book",
    "Réplication statique…": "Static replication…",
    "Erreur moyenne (% spot)": "Mean error (% spot)",
    "Erreur de prix (% spot)": "Price error (% spot)",
    "Erreur max (% spot)": "Max error (% spot)",
    "erreur moyenne sur la barrière": "mean barrier error",
    "erreur sur la barrière": "barrier error",
    "erreur de prix": "price error",
    "Erreurs de la réplication statique, échelles log": "Static replication errors, log scales",
    "Nombre de puts sur la barrière": "Number of barrier puts",
    "Erreur (% du spot)": "Error (% of spot)",
    "L’erreur maximale se loge près de l’échéance": "Peak error concentrates near maturity",
    "Erreur max sur la barrière (% du spot)": "Max barrier error (% of spot)",
    "Étude de rebalancement…": "Rebalancing study…",
    "sans coût": "zero cost",
    "Rebalancement (jours)": "Rebalance interval (days)",
    "Rebalancements par an": "Rebalances per year",
    "Rebalancements par an (échelle log)": "Rebalances per year (log scale)",
    "rebalancements par an": "rebalances per year",
    "Coût par transaction": "Cost per trade",
    "Écart type (% de la prime)": "Std dev (% of premium)",
    "P&L moyen (% de la prime)": "Mean P&L (% of premium)",
    "Écart type du P&L d’un call vendu couvert en delta": "P&L std dev of a delta-hedged short call",
    "Écart type du P&L (% de la prime)": "P&L std dev (% of premium)",
    "Sans coût, l’écart type du P&L décroît comme √Δt. Les coûts baissent la moyenne, et rebalancer souvent multiplie les transactions : le bon rythme est un compromis entre dispersion et frottements.": (
        "Without transaction costs, P&L std dev decreases as √Δt. Costs lower the mean, and frequent "
        "rebalancing multiplies trades: the optimal cadence balances dispersion against friction."
    ),
    "Profil spot et carte du book": "Spot profile & book map",
    "Frontière coût contre résidu": "Cost vs. residual frontier",
    "Réplication statique d’une barrière (DEK)": "Static barrier replication (DEK)",
    "Delta-hedge dynamique": "Dynamic delta hedging",
    "⚙️ Paramètres d’affichage de la bande DEK": "⚙️ DEK strip display settings",
    "Note vendue vs couverture selon le spot": "Sold note vs. hedge across spot",
    "Note vendue": "Sold note",
    "Couverture construite": "Constructed hedge",
    "Strikes du book": "Book strikes",
    "Valeur rebasée (% nominal)": "Rebased value (% notional)",
    "Valeur note (%)": "Note value (%)",
    "Valeur couverture (%)": "Hedge value (%)",
    "Écart valeur (%)": "Value gap (%)",
    "Delta note (% / pt)": "Note delta (% / pt)",
    "Delta couverture (% / pt)": "Hedge delta (% / pt)",
    "Delta résiduel (% / pt)": "Residual delta (% / pt)",
    "Valeurs rebasées en S₀ (% du nominal) et delta (% / pt), en orientation réplication. Les pointillés marquent les strikes des options du book.": (
        "Values rebased at S₀ (% of notional) and delta (% / pt), in replication orientation. "
        "Dotted lines mark the hedge book's option strikes."
    ),
    "Valeurs rebasées en S₀ (% du nominal) et delta (% / pt) en orientation réplication (passif positif de la note face au book de couverture). Les pointillés marquent les strikes des options du book.": (
        "Rebased values at S₀ (% of notional) and delta (% / pt) in replication orientation "
        "(positive note liability against the hedge book). Dotted lines mark option strikes in the book."
    ),
    "Passif de la note (cible)": "Note liability (target)",
    "Séries": "Series",
    "Courbes": "Curves",
    "Coût": "Cost",
    "coût": "cost",
    "Positions": "Positions",
    "Carte du book : aucune option": "Book map: no options",
    "Aucune option dans le book": "No options in the book",
    "Aucune option dans le book.": "No options in the book.",
    "Taille selon |q|, couleur Achat/Vente, forme Call/Put": "Size by |q|, color Buy/Sell, shape Call/Put",
    "Achat · Call": "Buy · Call",
    "Achat · Put": "Buy · Put",
    "Vente · Call": "Sell · Call",
    "Vente · Put": "Sell · Put",
    "|Quantité|": "|Quantity|",
    "contrats": "contracts",
    "Chaque bulle situe une option du book selon son strike et son échéance : taille selon |q|, couleur selon achat ou vente, symbole selon call ou put.": (
        "Each bubble locates a hedge option by strike and maturity: size by |q|, color by buy or sell, "
        "symbol by call or put."
    ),
    "Aucune option dans le book : la carte Strike × Échéance s’affiche dès qu’une vanille est ajoutée.": (
        "No options in the book: the Strike × Maturity map appears as soon as a vanilla leg is added."
    ),
    # --- Tab 5: Backtester ---
    "La couverture rejouée se règle dans l’onglet « Couvrir ».": (
        'The replayed hedge is configured in the "Hedge" tab.'
    ),
    "Scénario rejoué": "Replayed scenario",
    "Aléatoire": "Random",
    "Rappelée tôt": "Called early",
    "Jusqu’à l’échéance": "Held to maturity",
    "Autre trajectoire": "Another path",
    "Choc parallèle de la volatilité implicite, en points.": "Parallel implied-volatility shock, in vol points.",
    "Pente du skew (pts)": "Skew slope (pts)",
    "Points de vol par unité de ln(K/S₀). Négatif = skew plus pentu.": (
        "Vol points per unit of ln(K/S₀). Negative = steeper skew."
    ),
    "Saut instantané du sous-jacent, en % du spot.": "Instantaneous underlying jump, in % of spot.",
    "Couverture de la matrice": "Matrix hedge",
    "Modèles de la matrice": "Matrix models",
    "Rejouer le book couvert": "Backtest the hedged book",
    "Couvrez d’abord la note dans l’onglet « Couvrir ».": 'First hedge the note in the "Hedge" tab.',
    "Recalculez d’abord l’onglet « Couvrir », puis revenez ici.": (
        'Recompute the "Hedge" tab first, then return here.'
    ),
    "Recalculer sur la couverture actuelle": "Recompute on current hedge",
    "Trois books sur les mêmes trajectoires…": "Three books on the same paths…",
    "Non couvert": "Unhedged",
    "Statique tenu": "Static held",
    "Statique débouclé au rappel": "Static unwound at call",
    "non couvert": "unhedged",
    "couvert": "hedged",
    "Couvert": "Hedged",
    "Écart type non couvert": "Unhedged std",
    "VaR 99 % non couvert": "Unhedged 99% VaR",
    "CVaR 99 % non couvert": "Unhedged 99% CVaR",
    "Écart type tenu": "Held std",
    "VaR 99 % tenu": "Held 99% VaR",
    "CVaR 99 % tenu": "Held 99% CVaR",
    "Écart type débouclé": "Unwound std",
    "VaR 99 % débouclé": "Unwound 99% VaR",
    "CVaR 99 % débouclé": "Unwound 99% CVaR",
    "La couverture statique alourdit la queue": "Static hedge fattens the tail",
    "La couverture statique allège la queue": "Static hedge lightens the tail",
    "Le débouclage alourdit la VaR 99 %": "Unwinding increases 99% VaR",
    "Mêmes trajectoires, en % du nominal, pertes positives": (
        "Same paths, in % of notional, losses shown positive"
    ),
    "Mesure de risque": "Risk measure",
    "Risque (% du nominal)": "Risk (% of notional)",
    "P&L du desk (% du nominal)": "Desk P&L (% of notional)",
    "Trajectoires (%, échelle log)": "Paths (%, log scale)",
    "Moyenne": "Mean",
    "Écart type": "Std dev",
    "Mesure": "Metric",
    "P&L de (% nominal)": "P&L from (% notional)",
    "P&L à (% nominal)": "P&L to (% notional)",
    "Aucune trajectoire disponible.": "No paths available.",
    "Couvert (% des trajectoires)": "Hedged (% of paths)",
    "Non couvert (% des trajectoires)": "Unhedged (% of paths)",
    "Couvert = statique tenu. En % du nominal. Quantiles signés, VaR et CVaR en pertes positives. Écart = couvert − non couvert.": (
        "Hedged = static held. In % of notional. Signed quantiles; VaR and CVaR as positive losses. "
        "Diff = hedged - unhedged."
    ),
    "Trajectoires rappelées ou non": "Called vs. non-called paths",
    "Rappelées avant l’échéance": "Called before maturity",
    "Non rappelées": "Not called",
    "Aucune trajectoire n’est rappelée avant l’échéance sur cette note : note et couverture vivent jusqu’au bout, le partage par rappel ne s’applique pas.": (
        "No path is called early on this note: both note and hedge live to maturity, so the autocall split "
        "does not apply."
    ),
    "Rappel : la couverture ajoute du risque": "Autocall: hedge adds risk",
    "Sans rappel, la couverture accroît le risque": "Without autocall, hedge increases risk",
    "Couverture efficace, rappel ou non": "Effective hedge, called or not",
    "Écart type du P&L par groupe de trajectoires": "P&L std dev by path group",
    "Écart type du P&L (% du nominal)": "P&L std dev (% of notional)",
    "Écart type couvert": "Hedged std",
    "Moyenne couverte": "Hedged mean",
    "Moyenne non couverte": "Unhedged mean",
    "Vivre la note : une trajectoire": "Live the note: single path",
    "Rejeu d’une trajectoire…": "Replaying a single path…",
    "La note vit jusqu’à l’échéance": "Note lives to maturity",
    "Fin de la note": "Note end",
    "P&L non couvert": "Unhedged P&L",
    "P&amp;L non couvert": "Unhedged P&amp;L",
    "P&L statique": "Static P&L",
    "P&amp;L statique": "Static P&amp;L",
    "P&L statique + delta": "Static + delta P&L",
    "P&amp;L statique + delta": "Static + delta P&amp;L",
    "P&L final du desk vendeur de la note, actualisé, en pourcentage du nominal.": (
        "Final discounted P&L of the desk short the note, in % of notional."
    ),
    "Note vendue plus la couverture de « Couvrir », tenue jusqu’à l’échéance des vanilles.": (
        'Short note plus the "Hedge" book held until vanilla expiry.'
    ),
    "Le même book, plus le sous-jacent rebalancé en delta à chaque image, vanilles revendues au rappel.": (
        "Same book plus delta-rebalanced underlying at every frame, with vanillas unwound at autocall."
    ),
    "Statique": "Static",
    "Statique + delta": "Static + delta",
    "Valeur de la note": "Note value",
    "Delta de la note": "Note delta",
    "Vanilles": "Vanillas",
    "Sous-jacent (delta)": "Underlying (delta)",
    "##### D’où vient la moyenne du book": "##### Where the book mean comes from",
    "Terme": "Term",
    "Prime moins flux de la note": "Premium minus note cash flows",
    "Prime encaissée moins les flux actualisés de la note. Proche de 0 quand le rejeu suit le modèle du prix (bruit Monte-Carlo).": (
        "Upfront premium minus discounted note cash flows. Near 0 when replay follows the pricing model "
        "(Monte-Carlo noise)."
    ),
    "Coût en demi-fourchette": "Half-spread cost",
    "Σ demi-fourchette × |quantité|, payé à la mise en place.": "Σ half-spread × |quantity|, paid at inception.",
    "Écart modèle contre marché": "Model vs. market gap",
    "Valeur des vanilles sous le modèle de rejeu, moins leur prix mid coté.": (
        "Vanilla value under the replay model minus their listed mid price."
    ),
    "Débouclage au rappel": "Unwind at call",
    "Gain moyen de la revente des vanilles au rappel, contre leur détention jusqu’à l’échéance.": (
        "Average gain from unwinding vanillas at autocall versus holding them to expiry."
    ),
    "Jambe sous-jacent": "Underlying leg",
    "Nulle en espérance sous un modèle risque-neutre : reste du bruit.": (
        "Zero in expectation under a risk-neutral model: only sampling noise remains."
    ),
    "Moyenne débouclée": "Unwound mean",
    "Somme des termes, égale à la moyenne du book débouclé au rappel.": (
        "Sum of terms, equal to the mean of the unwound-at-call book."
    ),
    "Somme des termes, égale à la moyenne du book couvert.": (
        "Sum of terms, equal to the mean of the hedged book."
    ),
    "Stress du book…": "Stressing the book…",
    "Choc": "Shock",
    "Taille": "Size",
    "Δ note": "Δ note",
    "Δ couverture": "Δ hedge",
    "Net (desk)": "Net (desk)",
    "Vol parallèle": "Parallel vol",
    "Pente du skew": "Skew slope",
    "Saut du spot": "Spot jump",
    "nul": "flat",
    "gain": "gain",
    "perte": "loss",
    "Chaque monde préfère sa propre couverture": "Each world prefers its own hedge",
    "Chaque monde préfère l’autre couverture": "Each world prefers the other hedge",
    "Aucun monde ne préfère sa propre couverture": "No world prefers its own hedge",
    "Modèle de rejeu (le monde)": "Replay model (the world)",
    "Modèle de construction": "Build model",
    "Construction": "Build",
    "Rejeu": "Replay",
    "Écart type (% nominal)": "Std dev (% notional)",
    "La matrice s’affiche après la réponse.": "The matrix is shown below.",
    "Le détail par groupe de trajectoires s’affiche après la réponse.": (
        "The breakdown by path group is shown below."
    ),
    # --- M3: Page 5 Backtester additions ---
    "VaR 99 % couverte": "99% hedged VaR",
    "CVaR 99 % couverte": "99% hedged CVaR",
    "Réduction du risque": "Risk reduction",
    "⚙️ Paramètres d’affichage du rejeu": "⚙️ Replay display settings",
    "⚙️ Paramètres d’affichage de la matrice": "⚙️ Matrix display settings",
    "<b>Books</b><br><sup>Cliquer pour filtrer</sup>": "<b>Books</b><br><sup>Click to filter</sup>",
    "<b>Effet</b><br><sup>Cliquer pour filtrer</sup>": "<b>Effect</b><br><sup>Click to filter</sup>",
    "P&L couvert selon le niveau final": "Hedged P&L vs. final level",
    "P&amp;L couvert selon le niveau final": "Hedged P&amp;L vs. final level",
    "P&L couvert (% du nominal)": "Hedged P&L (% of notional)",
    "P&L nul": "Zero P&L",
    "Aucune donnée de niveau final disponible.": "No final level data available.",
    "Niveau médian (%)": "Median level (%)",
    "P&L moyen (%)": "Mean P&L (%)",
    "P&L médian (%)": "Median P&L (%)",
    "Écart type (%)": "Std dev (%)",
    "Décomposition du P&L moyen et risque": "Mean P&L decomposition & risk",
    "Décomposition du P&amp;L moyen et risque": "Mean P&amp;L decomposition &amp; risk",
    "Tableau de risque détaillé (couvert = statique tenu, en % du nominal, quantiles signés, VaR et CVaR en pertes positives).": (
        "Detailed risk table (hedged = static held, in % of notional; signed quantiles, VaR and CVaR as positive losses)."
    ),
    "En % du nominal · bleu : gain, rouge : perte": "In % of notional · blue: gain, red: loss",
    "Terme de la décomposition": "Decomposition term",
    "Contribution (% du nominal)": "Contribution (% of notional)",
    "Prime": "Premium",
    "Demi-<br>fourchette": "Half-<br>spread",
    "Écart<br>vanilles": "Vanilla<br>gap",
    "Débouclage<br>au rappel": "Unwind<br>at call",
    "Sous-<br>jacent": "Under-<br>lying",
    "P&L<br>moyen": "Mean<br>P&L",
    "Stress instantané du book": "Instantaneous book stress",
    "Matrice de risque de modèle": "Model-risk matrix",
    "−Δ note": "-Δ note",
    "+Δ couverture": "+Δ hedge",
    "Net desk": "Net desk",
    "Équilibre": "Break-even",
    "Impact sur le P&L (% du nominal)": "P&L impact (% of notional)",
    # --- Tab 5: Backtester 3D stress hero, unified distribution & pedagogy ---
    "Book rejoué": "Replayed book",
    "Stratégie": "Strategy",
    "Portefeuille": "Portfolio",
    "Coût initial": "Initial cost",
    "Scénario de stress actif": "Active stress scenario",
    "Krach (−20 / +10)": "Crash (-20 / +10)",
    "Rallye (+20 / −5)": "Rally (+20 / -5)",
    "Krach (−20 % / +10 pts)": "Crash (-20% / +10 pts)",
    "Rallye (+20 % / −5 pts)": "Rally (+20% / -5 pts)",
    "Vol +8 pts": "Vol +8 pts",
    "Neutre (0 / 0)": "Neutral (0 / 0)",
    "Krach": "Crash",
    "Rallye": "Rally",
    "Vol +8": "Vol +8",
    "Neutre": "Neutral",
    "Note (MTM t)": "Note (MTM t)",
    "% nominal (MTM t)": "% notional (MTM t)",
    "% nominal (PV t = 0)": "% notional (PV t = 0)",
    "% du nominal (MTM t / P&L PV t = 0)": "% of notional (MTM t / P&L PV t = 0)",
    "Débouclage au rappel estimé par régression sur les trajectoires (approximation, NGARCH-Q n’a pas de fonction caractéristique).": (
        "Unwind at call estimated by path regression (approximation, as NGARCH-Q has no characteristic function)."
    ),
    "Stress combiné 3D · Spot × Volatilité": "3D combined stress · Spot × Volatility",
    "⚙️ Paramètres d’affichage du stress": "⚙️ Stress display settings",
    "Vue du stress": "Stress view",
    "Avant / Après 3D": "Before / After 3D",
    "Couvert + Contours": "Hedged + Contours",
    "Chocs isolés": "Isolated shocks",
    "Double relief 3D Avant / Après par défaut, relief couvert avec courbes de niveau 2D, ou coupes par chocs isolés.": (
        "Synchronized Before / After 3D reliefs by default, hedged relief with 2D contours, or isolated shock cuts."
    ),
    "Double relief 3D Avant / Après animé dans le temps par défaut, relief couvert avec courbes de niveau 2D, ou coupes par chocs isolés à t = 0.": (
        "Time-animated Before / After 3D reliefs by default, hedged relief with 2D contours, or isolated shock cuts at t = 0."
    ),
    "État de la barrière KI": "KI barrier state",
    "Bascule entre une barrière KI encore intacte et un régime où la barrière a déjà été franchie en cours de vie.": (
        "Switch between an intact KI barrier and a regime where the barrier has already been breached mid-life."
    ),
    "Note seule (t = 0)": "Bare note (t = 0)",
    "Variation instantanée de la position vendeuse du desk (−Δ note) au choc actif juste après la mise en place.": (
        "Instantaneous P&L of the desk's short note position (-Δ note) at the active shock right after setup."
    ),
    "Net couvert (t = 0)": "Hedged net (t = 0)",
    "Net couvert (pire date)": "Hedged net (worst date)",
    "Choc absorbé (t = 0)": "Shock absorbed (t = 0)",
    "Choc absorbé": "Shock absorbed",
    "Amortissement (t = 0 → fin)": "Cushion (t = 0 → end)",
    "Options vivantes": "Live options",
    "Book couvert": "Hedged book",
    "Instant actif": "Active time",
    "P&L choc actif (%)": "Active shock P&L (%)",
    "Dissipation du bouclier au choc actif": "Shield dissipation at active shock",
    "Le book couvert résiste sur toute la durée de vie": "Hedged book holds across the note's lifetime",
    "Le bouclier initial se dissipe à l’expiration des vanilles": "Initial shield fades as vanillas expire",
    "La vulnérabilité au stress s’accentue à l’approche de T": "Stress vulnerability steepens approaching T",
    "Résistance au stress combiné au fil du temps": "Combined stress resilience over time",
    "an ·": "yr ·",
    "an<br><b>P&L :": "yr<br><b>P&L:",
    "P&L :": "P&L:",
    "Du plateau initial à la dissipation dans le temps": "From initial plateau to time dissipation",
    "Marches d’expiration des vanilles courtes": "Short-vanilla expiry steps",
    "Scénario actif et régime de barrière KI": "Active scenario & KI barrier regime",
    "À t = 0, les deux surfaces partagent la même échelle verrouillée (rouge = perte du desk, bleu = gain) et le book couvert reste plat autour de 0 %. Lancez l’animation pour observer la courbe du bas suivre la perte de résistance au fil du temps t.": (
        "At t = 0, both surfaces share a locked scale (red = desk loss, blue = gain) and the hedged book stays flat near 0%. Press Play to watch the bottom curve track the loss of resilience over elapsed time t."
    ),
    "Chaque repère vertical pointillé signale l’échéance d’options du book (Tₘ ≤ t). Une fois expirée, une vanille n’amortit plus aucun choc futur et la surface couverte reprend par paliers la forme de la note seule.": (
        "Each vertical dashed marker marks the expiry of book options (Tₘ ≤ t). Once expired, a vanilla cushions no future shock and the hedged surface steps back toward the bare note."
    ),
    "Grille de stress 3D spot × vol…": "3D spot × vol stress grid…",
    "Stress isolé du book…": "Isolated book stress…",
    "Note seule (choc actif)": "Unhedged note (active shock)",
    "Variation instantanée de la position vendeuse du desk (−Δ note) au scénario sélectionné à gauche.": (
        "Instantaneous P&L of the desk's short note position (-Δ note) at the scenario chosen on the left."
    ),
    "Couverture (choc actif)": "Hedge (active shock)",
    "Contribution instantanée des options et du sous-jacent (+Δ couverture) au scénario sélectionné.": (
        "Instantaneous contribution of the options and underlying (+Δ hedge) at the active scenario."
    ),
    "Net desk couvert": "Hedged desk net",
    "Résultat net instantané du book couvert (−Δ note + Δ couverture) au point noir.": (
        "Instantaneous net P&L of the hedged book (-Δ note + Δ hedge) at the black marker."
    ),
    "Amortissement du choc": "Shock cushion",
    "Réduction de l’amplitude de perte ou de gain (|Note seule| − |Net desk|) grâce à la couverture.": (
        "Reduction in exposure magnitude (|Unhedged note| - |Net desk|) provided by the hedge."
    ),
    "Avant · Note seule": "Before · Unhedged note",
    "Après · Book couvert": "After · Hedged book",
    "Choc actif (note seule)": "Active shock (unhedged note)",
    "Choc actif (book couvert)": "Active shock (hedged book)",
    "Choc actif": "Active shock",
    "Actif": "Active",
    "P&L net<br>(% nominal)": "Net P&L<br>(% notional)",
    "Saut (%)": "Jump (%)",
    "Note seule (% nominal)": "Unhedged note (% notional)",
    "Δ couverture (% nominal)": "Δ hedge (% notional)",
    "P&L net couvert (% nominal)": "Hedged net P&L (% notional)",
    "Aucune perte sur toute la grille spot × vol": "No loss across the spot × vol grid",
    "La couverture efface la perte sur toute la grille": "The hedge eliminates losses across the grid",
    "Couverture proche de la note seule aux extrêmes": "Hedge tracks unhedged note at extremes",
    "Relief 3D du stress combiné, note seule contre couvert": "3D combined stress relief, unhedged vs. hedged",
    "Distribution du résultat et risque de queue": "P&L distribution & tail risk",
    "⚙️ Paramètres d’affichage de la distribution": "⚙️ Distribution display settings",
    "Vue de la distribution": "Distribution view",
    "Distribution & 3 books": "Distribution & 3 books",
    "P&L selon le spot final": "P&L vs. final spot",
    "Rappelées vs non rappelées": "Called vs. non-called",
    "Distribution logarithmique + synthèse des 3 books par défaut, nuage selon le spot final ou partage rappelées vs non rappelées.": (
        "Log-scale distribution + 3-book summary by default, P&L scatter vs. final spot, or called vs. non-called split."
    ),
    "Distribution du P&L (échelle log)": "P&L distribution (log scale)",
    "Synthèse des 3 books": "3-book summary",
    "Synthèse des 2 books": "2-book summary",
    "La couverture ne modifie pas la queue": "Static hedge leaves the tail unchanged",
    "Profil de vega (résiduel = note − book)": "Vega profile (residual = note - book)",
    "Profil de vega (résiduel = note + book)": "Vega profile (residual = note + book)",
    "Résiduel = note + book (les jambes gardent leur signe réel pour le desk).": (
        "Residual = note + book (legs keep their actual desk sign)."
    ),
    "La couverture ne retire aucun vega": "Hedge removes no vega",
    "Vega par bucket et choc de plafond": "Bucketed vega & cap shock",
    "Grille journalière du noyau (aucun prix ici).": "Daily kernel grid (no pricing here).",
    "Jambes actives de la couverture construite à la main.": "Active legs of the hand-built hedge.",
    "Pénalité sur la taille de chaque position, mesurée en vega. Elle rend le problème bien posé sur les modèles à smile 2D (Heston, Merton, Bates, Heston-Nandi), où les buckets n’ont que quelques directions.": (
        "Penalty on each position's size measured in vega. Keeps the problem well-posed on 2D smile models (Heston, Merton, Bates, Heston-Nandi), where buckets span only a few directions."
    ),
    "Sur un billet à capital protégé plafonné, l’investisseur détient une exposition haussière plafonnée. Le desk est donc vendeur de cette optionnalité et achète des vanilles pour reproduire la hausse encadrée.": (
        "On a capped capital-protected note, the investor holds capped upside participation. The desk is short this optionality and buys vanillas to replicate the capped upside."
    ),
    "Sur un billet à capital protégé plafonné, l’investisseur détient un call spread (achat du call de départ et vente du call plafond). Le desk porte le miroir exact de ce spread : il achète et vend des vanilles pour répliquer ces deux jambes. Selon la pente du smile et la proximité du plafond, le call plafond peut dominer le vega et rendre la note courte en vega (donc le desk net long en vega).": (
        "On a capped capital-protected note, the investor holds a call spread (long starting call and short cap call). "
        "The desk carries the exact mirror of this spread: it buys and sells vanillas to replicate both legs. "
        "Depending on smile slope and proximity to the cap, the cap call can dominate vega and make the note net "
        "short vega (and the desk net long vega)."
    ),
    "Sur un billet à capital protégé sans plafond, l’investisseur détient une exposition haussière illimitée (call financé par le zéro-coupon). Le desk est donc vendeur de cette optionnalité et achète des vanilles pour reproduire la hausse.": (
        "On an uncapped capital-protected note, the investor holds unlimited upside participation (call funded by the zero-coupon bond). The desk is short this optionality and buys vanillas to replicate the upside."
    ),
    "Interpréter le relief 3D et le résiduel": "Reading the 3D relief & residual",
    "En haut, les deux reliefs 3D partagent la même échelle : la note seule à gauche et le résiduel à droite, avec un losange sarcelle sur l’option ajoutée. En bas, la courbe part de 100 % et tend vers 0 % à mesure que le relief s’aplatit.": (
        "Top: both 3D reliefs share the same scale (bare note on the left, residual on the right), with a teal diamond on the added option. Bottom: the curve starts at 100% and trends toward 0% as the relief flattens."
    ),
    "Interpréter la carte K × T": "Reading the K × T map",
    "Les deux cartes 2D partagent une même échelle symétrique autour de zéro (bleu négatif, rouge positif). Un losange noir repère la cellule (K, T) de l’option ajoutée, dont le vega blanchit les zones couvertes sur le panneau de droite.": (
        "Both 2D heatmaps share a symmetric scale centered on zero (blue negative, red positive). A black diamond marks the added option's (K, T) cell, whose vega fades out the covered zones on the right panel."
    ),
    "Sur un billet à capital protégé plafonné, la courbure change autour du strike de départ et du plafond de participation. Des calls placés près de ces deux niveaux reproduisent l’inflexion de la note.": (
        "On a capped capital-protected note, curvature shifts around the starting strike and participation cap. Calls placed near both levels replicate the note's inflection."
    ),
    "Sur un billet à capital protégé sans plafond, la courbure se concentre autour du strike de départ (100 %). Un call placé près de ce niveau reproduit l’inflexion haussière de la note.": (
        "On an uncapped capital-protected note, curvature concentrates around the starting strike (100%). A call placed near that level replicates the note's upside inflection."
    ),
    "En mode variance minimale, la régression ajuste le sous-jacent et les vanilles pour réduire la dispersion globale du P&L sur toute la distribution, sans imposer une tangence locale exacte en S₀ (100 %). Un léger écart de delta au départ est donc normal.": (
        "In minimum-variance mode, regression fits the underlying and vanillas to minimize global P&L dispersion across the full distribution, without enforcing exact local tangency at S₀ (100%). A slight initial delta gap is therefore expected."
    ),
    "En barrière européenne (évaluée uniquement à l’échéance), l’écart reste marqué de part et d’autre de la barrière KI, puis s’efface aux extrêmes où le remboursement devient certain ou linéaire.": (
        "With a European barrier (checked at maturity only), the gap remains marked on both sides of the KI barrier, then fades at the extremes where redemption becomes certain or linear."
    ),
    "L’écart forme un relief autour de la barrière KI (crête juste au bord, vallée plus haut). Sous celle-ci en suivi continu, la barrière s’efface au profit d’un put ATM vendu à 100 %, dont le risque de modèle ne s’éteint vraiment que très bas ou près de l’échéance.": (
        "The gap forms a relief around the KI barrier (ridge right at the edge, valley above). Below it under continuous monitoring, the barrier gives way to a short 100% ATM put whose model risk only vanishes very low or close to maturity."
    ),
    "En barrière européenne à l’échéance, les crêtes longent les barrières KI et coupon sans s’éteindre immédiatement sous la KI en cours de vie, puis la surface s’aplatit au-dessus du rappel anticipé.": (
        "With a European maturity barrier, ridges run along the KI and coupon barriers without immediately fading below KI mid-life, then the surface flattens above the autocall trigger."
    ),
    "Variation instantanée de la position vendeuse du desk (−Δ note) au scénario combiné sélectionné à gauche.": (
        "Instantaneous change of the desk's short note position (-Δ note) at the combined scenario selected on the left."
    ),
    "Contribution instantanée des options et du sous-jacent (+Δ couverture) au scénario combiné.": (
        "Instantaneous contribution of the options and underlying (+Δ hedge) at the combined scenario."
    ),
    "Note seule (vol parallèle)": "Bare note (parallel vol)",
    "Note seule (pente du skew)": "Bare note (skew slope)",
    "Note seule (saut du spot)": "Bare note (spot jump)",
    "Couverture (vol parallèle)": "Hedge (parallel vol)",
    "Couverture (pente du skew)": "Hedge (skew slope)",
    "Couverture (saut du spot)": "Hedge (spot jump)",
    "Net desk (choc dominant)": "Net desk (dominant shock)",
    "Variation instantanée de la position vendeuse du desk (−Δ note) sur le choc isolé dominant.": (
        "Instantaneous change of the desk's short note position (-Δ note) on the dominant isolated shock."
    ),
    "Contribution instantanée des options et du sous-jacent (+Δ couverture) sur ce choc isolé.": (
        "Instantaneous contribution of the options and underlying (+Δ hedge) on that isolated shock."
    ),
    "Résultat net instantané du book couvert (−Δ note + Δ couverture) sur le choc isolé dominant.": (
        "Instantaneous net P&L of the hedged book (-Δ note + Δ hedge) on the dominant isolated shock."
    ),
    "Réduction de l’amplitude (|Note seule| − |Net desk|) sur le choc isolé dominant.": (
        "Magnitude reduction (|Bare note| - |Net desk|) on the dominant isolated shock."
    ),
    "Chaque point place une trajectoire selon le niveau final du sous-jacent : les écarts loin de zéro révèlent les zones où la couverture statique décroche de la note.": (
        "Each dot plots one path against the final underlying level: points far from zero expose where the static hedge decouples from the note."
    ),
    "Valeurs en signe du desk, à paramètres calibrés figés (les cartes KPI en tête incluent la ré-calibration sticky-strike).": (
        "Values in desk sign at fixed calibrated parameters (headline KPI cards include sticky-strike recalibration)."
    ),
    "Valeurs en signe de l’investisseur, à paramètres calibrés figés (les cartes KPI en tête incluent la ré-calibration sticky-strike).": (
        "Values in investor sign at fixed calibrated parameters (headline KPI cards include sticky-strike recalibration)."
    ),
    "Valeurs en signe du desk, à paramètres calibrés figés.": (
        "Values in desk sign at fixed calibrated parameters."
    ),
    "Valeurs en signe de l’investisseur, à paramètres calibrés figés.": (
        "Values in investor sign at fixed calibrated parameters."
    ),
    "Trajectoires (%, log)": "Paths (%, log)",
    "Voir le tableau de risque détaillé": "Show detailed risk table",
    "Voir la décomposition du P&L moyen": "Show mean P&L breakdown",
    "↻ Autre trajectoire": "↻ Another path",
    "Choisissez un type de parcours pour comparer statique et delta-hedging.": (
        "Pick a path scenario to compare static hedging and dynamic delta hedging."
    ),
    "Comprendre le backtest d’une couverture structurée": "Understanding structured-note hedge backtesting",
    "Des Grecs locaux au résultat réalisé": "From local Greeks to realized P&L",
    "Sur un billet à capital protégé, la couverture statique suit la hausse jusqu’à l’échéance sans extinction anticipée. Le backtest teste surtout sa tenue près du strike de départ et du plafond.": (
        "On a capital-protected note, the static hedge tracks upside to maturity with no early call. Backtesting primarily tests how well it holds near the starting strike and cap."
    ),
    "Sur un reverse convertible, il n’y a pas de rappel anticipé mais une falaise brutale à la barrière KI. Le backtest mesure la résistance du book quand le sous-jacent traverse cette barrière.": (
        "On a reverse convertible, there is no early call, but there is a sharp cliff at the KI barrier. Backtesting measures how well the book holds when spot crosses that barrier."
    ),
    "Sur un Phénix autocallable, la date de fin de la note est aléatoire. Le backtest vérifie à la fois l’amortissement des chocs de marché et le risque laissé par les vanilles après un rappel.": (
        "On an autocallable Phoenix, the note's end date is random. Backtesting checks both shock absorption and the risk left by surviving vanillas after an early call."
    ),
    "Les livres comparés": "Books compared",
    "Le même marché rejoue la note seule (non couvert), la couverture statique tenue jusqu’à l’échéance des vanilles, la même couverture débouclée au rappel, puis une version rebalancée en delta sur une trajectoire.": (
        "The same market replays the bare note (unhedged), the static hedge held to vanilla expiry, the same hedge unwound at autocall, and a delta-rebalanced version along a single path."
    ),
    "Lire les trois mesures de risque": "Reading the three risk measures",
    "L’écart type mesure la dispersion habituelle du résultat. La VaR 99 % fixe le seuil de perte dépassé dans 1 % des cas, et la CVaR 99 % donne la perte moyenne dans ce pire centile.": (
        "Standard deviation measures typical P&L spread. 99% VaR sets the loss threshold exceeded in 1% of paths, and 99% CVaR gives the average loss inside that worst 1% tail."
    ),
    "Guide de lecture · Stress combiné 3D (spot × volatilité)": "Reading guide · 3D combined stress (spot × volatility)",
    "Voir la couverture aplatir le relief": "Seeing the hedge flatten the surface",
    "Les deux surfaces 3D partagent exactement la même échelle verticale et les mêmes couleurs (rouge = perte du desk, bleu = gain). Plus le relief de droite s’aplatit autour de 0 % face à la note seule, plus la couverture absorbe les chocs locaux.": (
        "Both 3D surfaces share the exact same vertical scale and color mapping (red = desk loss, blue = gain). The flatter the right-hand surface stays around 0% compared to the bare note, the better the hedge absorbs local shocks."
    ),
    "Lire le gamma et l’effet krach": "Reading gamma and crash risk",
    "Les zones rouges apparaissent lorsque le spot franchit fortement le plancher ou le plafond de participation en même temps qu’un choc de volatilité déforme la convexité des calls.": (
        "Red regions appear when spot moves far past the protection floor or participation cap while a volatility shock reshapes call convexity."
    ),
    "Le coin le plus exigeant est le scénario de krach (spot en forte baisse et volatilité en hausse simultanée) : la note se rapproche de la barrière KI pendant que le gamma et le vanna s’emballent.": (
        "The toughest corner is a market crash (sharp spot drop paired with rising volatility): the note approaches the KI barrier while gamma and vanna surge."
    ),
    "Piloter le point noir depuis la barre latérale": "Driving the black marker from the sidebar",
    "Point clé pour le desk : une couverture neutre en delta et en vega à t = 0 reste exposée aux mouvements combinés extrêmes. Le relief 3D révèle d’un coup d’œil où s’arrête la zone de sécurité locale.": (
        "Key takeaway for the desk: a delta- and vega-neutral hedge at t = 0 remains exposed to extreme joint moves. The 3D relief shows at a glance where the local safety zone ends."
    ),
    "Guide de lecture · Distribution du résultat et risque de queue": "Reading guide · P&L distribution and tail risk",
    "Pourquoi une échelle logarithmique": "Why use a logarithmic scale",
    "Une échelle linéaire écraserait les événements rares contre l’axe horizontal. L’échelle logarithmique rend visibles les queues extrêmes où se jouent la VaR et la CVaR à 99 %.": (
        "A linear scale would squash rare events flat against the horizontal axis. A log scale exposes the extreme tails where 99% VaR and CVaR live."
    ),
    "Effet du rappel et des trois books": "Autocall effect and the three books",
    "Lors d’un rappel anticipé, la note s’éteint mais les vanilles statiques survivent si on ne les revend pas. Le book statique tenu porte alors une position nue qui peut alourdir la VaR 99 %, alors que le débouclage au rappel coupe cette queue.": (
        "On an early call, the note terminates while static vanillas stay alive unless unwound. The held static book then carries a naked position that can inflate 99% VaR, whereas unwinding at call cuts that tail."
    ),
    "Sans rappel anticipé, statique tenu et statique débouclé coïncident exactement. L’écart résiduel vient surtout de la discrétisation des strikes autour du plancher et du plafond.": (
        "With no early call, static held and static unwound coincide exactly. Residual P&L mainly stems from strike discretization around the floor and cap."
    ),
    "Sans rappel anticipé, statique tenu et statique débouclé coïncident. Les pertes de queue se concentrent sur les scénarios où le sous-jacent franchit la barrière KI juste avant l’échéance.": (
        "With no early call, static held and static unwound coincide. Tail losses cluster in scenarios where the underlying crosses the KI barrier shortly before maturity."
    ),
    "Moyenne contre dispersion": "Mean versus spread",
    "Sous le modèle du prix, la prime et les flux espérés se compensent en moyenne. Le coût de demi-fourchette décale légèrement la moyenne à gauche en échange d’un résultat bien moins dispersé.": (
        "Under the pricing model, the upfront premium and expected cash flows offset on average. The half-spread cost nudges the mean slightly left in exchange for much tighter P&L dispersion."
    ),
    "Point clé pour le desk : ne jugez jamais une couverture sur son seul écart type. Comparer les trois books sur la VaR et la CVaR 99 % montre si les pertes extrêmes sont réellement maîtrisées.": (
        "Key takeaway for the desk: never judge a hedge by standard deviation alone. Comparing all three books on 99% VaR and CVaR reveals whether extreme losses are truly controlled."
    ),
    "Guide de lecture · Rejeu d’une trajectoire (statique contre delta)": "Reading guide · Single-path replay (static vs. delta)",
    "Suivre les événements de la note": "Tracking note events",
    "Le panneau supérieur suit le sous-jacent face aux niveaux du term sheet (✓ coupon payé, ✗ manqué, ◆ touche KI, ★ rappel). Le panneau inférieur compare au même instant l’évolution du résultat des trois stratégies.": (
        "The top panel tracks spot against term-sheet levels (✓ coupon paid, ✗ missed, ◆ KI hit, ★ autocall). The bottom panel compares the simultaneous P&L evolution of all three strategies."
    ),
    "Statique contre rebalancé en delta": "Static versus delta-rebalanced",
    "Regardez ce qui se produit juste après une étoile de rappel ★ : la courbe statique continue de dériver avec les vanilles encore vivantes, alors que la courbe statique + delta se fige près de zéro une fois la position débouclée.": (
        "Watch what happens right after an autocall star ★: the static curve keeps drifting with the still-alive vanillas, while the static + delta curve locks near zero once unwound."
    ),
    "Quand le sous-jacent oscille autour du niveau de départ ou du plafond, le rebalancement en delta ajuste en continu le nombre d’actions pour maintenir le résultat net près de l’équilibre.": (
        "As spot oscillates around the starting level or cap, delta rebalancing continuously adjusts the equity position to keep net P&L near break-even."
    ),
    "Après une touche de la barrière KI ◆, le profil de la note change brutalement de régime. Le rebalancement en delta s’adapte au nouveau delta alors que la couverture statique figée décroche.": (
        "After a KI barrier hit ◆, the note's payoff regime shifts abruptly. Delta rebalancing adapts to the new delta while the frozen static hedge drifts away."
    ),
    "Le compromis du rebalancement": "The rebalancing trade-off",
    "Rebalancer en delta rapproche nettement le résultat final de zéro, mais exige des ajustements réguliers en actions. En pratique, le desk arbitre entre erreur de suivi et frais de transaction.": (
        "Delta rebalancing pulls terminal P&L much closer to zero, but requires regular equity adjustments. In practice, the desk balances tracking error against transaction costs."
    ),
    "Point clé pour le desk : la réplication réelle d’une note structurée combine presque toujours des vanilles statiques (pour le vega et le gamma) et un rebalancement dynamique en sous-jacent (pour le delta).": (
        "Key takeaway for the desk: real structured-note replication almost always pairs static vanillas (for vega and gamma) with dynamic underlying rebalancing (for delta)."
    ),
    # --- Theory box titles & full body texts ---
    "Théorie · Décomposition d’une note": "Theory · Note decomposition",
    "Théorie · Pricing par Monte-Carlo": "Theory · Monte-Carlo pricing",
    "Théorie · Réduction de variance": "Theory · Variance reduction",
    "Théorie · Différentiation adjointe (AAD)": "Theory · Adjoint algorithmic differentiation (AAD)",
    "Théorie · Payoffs discontinus et Vibrato": "Theory · Discontinuous payoffs & Vibrato",
    "Théorie · Vegas par bucket": "Theory · Bucketed vegas",
    "Théorie · Optimisation de la couverture par buckets": "Theory · Bucket-matching hedge optimization",
    "Théorie · Réplication statique": "Theory · Static replication",
    "Théorie · Couverture en delta": "Theory · Delta hedging",
    "Théorie · VaR et CVaR": "Theory · VaR & CVaR",
    "Théorie · Risque de modèle": "Theory · Model risk",
    (
        "Une note structurée se lit comme un portefeuille. Une obligation "
        "zéro-coupon rend le capital, des coupons rémunèrent l’investisseur, et "
        "une option qu’il vend finance ces coupons. Pour un reverse convertible à "
        "barrière, l’investisseur est vendeur d’un put down-and-in, et c’est la "
        "prime de ce put qui paie le coupon élevé. Cette décomposition guide "
        "ensuite le pricing et la couverture, brique par brique."
    ): (
        "A structured note reads like a portfolio. A zero-coupon bond repays principal, "
        "coupons compensate the investor, and an option the investor sells funds those coupons. "
        "In a barrier reverse convertible, the investor is short a down-and-in put, and that "
        "put's premium pays for the enhanced coupon. This decomposition then guides both "
        "pricing and hedging, block by block."
    ),
    (
        "Le prix est l’espérance risque-neutre du flux actualisé. Monte-Carlo "
        "l’estime par la moyenne sur $M$ trajectoires simulées. Par le théorème "
        "central limite, l’erreur type décroît en $1/\\sqrt{M}$ : diviser "
        "l’erreur par deux coûte quatre fois plus de trajectoires. Un prix "
        "Monte-Carlo s’affiche donc toujours avec son intervalle de confiance."
    ): (
        "The price is the risk-neutral expectation of discounted cash flows. Monte-Carlo "
        "estimates it as the average across $M$ simulated paths. By the central limit theorem, "
        "the standard error shrinks as $1/\\sqrt{M}$: halving the error requires four times as "
        "many paths. A Monte-Carlo price is therefore always reported with its confidence interval."
    ),
    (
        "Les variables antithétiques apparient chaque trajectoire à son miroir "
        "$-Z$. Elles réduisent la variance quand le payoff est monotone dans les "
        "chocs. Les suites à discrépance faible (Sobol) couvrent l’espace des "
        "chocs plus régulièrement que le hasard pur. Une variable de contrôle "
        "corrige l’estimateur de l’erreur commise sur un produit de prix connu "
        "$C$. Aucune de ces techniques ne change le prix visé, seulement la "
        "largeur de l’intervalle de confiance."
    ): (
        "Antithetic variates pair each path with its mirror $-Z$, reducing variance when the "
        "payoff is monotonic in the shocks. Low-discrepancy sequences (Sobol) cover the shock "
        "space more uniformly than pure pseudo-random draws. A control variate corrects the "
        "estimator using the error made on a benchmark with known price $C$. None of these "
        "techniques changes the target price—only the width of the confidence interval."
    ),
    (
        "La différentiation adjointe parcourt le calcul à l’envers, de la sortie "
        "vers les entrées. Un seul passage arrière fournit toutes les dérivées du "
        "prix, quel que soit le nombre $n$ de paramètres. Son coût reste de "
        "l’ordre de trois à quatre pricings, là où les différences finies "
        "demandent un pricing de plus par paramètre. C’est le même mécanisme que "
        "la rétropropagation des réseaux de neurones."
    ): (
        "Adjoint algorithmic differentiation traverses the computation backward, from output "
        "to inputs. A single reverse pass yields every price derivative regardless of the number "
        "$n$ of parameters. Its cost stays around three to four pricings, whereas finite "
        "differences require an extra pricing per parameter. It is the exact same mechanism as "
        "backpropagation in neural networks."
    ),
    (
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
    ): (
        "A discontinuous payoff, such as a digital option or an autocall trigger, has zero "
        "derivative almost everywhere. The naive pathwise derivative is therefore zero even "
        "though the true delta is not. Smoothing replaces the indicator with a smooth function, "
        "at the cost of bias that grows with the smoothing width. Vibrato keeps pathwise "
        "differentiation up to $T-\\Delta t$, then handles the final step—conditionally Gaussian "
        "given the past—via the likelihood-ratio method, differentiating the transition density "
        "$p_\\theta$ rather than the payoff to obtain an unbiased estimator. For a digital call, "
        "the conditional expectation is $\\Phi(d)$ in closed form, illustrating why conditioning "
        "on the final step eliminates discontinuity noise."
    ),
    (
        "Un vega unique suppose que toute la surface de volatilité bouge d’un "
        "bloc. Les vegas par bucket mesurent la sensibilité du prix à chaque "
        "point $(K_i, T_j)$ de la surface. Sous Heston, ils passent par la "
        "calibration, par différentiation implicite, et ne vivent donc que dans "
        "cinq directions au plus, une par paramètre du modèle. Couvrir bucket "
        "par bucket revient à choisir des vanilles dont les vegas compensent "
        "ceux de la note."
    ): (
        "A single parallel vega assumes the entire volatility surface shifts as one block. "
        "Bucketed vegas measure price sensitivity to each individual surface quote $(K_i, T_j)$. "
        "Under Heston, they pass through calibration via implicit differentiation and therefore "
        "span at most five directions—one per model parameter. Bucket hedging consists of picking "
        "vanillas whose bucketed vegas offset those of the note."
    ),
    (
        "Les prix des vanilles d’échéance $T$ fixent la densité risque-neutre "
        "$q_T$ de $S_T$. Tout payoff européen se réplique donc par un "
        "portefeuille statique de calls et de puts. Pour une option à barrière, "
        "Derman, Ergener et Kani choisissent des vanilles qui annulent la valeur "
        "du portefeuille sur la barrière, à une série de dates. Plus on ajoute "
        "de vanilles, plus l’erreur sur la barrière diminue, sans aucun "
        "rebalancement."
    ): (
        "Vanilla option prices at maturity $T$ determine the risk-neutral density $q_T$ of $S_T$. "
        "Any European payoff can therefore be replicated by a static portfolio of calls and puts. "
        "For a barrier option, Derman, Ergener, and Kani select vanillas that zero out the "
        "portfolio value along the barrier across a grid of dates. Adding more vanillas reduces "
        "the barrier error without any dynamic rebalancing."
    ),
    (
        "Le vendeur d’une option la réplique en détenant delta actions, "
        "rebalancées à dates discrètes. Ici $\\Gamma > 0$ est le gamma de "
        "l’option vendue, et le vendeur est donc court en gamma. Entre deux "
        "dates, il gagne quand la volatilité réalisée $\\hat\\sigma$ reste sous "
        "la volatilité implicite $\\sigma$ encaissée dans la prime, et il perd "
        "dans le cas contraire. Rebalancer plus souvent réduit la dispersion "
        "de ce P&L, mais chaque transaction coûte une demi-fourchette. Le bon "
        "réglage est donc un compromis entre fréquence et frottements."
    ): (
        "An option seller replicates the option by holding delta shares, rebalanced at discrete "
        "intervals. Here $\\Gamma > 0$ is the sold option's gamma, so the seller is short gamma. "
        "Between rebalances, the seller gains when realized volatility $\\hat\\sigma$ stays below "
        "the implied volatility $\\sigma$ collected in the premium, and loses otherwise. "
        "Rebalancing more frequently reduces P&L dispersion, but every trade pays a half-spread: "
        "the optimal cadence balances dispersion against transaction friction."
    ),
    (
        "La VaR à 99 % est la perte que le book ne dépasse que dans 1 % des "
        "scénarios. Elle ne dit rien de la taille des pertes au-delà de ce "
        "seuil. La CVaR, ou expected shortfall, fait la moyenne de ces pertes "
        "extrêmes, et c’est une mesure de risque cohérente. Sur un book couvert, "
        "les deux se lisent sur la distribution du P&L résiduel."
    ): (
        "99% VaR is the loss exceeded in only 1% of scenarios. It says nothing about the size "
        "of losses beyond that threshold. CVaR (expected shortfall) averages those tail losses "
        "and is a coherent risk measure. On a hedged book, both are read from the residual P&L "
        "distribution."
    ),
    (
        "Les prix des vanilles ne fixent que la loi de $S_T$ échéance par "
        "échéance. Une note path-dependent dépend de la loi jointe de toute la "
        "trajectoire, que deux modèles calibrés peuvent décrire différemment. "
        "La matrice de risque de modèle croise le modèle qui construit la "
        "couverture et le modèle qui rejoue le marché. Une couverture optimale "
        "sous un modèle ne l’est plus nécessairement sous un autre."
    ): (
        "Vanilla prices only fix the marginal distribution of $S_T$ maturity by maturity. A "
        "path-dependent note depends on the joint distribution of the entire trajectory, which "
        "two calibrated models may describe differently. The model-risk matrix crosses the hedge "
        "build model with the market replay model: a hedge optimal under one model is not "
        "necessarily optimal under another."
    ),
    # --- TermSheet validation errors (static) ---
    "Le nominal doit être strictement positif.": "Notional must be strictly positive.",
    "La maturité doit durer au moins un mois pour comporter une date d’observation.": (
        "Maturity must be at least one month to include an observation date."
    ),
    "La barrière KI doit être comprise entre 0 % (exclu) et 100 %.": (
        "KI barrier must lie between 0% (exclusive) and 100%."
    ),
    "Le taux de coupon doit être un nombre positif ou nul.": (
        "Coupon rate must be a non-negative number."
    ),
    "Le taux de participation ne peut pas être négatif.": (
        "Participation rate cannot be negative."
    ),
    "Le plafond doit dépasser 100 % du niveau initial, sinon la participation n’a aucun effet.": (
        "Cap must exceed 100% of the initial level; otherwise participation has no effect."
    ),
    "La note à capital protégé ne verse pas de coupon à ajuster.": (
        "Capital-protected notes pay no coupon to solve for."
    ),
    "Au moins deux modèles sont nécessaires pour l’attribution.": (
        "At least two models are required for attribution."
    ),
    # --- Harmonization: stepper aria-label, sidebar cards, active note & Book rejoué ---
    "Note et modèle d’aperçu": "Note & preview model",
    "Clauses du term sheet": "Term-sheet clauses",
    "Financement et marge": "Funding & margin",
    "Indice AR et décrément": "AR index & decrement",
    "Modèles et Monte-Carlo": "Models & Monte Carlo",
    "Modèle des sensibilités": "Sensitivities model",
    "Se règle dans l’onglet « Structurer ».": 'Configured in the "Structure" tab.',
    "Manuel": "Manual",
    "Variance min.": "Min. variance",
    "Sans option : seul le sous-jacent couvre le delta.": (
        "No options: only the underlying hedges delta."
    ),
    "Note nue : aucune couverture active.": "Unhedged note: no active hedge.",
    # --- Harmonization: Tab 1, 2, 3, 5 section headers, controls & expanders ---
    "Relief 3D de la note · Valeur et structuration": (
        "3D note relief · Value & structuring"
    ),
    "⚙️ Paramètres d’affichage 3D": "⚙️ 3D display settings",
    "Surface 3D affichée": "Displayed 3D surface",
    "Valeur V(S, τ)": "Value V(S, τ)",
    "Compromis de structuration": "Structuring trade-off",
    "Valeur V(S, τ) selon le spot et le temps restant par défaut, ou compromis de structuration 3D entre deux clauses du term sheet.": (
        "Note value V(S, τ) by spot and time remaining by default, or 3D structuring trade-off between two term-sheet clauses."
    ),
    "Vue des trajectoires": "Path view",
    "Trajectoires types": "Typical paths",
    "Faisceau de N chemins": "Fan of N paths",
    "Payoffs simulés et profil": "Simulated payoffs & profile",
    "Trajectoires types animées par défaut, faisceau des N chemins simulés, ou nuage des payoffs sur le profil de remboursement.": (
        "Animated typical paths by default, fan of N simulated paths, or payoff scatter overlaid on the redemption profile."
    ),
    "Les quatre vues ci-dessous reprennent ces issues avec les mêmes couleurs.": (
        "All four views below reuse these outcomes with the same color key."
    ),
    "Trajectoires types animées par défaut, faisceau des N chemins simulés, nuage des payoffs sur le profil, ou probabilités de chaque issue (rappel, pair, perte).": (
        "Animated typical paths by default, fan of N simulated paths, payoff scatter over the profile, or probabilities of each outcome (call, par, loss)."
    ),
    "Anatomie et valeur de la note": "Note anatomy & value",
    "⚙️ Paramètres d’affichage de la décomposition": "⚙️ Decomposition display settings",
    "Vue de la décomposition": "Decomposition view",
    "Équation en briques": "Building-block equation",
    "Balance financement": "Funding balance",
    "Équation visuelle en trois briques par défaut, cascade émetteur désagrégée, ou balance sources et emplois à t = 0.": (
        "Three-block visual equation by default, disaggregated issuer cascade, or t = 0 funding balance (sources vs. uses)."
    ),
    "Équation visuelle en trois briques par défaut, cascade émetteur désagrégée, ou balance sources et emplois, toutes animées dans le temps selon le scénario choisi.": (
        "Three-block visual equation by default, disaggregated issuer cascade, or funding balance (sources vs. uses), all animated over time under the chosen scenario."
    ),
    "État acquis en cours de vie, adapté au type de note et au suivi de barrière.": (
        "Acquired mid-life state adapted to the note kind and barrier monitoring."
    ),
    "Spot courant Sₜ (% de S₀)": "Current spot Sₜ (% of S₀)",
    "Niveau de spot retenu pour la cascade, la balance et les valeurs d’en-tête (sans recalcul Monte-Carlo).": (
        "Spot level used for the cascade, balance, and header readouts (no Monte Carlo recomputation)."
    ),
    "Spot courant S<sub>t</sub>/S<sub>0</sub> (% du spot initial)": (
        "Current spot S<sub>t</sub>/S<sub>0</sub> (% of initial spot)"
    ),
    "Valeur à l’instant t (% du nominal)": "Value at time t (% of notional)",
    "Zone KI<br>exclue": "Excluded<br>KI zone",
    "Note assemblée": "Assembled note",
    "Note à t": "Note at t",
    "Note à Sₜ": "Note at Sₜ",
    "Zéro-coupon à Sₜ": "Zero-coupon at Sₜ",
    "Options à Sₜ": "Options at Sₜ",
    "Call à Sₜ": "Call at Sₜ",
    "Briques à Sₜ": "Blocks at Sₜ",
    "Payoff à l’échéance": "Payoff at maturity",
    "Échéance": "Maturity",
    "Coupons restants": "Remaining coupons",
    "Coupons conditionnels": "Conditional coupons",
    "Écart<br>au pair": "Gap to<br>par",
    "3. Écart au pair": "3. Gap to par",
    "Nominal (pair)": "Par (notional)",
    "Financement restant": "Remaining funding",
    "Valeur estimée (mark-to-market)": "Estimated value (mark-to-market)",
    "Marge émetteur à t = 0": "Issuer margin at t = 0",
    "Zéro-coupon (% du nominal)": "Zero-coupon (% of notional)",
    "Put down-and-in vendu (% du nominal)": "Short down-and-in put (% of notional)",
    "Put KI à maturité vendu (% du nominal)": "Short maturity-barrier KI put (% of notional)",
    "Rappel anticipé (capital) (% du nominal)": "Early autocall (principal) (% of notional)",
    "Call ATM acheté (% du nominal)": "Long ATM call (% of notional)",
    "Call au plafond vendu (% du nominal)": "Short cap call (% of notional)",
    "Coupons (% du nominal)": "Coupons (% of notional)",
    "Coût de réplication (% du nominal)": "Replication cost (% of notional)",
    "Financement (% du nominal)": "Funding (% of notional)",
    "Écart au pair (% du nominal)": "Gap to par (% of notional)",
    # --- Anatomy & funding-balance chart labels & tables ---
    "1. Obligation zéro-coupon": "1. Zero-coupon bond",
    "2. Dérivés et coupons": "2. Derivatives & coupons",
    "2. Put vendu et coupons": "2. Short put & coupons",
    "2. Call spread": "2. Call spread",
    "2. Call acheté": "2. Long call",
    "3. Note assemblée": "3. Assembled note",
    "Profil à maturité et valeur t = 0 (% du nominal)": (
        "Maturity payoff & t = 0 value (% of notional)"
    ),
    "Équilibre sources et emplois à t = 0 (% du nominal)": (
        "Sources vs. uses balance at t = 0 (% of notional)"
    ),
    "Ce qui finance": "Funding sources",
    "(sources)": "(inflows)",
    "Ce qui est financé": "Funded uses",
    "(emplois)": "(outflows)",
    "Obligation + Put + Coupons = Phénix": "Bond + Put + Coupons = Phoenix",
    "Obligation + Put + Coupons = Note": "Bond + Put + Coupons = Note",
    "Obligation + Call spread = Note protégée": "Bond + Call spread = Protected note",
    "Obligation + Call acheté = Note protégée": "Bond + Long call = Protected note",
    "Payoff à maturité (% du nominal)": "Maturity payoff (% of notional)",
    "Rôle": "Role",
    "Valeur t = 0 (% du nominal)": "t = 0 value (% of notional)",
    "Côté": "Side",
    "Poste": "Item",
    "Côté du bilan de structuration": "Structuring balance side",
    "Ce qui finance<br>(sources)": "Funding sources<br>(inflows)",
    "Ce qui est financé<br>(emplois)": "Funded uses<br>(outflows)",
    "Sources (ce qui finance)": "Sources (inflows)",
    "Emplois (ce qui est financé)": "Uses (outflows)",
    "Rappel<br>anticipé": "Early<br>call",
    "Put KI<br>vendu": "Short<br>KI put",
    "Call<br>acheté": "Long<br>call",
    "Call plafond<br>vendu": "Short<br>cap call",
    "Rappel anticipé (capital)": "Early autocall (principal)",
    "Put down-and-in vendu": "Short down-and-in put",
    "Put KI à maturité vendu": "Short maturity-barrier KI put",
    "Call ATM acheté": "Long ATM call",
    "Call au plafond vendu": "Short cap call",
    "Call plafond vendu": "Short cap call",
    "Plafond vendu": "Short cap",
    "Call spread net": "Net call spread",
    "Note protégée": "Protected note",
    "Put KI vendu": "Short KI put",
    "Put KI vendu (si touchée)": "Short KI put (if breached)",
    "Put KI vendu (à maturité)": "Short KI put (at maturity)",
    "Coupons fixes": "Fixed coupons",
    "Coupons cumulés (si versés)": "Cumulative coupons (if paid)",
    "Note, sans touche": "Note, intact barrier",
    "Note, barrière touchée": "Note, breached barrier",
    "Note (barrière à maturité)": "Note (maturity barrier)",
    "À maturité": "At maturity",
    "Barrière touchée": "Barrier breached",
    "Achetée (plancher capital)": "Long (principal floor)",
    "Achetée (rembourse le pair)": "Long (repays par)",
    "Avance de remboursement": "Early redemption pull-forward",
    "Vendue (finance le coupon)": "Short (funds coupons)",
    "Achetée (participation)": "Long (upside participation)",
    "Vendue (finance la hausse)": "Short (funds upside)",
    "Reçus par l’investisseur": "Paid to investor",
    "Sous-total sans risque": "Risk-free subtotal",
    "Actualisation au taux banque": "Bank funding discounting",
    "Valeur économique à t = 0": "Economic value at t = 0",
    "Distribution, couverture et profit": "Distribution, hedging & profit",
    "Payé par l’investisseur": "Paid by investor",
    "Prix d’émission payé": "Issue price paid",
    "payé": "paid",
    "zéro-coupon": "zero-coupon",
    "Call ATM": "ATM call",
    "acheté": "long",
    "Déficit émetteur": "Issuer deficit",
    "Coût de financement": "Funding cost",
    "Les trois vues ci-dessous reprennent ces issues avec les mêmes couleurs.": (
        "All three views below reuse these outcomes with the same color key."
    ),
    "Ajuste la transparence des courbes simulées (100 % = réglage automatique).": (
        "Adjusts simulated path opacity (100% = automatic default)."
    ),
    "Valeur en briques et issues de la note": "Building blocks & note outcomes",
    "⚙️ Paramètres d’affichage de la valeur": "⚙️ Value display settings",
    "Vue valeur et issues": "Value & outcomes view",
    "Cascade émetteur": "Issuer cascade",
    "Probabilités d’issues": "Outcome probabilities",
    "Cascade émetteur (décomposition en briques) par défaut, ou probabilités d’issues pour l’investisseur.": (
        "Issuer building-block cascade by default, or investor outcome probabilities."
    ),
    "Fondements théoriques de la structuration": (
        "Theoretical foundations of structuring"
    ),
    "Fondements théoriques du pricing": "Theoretical foundations of pricing",
    "Mesurer les sensibilités de la note": "Measure note sensitivities",
    "Vega par bucket et choc de barrière": "Bucketed vega & barrier shock",
    "Choc sur le term sheet": "Term-sheet shock",
    "Vol forward": "Forward vol",
    "Pas de choc valide sur ce term sheet.": "No valid shock on this term sheet.",
    "Relief 3D pour la forme, carte pour lire chaque cotation, ou choc sur le term sheet pour voir le déplacement du vega par strike.": (
        "3D relief for overall shape, 2D map to read each quote, or term-sheet shock to see vega shift by strike."
    ),
    "Fondements théoriques de la mesure": "Theoretical foundations of measurement",
    "Le calcul produit les cinq Greeks locaux, le relief 3D animé des sensibilités, les buckets de vega K × T (transmis à l’onglet Couvrir) et la surface de volatilité implicite. Le jacobien de calibration est mis en cache dès le premier lancement.": (
        "Computes the five local Greeks, the animated 3D sensitivity relief, K × T bucketed vegas (passed to the Hedge tab), and the implied volatility surface. The calibration Jacobian is cached on the first run."
    ),
    "Voir les données et tableaux détaillés": "View data & detailed tables",
    "Données de la vue": "Active view data",
    "Tableau de risque détaillé": "Detailed risk table",
    "Décomposition du P&L moyen": "Mean P&L breakdown",
    "Fondements théoriques du backtest": "Theoretical foundations of backtesting",
    # --- Harmonization: Tab 1 Structurer pedagogy cards ---
    "Comprendre la structuration d’une note": "Understanding note structuring",
    "Architecture du billet": "Note architecture",
    "Un zéro-coupon garantit le plancher de capital à l’échéance, et le budget restant achète une option haussière plafonnée qui délivre la participation.": (
        "A zero-coupon bond guarantees the principal floor at maturity, and the remaining budget buys a capped upside call delivering participation."
    ),
    "Un zéro-coupon garantit le plancher de capital à l’échéance, et le budget restant achète un call haussier sans plafond qui délivre la participation.": (
        "A zero-coupon bond guarantees the principal floor at maturity, and the remaining budget buys an uncapped upside call delivering participation."
    ),
    "Un zéro-coupon assure le nominal en l’absence de crise, tandis que l’investisseur vend un put down-and-in sur la barrière KI pour financer un coupon fixe élevé.": (
        "A zero-coupon bond secures par outside a crash, while the investor sells a down-and-in put at the KI barrier to fund a high fixed coupon."
    ),
    "Un zéro-coupon assure le nominal en l’absence de crise, tandis que l’investisseur vend un put à barrière européenne sur la barrière KI pour financer un coupon fixe élevé.": (
        "A zero-coupon bond secures par outside a crash, while the investor sells a European barrier put at the KI barrier to fund a high fixed coupon."
    ),
    "La note combine une obligation, des coupons conditionnels avec rappel anticipé (autocall) et un put down-and-in vendu par l’investisseur sous la barrière KI.": (
        "The note combines a bond, conditional coupons with early autocall, and a down-and-in put sold by the investor below the KI barrier."
    ),
    "La note combine une obligation, des coupons conditionnels avec rappel anticipé (autocall) et un put à barrière européenne vendu par l’investisseur sous la barrière KI à l’échéance.": (
        "The note combines a bond, conditional coupons with early autocall, and a European barrier put sold by the investor below the KI barrier at maturity."
    ),
    "Double lecture émetteur et investisseur": "Dual issuer & investor lens",
    "L’investisseur regarde sa durée de vie espérée, son rendement et sa probabilité de perte en capital. L’émetteur compare le prix d’émission (100 %) à la valeur estimée pour calibrer sa marge.": (
        "The investor checks expected life, yield, and capital-loss probability. The issuer compares the issue price (100%) against estimated value to set its margin."
    ),
    "Un term sheet qui pilote toute la chaîne": "One term sheet drives the whole chain",
    "Chaque réglage du panneau gauche met à jour la fiche produit partagée par Pricer, Mesurer, Couvrir et Backtester. Le modèle d’aperçu choisi ici n’invalide jamais les étapes suivantes.": (
        "Every control in the left panel updates the product term sheet shared by Price, Measure, Hedge, and Backtest. Changing the preview model here never invalidates downstream stages."
    ),
    "Guide de lecture · Relief 3D et compromis de structuration": (
        "Reading guide · 3D relief & structuring trade-off"
    ),
    "Lire la surface V(S, τ)": "Reading the V(S, τ) surface",
    "Loin de l’échéance, la valeur repose sur le plancher actualisé du zéro-coupon. Quand le temps restant τ tend vers zéro, la surface épouse le coude de départ puis le plafond de participation.": (
        "Far from maturity, value rests on the discounted zero-coupon floor. As remaining time τ shrinks to zero, the surface converges to the strike kink and participation cap."
    ),
    "Loin de l’échéance, la valeur repose sur le plancher actualisé du zéro-coupon. Quand le temps restant τ tend vers zéro, la surface épouse le coude de départ en S₀ puis suit la pente de participation.": (
        "Far from maturity, value rests on the discounted zero-coupon floor. As remaining time τ shrinks to zero, the surface converges to the strike kink at S₀ and follows the participation slope."
    ),
    "L’obligation assure le pair sans crise, tandis que le put à barrière européenne vendu (en rouge) retire de la valeur à la note et finance directement les coupons fixes (en bleu).": (
        "The bond secures par outside a crash, while the short European barrier put (red) subtracts value from the note and directly funds the fixed coupons (blue)."
    ),
    "Séparer le put à barrière européenne vendu (rouge) de l’avance liée au rappel anticipé (bleu) clarifie les signes : le rappel est positif car le capital est rendu plus tôt, tandis que les coupons futurs perdus sont déjà retranchés dans la brique Coupons.": (
        "Separating the short European barrier put (red) from the early-call capital advance (blue) clarifies the signs: early call is positive because principal is returned sooner, while foregone future coupons are already deducted in the Coupons brick."
    ),
    "Plus le temps restant τ se réduit, plus la transition autour de la barrière KI se transforme en falaise verticale. C’est cette zone qui concentre le delta et le gamma extrêmes du desk.": (
        "As remaining time τ shrinks, the transition around the KI barrier steepens into a vertical cliff. That zone concentrates the desk's extreme delta and gamma."
    ),
    "Explorer le compromis de structuration": "Exploring the structuring trade-off",
    "Dans les paramètres d’affichage, la vue Compromis 3D fait varier deux clauses du term sheet à la fois pour visualiser l’arbitrage direct entre protection du capital, marge émetteur et coupon.": (
        "In display settings, the Structuring trade-off view varies two term-sheet clauses simultaneously to visualize the direct trade-off between capital protection, issuer margin, and coupon."
    ),
    "Relier relief 3D et courbes de niveau": "Linking 3D relief and contour map",
    "Le relief de gauche donne l’intuition géométrique des zones pentues et la carte de droite permet une lecture chiffrée sans perspective. Les deux panneaux partagent exactement la même échelle.": (
        "The left 3D relief builds geometric intuition for steep zones while the right contour map enables distortion-free numeric readings on the exact same color scale."
    ),
    "Point clé pour le structureur : toute protection supplémentaire (barrière plus basse, capital garanti) réduit la prime optionnelle disponible et abaisse mécaniquement le coupon ou la participation finançable.": (
        "Key takeaway for the structurer: any extra capital protection (lower KI barrier or principal guarantee) reduces available option premium and mechanically lowers the fundable coupon or participation."
    ),
    "Guide de lecture · Comment vit la note au fil du temps": (
        "Reading guide · How the note lives over time"
    ),
    "Dépendance au chemin": "Path dependency",
    "Un Phénix dépend de toute la trajectoire et non du seul niveau final. Un franchissement précoce du seuil de rappel éteint la note avant même que la barrière KI ne puisse jouer.": (
        "A Phoenix depends on the entire path, not just the terminal spot. Crossing the autocall trigger early terminates the note before the KI barrier can ever matter."
    ),
    "Sans rappel anticipé, la note vit jusqu’à l’échéance. Ce qui décide du capital remboursé est la touche éventuelle de la barrière KI en cours de vie combinée au niveau final.": (
        "With no early autocall, the note lives to maturity. Principal repayment depends on whether the KI barrier was breached during life combined with the terminal spot."
    ),
    "Sans rappel anticipé et avec une barrière KI européenne, seule la clôture à l’échéance décide du capital remboursé. Les passages sous la barrière en cours de vie n’ont aucun effet.": (
        "With no early autocall and a European KI barrier, only the closing level at maturity determines repaid principal. Dips below the barrier during life have no effect."
    ),
    "Sur un billet à capital protégé, la trajectoire intermédiaire ne met jamais le capital en danger. Seule la hausse finale au-dessus de S₀, jusqu’au plafond éventuel, détermine le gain.": (
        "On a capital-protected note, the intermediate path never puts principal at risk. Only terminal upside above S₀, up to any cap, determines the payoff."
    ),
    "Quatre angles dans un seul graphique": "Four angles in one chart",
    "Les boutons au-dessus du graphique passent des trajectoires types animées au faisceau des N notes simulées, au nuage des payoffs puis aux probabilités d’issues par date de rappel et à l’échéance.": (
        "The buttons above the chart switch from animated typical paths to the N-path fan, the payoff scatter, and outcome probabilities by call date and maturity."
    ),
    "Guide de lecture · Anatomie en briques, cascade et financement": (
        "Reading guide · Building-block anatomy, cascade & funding"
    ),
    "Lire l’équation Obligation + Options = Note": (
        "Reading the Bond + Options = Note equation"
    ),
    "Le zéro-coupon garantit le plancher de capital et le budget restant achète le call à la monnaie. Si un plafond existe, vendre le call au plafond réduit ce coût et permet d’augmenter la participation.": (
        "The zero-coupon guarantees the principal floor and the remaining budget buys the ATM call. When capped, selling the cap call lowers that cost and boosts participation."
    ),
    "L’obligation assure le pair sans crise, tandis que le put down-and-in vendu (en rouge) retire de la valeur à la note et finance directement les coupons fixes (en bleu).": (
        "The bond secures par outside a crash, while the short down-and-in put (red) removes value from the note and directly funds the fixed coupons (blue)."
    ),
    "Séparer le put down-and-in vendu (rouge) de l’avance liée au rappel anticipé (bleu) évite toute confusion sur le signe des options et montre ce qui finance réellement les coupons.": (
        "Separating the short down-and-in put (red) from the early-call pull-forward (blue) avoids sign confusion on options and shows what truly funds the coupons."
    ),
    "Trois lectures de la décomposition": "Three views of the decomposition",
    "Les boutons au-dessus du graphique passent de l’équation en briques (payoff et valeur à t = 0) à la cascade émetteur désagrégée, puis à la balance sources et emplois.": (
        "The buttons above the chart switch from the building-block equation (maturity payoff and t = 0 value) to the disaggregated issuer cascade and the funding balance (sources vs. uses)."
    ),
    "Trois lectures animées dans le temps": "Three time-animated views",
    "Les boutons au-dessus passent de l’équation en briques à la cascade émetteur puis à la balance sources et emplois. Le scénario d’état, le spot courant Sₜ et le curseur de temps montrent chaque brique converger vers son payoff à l’échéance.": (
        "The buttons above switch from the building-block equation to the issuer cascade and the funding balance (sources vs. uses). The state scenario, current spot Sₜ, and time slider show every block converging to its maturity payoff."
    ),
    "Trois angles dans un seul graphique": "Three angles in one chart",
    "Les boutons au-dessus du graphique passent des trajectoires types animées au faisceau des N notes simulées, puis au nuage des payoffs superposé à la décomposition obligation plus options.": (
        "The buttons above the chart switch from animated typical paths to the fan of N simulated paths, then to the payoff scatter overlaid on the bond-plus-options decomposition."
    ),
    "Précaution sur la mesure risque neutre": "Risk-neutral measure caveat",
    "Les trajectoires sont tirées sous la mesure Q (dérive au taux sans risque) qui sert au pricing. Elles reflètent le coût de réplication du desk, pas une prévision de rendement historique.": (
        "Paths are drawn under the pricing measure Q (drifting at the risk-free rate). They reflect desk replication cost rather than a real-world return forecast."
    ),
    "Point clé pour le structureur : suivez une trajectoire type avant d’ouvrir le faisceau de N chemins. Comprendre quand un coupon tombe ou quand une barrière s’active explique ensuite toute la forme des Greeks.": (
        "Key takeaway for the structurer: follow a typical path before opening the N-path fan. Seeing when coupons fall or barriers trigger explains the shape of all downstream Greeks."
    ),
    "Guide de lecture · Valeur en briques, financement et issues": (
        "Reading guide · Building blocks, funding & outcomes"
    ),
    "De la somme des briques au prix d’émission": (
        "From building blocks to issue price"
    ),
    "La brique Options est positive car l’investisseur achète la hausse plafonnée. L’écart entre la valeur estimée et 100 % représente la marge qui rémunère distribution et couverture.": (
        "The Options block is positive because the investor buys capped upside. The gap between estimated value and 100% is the margin paying for distribution and hedging."
    ),
    "La brique Options est généralement négative car l’investisseur vend le put barrière dont la prime finance les coupons. L’écart entre valeur estimée et 100 % constitue la marge brute de l’émetteur.": (
        "The Options block is usually negative because the investor sells the barrier put whose premium funds coupons. The gap between estimated value and 100% is the issuer's gross margin."
    ),
    "Effet du financement émetteur": "Issuer funding effect",
    "Une note structurée est une dette de la banque. Actualiser ses flux au taux de financement (taux sans risque + spread) abaisse la valeur estimée sous le coût de réplication sans risque.": (
        "A structured note is bank debt. Discounting its cash flows at the issuer funding rate (risk-free + spread) lowers estimated value below risk-free replication cost."
    ),
    "Basculer vers les probabilités d’issues": "Switching to outcome probabilities",
    "Les paramètres d’affichage affichent la répartition exacte des dates de rappel, du remboursement au pair et des scénarios de perte en capital pour lire le profil investisseur.": (
        "Display settings reveal the exact distribution across call dates, par redemption, and capital-loss scenarios to read the investor profile."
    ),
    "Point clé pour le structureur : le bouton Appliquer ce coupon dans le panneau gauche résout le taux qui cale exactement la marge émetteur visée pour le spread de financement retenu.": (
        "Key takeaway for the structurer: the Apply this coupon button in the left panel solves for the rate that hits the exact target issuer margin at the chosen funding spread."
    ),
    # --- Harmonization: Tab 2 Pricer pedagogy cards ---
    "Comprendre le pricing multi-modèles et le risque de modèle": (
        "Understanding multi-model pricing & model risk"
    ),
    "Même marché, dynamiques différentes": "Same market, different dynamics",
    "Incertitude numérique contre risque de modèle": (
        "Numerical noise vs. model risk"
    ),
    "Chaque prix s’affiche avec son intervalle de confiance à 95 %. Un écart qui dépasse largement 2 erreurs types combinées signale un vrai risque de modèle et non du bruit Monte-Carlo.": (
        "Every price is reported with its 95% confidence interval. A spread well beyond 2 combined standard errors signals genuine model risk rather than Monte Carlo noise."
    ),
    "Accélérer la convergence": "Accelerating convergence",
    "Les options du panneau gauche (antithétiques, Sobol, variable de contrôle) resserrent l’intervalle de confiance sans jamais déplacer la vraie valeur espérée de la note.": (
        "Left-panel controls (antithetics, Sobol, control variate) tighten the confidence interval without shifting the note's true expected value."
    ),
    "Guide de lecture · Surface 3D de risque de modèle ΔV(S, τ)": (
        "Reading guide · 3D model-risk surface ΔV(S, τ)"
    ),
    "Rouge : le modèle B cote au-dessus de A. Bleu : B cote en dessous. Grâce aux tirages communs (CRN), chaque relief mesure la dynamique des modèles et s’efface dès que le payoff devient linéaire ou certain.": (
        "Red: model B quotes above A. Blue: B quotes below. Thanks to common random numbers (CRN), every ridge measures model dynamics and vanishes once the payoff becomes linear or certain."
    ),
    "Comparer les familles de modèles": "Comparing model families",
    "Bates − Heston reste plat sur ce marché synthétique (même dynamique sans sauts). À l’inverse, opposer GBM à Heston isole le skew, Merton isole les sauts à courte maturité, et les GARCH testent la variance initiale et sa persistance.": (
        "Bates − Heston stays flat on this synthetic market (same dynamics with no jumps). Conversely, contrasting GBM with Heston isolates skew, Merton isolates short-maturity jumps, and GARCH tests initial variance and persistence."
    ),
    "Pourquoi une crête longe la barrière KI": (
        "Why a ridge runs along the KI barrier"
    ),
    "Loin au-dessus de la barrière, le skew négatif (volatilité plus forte à la baisse) renchérit le put vendu et creuse une vallée bleue. Juste au bord de la barrière, le signe s’inverse en crête rouge : les scénarios calmes ou un rebond apaisé sauvent la note, surtout sous Merton (diffusion calme entre sauts rares).": (
        "Far above the barrier, negative skew (higher downside volatility) makes the short put pricier and carves a blue valley. Right at the barrier edge, the sign flips into a red ridge: calm regimes or a lower-vol rebound save the note, especially under Merton (calm diffusion between rare jumps)."
    ),
    "Pourquoi la surface s’aplatit à zéro": "Why the surface flattens to zero",
    "Sous la barrière KI en suivi continu, la perte est actée et le billet devient linéaire en S. Par propriété de martingale, tous les modèles donnent la même valeur actualisée et l’écart retombe à zéro.": (
        "Below the KI barrier under continuous monitoring, the loss is locked in and the note becomes linear in S. By the martingale property, all models give the same discounted value and the spread drops to zero."
    ),
    "Sous la barrière KI en suivi continu, le billet devient linéaire et tous les modèles s’accordent sur sa valeur actualisée. Très au-dessus du rappel anticipé, la sortie au pair devient presque certaine et l’écart retombe aussi à zéro.": (
        "Below the KI barrier under continuous monitoring, the note becomes linear and all models agree on its discounted value. Far above the autocall trigger, par redemption becomes nearly certain and the spread also drops to zero."
    ),
    "Même sous la barrière KI en suivi continu, la note ne devient pas linéaire : le put ATM activé à 100 % et les chances de rebond vers les coupons ou le rappel maintiennent un écart entre modèles. Le relief ne s’efface vraiment que très bas (rebond improbable) ou très au-dessus du rappel anticipé (sortie au pair quasi certaine).": (
        "Even below the KI barrier under continuous monitoring, the note does not become linear: the knocked-in ATM put at 100% and rebound odds toward coupons or autocall sustain model differences. The relief only truly fades very deep below KI (rebound unlikely) or far above the autocall trigger (par redemption nearly certain)."
    ),
    "Vallée sous S₀, crête près du plafond": "Valley below S₀, ridge near the cap",
    "Un billet plafonné combine un call acheté à S₀ et un call vendu au plafond. Comme le skew négatif abaisse la volatilité implicite des strikes hauts, le call acheté vaut moins sous S₀ (vallée bleue) tandis que le plafond vendu coûte moins cher près du cap (crête rouge).": (
        "A capped note combines a long call at S₀ and a short call at the cap. Because negative skew lowers implied volatility at high strikes, the long call is worth less below S₀ (blue valley) while the short cap costs less near the cap (red ridge)."
    ),
    "Effet du skew autour du fixing S₀": "Skew effect around the S₀ fixing",
    "Sans barrière ni plafond, l’écart se concentre près du strike de départ S₀ où la convexité du call acheté est maximale. Le skew négatif abaisse la volatilité implicite à la hausse face à la volatilité plate de GBM.": (
        "With no barrier or cap, the spread concentrates near the S₀ strike where long-call convexity peaks. Negative skew lowers upside implied volatility relative to flat-vol GBM."
    ),
    "Pourquoi la surface s’aplatit aux extrêmes": (
        "Why the surface flattens at extremes"
    ),
    "Très sous S₀, la note converge vers le plancher du zéro-coupon, identique sous tous les modèles. Très au-dessus du plafond, le gain maximal est verrouillé et la dynamique n’influence presque plus le prix.": (
        "Far below S₀, the note converges to the zero-coupon floor, identical across all models. Far above the cap, the maximum payoff is locked in and dynamics barely affect the price."
    ),
    "Très sous S₀, la note converge vers le plancher du zéro-coupon, identique sous tous les modèles. Très au-dessus de S₀, le call devient linéaire en S et tous les modèles convergent par propriété de martingale.": (
        "Far below S₀, the note converges to the zero-coupon floor, identical across all models. Far above S₀, the call becomes linear in S and all models converge by the martingale property."
    ),
    "Très sous S₀ ou près de l’échéance, la note rejoint le plancher du zéro-coupon, identique sous tous les modèles. Au-dessus de S₀, l’écart de modèle reste sensible tant que le temps restant τ est long (notamment avec un décrément AR qui ramène le forward vers S₀) et ne s’efface vraiment que très loin dans la monnaie ou près de l’échéance.": (
        "Far below S₀ or close to maturity, the note converges to the zero-coupon floor, identical across all models. Above S₀, model risk stays material as long as remaining time τ is long (especially with an AR decrement pulling the forward toward S₀) and only truly fades deep in the money or near maturity."
    ),
    "Point clé pour le desk : un faible écart au point noir (S₀, T) peut tromper. Si une crête se dresse près d’une barrière ou d’un plafond, les valorisations mark-to-market et les coûts de couverture divergeront dès que le marché s’en approchera.": (
        "Key takeaway for the desk: a small gap at the black dot (S₀, T) can mislead. If a ridge rises near a barrier or a cap, mark-to-market valuations and hedging costs will diverge as spot approaches it."
    ),
    "Guide de lecture · Convergence Monte-Carlo et précision": (
        "Reading guide · Monte Carlo convergence & precision"
    ),
    "Décroissance en 1 / √N": "1 / √N convergence rate",
    "L’axe horizontal est logarithmique. Diviser par deux la largeur de la bande de confiance exige quatre fois plus de trajectoires en Monte-Carlo standard.": (
        "The horizontal axis is logarithmic. Halving the confidence band requires four times as many paths in standard Monte Carlo."
    ),
    "Séparation des bandes de confiance": "Separation of confidence bands",
    "Tant que deux bandes se recouvrent, la différence reste du bruit de simulation. Dès qu’elles se séparent nettement (au-delà de 2 erreurs types combinées), l’écart reflète un vrai risque de modèle qu’aucun nombre de trajectoires ne supprimera.": (
        "As long as two bands overlap, the difference remains simulation noise. Once they cleanly separate (beyond 2 combined standard errors), the gap reflects genuine model risk that no number of paths will eliminate."
    ),
    "Effet des techniques de réduction de variance": (
        "Effect of variance-reduction techniques"
    ),
    "Activez les antithétiques, Sobol ou la variable de contrôle dans le panneau gauche pour observer les bandes se resserrer plus tôt à nombre de trajectoires égal.": (
        "Toggle antithetics, Sobol, or control variate in the left panel to watch the bands narrow earlier at the same path count."
    ),
    "Point clé pour le desk : un prix Monte-Carlo sans erreur type n’est pas exploitable. Vérifiez toujours que la précision numérique est nettement inférieure à la marge commerciale de la note.": (
        "Key takeaway for the desk: a Monte Carlo price without a standard error is unusable. Always check that numerical precision is far smaller than the note's commercial margin."
    ),
    "Guide de lecture · Attribution du risque de modèle par brique": (
        "Reading guide · Model-risk attribution by block"
    ),
    "Zéro-coupon invariant": "Invariant zero-coupon",
    "L’obligation zéro-coupon ne dépend que de la courbe des taux. Elle vaut exactement le même montant sous tous les modèles et s’annule donc dans chaque écart face à la référence.": (
        "The zero-coupon bond depends only on the yield curve. It has the exact same value across all models and cancels out in every spread against the baseline."
    ),
    "Options contre Coupons": "Options vs. Coupons",
    "Sur un billet à capital protégé sans coupon, toute la divergence vient exclusivement de la brique Options.": (
        "On a zero-coupon capital-protected note, the entire spread comes exclusively from the Options block."
    ),
    "Sur un Reverse Convertible à coupons fixes inconditionnels, la brique Coupons ne dépend pas du modèle et toute la divergence provient du put barrière (brique Options).": (
        "On a Reverse Convertible with fixed unconditional coupons, the Coupons block is model-independent and the entire spread comes from the barrier put (Options block)."
    ),
    "Un changement de dynamique déplace à la fois la valeur du put barrière (brique Options) et la probabilité de toucher ou de rappeler les coupons (brique Coupons).": (
        "Changing dynamics shifts both the barrier put value (Options block) and the probability of receiving or autocalling coupons (Coupons block)."
    ),
    "Lire le losange net et son IC": "Reading the net diamond & CI",
    "Sans brique Coupons, le losange noir coïncide avec la barre Options et sa barre horizontale mesure l’intervalle de confiance à 95 % autour de l’écart net.": (
        "With no Coupons block, the black diamond coincides with the Options bar and its horizontal error bar measures the 95% confidence interval around the net spread."
    ),
    "Avec des coupons fixes, le losange noir coïncide avec la barre Options et sa barre horizontale mesure l’intervalle de confiance à 95 % autour de l’écart net.": (
        "With fixed coupons, the black diamond coincides with the Options bar and its horizontal error bar measures the 95% confidence interval around the net spread."
    ),
    "Le piège des compensations cachées": "The hidden-offset trap",
    "Un losange noir proche de zéro peut masquer deux barres rouge et bleue importantes de signes opposés (ex. put moins cher mais coupons réduits). Cette compensation fortuite à t = 0 se brise dès que le marché bouge, ce que révèle la surface 3D.": (
        "A black diamond near zero can hide two large red and blue bars of opposite signs (e.g. a cheaper put offset by lower coupons). This accidental cancellation at t = 0 breaks down as soon as spot moves, as the 3D surface reveals."
    ),
    "Point clé pour le desk : deux effets opposés (options et coupons) peuvent produire un écart net faible à t = 0 tout en créant une forte sensibilité au modèle sur chaque jambe prise séparément.": (
        "Key takeaway for the desk: opposing effects in options and coupons can leave a small net gap at t = 0 while creating strong model sensitivity on each leg individually."
    ),
    # --- Harmonization: Tab 3 Mesurer pedagogy cards ---
    "Comprendre la mesure des sensibilités et du vega par bucket": (
        "Understanding sensitivities & bucketed vega"
    ),
    "Sensibilités locales contre régimes 3D": (
        "Local sensitivities vs. 3D regimes"
    ),
    "Les cinq Greeks en tête résument la pente locale aujourd’hui. Le relief 3D animé montre comment ces sensibilités basculent en cours de vie, en particulier autour du strike de départ et du plafond de participation.": (
        "The five headline Greeks capture today's local slope. The animated 3D relief shows how sensitivities shift over time, especially around the starting strike and participation cap."
    ),
    "Les cinq Greeks en tête résument la pente locale aujourd’hui. Le relief 3D animé montre comment ces sensibilités basculent en cours de vie, en particulier près de la barrière KI et du seuil de rappel.": (
        "The five headline Greeks capture today's local slope. The animated 3D relief shows how sensitivities shift over time, especially near the KI barrier and autocall trigger."
    ),
    "Les cinq Greeks en tête résument la pente locale aujourd’hui. Le relief 3D animé montre comment ces sensibilités basculent en cours de vie, en particulier près de la barrière KI.": (
        "The five headline Greeks capture today's local slope. The animated 3D relief shows how sensitivities shift over time, especially near the KI barrier."
    ),
    "Les cinq Greeks en tête résument la pente locale aujourd’hui. Le relief 3D animé montre comment ces sensibilités basculent en cours de vie, en particulier autour du strike de départ S₀.": (
        "The five headline Greeks capture today's local slope. The animated 3D relief shows how sensitivities shift over time, especially around the starting strike S₀."
    ),
    "Décomposer le vega sur toute la surface": (
        "Breaking vega down across the surface"
    ),
    "Un vega global unique suppose un choc parallèle de volatilité. Les buckets K × T identifient précisément quels strikes et quelles échéances portent le risque du book.": (
        "A single global vega assumes a parallel volatility shock. K × T buckets pinpoint which strikes and maturities actually carry the book's risk."
    ),
    "Préparer l’onglet Couvrir": "Preparing the Hedge tab",
    "Le modèle retenu dans le panneau gauche fixe le vecteur de vega transmis à l’onglet Couvrir. Changer le point de vue Desk / Investisseur inverse simplement le signe affiché.": (
        "The model chosen in the left panel sets the vega vector sent to the Hedge tab. Switching Desk / Investor viewpoint only flips the displayed sign."
    ),
    "Guide de lecture · Vega par bucket et déplacement du risque": (
        "Reading guide · Bucketed vega & risk shift"
    ),
    "Ce que voit le modèle": "What the model sees",
    "Sous GBM, la volatilité est plate en strike mais découpée par intervalle d’échéance (vol forward). Le modèle voit la structure par terme mais reste aveugle au skew.": (
        "Under GBM, volatility is flat in strike but segmented by maturity interval (forward vol). The model sees the term structure but is blind to skew."
    ),
    "Sous NGARCH-Q, sans jacobien de calibration fermé sur la grille K × T, seul un vega parallèle global est mesuré. L’option Choc sur le term sheet illustre tout de même le déplacement par strike sous Heston.": (
        "Under NGARCH-Q, without a closed calibration Jacobian on the K × T grid, only a single parallel vega is measured. The Term-sheet shock view still illustrates the strike shift under Heston."
    ),
    "Relief 3D, Carte et Choc sur le term sheet": (
        "3D relief, Map & Term-sheet shock"
    ),
    "Dans les paramètres d’affichage, la vue Choc sur le term sheet montre comment déplacer le plafond ou la participation déplace la concentration du vega le long des strikes.": (
        "In display settings, the Term-sheet shock view shows how shifting the cap or participation moves vega concentration along strikes."
    ),
    "Dans les paramètres d’affichage, la vue Choc sur le term sheet montre comment déplacer le plafond déplace la concentration du vega le long des strikes.": (
        "In display settings, the Term-sheet shock view shows how shifting the cap moves vega concentration along strikes."
    ),
    "Dans les paramètres d’affichage, la vue Choc sur le term sheet montre comment ajouter un plafond à 140 % déplace la concentration du vega le long des strikes.": (
        "In display settings, the Term-sheet shock view shows how adding a 140% cap moves vega concentration along strikes."
    ),
    "Dans les paramètres d’affichage, la vue Choc sur le term sheet montre comment déplacer la barrière KI de 10 points déplace la concentration du vega le long des strikes.": (
        "In display settings, the Term-sheet shock view shows how moving the KI barrier by 10 points shifts vega concentration along strikes."
    ),
    "Lien direct avec la couverture": "Direct link to hedging",
    "Chaque pic positif ou négatif désigne une zone où le desk devra placer des options vanilles liquides dans l’onglet Couvrir pour aplatir son exposition au smile.": (
        "Each positive or negative peak highlights a zone where the desk will place liquid vanilla options in the Hedge tab to flatten smile exposure."
    ),
    "Point clé pour le desk : deux modèles donnant le même vega total peuvent répartir ce risque sur des strikes très différents. Regardez toujours le profil par bucket avant de choisir vos vanilles de couverture.": (
        "Key takeaway for the desk: two models with the same total vega can spread that risk across very different strikes. Always inspect the bucket profile before picking hedge vanillas."
    ),
    "Guide de lecture · Surface de volatilité implicite du marché": (
        "Reading guide · Market implied volatility surface"
    ),
    "Pourquoi le skew monte aux strikes bas": "Why skew rises at low strikes",
    "Sur les indices actions, la demande de protection à la baisse et la corrélation négative spot-vol rendent la volatilité implicite nettement plus élevée pour les strikes inférieurs au spot.": (
        "On equity indices, downside protection demand and negative spot-vol correlation push implied volatility noticeably higher at strikes below spot."
    ),
    "Effet de la maturité": "Maturity effect",
    "Le skew est très raide aux courtes échéances (risque de saut brutal) puis s’aplatit progressivement quand l’échéance s’allonge jusqu’à 5 ans.": (
        "Skew is steepest at short maturities (sharp jump risk) and gradually flattens as maturity extends out to 5 years."
    ),
    "GBM ne lit qu’un seul niveau plat à la monnaie (σ ATM). Il ignore la pente du skew sur les strikes bas et sous-estime la cherté des puts protecteurs.": (
        "GBM reads only a single flat ATM level (σ ATM). It ignores downside skew steepness and underprices protective puts."
    ),
    "Point clé pour le desk : cette surface fixe le prix de marché de chaque option vanille disponible pour la réplication. C’est la référence commune qui ancre tous les modèles calibrés de l’application.": (
        "Key takeaway for the desk: this surface sets the market price of every vanilla option available for replication. It is the common anchor shared by all calibrated models."
    ),
    # --- Phase 2: Dynamic anatomy upgrades, 4th view, compare UI & sidebar spot ---
    "Trajectoire temporelle": "Time trajectory",
    "Comparer": "Compare",
    "Spot courant et exploration": "Current spot & exploration",
    "Fixe Sₜ pour les quatre vues et la comparaison, sans recalcul.": (
        "Sets Sₜ across all four views and scenario comparison, with no recomputation."
    ),
    "Niveau de spot courant retenu pour la cascade, la balance, la trajectoire temporelle et la comparaison de scénarios (sans recalcul Monte-Carlo).": (
        "Current spot level used for the cascade, balance, time trajectory, and scenario comparison (no Monte Carlo recomputation)."
    ),
    "Explorez un scénario seul sur quatre vues ou comparez plusieurs scénarios côte à côte.": (
        "Explore a single scenario across four views or compare multiple scenarios side by side."
    ),
    "Équation visuelle en trois briques, cascade émetteur désagrégée, balance sources et emplois, ou trajectoire complète dans le temps au spot courant Sₜ.": (
        "Three-block visual equation, disaggregated issuer cascade, funding balance (sources vs. uses), or full time trajectory at current spot Sₜ."
    ),
    "Scénarios à comparer": "Scenarios to compare",
    "Choisissez au moins deux scénarios. Le premier sert de référence pour les écarts.": (
        "Select at least two scenarios. The first serves as the baseline for differences."
    ),
    "Courbes de valeur estimée et écart au scénario de référence, briques comparées côte à côte à Sₜ, ou trajectoires temporelles superposées.": (
        "Estimated value curves and spread vs. baseline, side-by-side building blocks at Sₜ, or overlaid time trajectories."
    ),
    "Courbes et écart": "Curves & spread",
    "Briques comparées": "Compared blocks",
    "Trajectoires dans le temps": "Time trajectories",
    "La comparaison multi-scénarios exige au moins deux scénarios.": (
        "Multi-scenario comparison requires at least two scenarios."
    ),
    "Put vanille<br>activé": "Activated<br>vanilla put",
    "Put vanille activé (ATM vendu)": "Activated vanilla put (short ATM)",
    "Put vanille activé (ATM vendu) (% du nominal)": (
        "Activated vanilla put (short ATM) (% of notional)"
    ),
    "Vendue (barrière déjà touchée)": "Short (barrier already breached)",
    "Put vanille activé": "Activated vanilla put",
    "Put vanille": "Vanilla put",
    "activé": "activated",
    "Put<br>(KI / activé)": "Put<br>(KI / active)",
    "(KI / activé)": "(KI / active)",
    "2. Dérivés (Put vanille activé)": "2. Derivatives (Activated vanilla put)",
    "2. Put vanille activé et coupons": "2. Activated vanilla put & coupons",
    "Trait plein : spread net · pointillé : call": "Solid: net spread · dotted: call",
    "Trait plein : coupons · pointillé : rappel": "Solid: coupons · dotted: call",
    "Plein : coût · tireté : est. · point. : réf.": (
        "Solid: cost · dashed: est. · dotted: ref."
    ),
    "Plein : coût · tireté : estimée": "Solid: cost · dashed: estimated",
    "Coût sans risque": "Risk-free cost",
    "Valeur estimée (r + spread)": "Estimated value (r + spread)",
    "Décote<br>au pair": "Discount<br>to par",
    "Surcote<br>au pair": "Premium<br>to par",
    "Complément<br>au pair": "Gap<br>to par",
    "Valeur de marché de la note": "Note market value",
    "Valeur de marché<br>(dette émetteur)": "Market value<br>(issuer debt)",
    "Valeur de marché": "Market value",
    "(dette émetteur)": "(issuer debt)",
    "Statut calendrier": "Calendar status",
    "Premier rappel": "First call",
    "Constats": "Obs. dates",
    "Briques": "Blocks",
    "Temps écoulé t (ans)": "Elapsed time t (yrs)",
    "Trajectoire des briques dans le temps": "Building-block trajectory over time",
    "Briques empilées vs coût et estimée (% du nominal)": (
        "Stacked blocks vs. cost & estimated (% of notional)"
    ),
    "Comparaison des courbes": "Curve comparison",
    "Briques par scénario": "Blocks by scenario",
    "Trajectoires comparées": "Compared trajectories",
    "Valeur estimée et écart dans le temps (% du nominal)": (
        "Estimated value & spread over time (% of notional)"
    ),
    "Valeur à Sₜ": "Value at Sₜ",
    "Absent sur ce scénario": "Absent in this scenario",
    "émission": "inception",
    "échéance": "maturity",
    "comparatif théorique": "theoretical compare",
    "non-rappelable": "non-callable",
    "après constat": "post-obs.",
    "vie courante": "mid-life",
    "Séparer le put down-and-in vendu (rouge) de l’avance liée au rappel anticipé (bleu) clarifie les signes : le rappel est positif car le capital est rendu plus tôt, tandis que les coupons futurs perdus sont déjà retranchés dans la brique Coupons.": (
        "Separating the short down-and-in put (red) from the early-call pull-forward (blue) clarifies the signs: early call is positive because principal is repaid sooner, while forgone future coupons are already deducted inside the Coupons block."
    ),
    "Une note structurée est une dette de la banque. Actualiser ses flux au taux de financement (taux sans risque + spread) abaisse la valeur estimée sous le coût de réplication sans risque, avec un écart qui se résorbe jusqu’à zéro à l’échéance.": (
        "A structured note is bank debt. Discounting its cash flows at the issuer funding rate (risk-free + spread) lowers estimated value below risk-free replication cost, with a gap that shrinks to zero at maturity."
    ),
    "Quatre vues et comparaison de scénarios": "Four views & scenario comparison",
    "Les boutons au-dessus passent de l’équation en briques à la cascade émetteur, à la balance financement puis à la trajectoire dans le temps, ou activent le mode Comparer sur plusieurs scénarios. Le spot courant Sₜ se règle depuis la barre latérale gauche.": (
        "The buttons above switch from the building-block equation to the issuer cascade, the funding balance, and the time trajectory, or turn on Compare mode across multiple scenarios. Current spot Sₜ is set from the left sidebar."
    ),
    # --- Global per-chart collapsible glossary (components/glossary.py) ---
    "📖 Définitions des termes de ce graphique": "📖 Definitions of terms in this chart",
    "Définition :": "Definition:",
    "Dans ce graphique :": "In this chart:",
    # Tab 1: Structurer — structure_waterfall_chart
    "Titre obligataire qui ne verse aucun coupon intermédiaire et rembourse le capital garanti à l’échéance, valorisé par actualisation au taux sans risque.": (
        "A bond that pays no interim coupons and repays guaranteed principal at maturity, priced by discounting at the risk-free rate."
    ),
    "C’est la brique socle du panneau 1, plate en fonction du spot courant Sₜ et identique sous tous les modèles. Quand le temps t avance vers l’échéance T, sa valeur remonte régulièrement vers son remboursement final (effet pull-to-par).": (
        "It is the base block in Panel 1, flat across current spot Sₜ and identical across every model. As time t approaches maturity T, its value climbs steadily toward final redemption (pull-to-par)."
    ),
    "Put down-and-in / Put vanille activé": "Down-and-in put / Activated vanilla put",
    "Option de vente à barrière vendue par l’investisseur, qui ne l’expose à la baisse du sous-jacent sous S₀ que si la barrière KI est franchie. Une fois la barrière touchée, elle devient un put vanille ATM activé.": (
        "A barrier put sold by the investor that only exposes them to downside below S₀ if the KI barrier is breached. Once breached, it turns into an activated ATM vanilla put."
    ),
    "Sa contribution est négative (courbe ou barre rouge) car l’investisseur cède ce risque de baisse pour financer les coupons. Près de l’échéance, la transition en KI se raidit en falaise, tandis que dans le scénario barrière déjà touchée la brique passe en «\u00a0Put vanille activé\u00a0» avec une pente lisse sous 100\u202f%.": (
        'Its contribution is negative (red curve or bar) because the investor sells this downside risk to fund coupons. Near maturity the KI transition steepens into a cliff, whereas under the already-breached scenario the block switches to "Activated vanilla put" with a smooth slope below 100%.'
    ),
    "Rappel anticipé (avance en capital)": "Early autocall (principal pull-forward)",
    "Mécanisme d’autocall qui rembourse le nominal par anticipation dès que le sous-jacent atteint ou dépasse le seuil de rappel à une date d’observation autorisée.": (
        "An autocall clause that repays principal early whenever the underlying closes at or above the autocall trigger on an eligible observation date."
    ),
    "Sa contribution apparaît en bleu positif car recevoir le pair plus tôt économise l’actualisation entre la date de rappel et l’échéance finale. Les coupons futurs perdus en cas de rappel sont déjà déduits dans la brique Coupons, ce qui évite toute confusion de signe.": (
        "Its contribution appears in positive blue because receiving par sooner saves discounting between the call date and final maturity. Forgone future coupons upon call are already deducted inside the Coupons block, preventing any sign confusion."
    ),
    "Coupons conditionnels et mémoire": "Conditional & memory coupons",
    "Flux périodiques versés à chaque date d’observation où le sous-jacent clôture au-dessus du seuil de coupon. L’effet mémoire met en réserve les coupons manqués pour les rattraper dès le prochain franchissement.": (
        "Periodic payments made on each observation date when the underlying closes above the coupon barrier. The memory feature stores missed coupons to pay them back on the next qualifying date."
    ),
    "La brique bleue décroît par paliers sur la trajectoire temporelle à chaque détachement passé. Au-dessus du seuil de rappel, la probabilité de sortie anticipée réduit le nombre de coupons restants espérés, tandis que des coupons en mémoire relèvent nettement la courbe.": (
        "The blue block steps down along the time trajectory after each payment date. Above the autocall trigger, early-redemption probability reduces expected remaining coupons, while stored memory coupons noticeably lift the curve."
    ),
    "Intérêts périodiques garantis versés à chaque date prévue jusqu’à l’échéance, quel que soit le niveau du sous-jacent.": (
        "Guaranteed periodic interest paid on every scheduled date until maturity, regardless of the underlying level."
    ),
    "La courbe bleue reste horizontale en fonction du spot courant Sₜ, puis descend par marches régulières sur la trajectoire temporelle à chaque paiement détaché. Sa valeur est financée en grande partie par la prime du put KI vendu.": (
        "The blue curve stays flat across current spot Sₜ, then steps down evenly along the time trajectory after each paid coupon. Its value is largely funded by the premium of the short KI put."
    ),
    "Call ATM et call plafond": "ATM call & cap call",
    "Le call acheté à la monnaie (ATM, strike S₀) délivre la participation à la hausse du sous-jacent. Lorsqu’un plafond existe, un call vendu au strike plafond forme un call spread qui borne le gain maximal.": (
        "The long ATM call (strike S₀) delivers upside participation on the underlying. When a cap applies, a short call at the cap strike forms a call spread that limits maximum gain."
    ),
    "Dans le panneau 2, le call acheté (bleu) ajoute de la valeur et forme un coude en S₀ à l’échéance. Le call plafond vendu (rouge) en retranche au-dessus du plafond pour abaisser le coût de l’option et financer une participation plus élevée.": (
        "In Panel 2, the long call (blue) adds value and forms a kink at S₀ at maturity. The short cap call (red) subtracts value above the cap to cut option cost and fund higher participation."
    ),
    "Somme exacte des briques valorisées au taux sans risque (obligation zéro-coupon, options et coupons), représentant le coût théorique de fabrication de la note pour le desk.": (
        "Exact sum of the building blocks priced at the risk-free rate (zero-coupon bond, options, and coupons), representing the desk's theoretical manufacturing cost."
    ),
    "C’est la courbe noire pleine du panneau 3 et de la trajectoire temporelle, ainsi que le premier sous-total de la cascade. Elle vérifie à chaque instant t et chaque spot Sₜ l’identité exacte avec les briques élémentaires.": (
        "It is the solid black curve in Panel 3 and the time trajectory, as well as the first subtotal in the cascade. At every time t and spot Sₜ it matches the exact sum of the elementary blocks."
    ),
    "Financement émetteur (spread)": "Issuer funding (spread)",
    "Avantage d’actualisation issu du spread de crédit de la banque émettrice, qui actualise sa dette structurée au taux sans risque augmenté de son spread de financement.": (
        "Discounting benefit arising from the issuing bank's credit spread, since the bank discounts its structured debt at the risk-free rate plus its funding spread."
    ),
    "Il ouvre l’écart visible entre le coût de réplication sans risque et la valeur estimée (bande entre les deux courbes en panneau 3 et vue trajectoire, barre rouge en cascade). Cet écart diminue régulièrement avec le temps restant et s’annule à 0\u202f% à l’échéance T.": (
        "It opens the visible gap between risk-free replication cost and estimated value (shaded band in Panel 3 and the time trajectory, red bar in the cascade). That gap narrows steadily with remaining time and vanishes to 0% at maturity T."
    ),
    "Juste valeur de marché de la note en tant que dette émetteur, égale au coût de réplication diminué de l’avantage de financement (flux actualisés à r + spread).": (
        "Fair market value of the note as issuer debt, equal to replication cost minus the funding benefit (cash flows discounted at r + spread)."
    ),
    "C’est la courbe nette en panneau 3, la barre encadrée de la cascade et la grandeur comparée en mode multi-scénarios. En cours de vie, la balance financement la présente comme valeur de marché (dette émetteur) face aux briques actives.": (
        "It is the net dashed curve in Panel 3, the framed bar in the cascade, and the quantity compared in multi-scenario mode. Mid-life, the funding balance displays it as market value (issuer debt) opposite the live blocks."
    ),
    "Marge émetteur et écart au pair": "Issuer margin & gap to par",
    "À l’émission (t = 0, S = 100\u202f%), la marge émetteur (100\u202f% − valeur estimée) rémunère structuration, distribution et couverture. En cours de vie (t > 0), l’écart au pair mesure la décote ou surcote de la valeur estimée face au nominal.": (
        "At inception (t = 0, S = 100%), issuer margin (100% − estimated value) pays for structuring, distribution, and hedging. Mid-life (t > 0), gap to par measures the discount or premium of estimated value relative to par."
    ),
    "La dernière phase de la cascade distingue la marge initiale à t = 0 de l’écart au pair en cours de vie (signé comme Δ pair en panneau 3). La vue Comparer montre en outre la différence directe de valeur entre plusieurs scénarios d’état.": (
        "The final step of the cascade separates initial margin at t = 0 from mid-life gap to par (signed like Δ par in Panel 3). Compare mode also plots the direct value spread across multiple state scenarios."
    ),
    "Barrière KI, seuil coupon et seuil de rappel": (
        "KI barrier, coupon barrier & autocall trigger"
    ),
    "Niveaux contractuels exprimés en pourcentage du fixing S₀ qui régissent l’activation de la perte en capital (KI), le versement des coupons et le remboursement anticipé.": (
        "Contractual thresholds expressed as percentages of initial fixing S₀ governing principal-loss activation (KI), coupon payments, and early redemption."
    ),
    "Les repères verticaux séparent les régimes sur l’axe du spot. En suivi continu avec barrière intacte, la bande grisée S ≤ KI est exclue car un spot courant sur ou sous la barrière aurait déjà activé le put.": (
        "Vertical markers separate payoff regimes along the spot axis. Under continuous monitoring with an intact barrier, the shaded S ≤ KI band is excluded because a spot at or below KI would have already triggered the put."
    ),
    "Spot courant Sₜ et décrément AR": "Current spot Sₜ & AR decrement",
    "Le spot courant Sₜ (en pourcentage de S₀) fixe la coupe verticale analysée. Un indice à rendement ajusté (AR) réinvestit les dividendes puis soustrait un décrément annuel fixe en pourcentage ou en points.": (
        "Current spot Sₜ (as a percentage of S₀) sets the vertical slice analyzed. An adjusted-return (AR) index reinvests dividends and then deducts a fixed annual decrement in percent or fixed points."
    ),
    "Déplacer Sₜ dans la barre latérale met à jour le repère vertical de l’équation ainsi que les montants exacts de la cascade, de la balance et de la trajectoire temporelle. Un décrément AR abaisse la dérive risque neutre et renchérit la protection baissière.": (
        "Moving Sₜ in the sidebar updates the equation's vertical marker along with exact amounts in the cascade, balance, and time trajectory. An AR decrement lowers risk-neutral drift and makes downside protection more expensive."
    ),
    # Tab 1: Structurer — structure_journey_cases_chart
    "Trajectoires sous mesure risque neutre Q": "Paths under risk-neutral measure Q",
    "Scénarios de marché simulés sous la probabilité de valorisation Q, où la dérive espérée du sous-jacent vaut le taux sans risque net des dividendes ou du décrément.": (
        "Market paths simulated under the pricing measure Q, where expected underlying drift equals the risk-free rate net of dividends or decrement."
    ),
    "Toutes les courbes, compteurs et probabilités d’issues reflètent le coût de réplication du desk sous Q, et non une prévision de rendement historique réel.": (
        "Every curve, counter, and outcome probability reflects the desk's replication cost under Q rather than a real-world historical return forecast."
    ),
    "Trajectoire type et dépendance au chemin": "Typical path & path dependency",
    "Chemin représentatif (médian en flux total) illustrant chaque issue possible et montrant que l’ordre des événements compte autant que le niveau final.": (
        "A representative path (median by total cash flow) illustrating each possible outcome and showing that event ordering matters as much as the terminal level."
    ),
    "Le panneau du haut suit le niveau du sous-jacent face aux barrières et celui du bas cumule en escalier coupons et capital. Chaque courbe se fige dès que sa note se termine.": (
        "The top panel tracks the underlying against contract barriers while the bottom panel accumulates coupons and principal in steps. Each curve freezes as soon as its note terminates."
    ),
    "Seuil de rappel (★) et période non rappelable": (
        "Autocall trigger (★) & non-call period"
    ),
    "Niveau d’autocall déclenchant le remboursement anticipé du nominal à une date de constatation, éventuellement précédé d’une fenêtre initiale non rappelable.": (
        "Autocall level triggering early par redemption on an observation date, optionally preceded by an initial non-call window."
    ),
    "L’étoile ★ repère l’instant exact du rappel anticipé qui éteint la note avant l’échéance. La zone grisée à gauche rappelle que le rappel reste désactivé durant la période non rappelable.": (
        "The star ★ marks the exact early call terminating the note before maturity. The shaded band on the left reminds that autocall stays inactive during the non-call period."
    ),
    "Barrière KI (◆) et mode de suivi": "KI barrier (◆) & monitoring mode",
    "Seuil activant la perte conditionnelle en capital, surveillé en continu, aux dates d’observation discrètes ou uniquement à l’échéance finale (barrière européenne).": (
        "Threshold activating conditional capital loss, monitored continuously, on discrete observation dates, or at final maturity only (European barrier)."
    ),
    "Le losange ◆ indique la touche de la barrière KI. En barrière européenne, la porte rouge verticale en t = T montre que seuls les niveaux finaux sous la KI entraînent une perte en capital.": (
        "The diamond ◆ marks a KI barrier breach. Under a European barrier, the vertical red gate at t = T shows that only terminal levels below KI trigger capital loss."
    ),
    "Plancher garanti et plafond de participation": (
        "Guaranteed floor & participation cap"
    ),
    "Protection minimale du capital à l’échéance associée à une participation à la hausse au-dessus du fixing S₀, limitée par un plafond lorsqu’il est prévu.": (
        "Minimum principal protection at maturity combined with upside participation above the S₀ fixing, bounded by a cap when present."
    ),
    "Les bandes colorées distinguent les zones Protection, Participation et Plafond. Les baisses intermédiaires n’affectent jamais le remboursement minimal à l’échéance.": (
        "Shaded bands separate the Protection, Participation, and Cap zones. Interim drawdowns never affect the minimum redemption at maturity."
    ),
    "Faisceau des N chemins et enveloppe P10–P90": "N-path fan & P10–P90 envelope",
    "Superposition des N premières simulations colorées par issue finale, résumée par la médiane et la bande des 10ᵉ et 90ᵉ centiles des notes encore en vie.": (
        "Overlay of the first N simulated paths colored by final outcome, summarized by the median and the 10th–90th percentile band of still-live notes."
    ),
    "En vue Faisceau, le curseur dévoile progressivement les chemins et met à jour les compteurs d’issues ainsi que leur marge d’incertitude statistique à 95\u202f%.": (
        "In Fan view, the slider progressively reveals the paths and updates outcome counters along with their 95% statistical uncertainty margin."
    ),
    "Nuage des payoffs et flux cumulés non actualisés": (
        "Payoff scatter & undiscounted cumulative cash flows"
    ),
    "Total brut des coupons et du capital encaissés jusqu’à la date courante, tracé en fonction du niveau du sous-jacent figé à l’arrêt de chaque note.": (
        "Gross total of coupons and principal collected up to the current date, plotted against the underlying level frozen when each note ends."
    ),
    "Les points partent de (100\u202f%, 0\u202f%), montent par paliers à chaque coupon puis se posent sur le profil de capital à l’échéance. L’histogramme à droite résume ces flux bruts, qui ne sont pas actualisés et ne constituent pas le prix.": (
        "Dots start at (100%, 0%), climb in steps at each coupon, and settle onto the maturity principal profile. The right histogram summarizes these undiscounted gross flows, which are not the discounted price."
    ),
    "Répartition en pourcentage des trajectoires entre chaque date de rappel anticipé, le remboursement au pair ou protégé et la perte en capital à l’échéance.": (
        "Percentage breakdown of paths across each early call date, par or protected redemption, and capital loss at maturity."
    ),
    "En vue Probabilités d’issues, les barres somment à 100\u202f% et synthétisent directement la durée de vie espérée ainsi que la fréquence de perte en capital sous Q.": (
        "In Outcome probabilities view, bars sum to 100% and directly summarize expected life and risk-neutral capital-loss frequency under Q."
    ),
    # Tab 1: Structurer — structure_surface_chart
    "Surface de valeur V(S, τ)": "Value surface V(S, τ)",
    "Valorisation de la note en pourcentage du nominal en fonction du spot S (en pourcentage de S₀) et du temps restant τ jusqu’à l’échéance.": (
        "Note valuation in percent of notional as a function of spot S (in percent of S₀) and remaining time τ to maturity."
    ),
    "Le relief 3D à gauche donne l’intuition des pentes et des zones courbes, tandis que la carte 2D à droite partage la même échelle de couleur pour lire des niveaux exacts sans perspective.": (
        "The left 3D relief builds intuition for slopes and curvature, while the right 2D map shares the exact color scale to read levels without perspective distortion."
    ),
    "Temps restant τ": "Remaining time τ",
    "Durée résiduelle avant l’échéance finale, égale à τ = T − t (en années).": (
        "Time left until final maturity, equal to τ = T − t (in years)."
    ),
    "Quand τ est grand, la valeur temps adoucit le profil. Lorsque τ tend vers 0, la surface épouse le payoff terminal et chaque seuil devient nettement plus abrupt.": (
        "When τ is large, time value smooths the profile. As τ approaches 0, the surface converges to the terminal payoff and every threshold sharpens."
    ),
    "Falaise de la barrière KI": "KI barrier cliff",
    "Rupture de valeur autour de la barrière activante KI lorsque le remboursement bascule entre le pair et la baisse du sous-jacent.": (
        "Value discontinuity around the knock-in barrier where redemption switches between par and downside underlying exposure."
    ),
    "La ligne noire tracée sur le relief et sur la carte 2D suit la barrière KI. À courte maturité restante, les courbes de niveau s’y écrasent en falaise verticale, concentrant delta et gamma.": (
        "The black line drawn on the 3D relief and 2D map follows the KI barrier. At short remaining maturity, contours compress into a vertical cliff concentrating delta and gamma."
    ),
    "Plancher de protection et plafond": "Protection floor & cap",
    "Valeur minimale actualisée assurée par le zéro-coupon sous S₀ et coude de participation haussière jusqu’au plafond éventuel.": (
        "Discounted minimum value secured by the zero-coupon below S₀ and upside participation kink up to any cap."
    ),
    "Sous S₀, le relief repose sur le plancher obligataire qui remonte vers le niveau garanti quand τ diminue. Au-dessus de S₀, la pente suit la participation puis s’aplatit au plafond.": (
        "Below S₀, the relief rests on the bond floor rising toward the guaranteed level as τ decreases. Above S₀, the slope tracks participation and then flattens at the cap."
    ),
    "Compromis de structuration 3D": "3D structuring trade-off",
    "Grille 3D faisant varier simultanément deux clauses du term sheet (barrières, marge visée ou participation et plafond) pour calculer le coupon équitable ou la valeur correspondante.": (
        "3D grid varying two term-sheet clauses at once (barriers, target margin, or participation and cap) to compute the matching fair coupon or note value."
    ),
    "Accessible dans les paramètres d’affichage, cette vue marque la fiche active par un point et un losange noirs afin de mesurer directement le coût en coupon d’une protection plus forte.": (
        "Available in display settings, this view marks the active sheet with a black dot and diamond to measure directly the coupon cost of stronger protection."
    ),
    "Courbes de niveau (iso-valeurs)": "Contour lines (iso-values)",
    "Lignes joignant les points de la grille qui produisent exactement la même valeur de note ou le même coupon équitable.": (
        "Lines connecting grid points that yield the exact same note value or fair coupon."
    ),
    "Des courbes très rapprochées sur le panneau de droite signalent une forte sensibilité locale, tandis qu’un espacement large indique une zone presque insensible.": (
        "Tightly packed contours on the right panel signal high local sensitivity, while wide spacing indicates a nearly insensitive region."
    ),
    # Tab 2: Pricer — price_model_risk_surface_chart
    "Risque de modèle ΔV(S, τ)": "Model risk ΔV(S, τ)",
    "Différence de valorisation entre deux modèles pourtant calibrés sur les mêmes options vanilles du marché, due à leurs hypothèses distinctes sur la dynamique future du spot et de la volatilité.": (
        "Valuation spread between two models calibrated to the exact same vanilla market options, driven by differing assumptions on future spot and volatility dynamics."
    ),
    "En mode Paire (B − A), le rouge indique que B cote au-dessus de A et le bleu qu’il cote en dessous. Les crêtes révèlent où les modèles divergent dès que le marché s’écarte du fixing initial.": (
        "In Pair mode (B − A), red means B prices above A and blue means below A. Ridges reveal where models diverge once the market moves away from initial fixing."
    ),
    "Dispersion multi-modèles (max − min)": "Multi-model dispersion (max − min)",
    "Écart maximal à chaque coordonnée (S, τ) entre le modèle le plus cher et le modèle le moins cher parmi tous les modèles actifs.": (
        "Maximum spread at each (S, τ) point between the highest-pricing and lowest-pricing active models."
    ),
    "En mode Dispersion, la teinte prune foncée localise les zones de spot et de maturité restante où l’incertitude de modèle culmine.": (
        "In Dispersion mode, dark plum shading pinpoints the spot and remaining-maturity regions where model uncertainty peaks."
    ),
    "Point d’émission (S₀, T)": "Inception point (S₀, T)",
    "Coordonnée d’aujourd’hui, au spot initial S = 100\u202f% et à la maturité pleine τ = T.": (
        "Today's coordinate at initial spot S = 100% and full maturity τ = T."
    ),
    "Le point noir étiqueté «\u00a0t = 0\u00a0» relie la surface aux écarts affichés en tête de l’onglet Pricer. Un écart modéré en ce point peut masquer un risque important près des seuils.": (
        'The black dot labeled "t = 0" links the surface to the headline spreads in the Price tab. A modest spread at inception can hide large model risk near barriers.'
    ),
    "Nombres aléatoires communs (CRN)": "Common random numbers (CRN)",
    "Méthode utilisant les mêmes tirages aléatoires sous-jacents pour évaluer deux modèles afin de réduire le bruit Monte-Carlo dans leur différence.": (
        "Technique reusing the same underlying random draws across two models to suppress Monte Carlo noise in their difference."
    ),
    "Les CRN font ressortir la différence pure de dynamique (skew, sauts, volatilité stochastique) et permettent à la surface de s’aplatir proprement dans les zones linéaires.": (
        "CRN highlights pure model-dynamics differences (skew, jumps, stochastic volatility) and lets the surface flatten cleanly in linear payoff regions."
    ),
    "Dynamiques de modèles (skew, sauts, vol stochastique)": (
        "Model dynamics (skew, jumps, stochastic vol)"
    ),
    "Hypothèses propres à chaque famille\u202f: volatilité plate (GBM), volatilité stochastique corrélée (Heston), sauts de prix (Merton, Bates) ou variance discrète persistante (GARCH).": (
        "Assumptions specific to each model family: flat volatility (GBM), correlated stochastic volatility (Heston), price jumps (Merton, Bates), or persistent discrete variance (GARCH)."
    ),
    "Opposer GBM à un modèle à skew ou sauts fait apparaître des vallées et des crêtes autour des barrières ou des plafonds, particulièrement vives à courte maturité restante.": (
        "Contrasting GBM against a skew or jump model creates valleys and ridges around barriers or caps, especially sharp at short remaining maturity."
    ),
    "Seuils contractuels et aplatissement aux extrêmes": (
        "Contract thresholds & extreme flattening"
    ),
    "Barrières KI, seuils de coupon, seuils de rappel ou plafond qui concentrent la convexité, par contraste avec les extrêmes où le payoff devient linéaire ou quasi certain.": (
        "KI barriers, coupon barriers, autocall triggers, or caps that concentrate convexity, contrasting with extreme spots where the payoff turns linear or nearly certain."
    ),
    "Les lignes verticales pointillées repèrent les zones de relief maximal. Aux extrêmes, la propriété de martingale fait converger tous les modèles vers le même prix et ramène ΔV vers zéro.": (
        "Dotted vertical lines mark zones of peak relief. At the extremes, the martingale property makes all models converge to the same price and pulls ΔV back toward zero."
    ),
    # Tab 2: Pricer — price_convergence_chart
    "Prix Monte-Carlo": "Monte Carlo price",
    "Estimation numérique du prix de la note par moyenne des flux actualisés sur N trajectoires simulées sous la mesure risque neutre Q.": (
        "Numerical estimate of the note price by averaging discounted cash flows over N simulated paths under risk-neutral measure Q."
    ),
    "Chaque ligne suit le prix estimé d’un modèle à mesure que N augmente sur l’axe horizontal logarithmique.": (
        "Each line tracks one model's estimated price as N increases along the logarithmic horizontal axis."
    ),
    "Intervalle de confiance à 95\u202f%": "95% confidence interval",
    "Fourchette de ± 1,96 erreur type autour du prix estimé, qui encadre la vraie espérance théorique dans 95\u202f% des simulations indépendantes.": (
        "Band of ± 1.96 standard errors around the estimated price, enclosing the true theoretical expectation in 95% of independent runs."
    ),
    "La bande colorée autour de chaque courbe mesure le bruit numérique. Tant que deux bandes se recouvrent, l’écart entre modèles n’est pas statistiquement établi.": (
        "The shaded band around each curve measures numerical noise. As long as two bands overlap, the spread between models is not statistically established."
    ),
    "Loi statistique selon laquelle l’erreur type d’un estimateur Monte-Carlo standard diminue comme l’inverse de la racine carrée du nombre de trajectoires.": (
        "Statistical law stating that a standard Monte Carlo estimator's standard error shrinks inversely with the square root of the path count."
    ),
    "Sur l’axe logarithmique, chaque bande forme un entonnoir régulier. Diviser la largeur de l’intervalle par deux demande quatre fois plus de trajectoires standard.": (
        "On a logarithmic axis, each band forms a steady funnel. Halving the interval width requires four times as many standard paths."
    ),
    "Réduction de variance (antithétiques, Sobol, contrôle)": (
        "Variance reduction (antithetic, Sobol, control variate)"
    ),
    "Techniques qui diminuent la variance sans biaiser le prix\u202f: paires de tirages opposés (antithétiques), séquences quasi aléatoires (Sobol) ou ancrage sur un prix connu (variable de contrôle).": (
        "Techniques that lower variance without biasing the price: opposite-sign draw pairs (antithetic), quasi-random sequences (Sobol), or anchoring to a known price (control variate)."
    ),
    "Activer ces options dans le panneau gauche resserre les bandes plus tôt vers la gauche, rendant l’écart entre modèles lisible avec moins de trajectoires.": (
        "Enabling these options in the left sidebar tightens the bands further left, making model spreads readable with fewer paths."
    ),
    "Séparation des bandes et risque de modèle": "Band separation & model risk",
    "Seuil où la distance entre deux prix dépasse nettement leur erreur type combinée, prouvant une divergence due aux modèles et non au hasard numérique.": (
        "Point where the distance between two prices clearly exceeds their combined standard error, proving divergence stems from model dynamics rather than numerical noise."
    ),
    "Dès que deux bandes colorées ne se chevauchent plus, augmenter N ne supprimera plus l’écart\u202f: c’est du vrai risque de modèle.": (
        "Once two shaded bands no longer overlap, increasing N will not erase the gap: it is genuine model risk."
    ),
    # Tab 2: Pricer — price_attribution_chart
    "Modèle de référence (ligne zéro)": "Reference model (zero line)",
    "Modèle servant de base de comparaison (GBM par défaut lorsqu’il est sélectionné) par rapport auquel chaque écart est mesuré.": (
        "Baseline model (GBM by default when selected) against which every spread is measured."
    ),
    "La ligne verticale pointillée en 0 marque la référence. À droite, le modèle valorise plus haut que la référence, et à gauche plus bas.": (
        "The dotted vertical line at 0 marks the baseline. To the right the model prices above baseline, and to the left below."
    ),
    "Brique obligataire qui ne dépend que du taux sans risque et de l’échéance, et conserve donc exactement la même valeur sous tous les modèles.": (
        "Bond block depending only on the risk-free rate and maturity, so it keeps the exact same value under every model."
    ),
    "Son écart face à la référence vaut toujours zéro. Il s’annule entièrement, laissant tout le risque de modèle aux options et aux coupons.": (
        "Its spread versus the baseline is always zero. It cancels out completely, leaving all model risk in options and coupons."
    ),
    "Contribution Δ Options": "Δ Options contribution",
    "Écart de valeur de la brique optionnelle entre le modèle analysé et la référence, exprimé en pourcentage du nominal.": (
        "Difference in option-block value between the analyzed model and the baseline, in percent of notional."
    ),
    "Les barres rouges isolent l’impact du skew, des sauts et de la volatilité stochastique sur les options intégrées à la note.": (
        "Red bars isolate the impact of skew, jumps, and stochastic volatility on the note's embedded options."
    ),
    "Contribution Δ Coupons": "Δ Coupons contribution",
    "Écart de valeur actuelle des coupons espérés entre le modèle analysé et la référence, en pourcentage du nominal.": (
        "Difference in present value of expected coupons between the analyzed model and the baseline, in percent of notional."
    ),
    "Les barres bleues sont actives quand les coupons dépendent de la trajectoire et du rappel anticipé (Phénix), et restent nulles pour des coupons fixes ou un produit sans coupon.": (
        "Blue bars are active when coupons depend on the path and early autocall (Phoenix), and stay zero for fixed coupons or zero-coupon notes."
    ),
    "Écart net Δ Prix et IC 95\u202f% (losange noir)": (
        "Net spread Δ Price & 95% CI (black diamond)"
    ),
    "Somme algébrique de Δ Options et Δ Coupons assortie de sa barre d’erreur à 95\u202f% calculée à partir des erreurs types combinées.": (
        "Algebraic sum of Δ Options and Δ Coupons with its 95% error bar computed from combined standard errors."
    ),
    "Un losange noir près de zéro peut cacher deux barres rouge et bleue opposées et importantes. Cette compensation à t = 0 se brise dès que le marché bouge.": (
        "A black diamond near zero can mask two large opposing red and blue bars. That t = 0 offset breaks apart as soon as the market moves."
    ),
    # Tab 3: Mesurer — measure_spot_greeks_chart
    "Delta (∂V / ∂S)": "Delta (∂V / ∂S)",
    "Variation de la valeur de la note pour une hausse de 1 point du sous-jacent, exprimée en pourcentage du nominal par point de spot.": (
        "Change in note value for a 1-point rise in the underlying, expressed in percent of notional per spot point."
    ),
    "Le delta indique la pente locale de la note et fixe la position en sous-jacent à détenir pour se couvrir. Ses pics se concentrent autour des barrières à l’approche des dates d’observation.": (
        "Delta gives the note's local slope and sets the underlying hedge position. Its peaks concentrate around barriers approaching observation dates."
    ),
    "Gamma (∂²V / ∂S²)": "Gamma (∂²V / ∂S²)",
    "Taux de variation du delta par rapport au spot (convexité de la note), exprimé en pourcentage du nominal par point de spot au carré.": (
        "Rate of change of delta with respect to spot (note convexity), in percent of notional per squared spot point."
    ),
    "Des pics aigus rouges ou bleus signalent le risque de pin près d’une barrière ou d’un plafond\u202f: le delta change alors très vite et la couverture doit être réajustée fréquemment.": (
        "Sharp red or blue spikes signal pin risk near a barrier or cap: delta swings rapidly there and the hedge requires frequent rebalancing."
    ),
    "Vega (∂V / ∂σ)": "Vega (∂V / ∂σ)",
    "Sensibilité de la valeur de la note à une hausse parallèle de 1 point de la volatilité implicite, en pourcentage du nominal par point de vol.": (
        "Sensitivity of note value to a 1-point parallel rise in implied volatility, in percent of notional per vol point."
    ),
    "Selon la position du spot face aux barrières, au rappel ou au plafond, le vega peut changer de signe sur la surface, expliquant pourquoi un seul chiffre global ne suffit pas.": (
        "Depending on spot relative to barriers, autocall, or cap, vega can flip sign across the surface, explaining why a single headline number is never enough."
    ),
    "Choc de volatilité Δσ et vanna": "Volatility shock Δσ & vanna",
    "Décalage parallèle de la volatilité de marché (en points de vol) autour de la ligne pointillée «\u00a0Vol marché\u00a0» (Δσ = 0). La pente du delta selon Δσ reflète le vanna (∂²V / ∂S ∂σ).": (
        'Parallel shift of market volatility (in vol points) around the dotted "Market vol" line (Δσ = 0). The slope of delta along Δσ reflects vanna (∂²V / ∂S ∂σ).'
    ),
    "Lire le relief le long de Δσ montre comment une hausse de volatilité étale les falaises de barrière et déplace le delta directionnel du book.": (
        "Reading the relief along Δσ shows how higher volatility smooths barrier cliffs and shifts the book's directional delta."
    ),
    "Scénario d’état et zone S ≤ KI exclue": "State scenario & excluded S ≤ KI zone",
    "Conditionnement sur le passé déjà réalisé à l’instant t (barrière intacte ou touchée, coupons accumulés en mémoire, ou variante sans plafond).": (
        "Conditioning on path history already realized by time t (intact or breached barrier, stored memory coupons, or uncapped variant)."
    ),
    "L’état acquis transforme la géométrie des Greeks (disparition de la falaise KI dès qu’elle est touchée). En suivi continu intact, la bande grisée S ≤ KI est exclue car incompatible avec l’état.": (
        "Acquired state reshapes Greek geometry (the KI cliff disappears once breached). Under continuous intact monitoring, the shaded S ≤ KI band is excluded as inconsistent with the state."
    ),
    "Point de vue et volatilité stochastique à v₀": (
        "Viewpoint & stochastic volatility at v₀"
    ),
    "Convention de signe entre le desk (vendeur) et l’investisseur (détenteur), ainsi que l’ancrage de la variance instantanée en cours de vie pour les modèles stochastiques.": (
        "Sign convention between the desk (seller) and the investor (holder), plus the mid-life anchor of instantaneous variance for stochastic-vol models."
    ),
    "Changer le point de vue inverse bleu (négatif) et rouge (positif) sur les Greeks sans changer la valeur. Pour les coupes en cours de vie des modèles à vol stochastique, la variance initiale reste maintenue à v₀ (décalée de Δσ).": (
        "Switching viewpoint flips blue (negative) and red (positive) on Greeks without altering value. On mid-life cuts of stochastic-vol models, starting variance stays anchored at v₀ (shifted by Δσ)."
    ),
    # Tab 3: Mesurer — measure_spot_greeks_compare_chart
    "Échelle synchronisée multi-scénarios": "Synchronized multi-scenario scale",
    "Verrouillage d’une même borne verticale et d’une même palette centrée sur zéro pour tous les scénarios comparés à chaque date t.": (
        "Locking one shared vertical bound and zero-centered color scale across every compared scenario at each time t."
    ),
    "En vues Reliefs 3D et Cartes 2D, des couleurs identiques correspondent exactement aux mêmes amplitudes, évitant tout biais d’échelle entre panneaux.": (
        "In 3D Reliefs and 2D Maps views, identical colors map to the exact same magnitudes, preventing any scale bias across panels."
    ),
    "Surface d’écart (B − A)": "Difference surface (B − A)",
    "Différence exacte point par point entre la sensibilité du scénario B et celle du scénario de référence A sur toute la grille spot × Δσ.": (
        "Exact pointwise difference between scenario B's sensitivity and baseline scenario A's sensitivity across the entire spot × Δσ grid."
    ),
    "En vue Écart, le rouge indique B supérieur à A, le bleu B inférieur à A et le blanc l’absence d’effet local du changement de scénario.": (
        "In Difference view, red shows B above A, blue shows B below A, and white marks zero local impact from the scenario change."
    ),
    "Coupes 2D superposées à Δσ choisi": "Overlaid 2D slices at chosen Δσ",
    "Tranches en fonction du spot extraites à un niveau fixe de choc de volatilité (par défaut Δσ = 0), doublées des courbes d’écart Scénario − Référence.": (
        "Spot slices extracted at one fixed volatility shock (default Δσ = 0), paired with Scenario − Baseline difference curves."
    ),
    "Le panneau du haut superpose les courbes de chaque scénario et celui du bas trace directement leur écart pour lire précisément les ruptures près des seuils.": (
        "The top panel overlays every scenario's curve and the bottom panel directly plots their spread to read jumps accurately near thresholds."
    ),
    "Réutilisation des mêmes tirages aléatoires pour simuler tous les scénarios comparés sur la même grille.": (
        "Reusing the exact same random draws to simulate every compared scenario on the same grid."
    ),
    "Les CRN éliminent le bruit numérique dans B − A afin que chaque relief mesure l’effet pur d’un franchissement de barrière, de la mémoire de coupons ou d’un plafond.": (
        "CRN cancels numerical noise inside B − A so each relief isolates the pure effect of a barrier breach, memory coupons, or a cap."
    ),
    "Effet d’état acquis (KI, mémoire, plafond)": (
        "Acquired-state effect (KI, memory, cap)"
    ),
    "Changement de régime des Greeks causé par un événement de chemin déjà survenu ou par la suppression d’une clause de plafonnement.": (
        "Regime shift in Greeks caused by a path event that already occurred or by removing a cap clause."
    ),
    "Opposer barrière intacte et barrière touchée isole la disparition du pic de gamma en KI, tandis que les coupons en mémoire amplifient la sensibilité autour du seuil de coupon.": (
        "Contrasting intact vs. breached barrier isolates the disappearance of the KI gamma spike, while memory coupons amplify sensitivity around the coupon barrier."
    ),
    # Tab 3: Mesurer — measure_buckets_chart
    "Vega par bucket (K × T)": "Bucketed vega (K × T)",
    "Sensibilité de la note à un choc de +1 point appliqué à une seule cotation de volatilité implicite de strike K et d’échéance T, en pourcentage du nominal par point de vol.": (
        "Sensitivity of the note to a +1 vol point bump on one single implied-volatility quote at strike K and maturity T, in percent of notional per vol point."
    ),
    "Les reliefs rouges (vega positif) et bleus (vega négatif) localisent exactement quels strikes et maturités portent le risque de volatilité à couvrir dans l’onglet Couvrir.": (
        "Red peaks (positive vega) and blue valleys (negative vega) pinpoint which strikes and maturities carry the volatility risk to hedge in the Hedge tab."
    ),
    "Jacobien de calibration": "Calibration Jacobian",
    "Matrice reliant les paramètres internes d’un modèle (Heston, Merton, Bates, Heston-Nandi) aux cotations vanilles de marché utilisées pour sa calibration.": (
        "Matrix mapping a model's internal parameters (Heston, Merton, Bates, Heston-Nandi) to the vanilla market quotes used to calibrate it."
    ),
    "Il projette les sensibilités paramétriques de la note sur chaque case K × T de la surface, avec un rang maximal borné par le nombre de paramètres du modèle.": (
        "It projects the note's parametric sensitivities onto each K × T surface cell, with maximum rank bounded by the model's parameter count."
    ),
    "Volatilité forward et lecture sous GBM": "Forward volatility & GBM reading",
    "Volatilité implicite propre à chaque tranche d’échéance future, utilisée sous GBM qui suppose une volatilité indépendante du strike.": (
        "Implied volatility specific to each future maturity interval, used under GBM which assumes volatility does not vary with strike."
    ),
    "Sous GBM, le graphique affiche des barres par intervalle de maturité (avec erreurs types)\u202f: le modèle voit la structure par terme mais ignore le skew. Sous NGARCH-Q, seul un vega parallèle global est mesuré.": (
        "Under GBM, the chart shows bars by maturity interval (with standard errors): the model sees term structure but ignores skew. Under NGARCH-Q, only one parallel global vega is measured."
    ),
    "Déplacement contrôlé d’une clause du produit (barrière KI décalée de 10 points, ou déplacement et ajout de plafond) pour observer la redistribution du vega par strike.": (
        "Controlled shift of one product clause (KI barrier shifted by 10 points, or cap shift and cap addition) to inspect how vega redistributes across strikes."
    ),
    "Activée dans les paramètres d’affichage, cette vue compare les barres grises (avant) et violettes (après) sur la même échelle pour montrer comment le risque de vol suit les seuils du contrat.": (
        "Enabled in display settings, this view compares gray (before) and purple (after) bars on the same scale to show how vol risk tracks contract thresholds."
    ),
    "Signe du vega et cible de couverture": "Vega sign & hedging target",
    "Convention distinguant un vega acheteur (positif) d’un vega vendeur (négatif) selon le point de vue actif.": (
        "Convention separating long vega (positive) from short vega (negative) under the active viewpoint."
    ),
    "Deux modèles affichant le même vega total peuvent concentrer leurs pics sur des strikes différents, imposant des choix d’options vanilles distincts pour la réplication.": (
        "Two models with the same total vega can concentrate their peaks on different strikes, calling for different vanilla option hedges."
    ),
    # Tab 3: Mesurer — measure_vol_surface_chart
    "Volatilité implicite σ(K, T)": "Implied volatility σ(K, T)",
    "Volatilité unique à injecter dans la formule de Black-Scholes pour égaler le prix de marché d’une option vanille de strike K et d’échéance T.": (
        "Unique volatility plugged into the Black-Scholes formula to match the market price of a vanilla option at strike K and maturity T."
    ),
    "Cette surface du marché synthétique fixe le prix de chaque option vanille liquide et ancre la calibration commune de tous les modèles de l’application.": (
        "This synthetic market surface sets the price of every liquid vanilla option and anchors the shared calibration of all models in the app."
    ),
    "Skew (asymétrie en strike)": "Skew (strike asymmetry)",
    "Hausse de la volatilité implicite lorsque le strike baisse sous le spot, reflétant la cherté des puts protecteurs et la corrélation négative entre spot et volatilité.": (
        "Rise in implied volatility as strike falls below spot, reflecting expensive downside puts and negative spot-volatility correlation."
    ),
    "Sur le relief 3D comme sur les courbes de niveau, l’aile gauche (strikes bas) s’élève nettement au-dessus de la monnaie.": (
        "On both the 3D relief and contour map, the left wing (low strikes) rises sharply above at-the-money levels."
    ),
    "Structure par terme": "Term structure",
    "Évolution de la volatilité implicite et de la pente du skew lorsque l’échéance T s’allonge.": (
        "Evolution of implied volatility and skew slope as maturity T lengthens."
    ),
    "Le skew est très raide aux courtes maturités (sensibles aux chocs brusques) puis s’aplatit progressivement vers les échéances longues jusqu’à 5 ans.": (
        "Skew is very steep at short maturities (sensitive to sudden jumps) and gradually flattens out to 5-year expiries."
    ),
    "Strike relatif (% du spot) et monnaie (ATM)": (
        "Relative strike (% of spot) & ATM"
    ),
    "Prix d’exercice exprimé en pourcentage du spot courant (100\u202f% à la monnaie, inférieur à 100\u202f% pour les strikes baissiers, supérieur à 100\u202f% pour les strikes haussiers).": (
        "Exercise price expressed as a percentage of current spot (100% at the money, below 100% for downside strikes, above 100% for upside strikes)."
    ),
    "Cette normalisation permet de lire directement la volatilité implicite au voisinage immédiat de la barrière KI, du fixing ou du plafond de la note.": (
        "This normalization lets you read implied volatility directly next to the note's KI barrier, fixing, or cap."
    ),
    "Plan plat GBM contre surface calibrée": "Flat GBM plane vs. calibrated surface",
    "Contraste entre un modèle à volatilité constante (GBM) qui ne lit qu’un niveau plat à la monnaie et les modèles calibrés sur toute la nappe.": (
        "Contrast between a constant-volatility model (GBM) reading only a flat ATM level and models calibrated to the full surface."
    ),
    "Ignorer la pente du skew conduit GBM à sous-estimer le prix des options basses qui gouvernent le risque de barrière.": (
        "Ignoring skew slope causes GBM to underprice low-strike options that govern barrier risk."
    ),
    # Tab 4: Couvrir — hedge_buckets_chart
    "Couverture statique par options vanilles": "Static vanilla option hedge",
    "Panier d’options européennes liquides (calls et puts) choisi pour compenser l’exposition en vega par bucket de la note vendue.": (
        "Basket of liquid European calls and puts selected to offset the short note's bucketed vega exposure."
    ),
    "Le relief Avant (note seule) et le relief Après (résiduel) partagent la même échelle\u202f: une couverture efficace aplatit progressivement le relief de droite étape après étape.": (
        "The Before (bare note) and After (residual) reliefs share one scale: an effective hedge flattens the right-hand relief step by step."
    ),
    "Résiduel de vega (norme L2)": "Residual vega (L2 norm)",
    "Pourcentage de la norme euclidienne du vecteur de vega par bucket qui subsiste après ajout des positions du book.": (
        "Percentage of the bucketed vega vector's Euclidean norm remaining after adding the book's option legs."
    ),
    "La courbe du bas part de 100\u202f% à l’étape 0 (note seule) et baisse à chaque option pertinente. Une option ajoutée dans le mauvais sens fait remonter le résiduel.": (
        "The bottom curve starts at 100% at step 0 (bare note) and drops with each helpful leg. Adding an option in the wrong direction pushes residual vega up."
    ),
    "Position ajoutée (marqueur sarcelle)": "Added leg (teal marker)",
    "Option vanille (sens achat ou vente, quantité, strike K et maturité T) qui entre dans le portefeuille à l’étape courante.": (
        "Vanilla option (buy or sell direction, quantity, strike K, and maturity T) entering the portfolio at the current step."
    ),
    "Le marqueur sarcelle pointe le strike et l’échéance de l’option sur le relief résiduel, montrant que chaque vanille agit prioritairement dans sa zone locale.": (
        "The teal marker highlights the option's strike and maturity on the residual relief, showing each vanilla acts primarily in its local neighborhood."
    ),
    "Rendements décroissants des positions": "Diminishing returns across legs",
    "Propriété selon laquelle les premières options piliers éliminent la majeure partie du vega tandis que les suivantes apportent des gains marginaux plus modestes.": (
        "Property that the first pillar options eliminate most of the vega while subsequent legs deliver smaller marginal gains."
    ),
    "En mode optimiseur, les positions sont classées par réduction marginale du résiduel, révélant une chute rapide dès les premières étapes suivie d’un aplatissement.": (
        "In optimizer mode, legs are ranked by marginal residual reduction, revealing a sharp initial drop followed by flattening."
    ),
    "Objectif du défi manuel": "Manual challenge target",
    "Repère pédagogique visant à retirer au moins 70\u202f% du vega (résiduel sous 30\u202f%) avec 3 options au plus et un coût inférieur à 0,30\u202f% du nominal.": (
        "Pedagogical target aimed at removing at least 70% of vega (residual under 30%) using at most 3 options and a cost below 0.30% of notional."
    ),
    "En construction manuelle, la ligne horizontale pointillée situe le seuil des 30\u202f% de résiduel à franchir vers le bas.": (
        "In manual build mode, the dotted horizontal line marks the 30% residual threshold to cross downward."
    ),
    # Tab 4: Couvrir — hedge_profile_chart
    "Valeur rebasée en S₀": "Value rebased at S₀",
    "Variation de valeur V(S) − V(S₀) de la note vendue et de sa couverture par rapport au spot initial, en pourcentage du nominal.": (
        "Value change V(S) − V(S₀) of the short note and its hedge relative to initial spot, in percent of notional."
    ),
    "Le panneau du haut compare les deux courbes de 50\u202f% à 130\u202f% de S₀ afin de vérifier que la couverture suit les mouvements de la note.": (
        "The top panel compares both curves from 50% to 130% of S₀ to verify how closely the hedge tracks the note."
    ),
    "Neutralité en delta (tangence en S₀)": "Delta neutrality (tangency at S₀)",
    "Égalité des deltas entre la note vendue et le book de couverture au spot initial S₀, obtenue en ajustant la jambe en sous-jacent.": (
        "Equality of deltas between the short note and the hedge book at initial spot S₀, achieved by sizing the underlying leg."
    ),
    "Les deux courbes sont tangentes en S = 100\u202f% en haut et se croisent exactement au même niveau sur le panneau Delta en bas.": (
        "Both curves are tangent at S = 100% on top and cross at the exact same level in the Delta panel below."
    ),
    "Écart résiduel et risque de gamma": "Residual gap & gamma risk",
    "Divergence de courbure entre une note exotique (barrières, rappel, plafond) et un book statique d’options vanilles lorsque le spot s’éloigne de S₀.": (
        "Curvature mismatch between an exotic note (barriers, autocall, cap) and a static vanilla book as spot moves away from S₀."
    ),
    "La zone ombrée entre les courbes visualise ce gamma non couvert. Plus l’écart de delta s’ouvre en bas vers les seuils, plus l’écart de valeur se creuse en haut.": (
        "The shaded area between the curves visualizes this unhedged gamma. The wider the delta gap opens near thresholds below, the wider the value gap grows above."
    ),
    "Strikes du book (losanges noirs)": "Book strikes (black diamonds)",
    "Prix d’exercice des options vanilles effectivement présentes dans le portefeuille de couverture actif.": (
        "Exercise prices of the vanilla options currently held in the active hedge portfolio."
    ),
    "Les losanges noirs et leurs repères verticaux situent les coudes de la couverture face aux seuils clés de la fiche produit.": (
        "Black diamonds and their vertical markers locate the hedge's kinks relative to key product thresholds."
    ),
    "Note vendue contre couverture construite": "Short note vs. built hedge",
    "Mise en regard du passif vendu par le desk et du portefeuille répliquant (vanilles et sous-jacent) sous le modèle actif.": (
        "Side-by-side comparison of the desk's sold liability and the replicating portfolio (vanillas plus underlying) under the active model."
    ),
    "Un écart faible sur une large plage de spot signale une réplication solide, alors qu’un décrochage brutal près d’une barrière annonce un fort besoin de rebalancement.": (
        "A tight gap over a wide spot range signals robust replication, whereas a sudden break near a barrier warns of heavy rebalancing needs."
    ),
    # Tab 4: Couvrir — hedge_sweep_chart
    "Coût de mise en place (demi-fourchettes)": "Setup cost (half-spreads)",
    "Coût de transaction supporté à l’ouverture du book, somme des demi-fourchettes achat-vente pondérées par la quantité absolue de chaque option négociée.": (
        "Transaction cost paid when opening the book, equal to the sum of bid-ask half-spreads weighted by each traded option's absolute size."
    ),
    "L’axe horizontal exprime ce coût en pourcentage du nominal. Se déplacer vers la gauche économise de la marge commerciale.": (
        "The horizontal axis shows this cost in percent of notional. Moving left preserves commercial margin."
    ),
    "Résiduel de vega (% de la norme)": "Residual vega (% of norm)",
    "Part du risque de vega par bucket qui demeure non neutralisée par le portefeuille d’options retenu.": (
        "Share of bucketed vega risk left unneutralized by the selected option portfolio."
    ),
    "L’axe vertical mesure ce risque résiduel. Descendre vers le bas améliore la neutralisation des buckets de volatilité.": (
        "The vertical axis measures that residual risk. Moving downward improves volatility-bucket neutralization."
    ),
    "Frontière efficace de l’optimiseur": "Optimizer efficient frontier",
    "Courbe de Pareto regroupant les portefeuilles non dominés qui atteignent le plus faible résiduel pour chaque niveau de coût.": (
        "Pareto curve gathering non-dominated portfolios that achieve the lowest residual vega for each cost level."
    ),
    "Tout point situé au-dessus et à droite de la courbe violette est dominé\u202f: on peut obtenir à la fois moins de résidu et un coût inférieur.": (
        "Any point above and to the right of the purple curve is dominated: you can achieve both lower residual risk and lower cost."
    ),
    "Coefficient qui pondère la pénalité de coût de transaction dans l’objectif de l’optimiseur face à la réduction du résiduel.": (
        "Coefficient weighting the transaction-cost penalty inside the optimizer objective against residual-vega reduction."
    ),
    "Chaque point de la frontière correspond à un poids du coût différent\u202f: l’augmenter réduit le nombre d’options et le coût au prix d’un résiduel légèrement supérieur.": (
        "Each frontier point matches a different cost weight: raising it cuts option count and cost in exchange for slightly higher residual vega."
    ),
    "Trajectoire du book actif et zone du défi": "Active book path & challenge zone",
    "Suite des positions ajoutées (de 0 option jusqu’au losange orange du book courant) comparée à l’objectif du défi manuel.": (
        "Sequence of added legs (from 0 options up to the current book's orange diamond) compared against the manual challenge target."
    ),
    "Les points numérotés suivent l’efficacité de chaque ajout. En mode manuel, le cadre en bas à gauche délimite la zone du défi (coût sous 0,30\u202f% et résiduel sous 30\u202f%).": (
        "Numbered dots track each leg's impact. In manual mode, the bottom-left box outlines the challenge zone (cost under 0.30% and residual under 30%)."
    ),
    # Tab 5: Backtester — backtest_stress_surface_chart
    "Stress combiné spot × vol à t = 0": "Combined spot × vol stress at t = 0",
    "Choc instantané à la date d’émission combinant un saut du spot et un déplacement parallèle de la volatilité implicite, mesuré en P&L net du desk (% du nominal).": (
        "Instantaneous shock at inception combining a spot jump with a parallel implied-volatility shift, measured in net desk P&L (% of notional)."
    ),
    "Les deux reliefs (Avant note seule, Après book couvert) partagent la même échelle centrée sur zéro (rouge = perte, bleu = gain) pour apprécier immédiatement la réduction des pertes.": (
        "Both reliefs (Before bare note, After hedged book) share one zero-centered scale (red = loss, blue = gain) to judge loss reduction at a glance."
    ),
    "Plateau central et rupture aux extrêmes": "Central plateau & extreme breakdown",
    "Profil typique d’une couverture calibrée sur les sensibilités locales\u202f: neutre autour de l’origine mais sensible aux chocs extrêmes.": (
        "Typical profile of a hedge calibrated to local sensitivities: neutral around the origin yet exposed to extreme shocks."
    ),
    "Un centre pâle et plat confirme la neutralité locale en delta et vega, tandis que les coins rouges aux extrêmes révèlent où la couverture statique cède.": (
        "A pale flat center confirms local delta and vega neutrality, while red outer corners expose where the static hedge breaks down."
    ),
    "Gamma et vanna résiduels": "Residual gamma & vanna",
    "Sensibilités d’ordre deux qui subsistent après couverture\u202f: le gamma gouverne la courbure face aux grands sauts de spot et le vanna le couplage entre saut de spot et choc de volatilité.": (
        "Second-order sensitivities remaining after hedging: gamma governs curvature under large spot jumps and vanna governs spot-jump × volatility-shock coupling."
    ),
    "La courbure le long de l’axe Saut du spot traduit le gamma résiduel, et la pente dans les coins krach (baisse du spot + hausse de vol) expose le vanna résiduel.": (
        "Curvature along the Spot jump axis reflects residual gamma, and the slope in crash corners (spot drop + vol spike) exposes residual vanna."
    ),
    "Scénario de crise actif (point noir)": "Active crisis scenario (black dot)",
    "Point de choc (saut du spot, Δσ) piloté par les boutons de crise et les curseurs de la barre latérale.": (
        "Shock coordinate (spot jump, Δσ) controlled by the crisis presets and sidebar sliders."
    ),
    "Le marqueur noir se déplace en direct sur les deux surfaces pour comparer le P&L de la note seule à celui du book couvert sur la crise testée.": (
        "The black marker moves live across both surfaces to compare bare-note P&L against hedged-book P&L under the tested crisis."
    ),
    "Chocs isolés (Δσ = 0 et saut = 0)": "Isolated shocks (Δσ = 0 & jump = 0)",
    "Coupes passant par l’origine permettant de dissocier un saut pur du spot à vol fixe d’un choc pur de volatilité à spot fixe.": (
        "Slices through the origin separating a pure spot jump at fixed vol from a pure volatility shock at fixed spot."
    ),
    "La vue Chocs isolés (ou les axes zéro sur les contours) identifie si la perte résiduelle provient surtout du directionnel ou de la volatilité.": (
        "The Isolated shocks view (or zero axes on contours) identifies whether residual loss comes mostly from direction or volatility."
    ),
    # Tab 4 & Tab 5 updated glossary entries (hedge_profile_chart, hedge_sweep_chart, backtest_stress_surface_chart)
    "Bilan des 4 Grecs en S₀ (chocs étalons)": "4-Greek balance at S₀ (standard shocks)",
    "Impacts P&L comparables en pourcentage du nominal à S₀ pour Delta (+5 % spot), Gamma (±10 % spot), Vega (+5 pts vol) et Theta (1 mois), en signe du desk.": (
        "Comparable P&L impacts in percent of notional at S₀ for Delta (+5% spot), Gamma (±10% spot), Vega (+5 vol pts), and Theta (1 month), in desk sign."
    ),
    "Le panneau supérieur affiche Note vendue, Couverture et Résiduel net (Note + Couverture = Net) sur une échelle unique afin de repérer immédiatement le risque résiduel dominant.": (
        "The top panel plots Sold note, Hedge, and Net residual (Note + Hedge = Net) on one shared scale to spot the dominant residual risk immediately."
    ),
    "Arbitrage Gamma–Theta (convexité contre portage)": "Gamma–Theta trade-off (convexity vs. carry)",
    "Relation fondamentale selon laquelle acheter de la convexité (gamma positif) protège contre les grands écarts de spot mais coûte du portage temporel (theta négatif) chaque mois.": (
        "Core trade-off whereby buying convexity (positive gamma) cushions large spot moves at the cost of monthly time decay (negative theta)."
    ),
    "Comparer les barres Gamma et Theta en haut révèle si le book paie ou encaisse du portage temporel pour amortir la courbure de la note structurée.": (
        "Comparing the Gamma and Theta bars on top shows whether the book pays or collects time carry to cushion the structured note's curvature."
    ),
    "Profil spot commutable (Gamma, Delta, Vega, Valeur)": "Switchable spot profile (Gamma, Delta, Vega, Value)",
    "Coupe selon le niveau du sous-jacent comparant la note vendue et la couverture construite sur le Gamma, le Delta, le Vega (vanna) ou la valeur rebasée V(S) − V(S₀).": (
        "Spot slice comparing the sold note and constructed hedge on Gamma, Delta, Vega (vanna), or rebased value V(S) - V(S₀)."
    ),
    "Le panneau inférieur suit la métrique choisie au-dessus du graphique. La zone ombrée entre les deux courbes visualise l’écart résiduel qui s’ouvre loin de S₀.": (
        "The bottom panel tracks the metric chosen above the chart. The shaded area between both curves visualizes the residual gap opening away from S₀."
    ),
    "Neutralité locale en S₀ contre risque de barrière": "Local S₀ neutrality vs. barrier risk",
    "Annulation du Delta et du Vega au spot initial S₀, qui ne garantit pas l’alignement des sensibilités lorsque le spot se rapproche d’une barrière ou d’un plafond.": (
        "Zeroing Delta and Vega at initial spot S₀ does not guarantee matched sensitivities once spot approaches a barrier or cap."
    ),
    "Même quand la barre Delta en haut vaut zéro, un écart marqué sur le profil Gamma ou Vega près d’un seuil indique où la couverture décrochera en cas de mouvement brusque.": (
        "Even when the top Delta bar is zero, a wide Gamma or Vega gap near a threshold reveals where the hedge will drift during a sharp move."
    ),
    "Carte du book (K × T) et poids en vega": "Book K × T map & vega weight",
    "Positionnement de chaque option active par strike (% du spot) et échéance (années), avec un diamètre proportionnel à sa contribution au bouclier vega.": (
        "Placement of each active option by strike (% of spot) and maturity (years), sized in proportion to its contribution to the vega shield."
    ),
    "Sur le panneau gauche, sarcelle désigne un achat, orange une vente, un cercle un call et un losange un put. Sous modèles à smile 2D, le fond discret situe le vega de la note.": (
        "On the left panel, teal marks a buy, orange a sell, circle a call, and diamond a put. Under 2D smile models, the subtle backdrop locates note vega."
    ),
    "Escalier de survie du bouclier vega": "Vega shield survival staircase",
    "Courbe en marches mesurant, pour chaque instant t entre 0 et T, la fraction du poids vega initial encore portée par des options non expirées.": (
        "Step curve measuring, at every time t from 0 to T, the share of initial vega weight still carried by unexpired options."
    ),
    "Sur le panneau droit, l’escalier part de 100 % en t = 0 et recule à chaque échéance de vanille, révélant les périodes où la note reste partiellement ou totalement nue.": (
        "On the right panel, the staircase starts at 100% at t = 0 and steps down at each vanilla expiry, exposing windows where the note is partially or fully naked."
    ),
    "Décalage de maturité et calendrier de la note": "Maturity mismatch & note calendar",
    "Écart entre les échéances des vanilles choisies pour couvrir les buckets et le calendrier réel de la note (dates d’observation, premier rappel et maturité finale T).": (
        "Gap between the maturities of vanillas chosen to hedge buckets and the note's actual schedule (observation dates, first call, and final maturity T)."
    ),
    "Les repères verticaux pointillés et la zone grisée avant le premier rappel montrent si les options expirent trop tôt avant T ou risquent de survivre à un rappel anticipé.": (
        "Vertical dotted markers and the shaded non-call window show whether options expire too early before T or risk outliving an early autocall."
    ),
    "Frontière efficace coût–résidu (vue secondaire)": "Cost–residual efficient frontier (secondary view)",
    "Courbe de Pareto regroupant les portefeuilles de l’optimiseur qui atteignent le plus faible résiduel de vega pour chaque niveau de coût en demi-fourchettes.": (
        "Pareto curve gathering optimizer portfolios that reach the lowest residual vega for each half-spread cost level."
    ),
    "Accessible dans les paramètres d’affichage de l’architecture, elle situe le book courant face aux portefeuilles optimaux et au cadre du défi manuel (coût sous 0,30 %, résiduel sous 30 %).": (
        "Available inside architecture display settings, it compares the current book against optimal portfolios and the manual challenge box (cost under 0.30%, residual under 30%)."
    ),
    "Indiqué au survol de chaque bulle et dans le tableau des lignes, ce coût pèse directement sur la marge d’émission et guide l’arbitrage sur la frontière coût–résidu.": (
        "Shown on bubble hover and in the leg table, this cost directly weighs on issuance margin and guides the trade-off along the cost–residual frontier."
    ),
    "Stress combiné 3D animé dans le temps": "Time-animated 3D combined stress",
    "Choc simultané du spot et de la volatilité implicite évalué à plusieurs instants t jusqu’à l’échéance, sur la note seule et le book couvert (% du nominal).": (
        "Joint spot and implied-volatility shock evaluated across multiple timestamps t up to maturity, for both the bare note and hedged book (% of notional)."
    ),
    "Les deux surfaces 3D partagent une échelle verticale et des couleurs verrouillées (rouge = perte du desk, bleu = gain) sur toute l’animation afin de suivre la perte de résistance.": (
        "Both 3D surfaces share a locked vertical scale and color mapping (red = desk loss, blue = gain) throughout the animation to track resilience decay."
    ),
    "Courbe inférieure mesurant, au scénario de crise actif, l’évolution du P&L net couvert face à la note seule au fil du temps écoulé t.": (
        "Bottom curve tracking, at the active crisis scenario, hedged net P&L versus the bare note over elapsed time t."
    ),
    "À t = 0, le book couvert amortit le choc. À mesure que le temps avance, le marqueur sarcelle suit la convergence progressive de la courbe couverte vers la note seule.": (
        "At t = 0, the hedged book cushions the shock. As time advances, the teal marker tracks the hedged curve converging back toward the bare note."
    ),
    "Expiration des vanilles courtes (Tₘ ≤ t)": "Short-vanilla expiry (Tₘ ≤ t)",
    "Extinction définitive d’une option du book dès que le temps écoulé atteint sa maturité Tₘ, retirant immédiatement sa protection contre les chocs ultérieurs.": (
        "Permanent expiration of a book option once elapsed time reaches its maturity Tₘ, immediately removing its cushion against future shocks."
    ),
    "Les traits verticaux pointillés (« exp. N opt. ») localisent chaque palier de dissipation sur la courbe du bas et expliquent les décrochages soudains du relief couvert.": (
        'Vertical dashed lines ("exp. N opt.") mark each dissipation step on the bottom curve and explain sudden jumps on the hedged surface.'
    ),
    "Régime de barrière KI (intacte contre touchée)": "KI barrier regime (intact vs. hit)",
    "Bascule entre une barrière KI encore intacte en cours de vie et un état où la barrière a déjà été franchie, transformant le put barrière en put vanille activé.": (
        "Toggle between a mid-life intact KI barrier and an already-breached state that turns the barrier put into an activated vanilla put."
    ),
    "Accessible dans les paramètres d’affichage du stress sur les notes à barrière continue ou discrète, ce sélecteur montre la rupture de tenue du hedge statique après touche KI.": (
        "Available inside stress display settings on continuous or discrete barrier notes, this toggle shows how static hedge resilience shifts after a KI hit."
    ),
    "Convexité autour du plancher et du plafond": "Convexity around floor & cap",
    "Variation de la courbure d’un billet à capital protégé entre le strike initial (gamma positif) et le plafond éventuel (gamma négatif) au fil du temps restant.": (
        "Change in curvature of a capital-protected note between the initial strike (positive gamma) and optional cap (negative gamma) as remaining time shrinks."
    ),
    "À mesure que l’échéance approche, les pentes autour du plancher et du plafond se raidissent sur le relief 3D, testant la tenue des calls statiques du book.": (
        "As maturity approaches, slopes around the floor and cap steepen on the 3D relief, testing how well the book's static calls hold up."
    ),
    "Scénario actif, contours 2D et chocs isolés": "Active scenario, 2D contours & isolated shocks",
    "Point de crise (saut du spot, Δσ) piloté depuis la barre latérale et vues alternatives en courbes de niveau 2D ou en coupes par facteur isolé à t = 0.": (
        "Crisis point (spot jump, Δσ) driven from the sidebar, plus alternative 2D contour and t = 0 single-factor shock views."
    ),
    "Le point noir suit le scénario choisi sur les deux surfaces 3D, tandis que les vues Contours et Chocs isolés séparent le risque directionnel du risque de volatilité.": (
        "The black dot tracks the chosen scenario on both 3D surfaces, while Contours and Isolated shocks views separate directional risk from volatility risk."
    ),
    # Tab 5: Backtester — backtest_hist_chart
    "Distribution logarithmique du P&L du desk": "Log-scale desk P&L distribution",
    "Répartition sur les trajectoires simulées du P&L net actualisé du desk vendeur (en pourcentage du nominal), tracée avec un axe vertical logarithmique.": (
        "Distribution across simulated paths of the selling desk's discounted net P&L (in percent of notional), plotted on a logarithmic vertical axis."
    ),
    "L’échelle logarithmique amplifie les queues rares à gauche afin que les pertes extrêmes ne disparaissent pas derrière le pic central.": (
        "The log scale magnifies rare left-tail events so extreme losses do not vanish behind the central peak."
    ),
    "Écart type du P&L": "P&L standard deviation",
    "Mesure moyenne de la dispersion des résultats autour de la moyenne sur l’ensemble des trajectoires simulées.": (
        "Average measure of outcome dispersion around the mean across all simulated paths."
    ),
    "Présenté dans le premier groupe de barres à droite, il résume la volatilité courante du book mais ne suffit jamais à juger le risque extrême.": (
        "Shown in the first right-hand bar group, it summarizes routine book volatility but never suffices to judge tail risk."
    ),
    "VaR 99\u202f% (Value at Risk)": "99% VaR (Value at Risk)",
    "Niveau de perte qui n’est dépassé que dans 1\u202f% des pires scénarios simulés, exprimé en perte positive (% du nominal).": (
        "Loss level exceeded in only the worst 1% of simulated paths, expressed as a positive loss (% of notional)."
    ),
    "Repérée par un trait vertical sur l’histogramme (en −VaR) et par le deuxième groupe de barres à droite, elle mesure le seuil d’entrée dans la queue de perte.": (
        "Marked by a vertical line on the histogram (at −VaR) and the second right-hand bar group, it measures the entry threshold into the loss tail."
    ),
    "CVaR 99\u202f% (Expected Shortfall)": "99% CVaR (Expected Shortfall)",
    "Perte moyenne observée dans le pire 1\u202f% des scénarios simulés, toujours supérieure ou égale à la VaR 99\u202f%.": (
        "Average loss observed across the worst 1% of simulated paths, always greater than or equal to 99% VaR."
    ),
    "Placée le plus à gauche sur la distribution et à droite dans la synthèse, elle quantifie la sévérité moyenne des pires pertes du desk.": (
        "Placed furthest left on the distribution and rightmost in the summary, it quantifies the average severity of the desk's worst losses."
    ),
    "Non couvert, statique tenu et statique débouclé au rappel": (
        "Unhedged, static held & static unwound at call"
    ),
    "Trois books comparés sur les mêmes trajectoires\u202f: note seule, vanilles tenues jusqu’à leur propre échéance, ou vanilles revendues au prix de marché dès un rappel anticipé.": (
        "Three books compared on identical paths: bare note, vanillas held to their own expiry, or vanillas sold back at market price upon an early call."
    ),
    "Sur une note rappelable, conserver les vanilles après un rappel crée une position nue qui gonfle la queue à 99\u202f%. Les déboucler au rappel (courbe tiretée et barres claires) réduit nettement la VaR et la CVaR.": (
        "On a callable note, keeping vanillas alive after an autocall leaves a naked position that bloats the 99% tail. Unwinding them at call (dashed curve and light bars) sharply cuts VaR and CVaR."
    ),
    "Nuage spot final et partage rappelées vs non rappelées": (
        "Terminal-spot scatter & called vs. non-called split"
    ),
    "Vues complémentaires reliant le P&L au niveau final du sous-jacent ou séparant la dispersion des trajectoires rappelées de celles allant à maturité.": (
        "Complementary views linking P&L to terminal underlying spot or separating called-path dispersion from paths reaching maturity."
    ),
    "Disponibles dans les paramètres d’affichage, elles distinguent les pertes dues à une chute sous la barrière KI de celles dues à la survie des vanilles après un rappel.": (
        "Available in display settings, they separate losses from a drop below the KI barrier from losses caused by surviving vanillas after an autocall."
    ),
    # Tab 5: Backtester — backtest_replay_chart
    "Événements de trajectoire (✓, ✗, ◆, ★)": "Path events (✓, ✗, ◆, ★)",
    "Glyphes marquant les dates clés vécues par la note\u202f: coupon payé (✓), coupon manqué (✗), touche de la barrière KI (◆) et rappel anticipé (★).": (
        "Glyphs marking key dates along the note's life: coupon paid (✓), coupon missed (✗), KI barrier breach (◆), and early autocall (★)."
    ),
    "Affichés sur le panneau supérieur face aux niveaux du contrat, ils expliquent instantanément chaque saut ou décrochage visible dans le panneau inférieur.": (
        "Plotted in the top panel against contract levels, they immediately explain every jump or drop visible in the bottom panel."
    ),
    "Valeur de la note (courbe noire)": "Note value (black curve)",
    "Valorisation mark-to-market de la note à chaque date du scénario rejoué, en pourcentage du nominal.": (
        "Mark-to-market valuation of the note at each date of the replayed scenario, in percent of notional."
    ),
    "Ses amples oscillations au fil du spot et des barrières servent de référence pour juger combien les books couverts restent proches de zéro.": (
        "Its wide swings across spot and barriers serve as a visual benchmark for how tightly hedged books stay near zero."
    ),
    "Résultat cumulé du desk vendeur qui porte la note sans aucune couverture optionnelle ni en sous-jacent.": (
        "Cumulative P&L of the selling desk holding the short note with neither option nor underlying hedges."
    ),
    "Il évolue en miroir de la note et encaisse intégralement les chocs de marché et les franchissements de barrière.": (
        "It moves as a mirror image of the note and absorbs every market shock and barrier breach in full."
    ),
    "Book statique et survie des vanilles au rappel": (
        "Static book & vanilla survival at call"
    ),
    "Couverture initiale (vanilles et sous-jacent) mise en place à t = 0 puis laissée figée sans réajustement ni débouclage.": (
        "Initial hedge (vanillas and underlying) put on at t = 0 and left frozen with no rebalancing or unwind."
    ),
    "Elle suit la note en moyenne tant qu’elle reste vivante, mais après un rappel anticipé (★) la note s’éteint tandis que les vanilles restent ouvertes et exposent le desk au marché seul.": (
        "It tracks the note on average while alive, yet after an early call (★) the note terminates while the vanillas stay open and expose the desk outright."
    ),
    "Book statique + delta (rebalancement et débouclage)": (
        "Static + delta book (rebalancing & unwind)"
    ),
    "Gestion dynamique qui réajuste périodiquement la position en sous-jacent pour neutraliser le delta courant et revend les vanilles dès qu’un rappel anticipé éteint la note.": (
        "Dynamic management that periodically rebalances the underlying leg to neutralize live delta and sells back the vanillas as soon as an early call ends the note."
    ),
    "La courbe tiretée reste nettement plus proche de zéro tout au long du scénario et se fige immédiatement au rappel (★), supprimant toute dérive ultérieure.": (
        "The dashed curve hugs zero much more tightly throughout the scenario and freezes immediately at call (★), eliminating any post-call drift."
    ),
    # --- Finance-native French terminology aliases ---
    'Structurer une note, la pricer, mesurer ses sensibilités, la couvrir par des vanilles, puis backtester le book hedgé.': 'Structure a note, price it, measure its sensitivities, hedge it with vanillas, and backtest the hedged book.',
    'Composantes par scénario': 'Blocks by scenario',
    'Trajectoire des composantes dans le temps': 'Building-block trajectory over time',
    'Coût en demi-spread': 'Half-spread cost',
    'Demi-<br>spread': 'Half-<br>spread',
    'Prime encaissée moins les flux actualisés de la note. Proche de 0 quand le backtest suit le modèle du prix (bruit Monte-Carlo).': 'Upfront premium minus discounted note cash flows. Near 0 when replay follows the pricing model (Monte-Carlo noise).',
    'Valeur des vanilles sous le modèle de backtest, moins leur prix mid coté.': 'Vanilla value under the replay model minus their listed mid price.',
    'Σ demi-spread bid-ask × |quantité|, payé à la mise en place.': 'Σ half-spread × |quantity|, paid at inception.',
    'Surface 3D du stress combiné, note seule vs book hedgé': '3D combined stress relief, unhedged vs. hedged',
    'Évolution du hedge au choc actif': 'Hedge evolution at active shock',
    'Situe les zones de forte exposition actions (discontinuité KI, seuils de coupon) et les zones plates où la note est rappelée ou plafonnée.': 'Highlights high equity-exposure zones (KI cliff, coupon thresholds) and flat zones where the note is called or capped.',
    'La note va jusqu’à l’échéance': 'Note lives to maturity',
    'La discontinuité KI se raidit quand τ tend vers 0': 'The KI cliff steepens as τ approaches 0',
    'Après une touche de la barrière KI ◆, le profil de la note change brutalement de régime. Le delta hedging s’adapte au nouveau delta alors que le hedge statique figé décroche.': "After a KI barrier hit ◆, the note's payoff regime shifts abruptly. Delta rebalancing adapts to the new delta while the frozen static hedge drifts away.",
    'Comprendre le backtest d’un hedge structuré': 'Understanding structured-note hedge backtesting',
    'Des Greeks locaux au P&L réalisé': 'From local Greeks to realized P&L',
    'Le delta hedging rapproche nettement le P&L final de zéro, mais exige des ajustements réguliers en actions. En pratique, le desk arbitre entre tracking error et frais de transaction.': 'Delta rebalancing pulls terminal P&L much closer to zero, but requires regular equity adjustments. In practice, the desk balances tracking error against transaction costs.',
    'Le même marché backteste la note seule (non couverte), le hedge statique tenu jusqu’à l’échéance des vanilles, le même hedge débouclé au rappel, puis une version rebalancée en delta sur une trajectoire.': 'The same market replays the bare note (unhedged), the static hedge held to vanilla expiry, the same hedge unwound at autocall, and a delta-rebalanced version along a single path.',
    'Le panneau supérieur suit le sous-jacent face aux niveaux du term sheet (✓ coupon payé, ✗ manqué, ◆ touche KI, ★ rappel). Le panneau inférieur compare au même instant l’évolution du P&L des trois stratégies.': 'The top panel tracks spot against term-sheet levels (✓ coupon paid, ✗ missed, ◆ KI hit, ★ autocall). The bottom panel compares the simultaneous P&L evolution of all three strategies.',
    'Les books comparés': 'Books compared',
    'Paliers d’expiration des vanilles courtes': 'Short-vanilla expiry steps',
    'Quand le sous-jacent oscille autour du niveau de départ ou du plafond, le delta hedging ajuste en continu le nombre d’actions pour maintenir le P&L net près de l’équilibre.': 'As spot oscillates around the starting level or cap, delta rebalancing continuously adjusts the equity position to keep net P&L near break-even.',
    'Sous le modèle du prix, la prime et les flux espérés se compensent en moyenne. Le coût en demi-spread bid-ask décale légèrement la moyenne à gauche en échange d’un P&L bien moins dispersé.': 'Under the pricing model, the upfront premium and expected cash flows offset on average. The half-spread cost nudges the mean slightly left in exchange for much tighter P&L dispersion.',
    'Sur un billet à capital protégé, le hedge statique suit la hausse jusqu’à l’échéance sans rappel anticipé. Le backtest teste surtout son comportement près du strike de départ et du plafond.': 'On a capital-protected note, the static hedge tracks upside to maturity with no early call. Backtesting primarily tests how well it holds near the starting strike and cap.',
    'Sur un reverse convertible, il n’y a pas de rappel anticipé mais une discontinuité brutale à la barrière KI. Le backtest mesure la résistance du book quand le sous-jacent traverse cette barrière.': 'On a reverse convertible, there is no early call, but there is a sharp cliff at the KI barrier. Backtesting measures how well the book holds when spot crosses that barrier.',
    'Bilan des 4 Greeks en S₀ (chocs étalons)': '4-Greek balance at S₀ (standard shocks)',
    'Book statique et vanilles ouvertes après rappel': 'Static book & vanilla survival at call',
    'Composante obligataire qui ne dépend que du taux sans risque et de l’échéance, et conserve donc exactement la même valeur sous tous les modèles.': 'Bond block depending only on the risk-free rate and maturity, so it keeps the exact same value under every model.',
    'Contraste entre un modèle à volatilité constante (GBM) qui ne lit qu’un niveau plat ATM et les modèles calibrés sur toute la nappe.': 'Contrast between a constant-volatility model (GBM) reading only a flat ATM level and models calibrated to the full surface.',
    'Courbe de Pareto regroupant les portefeuilles de l’optimiseur qui atteignent le plus faible résiduel de vega pour chaque niveau de coût en demi-spread bid-ask.': 'Pareto curve gathering optimizer portfolios that reach the lowest residual vega for each half-spread cost level.',
    'Coût de mise en place (demi-spread bid-ask)': 'Setup cost (half-spreads)',
    'Coût de transaction supporté à l’ouverture du book, somme des demi-spreads bid-ask pondérés par la quantité absolue de chaque option négociée.': "Transaction cost paid when opening the book, equal to the sum of bid-ask half-spreads weighted by each traded option's absolute size.",
    'C’est la composante socle du panneau 1, plate en fonction du spot courant Sₜ et identique sous tous les modèles. Quand le temps t avance vers l’échéance T, sa valeur remonte régulièrement vers son remboursement final (effet pull-to-par).': 'It is the base block in Panel 1, flat across current spot Sₜ and identical across every model. As time t approaches maturity T, its value climbs steadily toward final redemption (pull-to-par).',
    'C’est la courbe nette en panneau 3, la barre encadrée de la cascade et la grandeur comparée en mode multi-scénarios. En cours de vie, la balance financement la présente comme valeur de marché (dette émetteur) face aux composantes actives.': 'It is the net dashed curve in Panel 3, the framed bar in the cascade, and the quantity compared in multi-scenario mode. Mid-life, the funding balance displays it as market value (issuer debt) opposite the live blocks.',
    'C’est la courbe noire pleine du panneau 3 et de la trajectoire temporelle, ainsi que le premier sous-total de la cascade. Elle vérifie à chaque instant t et chaque spot Sₜ l’identité exacte avec les composantes élémentaires.': 'It is the solid black curve in Panel 3 and the time trajectory, as well as the first subtotal in the cascade. At every time t and spot Sₜ it matches the exact sum of the elementary blocks.',
    'Discontinuité de la barrière KI': 'KI barrier cliff',
    'En vues Surfaces 3D et Cartes 2D, des couleurs identiques correspondent exactement aux mêmes amplitudes, évitant tout biais d’échelle entre panneaux.': 'In 3D Reliefs and 2D Maps views, identical colors map to the exact same magnitudes, preventing any scale bias across panels.',
    'Hedge initial (vanilles et sous-jacent) mis en place à t = 0 puis laissé figé sans réajustement ni débouclage.': 'Initial hedge (vanillas and underlying) put on at t = 0 and left frozen with no rebalancing or unwind.',
    'Il suit la note en moyenne tant qu’elle reste active, mais après un rappel anticipé (★) la note prend fin tandis que les vanilles restent ouvertes et exposent le desk au marché seul.': 'It tracks the note on average while alive, yet after an early call (★) the note terminates while the vanillas stay open and expose the desk outright.',
    'La composante bleue décroît par paliers sur la trajectoire temporelle à chaque détachement passé. Au-dessus du seuil de rappel, la probabilité de sortie anticipée réduit le nombre de coupons restants espérés, tandis que des coupons en mémoire relèvent nettement la courbe.': 'The blue block steps down along the time trajectory after each payment date. Above the autocall trigger, early-redemption probability reduces expected remaining coupons, while stored memory coupons noticeably lift the curve.',
    'La ligne noire tracée sur la surface et sur la carte 2D suit la barrière KI. À courte maturité restante, les courbes de niveau s’y écrasent en discontinuité verticale, concentrant delta et gamma.': 'The black line drawn on the 3D surface and 2D map follows the KI barrier. At short remaining maturity, contours compress into a vertical cliff concentrating delta and gamma.',
    'La surface 3D à gauche donne l’intuition des pentes et des zones courbes, tandis que la carte 2D à droite partage la même échelle de couleur pour lire des niveaux exacts sans perspective.': 'The left 3D surface builds intuition for slopes and curvature, while the right 2D map shares the exact color scale to read levels without perspective distortion.',
    'Le call acheté ATM (strike S₀) délivre la participation à la hausse du sous-jacent. Lorsqu’un plafond existe, un call vendu au strike plafond forme un call spread qui borne le gain maximal.': 'The long ATM call (strike S₀) delivers upside participation on the underlying. When a cap applies, a short call at the cap strike forms a call spread that limits maximum gain.',
    'Le marqueur sarcelle pointe le strike et l’échéance de l’option sur la surface résiduelle, montrant que chaque vanille agit prioritairement dans sa zone locale.': "The teal marker highlights the option's strike and maturity on the residual relief, showing each vanilla acts primarily in its local neighborhood.",
    'Les CRN éliminent le bruit numérique dans B − A afin que chaque surface mesure l’effet pur d’un franchissement de barrière, de la mémoire de coupons ou d’un plafond.': 'CRN cancels numerical noise inside B − A so each relief isolates the pure effect of a barrier breach, memory coupons, or a cap.',
    'Les lignes verticales pointillées repèrent les zones d’écart maximal. Aux extrêmes, la propriété de martingale fait converger tous les modèles vers le même prix et ramène ΔV vers zéro.': 'Dotted vertical lines mark zones of peak relief. At the extremes, the martingale property makes all models converge to the same price and pulls ΔV back toward zero.',
    'Les pics rouges (vega positif) et bleus (vega négatif) localisent exactement quels strikes et maturités portent le risque de volatilité à couvrir dans l’onglet Couvrir.': 'Red peaks (positive vega) and blue valleys (negative vega) pinpoint which strikes and maturities carry the volatility risk to hedge in the Hedge tab.',
    'Les repères verticaux pointillés et la zone grisée avant le premier rappel montrent si les options expirent trop tôt avant T ou risquent de rester ouvertes après un rappel anticipé.': 'Vertical dotted markers and the shaded non-call window show whether options expire too early before T or risk outliving an early autocall.',
    'Les traits verticaux pointillés («\xa0exp. N opt.\xa0») localisent chaque palier d’expiration sur la courbe du bas et expliquent les décrochages soudains de la surface couverte.': 'Vertical dashed lines ("exp. N opt.") mark each dissipation step on the bottom curve and explain sudden jumps on the hedged surface.',
    'Lire la surface le long de Δσ montre comment une hausse de volatilité étale les discontinuités de barrière et déplace le delta directionnel du book.': "Reading the relief along Δσ shows how higher volatility smooths barrier cliffs and shifts the book's directional delta.",
    'L’état acquis transforme la géométrie des Greeks (disparition de la discontinuité KI dès qu’elle est touchée). En suivi continu intact, la bande grisée S ≤ KI est exclue car incompatible avec l’état.': 'Acquired state reshapes Greek geometry (the KI cliff disappears once breached). Under continuous intact monitoring, the shaded S ≤ KI band is excluded as inconsistent with the state.',
    'Portefeuille d’options européennes liquides (calls et puts) choisi pour compenser l’exposition en vega par bucket de la note vendue.': "Basket of liquid European calls and puts selected to offset the short note's bucketed vega exposure.",
    'Positionnement de chaque option active par strike (% du spot) et échéance (années), avec un diamètre proportionnel à sa contribution au hedge vega.': 'Placement of each active option by strike (% of spot) and maturity (years), sized in proportion to its contribution to the vega shield.',
    'Sa contribution apparaît en bleu positif car recevoir le pair plus tôt économise l’actualisation entre la date de rappel et l’échéance finale. Les coupons futurs perdus en cas de rappel sont déjà déduits dans la composante Coupons, ce qui évite toute confusion de signe.': 'Its contribution appears in positive blue because receiving par sooner saves discounting between the call date and final maturity. Forgone future coupons upon call are already deducted inside the Coupons block, preventing any sign confusion.',
    'Somme exacte des composantes valorisées au taux sans risque (obligation zéro-coupon, options et coupons), représentant le coût théorique de fabrication de la note pour le desk.': "Exact sum of the building blocks priced at the risk-free rate (zero-coupon bond, options, and coupons), representing the desk's theoretical manufacturing cost.",
    'Sur la surface 3D comme sur les courbes de niveau, l’aile gauche (strikes bas) s’élève nettement au-dessus de l’ATM.': 'On both the 3D surface and contour map, the left wing (low strikes) rises sharply above at-the-money levels.',
    'Valorisation mark-to-market de la note à chaque date du scénario simulé, en pourcentage du nominal.': 'Mark-to-market valuation of the note at each date of the replayed scenario, in percent of notional.',
    'À mesure que l’échéance approche, les pentes autour du plancher et du plafond se raidissent sur la surface 3D, testant la tenue des calls statiques du book.': "As maturity approaches, slopes around the floor and cap steepen on the 3D surface, testing how well the book's static calls hold up.",
    'Écart de valeur de la composante optionnelle entre le modèle analysé et la référence, exprimé en pourcentage du nominal.': 'Difference in option-block value between the analyzed model and the baseline, in percent of notional.',
    'Acheter ou vendre une option liquide coûte son demi-spread bid-ask, pondéré par la quantité absolue |q|. Les options très OTM ou à longue échéance affichent des spreads plus larges, qui rognent la marge d’émission.': 'Buying or selling a liquid option costs its bid-ask half-spread weighted by |q|. Deep out-of-the-money or long-dated options carry wider spreads that directly erode issuance margin.',
    'Bilan des 4 Greeks en S₀': '4-Greek balance at S₀',
    'Chaque point de la courbe violette correspond à une pénalité différente sur le demi-spread bid-ask. Augmenter le poids du coût déplace le book vers la gauche (moins cher) au prix d’un résidu un peu plus élevé (vers le haut).': 'Each point on the violet curve corresponds to a different half-spread penalty. Raising the cost weight shifts the book left (cheaper) at the price of a slightly higher residual (upward).',
    'En variance minimale, la régression sélectionne les maturités qui expliquent le mieux le P&L simulé. L’escalier violet montre précisément quand ce hedge expire face aux observations et au premier rappel de la note.': "In minimum variance, regression picks the maturities that best explain simulated P&L. The violet staircase shows exactly when that shield expires relative to observations and the note's first call.",
    'Guide de lecture · Architecture du book et échéances du hedge': 'Reading guide · Book architecture & hedge expiry schedule',
    'Interpréter la surface 3D et le résiduel': 'Reading the 3D surface & residual',
    'La frontière violette optimise les buckets de vega à t = 0, alors que le mode variance minimale régresse le payoff terminal sur des trajectoires simulées. Son losange orange peut donc se placer au-dessus de la frontière vega tout en réduisant mieux la dispersion du P&L.': 'The violet frontier optimizes t = 0 vega buckets, whereas minimum variance regresses terminal payoff over simulated paths. Its orange diamond can therefore sit above the vega frontier while achieving lower P&L dispersion.',
    'L’optimiseur par buckets place souvent des vanilles sur plusieurs échéances intermédiaires pour épouser la structure par terme du vega. Chaque palier à droite marque la date exacte où une partie du hedge expire (décalage de maturité).': 'The bucket optimizer often spreads vanillas across intermediate maturities to match the vega term structure. Each step on the right marks the exact date when part of the hedge expires (maturity mismatch).',
    'À l’approche de la barrière KI, la discontinuité du put activant engendre un pic de gamma et un basculement de vega. Placer des puts près de ce seuil courbe le hedge face à un choc baissier.': 'Near the KI barrier, the knock-in put cliff creates a gamma spike and a vega flip. Placing puts near that threshold bends the hedge against a downside shock.',
    'Échéances du hedge et décalage de maturité': 'Hedge expiry schedule & maturity mismatch',
    'Ajoute un call ATM à l’échéance maximale cotée.': 'Adds an at-the-money call at the longest listed maturity.',
    'Ajoute un put ATM à l’échéance maximale cotée.': 'Adds an at-the-money put at the longest listed maturity.',
    'Charge les options du bucket matching, aux réglages de l’optimiseur, pour les modifier ensuite.': "Loads the bucket-matching optimizer's options (at the optimizer settings) as a starting point to edit.",
    'Retire toutes les options du book.': 'Removes all options from the basket.',
    'Seules les cotations négociables (demi-spread < prix mid) sont proposées.': 'Only tradeable quotes (half-spread < mid price) are listed.',
    'Strikes de la grille cotée. Put\u202f: à la barrière KI. Put spread\u202f: achat ATM, vente à la barrière. Straddle\u202f: ATM. Strangle, collar et risk reversal\u202f: un pas de grille de part et d’autre de l’ATM. Échéance\u202f: la dernière cotée avant celle de la note. «\xa0Vente\xa0» inverse chaque jambe.': 'Strikes on the quote grid. Put: at KI barrier. Put spread: long ATM, short at barrier. Straddle: ATM. Strangle, collar, and risk reversal: one grid step on each side of ATM. Expiry: latest listed before note maturity. "Sell" flips every leg.',
    'En barrière européenne (observée uniquement à l’échéance), un passage sous la KI en cours de vie ne verrouille pas la perte et la surface reste marquée de part et d’autre de la barrière. La surface ne s’aplatit qu’aux extrêmes.': "With a European barrier (checked at maturity only), breaching KI during the note's life does not lock in a loss and the spread remains elevated on both sides of the barrier. The surface only flattens at the extremes.",
    'GBM ne lit qu’un seul niveau plat ATM (σ ATM). Il ignore la pente du skew sur les strikes bas et sous-estime la cherté des puts protecteurs.': 'GBM reads only a single flat ATM level (σ ATM). It ignores downside skew steepness and underprices protective puts.',
    'Guide de lecture · Attribution du risque de modèle par composante': 'Reading guide · Model-risk attribution by block',
    'Guide de lecture · Décomposition, cascade et financement': 'Reading guide · Building-block anatomy, cascade & funding',
    'La surface de gauche donne l’intuition géométrique des zones pentues et la carte de droite permet une lecture chiffrée sans perspective. Les deux panneaux partagent exactement la même échelle.': 'The left 3D surface builds geometric intuition for steep zones while the right contour map enables distortion-free numeric readings on the exact same color scale.',
    'Le zéro-coupon garantit le plancher de capital et le budget restant achète le call ATM. Si un plafond existe, vendre le call au plafond réduit ce coût et permet d’augmenter la participation.': 'The zero-coupon guarantees the principal floor and the remaining budget buys the ATM call. When capped, selling the cap call lowers that cost and boosts participation.',
    'Les boutons au-dessus passent de la décomposition à la cascade émetteur, à la balance financement puis à la trajectoire dans le temps, ou activent le mode Comparer sur plusieurs scénarios. Le spot courant Sₜ se règle depuis la barre latérale gauche.': 'The buttons above switch from the building-block equation to the issuer cascade, the funding balance, and the time trajectory, or turn on Compare mode across multiple scenarios. Current spot Sₜ is set from the left sidebar.',
    'Plus le temps restant τ se réduit, plus la transition autour de la barrière KI se transforme en discontinuité verticale. C’est cette zone qui concentre le delta et le gamma extrêmes du desk.': "As remaining time τ shrinks, the transition around the KI barrier steepens into a vertical cliff. That zone concentrates the desk's extreme delta and gamma.",
    'Sur un Reverse Convertible à coupons fixes inconditionnels, la composante Coupons ne dépend pas du modèle et toute la divergence provient du put barrière (composante Options).': 'On a Reverse Convertible with fixed unconditional coupons, the Coupons block is model-independent and the entire spread comes from the barrier put (Options block).',
    'Sur un billet à capital protégé sans coupon, toute la divergence vient exclusivement de la composante Options.': 'On a zero-coupon capital-protected note, the entire spread comes exclusively from the Options block.',
    'Très sous S₀ ou près de l’échéance, la note rejoint le plancher du zéro-coupon, identique sous tous les modèles. Au-dessus de S₀, l’écart de modèle reste sensible tant que le temps restant τ est long (notamment avec un décrément AR qui ramène le forward vers S₀) et ne s’efface vraiment que très loin ITM ou près de l’échéance.': 'Far below S₀ or close to maturity, the note converges to the zero-coupon floor, identical across all models. Above S₀, model risk stays material as long as remaining time τ is long (especially with an AR decrement pulling the forward toward S₀) and only truly fades deep in the money or near maturity.',
    'Un changement de dynamique déplace à la fois la valeur du put barrière (composante Options) et la probabilité de toucher ou de rappeler les coupons (composante Coupons).': 'Changing dynamics shifts both the barrier put value (Options block) and the probability of receiving or autocalling coupons (Coupons block).',
    'Le bucket matching choisit les quantités $q_j$ d’options vanilles pour rapprocher leur vecteur de vega $A^\\top q$ de celui de la note $t$, tout en pénalisant la taille des positions (terme ridge $\\lambda$) et le coût total en demi-spread bid-ask $\\sum_j h_j |q_j|$. Un élagage final garde au plus $N_{\\max}$ options afin de limiter la complexité du book. Le sous-jacent $u$ neutralise ensuite exactement le delta résiduel sans modifier les buckets de vega ni le gamma.': "Bucket matching chooses vanilla quantities $q_j$ to match their vega vector $A^\\top q$ to the note's buckets $t$, while penalizing position size (ridge $\\lambda$) and total half-spread cost $\\sum_j h_j |q_j|$. A final pruning step keeps at most $N_{\\max}$ options to limit book complexity. The underlying $u$ then neutralizes residual delta exactly without altering vega buckets or gamma.",
    'Le vendeur d’une option la réplique en détenant delta actions, rebalancées à dates discrètes. Ici $\\Gamma > 0$ est le gamma de l’option vendue, et le vendeur est donc court en gamma. Entre deux dates, il gagne quand la volatilité réalisée $\\hat\\sigma$ reste sous la volatilité implicite $\\sigma$ encaissée dans la prime, et il perd dans le cas contraire. Rebalancer plus souvent réduit la dispersion de ce P&L, mais chaque transaction coûte un demi-spread bid-ask. Le bon réglage est donc un compromis entre fréquence et frottements.': "An option seller replicates the option by holding delta shares, rebalanced at discrete intervals. Here $\\Gamma > 0$ is the sold option's gamma, so the seller is short gamma. Between rebalances, the seller gains when realized volatility $\\hat\\sigma$ stays below the implied volatility $\\sigma$ collected in the premium, and loses otherwise. Rebalancing more frequently reduces P&L dispersion, but every trade pays a half-spread: the optimal cadence balances dispersion against transaction friction.",
    'Les prix des vanilles ne fixent que la loi de $S_T$ échéance par échéance. Une note path-dependent dépend de la loi jointe de toute la trajectoire, que deux modèles calibrés peuvent décrire différemment. La matrice de risque de modèle croise le modèle qui construit le hedge et le modèle qui backteste le marché. Un hedge optimal sous un modèle ne l’est plus nécessairement sous un autre.': 'Vanilla prices only fix the marginal distribution of $S_T$ maturity by maturity. A path-dependent note depends on the joint distribution of the entire trajectory, which two calibrated models may describe differently. The model-risk matrix crosses the hedge build model with the market replay model: a hedge optimal under one model is not necessarily optimal under another.',
    'Une note structurée se lit comme un portefeuille. Une obligation zéro-coupon rend le capital, des coupons rémunèrent l’investisseur, et une option qu’il vend finance ces coupons. Pour un reverse convertible à barrière, l’investisseur est vendeur d’un put down-and-in, et c’est la prime de ce put qui paie le coupon élevé. Cette décomposition guide ensuite le pricing et le hedge, composante par composante.': "A structured note reads like a portfolio. A zero-coupon bond repays principal, coupons compensate the investor, and an option the investor sells funds those coupons. In a barrier reverse convertible, the investor is short a down-and-in put, and that put's premium pays for the enhanced coupon. This decomposition then guides both pricing and hedging, block by block.",
    'Surface 3D animée par défaut, carte K × T ou profil 2D par strike.': 'Animated 3D surface by default, K × T map, or 2D strike profile.',
    'Surface 3D pour la forme, carte pour lire chaque cotation, ou choc sur le term sheet pour voir le déplacement du vega par strike.': '3D surface for overall shape, 2D map to read each quote, or term-sheet shock to see vega shift by strike.',
    'Le hedge backtesté se règle dans l’onglet «\xa0Couvrir\xa0».': 'The replayed hedge is configured in the "Hedge" tab.',
    'Architecture du book et échéances du hedge': 'Book architecture & hedge expiry schedule',
    'Book vide\u202f: aucune option. Le Backtester teste la note hedgée par le seul sous-jacent saisi à la main.': 'Empty book: no options. The Backtest replays the note hedged only by the manually entered underlying.',
    'Book vide\u202f: le Backtester teste la note non hedgée.': 'Empty book: the Backtest replays the unhedged note.',
    'Carte K × T et calendrier d’échéances par défaut, ou frontière coût–résidu de l’optimiseur.': "K × T map and hedge expiry schedule calendar by default, or the optimizer's cost–residual frontier.",
    'Métrique tracée en bas selon le spot (Gamma, Delta, Vega ou Valeur rebasée). Le bilan des 4 Greeks en S₀ reste affiché en haut.': 'Metric plotted along spot below (Gamma, Delta, Vega, or Rebased value). The 4-Greek S₀ balance remains on top.',
    'Passe en bucket matching\u202f: l’optimiseur construit le book aux réglages du panneau «\xa0Couvrir\xa0».': 'Switches to bucket matching: the optimizer builds the book using the "Hedge" panel settings.',
    'À gauche\u202f: positionnement K × T des options actives (taille proportionnelle au poids en vega, fond discret du vega de la note sous modèles à smile 2D). À droite\u202f: part du hedge vega encore active au fil du temps face aux dates clés de la note.': 'Left: K × T positioning of active options (diameter proportional to vega weight, subtle note vega backdrop under 2D smile models). Right: share of the vega shield still alive over time against key note dates.',
    'Σ demi-spread bid-ask × |quantité| des options, en\u202f% du nominal.': 'Σ half-spread × |quantity| across options, in % of notional.',
    'Surface 3D animée des Greeks': 'Animated 3D Greeks relief',
    'Courbes de valeur estimée et écart au scénario de référence, composantes comparées côte à côte à Sₜ, ou trajectoires temporelles superposées.': 'Estimated value curves and spread vs. baseline, side-by-side building blocks at Sₜ, or overlaid time trajectories.',
    'Décomposition visuelle en trois composantes, cascade émetteur désagrégée, balance sources et emplois, ou trajectoire complète dans le temps au spot courant Sₜ.': 'Three-block visual equation, disaggregated issuer cascade, funding balance (sources vs. uses), or full time trajectory at current spot Sₜ.',
    'Valeur des composantes actualisées au taux sans risque, en\u202f% du nominal\u202f: ce que coûte la note au desk qui la réplique.': "Value of the note's building blocks discounted at the risk-free rate (% of notional): the desk's replication cost.",
    'Double surface 3D Avant / Après animée dans le temps par défaut, surface couverte avec courbes de niveau 2D, ou coupes par chocs isolés à t = 0.': 'Time-animated Before / After 3D surfaces by default, hedged relief with 2D contours, or isolated shock cuts at t = 0.',
    'Surfaces 3D ou cartes 2D sur la même échelle, surface d’écart (B − A), ou coupes 2D superposées selon le spot.': '3D surfaces or 2D contours on a shared scale, difference surface (B − A), or superposed 2D spot slices.',
    'Écart ATM (Δσ = 0)': 'ATM difference (Δσ = 0)',
    'Composante': 'Component',
    'Composantes': 'Components',
    'Composantes comparées': 'Components compared',
    'Composante de la note': 'Note component',
    'Composantes à Sₜ': 'Components at Sₜ',
    'Composantes empilées vs coût et estimée (% du nominal)': 'Stacked components vs. cost & estimated value (% of notional)',
    'Décomposition': 'Decomposition',
    'Preset': 'Preset',
    'Surface 3D': '3D surface',
    'Surfaces 3D': '3D surfaces',
    'Bucket matching': 'Bucket matching',
    'Demi-spread (%)': 'Half-spread (%)',
    'Architecture & échéances': 'Architecture & expiries',
    'Hedge vega actif': 'Active vega hedge',
    'Hedge vega actif (% initial)': 'Active vega hedge (% initial)',
    'Hedge vega actif dans le temps': 'Active vega hedge over time',
    'Aucun hedge (0 option)': 'No hedge (0 options)',
    '% du hedge': '% of hedge',
    'an<br>part hedge': 'yr<br>hedge share',
    'Bilan des 4 Greeks et profil gamma': '4-Greek balance & gamma profile',
    'Bilan des 4 Greeks et profil delta': '4-Greek balance & delta profile',
    'Bilan des 4 Greeks et profil vega': '4-Greek balance & vega profile',
    'Bilan des 4 Greeks et profil valeur': '4-Greek balance & value profile',
    'Bilan des 4 Greeks en S₀ (% du nominal, signe du desk)': '4-Greek balance at S₀ (% of notional, desk sign)',
    'Bilan des 4 Greeks en S₀ (% du nominal, signe de l’investisseur)': '4-Greek balance at S₀ (% of notional, investor sign)',
    'Book backtesté': 'Backtested book',
    'Backtester le book hedgé': 'Backtest the hedged book',
    'Backtest': 'Backtest',
    'Modèle de backtest (marché)': 'Backtest model (market)',
    'Scénario simulé': 'Simulated scenario',
    'Simulation d’une trajectoire': 'Single-path simulation',
    'Simulation d’une trajectoire…': 'Simulating a single path…',
    'Distribution du P&L et risque de queue': 'P&L distribution & tail risk',
    'Hedge statique vs delta hedging': 'Static hedge vs. delta hedging',
    'Hedge statique contre-productif': 'Counterproductive static hedge',
    'Note non hedgée : aucun hedge actif.': 'Unhedged note: no active hedge.',
    'Note active, niveaux fixés en % du S₀ d’origine.': 'Active note, levels fixed in % of original S₀.',
    'Note active, barrière activée dès S ≤ KI, niveaux fixés en % du S₀ d’origine.': 'Active note, barrier triggered as soon as S ≤ KI, levels fixed in % of original S₀.',
    'Note active, jamais touchée, niveaux fixés en % du S₀ d’origine.': 'Active note, untouched, levels fixed in % of original S₀.',
    'Chaque modèle construit son hedge, backtesté dans le marché de chaque modèle. Trois modèles au plus, car le calcul croît comme le carré du nombre de modèles.': "Each model builds its hedge, backtested under every model's market. At most three models, as runtime grows quadratically with model count.",
    'Le calcul produit les cinq Greeks locaux, la surface 3D animée des sensibilités, les buckets de vega K × T (transmis à l’onglet Couvrir) et la surface de volatilité implicite. Le jacobien de calibration est mis en cache dès le premier lancement.': 'This run computes the five local Greeks, the animated 3D sensitivities surface, the K × T vega buckets (passed to the Hedge tab), and the implied volatility surface. The calibration Jacobian is cached after the first run.',
    # --- Finance-native French terminology aliases (formatted strings) ---
    'Sa contribution est négative (courbe ou barre rouge) car l’investisseur cède ce risque de baisse pour financer les coupons. Près de l’échéance, la transition en KI se raidit en discontinuité, tandis que dans le scénario barrière déjà touchée la composante passe en «\xa0Put vanille activé\xa0» avec une pente lisse sous 100\u202f%.': 'Its contribution is negative (red curve or bar) because the investor sells this downside risk to fund coupons. Near maturity the KI transition steepens into a cliff, whereas under the already-breached scenario the block switches to "Activated vanilla put" with a smooth slope below 100%.',
    'La surface Avant (note seule) et la surface Après (résiduel) partagent la même échelle\u202f: un hedge efficace aplatit progressivement la surface de droite étape après étape.': 'The Before (bare note) and After (residual) reliefs share one scale: an effective hedge flattens the right-hand relief step by step.',
    'Sur le panneau droit, l’escalier part de 100\u202f% en t = 0 et recule à chaque échéance de vanille, révélant les périodes où la note reste partiellement ou totalement non hedgée.': 'On the right panel, the staircase starts at 100% at t = 0 and steps down at each vanilla expiry, exposing windows where the note is partially or fully naked.',
    'Sur une note rappelable, conserver les vanilles après un rappel crée une position non hedgée qui gonfle la queue à 99\u202f%. Les déboucler au rappel (courbe tiretée et barres claires) réduit nettement la VaR et la CVaR.': 'On a callable note, keeping vanillas alive after an autocall leaves a naked position that bloats the 99% tail. Unwinding them at call (dashed curve and light bars) sharply cuts VaR and CVaR.',
    'Séparer le put down-and-in vendu (rouge) de l’avance liée au rappel anticipé (bleu) clarifie les signes\u202f: le rappel est positif car le capital est rendu plus tôt, tandis que les coupons futurs perdus sont déjà retranchés dans la composante Coupons.': 'Separating the short down-and-in put (red) from the early-call pull-forward (blue) clarifies the signs: early call is positive because principal is repaid sooner, while forgone future coupons are already deducted inside the Coupons block.',
    'Rouge\u202f: le modèle B cote au-dessus de A. Bleu\u202f: B cote en dessous. Grâce aux tirages communs (CRN), chaque surface mesure la dynamique des modèles et s’efface dès que le payoff devient linéaire ou certain.': 'Red: model B quotes above A. Blue: B quotes below. Thanks to common random numbers (CRN), every ridge measures model dynamics and vanishes once the payoff becomes linear or certain.',
    'Même sous la barrière KI en suivi continu, la note ne devient pas linéaire\u202f: le put ATM activé à 100\u202f% et les chances de rebond vers les coupons ou le rappel maintiennent un écart entre modèles. La surface ne s’efface vraiment que très bas (rebond improbable) ou très au-dessus du rappel anticipé (sortie au pair quasi certaine).': 'Even below the KI barrier under continuous monitoring, the note does not become linear: the knocked-in ATM put at 100% and rebound odds toward coupons or autocall sustain model differences. The relief only truly fades very deep below KI (rebound unlikely) or far above the autocall trigger (par redemption nearly certain).',
    'L’escalier violet à droite part de 100\u202f% en t = 0 et chute à chaque échéance de vos jambes manuelles. Choisir des échéances trop courtes laisse la note non hedgée en fin de vie, alors que des options trop longues restent ouvertes après un rappel anticipé.': "The violet staircase on the right starts at 100% at t = 0 and drops at each manual leg's expiry. Choosing maturities that are too short leaves the note naked late in life, while overly long options outlive an early call.",
    'Les dates de chute de l’escalier annoncent exactement les paliers d’expiration visibles dans l’onglet Backtester\u202f: dès qu’une vanille expire (Tₘ ≤ t), elle ne protège plus contre un choc ultérieur de spot ou de volatilité.': 'The staircase drop dates foreshadow the exact dissipation steps seen in the Backtest tab: once a vanilla expires (Tₘ ≤ t), it no longer cushions any subsequent spot or volatility shock.',
    'Point clé pour le desk\u202f: hedger une note structurée n’est pas seulement choisir les bons strikes à t = 0, c’est aussi gérer le calendrier d’expiration des vanilles face aux dates de rappel et à l’échéance finale.': 'Desk takeaway: hedging a structured note is not just picking the right strikes at t = 0—it also means managing the vanilla expiry calendar against autocall dates and final maturity.',
    'Point clé pour le desk\u202f: le hedge réel est toujours un arbitrage économique entre précision des sensibilités et coûts de transaction. Le dernier décile de vega coûte souvent plus cher en spread qu’il ne protège en risque.': 'Desk takeaway: real-world hedging is always an economic trade-off between sensitivity precision and transaction costs. Eliminating the last 10% of vega often costs more in spread than the risk it removes.',
    'L’écart type mesure la dispersion habituelle du P&L. La VaR 99\u202f% fixe le seuil de perte dépassé dans 1\u202f% des cas, et la CVaR 99\u202f% donne la perte moyenne dans ce pire centile.': 'Standard deviation measures typical P&L spread. 99% VaR sets the loss threshold exceeded in 1% of paths, and 99% CVaR gives the average loss inside that worst 1% tail.',
    'À t = 0, les deux surfaces partagent la même échelle verrouillée (rouge = perte du desk, bleu = gain) et le book couvert reste plat autour de 0\u202f%. Lancez l’animation pour observer la courbe du bas suivre l’évolution du hedge au fil du temps t.': 'At t = 0, both surfaces share a locked scale (red = desk loss, blue = gain) and the hedged book stays flat near 0%. Press Play to watch the bottom curve track the loss of resilience over elapsed time t.',
    'Point clé pour le desk\u202f: un hedge neutre en delta et en vega à t = 0 reste exposé aux mouvements combinés extrêmes. La surface 3D révèle d’un coup d’œil où s’arrête la protection locale.': 'Key takeaway for the desk: a delta- and vega-neutral hedge at t = 0 remains exposed to extreme joint moves. The 3D surface shows at a glance where the local safety zone ends.',
    'Lors d’un rappel anticipé, la note prend fin mais les vanilles statiques restent ouvertes si on ne les revend pas. Le book statique tenu porte alors une position non hedgée qui peut alourdir la VaR 99\u202f%, alors que le débouclage au rappel coupe cette queue.': 'On an early call, the note terminates while static vanillas stay alive unless unwound. The held static book then carries a naked position that can inflate 99% VaR, whereas unwinding at call cuts that tail.',
    'Point clé pour le desk\u202f: ne jugez jamais un hedge sur son seul écart type. Comparer les trois books sur la VaR et la CVaR 99\u202f% montre si les pertes extrêmes sont réellement maîtrisées.': 'Key takeaway for the desk: never judge a hedge by standard deviation alone. Comparing all three books on 99% VaR and CVaR reveals whether extreme losses are truly controlled.',
    'Regardez ce qui se produit juste après une étoile de rappel ★\u202f: la courbe statique continue de dériver avec les vanilles encore actives, alors que la courbe statique + delta se fige près de zéro une fois la position débouclée.': 'Watch what happens right after an autocall star ★: the static curve keeps drifting with the still-alive vanillas, while the static + delta curve locks near zero once unwound.',
    'Point clé pour le desk\u202f: la réplication réelle d’une note structurée combine presque toujours des vanilles statiques (pour le vega et le gamma) et du delta hedging dynamique en sous-jacent (pour le delta).': 'Key takeaway for the desk: real structured-note replication almost always pairs static vanillas (for vega and gamma) with dynamic underlying rebalancing (for delta).',
    'Sans composante Coupons, le losange noir coïncide avec la barre Options et sa barre horizontale mesure l’intervalle de confiance à 95\u202f% autour de l’écart net.': 'With no Coupons block, the black diamond coincides with the Options bar and its horizontal error bar measures the 95% confidence interval around the net spread.',
    'Profil d’échéance du hedge vega': 'Vega hedge expiry schedule',
    "Guide de lecture · Surface 3D et compromis de structuration": (
        "Reading guide · 3D surface & structuring trade-off"
    ),
    "Guide de lecture · Distribution du P&L et risque de queue": (
        "Reading guide · P&L distribution & tail risk"
    ),
    "Guide de lecture · Backtest sur une trajectoire (statique vs delta)": (
        "Reading guide · Single-path backtest (static vs. delta)"
    ),
    "Surface 3D, Carte et Choc sur le term sheet": "3D Surface, Map & Term-Sheet Shock",
    "Relier surface 3D et courbes de niveau": "Linking 3D surface & contour lines",
    "Séparer le put à barrière européenne vendu (rouge) de l’avance liée au rappel anticipé (bleu) clarifie les signes : le rappel est positif car le capital est rendu plus tôt, tandis que les coupons futurs perdus sont déjà retranchés dans la composante Coupons.": (
        "Separating the short European barrier put (red) from the early-call pull-forward (blue) clarifies the signs: early call is positive because principal is repaid sooner, while forgone future coupons are already deducted inside the Coupons component."
    ),
    "En haut, les deux surfaces 3D partagent la même échelle : la note seule à gauche et le résiduel à droite, avec un losange sarcelle sur l’option ajoutée. En bas, la courbe part de 100 % et tend vers 0 % à mesure que la surface s’aplatit.": (
        "Top: both 3D surfaces share one scale—the bare note on the left and the residual on the right, with a teal diamond on the added option. Bottom: the curve starts at 100% and trends toward 0% as the surface flattens."
    ),
    "Les cinq Greeks en tête résument la pente locale aujourd’hui. La surface 3D animée montre comment ces sensibilités basculent en cours de vie, en particulier autour du strike de départ et du plafond de participation.": (
        "The five headline Greeks summarize today's local slope. The animated 3D surface shows how those sensitivities shift mid-life, especially around the initial strike and the participation cap."
    ),
    "Les cinq Greeks en tête résument la pente locale aujourd’hui. La surface 3D animée montre comment ces sensibilités basculent en cours de vie, en particulier près de la barrière KI et du seuil de rappel.": (
        "The five headline Greeks summarize today's local slope. The animated 3D surface shows how those sensitivities shift mid-life, especially near the KI barrier and autocall trigger."
    ),
    "Les cinq Greeks en tête résument la pente locale aujourd’hui. La surface 3D animée montre comment ces sensibilités basculent en cours de vie, en particulier près de la barrière KI.": (
        "The five headline Greeks summarize today's local slope. The animated 3D surface shows how those sensitivities shift mid-life, especially near the KI barrier."
    ),
    "Les cinq Greeks en tête résument la pente locale aujourd’hui. La surface 3D animée montre comment ces sensibilités basculent en cours de vie, en particulier autour du strike de départ S₀.": (
        "The five headline Greeks summarize today's local slope. The animated 3D surface shows how those sensitivities shift mid-life, especially around the initial strike S₀."
    ),
    "La barrière KI se raidit quand τ → 0": "The KI barrier steepens as τ → 0",
}

_NORM_EXACT: dict[str, str] = {_normalize_key(k): v for k, v in _EXACT.items()}


def _tr_exact(raw: str) -> str:
    return _EXACT.get(raw) or _NORM_EXACT.get(_normalize_key(raw), raw)


_MONITORING_CLAUSE_MAP: dict[str, str] = {
    "suivi continu": "continuous monitoring",
    "suivi discret aux dates d'observation": "discrete observation-date monitoring",
    "suivi européen à l'échéance": "European maturity-only monitoring",
}


def _tr_monitoring_clause(raw: str) -> str:
    return _MONITORING_CLAUSE_MAP.get(_normalize_key(raw), raw)


def _tr_meta_seg(seg: str) -> str:
    s = seg.strip()
    m = re.match(rf"^(t|τ) = ({_NUM} {_YEAR_U})$", s)
    if m:
        return f"{m.group(1)} = {_tr_years(m.group(2))}"
    m = re.match(rf"^Sₜ = ({_PCT}) \(commun\)$", s)
    if m:
        return f"Sₜ = {m.group(1)} (common)"
    m = re.match(rf"^Sₜ = ({_PCT})$", s)
    if m:
        return f"Sₜ = {m.group(1)}"
    m = re.match(rf"^spread ({_NUM}){_SP}pb$", s)
    if m:
        return f"spread {m.group(1)} bp"
    m = re.match(rf"^({_NUM}){_SP}pb$", s)
    if m:
        return f"{m.group(1)} bp"
    m = re.match(r"^(\d+) mém\.$", s)
    if m:
        return f"{m.group(1)} mem."
    m = re.match(rf"^jusqu{_AP}à (\d+) mém\.$", s)
    if m:
        return f"up to {m.group(1)} mem."
    m = re.match(rf"^réf\.{_SP}:{_SP1}(.+)$", s)
    if m:
        return f"ref.: {REPLICATION_FR_TO_EN.translate(m.group(1))}"
    m = re.match(r"^constat dans (\d+) j$", s)
    if m:
        return f"obs. in {m.group(1)} d"
    return REPLICATION_FR_TO_EN.translate(s)


def _tr_meta_line(line: str) -> str:
    return " · ".join(_tr_meta_seg(part) for part in line.split(" · "))


def _tr_sample_txt(raw: str) -> str:
    m = re.match(
        rf"^({_NUM}) trajectoires antithétiques, ([^,]+), moteur (Rust|Numba)$",
        raw.strip(),
    )
    if m:
        return f"{m.group(1)} antithetic paths, {m.group(2)}, {m.group(3)} engine"
    m = re.match(r"^formule fermée Black-Scholes, (.+)$", raw.strip())
    if m:
        return f"closed-form Black-Scholes, {m.group(1)}"
    return REPLICATION_FR_TO_EN.translate(raw)


# ---------------------------------------------------------------------------
# 2. Regex patterns for dynamic interpolated strings
# ---------------------------------------------------------------------------
_PATTERNS: tuple[tuple[re.Pattern[str], str | object], ...] = (
    # --- App / stepper / engine ---
    (
        re.compile(rf"^L{_AP}onglet {_QUOT_L}(.+?){_QUOT_R} a rencontré une erreur\.$"),
        lambda m: f'The "{m.group(1)}" tab encountered an error.',
    ),
    (
        re.compile(
            rf"^Résultat à recalculer\. L{_AP}étape {_QUOT_L}(.+?){_QUOT_R} a changé "
            r"depuis le dernier calcul, ce résultat ne lui correspond plus\.$"
        ),
        lambda m: (
            f'Stale result. The "{_tr_stage(m.group(1))}" stage has changed since the '
            "last run; this result no longer matches it."
        ),
    ),
    (
        re.compile(rf"^Moteur de simulation{_SP}:{_SP1}(.+)$"),
        r"Simulation engine: \1",
    ),
    (
        re.compile(rf"^Approfondir{_SP}:{_SP1}(.+)$"),
        r"Deep dive: \1",
    ),
    # --- Sidebar summary & notes ---
    (
        re.compile(rf"^(.+?), modèle ([^.]+)\. Se règle dans l{_AP}onglet {_QUOT_L}Structurer{_QUOT_R}\.$"),
        lambda m: (
            f'{_tr_exact(m.group(1))}, {m.group(2)} model. Configured in the "Structure" tab.'
        ),
    ),
    (
        re.compile(rf"^Spot initial ({_NUM}), fixé par le marché synthétique\.$"),
        r"Initial spot \1, fixed by the synthetic market.",
    ),
    (
        re.compile(
            rf"^Fréquence effective (\w+) \(demandée{_SP}:{_SP1}(\w+)\){_SP}:{_SP1}"
            r"une seule date, à maturité\.$"
        ),
        lambda m: (
            f"Effective frequency {_FREQ_MAP.get(m.group(1), m.group(1))} "
            f"(requested: {_FREQ_MAP.get(m.group(2), m.group(2))}): single observation at maturity."
        ),
    ),
    (
        re.compile(rf"^Coupon équitable pour cette marge{_SP}:{_SP1}({_PCT})\.$"),
        r"Fair coupon for this margin: \1.",
    ),
    (
        re.compile(
            rf"^Termes du billet BNC (NBC\d+) \(sous-jacent{_SP}:{_SP1}(.+?)\), "
            rf"rejoués sur le marché synthétique\. Le prix affiché n{_AP}est pas celui du billet\. (.+)$"
        ),
        (r"Terms of NBC note \1 (underlying: \2), replayed on the synthetic market. "
        r"The displayed price is not the real note's price. \3"),
    ),
    # --- Structure: KPI tooltips & captions ---
    (
        re.compile(
            rf"^Flux de la note actualisés au taux de financement de l{_AP}émetteur "
            rf"\(taux sans risque \+ ({_NUM}) pb\), en{_SP1}% du nominal\. "
            rf"C{_AP}est la valeur estimée que l{_AP}ACVM \(Avis 44-305\) exige en page "
            rf"couverture\. Aperçu ([^ ]+) à ({_NUM}) trajectoires\.$"
        ),
        (r"Note cash flows discounted at the issuer's funding rate (risk-free + \1 bp), "
        r"in % of notional. This is the estimated value required on the cover page under CSA Staff Notice 44-305. "
        r"\2 preview on \3 paths."),
    ),
    (
        re.compile(
            rf"^({_NUM}) pt par rapport au coupon saisi\. Taux annuel sous ([^ ]+) qui "
            rf"donne une valeur estimée de ({_NUM}(?:{_SP}%)?) \(marge visée de ({_PCT}), "
            rf"réglée dans le panneau latéral\)\.(?: Dépasse le plafond de saisie \(({_PCT})\)\.)?$"
        ),
        lambda m: (
            f"{m.group(1)} pt vs. entered coupon. Annual rate under {m.group(2)} giving an "
            f"estimated value of {m.group(3)} (target margin {m.group(4)}, set in the sidebar)."
            + (f" Exceeds the {m.group(5)} input cap." if m.group(5) else "")
        ),
    ),
    (
        re.compile(
            rf"^Le coupon équitable \(({_PCT})\) dépasse le plafond de saisie \(({_PCT})\)\. "
            r"La marge visée ne peut pas être atteinte dans cette borne\.$"
        ),
        r"The fair coupon (\1) exceeds the input cap (\2). The target margin cannot be reached within this bound.",
    ),
    (
        re.compile(rf"^Appliquer le plafond \(({_PCT})\)$"),
        r"Apply cap (\1)",
    ),
    (
        re.compile(
            rf"^Plafonne le coupon saisi à ({_PCT}), en dessous du coupon équitable calculé\.$"
        ),
        r"Caps the entered coupon at \1, below the solved fair coupon.",
    ),
    (
        re.compile(
            rf"^Ajustement négatif appliqué au coût de réplication pour obtenir la valeur estimée "
            rf"\(actualisation au taux sans risque \+ ({_NUM}){_SP1}pb\), en points de{_SP1}% du nominal\. "
            rf"Cet écart réduit la valeur estimée et augmente d{_AP}autant la marge de l{_AP}émetteur\.$"
        ),
        (
            r"Negative adjustment applied to replication cost to obtain the estimated value "
            r"(discounting at risk-free + \1 bp), in percentage points of notional. "
            r"This gap lowers estimated value and increases issuer margin by the same amount."
        ),
    ),
    (
        re.compile(
            rf" sous GBM à la vol ATM \(valeur estimée, spread de ({_NUM}){_SP1}pb\)\. Sa valeur "
        ),
        r" under GBM at ATM vol (estimated value, \1 bp spread). Its value ",
    ),
    (
        re.compile(
            rf" des trajectoires perdent du capital{_SP}:{_SP1}le plancher garanti est limité à "
            rf"({_PCT}) du nominal \(perte maximale de ({_PCT}) à l{_AP}échéance\)\."
        ),
        r" of paths lose principal: the guaranteed floor is limited to \1 of notional (maximum loss of \2 at maturity).",
    ),
    (
        re.compile(
            rf"^Ce que l{_AP}émetteur gagne à actualiser au taux de son propre "
            rf"financement \(spread de ({_NUM}) pb\) plutôt qu{_AP}au taux sans risque, "
            rf"en points de{_SP1}% du nominal\.$"
        ),
        (r"Benefit to the issuer from discounting at its own funding rate (\1 bp spread) "
        r"rather than the risk-free rate, in percentage points of notional."),
    ),
    (
        re.compile(
            rf"^Aperçu ([^ ]+) à ({_NUM}) trajectoires\. L{_AP}onglet {_QUOT_L}Pricer{_QUOT_R} "
            rf"price la note à ({_NUM}) trajectoires\.$"
        ),
        r'\1 preview on \2 paths. The "Price" tab prices the note on \3 paths.',
    ),
    (
        re.compile(r"^Risque de modèle, ([^,]+) contre GBM$"),
        r"Model risk: \1 vs. GBM",
    ),
    (
        re.compile(rf"^Simulation de ({_NUM}) trajectoires…$"),
        r"Simulating \1 paths…",
    ),
    (
        re.compile(
            rf"^Définition des (\d+) issues possibles \(({_NUM}) notes simulées sous ([^)]+)\)$"
        ),
        r"Definitions of the \1 possible outcomes (\2 simulated notes under \3)",
    ),
    # --- Structure: journeys & payoffs charts ---
    (
        re.compile(
            rf"^Haut{_SP}:{_SP1}niveau du sous-jacent \(% du fixing\) et dates d{_AP}observation\. "
            rf"Bas{_SP}:{_SP1}reçu par l{_AP}investisseur \(% du nominal\)\. ([^.]+)\."
            rf"(?: (Barrière KI européenne \(échéance\)\.|Barrière KI aux observations\.))?$"
        ),
        lambda m: (
            "Top: underlying level (% of fixing) and observation dates. "
            f"Bottom: received by investor (% of notional). {m.group(1)}."
            + (
                " European KI barrier (at maturity)."
                if m.group(2) and "européenne" in m.group(2)
                else (
                    " KI barrier on observation dates."
                    if m.group(2)
                    else ""
                )
            )
        ),
    ),
    (
        re.compile(rf"^({_NUM}) trajectoires simulées, colorées selon leur issue$"),
        r"\1 simulated paths, colored by outcome",
    ),
    (
        re.compile(
            r"^Niveau du sous-jacent \(% du fixing\), ([^.]+)\. Enveloppe P10–P90 "
            r"et médiane sur les notes en vie\."
            r"(?: (Barrière KI européenne \(échéance\)\.|Barrière KI aux observations\.))?$"
        ),
        lambda m: (
            f"Underlying level (% of fixing), {m.group(1)}. P10–P90 band and median of alive notes."
            + (
                " European KI barrier (at maturity)."
                if m.group(2) and "européenne" in m.group(2)
                else (
                    " KI barrier on observation dates."
                    if m.group(2)
                    else ""
                )
            )
        ),
    ),
    (
        re.compile(
            r"^Niveau du sous-jacent \(% du fixing\), ([^.]+)\."
            r"(?: (Barrière KI européenne \(échéance\)\.|Barrière KI aux observations\.))?$"
        ),
        lambda m: (
            f"Underlying level (% of fixing), {m.group(1)}."
            + (
                " European KI barrier (at maturity)."
                if m.group(2) and "européenne" in m.group(2)
                else (
                    " KI barrier on observation dates."
                    if m.group(2)
                    else ""
                )
            )
        ),
    ),
    (
        re.compile(
            rf"^À ({_NUM} {_YEAR_U}){_SP}:{_SP1}({_PCT}) des notes terminées, "
            rf"reçu moyen jusqu{_AP}ici ({_PCT}) du nominal \(non actualisé, ce n{_AP}est pas le prix\)$"
        ),
        lambda m: (
            f"At {_tr_years(m.group(1))}: {m.group(2)} of notes ended, mean received so far "
            f"{m.group(3)} of notional (undiscounted, not the price)"
        ),
    ),
    (
        re.compile(rf"^<b>À ({_NUM} {_YEAR_U})</b>(.*)$"),
        lambda m: f"<b>At {_tr_years(m.group(1))}</b>{m.group(2)}",
    ),
    (
        re.compile(rf"^À ({_NUM} {_YEAR_U})$"),
        lambda m: f"At {_tr_years(m.group(1))}",
    ),
    (
        re.compile(rf"^À ({_NUM} {_YEAR_U}),"),
        lambda m: f"At {_tr_years(m.group(1))},",
    ),
    (
        re.compile(rf"^rappelées ({_PCT})$"),
        r"called \1",
    ),
    (
        re.compile(rf"^barrière touchée ({_PCT})$"),
        r"barrier touched \1",
    ),
    (
        re.compile(rf"^KI franchie à l{_AP}échéance ({_PCT})$"),
        r"KI breached at maturity \1",
    ),
    (
        re.compile(rf"^encore en vie ({_PCT})$"),
        r"still alive \1",
    ),
    (
        re.compile(rf"^Call acheté \(participation ({_PCT})(?:, plafond ({_PCT}))?\)( \(% du nominal\))?$"),
        lambda m: (
            f"Long call ({m.group(1)} participation"
            + (f", {m.group(2)} cap" if m.group(2) else "")
            + ")"
            + (" (% of notional)" if m.group(3) else "")
        ),
    ),
    (
        re.compile(r"^Put down-and-in vendu, si la barrière est touchée \(% du nominal\)$"),
        "Short down-and-in put, if barrier touched (% of notional)",
    ),
    (
        re.compile(rf"^Put européen \+ digital vendus \(barrière à l{_AP}échéance\) \(% du nominal\)$"),
        "Short European put + digital (maturity barrier) (% of notional)",
    ),
    (
        re.compile(rf"^Sans touche · ({_PCT})$"),
        r"Untouched · \1",
    ),
    (
        re.compile(rf"^Barrière KI ({_PCT}) \(échéance\)$"),
        r"KI barrier \1 (maturity)",
    ),
    (
        re.compile(
            r"^(Barrière KI \(échéance\)|Barrière KI \(obs\.\)|Barrière KI & coupon|"
            r"Barrière KI|Seuil coupon · KI échéance|Coupon & KI \(obs\.\)|"
            rf"Seuil de rappel|Seuil de coupon|Fixing|Plafond|Nominal) ({_PCT})$"
        ),
        lambda m: {
            "Barrière KI (échéance)": "KI barrier (maturity)",
            "Barrière KI (obs.)": "KI barrier (obs.)",
            "Barrière KI & coupon": "KI & coupon barrier",
            "Barrière KI": "KI barrier",
            "Seuil coupon · KI échéance": "Coupon barrier · European KI",
            "Coupon & KI (obs.)": "Coupon & KI (obs.)",
            "Seuil de rappel": "Autocall trigger",
            "Seuil de coupon": "Coupon barrier",
            "Fixing": "Fixing",
            "Plafond": "Cap",
            "Nominal": "Par",
        }[m.group(1)]
        + f" {m.group(2)}",
    ),
    # --- Structure: outcome, autocall, waterfall, return charts ---
    (
        re.compile(rf"^Valeur estimée ({_PCT}), marge ({_PCT})$"),
        r"Estimated value \1, margin \2",
    ),
    (
        re.compile(rf"^Valeur modèle ({_PCT}), marge ({_PCT})$"),
        r"Model value \1, margin \2",
    ),
    (
        re.compile(rf"^En % du nominal, financement à ({_NUM}){_SP}pb$"),
        r"In % of notional, funding spread \1 bp",
    ),
    (
        re.compile(rf"^Prix d{_AP}émission ({_PCT})$"),
        r"Issue price \1",
    ),
    (
        re.compile(rf"^Rappel dans ({_PCT}), perte dans ({_PCT})$"),
        r"Called in \1, loss in \2",
    ),
    (
        re.compile(rf"^Capital rendu dans ({_PCT}) des cas$"),
        r"Principal returned in \1 of cases",
    ),
    (
        re.compile(rf"^Au pair dans ({_PCT}), perte dans ({_PCT})$"),
        r"Par in \1, loss in \2",
    ),
    (
        re.compile(rf"^Probabilité de chaque issue \(([^)]+)\), total 100{_SP}%$"),
        r"Probability of each outcome (\1), total 100%",
    ),
    (
        re.compile(rf"^Cumul des rappels{_SP}:{_SP1}({_PCT})$"),
        r"Cumulative calls: \1",
    ),
    (
        re.compile(rf"^Rappel à ({_NUM} {_YEAR_U})$"),
        lambda m: f"Autocall at {_tr_years(m.group(1))}",
    ),
    (
        re.compile(rf"^Observation à ({_NUM} {_YEAR_U})$"),
        lambda m: f"Observation at {_tr_years(m.group(1))}",
    ),
    (
        re.compile(rf"^Capital protégé, ({_PCT}) de la hausse$"),
        r"Capital protected, \1 upside participation",
    ),
    (
        re.compile(rf"^Remboursement du capital à maturité, (sans plafond|plafond {_PCT})$"),
        lambda m: (
            "Principal repayment at maturity, uncapped"
            if m.group(1) == "sans plafond"
            else f"Principal repayment at maturity, {m.group(1).replace('plafond ', '')} cap"
        ),
    ),
    (
        re.compile(rf"^Rendement moyen ({_PCT}) par an$"),
        r"Mean return \1 p.a.",
    ),
    (
        re.compile(r"^Rendement annualisé simple \(([^)]+)\), par trajectoire$"),
        r"Simple annualized return (\1), per path",
    ),
    (
        re.compile(rf"^Coupon affiché ({_PCT})$"),
        r"Headline coupon \1",
    ),
    # --- Structure: 3D design & note surfaces ---
    (
        re.compile(rf"^Coupon équitable à ({_PCT}) de marge \(([^)]+)\)$"),
        r"Fair coupon at \1 margin (\2)",
    ),
    (
        re.compile(r"^Coupon équitable selon barrière et marge \(([^)]+)\)$"),
        r"Fair coupon by barrier and margin (\1)",
    ),
    (
        re.compile(r"^Valeur estimée \(% du nominal\), ([^)]+)$"),
        r"Estimated value (% of notional), \1",
    ),
    (
        re.compile(rf"^Term sheet actuel \(({_PCT})\)$"),
        r"Current term sheet (\1)",
    ),
    (
        re.compile(r"^Surface de structuration sous ([^…]+)…$"),
        r"Structuring surface under \1…",
    ),
    (
        re.compile(r"^Surface V\(S, τ\) sous ([^…]+)…$"),
        r"V(S, τ) surface under \1…",
    ),
    (
        re.compile(
            rf"^Grille évaluée sur ({_NUM}) trajectoires communes \(([^,]+), spread ({_NUM}) pb\)\. "
            r"Le losange marque le term sheet actuel\.$"
        ),
        r"Grid evaluated on \1 common paths (\2, \3 bp spread). The diamond marks the current term sheet.",
    ),
    (
        re.compile(
            rf"^Aperçu ([^,]+), ({_NUM}) trajectoires, mêmes tirages pour tous les points "
            rf"\(erreur type au plus ({_NUM}) pt\)\. Note (?:vivante|active), "
            rf"(jamais touchée, |barrière activée dès S ≤ KI, )?"
            rf"niveaux fixés en{_SP1}% du S₀ d{_AP}origine\.$"
        ),
        lambda m: (
            f"{m.group(1)} preview, {m.group(2)} paths, common random numbers across all points "
            f"(max std error {m.group(3)} pt). "
            + (
                "Active note, barrier triggered as soon as S ≤ KI"
                if m.group(4) and "activée" in m.group(4)
                else ("Active untouched note" if m.group(4) else "Active note")
            )
            + ", levels fixed in % of original S₀."
        ),
    ),
    # --- Tab 2: Pricer dynamic strings ---
    (
        re.compile(r"^Prix (GBM|Heston|Merton|Bates|Heston-Nandi|NGARCH-Q)$"),
        r"\1 Price",
    ),
    (
        re.compile(r"^Écart (GBM|Heston|Merton|Bates|Heston-Nandi|NGARCH-Q) [−-] (GBM|Heston|Merton|Bates|Heston-Nandi|NGARCH-Q)$"),
        r"\1 - \2 spread",
    ),
    (
        re.compile(
            rf"^Valeur Monte-Carlo de la note en{_SP1}% du nominal, sous ([^.]+)\. "
            rf"IC à 95{_SP}%{_SP}:{_SP1}\[({_NUM}) à ({_NUM})\]\. ({_NUM}) trajectoires, ({_NUM}) s\.$"
        ),
        r"Monte-Carlo note value (% of notional) under \1. 95% CI: [\2 to \3]. \4 paths, \5 s.",
    ),
    (
        re.compile(
            rf"^Prix ([^ ]+) [−-] prix ([^ ]+) \(le plus cher et le moins cher\), en{_SP1}% du nominal, "
            rf"puis divisé par l{_AP}erreur type combinée\. C{_AP}est le risque de modèle{_SP}:{_SP1}"
            r"même note, mêmes cotations, des dynamiques calibrées différentes\. "
            rf"Au-delà de 2 erreurs types, l{_AP}écart n{_AP}est pas du bruit\.$"
        ),
        (r"\1 price - \2 price (highest minus lowest) in % of notional, and divided by the combined "
        r"std error. This is model risk: same note, same market quotes, different calibrated dynamics. "
        r"Beyond 2 std errors, the gap is not Monte-Carlo noise."),
    ),
    (
        re.compile(
            rf"^En{_SP1}% du nominal, ± demi-largeur de l{_AP}IC à 95{_SP}%, ({_NUM}) trajectoires\. (.+)$"
        ),
        r"In % of notional, ± 95% CI half-width, \1 paths. \2",
    ),
    (
        re.compile(r"^Pricing Monte-Carlo sous (.+)…$"),
        lambda m: f"Monte-Carlo pricing under {_tr_model_list(m.group(1))}…",
    ),
    (
        re.compile(rf"^Grille de (\d+) pas par an\. Avec Sobol, plafond de ({_NUM}) trajectoires\.$"),
        r"Grid of \1 steps per year. With Sobol, capped at \2 paths.",
    ),
    (
        re.compile(
            rf"^Suite quasi-aléatoire brouillée \(16 réplications\), "
            rf"(exécutée par le moteur Rust|tirage des normales en Python), "
            rf"plafonnée à ({_NUM}) trajectoires\.$"
        ),
        lambda m: (
            f"Scrambled quasi-random sequence (16 replicates), "
            f"{'executed by the Rust engine' if 'Rust' in m.group(1) else 'normals drawn in Python'}, "
            f"capped at {m.group(2)} paths."
        ),
    ),
    (
        re.compile(rf"^Observation à ({_NUM} {_YEAR_U}) \(non rappelable\)$"),
        lambda m: f"Observation at {_tr_years(m.group(1))} (non-callable)",
    ),
    (
        re.compile(rf"^KI, coupon & rappel ({_PCT})$"),
        r"KI, coupon & call \1",
    ),
    (
        re.compile(rf"^Coupon & rappel ({_PCT})$"),
        r"Coupon & call \1",
    ),
    (
        re.compile(rf"^Barrière KI(?: \((?:échéance|obs\.)\))? & (rappel|fixing) ({_PCT})$"),
        lambda m: f"KI barrier & {'call' if m.group(1) == 'rappel' else 'fixing'} {m.group(2)}",
    ),
    (
        re.compile(rf"^sous ({_PCT})$"),
        r"below \1",
    ),
    (
        re.compile(rf"^KI & cpn ({_PCT})$"),
        r"KI & cpn \1",
    ),
    (
        re.compile(rf"^Sobol{_SP}:{_SP1}({_PCT}) du temps au tirage (Python|Sobol)$"),
        lambda m: f"Sobol: {m.group(1)} of time in {'Python' if m.group(2) == 'Python' else 'Sobol'} sampling",
    ),
    (
        re.compile(rf"^IC à 95{_SP}% à ({_NUM}) trajectoires$"),
        r"95% CI at \1 paths",
    ),
    (
        re.compile(rf"^IC encore chevauchants à ({_NUM}) trajectoires$"),
        r"CIs still overlapping at \1 paths",
    ),
    (
        re.compile(rf"^(Modèles|Extrêmes) distincts dès ({_NUM}) trajectoires$"),
        lambda m: f"{'Models' if m.group(1) == 'Modèles' else 'Extremes'} separate from {m.group(2)} paths",
    ),
    (
        re.compile(rf"^Techniques actives{_SP}:{_SP1}(.+)\.$"),
        lambda m: (
            f"Active techniques: {'none' if m.group(1).strip() == 'aucune' else m.group(1)}."
        ),
    ),
    (
        re.compile(r"^Écarts négligeables face à ([^.]+)$"),
        r"Negligible gaps vs. \1",
    ),
    (
        re.compile(r"^Les (options|coupons) portent l[’']écart \(([^)]+)\)$"),
        lambda m: f"{m.group(1).capitalize()} drive the gap ({m.group(2)})",
    ),
    (
        re.compile(r"^Écart au prix ([^ (]+) \(% du nominal\), par (?:brique|composante)$"),
        r"Gap vs. \1 price (% of notional), by component",
    ),
    (
        re.compile(r"^Écart au prix ([^ (]+) \(% du nominal\)$"),
        r"Gap vs. \1 price (% of notional)",
    ),
    (
        re.compile(r"^Référence (GBM|Heston|Merton|Bates|Heston-Nandi|NGARCH-Q)$"),
        r"\1 baseline",
    ),
    (
        re.compile(rf"^Variance standard / variance, à ({_NUM}) trajectoires$"),
        r"Standard variance / variance, at \1 paths",
    ),
    (
        re.compile(rf"^([^ :]+){_SP}:{_SP1}(.+?), (?:variance|var\.) ÷ ({_NUM})$"),
        r"\1: \2, variance ÷ \3",
    ),
    (
        re.compile(rf"^Sobol{_SP}:{_SP1}({_PCT}) du temps au tirage Python$"),
        r"Sobol: \1 of runtime in Python sampling",
    ),
    (
        re.compile(rf"^Temps par technique, ({_NUM}) trajectoires$"),
        r"Runtime by technique, \1 paths",
    ),
    (
        re.compile(r"^Prix = somme des (?:briques|composantes) \(([^)]+)\)$"),
        r"Price = sum of components (\1)",
    ),
    (
        re.compile(
            rf"^Put down-and-in vendu, barrière ({_PCT}) \((?:brique|composante) Options, Reiner-Rubinstein et correction BGK\)$"
        ),
        r"Short down-and-in put, \1 barrier (Options component, Reiner-Rubinstein + BGK correction)",
    ),
    (
        re.compile(
            rf"^Put down-and-in vendu, barrière ({_PCT}) \((?:brique|composante) Options\)$"
        ),
        r"Short down-and-in put, \1 barrier (Options component)",
    ),
    (
        re.compile(
            rf"^Put européen \+ digital vendus, barrière ({_PCT}) \((?:brique|composante) Options\)$"
        ),
        r"Short European put + digital, \1 barrier (Options component)",
    ),
    (
        re.compile(rf"^Put à la barrière \(({_PCT})\)$"),
        r"Put at barrier (\1)",
    ),
    (
        re.compile(rf"^Call au plafond \(({_PCT})\)$"),
        r"Call at cap (\1)",
    ),
    (
        re.compile(
            rf"^Sous ([^,]+), quels que soient les modèles comparés plus haut\. ({_NUM}) trajectoires "
            rf"par ligne, même graine\. Variance ÷{_SP}:{_SP1}SE² standard / SE²\. "
            rf"Gain moteur{_SP}:{_SP1}\(SE² × temps moteur\) standard / \(SE² × temps moteur\)\.$"
        ),
        lambda m: (
            f"Under {_tr_model_list(m.group(1))}, regardless of the models selected above. "
            f"{m.group(2)} paths per row, common seed. Variance ÷: standard SE² / SE². "
            "Engine efficiency: standard (SE² × engine time) / (SE² × engine time)."
        ),
    ),
    (
        re.compile(
            rf"^Aucun modèle choisi{_SP}:{_SP1}(.+?) par défaut\.$"
        ),
        lambda m: f"No model selected: defaulting to {_tr_model_list(m.group(1))}.",
    ),
    # --- Tab 2: Pricer 3D model-risk surface dynamic strings ---
    (
        re.compile(r"^Surface de risque de modèle \(([^)]+)\)…$"),
        r"Model-risk surface (\1)…",
    ),
    (
        re.compile(r"^Dispersion 3D sur (\d+) modèles…$"),
        r"3D dispersion across \1 models…",
    ),
    (
        re.compile(r"^Écart (Delta|Gamma|Vega|Valeur) \(B − A\)$"),
        lambda m: (
            f"{'Value' if m.group(1) == 'Valeur' else m.group(1)} difference (B − A)"
        ),
    ),
    (
        re.compile(r"^Valeur · (.+)$"),
        r"Value · \1",
    ),
    (
        re.compile(r"^Écart ([^−]+?) − (.+?) \(%\)$"),
        r"Spread \1 − \2 (%)",
    ),
    (
        re.compile(r"^Écart ([^−]+?) − (.+)$"),
        r"Spread \1 − \2",
    ),
    (
        re.compile(r"^Dispersion \((\d+) modèles\)$"),
        r"Dispersion (\1 models)",
    ),
    (
        re.compile(rf"^ΔV\(S, τ\) en{_SP}% nominal · pic ({_NUM}){_SP}%$"),
        r"ΔV(S, τ) in % notional · peak \1%",
    ),
    (
        re.compile(rf"^max − min sur V\(S, τ\) · pic ({_NUM}){_SP}%$"),
        r"max − min on V(S, τ) · peak \1%",
    ),
    (
        re.compile(r"^ΔV \(([^<]+)<br>− ([^<]+)\)<br>% nominal$"),
        r"ΔV (\1<br>− \2)<br>% notional",
    ),
    (
        re.compile(
            rf"^L{_AP}échéance d{_AP}une jambe \(({_NUM}) {_YEAR_U}\) dépasse celle "
            rf"de la note \(({_NUM}) {_YEAR_U}\)\.$"
        ),
        r"A leg maturity (\1 yr) exceeds the note maturity (\2 yr).",
    ),
    (
        re.compile(
            rf"^Le book compte (\d+) options? pour un coût de ({_PCT}) et un résidu de ({_PCT})\.$"
        ),
        lambda m: (
            f"The book holds {m.group(1)} option{'s' if int(m.group(1)) != 1 else ''} "
            f"at a cost of {m.group(2)} with a {m.group(3)} residual."
        ),
    ),
    (
        re.compile(
            rf"^Sous ([^,]+), la barre {_QUOT_L}(.+?){_QUOT_R} fait ({_NUM}) ms{_SP}:{_SP1}"
            rf"({_NUM}) ms de moteur et ({_NUM}) ms de tirage (Python|Sobol)\.$"
        ),
        lambda m: (
            f'Under {m.group(1)}, the "{_EXACT.get(m.group(2), m.group(2))}" bar takes '
            f"{m.group(3)} ms: {m.group(4)} ms engine and {m.group(5)} ms "
            f"{'Python' if m.group(6) == 'Python' else 'Sobol'} sampling."
        ),
    ),
    (
        re.compile(
            rf"^À S = ({_NUM}){_SP}% et τ = (.+?), l{_AP}écart ([^−]+?) − (.+?) "
            rf"culmine à ({_NUM}){_SP}% du nominal "
            rf"\(contre ({_NUM}){_SP}% à S₀ et τ = (.+?)\)\.$"
        ),
        (r"At S = \1% and τ = \2, the \3 − \4 spread peaks at \5% of notional "
        r"(vs. \6% at S₀ and τ = \7)."),
    ),
    (
        re.compile(
            rf"^À S = ({_NUM}){_SP}% et τ = (.+?), la dispersion entre les (\d+) modèles "
            rf"atteint ({_NUM}){_SP}% du nominal "
            rf"\(contre ({_NUM}){_SP}% à S₀ et τ = (.+?)\)\.$"
        ),
        (r"At S = \1% and τ = \2, dispersion across the \3 models reaches \4% of notional "
        r"(vs. \5% at S₀ and τ = \6)."),
    ),
    (
        re.compile(
            rf"^Grille spot × τ sur ({_NUM}) trajectoires antithétiques couplées "
            r"\(CRN, (\d+) pas par an, moteur (Rust|Numba)\)\. Le point t = 0 "
            rf"correspond au prix affiché en tête d{_AP}onglet\.$"
        ),
        (r"Spot × τ grid on \1 coupled antithetic paths (CRN, \2 steps/yr, \3 engine). "
        r"The t = 0 dot matches the headline price at the top of the tab."),
    ),
    (
        re.compile(
            r"^([^ ]+) et ([^ ]+) restent presque confondus sur toute la grille "
            rf"\(écart maximal sous 0,10{_SP}% du nominal\)\. Sur ce marché calibré, "
            r"le changement de modèle ne déplace pratiquement pas la valorisation\.$"
        ),
        (r"\1 and \2 stay nearly indistinguishable across the whole grid "
        r"(max gap under 0.10% of notional). On this calibrated market, switching models "
        r"barely moves the valuation."),
    ),
    (
        re.compile(
            r"^La comparaison ([^−]+?) − (.+?) oppose la volatilité plate de GBM à la "
            r"diffusion plus calme de Merton complétée par des sauts baissiers rares, "
            r"très sensibles aux courtes maturités\."
        ),
        (r"Comparing \1 − \2 contrasts flat-vol GBM against Merton's calmer diffusion "
        r"paired with rare downside jumps, which strongly affect short maturities."),
    ),
    (
        re.compile(
            r"^La comparaison ([^−]+?) − (.+?) isole l’impact du skew négatif et de la "
            r"volatilité variable face à la volatilité plate de GBM\."
        ),
        (r"Comparing \1 − \2 isolates the impact of negative skew and variable volatility "
        r"against flat-vol GBM."),
    ),
    (
        re.compile(
            r"^L’écart ([^−]+?) − (.+?) mesure le poids des sauts de prix et du "
            r"smile à courte maturité dans la valorisation\."
        ),
        r"The \1 − \2 gap measures the weight of price jumps and short-maturity smile in valuation.",
    ),
    (
        re.compile(
            r"^L’écart ([^−]+?) − (.+?) oppose deux dynamiques calibrées sur la "
            r"même surface mais dont la variance initiale et la persistance de "
            r"volatilité diffèrent, surtout à court horizon\."
        ),
        (r"The \1 − \2 gap contrasts two dynamics calibrated to the same surface whose "
        r"initial variance and volatility persistence differ, especially at short horizons."),
    ),
    # --- Tab 3: Mesurer dynamic strings ---
    (
        re.compile(
            rf"^([^·]+?) · Erreur type{_SP}:{_SP1}± ({_NUM}) · "
            r"(✓ Significatif|⚠ Non significatif) \((.+?)\)\. (.+)$"
        ),
        lambda m: _tr_greek_kpi_help(
            m.group(1), m.group(2), m.group(3), m.group(4), m.group(5)
        ),
    ),
    (
        re.compile(r"^Profil des Greeks selon le spot sous ([^…]+)…$"),
        r"Spot Greeks profile under \1…",
    ),
    (
        re.compile(r"^Comparaison \(([^)]+)\) sous ([^…]+)…$"),
        lambda m: f"Comparison ({m.group(1)}) under {m.group(2)}…",
    ),
    (
        re.compile(r"^Scénario B comparé à la référence A \(([^)]+)\)$"),
        lambda m: f"Scenario B compared to baseline A ({m.group(1)})",
    ),
    (
        re.compile(
            rf"^Comparaison CRN synchronisée sur (\d+) instants "
            rf"\(({_NUM}) trajectoires antithétiques communes, ([^,]+), "
            r"grille à (\d+) pas par an, moteur ([^)]+)\)\. "
            r"Valeurs en ([^.]+)\.$"
        ),
        lambda m: (
            f"Synchronized CRN comparison over {m.group(1)} time steps "
            f"({m.group(2)} common antithetic paths, {m.group(3)}, "
            f"{m.group(4)} steps/yr grid, {m.group(5)} engine). Values in "
            f"{_EXACT.get(m.group(6).strip(), m.group(6).strip())}."
        ),
    ),
    (
        re.compile(
            rf"^À t = (.+?), S = ({_NUM}){_SP}% et Δσ = (.+?), l{_AP}écart "
            r"\((.+?) − (.+?)\) sur (?:le|la) (delta|gamma|vega|valeur) "
            rf"culmine à ({_NUM}){_SP}(%/pt²?|%/pt|%)(?: pour (le desk|l{_AP}investisseur))?\.$"
        ),
        lambda m: (
            f"At t = {m.group(1)}, S = {m.group(2)}% and Δσ = {m.group(3)}, "
            f"the difference ({m.group(4)} − {m.group(5)}) in "
            f"{'value' if m.group(6) == 'valeur' else m.group(6)} peaks at "
            f"{m.group(7)} {m.group(8)}"
            + (
                f" for {'the desk' if m.group(9) == 'le desk' else 'the investor'}"
                if m.group(9)
                else ""
            )
            + "."
        ),
    ),
    (
        re.compile(
            r"^Sur tout le domaine commun, (.+?) et (.+?) donnent un "
            r"(delta|gamma|vega|valeur) identique\.$"
        ),
        lambda m: (
            f"Across the entire common domain, {m.group(1)} and {m.group(2)} "
            f"yield an identical {'value' if m.group(3) == 'valeur' else m.group(3)}."
        ),
    ),
    (
        re.compile(
            r"^Plus grand écart absolu \((.+?) − (.+?)\) sur toute "
            rf"l{_AP}animation\. À t = (.+?), S = ({_NUM}){_SP}%, Δσ = (.+?)\.$"
        ),
        lambda m: (
            f"Largest absolute difference ({m.group(1)} − {m.group(2)}) across "
            f"all frames. At t = {m.group(3)}, S = {m.group(4)}%, Δσ = {m.group(5)}."
        ),
    ),
    (
        re.compile(
            rf"^Moyenne de \|([^|]+) − ([^|]+)\| sur les ({_NUM}) "
            r"cellules du domaine commun\.$"
        ),
        lambda m: (
            f"Average of |{m.group(1)} − {m.group(2)}| across the {m.group(3)} "
            "cells of the common domain."
        ),
    ),
    (
        re.compile(
            rf"^Différence \((.+?) − (.+?)\) à S = ({_NUM}){_SP}%, "
            rf"t = (.+?) et Δσ = 0 pt\. Domaine commun{_SP}:{_SP1}"
            rf"({_NUM}) à ({_NUM}){_SP}%\.$"
        ),
        lambda m: (
            f"Difference ({m.group(1)} − {m.group(2)}) at S = {m.group(3)}%, "
            f"t = {m.group(4)} and Δσ = 0 pt. Common domain: "
            f"{m.group(5)} to {m.group(6)}%."
        ),
    ),
    (
        re.compile(r"jusqu’à (\d+) cpn mém\."),
        r"up to \1 mem. cpn",
    ),
    (
        re.compile(r"^(Delta|Gamma|Vega|Valeur) · Comparaison \((\d+) scénarios\)$"),
        lambda m: (
            f"{'Value' if m.group(1) == 'Valeur' else m.group(1)} · "
            f"Comparison ({m.group(2)} scenarios)"
        ),
    ),
    (
        re.compile(r"^Cartes (Delta|Gamma|Vega|Valeur) · (\d+) scénarios$"),
        lambda m: (
            f"{'Value' if m.group(1) == 'Valeur' else m.group(1)} maps · "
            f"{m.group(2)} scenarios"
        ),
    ),
    (
        re.compile(r"^Cartes (Delta|Gamma|Vega|Valeur) · "),
        lambda m: f"{'Value' if m.group(1) == 'Valeur' else m.group(1)} maps · ",
    ),
    (
        re.compile(r"^Écart (Delta|Gamma|Vega|Valeur) \(B − A\)$"),
        lambda m: (
            f"{'Value' if m.group(1) == 'Valeur' else m.group(1)} difference (B − A)"
        ),
    ),
    (
        re.compile(r"^Coupes (Delta|Gamma|Vega|Valeur) \(Δσ = (.+)\)$"),
        lambda m: (
            f"{'Value' if m.group(1) == 'Valeur' else m.group(1)} slices (Δσ = {m.group(2)})"
        ),
    ),
    (
        re.compile(r"^Coupes (Delta|Gamma|Vega|Valeur) selon le spot$"),
        lambda m: (
            f"{'Value' if m.group(1) == 'Valeur' else m.group(1)} spot slices"
        ),
    ),
    (
        re.compile(r"^Δ Valeur"),
        "Δ Value",
    ),
    (
        re.compile(r"^(?:Relief 3D animé|Surface 3D animée) \(([^)]+)\) sous ([^…]+)…$"),
        lambda m: (
            f"Animated 3D surface ({_EXACT.get(m.group(1), m.group(1))}) under {m.group(2)}…"
        ),
    ),
    (
        re.compile(rf"^Scénario unique{_SP}:{_SP1}(.+)\.$"),
        lambda m: f"Single scenario: {_EXACT.get(m.group(1), m.group(1))}.",
    ),
    (
        re.compile(r"^Mémoire chargée \(jusqu’à (\d+) coupons?\)$"),
        lambda m: (
            f"Loaded memory (up to {m.group(1)} "
            f"{'coupon' if m.group(1) == '1' else 'coupons'})"
        ),
    ),
    (
        re.compile(r"^Mémoire \((\d+) coupons?\)$"),
        lambda m: (
            f"Memory ({m.group(1)} {'coupon' if m.group(1) == '1' else 'coupons'})"
        ),
    ),
    (
        re.compile(r"^KI intacte \+ mémoire \((\d+) coupons?\)$"),
        lambda m: (
            f"KI intact + memory ({m.group(1)} "
            f"{'coupon' if m.group(1) == '1' else 'coupons'})"
        ),
    ),
    (
        re.compile(r"^KI touchée \+ mémoire \((\d+) coupons?\)$"),
        lambda m: (
            f"KI hit + memory ({m.group(1)} "
            f"{'coupon' if m.group(1) == '1' else 'coupons'})"
        ),
    ),
    (
        re.compile(
            rf"^Surface spot × Δσ animée sur (\d+) instants "
            rf"\(({_NUM}) trajectoires antithétiques, ([^,]+), "
            r"grille à (\d+) pas par an, moteur ([^)]+)\)\. "
            r"Valeurs en ([^.]+)\.$"
        ),
        lambda m: (
            f"Spot × Δσ surface animated over {m.group(1)} time steps "
            f"({m.group(2)} antithetic paths, {m.group(3)}, {m.group(4)} steps/yr grid, "
            f"{m.group(5)} engine). "
            f"{_EXACT.get('Valeurs en ' + m.group(6).strip() + '.', 'Values in ' + _EXACT.get(m.group(6).strip(), m.group(6).strip()) + '.')}"
        ),
    ),
    (
        re.compile(
            rf"^À t = (.+?), S = ({_NUM}){_SP}% et Δσ = (.+?), "
            r"la valeur culmine à "
            rf"({_NUM}){_SP}% du nominal\.$"
        ),
        lambda m: (
            f"At t = {m.group(1)}, S = {m.group(2)}% and Δσ = {m.group(3)}, "
            f"the value peaks at {m.group(4)}% of notional."
        ),
    ),
    (
        re.compile(
            rf"^À t = (.+?), S = ({_NUM}){_SP}% et Δσ = (.+?), "
            r"le (delta|gamma|vega) atteint son pic à "
            rf"({_NUM}){_SP}(%/pt²?|%/pt) pour (le desk|l{_AP}investisseur)\.$"
        ),
        lambda m: (
            f"At t = {m.group(1)}, S = {m.group(2)}% and Δσ = {m.group(3)}, "
            f"{m.group(4)} peaks at {m.group(5)} {m.group(6)} for "
            f"{'the desk' if m.group(7) == 'le desk' else 'the investor'}."
        ),
    ),
    (
        re.compile(rf"^Sous ([^,]+), (signe de l{_AP}investisseur|signe du desk)$"),
        lambda m: (
            f"Under {m.group(1)}, "
            f"{'investor sign' if 'investisseur' in m.group(2) else 'desk sign'}"
        ),
    ),
    (
        re.compile(
            rf"^Sommé sur les échéances, (signe de l{_AP}investisseur|signe du desk)$"
        ),
        lambda m: (
            "Summed across maturities, "
            f"{'investor sign' if 'investisseur' in m.group(1) else 'desk sign'}"
        ),
    ),
    (
        re.compile(
            rf"^Profil calculé par différences finies sur ({_NUM}) trajectoires "
            r"\(([^,]+), grille à (\d+) pas par an\)\. Valeurs en ([^.]+)\.$"
        ),
        lambda m: (
            f"Profile computed by finite differences on {m.group(1)} paths "
            f"({m.group(2)}, {m.group(3)} steps/yr grid). Values in "
            f"{_EXACT.get(m.group(4).strip(), m.group(4).strip())}."
        ),
    ),
    (
        re.compile(r"^Greeks et vega par bucket sous ([^…]+)…$"),
        r"Greeks and bucketed vega under \1…",
    ),
    (
        re.compile(
            rf"^({_NUM}) trajectoires, (\d+) pas par an\. Grille plus grossière que celle du pricing{_SP}:{_SP1}"
            r"aucun prix ici\.$"
        ),
        r"\1 paths, \2 steps per year. Coarser grid than pricing: no prices shown here.",
    ),
    (
        re.compile(
            r"^Calcul du jacobien de calibration pour ce marché \(≈ (\d+) s sur deux cœurs, "
            r"une seule fois par serveur\)…$"
        ),
        r"Computing calibration Jacobian for this market (≈ \1 s on two cores, once per server)…",
    ),
    (
        re.compile(
            r"^Greeks sous ([^.]+)\. Valeurs en ([^.]+)\. Erreur type par moyennes de lots\. "
            rf"⚠ Non significatif{_SP}:{_SP1}\|valeur\| sous deux erreurs types\.$"
        ),
        r"Greeks under \1. Values in \2. Std error via batch means. ⚠ Not significant: |value| below 2 std errors.",
    ),
    (
        re.compile(rf"^Vega maximal à K = ({_PCT}), T = ({_NUM} {_YEAR_U})$"),
        lambda m: f"Peak vega at K = {m.group(1)}, T = {_tr_years(m.group(2))}",
    ),
    (
        re.compile(r"^Bleu négatif, rouge positif, (.+)$"),
        r"Blue negative, red positive, \1",
    ),
    (
        re.compile(rf"^Vega le plus fort sur ({_NUM}–{_NUM}) an$"),
        r"Largest vega on \1 yr",
    ),
    (
        re.compile(
            rf"^Somme des buckets = vega total, ({_NUM}){_SP}% du nominal par point de vol, en ([^.]+)\.$"
        ),
        r"Sum of buckets = total vega, \1% of notional per vol point, in \2.",
    ),
    (
        re.compile(
            rf"^Rang (\d+){_SP}:{_SP1}le modèle ne voit qu(?:e |{_AP})(une seule direction|\d+ directions) de la surface\. (.+)$"
        ),
        lambda m: (
            f"Rank {m.group(1)}: the model sees only "
            f"{'a single direction' if m.group(2) == 'une seule direction' else m.group(2)} "
            f"of the surface. {m.group(3)}"
        ),
    ),
    (
        re.compile(r"^Vega parallèle seulement\. (.+)$"),
        r"Parallel vega only. \1",
    ),
    (
        re.compile(
            rf"^Valeur de la note pour un point de vol de plus sur toute la surface, en{_SP1}% du nominal, "
            r"en ([^.]+)\. ± une erreur type\.$"
        ),
        r"Note value change for +1 vol point across the entire surface, in % of notional, in \1. ± 1 std error.",
    ),
    (
        re.compile(
            rf"^([^ ]+) n{_AP}a pas de découpage du vega par cotation K×T ni par maturité\.$"
        ),
        r"\1 has no vega breakdown by K×T quote or maturity.",
    ),
    (
        re.compile(
            rf"^Vega par strike, sommé sur les échéances, en ([^.]+)\. "
            rf"Centre du \|vega\|{_SP}:{_SP1}({_NUM}) puis ({_NUM}) \(% du spot\)\.$"
        ),
        r"Vega by strike, summed across maturities, in \1. |Vega| center: \2 then \3 (% of spot).",
    ),
    (
        re.compile(r"^AAD plus rapide dès (\d+) buckets$"),
        r"AAD faster from \1 buckets",
    ),
    (
        re.compile(rf"^Différences finies devant jusqu{_AP}à (\d+)$"),
        r"Finite differences ahead up to \1",
    ),
    (
        re.compile(
            r"^AAD contre différences finies, de 1 à 52 buckets\. Quelques secondes "
            r"\(environ (\d+) s de compilation la première fois\)\.$"
        ),
        r"AAD vs. finite differences, from 1 to 52 buckets. A few seconds (about \1 s compilation on first run).",
    ),
    (
        re.compile(
            rf"^L{_AP}AAD coûte un passage avant et un arrière, quel que soit le nombre de buckets\. "
            rf"Les différences finies coûtent deux pricings par bucket\. Écart max \|AAD [−-] DF\| = (.+)\.$"
        ),
        (r"AAD costs one forward pass and one reverse pass regardless of bucket count. "
        r"Finite differences cost two pricings per bucket. Max |AAD - FD| = \1."),
    ),
    (
        re.compile(rf"^Lissé à ε = ({_NUM}){_SP}:{_SP1}biais de ({_NUM}) × 10⁻⁴$"),
        r"Smoothed at ε = \1: bias \2 × 10⁻⁴",
    ),
    (
        re.compile(rf"^Lissé à ε = ({_NUM}){_SP}:{_SP1}biais sous le bruit$"),
        r"Smoothed at ε = \1: bias within noise",
    ),
    (
        re.compile(
            rf"^naïf{_SP}:{_SP1}({_NUM}), gradient nul, biais ({_NUM}) \(hors échelle\)$"
        ),
        r"naive: \1, zero gradient, bias \2 (off scale)",
    ),
    (
        re.compile(
            rf"^Digitale à la monnaie, 1 an\. Lissé à ε = ({_NUM}){_SP}:{_SP1}biais ({_NUM}), "
            r"erreur type ({_NUM})\. Un ε plus grand réduit la variance et accroît le biais\.$".replace(
                "({_NUM})", f"({_NUM})"
            )
        ),
        r"ATM digital call, 1 yr. Smoothed at ε = \1: bias \2, std error \3. Larger ε lowers variance and increases bias.",
    ),
    (
        re.compile(rf"^AAD lissé \(ε = ({_NUM})\)$"),
        r"Smoothed AAD (ε = \1)",
    ),
    (
        re.compile(rf"^AAD lissé<br>ε = ({_NUM})$"),
        r"Smoothed AAD<br>ε = \1",
    ),
    # --- Tab 4: Couvrir dynamic strings ---
    (
        re.compile(r"^Buckets de la couverture manuelle sous ([^…]+)…$"),
        r"Manual hedge buckets under \1…",
    ),
    (
        re.compile(r"^Optimisation de la couverture sous ([^…]+)…$"),
        r"Optimizing hedge under \1…",
    ),
    (
        re.compile(
            rf"^(Achat|Vente) ({_NUM}) (Call|Put) · K ({_NUM}){_SP}% · T ({_NUM} {_YEAR_U})( · #\d+)?$"
        ),
        lambda m: (
            f"{'Buy' if m.group(1) == 'Achat' else 'Sell'} {m.group(2)} {m.group(3)} · "
            f"K {m.group(4)}% · T {_tr_years(m.group(5))}{m.group(6) or ''}"
        ),
    ),
    (
        re.compile(
            rf"^\+ (Achat|Vente) ({_NUM}) (Call|Put) ({_PCT}) · ({_NUM} {_YEAR_U})$"
        ),
        lambda m: (
            f"+ {'Buy' if m.group(1) == 'Achat' else 'Sell'} {m.group(2)} "
            f"{m.group(3)} {m.group(4)} · {_tr_years(m.group(5))}"
        ),
    ),
    (
        re.compile(
            rf"^#(\d+)/(\d+){_SP}:{_SP1}(Achat|Vente) ({_NUM}) (Call|Put) ({_PCT}) "
            rf"([^\s]+) → rés\. ({_PCT})$"
        ),
        lambda m: (
            f"#{m.group(1)}/{m.group(2)}: "
            f"{'Buy' if m.group(3) == 'Achat' else 'Sell'} {m.group(4)} {m.group(5)} "
            f"{m.group(6)} {m.group(7).replace('a', 'y')} → res. {m.group(8)}"
        ),
    ),
    (
        re.compile(
            rf"^Étape (\d+)(?:/(\d+))?{_SP}:{_SP1}note seule · résiduel ({_PCT})$"
        ),
        lambda m: (
            f"Step {m.group(1)}"
            + (f"/{m.group(2)}" if m.group(2) else "")
            + f": note alone · residual {m.group(3)}"
        ),
    ),
    (
        re.compile(rf"^Objectif défi \(({_PCT})\)$"),
        r"Challenge target (\1)",
    ),
    (
        re.compile(
            rf"^Sous ([^,]+), le smile de volatilité varie selon le strike et "
            rf"l{_AP}échéance\. La vue par défaut affiche (?:le relief 3D|la surface 3D) avant et après "
            rf"couverture avec le marqueur de chaque option ajoutée, et les "
            rf"paramètres d{_AP}affichage donnent aussi la Carte K × T et le Profil 2D\.$"
        ),
        (
            r"Under \1, the volatility smile varies across strike and maturity. "
            r"The default view shows the 3D surface before and after hedging with a marker "
            r"for each added option, while display settings also offer the K × T Map and 2D Profile."
        ),
    ),
    (
        re.compile(
            rf"^\*\*Mode actif{_SP}:{_SP1}([^.]+)\.\*\* (.+)$"
        ),
        lambda m: (
            f"**Active mode: {_tr_exact(m.group(1))}.** {_tr_exact(m.group(2))}"
        ),
    ),
    (
        re.compile(
            rf"^À l{_AP}étape (\d+), l{_AP}ajout de (Achat|Vente) ({_NUM}) (Call|Put) ({_PCT}) · "
            rf"({_NUM} {_YEAR_U}) (fait baisser|fait monter) le résiduel de ({_PCT}) à ({_PCT}) "
            rf"\(({_NUM}) pts, coût cumulé ({_PCT})\)\.$"
        ),
        lambda m: (
            f"At step {m.group(1)}, adding "
            f"{'Buy' if m.group(2) == 'Achat' else 'Sell'} {m.group(3)} {m.group(4)} "
            f"{m.group(5)} · {_tr_years(m.group(6))} "
            f"{'cuts' if m.group(7) == 'fait baisser' else 'raises'} the residual from "
            f"{m.group(8)} to {m.group(9)} ({m.group(10)} pts, cumulative cost {m.group(11)})."
        ),
    ),
    (
        re.compile(
            rf"^(Votre book|Le book actif) \((\d+) options?\) coûte ({_PCT}) pour un résidu de "
            rf"({_PCT}), face à ({_PCT}) sur la frontière à coût proche \(({_PCT})\)\.$"
        ),
        lambda m: (
            f"{'Your book' if m.group(1) == 'Votre book' else 'Active book'} "
            f"({m.group(2)} {'option' if m.group(2) in ('0', '1') else 'options'}) "
            f"costs {m.group(3)} for a {m.group(4)} residual, vs. {m.group(5)} on the "
            f"frontier at similar cost ({m.group(6)})."
        ),
    ),
    (
        re.compile(rf"^Prix ({_NUM}){_SP}% · delta ({_NUM}) · vega ({_NUM}){_SP}%/pt$"),
        r"Price \1% · delta \2 · vega \3%/pt",
    ),
    (
        re.compile(
            rf"^Univers{_SP}:{_SP1}({_NUM}) vanilles (?:hors de la monnaie|OTM), strikes de ({_NUM}) à ({_PCT}), "
            rf"échéance au plus ({_NUM} {_YEAR_U})\. ({_NUM}) cotations exclues \((?:demi-fourchette|demi-spread) ≥ prix\)\.$"
        ),
        lambda m: (
            f"Universe: {m.group(1)} OTM vanillas, strikes {m.group(2)} to {m.group(3)}, "
            f"maturity up to {_tr_years(m.group(4))}. {m.group(5)} quotes excluded (half-spread ≥ price)."
        ),
    ),
    (
        re.compile(r"^(\d+) sur (\d+)$"),
        r"\1 of \2",
    ),
    (
        re.compile(rf"^({_NUM}) unités?$"),
        lambda m: f"{m.group(1)} {'unit' if m.group(0).endswith('unité') else 'units'}",
    ),
    (
        re.compile(
            rf"^Unités de sous-jacent achetées \(positif\) ou vendues\. Son prix vaut 100{_SP}% du nominal, "
            r"car le nominal égale le spot \(100\)\.$"
        ),
        "Underlying units bought (positive) or sold. Price equals 100% of notional since notional equals spot (100).",
    ),
    (
        re.compile(
            rf"^Unités de sous-jacent achetées \(positif\) ou vendues\. "
            rf"Une unité vaut ({_PCT}) du nominal\."
            rf"(?: Sous ([^,]+), le sous-jacent neutralise le delta à paramètres figés "
            rf"\(∂V/∂S\), distinct du delta total recalibré affiché dans Mesurer tant "
            rf"que le vega par bucket reste ouvert\.)?$"
        ),
        lambda m: (
            f"Underlying units bought (positive) or sold. One unit is worth {m.group(1)} of notional."
            + (
                f" Under {m.group(2)}, the underlying neutralizes fixed-parameter delta (∂V/∂S), "
                "which differs from the recalibrated total delta shown in Measure while bucket vega remains open."
                if m.group(2)
                else ""
            )
        ),
    ),
    (
        re.compile(
            rf"^Régime de delta sous ([^:]+?){_SP}:{_SP1}l{_AP}onglet Mesurer affiche le delta "
            rf"total recalibré \(({_NUM}){_SP}%/pt\), tandis que Couvrir neutralise le delta à "
            rf"paramètres figés \(({_NUM}){_SP}%/pt\)\. Les deux se rejoignent une fois les "
            r"buckets de vega couverts\.$"
        ),
        (
            r"Delta regime under \1: the Measure tab shows recalibrated total delta (\2%/pt), "
            r"while Hedge neutralizes fixed-parameter delta (\3%/pt). Both converge once bucket vega is hedged."
        ),
    ),
    (
        re.compile(
            rf"^En S₀, delta résiduel = ({_NUM}){_SP}%/pt "
            rf"\(couverture ({_NUM}(?:{_SP}%/pt)?) contre passif ({_NUM}(?:{_SP}%/pt)?)\)\.$"
        ),
        r"At S₀, residual delta = \1%/pt (hedge \2 vs. liability \3).",
    ),
    (
        re.compile(
            rf"^Delta à paramètres figés \(({_NUM}){_SP}%/pt\), contre "
            rf"({_NUM}){_SP}%/pt en delta total recalibré dans Mesurer\.$"
        ),
        r"Fixed-parameter delta (\1%/pt), vs. \2%/pt recalibrated total delta in Measure.",
    ),
    (
        re.compile(
            rf"^Cotation K = ({_PCT}) non négociable \(bid ≤ 0\), ajustée sur K = ({_PCT})\.$"
        ),
        r"Quote K = \1 is not tradeable (bid ≤ 0), adjusted to K = \2.",
    ),
    (
        re.compile(
            rf"^La couverture augmente le résiduel de vega par bucket de ({_PCT}) à t = 0\. "
            r"Le Backtester montre le risque de la note sur toute sa vie\.$"
        ),
        r"The hedge increases bucket vega residual by \1 at t = 0. The Backtester shows note risk over its full life.",
    ),
    (
        re.compile(
            r"^1 [−-] ‖buckets après‖ / ‖buckets de la note‖, buckets de vega du modèle ([^.]+)\.$"
        ),
        r"1 - ‖residual buckets‖ / ‖note buckets‖, bucketed vega under \1.",
    ),
    (
        re.compile(
            rf"^La couverture retire ({_PCT}) du vega par bucket à t = 0\. Ce n{_AP}est pas "
            rf"({_PCT}) du risque sur la vie de la note{_SP}:{_SP1}le Backtester le montre\.$"
        ),
        r"The hedge removes \1 of bucketed vega at t = 0. That is not \2 of lifetime risk: the Backtest tab shows why.",
    ),
    (
        re.compile(rf"^La couverture retire ({_PCT}) du vega par bucket$"),
        r"Hedge removes \1 of bucketed vega",
    ),
    (
        re.compile(rf"^Le résidu dépasse la note de ({_PCT})$"),
        r"Residual exceeds note by \1",
    ),
    (
        re.compile(
            rf"^Vega parallèle seulement{_SP}:{_SP1}([^ ]+) n{_AP}a pas de vega par bucket, "
            r"la note et la couverture se comparent sur ce seul vega\.$"
        ),
        r"Parallel vega only: \1 has no bucketed vega; note and hedge are compared on parallel vega alone.",
    ),
    (
        re.compile(rf"^Par point de vol, en{_SP1}% du nominal, en ([^.]+)\.$"),
        r"Per vol point, in % of notional, in \1.",
    ),
    (
        re.compile(
            rf"^Pas de profil à animer sous ([^ :]+){_SP}:{_SP1}un seul vega, parallèle\.$"
        ),
        r"No profile to animate under \1: single parallel vega only.",
    ),
    (
        re.compile(
            r"^([✓✗][ \t\u00a0\u202f]+)?Vega par bucket retiré, au moins "
            rf"({_PCT})(?:[ \t\u00a0\u202f]*:[ \t\u00a0\u202f]+(\*\*[^*\n]+\*\*)([ \t\u00a0\u202f]*))?$",
            re.MULTILINE,
        ),
        lambda m: (
            f"{m.group(1) or ''}Bucketed vega removed, at least {m.group(2)}"
            + (f": {m.group(3)}{m.group(4)}" if m.group(3) else "")
        ),
    ),
    (
        re.compile(
            r"^([✓✗][ \t\u00a0\u202f]+)?Options, (\d+) au plus"
            r"(?:[ \t\u00a0\u202f]*:[ \t\u00a0\u202f]+(\*\*[^*\n]+\*\*)([ \t\u00a0\u202f]*))?$",
            re.MULTILINE,
        ),
        lambda m: (
            f"{m.group(1) or ''}Options, at most {m.group(2)}"
            + (f": {m.group(3)}{m.group(4)}" if m.group(3) else "")
        ),
    ),
    (
        re.compile(
            r"^([✓✗][ \t\u00a0\u202f]+)?Coût de mise en place, sous "
            rf"({_PCT}) du nominal"
            r"(?:[ \t\u00a0\u202f]*:[ \t\u00a0\u202f]+(\*\*[^*\n]+\*\*)([ \t\u00a0\u202f]*))?$",
            re.MULTILINE,
        ),
        lambda m: (
            f"{m.group(1) or ''}Set-up cost, below {m.group(2)} of notional"
            + (f": {m.group(3)}{m.group(4)}" if m.group(3) else "")
        ),
    ),
    (
        re.compile(
            rf"^Corrigé{_SP}:{_SP1}(?:appariement des buckets|bucket matching) sous ([^,]+), (\d+) options au plus, "
            rf"poids du coût ({_NUM}), le meilleur des (\d+) poids essayés\.(.*)$"
        ),
        r"Solution: bucket matching under \1, at most \2 options, cost weight \3 (best of \4 weights tried).\5",
    ),
    (
        re.compile(rf"^Élagage{_SP}:{_SP1}(\d+) options gardées$"),
        r"Pruning: \1 options kept",
    ),
    (
        re.compile(rf"^Itération (\d+){_SP}:{_SP1}(.+)$"),
        r"Iteration \1: \2",
    ),
    (
        re.compile(r"^Vega \(% nominal / pt de vol\), (.+)$"),
        r"Vega (% notional / vol pt), \1",
    ),
    (
        re.compile(rf"^Plus le coût pèse, moins d{_AP}options{_SP}:{_SP1}(\d+) → (\d+)$"),
        r"Higher cost weight, fewer options: \1 → \2",
    ),
    (
        re.compile(r"^Plafond de (\d+) options(?: atteint)?, (.+)$"),
        lambda m: (
            f"Cap of {m.group(1)} options"
            + (" reached" if "atteint" in m.group(0) else "")
            + f", {REPLICATION_FR_TO_EN.translate(m.group(2))}"
        ),
    ),
    (
        re.compile(rf"^Même nombre d{_AP}options, (.+)$"),
        lambda m: f"Same number of options, {REPLICATION_FR_TO_EN.translate(m.group(1))}",
    ),
    (
        re.compile(rf"^poids ({_NUM}){_SP}:{_SP1}(\d+) (options?)( \(hors frontière\))?$"),
        lambda m: (
            f"weight {m.group(1)}: {m.group(2)} "
            f"{'option' if m.group(3) == 'option' else 'options'}"
            + (" (off-frontier)" if m.group(4) else "")
        ),
    ),
    (
        re.compile(rf"^Erreur moyenne divisée par ({_NUM}) de 1 à (\d+)$"),
        r"Mean error divided by \1 from 1 to \2",
    ),
    (
        re.compile(r"^Erreur max par intervalle, (\d+) puts sur la barrière$"),
        r"Max error per interval, \1 barrier puts",
    ),
    (
        re.compile(rf"^Rebalancer chaque jour{_SP}:{_SP1}écart type ÷ ({_NUM})$"),
        r"Daily rebalancing: std dev ÷ \1",
    ),
    (
        re.compile(rf"^coût ({_PCT})$"),
        r"cost \1",
    ),
    (
        re.compile(r"^an$"),
        "yr",
    ),
    (
        re.compile(r"^ans(,?)$"),
        r"yrs\1",
    ),
    (
        re.compile(r"^entre$"),
        "between",
    ),
    (
        re.compile(r"^et$"),
        "and",
    ),
    (
        re.compile(r"^(%\{[^}]+\}) options, coût (%\{[^}]+\})$"),
        r"\1 options, cost \2",
    ),
    (
        re.compile(r"^entre (%\{[^}]+\}) et (%\{[^}]+\}) an$"),
        r"between \1 and \2 yr",
    ),
    # --- Tab 5: Backtester dynamic strings ---
    (
        re.compile(rf"^(?:Rejeu|Backtest) du book sur ({_NUM}) trajectoires…$"),
        r"Backtesting book on \1 paths…",
    ),
    (
        re.compile(
            rf"^Book (?:rejoué|backtesté) sous ([^ :]+){_SP}:{_SP1}note vendue plus (?:couverture|hedge) "
            rf"\(([^,)]+)(, hors échantillon)?, (\d+) options\), ({_NUM}) trajectoires\. "
            rf"{_PNL} actualisé à t = 0, en{_SP1}% du nominal\.$"
        ),
        lambda m: (
            f"Book backtested under {m.group(1)}: short note plus hedge "
            f"({_MODE_LOWER_MAP.get(m.group(2), m.group(2))}"
            f"{', out of sample' if m.group(3) else ''}, {m.group(4)} options), "
            f"{m.group(5)} paths. P&L discounted to t = 0, in % of notional."
        ),
    ),
    (
        re.compile(rf"^VaR 99{_SP}% divisée par ({_NUM}) au débouclage$"),
        r"99% VaR divided by \1 when unwound",
    ),
    (
        re.compile(rf"^La couverture (réduit|accroît) l{_AP}écart type de ({_PCT})$"),
        lambda m: f"Hedge {'cuts' if m.group(1) == 'réduit' else 'increases'} std dev by {m.group(2)}",
    ),
    (
        re.compile(rf"^(VaR|CVaR) 99{_SP}% \+({_NUM}){_SP}pt, écart type réduit de ({_PCT})$"),
        r"99% \1 +\2 pt, std dev cut by \3",
    ),
    (
        re.compile(rf"^(VaR|CVaR) 99{_SP}% \+({_NUM}){_SP}pt, l{_AP}écart type s{_AP}accroît$"),
        r"99% \1 +\2 pt, std dev increases",
    ),
    (
        re.compile(rf"^({_NUM}) trajectoires(?: sous ([^,]+))?, repères du couvert$"),
        lambda m: (
            f"{m.group(1)} paths"
            + (f" under {m.group(2)}" if m.group(2) else "")
            + ", hedged markers"
        ),
    ),
    (
        re.compile(rf"^Moyenne ({_NUM})$"),
        r"Mean \1",
    ),
    (
        re.compile(rf"^(VaR|CVaR) 99{_SP}% ({_NUM})$"),
        r"99% \1 \2",
    ),
    (
        re.compile(rf"^(VaR|CVaR) (\d+){_SP}%$"),
        r"\2% \1",
    ),
    (
        re.compile(rf"^Quantile ({_PCT})( \(médiane\))?$"),
        lambda m: f"{m.group(1)} quantile" + (" (median)" if m.group(2) else ""),
    ),
    (
        re.compile(rf"^Rappelée à ({_NUM} {_YEAR_U}){_SP}:{_SP1}(?:les vanilles (?:survivent|restent ouvertes)|vanilles ouvertes)$"),
        lambda m: f"Called at {_tr_years(m.group(1))}: vanillas stay open",
    ),
    (
        re.compile(rf"^Barrière KI touchée à ({_NUM} {_YEAR_U})$"),
        lambda m: f"KI barrier touched at {_tr_years(m.group(1))}",
    ),
    (
        re.compile(
            rf"^Barrière KI européenne franchie à l{_AP}échéance \(({_NUM} {_YEAR_U})\){_SP}:{_SP1}"
            rf"le sous-jacent finit sous la barrière, la note verse ({_PCT}) du nominal\. "
            rf"Sans couverture, le desk vendeur encaisse cette baisse \(([^)]+) à la fin\), "
            rf"le book rebalancé finit à ([^.]+)\.$"
        ),
        lambda m: (
            f"European KI barrier breached at maturity ({_tr_years(m.group(1))}): "
            f"the underlying closes below the barrier and the note pays {m.group(2)} of notional. "
            f"Unhedged, the short desk collects this drop ({m.group(3)} at expiry), "
            f"while the rebalanced book ends at {m.group(4)}."
        ),
    ),
    (
        re.compile(
            rf"^À l{_AP}échéance \(({_NUM} {_YEAR_U})\), le spot finit à ({_PCT}), "
            rf"sous la barrière KI européenne de ({_PCT}){_SP}:{_SP1}"
            rf"la note vaut alors ({_PCT}) du nominal, le P&(?:amp;)?L du desk non couvert ({_PCT}), "
            rf"le statique ({_PCT}), le rebalancé ({_PCT})\.$"
        ),
        lambda m: (
            f"At maturity ({_tr_years(m.group(1))}), spot finishes at {m.group(2)}, "
            f"below the {m.group(3)} European KI barrier: the note is worth {m.group(4)} of notional, "
            f"unhedged desk P&L {m.group(5)}, static {m.group(6)}, rebalanced {m.group(7)}."
        ),
    ),
    (
        re.compile(
            rf"^À ({_NUM} {_YEAR_U}){_SP}:{_SP1}spot ({_NUM}), note ({_PCT}) du nominal$"
        ),
        lambda m: f"At {_tr_years(m.group(1))}: spot {m.group(2)}, note {m.group(3)} of notional",
    ),
    (
        re.compile(
            rf"^t = ({_NUM} {_YEAR_U}) · spot ({_NUM}) · MTM ({_PCT}) \({_PNL} PV t = 0\)$"
        ),
        lambda m: f"t = {_tr_years(m.group(1))} · spot {m.group(2)} · MTM {m.group(3)} (P&L PV t = 0)",
    ),
    (
        re.compile(rf"^Saut ({_PCT}) / vol ({_NUM}){_SP1}pts$"),
        r"Jump \1 / vol \2 pts",
    ),
    (
        re.compile(
            rf"^Aucune des ({_NUM}) trajectoires cherchées ne donne le scénario {_QUOT_L}(.+?){_QUOT_R} sur cette note\.$"
        ),
        lambda m: (
            f'None of the {m.group(1)} searched paths produced the '
            f'"{_SCENARIO_MAP.get(m.group(2), m.group(2))}" scenario on this note.'
        ),
    ),
    (
        re.compile(
            rf"^La somme des termes est la moyenne du book (non couvert|tenu|débouclé) \(erreur type ({_NUM})\)\.$"
        ),
        lambda m: (
            f"Sum of terms equals the {_BOOK_SHORT_MAP[m.group(1)]} book mean (std error {m.group(2)})."
        ),
    ),
    (
        re.compile(rf"^{_PNL} net du book couvert sous ([^,]+), rouge = perte$"),
        r"Net P&L of hedged book under \1, red = loss",
    ),
    (
        re.compile(
            rf"^Repricing instantané à t = 0 sous ([^,]+), en{_SP1}% du nominal, "
            rf"aperçu à ({_NUM}) trajectoires\. Rouge = perte du desk\.$"
        ),
        r"Instantaneous repricing at t = 0 under \1, in % of notional, \2-path preview. Red = desk loss.",
    ),
    (
        re.compile(r"^Matrice de risque de modèle \(([^,]+), (\d+) (?:rejeux|backtests)\)…$"),
        lambda m: (
            f"Model-risk matrix ({_MODE_LOWER_MAP.get(m.group(1), m.group(1))}, {m.group(2)} backtests)…"
        ),
    ),
    (
        re.compile(r"^La couverture ([^ ]+) dans son propre monde$"),
        r"\1 hedge in its own world",
    ),
    (
        re.compile(r"^La couverture ([^ ]+) gagne partout$"),
        r"\1 hedge wins everywhere",
    ),
    (
        re.compile(r"^Le bon modèle gagne dans (\d+) mondes? sur (\d+)$"),
        r"The right model wins in \1 of \2 worlds",
    ),
    (
        re.compile(rf"^Écart type du {_PNL} couvert · (.+)$"),
        lambda m: f"Hedged P&L std dev · {_MODE_LOWER_MAP.get(m.group(1), m.group(1))}",
    ),
    (
        re.compile(
            rf"^Sans effet sous ([^ :]+){_SP}:{_SP1}le choc de pente ne se traduit "
            rf"qu{_AP}en paramètres de GBM ou de Heston \(ρ\)\.$"
        ),
        r"No effect under \1: skew slope shock only maps onto GBM or Heston (ρ) parameters.",
    ),
    (
        re.compile(r"\bdans (\d+) mondes? sur (\d+)"),
        r"in \1 of \2 worlds",
    ),
    (
        re.compile(
            rf"Dans le monde ([^,]+), la couverture ([^ ]+) l{_AP}emporte pourtant{_SP}:{_SP1}"
        ),
        r"In the \1 world, the \2 hedge wins nonetheless: ",
    ),
    (
        re.compile(r"Dans le monde ([^,]+), "),
        r"In the \1 world, ",
    ),
    (
        re.compile(r"pour la couverture (?!construite\b)([A-Za-z0-9-]+)"),
        r"for the \1 hedge",
    ),
    # --- M3: Page 5 Backtester dynamic strings ---
    (
        re.compile(
            rf"^Statique tenu{_SP}:{_SP1}({_PCT})"
            rf"(?:, statique débouclé au rappel{_SP}:{_SP1}({_PCT}))?, "
            rf"non couvert{_SP}:{_SP1}({_PCT})\.$"
        ),
        lambda m: (
            f"Static held: {m.group(1)}"
            + (f", static unwound at call: {m.group(2)}" if m.group(2) else "")
            + f", unhedged: {m.group(3)}."
        ),
    ),
    (
        re.compile(
            rf"^Note vendue seule, sans couverture \(écart type ({_PCT}) contre ({_PCT}) en statique tenu\)\.$"
        ),
        r"Short note alone without hedge (std dev \1 vs. \2 for static held).",
    ),
    (
        re.compile(
            rf"^(Baisse|Hausse) de l{_AP}écart type du statique tenu \(({_PCT})\) "
            rf"face au non couvert \(({_PCT})\)"
            rf"(?:, contre ({_PCT}) en statique débouclé au rappel)?\.$"
        ),
        lambda m: (
            f"Std dev {'reduction' if m.group(1) == 'Baisse' else 'increase'} of static held "
            f"({m.group(2)}) vs. unhedged ({m.group(3)})"
            + (f", compared to {m.group(4)} for static unwound at call" if m.group(4) else "")
            + "."
        ),
    ),
    (
        re.compile(
            rf"(?:Couverture statique contre-productive|Hedge statique contre-productif){_SP}:{_SP1}l{_AP}écart type du {_PNL} passe "
            rf"de ({_PCT}) \(non couvert\) à ({_PCT})"
            rf"(?: et la VaR 99{_SP}% de ({_PCT}) à ({_PCT}))?\."
        ),
        lambda m: (
            f"Counterproductive static hedge: P&L std dev rises from {m.group(1)} (unhedged) to {m.group(2)}"
            + (f" and 99% VaR from {m.group(3)} to {m.group(4)}" if m.group(3) else "")
            + "."
        ),
    ),
    (
        re.compile(
            rf"Décalage d{_AP}échéance{_SP}:{_SP1}des options courtes \(dès ({_NUM} {_YEAR_U})\) "
            rf"expirent bien avant la note \(({_NUM} {_YEAR_U})\) alors que le sous-jacent statique "
            rf"reste ouvert jusqu{_AP}à la fin, créant une exposition directionnelle (?:nue|non hedgée)\."
        ),
        lambda m: (
            f"Maturity mismatch: short-dated options (as short as {_tr_years(m.group(1))}) "
            f"expire well before the note ({_tr_years(m.group(2))}) while the static underlying "
            "remains open to maturity, creating naked directional exposure."
        ),
    ),
    (
        re.compile(rf"^({_NUM}) trajectoires(?: sous ([^,]+))?, par issue$"),
        lambda m: (
            f"{m.group(1)} paths"
            + (f" under {m.group(2)}" if m.group(2) else "")
            + ", by outcome"
        ),
    ),
    (
        re.compile(rf"^Rappel ({_PCT})$"),
        r"Autocall \1",
    ),
    (
        re.compile(rf"^{_PNL} moyen du book{_SP}:{_SP1}({_PCT})$"),
        r"Book mean P&L: \1",
    ),
    (
        re.compile(r"^Vol parallèle \(([^)]+)\)$"),
        r"Parallel vol (\1)",
    ),
    (
        re.compile(r"^Pente du skew \(([^)]+)\)$"),
        r"Skew slope (\1)",
    ),
    (
        re.compile(r"^Saut du spot \(([^)]+)\)$"),
        r"Spot jump (\1)",
    ),
    (
        re.compile(rf"^Pire choc{_SP}:{_SP1}(vol parallèle|pente du skew|saut du spot) \(({_PCT})\)$"),
        lambda m: {
            "vol parallèle": "parallel vol",
            "pente du skew": "skew slope",
            "saut du spot": "spot jump",
        }[m.group(1)].capitalize()
        + f" worst shock ({m.group(2)})",
    ),
    (
        re.compile(rf"^La couverture réduit la pire perte de ({_PCT})$"),
        r"The hedge cuts the worst loss by \1",
    ),
    (
        re.compile(
            rf"^Aux extrêmes, la pire perte monte à ({_PCT}) \(contre ({_PCT})\)$"
        ),
        r"At extremes, the worst loss rises to \1 (vs. \2)",
    ),
    (
        re.compile(
            rf"^{_PNL} net instantané sous ([^,]+), même échelle · rouge = perte · "
            r"point noir = choc actif \(([^)]+)\)$"
        ),
        r"Instantaneous net P&L under \1, shared scale · red = loss · black dot = active shock (\2)",
    ),
    (
        re.compile(
            rf"^Au choc actif \(([^)]+)\){_SP}:{_SP1}la note seule affiche ({_PCT}) "
            rf"du nominal, la couverture apporte ({_PCT}), pour un net desk de ({_PCT})\.$"
        ),
        r"At the active shock (\1): the bare note posts \2 of notional and the hedge adds \3, for a net desk P&L of \4.",
    ),
    # --- Tab 4: 4-Greek balance, spot profile & book architecture patterns ---
    (
        re.compile(r"^Bilan des (?:Grecs|Greeks) et profil spot sous ([^…]+)…$"),
        r"Greek balance & spot profile under \1…",
    ),
    (
        re.compile(r"^Chocs étalons en S₀ et coupe spot \(([^)]+)\)$"),
        r"Standardized S₀ shocks & spot slice (\1)",
    ),
    (
        re.compile(r"^Carte K × T et (?:survie du bouclier|échéances du hedge) \(([^)]+)\)$"),
        r"K × T map & hedge expiry schedule (\1)",
    ),
    (
        re.compile(rf"^(\d+) options?, (?:bouclier éteint|hedge expiré) à ({_NUM} {_YEAR_U})$"),
        lambda m: (
            f"{m.group(1)} {'option' if int(m.group(1)) == 1 else 'options'}, "
            f"hedge expires at {_tr_years(m.group(2))}"
        ),
    ),
    (
        re.compile(rf"^(\d+) options?, ({_PCT}) (?:vivant|actif) jusqu{_AP}à T$"),
        lambda m: (
            f"{m.group(1)} {'option' if int(m.group(1)) == 1 else 'options'}, "
            f"{m.group(2)} active to T"
        ),
    ),
    (
        re.compile(r"^Architecture du book \((\d+) options?\)$"),
        lambda m: (
            f"Book architecture ({m.group(1)} "
            f"{'option' if int(m.group(1)) == 1 else 'options'})"
        ),
    ),
    (
        re.compile(rf"^Échéance ({_NUM} {_YEAR_U})$"),
        lambda m: f"Maturity {_tr_years(m.group(1))}",
    ),
    (
        re.compile(
            rf"^En S₀, le principal résiduel vient de (.+?) \(({_PCT}) du nominal, "
            rf"note ({_NUM}) contre couverture ({_NUM})\)\."
            rf"(?: Sur le profil (Gamma|Delta|Vega|Valeur), l{_AP}écart culmine à "
            rf"S = ({_PCT}) \(({_NUM}) contre ({_NUM}){_SP}([^)]+)\)\.)?$"
        ),
        lambda m: (
            f"At S₀, the largest residual comes from {REPLICATION_FR_TO_EN.translate(m.group(1))} "
            f"({m.group(2)} of notional, note {m.group(3)} vs. hedge {m.group(4)})."
            + (
                f" On the {'Value' if m.group(5) == 'Valeur' else m.group(5)} profile, "
                f"the gap peaks at S = {m.group(6)} "
                f"({m.group(7)} vs. {m.group(8)} {REPLICATION_FR_TO_EN.translate(m.group(9))})."
                if m.group(5)
                else ""
            )
        ),
    ),
    (
        re.compile(
            rf"^La ligne principale est (achat|vente) (call|put) K = ({_PCT}), "
            rf"T = ({_NUM} {_YEAR_U}) \(({_PCT}) du (?:bouclier|hedge)\)\. (.+)$"
        ),
        lambda m: (
            f"The largest leg is {'long' if m.group(1) == 'achat' else 'short'} "
            f"{m.group(2)} K = {m.group(3)}, T = {_tr_years(m.group(4))} "
            f"({m.group(5)} of the hedge). {REPLICATION_FR_TO_EN.translate(m.group(6))}"
        ),
    ),
    (
        re.compile(
            rf"^Toutes les options expirent au plus tard à ({_NUM} {_YEAR_U}), "
            rf"avant l{_AP}échéance finale \(({_NUM} {_YEAR_U})\)\.$"
        ),
        lambda m: (
            f"All options expire no later than {_tr_years(m.group(1))}, "
            f"before final maturity ({_tr_years(m.group(2))})."
        ),
    ),
    (
        re.compile(
            rf"^Dès ({_NUM} {_YEAR_U}), le (?:bouclier|hedge vega) recule à ({_PCT}) "
            rf"puis reste actif jusqu{_AP}à ({_NUM} {_YEAR_U})\.$"
        ),
        lambda m: (
            f"From {_tr_years(m.group(1))}, the vega hedge drops to {m.group(2)} "
            f"and stays active until {_tr_years(m.group(3))}."
        ),
    ),
    (
        re.compile(
            rf"^Les (\d+) options? (?:cou(?:rt|rent)|couvre(?:nt)?) jusqu{_AP}à l{_AP}échéance finale "
            rf"\(({_NUM} {_YEAR_U})\)\.$"
        ),
        lambda m: (
            f"All {m.group(1)} {'option covers' if int(m.group(1)) == 1 else 'options cover'} "
            f"to final maturity ({_tr_years(m.group(2))})."
        ),
    ),
    # --- Tab 5: Dynamic 3D stress patterns ---
    (
        re.compile(r"^Stress 3D animé dans le temps sous ([^…]+)…$"),
        r"Time-animated 3D stress under \1…",
    ),
    (
        re.compile(rf"^Saut{_SP}:{_SP1}({_PCT})$"),
        r"Jump: \1",
    ),
    (
        re.compile(rf"^t = ({_NUM} {_YEAR_U})$"),
        lambda m: f"t = {_tr_years(m.group(1))}",
    ),
    (
        re.compile(rf"^({_NUM} {_YEAR_U}) \((\d+)/(\d+) opt\.\)$"),
        lambda m: f"{_tr_years(m.group(1))} ({m.group(2)}/{m.group(3)} opt.)",
    ),
    (
        re.compile(rf"^({_NUM} {_YEAR_U})$"),
        lambda m: _tr_years(m.group(1)),
    ),
    (
        re.compile(
            rf"^t = ({_NUM} {_YEAR_U}) \(τ = ({_NUM} {_YEAR_U})\) · "
            rf"(?:(\d+)/(\d+) options? (?:vivantes?|actives?)|0 option) · "
            rf"choc actif{_SP}:{_SP1}({_PCT}) → ({_PCT}) \(([^)]+)\)$"
        ),
        lambda m: (
            f"t = {_tr_years(m.group(1))} (τ = {_tr_years(m.group(2))}) · "
            + (
                f"{m.group(3)}/{m.group(4)} "
                f"{'active option' if int(m.group(3)) <= 1 else 'active options'}"
                if m.group(3) is not None
                else "0 options"
            )
            + f" · active shock: {m.group(5)} → {m.group(6)} "
            f"({m.group(7).replace(' · KI touchée', ' · KI hit')})"
        ),
    ),
    (
        re.compile(
            rf"^Sans choc actif, la pire cellule passe de ({_PCT}) à t = 0 à ({_PCT}) "
            rf"à t = ({_NUM} {_YEAR_U}) \((\d+)/(\d+) options? (?:vivantes?|actives?)\)\.$"
        ),
        lambda m: (
            f"With no active shock, the worst cell moves from {m.group(1)} at t = 0 "
            f"to {m.group(2)} at t = {_tr_years(m.group(3))} "
            f"({m.group(4)}/{m.group(5)} "
            f"{'active option' if int(m.group(4)) <= 1 else 'active options'})."
        ),
    ),
    (
        re.compile(
            rf"^Sans choc actif, la pire cellule atteint ({_PCT}) à t = 0\.$"
        ),
        r"With no active shock, the worst cell reaches \1 at t = 0.",
    ),
    (
        re.compile(
            rf"^Au choc actif \(([^)]+)\){_SP}:{_SP1}la note seule affiche ({_PCT}) "
            rf"à t = 0, pour un net desk couvert de ({_PCT})\.$"
        ),
        r"At the active shock (\1): the bare note posts \2 at t = 0, for a hedged desk net of \3.",
    ),
    (
        re.compile(
            rf"^Au choc actif \(([^)]+)\){_SP}:{_SP1}le net desk couvert passe de "
            rf"({_PCT}) à t = 0 \(note seule ({_PCT})\) à ({_PCT}) à "
            rf"t = ({_NUM} {_YEAR_U}) \((\d+)/(\d+) options? (?:vivantes?|actives?)\)\.$"
        ),
        lambda m: (
            f"At the active shock ({m.group(1)}): hedged desk net moves from {m.group(2)} "
            f"at t = 0 (bare note {m.group(3)}) to {m.group(4)} at t = {_tr_years(m.group(5))} "
            f"({m.group(6)}/{m.group(7)} "
            f"{'active option' if int(m.group(6)) <= 1 else 'active options'})."
        ),
    ),
    (
        re.compile(
            rf"^Résultat net du book couvert à t = 0 \(couverture ({_PCT}), "
            rf"amortissement ({_NUM}) pt\)\.$"
        ),
        r"Net P&L of the hedged book at t = 0 (hedge \1, cushion \2 pt).",
    ),
    (
        re.compile(
            rf"^Pire (?:tenue|{_PNL}) au choc actif en cours de vie, atteint(?:e)? à t = ({_NUM} {_YEAR_U}) "
            rf"\((\d+)/(\d+) options? (?:vivantes?|actives?), note seule ({_PCT})\)\.$"
        ),
        lambda m: (
            f"Worst active-shock P&L over the note's life, reached at "
            f"t = {_tr_years(m.group(1))} ({m.group(2)}/{m.group(3)} active options, "
            f"bare note {m.group(4)})."
        ),
    ),
    (
        re.compile(
            rf"^Évolution du coussin \|Note seule\| − \|Net couvert\| entre t = 0 et "
            rf"t = ({_NUM} {_YEAR_U}) \((\d+)/(\d+) options expirant avant T\)\.$"
        ),
        lambda m: (
            f"Change in cushion |Bare note| - |Hedged net| between t = 0 and "
            f"t = {_tr_years(m.group(1))} ({m.group(2)}/{m.group(3)} options expiring before T)."
        ),
    ),
    (
        re.compile(
            rf"^Part du choc initial absorbée par la couverture "
            rf"\(({_NUM}) pt neutralisés sur ({_NUM}) pt\)\."
            rf"(?: (?:Ensuite, (\d+)/(\d+) options expirent avant ({_NUM} {_YEAR_U})\.|"
            rf"Toutes les options (?:courent|couvrent) jusqu{_AP}à ({_NUM} {_YEAR_U})\.))?$"
        ),
        lambda m: (
            f"Share of the initial shock absorbed by the hedge "
            f"({m.group(1).replace(',', '.')} pt cushioned out of "
            f"{m.group(2).replace(',', '.')} pt)."
            + (
                f" Later, {m.group(3)}/{m.group(4)} options expire before {_tr_years(m.group(5))}."
                if m.group(3)
                else (
                    f" All options run until {_tr_years(m.group(6))}."
                    if m.group(6)
                    else ""
                )
            )
        ),
    ),
    (
        re.compile(
            rf"^Valeur négative{_SP}: la couverture amplifie le choc de "
            rf"({_NUM}) pt au lieu de l{_AP}amortir\."
            rf"(?: (?:Ensuite, (\d+)/(\d+) options expirent avant ({_NUM} {_YEAR_U})\.|"
            rf"Toutes les options (?:courent|couvrent) jusqu{_AP}à ({_NUM} {_YEAR_U})\.))?$"
        ),
        lambda m: (
            f"Negative value: the hedge amplifies the shock by "
            f"{m.group(1).replace(',', '.')} pt instead of cushioning it."
            + (
                f" Later, {m.group(2)}/{m.group(3)} options expire before {_tr_years(m.group(4))}."
                if m.group(2)
                else (
                    f" All options run until {_tr_years(m.group(5))}."
                    if m.group(5)
                    else ""
                )
            )
        ),
    ),
    (
        re.compile(
            rf"^Impact quasi nul sur la note seule \(({_PCT})\){_SP}: "
            rf"aucun choc significatif à amortir\."
            rf"(?: (?:Ensuite, (\d+)/(\d+) options expirent avant ({_NUM} {_YEAR_U})\.|"
            rf"Toutes les options (?:courent|couvrent) jusqu{_AP}à ({_NUM} {_YEAR_U})\.))?$"
        ),
        lambda m: (
            f"Near-zero impact on the bare note ({m.group(1)}): "
            "no meaningful shock to absorb."
            + (
                f" Later, {m.group(2)}/{m.group(3)} options expire before {_tr_years(m.group(4))}."
                if m.group(2)
                else (
                    f" All options run until {_tr_years(m.group(5))}."
                    if m.group(5)
                    else ""
                )
            )
        ),
    ),
    (
        re.compile(
            rf"^Stress combiné animé sur (\d+) instants sous ([^,]+), en{_SP}% du nominal "
            rf"\(({_NUM}) trajectoires antithétiques CRN, moteur (Rust|Numba)\)\. "
            rf"Échelle verrouillée sur toute l{_AP}animation, rouge = perte du desk\."
            r"( Régime barrière KI déjà touchée\.)?$"
        ),
        lambda m: (
            f"Combined stress animated over {m.group(1)} timestamps under {m.group(2)}, "
            f"in % of notional ({m.group(3)} antithetic CRN paths, {m.group(4)} engine). "
            f"Locked scale across the animation, red = desk loss."
            + (" KI barrier already hit regime." if m.group(5) else "")
        ),
    ),
    (
        re.compile(
            rf"^L{_AP}animation sous ([^\s]+) montre comment la convexité autour du plancher "
            rf"et du plafond se raidit à l{_AP}approche de l{_AP}échéance\. "
            rf"Les paramètres d{_AP}affichage permettent aussi d{_AP}ouvrir les contours 2D "
            r"ou les chocs isolés\.$"
        ),
        r"The animation under \1 shows how convexity around the floor and cap steepens approaching maturity. Display settings also open 2D contours or isolated shocks.",
    ),
    (
        re.compile(
            rf"^Les boutons de crise à gauche pilotent le point noir sous ([^.]+)\. "
            rf"Dans les paramètres d{_AP}affichage, basculez entre {_QUOT_L}Barrière KI intacte{_QUOT_R} "
            rf"et {_QUOT_L}Barrière KI déjà touchée{_QUOT_R} pour voir la rupture de régime "
            r"du hedge statique une fois le put activé\.$"
        ),
        r'The crisis buttons on the left drive the black dot under \1. In display settings, toggle between "KI barrier intact" and "KI barrier already hit" to see the static hedge regime break once the put knocks in.',
    ),
    (
        re.compile(
            rf"^Les boutons de crise à gauche pilotent le point noir sous ([^.]+)\. "
            rf"Sur barrière KI européenne \(observée à l{_AP}échéance\), la (?:falaise|discontinuité) "
            r"se raidit brutalement dans les derniers mois avant maturité\.$"
        ),
        r"The crisis buttons on the left drive the black dot under \1. With a European KI barrier (checked at maturity), the cliff steepens sharply in the final months before expiry.",
    ),
    (
        re.compile(
            rf"^Repricing instantané à t = 0 sous ([^,]+), en{_SP}% du nominal, "
            rf"aperçu sur ({_NUM}) trajectoires communes\. "
            r"Même échelle verticale à gauche et à droite, rouge = perte du desk\.$"
        ),
        r"Instantaneous repricing at t = 0 under \1, in % of notional, preview on \2 common paths. Shared vertical scale left and right, red = desk loss.",
    ),
    (
        re.compile(
            rf"^Chocs isolés à t = 0 sous ([^,]+), en{_SP}% du nominal\. "
            rf"Net = −Δ note \+ Δ couverture{_SP}:{_SP1}positif, le desk gagne\. (.*)$"
        ),
        r"Isolated shocks at t = 0 under \1, in % of notional. Net = -Δ note + Δ hedge: positive means desk gain. \2",
    ),
    (
        re.compile(
            rf"^Les boutons de crise et curseurs à gauche déplacent le point noir "
            rf"sur les deux reliefs sous ([^.]+)\. Les paramètres d{_AP}affichage "
            r"permettent aussi de passer aux courbes de niveau 2D ou aux chocs isolés "
            r"\(dont la pente du skew\)\.$"
        ),
        r"The crisis preset buttons and sliders on the left move the black dot across both reliefs under \1. Display settings also switch to 2D contours or isolated shocks (including skew slope).",
    ),
    (
        re.compile(
            rf"^({_NUM}) trajectoires sous ([^·]+) · repères du book statique tenu, "
            r"pertes VaR / CVaR positives à droite$"
        ),
        r"\1 paths under \2 · static held markers, positive VaR / CVaR losses on the right",
    ),
    (
        re.compile(rf"^Moy\. ({_NUM})$"),
        r"Mean \1",
    ),
    (
        re.compile(rf"^P&L près de ({_PCT})$"),
        r"P&L near \1",
    ),
    (
        re.compile(r"^Choc actif · Note seule$"),
        r"Active shock · Unhedged note",
    ),
    (
        re.compile(r"^Choc actif · Couvert$"),
        r"Active shock · Hedged",
    ),
    (
        re.compile(rf"^Choc dominant{_SP}:{_SP1}(vol parallèle|pente du skew|saut du spot) \(({_PCT})\)$"),
        lambda m: {
            "vol parallèle": "parallel vol",
            "pente du skew": "skew slope",
            "saut du spot": "spot jump",
        }[m.group(1)].capitalize()
        + f" dominant shock ({m.group(2)})",
    ),
    (
        re.compile(rf"^Repricing à t = 0(?: sous ([^,]+))?, en{_SP1}% du nominal$"),
        lambda m: (
            "Repricing at t = 0"
            + (f" under {m.group(1)}" if m.group(1) else "")
            + ", in % of notional"
        ),
    ),
    # --- Dynamic worked examples & reading lines ---
    (
        re.compile(
            rf"^la courbe {_QUOT_L}(.+?){_QUOT_R} s{_AP}arrête à ({_NUM} {_YEAR_U}), au niveau ({_PCT}) "
            rf"du fixing{_SP}:{_SP1}l{_AP}investisseur a reçu ({_PCT}) du nominal au total\."
            rf"(?: Sur la même échelle, {_QUOT_L}(.+?){_QUOT_R} finit à ({_PCT}) à ({_NUM} {_YEAR_U})\.)?$"
        ),
        lambda m: (
            f'the "{_tr_outcome_lower(m.group(1))}" path stops at {_tr_years(m.group(2))}, '
            f"at {m.group(3)} of fixing: the investor received {m.group(4)} of notional in total."
            + (
                f' On the same scale, "{_tr_outcome_lower(m.group(5))}" finishes at {m.group(6)} '
                f"at {_tr_years(m.group(7))}."
                if m.group(5)
                else ""
            )
        ),
    ),
    (
        re.compile(
            rf"^à la première date( de rappel)? \(({_NUM} {_YEAR_U})\), ({_PCT}) des ({_NUM}) notes sont encore en vie"
            rf"(?: et ({_PCT}) sont déjà rappelées)?\. À la fin, l{_AP}issue la plus fréquente est "
            rf"{_QUOT_L}(.+?){_QUOT_R}{_SP}:{_SP1}({_PCT}) \(± ({_PCT})\)\.$"
        ),
        lambda m: (
            f"at the first {'call ' if m.group(1) else ''}date ({_tr_years(m.group(2))}), "
            f"{m.group(3)} of the {m.group(4)} notes are still alive"
            + (f" and {m.group(5)} are already called" if m.group(5) else "")
            + f'. At the end, the most frequent outcome is "{_tr_outcome_lower(m.group(6))}": '
            f"{m.group(7)} (± {m.group(8)})."
        ),
    ),
    (
        re.compile(
            rf"^le point le plus bas est une note {_QUOT_L}(.+?){_QUOT_R} arrêtée à ({_NUM} {_YEAR_U}), "
            rf"au niveau ({_PCT}) du fixing{_SP}:{_SP1}l{_AP}investisseur a reçu ({_PCT}) de coupons et "
            rf"({_PCT}) de capital, soit ({_PCT}) au total\. Sur la référence, (.+)$"
        ),
        lambda m: (
            f'the lowest dot is a "{_tr_outcome_lower(m.group(1))}" note stopped at {_tr_years(m.group(2))}, '
            f"at {m.group(3)} of fixing: the investor received {m.group(4)} in coupons and {m.group(5)} in "
            f"principal, totaling {m.group(6)}. On the reference curve, {m.group(7)}"
        ),
    ),
    (
        re.compile(
            rf"à ({_PCT}) du fixing, (barrière touchée|sous la barrière européenne), "
            rf"l{_AP}obligation rend ({_PCT}) et le put vendu "
            rf"coûte ({_PCT}){_SP}:{_SP1}la note rembourse ({_PCT}) du nominal, la bande rouge\."
        ),
        lambda m: (
            f"at {m.group(1)} of fixing, "
            + ("below the European barrier" if "européenne" in m.group(2) else "barrier touched")
            + f", the bond repays {m.group(3)} and the short put costs {m.group(4)}: "
            f"the note repays {m.group(5)} of notional (the red band)."
        ),
    ),
    (
        re.compile(
            rf"à ({_PCT}) du fixing, l{_AP}obligation rend ({_PCT}) et le call acheté ajoute "
            rf"({_PCT}){_SP}:{_SP1}la note rembourse ({_PCT}) du nominal\."
        ),
        (r"at \1 of fixing, the bond repays \2 and the long call adds \3: "
        r"the note repays \4 of notional."),
    ),
    (
        re.compile(
            rf"^({_PCT}) des trajectoires sont rappelées à ({_NUM} {_YEAR_U}){_SP}:{_SP1}"
            rf"l{_AP}investisseur récupère alors 100{_SP}% du nominal plus le coupon de la date\.$"
        ),
        lambda m: (
            f"{m.group(1)} of paths are called at {_tr_years(m.group(2))}: "
            "the investor receives 100% of notional plus the period coupon."
        ),
    ),
    (
        re.compile(
            rf"^({_PCT}) des trajectoires finissent en perte à ({_NUM} {_YEAR_U}){_SP}:{_SP1}"
            rf"l{_AP}investisseur ne récupère alors en moyenne que ([^ ]+) du nominal\.$"
        ),
        lambda m: (
            f"{m.group(1)} of paths end with a loss at {_tr_years(m.group(2))}: "
            f"on average the investor recovers only {'less' if m.group(3) == 'moins' else m.group(3)} of notional."
        ),
    ),
    (
        re.compile(
            rf"^({_PCT}) des trajectoires vont jusqu{_AP}à l{_AP}échéance de ({_NUM} {_YEAR_U}) sans perte"
            rf"{_SP}:{_SP1}l{_AP}investisseur récupère (.+)\.$"
        ),
        lambda m: (
            f"{m.group(1)} of paths reach maturity at {_tr_years(m.group(2))} without loss: "
            f"the investor receives {m.group(3)}."
        ),
    ),
    (
        re.compile(rf"^La (?:brique|composante) Options vaut ({_NUM}){_SP}% du nominal{_SP}:{_SP1}(.+)$"),
        r"The Options component is worth \1% of notional: \2",
    ),
    # --- Anatomy, disaggregated waterfall & funding balance dynamic strings ---
    (
        re.compile(
            rf"^Put ({_PCT}) · Rappel ({_PCT}) · Cpn ({_PCT})$"
        ),
        r"Put \1 · Call \2 · Cpn \3",
    ),
    (
        re.compile(
            rf"^Put ({_PCT}) · Coupons ({_PCT})$"
        ),
        r"Put \1 · Coupons \2",
    ),
    (
        re.compile(
            rf"^Call ({_PCT}) · Plafond ({_PCT})$"
        ),
        r"Call \1 · Cap \2",
    ),
    (
        re.compile(
            rf"^Coût ({_PCT}) · Est\. ({_PCT}) · Marge ({_PCT})$"
        ),
        r"Cost \1 · Est. \2 · Margin \3",
    ),
    (
        re.compile(
            rf"^Coût ({_PCT}) · Est\. ({_PCT}) · Δ pair ({_PCT})$"
        ),
        r"Cost \1 · Est. \2 · Δ par \3",
    ),
    (
        re.compile(rf"^t = ({_NUM} {_YEAR_U}){_SP}:{_SP1}({_PCT})$"),
        lambda m: f"t = {_tr_years(m.group(1))}: {m.group(2)}",
    ),
    (
        re.compile(
            rf"^Sₜ = ({_PCT}) · bleu{_SP}:{_SP1}acheté · rouge{_SP}:{_SP1}vendu \(({_NUM}){_SP}pb\)$"
        ),
        r"Sₜ = \1 · blue: long · red: short (\2 bp)",
    ),
    (
        re.compile(
            rf"^Sₜ = ({_PCT}) · bleu{_SP}:{_SP1}acheté · rouge{_SP}:{_SP1}vendu$"
        ),
        r"Sₜ = \1 · blue: long · red: short",
    ),
    (
        re.compile(
            rf"^bleu{_SP}:{_SP1}acheté · rouge{_SP}:{_SP1}vendu \(({_NUM}){_SP}pb\)$"
        ),
        r"blue: long · red: short (\1 bp)",
    ),
    (
        re.compile(
            rf"^bleu{_SP}:{_SP1}ajoute · rouge{_SP}:{_SP1}retire \(% du nominal\)$"
        ),
        "blue: adds · red: removes (% of notional)",
    ),
    (
        re.compile(
            rf"^bleu{_SP}:{_SP1}acheté · rouge{_SP}:{_SP1}vendu \(spread ({_NUM}){_SP}pb\)$"
        ),
        r"blue: long · red: short (spread \1 bp)",
    ),
    (
        re.compile(
            rf"^spread ({_NUM}){_SP}pb · rouge{_SP}:{_SP1}vendu · bleu{_SP}:{_SP1}acheté$"
        ),
        r"spread \1 bp · red: short · blue: long",
    ),
    (
        re.compile(
            rf"^(?:t = {_NUM} {_YEAR_U}|Sₜ = {_PCT}(?: \(commun\))?) · .+$"
        ),
        lambda m: _tr_meta_line(m.group(0)),
    ),
    (
        re.compile(r"^constat dans (\d+) j$"),
        r"obs. in \1 d",
    ),
    (
        re.compile(r"^Réf\. \((.+)\)$"),
        lambda m: f"Ref. ({REPLICATION_FR_TO_EN.translate(m.group(1))})",
    ),
    (
        re.compile(rf"^Référence{_SP}:{_SP1}(.+) \(% du nominal\)$"),
        lambda m: f"Baseline: {REPLICATION_FR_TO_EN.translate(m.group(1))} (% of notional)",
    ),
    (
        re.compile(rf"^Spot fixe Sₜ = ({_PCT})( \(commun\))?$"),
        lambda m: f"Fixed spot Sₜ = {m.group(1)}" + (" (common)" if m.group(2) else ""),
    ),
    (
        re.compile(rf"^Pair ({_PCT})$"),
        r"Par \1",
    ),
    (
        re.compile(rf"^Trajectoire à Sₜ = ({_PCT}) \((.+)\)$"),
        lambda m: (
            f"Trajectory at Sₜ = {m.group(1)} "
            f"({REPLICATION_FR_TO_EN.translate(m.group(2))})"
        ),
    ),
    (
        re.compile(rf"^Trajectoire des (?:briques|composantes) \(Sₜ = ({_PCT})\)$"),
        r"Component trajectory (Sₜ = \1)",
    ),
    (
        re.compile(
            r"^(Valeur estimée|Briques comparées|Composantes comparées|Trajectoires) · (.+) vs (.+)$"
        ),
        lambda m: (
            f"{_tr_exact(m.group(1))} · "
            f"{REPLICATION_FR_TO_EN.translate(m.group(2))} vs "
            f"{REPLICATION_FR_TO_EN.translate(m.group(3))}"
        ),
    ),
    (
        re.compile(
            r"^(Valeur estimée|Briques comparées|Composantes comparées|Trajectoires) \((\d+) scénarios\)$"
        ),
        lambda m: f"{_tr_exact(m.group(1))} ({m.group(2)} scenarios)",
    ),
    (
        re.compile(
            r"^(Valeur estimée|Briques comparées|Composantes comparées|Trajectoires) · (\d+) scénarios$"
        ),
        lambda m: f"{_tr_exact(m.group(1))} · {m.group(2)} scenarios",
    ),
    (
        re.compile(r"^Δ vs (.+) \(% du nominal\)$"),
        lambda m: f"Δ vs {REPLICATION_FR_TO_EN.translate(m.group(1))} (% of notional)",
    ),
    (
        re.compile(r"^Δ (.+) \(% du nominal\)$"),
        lambda m: f"Δ {REPLICATION_FR_TO_EN.translate(m.group(1))} (% of notional)",
    ),
    (
        re.compile(r"^Δ (.+)$"),
        lambda m: f"Δ {REPLICATION_FR_TO_EN.translate(m.group(1))}",
    ),
    (
        re.compile(
            r"^(KI intacte|KI touchée|KI intacte \+ mém\.|KI touchée \+ mém\.|"
            r"Mémoire \([^)]+\)|Barrière européenne|Avec plafond|Sans plafond|"
            r"Note active) \(% du nominal\)$"
        ),
        lambda m: f"{REPLICATION_FR_TO_EN.translate(m.group(1))} (% of notional)",
    ),
    (
        re.compile(rf"^Sₜ ({_PCT})$"),
        r"Sₜ \1",
    ),
    (
        re.compile(
            rf"^Valeur ({_PCT}) · t = ({_NUM} {_YEAR_U}) \((.+)\)$"
        ),
        lambda m: (
            f"Value {m.group(1)} · t = {_tr_years(m.group(2))} "
            f"({REPLICATION_FR_TO_EN.translate(m.group(3))})"
        ),
    ),
    (
        re.compile(rf"^Valeur ({_PCT}) à t = ({_NUM} {_YEAR_U})$"),
        lambda m: f"Value {m.group(1)} at t = {_tr_years(m.group(2))}",
    ),
    (
        re.compile(
            rf"^Est\. ({_PCT}), marge ({_PCT})$"
        ),
        r"Est. \1, margin \2",
    ),
    (
        re.compile(
            rf"^Bilan à t = ({_NUM} {_YEAR_U}) · Total ({_PCT})$"
        ),
        lambda m: f"Balance at t = {_tr_years(m.group(1))} · Total {m.group(2)}",
    ),
    (
        re.compile(
            rf"^Bilan t = ({_NUM} {_YEAR_U}) · ({_PCT})$"
        ),
        lambda m: f"Balance t = {_tr_years(m.group(1))} · {m.group(2)}",
    ),
    (
        re.compile(rf"^Budget total ({_PCT})$"),
        r"Total budget \1",
    ),
    (
        re.compile(
            rf"^Complément au pair · (décote|surcote) \(marge t = 0{_SP}:{_SP1}({_PCT})\)$"
        ),
        lambda m: (
            f"Gap to par · {'discount' if m.group(1) == 'décote' else 'premium'} "
            f"(t = 0 margin: {m.group(2)})"
        ),
    ),
    (
        re.compile(
            rf"^Complément au pair \(marge t = 0{_SP}:{_SP1}({_PCT})\)$"
        ),
        r"Gap to par (t = 0 margin: \1)",
    ),
    (
        re.compile(
            rf"^Écart au pair \(marge initiale t = 0{_SP}:{_SP1}({_PCT})\)$"
        ),
        r"Gap to par (initial margin at t = 0: \1)",
    ),
    (
        re.compile(rf"^({_NUM} {_YEAR_U}) \((émission|échéance|théorique)\)$"),
        lambda m: (
            f"{_tr_years(m.group(1))} "
            f"({ {'émission': 'inception', 'échéance': 'maturity', 'théorique': 'theoretical'}[m.group(2)] })"
        ),
    ),
    (
        re.compile(
            rf"^Évolution de l{_AP}anatomie \((.+)\) sous (.+)…$"
        ),
        lambda m: (
            f"Anatomy evolution ({REPLICATION_FR_TO_EN.translate(m.group(1))}) "
            f"under {m.group(2)}…"
        ),
    ),
    (
        re.compile(
            rf"^Évolution sur (\d+) instants \((.+)\)\. Utilisez ▶ Lecture ou le curseur "
            rf"pour animer de l{_AP}émission à l{_AP}échéance\.$"
        ),
        lambda m: (
            f"Evolution across {m.group(1)} time steps ({_tr_sample_txt(m.group(2))}). "
            "Use ▶ Play or the slider to animate from inception to maturity."
        ),
    ),
    (
        re.compile(
            rf"^Trajectoire complète sur (\d+) instants à Sₜ = ({_PCT}) \((.+)\)\. "
            r"Réglez Sₜ dans le panneau latéral pour explorer un autre niveau\.$"
        ),
        lambda m: (
            f"Full trajectory across {m.group(1)} time steps at Sₜ = {m.group(2)} "
            f"({_tr_sample_txt(m.group(3))}). Adjust Sₜ in the sidebar to explore another level."
        ),
    ),
    (
        re.compile(
            rf"^Comparaison temporelle de (\d+) scénarios à Sₜ = ({_PCT}) \((.+)\)\. "
            r"Le premier scénario sélectionné sert de référence pour les écarts\.$"
        ),
        lambda m: (
            f"Timeline comparison of {m.group(1)} scenarios at Sₜ = {m.group(2)} "
            f"({_tr_sample_txt(m.group(3))}). The first selected scenario serves as baseline for spreads."
        ),
    ),
    (
        re.compile(
            r"^Comparaison animée de (\d+) scénarios sur (\d+) instants \((.+)\)\. "
            r"Le premier scénario sélectionné sert de référence pour les écarts\.$"
        ),
        lambda m: (
            f"Animated comparison of {m.group(1)} scenarios across {m.group(2)} time steps "
            f"({_tr_sample_txt(m.group(3))}). The first selected scenario serves as baseline for spreads."
        ),
    ),
    (
        re.compile(
            rf"^Spot courant Sₜ = ({_PCT}) ≤ KI \(({_PCT})\) exclu sous barrière "
            rf"continue non touchée{_SP}:{_SP1}lecture recalée à Sₜ = ({_PCT})\.$"
        ),
        (
            r"Current spot Sₜ = \1 ≤ KI (\2) excluded under intact continuous barrier: "
            r"reading clamped to Sₜ = \3."
        ),
    ),
    (
        re.compile(
            rf"^Spot courant Sₜ = ({_PCT}) ≤ KI \(({_PCT})\) exclu pour le scénario "
            rf"barrière continue non touchée{_SP}:{_SP1}comparaison recalée à Sₜ = ({_PCT})\.$"
        ),
        (
            r"Current spot Sₜ = \1 ≤ KI (\2) excluded for the intact continuous barrier scenario: "
            r"comparison clamped to Sₜ = \3."
        ),
    ),
    (
        re.compile(
            rf"^À spot fixe Sₜ = ({_PCT}) \((.+)\), le zéro-coupon remonte de ({_PCT}) "
            rf"à ({_PCT}), l{_AP}avantage de financement recule de ({_PCT}) à 0,00{_SP}%, "
            rf"et la valeur estimée passe de ({_PCT}) \(t = ({_NUM} {_YEAR_U})\) à "
            rf"({_PCT}) à l{_AP}échéance\.$"
        ),
        lambda m: (
            f"At fixed spot Sₜ = {m.group(1)} ({REPLICATION_FR_TO_EN.translate(m.group(2))}), "
            f"the zero-coupon pulls up from {m.group(3)} to {m.group(4)}, the funding benefit "
            f"shrinks from {m.group(5)} to 0.00%, and estimated value moves from {m.group(6)} "
            f"(t = {_tr_years(m.group(7))}) to {m.group(8)} at maturity."
        ),
    ),
    (
        re.compile(
            rf"^À spot fixe Sₜ = ({_PCT}), (.+) et (.+) donnent une valeur estimée "
            r"identique sur toute la durée de la note\.$"
        ),
        lambda m: (
            f"At fixed spot Sₜ = {m.group(1)}, {REPLICATION_FR_TO_EN.translate(m.group(2))} "
            f"and {REPLICATION_FR_TO_EN.translate(m.group(3))} produce identical estimated "
            "value over the entire life of the note."
        ),
    ),
    (
        re.compile(
            rf"^À spot fixe Sₜ = ({_PCT}), l{_AP}écart \((.+) − (.+)\) atteint ({_PCT}) "
            rf"à t = ({_NUM} {_YEAR_U}) avant de finir à ({_PCT}) à l{_AP}échéance\.$"
        ),
        lambda m: (
            f"At fixed spot Sₜ = {m.group(1)}, the spread "
            f"({REPLICATION_FR_TO_EN.translate(m.group(2))} − "
            f"{REPLICATION_FR_TO_EN.translate(m.group(3))}) peaks at {m.group(4)} at "
            f"t = {_tr_years(m.group(5))} before ending at {m.group(6)} at maturity."
        ),
    ),
    # --- Glossary dynamic Note active clauses ---
    (
        re.compile(rf"^(.+?)\s+Note active{_SP}:{_SP1}(.+)$"),
        lambda m: (
            f"{REPLICATION_FR_TO_EN.translate(m.group(1))} "
            f"Active note: {REPLICATION_FR_TO_EN.translate(m.group(2))}"
        ),
    ),
    (
        re.compile(rf"^Note active{_SP}:{_SP1}(.+)$"),
        lambda m: f"Active note: {REPLICATION_FR_TO_EN.translate(m.group(1))}",
    ),
    (
        re.compile(
            rf"^maturité ({_NUM} {_YEAR_U}), plancher garanti de ({_PCT}) à l{_AP}échéance\.$"
        ),
        lambda m: (
            f"maturity {_tr_years(m.group(1))}, guaranteed floor of {m.group(2)} at maturity."
        ),
    ),
    (
        re.compile(
            rf"^maturité ({_NUM} {_YEAR_U}), remboursement nominal de 100{_SP}% à l{_AP}échéance\.$"
        ),
        lambda m: f"maturity {_tr_years(m.group(1))}, 100% principal redemption at maturity.",
    ),
    (
        re.compile(rf"^maturité initiale ({_NUM} {_YEAR_U})\.$"),
        lambda m: f"initial maturity {_tr_years(m.group(1))}.",
    ),
    (
        re.compile(rf"^barrière KI à ({_PCT}) \(([^)]+)\)\.$"),
        lambda m: f"KI barrier at {m.group(1)} ({_tr_monitoring_clause(m.group(2))}).",
    ),
    (
        re.compile(
            rf"^KI à ({_PCT}) \(([^)]+)\), coupon à ({_PCT}), rappel à ({_PCT})\.$"
        ),
        lambda m: (
            f"KI at {m.group(1)} ({_tr_monitoring_clause(m.group(2))}), "
            f"coupon at {m.group(3)}, autocall at {m.group(4)}."
        ),
    ),
    (
        re.compile(
            rf"^seuil de rappel à ({_PCT})(?:, non rappelable avant ({_NUM} {_YEAR_U}))?\.$"
        ),
        lambda m: (
            f"autocall trigger at {m.group(1)}"
            + (f", non-callable before {_tr_years(m.group(2))}" if m.group(2) else "")
            + "."
        ),
    ),
    (
        re.compile(
            rf"^coupon de ({_PCT}) par an \(observation ([^)]+)\), seuil à ({_PCT}), "
            r"(avec|sans) effet mémoire\.$"
        ),
        lambda m: (
            f"{m.group(1)} p.a. coupon ({_FREQ_MAP.get(m.group(2), m.group(2))} observation), "
            f"barrier at {m.group(3)}, "
            f"{'with' if m.group(4) == 'avec' else 'without'} memory effect."
        ),
    ),
    (
        re.compile(
            rf"^coupon fixe de ({_PCT}) par an \(fréquence ([^)]+)\)\.$"
        ),
        lambda m: (
            f"{m.group(1)} p.a. fixed coupon "
            f"({_FREQ_MAP.get(m.group(2), m.group(2))} frequency)."
        ),
    ),
    (
        re.compile(
            rf"^protection à ({_PCT}), participation à ({_PCT}), "
            rf"(?:plafond à ({_PCT})|sans plafond)\.$"
        ),
        lambda m: (
            f"{m.group(1)} protection, {m.group(2)} participation, "
            + (f"cap at {m.group(3)}." if m.group(3) else "uncapped.")
        ),
    ),
    (
        re.compile(
            rf"^décrément AR en pourcentage \(({_PCT}) par an\)\.$"
        ),
        r"percentage AR decrement (\1 p.a.).",
    ),
    (
        re.compile(
            rf"^décrément AR en points fixes \(({_PCT}) du spot initial par an\)\.$"
        ),
        r"fixed-point AR decrement (\1 of initial spot p.a.).",
    ),
    (
        re.compile(r"^aucun décrément AR actif\.$"),
        "no active AR decrement.",
    ),
    (
        re.compile(
            rf"^coupons conditionnels de ({_PCT}) par an \(seuil ({_PCT}), "
            r"(avec|sans) mémoire\)\.$"
        ),
        lambda m: (
            f"{m.group(1)} p.a. conditional coupons ({m.group(2)} barrier, "
            f"{'with' if m.group(3) == 'avec' else 'without'} memory)."
        ),
    ),
    (
        re.compile(
            rf"^coupons fixes de ({_PCT}) par an, invariants au modèle\.$"
        ),
        r"\1 p.a. fixed coupons, model-invariant.",
    ),
    (
        re.compile(r"^billet sans coupon, écart porté par les options\.$"),
        "zero-coupon note, spread driven by options.",
    ),
    (
        re.compile(rf"^Phénix rappelable au seuil ({_PCT})\.$"),
        r"callable Phoenix at the \1 trigger.",
    ),
    (
        re.compile(
            r"^note sans rappel anticipé \(books non couvert et statique tenu uniquement\)\.$"
        ),
        "non-callable note (unhedged and static-held books only).",
    ),
    (
        re.compile(
            rf"^À Sₜ = ({_PCT}) \((.+)\), la note vaut ({_PCT}) à t = ({_NUM} {_YEAR_U}) "
            rf"\(zéro-coupon ({_PCT}), financement −({_PCT})\) et converge vers "
            rf"({_PCT}) à l{_AP}échéance \(zéro-coupon ({_PCT})\)\.$"
        ),
        lambda m: (
            f"At Sₜ = {m.group(1)} ({REPLICATION_FR_TO_EN.translate(m.group(2))}), "
            f"the note is worth {m.group(3)} at t = {_tr_years(m.group(4))} "
            f"(zero-coupon {m.group(5)}, funding −{m.group(6)}) and converges to "
            f"{m.group(7)} at maturity (zero-coupon {m.group(8)})."
        ),
    ),
    (
        re.compile(
            rf"^À l{_AP}émission \(Sₜ = ({_PCT})\), la valeur estimée atteint ({_PCT}) "
            rf"\(options ({_PCT}), financement −({_PCT})\), laissant une marge "
            rf"émetteur de ({_PCT})\.$"
        ),
        (
            r"At inception (Sₜ = \1), estimated value reaches \2 "
            r"(options \3, funding −\4), leaving an issuer margin of \5."
        ),
    ),
    (
        re.compile(
            rf"^À t = ({_NUM} {_YEAR_U}) et Sₜ = ({_PCT}) \((.+)\), la valeur estimée "
            rf"ressort à ({_PCT}) \(financement restant −({_PCT})\) avant de tendre "
            rf"vers ({_PCT}) à l{_AP}échéance\.$"
        ),
        lambda m: (
            f"At t = {_tr_years(m.group(1))} and Sₜ = {m.group(2)} "
            f"({REPLICATION_FR_TO_EN.translate(m.group(3))}), estimated value stands "
            f"at {m.group(4)} (remaining funding −{m.group(5)}) before converging to "
            f"{m.group(6)} at maturity."
        ),
    ),
    (
        re.compile(
            rf"^À l{_AP}émission \(Sₜ = ({_PCT})\), le bilan s{_AP}équilibre à ({_PCT}) "
            rf"\(\+({_PCT}) au-delà du pair\) pour couvrir le zéro-coupon \(({_PCT})\) "
            rf"et la marge \(({_PCT})\)\.$"
        ),
        (
            r"At inception (Sₜ = \1), the balance totals \2 (+\3 above par) "
            r"to fund the zero-coupon (\4) and issuer margin (\5)."
        ),
    ),
    (
        re.compile(
            rf"^À t = ({_NUM} {_YEAR_U}) et Sₜ = ({_PCT}) \((.+)\), le bilan instantané "
            rf"s{_AP}équilibre à ({_PCT}) autour d{_AP}une valeur estimée de ({_PCT}) "
            rf"face à un zéro-coupon de ({_PCT})\.$"
        ),
        lambda m: (
            f"At t = {_tr_years(m.group(1))} and Sₜ = {m.group(2)} "
            f"({REPLICATION_FR_TO_EN.translate(m.group(3))}), the live balance totals "
            f"{m.group(4)} around an estimated value of {m.group(5)} against a "
            f"zero-coupon of {m.group(6)}."
        ),
    ),
    (
        re.compile(
            rf"^Budget total ({_PCT}) \(\+({_PCT}) financés\)$"
        ),
        r"Total budget \1 (+\2 funded)",
    ),
    (
        re.compile(rf"^Budget total ({_PCT}) à l{_AP}émission$"),
        r"Total budget \1 at issuance",
    ),
    (
        re.compile(
            rf"^(Put down-and-in vendu|Put KI à maturité vendu|"
            rf"Put vanille activé \(ATM vendu\)|Valeur de marché de la note|"
            rf"Rappel anticipé \(capital\)|Call ATM acheté|"
            rf"Call au plafond vendu|Financement émetteur|Marge émetteur|"
            rf"Déficit émetteur|Coût de financement|Coupons){_SP}:$"
        ),
        lambda m: f"{_EXACT.get(m.group(1), m.group(1))}:",
    ),
    (
        re.compile(rf"^(Plancher|Nominal) ({_PCT})$"),
        lambda m: f"{'Floor' if m.group(1) == 'Plancher' else 'Par'} {m.group(2)}",
    ),
    (
        re.compile(rf"^Coupons \+({_PCT})$"),
        r"Coupons +\1",
    ),
    (
        re.compile(rf"^KI et cpn ({_PCT})$"),
        r"KI & cpn \1",
    ),
    (
        re.compile(rf"^Cpn ({_PCT})$"),
        r"Cpn \1",
    ),
    (
        re.compile(rf"^Rappel ({_PCT})$"),
        r"Call \1",
    ),
    (
        re.compile(rf"^Total ({_PCT})$"),
        r"Total \1",
    ),
    (
        re.compile(
            rf"^À t = 0, la note vaut ({_PCT}) \(marge ({_PCT})\){_SP}:{_SP1}"
            rf"zéro-coupon ({_PCT}) \+ rappel anticipé ({_PCT}) ({_PCT}) de put KI vendu "
            rf"\+ coupons ({_PCT}) − financement ({_PCT})\.$"
        ),
        (
            r"At t = 0, the note is worth \1 (margin \2): "
            r"zero-coupon \3 + early call \4 \5 short KI put + coupons \6 − funding \7."
        ),
    ),
    (
        re.compile(
            rf"^À t = 0, la note vaut ({_PCT}) \(marge ({_PCT})\){_SP}:{_SP1}"
            rf"zéro-coupon ({_PCT}) ({_PCT}) de put KI vendu "
            rf"\+ coupons ({_PCT}) − financement ({_PCT})\.$"
        ),
        (
            r"At t = 0, the note is worth \1 (margin \2): "
            r"zero-coupon \3 \4 short KI put + coupons \5 − funding \6."
        ),
    ),
    (
        re.compile(
            rf"^À t = 0, la note vaut ({_PCT}) \(marge ({_PCT})\){_SP}:{_SP1}"
            rf"zéro-coupon ({_PCT}) \+ call acheté ({_PCT}) ({_PCT}) de call plafond vendu "
            rf"− financement ({_PCT})\.$"
        ),
        (
            r"At t = 0, the note is worth \1 (margin \2): "
            r"zero-coupon \3 + long call \4 \5 short cap call − funding \6."
        ),
    ),
    (
        re.compile(
            rf"^À t = 0, la note vaut ({_PCT}) \(marge ({_PCT})\){_SP}:{_SP1}"
            rf"zéro-coupon ({_PCT}) \+ call acheté ({_PCT}) − financement ({_PCT})\.$"
        ),
        r"At t = 0, the note is worth \1 (margin \2): zero-coupon \3 + long call \4 − funding \5.",
    ),
    (
        re.compile(
            rf"^Le (put down-and-in|put KI à maturité) vendu vaut ({_PCT}) \(il finance les coupons\), "
            rf"tandis que le rappel anticipé ajoute ({_PCT}) en remboursant le capital plus tôt\.$"
        ),
        lambda m: (
            f"The short {'maturity-barrier KI' if 'maturité' in m.group(1) else 'down-and-in'} "
            f"put is worth {m.group(2)} (funding coupons), "
            f"while early autocall adds {m.group(3)} by returning principal sooner."
        ),
    ),
    (
        re.compile(
            rf"^Le (put down-and-in|put KI à maturité) vendu vaut ({_PCT}) du nominal{_SP}:{_SP1}"
            rf"c{_AP}est la prime cédée par l{_AP}investisseur pour financer le coupon fixe\.$"
        ),
        lambda m: (
            f"The short {'maturity-barrier KI' if 'maturité' in m.group(1) else 'down-and-in'} "
            f"put is worth {m.group(2)} of notional: "
            "that is the premium the investor gives up to fund the fixed coupon."
        ),
    ),
    (
        re.compile(
            rf"^Le call acheté vaut ({_PCT}) et le call au plafond vendu réduit ce coût de ({_PCT}) "
            rf"\(option nette ({_PCT})\)\.$"
        ),
        (
            r"The long call costs \1 and selling the cap call offsets \2 "
            r"(net option \3)."
        ),
    ),
    (
        re.compile(
            rf"^Le call acheté vaut ({_PCT}) du nominal{_SP}:{_SP1}"
            rf"il délivre la participation illimitée à la hausse\.$"
        ),
        r"The long call is worth \1 of notional: it delivers uncapped upside participation.",
    ),
    (
        re.compile(
            rf"^Au-delà des ({_PCT}) payés, les sources complémentaires ajoutent ({_PCT}) "
            rf"pour financer le zéro-coupon \(({_PCT})\), le call acheté \(({_PCT})\) "
            rf"et la marge \(({_PCT})\)\.$"
        ),
        (
            r"Beyond the \1 paid, additional funding sources add \2 to pay for the "
            r"zero-coupon (\3), the long call (\4), and the margin (\5)."
        ),
    ),
    (
        re.compile(
            rf"^Au-delà des ({_PCT}) payés, la vente du put et le financement apportent ({_PCT}) "
            rf"de ressources pour financer l{_AP}obligation, les coupons \(({_PCT})\) "
            rf"et la marge \(({_PCT})\)\.$"
        ),
        (
            r"Beyond the \1 paid, selling the put and issuer funding add \2 of resources "
            r"to pay for the bond, coupons (\3), and margin (\4)."
        ),
    ),
    (
        re.compile(
            rf"^S = ({_PCT}), τ = ({_NUM}) an, juste sous la barrière KI de ({_PCT}){_SP}:{_SP1}"
            rf"la note vaut ({_PCT}) du nominal, contre ({_PCT}) à S = ({_PCT}), juste au-dessus\. "
            rf"C{_AP}est la (?:falaise|discontinuité KI)\.$"
        ),
        (r"S = \1, τ = \2 yr, just below the \3 KI barrier: the note is worth \4 of notional, "
        r"vs. \5 at S = \6 just above. That is the KI discontinuity."),
    ),
    (
        re.compile(
            rf"^S = ({_PCT}), τ = ({_NUM}) an{_SP}:{_SP1}la note vaut ({_PCT}) du nominal"
            rf"(?:, le plancher de la protection à ({_PCT}), même après une baisse de ({_PCT}) du spot)?\.$"
        ),
        lambda m: (
            f"S = {m.group(1)}, τ = {m.group(2)} yr: the note is worth {m.group(3)} of notional"
            + (
                f", the protection floor at {m.group(4)}, even after a {m.group(5)} spot drop."
                if m.group(4)
                else "."
            )
        ),
    ),
    (
        re.compile(
            rf"^Au term sheet actuel \(([^=]+) = ({_PCT}), ([^=]+) = ({_PCT})\), "
            rf"(?:le |la )?(.+?) vaut ({_PCT}) "
            rf"— de ({_PCT}) à ({_PCT}) jusqu{_AP}à ({_PCT}) à ({_PCT})\.$"
        ),
        r"At the current term sheet (\1 = \2, \3 = \4), \5 is \6 — ranging from \7 at \8 up to \9 at \10.",
    ),
    (
        re.compile(
            rf"^Le maximum de la grille atteint ({_PCT}) pour ([^=]+) = ({_PCT}) et ([^=]+) = ({_PCT})\.$"
        ),
        r"The grid maximum reaches \1 at \2 = \3 and \4 = \5.",
    ),
    (
        re.compile(
            rf"^K = ({_PCT}), T = ({_NUM} {_YEAR_U}){_SP}:{_SP1}vol implicite ({_PCT}), "
            rf"contre ({_PCT}) (?:à la monnaie|ATM), c{_AP}est le skew\.$"
        ),
        lambda m: (
            f"K = {m.group(1)}, T = {_tr_years(m.group(2))}: implied vol {m.group(3)}, "
            f"vs. {m.group(4)} ATM—that is the skew."
        ),
    ),
    # --- Pricer examples ---
    (
        re.compile(
            rf"^À ({_NUM}) trajectoires, le prix ([^ ]+) vaut ({_PCT}) ± ({_NUM}) pt\. "
            rf"À ({_NUM}), l{_AP}intervalle tombe à ± ({_NUM}) pt\.$"
        ),
        r"At \1 paths, the \2 price is \3 ± \4 pt. At \5 paths, the interval narrows to ± \6 pt.",
    ),
    (
        re.compile(
            rf"^À ({_NUM}) trajectoires, le plus cher, ([^,]+), vaut ({_PCT}) ± ({_NUM}) pt, "
            rf"le moins cher, ([^,]+), ({_PCT}) ± ({_NUM}) pt{_SP}:{_SP1}"
            rf"leurs intervalles (ne se chevauchent plus|se chevauchent encore), "
            rf"l{_AP}écart de ({_NUM}) pt entre les modèles (n{_AP}est plus du bruit|reste dans le bruit)\.$"
        ),
        lambda m: (
            f"At {m.group(1)} paths, the highest ({m.group(2)}) is {m.group(3)} ± {m.group(4)} pt "
            f"and the lowest ({m.group(5)}) is {m.group(6)} ± {m.group(7)} pt: "
            + (
                f"their intervals no longer overlap—the {m.group(9)} pt spread between models is no longer noise."
                if m.group(8) == "ne se chevauchent plus"
                else f"their intervals still overlap—the {m.group(9)} pt spread between models remains within noise."
            )
        ),
    ),
    (
        re.compile(
            rf"^Face à ([^,]+), le plus grand écart est sous ([^ :]+){_SP}:{_SP1}({_PCT}) du nominal "
            rf"\(± ({_NUM}) pt d{_AP}IC à 95{_SP}%\), dont ({_PCT}) sur les options et ({_PCT}) sur les coupons\.$"
        ),
        (r"Against \1, the largest gap is under \2: \3 of notional (± \4 pt 95% CI), "
        r"comprising \5 from options and \6 from coupons."),
    ),
    (
        re.compile(
            rf"^Le point ([^ ]+) de {_QUOT_L}(.+?){_QUOT_R} est à ({_NUM}){_SP}:{_SP1}"
            rf"à nombre de trajectoires égal, l{_AP}erreur type passe de ({_NUM}) à ({_NUM}) pt\. "
            rf"Une de ses trajectoires vaut ({_NUM}) trajectoires standard\.$"
        ),
        (r'The \1 point for "\2" is at \3: for the same number of paths, the std error drops from '
        r"\4 to \5 pt. One of its paths is worth \6 standard paths."),
    ),
    (
        re.compile(
            rf"^{_QUOT_L}(.+?){_QUOT_R} réduit le plus l{_AP}erreur type ici"
            rf"(?:, variance divisée par ({_NUM}))?\.(.*)$"
        ),
        lambda m: (
            f'"{m.group(1)}" reduces the std error most here'
            + (f" (variance divided by {m.group(2)})" if m.group(2) else "")
            + "."
            + m.group(3)
        ),
    ),
    # --- Measure readings & examples ---
    (
        re.compile(
            rf"^((?:Delta|Gamma|Vega|Rho|Thêta)) sous deux erreurs types{_SP}:{_SP1}"
            r"on ne peut pas conclure sur son signe\.$"
        ),
        lambda m: (
            f"{'Theta' if m.group(1) == 'Thêta' else m.group(1)} is below two std errors: "
            "its sign cannot be concluded."
        ),
    ),
    (
        re.compile(
            rf"^Si le spot monte de 1{_SP}%, (le desk|l{_AP}investisseur) (gagne|perd) ({_PCT}) du nominal\.$"
        ),
        lambda m: (
            f"If spot rises 1%, {_tr_actor(m.group(1))} "
            f"{'gains' if m.group(2) == 'gagne' else 'loses'} {m.group(3)} of notional."
        ),
    ),
    (
        re.compile(
            rf"^Si le spot bouge de 1{_SP}%, à la hausse comme à la baisse, (le desk|l{_AP}investisseur) "
            rf"(gagne|perd) ({_PCT}) du nominal en plus de l{_AP}effet du delta\.$"
        ),
        lambda m: (
            f"If spot moves 1% up or down, {_tr_actor(m.group(1))} "
            f"{'gains' if m.group(2) == 'gagne' else 'loses'} {m.group(3)} of notional on top of delta."
        ),
    ),
    (
        re.compile(
            rf"^Si la vol monte de 1 pt, (le desk|l{_AP}investisseur) (gagne|perd) ({_PCT}) du nominal\.$"
        ),
        lambda m: (
            f"If vol rises 1 pt, {_tr_actor(m.group(1))} "
            f"{'gains' if m.group(2) == 'gagne' else 'loses'} {m.group(3)} of notional."
        ),
    ),
    (
        re.compile(
            rf"^Si les taux montent de 1 pt, (le desk|l{_AP}investisseur) (gagne|perd) ({_PCT}) du nominal\.$"
        ),
        lambda m: (
            f"If rates rise 1 pt, {_tr_actor(m.group(1))} "
            f"{'gains' if m.group(2) == 'gagne' else 'loses'} {m.group(3)} of notional."
        ),
    ),
    (
        re.compile(
            rf"^Chaque jour qui passe, à marché inchangé, (le desk|l{_AP}investisseur) "
            rf"(gagne|perd) ({_PCT}) du nominal\.$"
        ),
        lambda m: (
            f"Each calendar day, all else equal, {_tr_actor(m.group(1))} "
            f"{'gains' if m.group(2) == 'gagne' else 'loses'} {m.group(3)} of notional."
        ),
    ),
    (
        re.compile(
            rf"^Vega total (du desk|de l{_AP}investisseur){_SP}:{_SP1}({_PCT}) du nominal par point de vol\. "
            rf"Au marché actuel, (?:le desk|l{_AP}investisseur) est (long|court) vega sur cette note\.(.*)$"
        ),
        lambda m: (
            f"Total {'desk' if m.group(1) == 'du desk' else 'investor'} vega: {m.group(2)} "
            "of notional per vol point. At current market levels, "
            f"{'the desk' if m.group(1) == 'du desk' else 'the investor'} is "
            f"{'long' if m.group(3) == 'long' else 'short'} vega on this note.{m.group(4)}"
        ),
    ),
    (
        re.compile(
            rf"^Vega total (du desk|de l{_AP}investisseur) sous deux erreurs types{_SP}:{_SP1}"
            rf"le calcul ne dit pas si (?:le desk|l{_AP}investisseur) est long ou court vega\.(.*)$"
        ),
        lambda m: (
            f"Total {'desk' if m.group(1) == 'du desk' else 'investor'} vega is below "
            "two std errors: the estimate cannot determine whether "
            f"{'the desk' if m.group(1) == 'du desk' else 'the investor'} is long or short vega.{m.group(2)}"
        ),
    ),
    (
        re.compile(
            rf"^La cellule K = ({_PCT}), T = ({_NUM} {_YEAR_U}) vaut ({_PCT}) du nominal par point de vol{_SP}:{_SP1}"
            rf"si la vol de cette option monte d{_AP}un point, (le desk|l{_AP}investisseur) "
            rf"(gagne|perd) ({_PCT}) du nominal\.$"
        ),
        lambda m: (
            f"Cell K = {m.group(1)}, T = {_tr_years(m.group(2))} is {m.group(3)} of notional per vol point: "
            f"if this option's vol rises 1 pt, {_tr_actor(m.group(4))} "
            f"{'gains' if m.group(5) == 'gagne' else 'loses'} {m.group(6)} of notional."
        ),
    ),
    (
        re.compile(
            rf"^L{_AP}intervalle ({_NUM}–{_NUM}) an vaut ({_PCT}) du nominal par point de vol{_SP}:{_SP1}"
            rf"si la vol forward de cet intervalle monte d{_AP}un point, (le desk|l{_AP}investisseur) "
            rf"(gagne|perd) ({_PCT}) du nominal\.$"
        ),
        lambda m: (
            f"The {m.group(1)} yr interval is {m.group(2)} of notional per vol point: "
            f"if forward vol on this interval rises 1 pt, {_tr_actor(m.group(3))} "
            f"{'gains' if m.group(4) == 'gagne' else 'loses'} {m.group(5)} of notional."
        ),
    ),
    (
        re.compile(
            rf"^À S = ({_PCT}) du spot initial, le delta atteint ({_PCT})/pt, "
            rf"le gamma ({_PCT})/pt² et le vega ({_PCT})/pt pour (le desk|l{_AP}investisseur)\.$"
        ),
        lambda m: (
            f"At S = {m.group(1)} of initial spot, delta reaches {m.group(2)}/pt, "
            f"gamma {m.group(3)}/pt², and vega {m.group(4)}/pt for {_tr_actor(m.group(5))}."
        ),
    ),
    (
        re.compile(
            rf"^Au strike ({_PCT}), le vega passe de ({_NUM}) à ({_PCT}) du nominal par point de vol, "
            r"le plus fort déplacement de tous les strikes\.$"
        ),
        r"At strike \1, vega shifts from \2 to \3 of notional per vol point—the largest shift across all strikes.",
    ),
    (
        re.compile(
            rf"^À (\d+) buckets, l{_AP}AAD calcule tous les vegas en ({_NUM}) ms, "
            rf"contre ({_NUM}) ms pour les différences finies, soit ({_NUM}) fois (moins|plus) de temps\.$"
        ),
        lambda m: (
            f"At {m.group(1)} buckets, AAD computes all vegas in {m.group(2)} ms vs. {m.group(3)} ms "
            f"for finite differences—{m.group(4)}× {'faster' if m.group(5) == 'moins' else 'slower'}."
        ),
    ),
    (
        re.compile(
            rf"^Lissé à ε = ({_NUM}), le delta s{_AP}écarte de ({_NUM}) × 10⁻⁴ du delta analytique, "
            rf"pour des barres de ± ({_NUM}) × 10⁻⁴{_SP}:{_SP1}"
            r"(un biais net, plus large que le bruit|un biais caché dans le bruit)\.$"
        ),
        lambda m: (
            f"Smoothed at ε = {m.group(1)}, delta deviates by {m.group(2)} × 10⁻⁴ from the analytic delta, "
            f"with ± {m.group(3)} × 10⁻⁴ bars: "
            + (
                "a clear bias exceeding noise."
                if m.group(4).startswith("un biais net")
                else "bias hidden within Monte-Carlo noise."
            )
        ),
    ),
    # --- Hedge examples & readings ---
    (
        re.compile(
            rf"^(La cellule K = {_PCT}, T = {_NUM} {_YEAR_U}|L{_AP}intervalle de {_NUM} à {_NUM} {_YEAR_U}) "
            rf"garde son vega de ({_NUM}){_SP}:{_SP1}la couverture n{_AP}y touche pas\.$"
        ),
        r"\1 keeps its vega of \2: the hedge leaves it untouched.",
    ),
    (
        re.compile(
            rf"^(La cellule K = {_PCT}, T = {_NUM} {_YEAR_U}|L{_AP}intervalle de {_NUM} à {_NUM} {_YEAR_U}) "
            rf"passe de ({_NUM}) à ({_NUM}){_SP}:{_SP1}(.+)$"
        ),
        r"\1 moves from \2 to \3: \4",
    ),
    (
        re.compile(
            rf"^Au poids ({_NUM}), l{_AP}optimiseur garde (\d+) options? pour un coût de ({_PCT}) du nominal, "
            rf"et laisse ({_PCT}) de la norme des buckets en résidu\.$"
        ),
        (r"At weight \1, the optimizer keeps \2 option(s) for a cost of \3 of notional, "
        r"leaving \4 of the bucket norm as residual."),
    ),
    (
        re.compile(
            rf"^À l{_AP}itération (\d+), la réduction du résidu dépasse ({_PCT}) et atteint ({_PCT}), (.+?)\. "
            rf"Le book final retire ({_PCT}) du vega\.$"
        ),
        (r"At iteration \1, residual reduction exceeds \2 and reaches \3, \4. "
        r"The final book removes \5 of the vega."),
    ),
    (
        re.compile(
            rf"^La réduction ne dépasse jamais ({_PCT}){_SP}:{_SP1}elle culmine à ({_PCT}) "
            rf"à l{_AP}itération (\d+), et le book final retire ({_PCT}) du vega\.$"
        ),
        r"Reduction never exceeds \1: it peaks at \2 at iteration \3, and the final book removes \4 of the vega.",
    ),
    (
        re.compile(
            rf"^Avec (\d+) puts sur la barrière, l{_AP}erreur moyenne vaut ({_PCT}) du spot "
            rf"et l{_AP}erreur de prix ({_PCT}), contre ({_PCT}) d{_AP}erreur moyenne avec (\d+) put\.$"
        ),
        (r"With \1 barrier puts, mean error is \2 of spot and price error is \3, "
        r"vs. \4 mean error with \5 put."),
    ),
    (
        re.compile(
            rf"^Entre ({_NUM}) et ({_NUM}) {_YEAR_U}, la bande de (\d+) puts manque la barrière de "
            rf"({_PCT}) du spot, pour un saut K [−-] B = ({_NUM}) au coin \(B, T\)\.$"
        ),
        (r"Between \1 and \2 yr, the \3-put strip misses the barrier by \4 of spot, "
        r"compared to the K - B = \5 jump at corner (B, T)."),
    ),
    (
        re.compile(
            rf"^À ({_NUM}) rebalancements par an, l{_AP}écart type vaut ({_PCT}) de la prime sans coût, "
            rf"et ({_PCT}) avec un coût de ({_PCT}) par transaction\.$"
        ),
        (r"At \1 rebalances per year, std dev is \2 of premium without costs, "
        r"and \3 with a \4 cost per trade."),
    ),
    (
        re.compile(r"^Profil valeur et delta sous ([^…]+)…$"),
        r"Value & delta profile under \1…",
    ),
    (
        re.compile(r"^Valeur rebasée en S₀ et delta sous (.+)$"),
        r"Rebased value at S₀ and delta under \1",
    ),
    (
        re.compile(rf"^Carte du book{_SP}:{_SP1}(\d+) options?$"),
        lambda m: f"Book map: {m.group(1)} {'option' if m.group(1) == '1' else 'options'}",
    ),
    (
        re.compile(
            rf"^À S = ({_PCT}) du spot initial, la note varie de ({_PCT}) "
            rf"et la couverture de ({_PCT}) \(delta ({_NUM}) contre ({_PCT})/pt\)\.$"
        ),
        r"At S = \1 of initial spot, the note moves by \2 and the hedge by \3 (delta \4 vs. \5/pt).",
    ),
    (
        re.compile(
            rf"^La plus grosse ligne est (achat|vente) de ({_NUM}) (call|put) "
            rf"K = ({_PCT}), T = ({_NUM} {_YEAR_U})\.$"
        ),
        lambda m: (
            f"Largest leg is {'buy' if m.group(1) == 'achat' else 'sell'} "
            f"{m.group(2)} {m.group(3)} at K = {m.group(4)}, T = {_tr_years(m.group(5))}."
        ),
    ),
    # --- Backtest examples & readings ---
    (
        re.compile(
            rf"^Barre VaR 99{_SP}% du statique tenu{_SP}:{_SP1}({_PCT}) du nominal\. "
            rf"1 trajectoire sur 100 perd plus que cela, contre ({_PCT}) une fois les vanilles "
            rf"débouclées au rappel et ({_PCT}) sans couverture\.$"
        ),
        (r"Static-held 99% VaR bar: \1 of notional. 1 path in 100 loses more than this, "
        r"vs. \2 once vanillas are unwound at autocall and \3 unhedged."),
    ),
    (
        re.compile(
            rf"^Barre VaR 99{_SP}% du statique tenu{_SP}:{_SP1}({_PCT}) du nominal\. "
            rf"1 trajectoire sur 100 perd plus que cela, contre ({_PCT}) sans couverture\. "
            rf"Sans rappel avant l{_AP}échéance, le book débouclé est le même\.$"
        ),
        (r"Static-held 99% VaR bar: \1 of notional. 1 path in 100 loses more than this, "
        r"vs. \2 unhedged. Without early autocall, the unwound book is identical."),
    ),
    (
        re.compile(
            rf"^VaR 99{_SP}% du book couvert \(statique tenu\) ({_PCT}) contre ({_PCT}) sans couverture"
            rf"{_SP}:{_SP1}(.+)$"
        ),
        r"Hedged book (static held) 99% VaR is \1 vs. \2 unhedged: \3",
    ),
    (
        re.compile(
            rf"^Déboucler les vanilles au rappel divise la VaR 99{_SP}% par ({_NUM}), "
            rf"de ({_PCT}) à ({_PCT})\.(.*)$"
        ),
        r"Unwinding vanillas at call divides 99% VaR by \1, from \2 to \3.\4",
    ),
    (
        re.compile(
            rf"^(Rappelées avant l{_AP}échéance|Non rappelées) \(({_PCT}) des trajectoires\){_SP}:{_SP1}"
            rf"écart type ({_PCT}) du nominal pour le book couvert, contre ({_PCT}) sans couverture\.$"
        ),
        lambda m: (
            f"{'Called before maturity' if m.group(1).startswith('Rappelées') else 'Not called'} "
            f"({m.group(2)} of paths): std dev {m.group(3)} of notional for the hedged book, "
            f"vs. {m.group(4)} unhedged."
        ),
    ),
    (
        re.compile(
            rf"^Cellule construite sous ([^,]+), (?:rejouée|backtestée) sous ([^ :]+){_SP}:{_SP1}"
            rf"écart type ({_PCT}) du nominal, contre ({_PCT}) pour (?:la couverture|le hedge) construit(?:e)? sous ([^,]+), "
            r"dans le même (?:monde|marché)\.$"
        ),
        (r"Cell built under \1, backtested under \2: std dev \3 of notional, vs. \4 for the hedge built under \5 "
        r"in the same market."),
    ),
    (
        re.compile(
            rf"^La pire cellule, saut du spot de ({_PCT}) et choc de vol de ({_NUM}) pts{_SP}:{_SP1}"
            rf"le book couvert du desk perd ({_PCT}) du nominal\.$"
        ),
        r"Worst cell (spot jump \1, vol shock \2 pts): the desk's hedged book loses \3 of notional.",
    ),
    (
        re.compile(
            rf"^Même la pire cellule, saut du spot de ({_PCT}) et choc de vol de ({_NUM}) pts, "
            rf"laisse au desk un {_PNL} de ({_PCT}) du nominal{_SP}:{_SP1}"
            r"aucun choc de la grille ne le fait perdre\.$"
        ),
        (r"Even the worst cell (spot jump \1, vol shock \2 pts) leaves the desk with a P&L of \3 of notional: "
        r"no shock on the grid produces a loss."),
    ),
    (
        re.compile(
            rf"^La queue s{_AP}alourdit{_SP}:{_SP1}VaR 99{_SP}% ({_NUM}) pt et CVaR 99{_SP}% ({_NUM}) pt "
            rf"contre le book non couvert\. L{_AP}écart type ne résume pas les pertes extrêmes\.(.*)$"
        ),
        (r"Tail risk increases: 99% VaR \1 pt and 99% CVaR \2 pt vs. the unhedged book. "
        r"Standard deviation does not capture extreme losses.\3"),
    ),
    (
        re.compile(
            rf"^Trajectoire la plus coûteuse \(([^)]+)\){_SP}:{_SP1}niveau final à ({_PCT}) du fixing, "
            rf"{_PNL} couvert de ({_PCT}) du nominal\.$"
        ),
        lambda m: (
            f"Costliest path ({_tr_outcome_lower(m.group(1))}): final level at {m.group(2)} of fixing, "
            f"hedged P&L {m.group(3)} of notional."
        ),
    ),
    (
        re.compile(rf"^{_PNL} moyen du book{_SP}:{_SP1}({_PCT}) du nominal\.$"),
        r"Book mean P&L: \1 of notional.",
    ),
    (
        re.compile(
            rf"^Premier moteur{_SP}:{_SP1}(.+?) \(({_PCT}) du nominal\), pour un {_PNL} moyen final de ({_PCT})\.$"
        ),
        lambda m: (
            "Top driver: "
            + {
                "prime": "premium",
                "coût en demi-fourchette": "half-spread cost",
                "écart modèle contre marché": "model vs. market gap",
                "débouclage au rappel": "unwind at call",
                "jambe sous-jacent": "underlying leg",
            }.get(m.group(1).strip(), m.group(1).strip())
            + f" ({m.group(2)} of notional), yielding a final mean P&L of {m.group(3)}."
        ),
    ),
    (
        re.compile(
            rf"^(Vol parallèle|Pente du skew|Saut du spot) \(([^)]+)\){_SP}:{_SP1}"
            rf"la note donne ({_PCT}), la couverture ({_PCT}), soit un net desk de ({_PCT}) du nominal\.$"
        ),
        lambda m: (
            {
                "Vol parallèle": "Parallel vol",
                "Pente du skew": "Skew slope",
                "Saut du spot": "Spot jump",
            }[m.group(1)]
            + f" ({m.group(2)}): note contributes {m.group(3)}, hedge {m.group(4)}, "
            f"net desk impact {m.group(5)} of notional."
        ),
    ),
    # --- Journey texts (dynamic) ---
    (
        re.compile(rf"^Une date d{_AP}observation au-dessus de ({_PCT}) du fixing\.$"),
        r"An observation date above \1 of fixing.",
    ),
    (
        re.compile(rf"^Une date rappelable au-dessus de ({_PCT}) du fixing\.$"),
        r"A callable observation date above \1 of fixing.",
    ),
    (
        re.compile(
            rf"^Clause de rappel{_SP}:{_SP1}la note s{_AP}arrête dès que le marché a monté\. "
            rf"({_PCT}) des notes s{_AP}arrêtent dès la première date \(({_NUM} {_YEAR_U})\)\.(.*)$"
        ),
        lambda m: (
            f"Autocall clause: the note terminates as soon as the market rallies. "
            f"{m.group(1)} of notes terminate on the first observation date ({_tr_years(m.group(2))}).{m.group(3)}"
        ),
    ),
    (
        re.compile(
            rf"^Clause de rappel{_SP}:{_SP1}active après la période non rappelable\. "
            rf"({_PCT}) des notes s{_AP}arrêtent dès la première date de rappel \(({_NUM} {_YEAR_U})\)\.(.*)$"
        ),
        lambda m: (
            f"Autocall clause: active after the non-call period. "
            f"{m.group(1)} of notes terminate on the first call date ({_tr_years(m.group(2))}).{m.group(3)}"
        ),
    ),
    (
        re.compile(rf"^Jamais au-dessus de ({_PCT}) aux dates, jamais sous ({_PCT})\.$"),
        r"Never above \1 on observation dates, never below \2.",
    ),
    (
        re.compile(
            rf"^Jamais au-dessus de ({_PCT}) ni sous ({_PCT}) aux dates d{_AP}observation\.$"
        ),
        r"Never above \1 or below \2 on observation dates.",
    ),
    (
        re.compile(
            rf"^Jamais rappelée aux dates, et finit au-dessus de ({_PCT}) à l{_AP}échéance\.$"
        ),
        r"Never called on observation dates, and finishes above \1 at maturity.",
    ),
    (
        re.compile(
            rf"^Barrière KI européenne{_SP}:{_SP1}les passages sous ({_PCT}) en cours de vie "
            rf"n{_AP}activent pas de perte tant que le niveau final dépasse ({_PCT})\.(.*)$"
        ),
        r"European KI barrier: dips below \1 during life cause no loss as long as the final level finishes above \2.\3",
    ),
    (
        re.compile(
            rf"^Jamais rappelée aux dates, et finit à ou sous ({_PCT}) à l{_AP}échéance\.$"
        ),
        r"Never called on observation dates, and finishes at or below \1 at maturity.",
    ),
    (
        re.compile(rf"^Finit au-dessus de ({_PCT}) à l{_AP}échéance\.$"),
        r"Finishes above \1 at maturity.",
    ),
    (
        re.compile(
            rf"^Barrière KI européenne{_SP}:{_SP1}seule la clôture finale compte, il faut "
            rf"une baisse de plus de ({_PCT}) à l{_AP}échéance \(({_PCT}) des notes\)\.(.*)$"
        ),
        r"European KI barrier: only the final level counts, requiring a drop of more than \1 at maturity (\2 of notes).\3",
    ),
    (
        re.compile(
            rf"^Finit à ou sous ({_PCT}) à l{_AP}échéance, mais les coupons couvrent la perte\.$"
        ),
        r"Finishes at or below \1 at maturity, but coupons cover the loss.",
    ),
    (
        re.compile(
            rf"^Finit à ou sous ({_PCT}) à l{_AP}échéance, sous le seuil couvert par les coupons\.$"
        ),
        r"Finishes at or below \1 at maturity, below the coupon breakeven.",
    ),
    (
        re.compile(rf"^Le nominal à l{_AP}échéance, et un coupon par date au-dessus de ({_PCT})\.$"),
        r"Par at maturity, plus one coupon per observation date above \1.",
    ),
    (
        re.compile(rf"^Passe sous ({_PCT}), puis finit au-dessus du fixing\.$"),
        r"Dips below \1, then finishes above fixing.",
    ),
    (
        re.compile(
            rf"^Passe sous ({_PCT})( à une date d{_AP}observation)?, "
            rf"puis finit au-dessus du seuil de rappel \(({_PCT})\)\.$"
        ),
        lambda m: (
            f"Drops below {m.group(1)}"
            + (" on an observation date" if m.group(2) else "")
            + f", then finishes above the autocall trigger ({m.group(3)})."
        ),
    ),
    (
        re.compile(
            rf"^Le remboursement au seuil de rappel à l{_AP}échéance \(({_PCT})\) "
            r"rend le nominal et neutralise le put activé\.(.*)$"
        ),
        r"Redemption at the maturity autocall trigger (\1) returns par and neutralizes the knocked-in put.\2",
    ),
    (
        re.compile(
            rf"^Passe sous ({_PCT})( à une date d{_AP}observation)? "
            rf"et finit sous le seuil de rappel \(({_PCT})\)\.$"
        ),
        lambda m: (
            f"Drops below {m.group(1)}"
            + (" on an observation date" if m.group(2) else "")
            + f" and finishes below the autocall trigger ({m.group(3)})."
        ),
    ),
    (
        re.compile(
            rf"^Passe sous ({_PCT}) à une date d{_AP}observation, puis finit au-dessus du fixing\.$"
        ),
        r"Dips below \1 on an observation date, then finishes above fixing.",
    ),
    (
        re.compile(rf"^Passe sous ({_PCT}) et finit sous le fixing\.$"),
        r"Dips below \1 and finishes below fixing.",
    ),
    (
        re.compile(
            rf"^Passe sous ({_PCT}) à une date d{_AP}observation et finit sous le fixing\.$"
        ),
        r"Dips below \1 on an observation date and finishes below fixing.",
    ),
    (
        re.compile(rf"^Passe sous ({_PCT}) et finit un peu sous le fixing\.$"),
        r"Dips below \1 and finishes slightly below fixing.",
    ),
    (
        re.compile(
            rf"^Passe sous ({_PCT}) à une date d{_AP}observation et finit un peu sous le fixing\.$"
        ),
        r"Dips below \1 on an observation date and finishes slightly below fixing.",
    ),
    (
        re.compile(rf"^Passe sous ({_PCT}) et finit loin sous le fixing\.$"),
        r"Dips below \1 and finishes far below fixing.",
    ),
    (
        re.compile(
            rf"^Passe sous ({_PCT}) à une date d{_AP}observation et finit loin sous le fixing\.$"
        ),
        r"Dips below \1 on an observation date and finishes far below fixing.",
    ),
    (
        re.compile(
            rf"^Le niveau final \(({_PCT}) en moyenne\) et les coupons{_SP}:{_SP1}({_PCT}) au total\.$"
        ),
        r"Final level (\1 on average) plus coupons: \2 in total.",
    ),
    (
        re.compile(rf"^Jamais sous ({_PCT})\.$"),
        r"Never below \1.",
    ),
    (
        re.compile(rf"^Jamais sous ({_PCT}) aux dates d{_AP}observation\.$"),
        r"Never below \1 on observation dates.",
    ),
    (
        re.compile(
            rf"^Barrière observée aux dates de coupon{_SP}:{_SP1}il faut une baisse de "
            rf"plus de ({_PCT}) à une date \(({_PCT}) des notes\)\.(.*)$"
        ),
        r"Barrier observed on coupon dates: requires a drop of more than \1 on an observation date (\2 of notes).\3",
    ),
    (
        re.compile(
            rf"^Il faut une baisse de plus de ({_PCT})\. ({_PCT}) des notes y arrivent\.(.*)$"
        ),
        r"Requires a drop of more than \1. \2 of notes hit it.\3",
    ),
    (
        re.compile(rf"^Le nominal et tous les coupons \(({_PCT})\)\.$"),
        r"Par plus all coupons (\1).",
    ),
    (
        re.compile(rf"^L{_AP}obligation rend ({_PCT}), le call acheté expire sans valeur\.(.*)$"),
        r"The bond repays \1; the long call expires worthless.\2",
    ),
    (
        re.compile(rf"^({_PCT}) du nominal\.$"),
        r"\1 of notional.",
    ),
    (
        re.compile(rf"^Le call acheté paie ({_PCT}) de la hausse\.(.*)$"),
        r"The long call pays \1 of the upside.\2",
    ),
    (
        re.compile(rf"^Le nominal et ({_PCT}) de la hausse\.$"),
        r"Par plus \1 of the upside.",
    ),
    (
        re.compile(rf"^Finit au-dessus du plafond \(({_PCT})\)\.$"),
        r"Finishes above the cap (\1).",
    ),
    (
        re.compile(rf"^Le nominal et ({_PCT}) de la hausse, jusqu{_AP}au plafond\.$"),
        r"Par plus \1 of the upside, up to the cap.",
    ),
    (
        re.compile(rf"^({_PCT}) du nominal et ({_PCT}) de la hausse\.$"),
        r"\1 of notional plus \2 of the upside.",
    ),
    (
        re.compile(
            rf"^({_PCT}) du nominal et ({_PCT}) de la hausse, jusqu{_AP}au plafond\.$"
        ),
        r"\1 of notional plus \2 of the upside, up to the cap.",
    ),
    (
        re.compile(rf"Aucune des ({_NUM}) notes simulées ne finit ainsi\."),
        r"None of the \1 simulated notes ends this way.",
    ),
    # --- TermSheet validation errors (dynamic) ---
    (
        re.compile(
            rf"^La maturité \(({_NUM} {_YEAR_U})\) doit être un multiple de la période d{_AP}observation "
            rf"{_QUOT_L}([^»]+?){_QUOT_R} \((\d+) mois\), sinon la dernière période n{_AP}est pas observée\. "
            rf"Maturités valides les plus proches{_SP}:{_SP1}(.+)\.$"
        ),
        lambda m: (
            f'Maturity ({_tr_years(m.group(1))}) must be a multiple of the "{m.group(2)}" observation period '
            f"({m.group(3)} months); otherwise the last period is not observed. "
            f"Nearest valid maturities: {m.group(4)}."
        ),
    ),
    (
        re.compile(
            rf"^La maturité \(({_NUM} {_YEAR_U})\) est plus courte qu{_AP}une période d{_AP}observation "
            rf"{_QUOT_L}([^»]+?){_QUOT_R} \((\d+) mois\) et ne tombe sur aucune date de la fréquence "
            rf"{_QUOT_L}([^»]+?){_QUOT_R}\. Choisir une maturité de ({_NUM} {_YEAR_U}) ou une fréquence "
            rf"d{_AP}observation dont une date tombe sur la maturité\.$"
        ),
        lambda m: (
            f'Maturity ({_tr_years(m.group(1))}) is shorter than one "{m.group(2)}" observation period '
            f'({m.group(3)} months) and falls on no date of the "{m.group(4)}" frequency. '
            f"Choose a maturity of {_tr_years(m.group(5))} or an observation frequency with a date on maturity."
        ),
    ),
    (
        re.compile(
            rf"^La barrière de coupon \(({_PCT})\) ne doit pas dépasser le seuil de rappel \(({_PCT})\)\.$"
        ),
        r"Coupon barrier (\1) must not exceed autocall trigger (\2).",
    ),
    (
        re.compile(
            rf"^La barrière KI \(({_PCT})\) ne doit pas dépasser la barrière de coupon \(({_PCT})\)\.$"
        ),
        r"KI barrier (\1) must not exceed coupon barrier (\2).",
    ),
    (
        re.compile(
            rf"^Le niveau de protection doit être compris entre 0{_SP}% \(exclu\) et ({_PCT})\.$"
        ),
        r"Protection level must lie between 0% (exclusive) and \1.",
    ),
    (
        re.compile(
            rf"^La maturité doit être comprise entre 0 \(exclu\) et ({_NUM}) ans\.$"
        ),
        r"Maturity must lie between 0 (exclusive) and \1 years.",
    ),
    (
        re.compile(
            rf"^Prix cible ({_NUM}) inatteignable{_SP}:{_SP1}sans coupon, la note vaut déjà ({_NUM})\.$"
        ),
        r"Target price \1 is unreachable: with zero coupon, the note is already worth \2.",
    ),
    (
        re.compile(
            rf"^Prix cible ({_NUM}) inatteignable avec un coupon annuel inférieur à ({_PCT})\.$"
        ),
        r"Target price \1 is unreachable with an annual coupon below \2.",
    ),
    # --- Standalone unit/value patterns ---
    (
        re.compile(rf"^({_NUM}) {_YEAR_U}$"),
        lambda m: _tr_years(m.group(0)),
    ),
    (
        re.compile(rf"\b({_NUM})\s+ans\b"),
        r"\1 yrs",
    ),
    (
        re.compile(rf"\b({_NUM})\s+an\b"),
        r"\1 yr",
    ),
    (
        re.compile(r"\b(\d+(?:,\d+)?)\s+erreurs types\b"),
        r"\1 std errors",
    ),
    (
        re.compile(rf"\b({_NUM}){_SP}pb\b"),
        r"\1 bp",
    ),
    (
        re.compile(r"(?<=\s)an\(s\)\b"),
        "yr(s)",
    ),
    (
        re.compile(r"(?<=[\d}])\s+an(?=<|$|\s|[.,;:)])"),
        " yr",
    ),
    (
        re.compile(r"\bn\. d\. erreurs types\b"),
        "N/A std errors",
    ),
    (
        re.compile(r"^(\d+) mod\.$"),
        r"\1 mod.",
    ),
    (
        re.compile(rf"^(\d+) opt\. · ({_NUM}) S$"),
        r"\1 opt. · \2 S",
    ),
    (
        re.compile(rf"^(KI|Rappel|Coupon|Prot\.|Part\.|Cap) ({_PCT})$"),
        lambda m: (
            f"{ {'KI': 'KI', 'Rappel': 'Call', 'Coupon': 'Coupon', 'Prot.': 'Prot.', 'Part.': 'Part.', 'Cap': 'Cap'}[m.group(1)] } "
            f"{m.group(2)}"
        ),
    ),
    (
        re.compile(r"^Prêt à calculer les sensibilités sous ([^.]+)$"),
        r"Ready to compute sensitivities under \1",
    ),
    (
        re.compile(r"^Lecture sous ([^.]+)$"),
        r"Reading under \1",
    ),
    (
        re.compile(
            r"^Les (\d+) modèles actifs sont calibrés sur les mêmes cotations "
            r"d’options vanilles\. Ils s’accordent sur les lois marginales mais "
            r"diffèrent sur la trajectoire et la volatilité future\.$"
        ),
        (
            r"All \1 active models are calibrated to the same vanilla quotes. "
            r"They agree on marginal distributions but differ on path dynamics "
            r"and future volatility."
        ),
    ),
    (
        re.compile(
            r"^Sous ([^,]+), le jacobien de calibration projette la sensibilité "
            r"aux paramètres internes sur chaque cotation K × T\. Le rang maximal "
            r"reste borné par le nombre de paramètres du modèle\.$"
        ),
        (
            r"Under \1, the calibration Jacobian projects sensitivity to internal "
            r"parameters onto each K × T quote. Maximum rank stays bounded by "
            r"the model's parameter count."
        ),
    ),
    (
        re.compile(
            r"^([^,]+), calibré sur l’ensemble de ces cotations, capte la forme "
            r"du skew et de la structure par terme afin de refléter le prix réel "
            r"des vanilles de couverture\.$"
        ),
        (
            r"\1, calibrated across all quotes, captures skew and term structure "
            r"to reflect the real market price of hedging vanillas."
        ),
    ),
    (
        re.compile(
            r"^Les strikes bas portent plus de vol, surtout aux courtes échéances "
            r"\(le skew\)\. ([^,]+), calibré sur toute la surface, en reproduit la forme\.$"
        ),
        (
            r"Low strikes carry higher volatility, especially at short maturities "
            r"(the skew). \1, calibrated to the whole surface, reproduces its shape."
        ),
    ),
    (
        re.compile(r"(?<=· )(\d+(?:[.,]\d+)?)a\b"),
        r"\1y",
    ),
    (
        re.compile(r"(?<=% )(\d+(?:[.,]\d+)?)a\b"),
        r"\1y",
    ),
    (
        re.compile(r"(?<=\s)ans(?=<|$|\s|[.,;:)])"),
        "yrs",
    ),
    (
        re.compile(r"(?<=%)[\s\u00a0\u202f]+par an(?=<|$|\s|[.,;:)])"),
        " p.a.",
    ),
    (
        re.compile(r"\bpar an(?=<|$|\s|[.,;:)])"),
        "per year",
    ),
)


# ---------------------------------------------------------------------------
# 3. Longest-first phrase replacements (for composite text, tooltips, prose)
# ---------------------------------------------------------------------------
_PHRASES: tuple[tuple[str, str], ...] = (
    # --- Finance-native French CHART_HELP aliases ---
    ('**Montre** : la valeur 3D V(S, τ) de la note selon le spot et le temps restant, ou le compromis de structuration 3D entre deux clauses du term sheet (via les paramètres d’affichage).\n\n**Lire** : à gauche la surface 3D à tourner à la souris, à droite la même grille en courbes de niveau. Le losange ou la ligne marque le niveau critique du term sheet actuel.\n\n**À retenir** : près de l’échéance, la valeur chute d’un coup sous la barrière KI, et protéger davantage le capital réduit directement le coupon finançable.', '**Shows**: the 3D note value V(S, τ) by spot and time remaining, or the 3D structuring trade-off between two term-sheet clauses (via display settings).\n\n**How to read**: drag to rotate the 3D surface on the left, read exact values on the contour map on the right. The marker highlights the current term-sheet threshold.\n\n**Key takeaway**: near maturity, value drops steeply below the KI barrier, and extra capital protection directly lowers the fundable coupon.'),
    ('**Montre** : la décomposition de la note en trois composantes (obligation + options et coupons = note), la cascade émetteur désagrégée, la balance financement ou la trajectoire temporelle, ainsi que la comparaison multi-scénarios pilotée par le spot courant Sₜ.\n\n**Lire** : de gauche à droite, les courbes s’additionnent sur la même échelle et convergent vers le payoff pointillé à l’échéance (bleu ajoute de la valeur, rouge en retire). ▶ Lecture et le curseur animent la vie de la note, et le mode Comparer superpose les scénarios et leurs écarts.\n\n**À retenir** : le scénario d’état (barrière intacte ou touchée, mémoire, plafond) et le temps restant transforment chaque composante, distinguant la marge initiale à t = 0 de l’écart au pair en cours de vie.', "**Shows**: the note's three-block anatomy (bond + options and coupons = note), the disaggregated issuer cascade, the funding balance, or the time trajectory, as well as multi-scenario comparison driven by current spot Sₜ.\n\n**How to read**: from left to right, curves add up on the same scale and converge to the dotted maturity payoff (blue adds value, red removes it). ▶ Play and the slider replay the note's life, and Compare mode overlays scenarios and their spreads.\n\n**Key takeaway**: the state scenario (intact or breached barrier, memory, cap) and remaining time reshape each block, separating inception margin at t = 0 from mid-life gap to par."),
    ('**Montre** : l’écart de valorisation ΔV(S, τ) entre deux modèles (ou la dispersion max − min de tous les modèles actifs) selon le spot et le temps restant τ.\n\n**Lire** : surface 3D à gauche et carte de courbes de niveau à droite (rouge quand le modèle B cote au-dessus de A, bleu en dessous). Le point noir marque aujourd’hui (S₀, T).\n\n**À retenir** : un faible écart à t = 0 peut masquer un fort risque de modèle près des barrières ou à courte maturité restante.', '**Shows**: the valuation gap ΔV(S, τ) between two models (or max − min dispersion across all active models) over spot and remaining maturity τ.\n\n**How to read**: 3D surface on the left and synced contour map on the right (red when model B prices above A, blue below). The dark dot marks today (S₀, T).\n\n**Key takeaway**: a modest spread at t = 0 can hide large model risk near barriers or at short remaining maturities.'),
    ('**Montre** : l’écart de prix de chaque modèle face au modèle de référence, décomposé entre la composante Options et la composante Coupons (en % du nominal).\n\n**Lire** : les barres empilées montrent la contribution des options (rouge) et des coupons (bleu). Le losange noir donne l’écart net et son intervalle de confiance à 95 %.\n\n**À retenir** : le zéro-coupon est identique sous tous les modèles. Le risque de modèle vient donc uniquement des options et des coupons.', "**Shows**: each model's price gap relative to the baseline model, split into Options and Coupons blocks (% of notional).\n\n**How to read**: stacked bars show option (red) and coupon (blue) contributions; the black diamond shows the net gap with its 95% CI.\n\n**Key takeaway**: the zero-coupon bond is identical across models, so model risk comes entirely from options and coupons."),
    ('**Montre** : la comparaison synchronisée dans le temps de plusieurs scénarios d’état sur le même Greek et la même échelle (surfaces 3D, cartes 2D, surface d’écart B − A ou coupes 2D superposées).\n\n**Lire** : tous les scénarios partagent la même grille et les mêmes tirages Monte-Carlo (CRN). En vue Écart, le rouge indique B supérieur à A et le bleu B inférieur à A.\n\n**À retenir** : l’écart isole l’effet pur d’un franchissement de barrière, d’une accumulation de coupons en mémoire ou d’un plafond sur la sensibilité.', '**Shows**: time-synchronized comparison of multiple mid-life state scenarios on the same Greek and shared scale (3D surfaces, 2D contours, B − A difference surface, or superposed 2D spot slices).\n\n**How to read**: all scenarios share the same grid and common random numbers (CRN). In Difference view, red marks B > A and blue marks B < A.\n\n**Key takeaway**: the difference isolates the pure impact of a barrier breach, accumulated memory coupons, or a cap on note sensitivities.'),
    ('**Montre** : la sensibilité de la note à chaque cotation de volatilité (surface 3D ou carte K × T, barres de vol forward sous GBM), ou le déplacement du vega par strike après un choc du term sheet dans les paramètres.\n\n**Lire** : bleu pour un vega négatif, rouge pour un vega positif. En vue Choc sur le term sheet, les barres grises (avant) et violettes (après) partagent la même échelle.\n\n**À retenir** : le hedge devra placer des vanilles là où la surface est marquée, souvent près de la barrière KI.', "**Shows**: the note's sensitivity to each volatility quote (3D surface or K × T map, forward-vol bars under GBM), or the strike vega shift after a term-sheet shock via display settings.\n\n**How to read**: blue for negative vega, red for positive vega. In Term-sheet shock view, gray bars (before) and violet bars (after) share the same scale.\n\n**Key takeaway**: the hedge should place vanillas where the relief is steepest, often near the KI barrier."),
    ('**Montre** : la volatilité implicite du marché synthétique selon le strike et l’échéance.\n\n**Lire** : surface 3D à gauche, courbes de niveau à droite.\n\n**À retenir** : les strikes bas portent plus de vol (le skew), surtout aux courtes échéances. GBM n’en voit qu’un plan plat.', '**Shows**: implied volatility of the synthetic market across strike and maturity.\n\n**How to read**: 3D surface on the left, contour map on the right.\n\n**Key takeaway**: low strikes carry higher vol (skew), especially at short maturities. GBM sees only a flat plane.'),
    ('**Montre** : la construction pas à pas du hedge, position après position : la surface 3D (ou le profil par maturité sous GBM) avant et après chaque option ajoutée, accompagnée de la courbe d’évolution du résiduel total.\n\n**Lire** : le bouton Lecture et le curseur animent l’ajout de chaque position (0 = note seule, 1, 2…). Le marqueur sarcelle situe la position ajoutée à l’étape courante et la courbe suit le résiduel qui baisse à mesure que la surface s’aplatit.\n\n**À retenir** : chaque option agit sur son strike et sa maturité. Les premières positions retirent l’essentiel du vega, tandis qu’une option prise dans le mauvais sens fait remonter le résiduel.', '**Shows**: step-by-step hedge construction, one position at a time—3D surface (or maturity profile under GBM) before and after each added option, paired with the total residual trajectory.\n\n**How to read**: Play and the slider replay every added position (0 = note alone, 1, 2…). The teal marker locates the option added at the current step and the curve tracks the residual dropping as the relief flattens.\n\n**Key takeaway**: each option acts on its own strike and maturity. The first legs remove most of the vega, while trading an option on the wrong side pushes the residual upward.'),
    ('**Montre** : en haut le bilan en % du nominal des 4 Greeks en S₀ (Delta, Gamma, Vega, Theta, signe du desk), et en bas le profil selon le spot commutable entre Gamma, Delta, Vega et Valeur rebasée.\n\n**Lire** : en haut, Note + Hedge = Résiduel net pour des chocs étalons (+5 % S, ±10 % S, +5 pts σ, 1 mois). En bas, la zone ombrée mesure l’écart résiduel et les losanges noirs situent les strikes du book.\n\n**À retenir** : neutraliser Delta et Vega en S₀ ne supprime ni le risque de convexité (Gamma) près des barrières ni le portage temporel mensuel (Theta).', '**Shows**: on top, the 4-Greek balance at S₀ in % of notional (Delta, Gamma, Vega, Theta, desk sign); below, the spot profile switchable across Gamma, Delta, Vega, and Rebased value.\n\n**How to read**: on top, Note + Hedge = Net residual under standardized shocks (+5% S, ±10% S, +5 pts σ, 1 month). Below, the shaded gap measures residual risk and black diamonds mark book strikes.\n\n**Key takeaway**: neutralizing Delta and Vega at S₀ removes neither convexity risk (Gamma) near barriers nor monthly time carry (Theta).'),
    ('**Montre** : par défaut l’architecture K × T du book (bulles pondérées en vega) et le profil d’échéance du hedge de 0 à T, ou la frontière coût–résidu de l’optimiseur dans les paramètres d’affichage.\n\n**Lire** : à gauche chaque bulle situe une option (sarcelle achat, orange vente, cercle call, losange put). À droite l’escalier part de 100 % et chute à chaque échéance de vanille face aux observations et au premier rappel.\n\n**À retenir** : hedger une note exige aussi de caler les échéances du book : une vanille expirée avant T cesse de protéger, créant les paliers visibles dans le Backtester.', "**Shows**: by default, the book's K × T architecture (vega-weighted bubbles) and hedge expiry schedule staircase from 0 to T, or the optimizer's cost–residual frontier inside display settings.\n\n**How to read**: on the left, each bubble locates an option (teal = buy, orange = sell, circle = call, diamond = put). On the right, the staircase starts at 100% and drops at each vanilla expiry against observations and first call.\n\n**Key takeaway**: hedging a note also means aligning option expiries: a vanilla expiring before T stops protecting, creating the dissipation steps visible in the Backtest tab."),
    ('**Montre** : l’évolution dans le temps de la résistance du book hedgé face à la note seule sous chocs combinés spot × volatilité (double surface 3D animée et courbe d’évolution du hedge, contours 2D ou chocs isolés).\n\n**Lire** : les deux surfaces partagent une échelle verrouillée (rouge = perte, bleu = gain). ▶ Lecture anime le temps t, les repères pointillés marquent les expirations de vanilles et les paramètres basculent le régime de barrière KI.\n\n**À retenir** : le plateau initial à t = 0 s’affaiblit par paliers dès que les vanilles courtes expirent (Tₘ ≤ t), exposant progressivement le book comme la note seule.', '**Shows**: how hedged-book resilience vs. the bare note evolves over time under joint spot × volatility shocks (time-animated Before / After 3D surfaces and dissipation curve, 2D contours, or isolated shocks).\n\n**How to read**: both surfaces share a locked scale (red = loss, blue = gain). ▶ Play animates elapsed time t, dashed markers pinpoint vanilla expiries, and settings toggle the KI barrier regime.\n\n**Key takeaway**: the initial t = 0 plateau dissipates in steps as short vanillas expire (Tₘ ≤ t), gradually re-exposing the book like the bare note.'),
    ('**Montre** : à gauche la distribution logarithmique du P&L du desk (non couvert, statique tenu et statique débouclé au rappel), à droite la synthèse Écart type, VaR 99 % et CVaR 99 % des trois books.\n\n**Lire** : l’échelle logarithmique met en évidence les pertes rares. Les paramètres d’affichage donnent aussi le nuage P&L selon le spot final et le partage rappelées contre non rappelées.\n\n**À retenir** : ne jugez jamais un hedge sur son seul écart type. Sur une note rappelable, déboucler les vanilles au rappel coupe la queue à 99 %.', '**Shows**: on the left, the log-scale desk P&L distribution (unhedged, static held, and static unwound at call); on the right, std dev, 99% VaR, and 99% CVaR across all three books.\n\n**How to read**: the log scale highlights rare tail losses. Display settings also switch to the P&L vs. final spot scatter or the called vs. non-called breakdown.\n\n**Key takeaway**: never judge a hedge on std dev alone. On a callable note, unwinding vanillas at autocall trims the 99% tail.'),
    ('**Montre** : une trajectoire de marché simulée date par date : en haut le spot face aux barrières, en bas la valeur de la note et le P&L des books non couvert, statique et statique + delta.\n\n**Lire** : le bouton Lecture anime la vie de la note (✓ coupon, ✗ manqué, ◆ KI, ★ rappel) et les pilules au-dessus changent le type de scénario.\n\n**À retenir** : au rappel la note prend fin mais pas les vanilles statiques. Le book rebalancé en delta reste nettement plus proche de zéro.', "**Shows**: one market path replayed date by date—spot vs. barriers on top, note value and unhedged, static, and static + delta desk P&Ls below.\n\n**How to read**: click Play to animate the note's life (✓ coupon, ✗ missed, ◆ KI, ★ call) and use the scenario pills above to switch path types.\n\n**Key takeaway**: at autocall the note terminates while static vanillas survive. The delta-rebalanced book stays much closer to zero."),
    # --- Updated distilled CHART_HELP bodies (appear inside tooltips with optional appended Example) ---
    (
        (
            "**Montre** : la valeur 3D V(S, τ) de la note selon le spot et le temps restant, "
            "ou le compromis de structuration 3D entre deux clauses du term sheet "
            "(via les paramètres d’affichage).\n\n"
            "**Lire** : à gauche le relief 3D à tourner à la souris, à droite la même grille "
            "en courbes de niveau. Le losange ou la ligne marque le niveau critique "
            "du term sheet actuel.\n\n"
            "**À retenir** : près de l’échéance, la valeur chute d’un coup sous la barrière KI, et "
            "protéger davantage le capital réduit directement le coupon finançable."
        ),
        (
            "**Shows**: the 3D note value V(S, τ) by spot and time remaining, "
            "or the 3D structuring trade-off between two term-sheet clauses "
            "(via display settings).\n\n"
            "**How to read**: drag to rotate the 3D surface on the left, read exact "
            "values on the contour map on the right. The marker highlights the current "
            "term-sheet threshold.\n\n"
            "**Key takeaway**: near maturity, value drops steeply below the KI barrier, "
            "and extra capital protection directly lowers the fundable coupon."
        ),
    ),
    (
        (
            "**Montre** : la vie dynamique de la note dans le temps : trajectoires types "
            "animées par défaut, faisceau des N chemins simulés, nuage des "
            "payoffs sur le profil, ou probabilités de chaque issue.\n\n"
            "**Lire** : ▶ Lecture part de la date 0. ★ marque un rappel anticipé et ◆ la "
            "touche de la barrière KI. Les boutons au-dessus changent de vue, et "
            "les paramètres d’affichage règlent N, l’opacité et les repères.\n\n"
            "**À retenir** : l’issue dépend de toute la trajectoire et non du seul niveau final. "
            "La vue Probabilités d’issues synthétise les rappels par date et le "
            "risque de perte en capital."
        ),
        (
            "**Shows**: how the note evolves over time: animated typical paths by "
            "default, a fan of N simulated paths, the payoff scatter over the profile, "
            "or the probability of each outcome.\n\n"
            "**How to read**: ▶ Play starts at t = 0. ★ marks an early call and ◆ a "
            "KI barrier breach. The buttons above switch views, and display settings "
            "adjust N, opacity, and markers.\n\n"
            "**Key takeaway**: the outcome depends on the full path, not just the "
            "terminal spot. The Outcome probabilities view summarizes calls by date "
            "and capital-loss risk."
        ),
    ),
    (
        (
            "**Montre** : l’anatomie de la note en trois briques (obligation + options et "
            "coupons = note), la cascade émetteur désagrégée, la balance "
            "financement ou la trajectoire temporelle, ainsi que la comparaison "
            "multi-scénarios pilotée par le spot courant Sₜ.\n\n"
            "**Lire** : de gauche à droite, les courbes s’additionnent sur la même échelle "
            "et convergent vers le payoff pointillé à l’échéance (bleu ajoute de la "
            "valeur, rouge en retire). ▶ Lecture et le curseur rejouent la vie de "
            "la note, et le mode Comparer superpose les scénarios et leurs écarts.\n\n"
            "**À retenir** : le scénario d’état (barrière intacte ou touchée, mémoire, plafond) "
            "et le temps restant transforment chaque brique, distinguant la marge "
            "initiale à t = 0 de l’écart au pair en cours de vie."
        ),
        (
            "**Shows**: the note's three-block anatomy (bond + options and coupons = note), "
            "the disaggregated issuer cascade, the funding balance, or the time trajectory, "
            "as well as multi-scenario comparison driven by current spot Sₜ.\n\n"
            "**How to read**: from left to right, curves add up on the same scale and "
            "converge to the dotted maturity payoff (blue adds value, red removes it). "
            "▶ Play and the slider replay the note's life, and Compare mode overlays scenarios and their spreads.\n\n"
            "**Key takeaway**: the state scenario (intact or breached barrier, memory, cap) "
            "and remaining time reshape each block, separating inception margin at t = 0 "
            "from mid-life gap to par."
        ),
    ),
    (
        (
            "**Montre** : l’anatomie de la note en trois briques (obligation + options et "
            "coupons = note), la cascade émetteur désagrégée ou la balance "
            "sources et emplois, animées dans le temps selon le scénario et le spot courant Sₜ.\n\n"
            "**Lire** : de gauche à droite, les courbes s’additionnent sur la même échelle "
            "et convergent vers le payoff pointillé à l’échéance (bleu ajoute de la "
            "valeur, rouge en retire). ▶ Lecture et le curseur rejouent la vie de la note.\n\n"
            "**À retenir** : le scénario d’état (barrière intacte ou touchée, mémoire, plafond) "
            "et le temps restant transforment chaque brique, distinguant la marge "
            "initiale à t = 0 de l’écart au pair en cours de vie."
        ),
        (
            "**Shows**: the note's three-block anatomy (bond + options and coupons = note), "
            "the disaggregated issuer cascade, or the funding balance (sources vs. uses), "
            "animated over time under the chosen scenario and current spot Sₜ.\n\n"
            "**How to read**: from left to right, curves add up on the same scale and "
            "converge to the dotted maturity payoff (blue adds value, red removes it). "
            "▶ Play and the slider replay the note's life.\n\n"
            "**Key takeaway**: the state scenario (intact or breached barrier, memory, cap) "
            "and remaining time reshape each block, separating inception margin at t = 0 "
            "from mid-life gap to par."
        ),
    ),
    (
        (
            "**Montre** : l’anatomie de la note en trois briques (obligation + options et "
            "coupons = note), la cascade émetteur désagrégée ou la balance "
            "sources et emplois à t = 0 via les boutons au-dessus.\n\n"
            "**Lire** : de gauche à droite, les courbes s’additionnent sur la même échelle "
            "et chaque panneau affiche sa valeur à t = 0 (bleu ajoute de la "
            "valeur, rouge en retire).\n\n"
            "**À retenir** : une note structurée s’assemble à partir d’une obligation et d’options "
            "élémentaires, et l’écart entre 100 % et la valeur estimée forme "
            "la marge émetteur."
        ),
        (
            "**Shows**: the note's three-block anatomy (bond + options and coupons = note), "
            "the disaggregated issuer cascade, or the t = 0 funding balance (sources vs. uses) "
            "via the buttons above.\n\n"
            "**How to read**: from left to right, curves add up on the same scale and each "
            "panel displays its t = 0 value (blue adds value, red removes it).\n\n"
            "**Key takeaway**: a structured note is assembled from a bond and elementary "
            "options, and the gap between 100% and estimated value forms the issuer margin."
        ),
    ),
    (
        (
            "**Montre** : le prix Monte-Carlo de la note pour chaque modèle sélectionné selon "
            "le nombre de trajectoires.\n\n"
            "**Lire** : la bande colorée est l’intervalle de confiance à 95 %. Elle se "
            "resserre comme 1 / √N.\n\n"
            "**À retenir** : quand deux bandes ne se chevauchent plus, l’écart entre les modèles "
            "n’est plus du bruit numérique."
        ),
        (
            "**Shows**: the Monte Carlo note price for each selected model against "
            "the number of paths.\n\n"
            "**How to read**: the shaded band is the 95% confidence interval, "
            "narrowing as 1 / √N.\n\n"
            "**Key takeaway**: once two bands no longer overlap, the spread between "
            "models is no longer numerical noise."
        ),
    ),
    (
        (
            "**Montre** : la sensibilité de la note à chaque cotation de volatilité (relief 3D "
            "ou carte K × T, barres de vol forward sous GBM), ou le déplacement du "
            "vega par strike après un choc du term sheet dans les paramètres.\n\n"
            "**Lire** : bleu pour un vega négatif, rouge pour un vega positif. En vue Choc "
            "sur le term sheet, les barres grises (avant) et violettes (après) "
            "partagent la même échelle.\n\n"
            "**À retenir** : la couverture devra placer des vanilles là où le relief est marqué, "
            "souvent près de la barrière KI."
        ),
        (
            "**Shows**: the note's sensitivity to each volatility quote (3D relief "
            "or K × T map, forward-vol bars under GBM), or the strike vega shift "
            "after a term-sheet shock via display settings.\n\n"
            "**How to read**: blue for negative vega, red for positive vega. In "
            "Term-sheet shock view, gray bars (before) and violet bars (after) share "
            "the same scale.\n\n"
            "**Key takeaway**: the hedge should place vanillas where the relief is "
            "steepest, often near the KI barrier."
        ),
    ),
    # --- All 24 CHART_HELP bodies (appear inside tooltips with optional appended Example) ---
    (
        ("**Montre** : la probabilité de chaque issue de la note : un rappel à chaque date "
        "d’observation, un remboursement au pair à l’échéance, ou une perte en "
        "capital à l’échéance.\n\n"
        "**Lire** : une barre par issue, les barres somment à 100 %. Le fond teinté regroupe "
        "les rappels anticipés, le fond gris les deux issues à l’échéance, chacun avec son "
        "total en tête. Le survol d’une date donne aussi le cumul des rappels. La perte est en "
        "rouge, la bande grise « Non rappelable » couvre les dates sans rappel possible.\n\n"
        "**À retenir** : une note souvent rappelée tôt vit peu longtemps. La barre rouge est le "
        "risque en capital que l’investisseur porte."),
        ("**Shows**: the probability of each note outcome—an autocall at each observation date, "
        "par repayment at maturity, or a capital loss at maturity.\n\n"
        "**How to read**: one bar per outcome, summing to 100%. The tinted zone groups the "
        "early calls, the grey zone the two outcomes at maturity, each headed by its total. "
        "Hovering a date also shows the cumulative call probability. Capital loss is in red, "
        "and the grey \"Non-call\" band covers the dates where no call is possible.\n\n"
        "**Key takeaway**: a note called early often has a short expected life. The red bar is "
        "the capital risk borne by the investor."),
    ),
    (
        ("**Montre** : une trajectoire type pour chaque issue de la note, sur le même axe du "
        "temps. En haut, le niveau du sous-jacent dans ses zones (rappel, coupon, "
        "sous la barrière). En bas, ce que l’investisseur a reçu depuis le départ.\n\n"
        "**Lire** : ▶ Lecture part de la date 0. Chaque courbe s’arrête là où sa note "
        "s’arrête. ★ marque un rappel, ◆ la touche de la barrière KI. En bas, "
        "chaque marche est un coupon ou le remboursement.\n\n"
        "**À retenir** : l’issue dépend du chemin, pas seulement du niveau final. Le menu "
        "déroulant au-dessus dit quand chaque issue arrive, pourquoi, et ce "
        "qu’elle paie."),
        ("**Shows**: one typical path for each note outcome on a shared time axis. Top: underlying "
        "level across payoff zones (autocall, coupon, below barrier). Bottom: cumulative cash "
        "received by the investor.\n\n"
        "**How to read**: ▶ Play starts from t = 0. Each curve stops where its note stops. "
        "★ marks an autocall, ◆ a KI barrier touch. Below, each step is a coupon or redemption.\n\n"
        "**Key takeaway**: the outcome is path-dependent, not just terminal. The expander above "
        "explains when each outcome occurs, why, and what it pays."),
    ),
    (
        ("**Montre** : les N premières notes simulées, chacune colorée selon son issue finale. "
        "Une trajectoire s’arrête là où sa note s’arrête.\n\n"
        "**Lire** : ▶ Lecture fait avancer le temps depuis la date 0. Les compteurs en bas à "
        "gauche donnent, à chaque date, la part des notes rappelées, la part qui a "
        "touché la barrière et la part encore en vie.\n\n"
        "**À retenir** : les parts sont des fréquences sur un échantillon, avec une erreur qui "
        "baisse comme 1/√N. Le Pricer les estime sur bien plus de trajectoires."),
        ("**Shows**: the first N simulated notes, each colored by its final outcome. Every path "
        "stops where its note terminates.\n\n"
        "**How to read**: ▶ Play advances time from t = 0. Bottom-left counters display the "
        "share called, the share that touched the barrier, and the share still alive at each date.\n\n"
        "**Key takeaway**: shares are sample frequencies with 1/√N sampling error. The Price tab "
        "estimates them on far more paths."),
    ),
    (
        ("**Montre** : toutes les notes simulées en même temps, chacune comme un point : le "
        "niveau du sous-jacent (figé quand la note s’arrête) et ce que "
        "l’investisseur a reçu jusqu’ici. Derrière, l’obligation, le capital à "
        "l’échéance et la jambe d’options. À droite, l’histogramme du reçu.\n\n"
        "**Lire** : ▶ Lecture part de la date 0, où tous les points sont à (100, 0). Un cercle "
        "vide est une note en vie, un point plein une note terminée. Les coupons "
        "font monter les points, un rappel ou l’échéance les fait sauter au "
        "capital.\n\n"
        "**À retenir** : à l’échéance, chaque point se pose sur le profil, relevé de ses coupons. "
        "La moyenne du reçu n’est pas le prix : elle n’est ni actualisée, ni "
        "calculée sur assez de trajectoires."),
        ("**Shows**: all simulated notes at once as dots—underlying level (frozen when stopped) vs. "
        "cumulative payout received so far. In the background: bond, terminal principal, and "
        "option leg. Right: marginal payout histogram.\n\n"
        "**How to read**: ▶ Play starts at t = 0 with all dots at (100, 0). Open circles are "
        "alive notes, filled dots are stopped. Coupons lift dots upward; autocall or maturity "
        "jumps them to principal.\n\n"
        "**Key takeaway**: at maturity, every dot lands on the redemption profile lifted by its "
        "coupons. Average payout is not the price—it is undiscounted and based on fewer paths."),
    ),
    (
        ("**Montre** : la valeur modèle de la note décomposée en briques (zéro-coupon, coupons, "
        "options), puis comparée au nominal.\n\n"
        "**Lire** : chaque barre part du niveau atteint par la précédente. Une brique bleue "
        "ajoute de la valeur, une rouge en retire.\n\n"
        "**À retenir** : l’écart entre le nominal de 100 et la valeur modèle est la marge de "
        "l’émetteur."),
        ("**Shows**: the note's model value broken into building blocks (zero-coupon, coupons, "
        "options) and compared against par.\n\n"
        "**How to read**: each bar starts where the previous one ended. Blue blocks add value; "
        "red blocks subtract value.\n\n"
        "**Key takeaway**: the gap between par (100) and estimated value is the issuer margin."),
    ),
    (
        ("**Montre** : le compromis de structuration en 3D : coupon équitable selon la "
        "barrière KI et le seuil de rappel (ou la marge), ou valeur estimée "
        "selon la participation et le plafond pour un capital protégé.\n\n"
        "**Lire** : à gauche le relief 3D à tourner à la souris, à droite les courbes de "
        "niveau. Le point foncé situe le term sheet actuel sur la surface.\n\n"
        "**À retenir** : protéger davantage le capital ou augmenter la marge émetteur réduit "
        "directement le coupon finançable."),
        ("**Shows**: the 3D structuring trade-off—fair coupon across KI barrier and autocall "
        "trigger (or margin), or estimated value across participation and cap for capital-protected notes.\n\n"
        "**How to read**: 3D surface on the left (drag to rotate), 2D contours on the right. "
        "The dark marker locates the current term sheet.\n\n"
        "**Key takeaway**: deeper capital protection or higher issuer margin directly reduces "
        "the fundable coupon."),
    ),
    (
        ("**Montre** : la valeur de la note selon le spot et le temps restant τ.\n\n"
        "**Lire** : à gauche le relief 3D, à tourner à la souris et à zoomer à la molette. À "
        "droite la même grille vue de dessus, en courbes de niveau.\n\n"
        "**À retenir** : près de l’échéance, la valeur chute d’un coup sous la barrière. C’est là "
        "que le delta et le gamma du desk explosent."),
        ("**Shows**: note value as a function of spot and remaining time τ.\n\n"
        "**How to read**: rotatable/zoomable 3D surface on the left; top-down 2D contours on the right.\n\n"
        "**Key takeaway**: near maturity, value drops abruptly below the barrier—that is where "
        "the desk's delta and gamma explode."),
    ),
    (
        ("**Montre** : le prix Monte-Carlo de la note sous GBM et sous Heston selon le nombre "
        "de trajectoires.\n\n"
        "**Lire** : la bande colorée est l’intervalle de confiance à 95 %. Elle se resserre "
        "comme 1 / √N.\n\n"
        "**À retenir** : quand les deux bandes ne se chevauchent plus, l’écart entre les modèles "
        "n’est plus du bruit."),
        ("**Shows**: Monte-Carlo note prices across models as a function of path count.\n\n"
        "**How to read**: shaded bands are 95% confidence intervals, narrowing at rate 1/√N.\n\n"
        "**Key takeaway**: once two bands no longer overlap, the spread between models is no "
        "longer Monte-Carlo noise."),
    ),
    (
        ("**Montre** : l’écart de prix de chaque modèle face au modèle de référence, "
        "décomposé entre la brique Options et la brique Coupons (en % du nominal).\n\n"
        "**Lire** : les barres empilées montrent la contribution des options (rouge) et "
        "des coupons (bleu). Le losange noir donne l’écart net et son "
        "intervalle de confiance à 95 %.\n\n"
        "**À retenir** : le zéro-coupon est identique sous tous les modèles. Le risque de "
        "modèle vient donc uniquement des options et des coupons."),
        ("**Shows**: each model's price gap relative to the baseline model, split into Options "
        "and Coupons blocks (% of notional).\n\n"
        "**How to read**: stacked bars show option (red) and coupon (blue) contributions; the "
        "black diamond shows the net gap with its 95% CI.\n\n"
        "**Key takeaway**: the zero-coupon bond is identical across models, so model risk comes "
        "entirely from options and coupons."),
    ),
    (
        ("**Montre** : l’écart de valorisation ΔV(S, τ) entre deux modèles (ou la dispersion "
        "max − min de tous les modèles actifs) selon le spot et le temps restant τ.\n\n"
        "**Lire** : relief 3D à gauche et carte de courbes de niveau à droite (rouge quand "
        "le modèle B cote au-dessus de A, bleu en dessous). Le point noir "
        "marque aujourd’hui (S₀, T).\n\n"
        "**À retenir** : un faible écart à t = 0 peut masquer un fort risque de modèle près des "
        "barrières ou à courte maturité restante."),
        ("**Shows**: the valuation gap ΔV(S, τ) between two models (or max − min dispersion "
        "across all active models) over spot and remaining maturity τ.\n\n"
        "**How to read**: 3D surface on the left and synced contour map on the right (red when "
        "model B prices above A, blue below). The dark dot marks today (S₀, T).\n\n"
        "**Key takeaway**: a modest spread at t = 0 can hide large model risk near barriers "
        "or at short remaining maturities."),
    ),
    (
        ("**Montre** : le facteur de réduction de variance de chaque technique, à nombre de "
        "trajectoires égal.\n\n"
        "**Lire** : 1 correspond au Monte-Carlo standard. Un facteur de 2 vaut deux fois "
        "plus de trajectoires.\n\n"
        "**À retenir** : la meilleure technique dépend du modèle et du payoff de la note."),
        ("**Shows**: variance-reduction factor of each technique at equal path count.\n\n"
        "**How to read**: 1 corresponds to standard Monte-Carlo; a factor of 2 is equivalent to "
        "twice as many paths.\n\n"
        "**Key takeaway**: the winning technique depends on both the model and the note's payoff."),
    ),
    (
        ("**Montre** : le delta, le gamma, le vega ou la valeur de la note sur la grille "
        "spot × choc de volatilité Δσ, animée dans le temps pour le scénario "
        "d’état sélectionné.\n\n"
        "**Lire** : surface 3D interactive à gauche et courbes de niveau à droite (bleu "
        "négatif, rouge positif pour les sensibilités, prune pour la valeur), "
        "avec lecture temporelle et curseur.\n\n"
        "**À retenir** : les sensibilités changent de régime selon l’état acquis (barrière "
        "intacte ou touchée, coupons en mémoire) et se raidissent près des "
        "seuils critiques à l’approche des dates clés."),
        ("**Shows**: the note's delta, gamma, vega, or value across the spot × volatility "
        "shock Δσ grid, animated over time for the selected mid-life state scenario.\n\n"
        "**How to read**: interactive 3D surface on the left and synchronized contour map "
        "on the right (blue negative, red positive for Greeks, plum for value), with Play/Pause "
        "and time slider.\n\n"
        "**Key takeaway**: sensitivities change regime with the realized state (intact vs. "
        "hit barrier, coupons in memory) and steepen near critical thresholds as key dates approach."),
    ),
    (
        ("**Montre** : la comparaison synchronisée dans le temps de plusieurs scénarios "
        "d’état sur le même Greek et la même échelle (reliefs 3D, cartes 2D, "
        "surface d’écart B − A ou coupes 2D superposées).\n\n"
        "**Lire** : tous les scénarios partagent la même grille et les mêmes tirages "
        "Monte-Carlo (CRN). En vue Écart, le rouge indique B supérieur à A "
        "et le bleu B inférieur à A.\n\n"
        "**À retenir** : l’écart isole l’effet pur d’un franchissement de barrière, d’une "
        "accumulation de coupons en mémoire ou d’un plafond sur la sensibilité."),
        ("**Shows**: time-synchronized comparison of multiple mid-life state scenarios on the "
        "same Greek and shared scale (3D reliefs, 2D contours, B − A difference surface, or "
        "superposed 2D spot slices).\n\n"
        "**How to read**: all scenarios share the same grid and common random numbers (CRN). "
        "In Difference view, red marks B > A and blue marks B < A.\n\n"
        "**Key takeaway**: the difference isolates the pure impact of a barrier breach, "
        "accumulated memory coupons, or a cap on note sensitivities."),
    ),
    (
        ("**Montre** : la sensibilité de la note à chaque cotation de volatilité, en % du "
        "nominal par point de vol. Sous GBM, une barre par intervalle de maturité.\n\n"
        "**Lire** : bleu pour un vega négatif, rouge pour un vega positif. En relief, un pic "
        "marque une cotation qui pèse lourd. L’option « Carte » dans les "
        "paramètres d’affichage donne la vue de dessus.\n\n"
        "**À retenir** : la couverture devra traiter des vanilles là où le relief est marqué."),
        ("**Shows**: note sensitivity to each volatility quote (% of notional per vol point). "
        "Under GBM, one bar per maturity interval.\n\n"
        '**How to read**: blue = negative vega, red = positive vega. Peaks in 3D highlight key '
        'quotes. The "2D map" option in display settings switches to the top-down view.\n\n'
        "**Key takeaway**: the hedge will need vanillas where vega concentrates."),
    ),
    (
        ("**Montre** : le vega par strike (sommé sur les échéances) avant et après le choc "
        "du term sheet.\n\n"
        "**Lire** : barres grises avant le choc, barres violettes après, sur la même échelle.\n\n"
        "**À retenir** : le vega se déplace vers les strikes où la note devient la plus "
        "sensible à la volatilité, souvent près de la barrière KI."),
        ("**Shows**: vega by strike (summed across maturities) before and after the term-sheet shock.\n\n"
        "**How to read**: gray bars before the shock, violet bars after, on a shared scale.\n\n"
        "**Key takeaway**: vega shifts toward strikes where the note becomes most sensitive to "
        "volatility, often near the KI barrier."),
    ),
    (
        ("**Montre** : la volatilité implicite du marché synthétique selon le strike et l’échéance.\n\n"
        "**Lire** : relief 3D à gauche, courbes de niveau à droite.\n\n"
        "**À retenir** : les strikes bas portent plus de vol (le skew), surtout aux courtes "
        "échéances. GBM n’en voit qu’un plan plat."),
        ("**Shows**: implied volatility of the synthetic market across strike and maturity.\n\n"
        "**How to read**: 3D surface on the left, contour map on the right.\n\n"
        "**Key takeaway**: low strikes carry higher vol (skew), especially at short maturities. "
        "GBM sees only a flat plane."),
    ),
    (
        ("**Montre** : le temps de calcul des vegas par AAD et par différences finies, selon le "
        "nombre de buckets.\n\n"
        "**Lire** : la courbe AAD reste presque plate, celle des différences finies croît "
        "avec le nombre de buckets.\n\n"
        "**À retenir** : l’AAD donne toutes les sensibilités pour le coût d’environ un pricing de "
        "plus."),
        ("**Shows**: runtime of bucketed vegas via AAD vs. finite differences as bucket count grows.\n\n"
        "**How to read**: the AAD curve stays nearly flat while finite differences grow linearly "
        "with bucket count.\n\n"
        "**Key takeaway**: AAD delivers all sensitivities for roughly the cost of one extra pricing."),
    ),
    (
        ("**Montre** : l’erreur sur le delta d’une option digitale, pour trois méthodes.\n\n"
        "**Lire** : le point est le biais, la barre couvre ± 2 std errors.\n\n"
        "**À retenir** : lisser le payoff réduit le bruit mais crée un biais. Vibrato évite ce "
        "compromis."),
        ("**Shows**: delta error on a digital option across three estimators.\n\n"
        "**How to read**: the dot is bias; error bars span ± 2 std errors.\n\n"
        "**Key takeaway**: smoothing reduces variance at the expense of bias; Vibrato avoids that trade-off."),
    ),
    (
        ("**Montre** : l’erreur sur le delta d’une option digitale, pour trois méthodes.\n\n"
        "**Lire** : le point est le biais, la barre couvre ± 2 erreurs types.\n\n"
        "**À retenir** : lisser le payoff réduit le bruit mais crée un biais. Vibrato évite ce "
        "compromis."),
        ("**Shows**: delta error on a digital option across three estimators.\n\n"
        "**How to read**: the dot is bias; error bars span ± 2 std errors.\n\n"
        "**Key takeaway**: smoothing reduces variance at the expense of bias; Vibrato avoids that trade-off."),
    ),
    (
        ("**Montre** : la construction pas à pas de la couverture, position après position : "
        "le relief 3D (ou le profil par maturité sous GBM) avant et après "
        "chaque option ajoutée, accompagné de la courbe d’évolution du résiduel total.\n\n"
        "**Lire** : le bouton Lecture et le curseur rejouent l’ajout de chaque position "
        "(0 = note seule, 1, 2…). Le marqueur sarcelle situe la position "
        "ajoutée à l’étape courante et la courbe suit le résiduel qui baisse "
        "à mesure que le relief s’aplatit.\n\n"
        "**À retenir** : chaque option agit sur son strike et sa maturité. Les premières "
        "positions retirent l’essentiel du vega, tandis qu’une option prise "
        "dans le mauvais sens fait remonter le résiduel."),
        ("**Shows**: step-by-step hedge construction, one position at a time—3D relief "
        "(or maturity profile under GBM) before and after each added option, paired with "
        "the total residual trajectory.\n\n"
        "**How to read**: Play and the slider replay every added position (0 = note alone, 1, 2…). "
        "The teal marker locates the option added at the current step and the curve tracks the "
        "residual dropping as the relief flattens.\n\n"
        "**Key takeaway**: each option acts on its own strike and maturity. The first legs remove "
        "most of the vega, while trading an option on the wrong side pushes the residual upward."),
    ),
    (
        ("**Montre** : en haut le bilan en % du nominal des 4 Grecs en S₀ (Delta, Gamma, "
        "Vega, Theta, signe du desk), et en bas le profil selon le spot "
        "commutable entre Gamma, Delta, Vega et Valeur rebasée.\n\n"
        "**Lire** : en haut, Note + Couverture = Résiduel net pour des chocs étalons "
        "(+5 % S, ±10 % S, +5 pts σ, 1 mois). En bas, la zone ombrée "
        "mesure l’écart résiduel et les losanges noirs situent les strikes du book.\n\n"
        "**À retenir** : neutraliser Delta et Vega en S₀ ne supprime ni le risque de convexité "
        "(Gamma) près des barrières ni le portage temporel mensuel (Theta)."),
        ("**Shows**: on top, the 4-Greek balance at S₀ in % of notional (Delta, Gamma, Vega, "
        "Theta, desk sign); below, the spot profile switchable across Gamma, Delta, Vega, and "
        "Rebased value.\n\n"
        "**How to read**: on top, Note + Hedge = Net residual under standardized shocks "
        "(+5% S, ±10% S, +5 pts σ, 1 month). Below, the shaded gap measures residual risk and "
        "black diamonds mark book strikes.\n\n"
        "**Key takeaway**: neutralizing Delta and Vega at S₀ removes neither convexity risk "
        "(Gamma) near barriers nor monthly time carry (Theta)."),
    ),
    (
        ("**Montre** : par défaut l’architecture K × T du book (bulles pondérées en vega) "
        "et l’escalier de survie du bouclier de 0 à T, ou la frontière "
        "coût–résidu de l’optimiseur dans les paramètres d’affichage.\n\n"
        "**Lire** : à gauche chaque bulle situe une option (sarcelle achat, orange vente, "
        "cercle call, losange put). À droite l’escalier part de 100 % et "
        "chute à chaque échéance de vanille face aux observations et au premier rappel.\n\n"
        "**À retenir** : couvrir une note exige aussi de caler les échéances du book : une "
        "vanille expirée avant T cesse de protéger, créant les marches de "
        "dissipation visibles dans le Backtester."),
        ("**Shows**: by default, the book's K × T architecture (vega-weighted bubbles) and "
        "shield survival staircase from 0 to T, or the optimizer's cost–residual frontier "
        "inside display settings.\n\n"
        "**How to read**: on the left, each bubble locates an option (teal = buy, orange = sell, "
        "circle = call, diamond = put). On the right, the staircase starts at 100% and drops at "
        "each vanilla expiry against observations and first call.\n\n"
        "**Key takeaway**: hedging a note also means aligning option expiries: a vanilla expiring "
        "before T stops protecting, creating the dissipation steps visible in the Backtest tab."),
    ),
    (
        ("**Montre** : l’évolution dans le temps de la résistance du book couvert face à la "
        "note seule sous chocs combinés spot × volatilité (double relief 3D "
        "animé et courbe de dissipation, contours 2D ou chocs isolés).\n\n"
        "**Lire** : les deux surfaces partagent une échelle verrouillée (rouge = perte, "
        "bleu = gain). ▶ Lecture anime le temps t, les repères pointillés "
        "marquent les expirations de vanilles et les paramètres basculent le "
        "régime de barrière KI.\n\n"
        "**À retenir** : le plateau initial à t = 0 se dissipe par paliers dès que les "
        "vanilles courtes expirent (Tₘ ≤ t), exposant progressivement le book "
        "comme la note seule."),
        ("**Shows**: how hedged-book resilience vs. the bare note evolves over time under joint "
        "spot × volatility shocks (time-animated Before / After 3D reliefs and dissipation curve, "
        "2D contours, or isolated shocks).\n\n"
        "**How to read**: both surfaces share a locked scale (red = loss, blue = gain). ▶ Play "
        "animates elapsed time t, dashed markers pinpoint vanilla expiries, and settings toggle "
        "the KI barrier regime.\n\n"
        "**Key takeaway**: the initial t = 0 plateau dissipates in steps as short vanillas expire "
        "(Tₘ ≤ t), gradually re-exposing the book like the bare note."),
    ),
    (
        ("**Montre** : le compromis entre le coût de mise en place (demi-fourchettes) et le "
        "résiduel de vega, avec la frontière de l’optimiseur et la trajectoire "
        "pas à pas du book actif.\n\n"
        "**Lire** : vers la gauche la couverture coûte moins, vers le bas elle laisse "
        "moins de résidu. Les points numérotés suivent vos ajouts successifs "
        "jusqu’au losange orange du book actuel.\n\n"
        "**À retenir** : tout portefeuille au-dessus et à droite de la courbe violette est "
        "dominé : l’objectif est un compromis efficace, pas 0 % de "
        "résidu à n’importe quel prix."),
        ("**Shows**: trade-off between set-up cost (half-spreads) and residual vega, showing "
        "the optimizer frontier alongside the active book's step-by-step path.\n\n"
        "**How to read**: further left is cheaper and further down leaves less residual. "
        "Numbered points follow each added position up to the orange diamond of the current book.\n\n"
        "**Key takeaway**: any portfolio above and right of the violet curve is dominated: "
        "the goal is an efficient trade-off, not 0% residual at any price."),
    ),
    (
        ("**Montre** : la valeur rebasée en S₀ et le delta de la note vendue face à la "
        "couverture construite, de 50 % à 130 % du spot initial.\n\n"
        "**Lire** : deux panneaux alignés sur le spot, avec l’écart résiduel ombré entre les "
        "courbes et les strikes du book marqués sur l’axe horizontal.\n\n"
        "**À retenir** : la tangence en S₀ vérifie la neutralité en delta, mais l’écart qui "
        "s’ouvre vers les barrières révèle le risque de gamma non couvert."),
        ("**Shows**: rebased value at S₀ and delta of the sold note vs. constructed hedge, from 50% to 130% "
        "of initial spot.\n\n"
        "**How to read**: two aligned spot panels with the residual gap shaded between curves and book "
        "option strikes marked on the horizontal axis.\n\n"
        "**Key takeaway**: tangency at S₀ confirms delta neutrality, while the gap opening toward "
        "the barriers exposes unhedged gamma risk."),
    ),
    (
        ("**Montre** : l’écart type, la VaR et la CVaR à 99 % de trois books rejoués sur les "
        "mêmes trajectoires : la note seule, la couverture statique tenue "
        "jusqu’à l’échéance, et la même débouclée au rappel.\n\n"
        "**Lire** : gris pour la note seule, violet plein pour le book tenu, violet clair "
        "pour le book débouclé. Plus la barre est haute, plus le book est risqué.\n\n"
        "**À retenir** : déboucler les vanilles au rappel coupe la queue du book statique, sans "
        "le rendre forcément moins risqué que la note seule."),
        ("**Shows**: std dev, 99% VaR, and 99% CVaR of three books on identical paths—unhedged note, "
        "static hedge held to expiry, and static hedge unwound at autocall.\n\n"
        "**How to read**: gray = unhedged note, solid purple = static held, light purple = unwound. "
        "Taller bars mean higher risk.\n\n"
        "**Key takeaway**: unwinding vanillas at call trims the static book's tail, though not "
        "necessarily below the unhedged note."),
    ),
    (
        ("**Montre** : la résistance instantanée à t = 0 du book couvert face à la note seule "
        "sous chocs simultanés du spot et de la volatilité (double relief 3D, "
        "courbes de niveau ou chocs isolés).\n\n"
        "**Lire** : les deux reliefs partagent la même échelle (rouge = perte, bleu = gain). "
        "Le point noir suit en direct les boutons de crise et curseurs de la "
        "barre latérale.\n\n"
        "**À retenir** : une bonne couverture aplatit le plateau central, tandis que les coins "
        "rouges aux extrêmes révèlent le gamma et le vanna résiduels."),
        ("**Shows**: instantaneous t = 0 resilience of the hedged book vs. the bare note under "
        "joint spot and volatility shocks (3D Before / After reliefs, 2D contours, or isolated shocks).\n\n"
        "**How to read**: both reliefs share the same scale (red = loss, blue = gain). The black "
        "marker tracks the sidebar crisis presets and sliders live.\n\n"
        "**Key takeaway**: an effective hedge flattens the central plateau, while red corners at "
        "extremes expose residual gamma and vanna."),
    ),
    (
        ("**Montre** : à gauche la distribution logarithmique du P&L du desk (non couvert, "
        "statique tenu et statique débouclé au rappel), à droite la synthèse "
        "Écart type, VaR 99 % et CVaR 99 % des trois books.\n\n"
        "**Lire** : l’échelle logarithmique met en évidence les pertes rares. Les paramètres "
        "d’affichage donnent aussi le nuage P&L selon le spot final et le partage "
        "rappelées contre non rappelées.\n\n"
        "**À retenir** : ne jugez jamais une couverture sur son seul écart type. Sur une note "
        "rappelable, déboucler les vanilles au rappel coupe la queue à 99 %."),
        ("**Shows**: on the left, the log-scale desk P&L distribution (unhedged, static held, and "
        "static unwound at call); on the right, std dev, 99% VaR, and 99% CVaR across all three books.\n\n"
        "**How to read**: the log scale highlights rare tail losses. Display settings also switch to "
        "the P&L vs. final spot scatter or the called vs. non-called breakdown.\n\n"
        "**Key takeaway**: never judge a hedge on std dev alone. On a callable note, unwinding "
        "vanillas at autocall trims the 99% tail."),
    ),
    (
        ("**Montre** : une trajectoire de marché rejouée date par date : en haut le spot "
        "face aux barrières, en bas la valeur de la note et le P&L des books "
        "non couvert, statique et statique + delta.\n\n"
        "**Lire** : le bouton Lecture anime la vie de la note (✓ coupon, ✗ manqué, ◆ KI, "
        "★ rappel) et les pilules au-dessus changent le type de scénario.\n\n"
        "**À retenir** : au rappel la note s’éteint mais pas les vanilles statiques. Le book "
        "rebalancé en delta reste nettement plus proche de zéro."),
        ("**Shows**: one market path replayed date by date—spot vs. barriers on top, note value "
        "and unhedged, static, and static + delta desk P&Ls below.\n\n"
        "**How to read**: click Play to animate the note's life (✓ coupon, ✗ missed, ◆ KI, ★ call) "
        "and use the scenario pills above to switch path types.\n\n"
        "**Key takeaway**: at autocall the note terminates while static vanillas survive. The "
        "delta-rebalanced book stays much closer to zero."),
    ),
    (
        " La vue « Rappelées vs non rappelées » et le book débouclé au rappel montrent d’où vient cette queue.",
        ' The "Called vs. non-called" view and the unwound-at-call book show where this tail comes from.',
    ),
    (
        ("**Montre** : la distribution du P&L du desk sur toutes les trajectoires, couvert et "
        "non couvert.\n\n"
        "**Lire** : échelle logarithmique pour voir les queues. Les traits verticaux marquent "
        "la moyenne, la VaR et la CVaR à 99 %.\n\n"
        "**À retenir** : une bonne couverture resserre la distribution et raccourcit la queue de "
        "gauche."),
        ("**Shows**: desk P&L distribution across all paths, hedged vs. unhedged.\n\n"
        "**How to read**: log scale highlights tails. Vertical lines mark mean, 99% VaR, and 99% CVaR.\n\n"
        "**Key takeaway**: an effective hedge tightens the distribution and shortens the left tail."),
    ),
    (
        ("**Montre** : une seule trajectoire du marché, rejouée date par date : en haut le spot "
        "face aux niveaux de la note, en bas la valeur de la note et le P&L des "
        "trois books du desk.\n\n"
        "**Lire** : le bouton « Lecture » rejoue la vie de la note. ✓ marque un "
        "coupon payé, ✗ un coupon manqué, ★ le rappel. Le curseur fige une date.\n\n"
        "**À retenir** : au rappel la note s’éteint mais pas les vanilles du book statique. Le "
        "book rebalancé en delta reste en général bien plus près de zéro que le "
        "book non couvert."),
        ("**Shows**: one market path replayed date by date—spot vs. note levels on top, note value "
        "and the three desk book P&Ls below.\n\n"
        '**How to read**: click "Play" to replay the note\'s life. ✓ = paid coupon, ✗ = missed '
        "coupon, ★ = autocall. Drag the slider to inspect any date.\n\n"
        "**Key takeaway**: at autocall the note dies while static vanillas live on; the "
        "delta-rebalanced book generally stays much closer to zero."),
    ),
    (
        ("**Montre** : l’écart type du P&L selon que la note est rappelée avant l’échéance ou non.\n\n"
        "**Lire** : gris pour le book non couvert, violet pour le book couvert.\n\n"
        "**À retenir** : une couverture statique tenue jusqu’à l’échéance ne suit pas la durée "
        "aléatoire d’une autocallable."),
        ("**Shows**: P&L std dev split by whether the note is called early or not.\n\n"
        "**How to read**: gray = unhedged book, purple = hedged book.\n\n"
        "**Key takeaway**: a static hedge held to expiry cannot track an autocallable's random lifetime."),
    ),
    (
        ("**Montre** : le P&L net du desk après un saut du spot et un choc de volatilité "
        "instantanés.\n\n"
        "**Lire** : rouge pour une perte, bleu pour un gain. Relief 3D à gauche, courbes de "
        "niveau à droite.\n\n"
        "**À retenir** : une zone plate signale une couverture qui tient, une pente forte un choc qu’elle ne suit pas."),
        ("**Shows**: desk net P&L under instantaneous joint spot jump and volatility shock.\n\n"
        "**How to read**: red = loss, blue = gain. 3D surface on the left, contours on the right.\n\n"
        "**Key takeaway**: a flat region signals a hedge that holds; steep slopes reveal shocks it cannot track."),
    ),
    (
        ("**Montre** : l’écart type du P&L couvert quand la couverture est construite dans un "
        "modèle et rejouée dans un autre.\n\n"
        "**Lire** : par colonne : chaque colonne est un monde, le modèle de rejeu.\n\n"
        "**À retenir** : la diagonale, où le modèle de construction est le bon, donne en général "
        "le risque le plus faible."),
        ("**Shows**: hedged P&L std dev when the hedge is built in one model and replayed in another.\n\n"
        "**How to read**: read by column—each column is a world (the replay model).\n\n"
        "**Key takeaway**: the diagonal (matching build and replay models) typically yields the lowest risk."),
    ),
    (
        ("**Montre** : le P&L du book couvert du desk selon le niveau final du sous-jacent, "
        "classé par issue de la note.\n\n"
        "**Lire** : chaque point est une trajectoire : bleu pour un rappel anticipé, "
        "sarcelle pour une barrière intacte et rouge pour une perte en capital. "
        "Les repères verticaux situent la barrière KI et le seuil de rappel.\n\n"
        "**À retenir** : une couverture statique suit mal la perte sous barrière KI ou le "
        "débouclage non linéaire au rappel."),
        ("**Shows**: desk hedged book P&L vs. final underlying level, colored by note outcome.\n\n"
        "**How to read**: each dot is one path—blue for early call, teal for intact barrier, red for "
        "capital loss. Vertical lines mark the KI barrier and autocall trigger.\n\n"
        "**Key takeaway**: a static hedge struggles to track losses below the KI barrier or nonlinear "
        "unwinds at autocall."),
    ),
    (
        ("**Montre** : la décomposition algébrique du P&L moyen du desk en briques jusqu’au "
        "résultat net.\n\n"
        "**Lire** : chaque barre enchaîne une contribution (bleu = gain, rouge = perte) "
        "jusqu’au P&L moyen final à droite.\n\n"
        "**À retenir** : sous le modèle du prix, la prime et le sous-jacent se compensent en "
        "espérance et le coût de demi-fourchette pèse directement sur la moyenne."),
        ("**Shows**: algebraic breakdown of average desk P&L into building blocks through to net P&L.\n\n"
        "**How to read**: each bar chains a contribution (blue = gain, red = loss) leading to the final "
        "mean P&L on the right.\n\n"
        "**Key takeaway**: under the pricing model, premium and underlying offset in expectation while "
        "the half-spread cost directly weighs on the mean."),
    ),
    (
        ("**Montre** : l’effet instantané à t = 0 de chaque choc de marché sur la note vendue, "
        "la couverture et le net du desk.\n\n"
        "**Lire** : orange pour −Δ note, violet pour +Δ couverture et losange sombre pour "
        "le P&L net du desk autour de la ligne d’équilibre.\n\n"
        "**À retenir** : des barres opposées de même longueur signalent une bonne compensation "
        "et un losange éloigné de zéro révèle un choc mal couvert."),
        ("**Shows**: instantaneous t = 0 impact of each market shock on the short note, the hedge, and "
        "the desk net P&L.\n\n"
        "**How to read**: orange for -Δ note, purple for +Δ hedge, and dark diamond for net desk P&L "
        "around the break-even line.\n\n"
        "**Key takeaway**: opposing bars of equal length indicate strong offset, while a diamond far "
        "from zero exposes an unhedged shock."),
    ),
    ("**Exemple** :", "**Example**:"),
    # --- Model picker descriptions & intros ---
    (
        ("Le nombre entre parenthèses est l’erreur d’ajustement au marché "
        "synthétique : l’écart quadratique moyen de vol implicite sur toutes les "
        "cotations, en points de vol."),
        ("The number in parentheses is the fit error to the synthetic market: root mean square "
        "implied-volatility gap across all quotes, in vol points."),
    ),
    (
        ("Le modèle de Black-Scholes : une volatilité constante, sans smile ni sauts, "
        "la référence des autres modèles."),
        "Black-Scholes model: constant volatility, no smile or jumps—the baseline benchmark.",
    ),
    (
        ("Ajoute une variance aléatoire qui revient vers sa moyenne et baisse quand le "
        "sous-jacent monte, d’où le smile et le skew."),
        "Adds mean-reverting stochastic variance negatively correlated with spot, generating smile and skew.",
    ),
    (
        ("Ajoute des sauts de prix log-normaux à la diffusion de GBM : des queues "
        "épaisses et un smile marqué aux maturités courtes."),
        "Adds log-normal price jumps to GBM diffusion: fat tails and a pronounced short-maturity smile.",
    ),
    (
        ("Réunit la variance aléatoire de Heston et les sauts de Merton : le skew des "
        "maturités longues et les queues épaisses des courtes."),
        "Combines Heston stochastic variance with Merton jumps: long-maturity skew and short-maturity fat tails.",
    ),
    (
        ("Un GARCH journalier : la variance du lendemain réagit au choc du jour, plus "
        "fort à la baisse, avec une formule fermée pour les vanilles."),
        ("Daily affine GARCH: next-day variance reacts asymmetrically to returns (stronger on drops), "
        "with closed-form vanilla pricing."),
    ),
    (
        ("Un GARCH journalier non affine : la variance réagit aux chocs avec une "
        "asymétrie, sans formule fermée, les vanilles se valorisent par Monte-Carlo."),
        ("Daily non-affine GARCH: asymmetric variance response to shocks, no closed form; vanillas "
        "are priced via Monte-Carlo."),
    ),
    (
        "Ne change que les figures de « Structurer », pas le term sheet.",
        'Only affects figures in "Structure", not the term sheet.',
    ),
    (
        ("Modèles comparés sur la note : les prix, l’écart entre le plus cher et "
        "le moins cher, et la convergence."),
        "Models compared on the note: prices, highest-minus-lowest spread, and convergence.",
    ),
    (
        ("Vega par cotation K×T sous Heston, Merton, Bates et Heston-Nandi, par le "
        "jacobien de leur calibration. Sous GBM, vega par intervalle de maturité "
        "(vol forward). Sous NGARCH-Q, un seul vega, celui d’un choc parallèle."),
        ("Vega by K×T quote under Heston, Merton, Bates, and Heston-Nandi via their calibration "
        "Jacobian. Under GBM, forward-vol vega by maturity interval. Under NGARCH-Q, single parallel vega."),
    ),
    (
        ("Chaque modèle construit sa couverture, rejouée dans le monde de chaque "
        "modèle. Trois modèles au plus, car le calcul croît comme le carré du nombre "
        "de modèles."),
        ("Each model builds its own hedge, replayed in every model's world. At most three models "
        "since runtime scales quadratically."),
    ),
    # --- Real note descriptions & gaps ---
    ("indice des grandes banques américaines", "US large-cap banks index"),
    ("S&P 500 couvert en CAD (XSP)", "CAD-hedged S&P 500 (XSP)"),
    (
        "Barrière européenne observée à l’échéance modélisée exactement.",
        "European maturity-monitored barrier modeled exactly.",
    ),
    (
        "Barrière observée à chaque date ici, à l’échéance seulement dans le billet.",
        "Barrier observed on every date here vs. at maturity only in the real note.",
    ),
    (
        "Indice à rendement ajusté (AR / décrément) non modélisé.",
        "Adjusted-return (AR / decrement) index not modeled.",
    ),
    ("Indice à rendement ajusté non modélisé.", "Adjusted-return index not modeled."),
    (
        "Rappel possible dès le 1er mois ici, dès le 6e dans le billet.",
        "Autocall possible from month 1 here vs. month 6 in the real note.",
    ),
    (
        "Aucun écart de structure : barrière européenne, rappel dès 6 mois et décrément AR 3,25 % modélisés.",
        "No structural gap: European barrier, callable from 6 months, and 3.25% AR decrement modeled.",
    ),
    (
        "Aucun écart de structure : barrière européenne à l’échéance et période non rappelable de 6 mois modélisées.",
        "No structural gap: European maturity barrier and 6-month non-call period modeled.",
    ),
    (
        "Aucun écart de structure : barrière européenne, non-rappel 6 mois et décrément 3 % modélisés (volatilité synthétique différente des minières).",
        "No structural gap: European barrier, 6-month non-call, and 3% decrement modeled (synthetic vol differs from gold miners).",
    ),
    (
        "Aucun écart de structure : barrière européenne et décrément fixe de 40 pts/an (5,98 % du niveau initial 669,24) modélisés.",
        "No structural gap: European barrier and 40 pts/yr fixed decrement (5.98% of initial 669.24 level) modeled.",
    ),
    (
        "Aucun écart de structure : participation de 112,5 % sans plafond, capital protégé à 100 % et décrément AR 3 % modélisés.",
        "No structural gap: 112.5% uncapped participation, 100% principal protection, and 3% AR decrement modeled.",
    ),
    (
        "Aucun écart de structure : coupon fixe semestriel, non rappelable, et barrière européenne à l’échéance.",
        "No structural gap: fixed semi-annual coupon, non-callable, and European maturity barrier.",
    ),
    (
        "Aucun écart de structure : participation de 70 %, plafond à 140 % du niveau initial, soit 28 % de gain au plus.",
        "No structural gap: 70% participation, 140% cap, i.e. 28% maximum gain.",
    ),
    (
        "Aucun écart de structure : participation de 112,5 % sans plafond, capital protégé à 100 %.",
        "No structural gap: 112.5% uncapped participation, 100% principal protection.",
    ),
    # --- Structurer readings & prose ---
    (
        "Sous la mesure risque neutre (",
        "Under the risk-neutral measure (",
    ),
    (
        "trajectoires, l’indice croît au taux sans risque), aucune trajectoire ne perd de capital : la note rend ",
        "paths, index drifts at the risk-free rate), no path loses principal: the note repays ",
    ),
    (
        " du nominal à l’échéance. Le risque se loge dans le rendement, pas dans le capital.",
        " of notional at maturity. Risk lies in the return, not in the principal.",
    ),
    (
        "trajectoires, l’indice croît au taux sans risque), ",
        "paths, index drifts at the risk-free rate), ",
    ),
    (
        " des trajectoires perdent du capital : l’indice touche la barrière de ",
        " of paths lose principal: the index touches the ",
    ),
    (
        " et finit sous son niveau initial.",
        " barrier and finishes below its initial level.",
    ),
    (
        " La note est rappelée dans ",
        " The note is called early in ",
    ),
    (
        " des cas, souvent avant que la barrière ne compte.",
        " of cases, often before the barrier matters.",
    ),
    (
        " Cette note n’a pas de rappel anticipé et vit jusqu’à l’échéance.",
        " This note has no early autocall and lives to maturity.",
    ),
    (
        "au moins le nominal protégé, plus la participation à la hausse",
        "at least the protected principal, plus upside participation",
    ),
    ("100 % du nominal, plus les coupons versés", "100% of notional, plus paid coupons"),
    (
        "c’est le call plafonné que l’investisseur achète, il ajoute de la valeur à la note.",
        "this is the capped call bought by the investor—it adds value to the note.",
    ),
    (
        "c’est le put down-and-in que l’investisseur vend, il retire de la valeur à la note.",
        "this is the down-and-in put sold by the investor—it subtracts value from the note.",
    ),
    (
        "c’est le put KI à maturité que l’investisseur vend, il retire de la valeur à la note.",
        "this is the maturity-barrier KI put sold by the investor—it subtracts value from the note.",
    ),
    (
        "le rappel anticipé, qui rend le nominal plus tôt que le zéro-coupon, pèse plus que le put down-and-in vendu par l’investisseur.",
        "the early autocall, which returns par sooner than the zero-coupon bond, outweighs the short down-and-in put.",
    ),
    (
        "le rappel anticipé, qui rend le nominal plus tôt que le zéro-coupon, pèse plus que le put KI à maturité vendu par l’investisseur.",
        "the early autocall, which returns par sooner than the zero-coupon bond, outweighs the short maturity-barrier KI put.",
    ),
    ("la corrélation négative entre spot et vol", "negative spot-vol correlation"),
    ("la corrélation entre spot et vol et les sauts", "spot-vol correlation and jumps"),
    ("les sauts à la baisse", "downside jumps"),
    ("l’effet de levier du GARCH", "the GARCH leverage effect"),
    (", calibré sur le skew, la note vaut ", ", calibrated to the skew, the note is worth "),
    (" contre ", " vs. "),
    (" sous GBM à la vol ATM. Sa valeur ", " under GBM at ATM vol. Its value "),
    ("bouge de moins de 0,5 pt", "moves by less than 0.5 pt"),
    ("monte (", "rises ("),
    ("baisse (", "drops ("),
    (
        " Cette note ne vend pas de put bas. L’investisseur achète un call plafonné, dont le prix dépend de la vol au-dessus du spot et de sa structure par terme plus que du skew.",
        " This note sells no downside put. The investor buys a capped call whose price depends on upside vol and term structure rather than downside skew.",
    ),
    (" Le skew, porté ici par ", " The skew, driven here by "),
    (
        ", rend le put bas plus cher qu’une vol plate à la monnaie. L’investisseur vend ce put down-and-in, il en porte donc le coût.",
        ", makes the downside put costlier than flat ATM vol. Since the investor sells this down-and-in put, they bear its cost.",
    ),
    (
        ", rend le put bas plus cher qu’une vol plate ATM. L’investisseur vend ce put down-and-in, il en porte donc le coût.",
        ", makes the downside put costlier than flat ATM vol. Since the investor sells this down-and-in put, they bear its cost.",
    ),
    (
        " Le skew rend le put bas plus cher qu’une vol plate à la monnaie. L’investisseur vend ce put down-and-in, il en porte donc le coût.",
        " Skew makes the downside put costlier than flat ATM vol. Since the investor sells this down-and-in put, they bear its cost.",
    ),
    (
        " Le skew rend le put bas plus cher qu’une vol plate ATM. L’investisseur vend ce put down-and-in, il en porte donc le coût.",
        " Skew makes the downside put costlier than flat ATM vol. Since the investor sells this down-and-in put, they bear its cost.",
    ),
    (
        " Ici d’autres effets compensent, comme le rappel anticipé et la structure par terme de la vol.",
        " Here other effects offset it, such as early autocall and the volatility term structure.",
    ),
    (
        "Loin de l’échéance, le plancher est la protection actualisée. Quand τ tend vers 0, la surface rejoint le profil à maturité : plat à ",
        "Far from maturity, the floor is the discounted protection. As τ approaches 0, the surface converges to the terminal payoff: flat at ",
    ),
    (" sous S₀, puis la participation.", " below S₀, then upside participation."),
    (
        "Quand τ tend vers 0, la pente se concentre sur la barrière KI (",
        "As τ approaches 0, the slope concentrates at the KI barrier (",
    ),
    (
        " de S₀) et devient une falaise : c’est là que le delta et le gamma du desk explosent.",
        " of S₀) and turns into a cliff: that is where the desk's delta and gamma explode.",
    ),
    (
        " de S₀) et devient une discontinuité : c’est là que le delta et le gamma du desk explosent.",
        " of S₀) and turns into a discontinuity: that is where the desk's delta and gamma explode.",
    ),
    # --- Journey texts static fragments ---
    ("Le marché reste entre la barrière et le seuil de rappel.", "The market stays between the barrier and autocall trigger."),
    (
        "Barrière KI européenne franchie à l’échéance : le put vendu, qui finance le coupon, est exercé.",
        "European KI barrier breached at maturity: the short put financing the coupon is exercised.",
    ),
    (
        "Barrière KI européenne franchie à l’échéance : la baisse dépasse ce que les coupons rapportent.",
        "European KI barrier breached at maturity: the loss exceeds coupon income.",
    ),
    (
        "Les coupons, versés quoi qu’il arrive, dépassent la baisse constatée à l’échéance.",
        "Unconditional coupons exceed the loss observed at maturity.",
    ),
    (
        "Aux dates d’observation, le marché reste entre la barrière et le seuil de rappel.",
        "On observation dates, the market stays between the barrier and the autocall trigger.",
    ),
    ("Le put activé ne paie que sous le fixing : il expire sans valeur.", "The knocked-in put only pays below fixing, so it expires worthless."),
    ("Le put activé expire sans valeur.", "The knocked-in put expires worthless."),
    ("Le put down-and-in vendu, qui finance le coupon, est exercé.", "The short down-and-in put, which funds the coupon, is exercised."),
    ("Le nominal et le coupon de la date, et les coupons manqués grâce à la mémoire.", "Par plus the period coupon and caught-up memory coupons."),
    ("Le nominal et le coupon de la date.", "Par plus the period coupon."),
    ("Le nominal et les coupons gagnés.", "Par plus earned coupons."),
    ("Le nominal et tous les coupons.", "Par plus all coupons."),
    ("Les coupons, versés quoi qu’il arrive, dépassent la perte.", "Unconditional coupons exceed the principal loss."),
    ("Moins de 100 % en capital, plus de 100 % avec les coupons.", "Less than 100% principal, over 100% including coupons."),
    ("La baisse dépasse ce que les coupons rapportent.", "The drop exceeds what coupons pay."),
    ("Finit sous le fixing.", "Finishes below fixing."),
    ("Finit au-dessus du fixing.", "Finishes above fixing."),
    ("Finit entre le fixing et le plafond.", "Finishes between fixing and cap."),
    ("Un call vendu au plafond finance la participation.", "A short call at the cap funds participation."),
    # --- Pricer variance_why & validation caption ---
    (
        "Le payoff de la note est donc lié au sous-jacent actualisé à la date d’arrêt, dont l’espérance S0 est connue. L’estimateur retire cette part expliquée de la variance.",
        "The note's payoff is strongly correlated with the discounted underlying at stopping time (known mean S0), so the estimator removes that explained variance.",
    ),
    (
        "Le payoff de la note réagit donc en sens opposés aux chocs Z et −Z. La trajectoire miroir compense alors une part de l’erreur de la trajectoire Z.",
        "The note's payoff responds oppositely to shocks Z and -Z, so the mirror path cancels part of the sampling error.",
    ),
    (
        "La suite quasi-aléatoire couvre l’espace des tirages plus régulièrement qu’un tirage au hasard, et le payoff de la note en tire plus que des deux autres techniques.",
        "The quasi-random sequence covers the sample space more evenly than pseudo-random draws, benefiting this payoff more than the other two techniques.",
    ),
    ("La première ligne est une identité exacte.", "The first row is an exact identity."),
    (
        "Les lignes « Prix = somme des briques » sont des identités exactes.",
        'The "Price = sum of building blocks" rows are exact identities.',
    ),
    (
        " Les autres comparent Monte-Carlo standard (",
        " The others compare standard Monte-Carlo (",
    ),
    (
        " trajectoires) et formule fermée sous GBM. z = écart / erreur type : ✓ sous 2, ⚠ de 2 à 3, ✗ au-delà.",
        " paths) against GBM closed forms. z = diff / std error: ✓ below 2, ⚠ between 2 and 3, ✗ above 3.",
    ),
    # --- Mesurer readings, rank messages, vol surface ---
    (
        " Sur un autocall, le desk est long vega avant le « peak vega », puis court au-delà (Risk.net, 2020, « Autocalls hit peak vega »). Ce calcul donne le vega au marché actuel, pas la position du pic.",
        ' On an autocallable, the desk is long vega before "peak vega" and short beyond it (Risk.net, 2020, "Autocalls hit peak vega"). This figure gives vega at today\'s market, not the peak location.',
    ),
    (
        "NGARCH-Q n’a pas de fonction caractéristique : son vega est la réponse à un choc de vol parallèle, sans découpage par bucket de la surface.",
        "NGARCH-Q has no closed-form characteristic function: its vega measures a parallel vol shock, without surface bucket decomposition.",
    ),
    (
        "sans formule fermée pour bâtir le jacobien de la calibration, la seule direction est le niveau de la surface.",
        "with no closed form to build the calibration Jacobian, the only direction is the overall surface level.",
    ),
    (
        "Le jacobien de la calibration a cinq lignes, une par paramètre, donc au plus cinq directions, quelle que soit la note.",
        "The calibration Jacobian has five rows (one per parameter), yielding at most five directions regardless of the note.",
    ),
    (
        "Sous GBM, une direction par intervalle de maturité jusqu’à l’échéance, aucune en strike : le skew est invisible.",
        "Under GBM, one direction per maturity interval up to expiry and none across strike: skew is invisible.",
    ),
    (
        "Le jacobien de la calibration de ",
        "The calibration Jacobian of ",
    ),
    (
        " a une ligne par paramètre, donc au plus autant de directions que de paramètres, quelle que soit la note.",
        " has one row per parameter, yielding at most as many directions as parameters regardless of the note.",
    ),
    (
        "Une part du vega se concentre là où la note est la plus sensible à la vol, près de la barrière KI.",
        "Part of the vega concentrates where the note is most vol-sensitive, near the KI barrier.",
    ),
    (
        "Une part du vega se concentre là où la note est la plus sensible à la vol.",
        "Part of the vega concentrates where the note is most vol-sensitive.",
    ),
    (
        "Ici, le calcul ne montre pas de déplacement net du vega par strike.",
        "Here, the calculation shows no clear shift in vega by strike.",
    ),
    (
        "Ici, le calcul déplace le vega par strike vers des strikes plus hauts.",
        "Here, the calculation shifts vega toward higher strikes.",
    ),
    (
        "Ici, le calcul déplace le vega par strike vers des strikes plus bas.",
        "Here, the calculation shifts vega toward lower strikes.",
    ),
    (
        "Les strikes bas portent plus de vol, surtout aux courtes échéances (le skew). GBM n’en voit qu’un plan plat à σ = ",
        "Low strikes carry higher vol, especially at short maturities (the skew). GBM sees only a flat plane at σ = ",
    ),
    (" : ni skew ni structure par terme.", ": neither skew nor term structure."),
    # --- Couvrir readings, challenge, frontier, DEK, rebalancing ---
    (
        "**Défi.** Couvrez la note à la main. Chaque critère se vérifie en direct.",
        "**Challenge.** Hedge the note manually. Each criterion updates live.",
    ),
    (
        ":green[**Défi relevé.**] Le Backtester rejoue votre book.",
        ":green[**Challenge passed.**] The Backtest tab replays your book.",
    ),
    (
        ":green[**Défi relevé.**] Le Backtester évalue votre book.",
        ":green[**Challenge passed.**] The Backtest tab evaluates your book.",
    ),
    (
        " Aucun de ces poids ne remplit les trois critères. L’optimiseur pénalise le coût sans le plafonner, et un book construit à la main peut faire mieux.",
        " None of these weights satisfies all three criteria. The optimizer penalizes cost without hard-capping it, so a hand-built book can beat it.",
    ),
    (
        "Appariement des buckets : moindres carrés bornés sur les buckets de vega de la note, puis le sous-jacent neutralise le delta. Variance minimale : régression du payoff de la note sur ceux des vanilles et du sous-jacent, sur ",
        "Bucket matching: constrained least squares on the note's vega buckets, with the underlying neutralizing delta. Minimum variance: regression of the note's payoff on vanillas and underlying across ",
    ),
    (
        "Bucket matching : moindres carrés bornés sur les buckets de vega de la note, puis le sous-jacent neutralise le delta. Variance minimale : régression du payoff de la note sur ceux des vanilles et du sous-jacent, sur ",
        "Bucket matching: constrained least squares on the note's vega buckets, with the underlying neutralizing delta. Minimum variance: regression of the note's payoff on vanillas and underlying across ",
    ),
    (
        " trajectoires d’une graine dédiée. Construction manuelle : vous choisissez les vanilles et leurs quantités.",
        " paths from a dedicated seed. Manual build: pick vanillas and quantities yourself.",
    ),
    (
        "Appariement des buckets seulement. Pénalité quadratique sur le coût total en demi-fourchette, (Σ h·|q| / (",
        "Bucket matching only. Quadratic penalty on total half-spread cost, (Σ h·|q| / (",
    ),
    (
        "Bucket matching seulement. Pénalité quadratique sur le coût total en demi-spread bid-ask, (Σ h·|q| / (",
        "Bucket matching only. Quadratic penalty on total half-spread cost, (Σ h·|q| / (",
    ),
    (
        "·‖t‖₁))². À 1, une couverture dont le coût égale le P&L de la note pour un choc de 3 points de vol pèse autant que ne pas couvrir.",
        "·‖t‖₁))². At 1, a hedge costing as much as the note's P&L for a 3-vol-point shock is penalized as heavily as leaving the note unhedged.",
    ),
    (
        "Vega par point de vol, en % du nominal, en ",
        "Vega per vol point, in % of notional, in ",
    ),
    (
        ". En mode manuel, les étapes suivent l’ordre d’ajout de vos positions.",
        ". In manual mode, steps follow the order in which you added positions.",
    ),
    (
        ". En mode optimiseur, les positions sont classées par réduction marginale décroissante du résiduel.",
        ". In optimizer mode, positions are ordered by decreasing marginal residual reduction.",
    ),
    (
        "L’optimiseur appaire les buckets de vega sous contrainte de coût et de plafond.",
        "The optimizer matches vega buckets under cost and option-count constraints.",
    ),
    (
        "L’optimiseur calibre les buckets de vega sous contrainte de coût et de plafond.",
        "The optimizer matches vega buckets under cost and option-count constraints.",
    ),
    (
        "La régression ajuste les vanilles et le sous-jacent pour minimiser la variance du P&L.",
        "Regression fits vanillas and underlying to minimize P&L variance.",
    ),
    ("étape ", "step "),
    ("variation ", "change "),
    (" · coût ", " · cost "),
    (" du vega initial", " of initial vega"),
    ("coût %{x:.3f}", "cost %{x:.3f}"),
    ("Étape : ", "Step: "),
    ("PDF, section 3, « Atelier de couverture »", 'PDF, Section 3, "Hedging Workshop"'),
    (
        ". Le résiduel est ce que la couverture ne reproduit pas.",
        ". The residual is what the hedge fails to replicate.",
    ),
    (
        " En variance minimale, la régression vise le P&L, pas les buckets, et Backtester l’évalue hors échantillon.",
        " Under minimum variance, the regression targets P&L rather than buckets, and Backtest evaluates it out of sample.",
    ),
    (
        "En % du nominal. Quantités du desk, quel que soit le point de vue : > 0 = achat. Valeur du book au mid ",
        "In % of notional. Desk quantities regardless of point of view: > 0 = buy. Book mid value ",
    ),
    (
        " : vanilles et sous-jacent ne reproduisent que la partie optionnelle, pas le zéro-coupon.",
        ": vanillas and underlying only replicate the optionality, not the zero-coupon bond.",
    ),
    ("Doubler le poids du coût, de ", "Doubling the cost weight, from "),
    (
        "laisse le coût de mise en place inchangé. L’optimiseur échange du résidu contre des positions moins coûteuses. Ici aucune cotation moins chère ne retire assez de vega pour changer le book.",
        "leaves set-up cost unchanged. The optimizer trades residual risk for cheaper quotes; here no cheaper quote removes enough vega to alter the book.",
    ),
    (
        "fait baisser le coût de mise en place, de ",
        "lowers set-up cost, from ",
    ),
    (
        ". L’optimiseur échange du résidu contre des positions moins coûteuses. Un coût qui pèse plus lui fait accepter plus de résidu pour payer moins de demi-fourchette.",
        ". The optimizer trades residual risk for cheaper positions: a heavier cost penalty makes it accept more residual to pay less half-spread.",
    ),
    (
        ". L’optimiseur échange du résidu contre des positions moins coûteuses. Un coût qui pèse plus lui fait accepter plus de résidu pour payer moins de demi-spread.",
        ". The optimizer trades residual risk for cheaper positions: a heavier cost penalty makes it accept more residual to pay less half-spread.",
    ),
    (
        "fait monter le coût de mise en place, de ",
        "raises set-up cost, from ",
    ),
    (
        ". L’optimiseur échange du résidu contre des positions moins coûteuses. Sous le plafond d’options, il choisit aussi quelles cotations garder. En changeant de jeu d’options, le book peut coûter un peu plus que le précédent.",
        ". The optimizer trades residual risk for cheaper positions. Under the option cap, it also chooses which quotes to keep; switching subsets can slightly raise total cost.",
    ),
    ("le coût baisse", "cost drops"),
    ("le coût remonte", "cost rises"),
    ("le coût ne bouge pas", "cost stays flat"),
    ("la couverture en retire ", "the hedge removes "),
    (" et change son signe.", " and flips its sign."),
    ("le résiduel y dépasse la note de ", "the residual exceeds the note by "),
    ("avec l’entrée du ", "with the entry of "),
    ("à l’élagage du book", "upon pruning the book"),
    ("en ajustant les quantités, sans nouvelle option", "by adjusting quantities, with no new option"),
    ("quantités ajustées", "quantities adjusted"),
    ("autre(s)", "other(s)"),
    (
        "L’erreur maximale ne diminue pas avec n : au coin (B, T), le put vanille vaut K − B = ",
        "Peak error does not shrink with n: at corner (B, T), the vanilla put equals K - B = ",
    ),
    (
        " et le knock-out zéro. Ajouter des puts rétrécit seulement l’intervalle fautif, de largeur T / n.",
        " while the knock-out is zero. Adding puts only narrows the offending interval of width T / n.",
    ),
    ("Put down-and-in K = ", "Down-and-in put K = "),
    ("barrière KI de la note", "note's KI barrier"),
    ("barrière illustrative", "illustrative barrier"),
    (
        ". Une bande de puts de strike B annule le put knock-out sur la barrière.",
        ". A strip of puts struck at B cancels the knock-out put along the barrier.",
    ),
    ("Prix exact ", "Exact price "),
    ("Call 1 yr à la monnaie, vol ", "1-year ATM call, vol "),
    ("Call 1 an à la monnaie, vol ", "1-year ATM call, vol "),
    (", coût de ", ", cost of "),
    (" par transaction. Écart type en % de la prime.", " per trade. Std dev in % of premium."),
    # --- Backtester readings, stress, matrix, replay ---
    ("La note vendue seule, sans couverture.", "Short note alone, without hedge."),
    (
        "Note vendue plus la couverture de « Couvrir », vanilles tenues jusqu’à leur échéance. C’est le book couvert de l’histogramme.",
        'Short note plus the "Hedge" book, vanillas held to expiry. This is the hedged book shown in the histogram.',
    ),
    (
        "Le même book, vanilles revendues au rappel de la note.",
        "Same book, with vanillas unwound when the note is called.",
    ),
    (
        "Tenu et débouclé coïncident (VaR 99 % de ",
        "Held and unwound books coincide (99% VaR of ",
    ),
    (") : aucun rappel ne les sépare sur cette note.", "): no early call separates them on this note."),
    (
        "Déboucler les vanilles au rappel divise la VaR 99 % par ",
        "Unwinding vanillas at call divides 99% VaR by ",
    ),
    (
        "Déboucler les vanilles au rappel alourdit la VaR 99 %, de ",
        "Unwinding vanillas at call increases 99% VaR, from ",
    ),
    (
        "Tenu ou débouclé au rappel, la VaR 99 % reste près de ",
        "Held or unwound at call, 99% VaR stays near ",
    ),
    (" : le débouclage ne change presque rien ici.", ": unwinding barely changes tail risk here."),
    (
        " Mais la couverture vega statique reste plus risquée en queue que la note seule (",
        " Still, the static vega hedge remains riskier in the tail than the bare note (",
    ),
    (
        " La couverture vega statique reste plus risquée en queue que la note seule (",
        " The static vega hedge remains riskier in the tail than the bare note (",
    ),
    ("), faute de delta rebalancé.", "), lacking dynamic delta rebalancing."),
    ("% nominal (MTM t)", "% notional (MTM t)"),
    ("% nominal (PV t = 0)", "% notional (PV t = 0)"),
    (
        "L’appariement local à t = 0 (buckets de vega et delta figés) laisse un décalage d’échéance et de convexité sans rebalancement.",
        "Local matching at t = 0 (fixed-parameter bucket vega and delta) leaves a maturity and convexity mismatch without rebalancing.",
    ),
    (
        "Le matching local à t = 0 (buckets de vega et delta figés) laisse un décalage d’échéance et de convexité sans rebalancement.",
        "Local matching at t = 0 (fixed-parameter bucket vega and delta) leaves a maturity and convexity mismatch without rebalancing.",
    ),
    (
        "Testez le mode « Variance minimale » ou le rebalancement en delta ci-dessous pour comparer.",
        'Try "Minimum variance" mode or delta rebalancing below to compare.',
    ),
    (
        "Testez le mode « Variance minimale » ou le delta hedging ci-dessous pour comparer.",
        'Try "Minimum variance" mode or delta hedging below to compare.',
    ),
    (
        "Comparez avec le rebalancement en delta ci-dessous.",
        "Compare with delta rebalancing below.",
    ),
    (
        "Comparez avec le delta hedging ci-dessous.",
        "Compare with delta hedging below.",
    ),
    (
        " La couverture statique allège aussi la queue de la note seule (",
        " The static hedge also lightens the bare note's tail (",
    ),
    (
        " La couverture statique allège la queue de la note seule (",
        " The static hedge lightens the bare note's tail (",
    ),
    ("à 99 %, le book couvert ne perd pas.", "at 99%, the hedged book does not lose."),
    ("1 trajectoire sur 100 perd plus de ", "1 path in 100 loses more than "),
    (
        " La section « Trajectoires rappelées ou non », plus bas, cherche d’où vient cette queue.",
        ' The "Called vs. non-called paths" section below investigates where this tail comes from.',
    ),
    (
        "La note s’éteint au rappel, les vanilles non. Le desk garde une position nue jusqu’à leur échéance, et cette position ajoute du risque.",
        "The note dies at autocall, but the vanillas do not. The desk holds a naked position until their expiry, adding risk.",
    ),
    (
        "La note prend fin au rappel, les vanilles non. Le desk garde une position nue jusqu’à leur échéance, et cette position ajoute du risque.",
        "The note ends at autocall, but the vanillas do not. The desk holds an unhedged position until their expiry, adding risk.",
    ),
    (
        "La note prend fin au rappel, les vanilles non. Le desk garde une position non hedgée jusqu’à leur échéance, et cette position ajoute du risque.",
        "The note ends at autocall, but the vanillas do not. The desk holds an unhedged position until their expiry, adding risk.",
    ),
    (
        "La note s’éteint au rappel, les vanilles non. Le desk garde une position nue jusqu’à leur échéance. Ici, le risque que les vanilles retirent avant le rappel l’emporte sur celui qu’elles ajoutent après.",
        "The note dies at autocall, while the vanillas live on. Here, the risk removed before autocall outweighs the naked exposure left afterward.",
    ),
    (
        "La note prend fin au rappel, les vanilles non. Le desk garde une position nue jusqu’à leur échéance. Ici, le risque que les vanilles retirent avant le rappel l’emporte sur celui qu’elles ajoutent après.",
        "The note ends at autocall, while the vanillas remain open. Here, the risk removed before autocall outweighs the unhedged exposure left afterward.",
    ),
    (
        "La note prend fin au rappel, les vanilles non. Le desk garde une position non hedgée jusqu’à leur échéance. Ici, le risque que les vanilles retirent avant le rappel l’emporte sur celui qu’elles ajoutent après.",
        "The note ends at autocall, while the vanillas remain open. Here, the risk removed before autocall outweighs the unhedged exposure left afterward.",
    ),
    (" Écart type sur les trajectoires rappelées : ", " Std dev on called paths: "),
    (" couvert contre ", " hedged vs. "),
    (" non couvert.", " unhedged."),
    (" Non rappelées : ", " Non-called: "),
    (
        "Rappelées (",
        "Called (",
    ),
    (
        ") : la note s’éteint tôt mais les vanilles survivent, le desk garde une position nue. Écart type ",
        "): the note terminates early while the vanillas survive, leaving the desk naked. Std dev ",
    ),
    (
        " Une couverture statique ne suit pas la durée aléatoire d’une autocallable.",
        " A static hedge cannot match an autocallable's random lifetime.",
    ),
    (
        " : la note s’éteint, les vanilles du book statique restent ouvertes, le P&L du desk dépend désormais du marché seul. Le book rebalancé les revend au rappel, son P&L se fige.",
        ": the note terminates while the static book's vanillas remain open, leaving desk P&L exposed to the market alone. The rebalanced book unwinds them at call, locking in P&L.",
    ),
    (
        " : la note prend fin, les vanilles du book statique restent ouvertes, le P&L du desk dépend désormais du marché seul. Le book rebalancé les revend au rappel, son P&L se fige.",
        ": the note terminates while the static book's vanillas remain open, leaving desk P&L exposed to the market alone. The rebalanced book unwinds them at call, locking in P&L.",
    ),
    (
        " : la note s’éteint, les vanilles du book statique restent ouvertes, le P&amp;L du desk dépend désormais du marché seul. Le book rebalancé les revend au rappel, son P&amp;L se fige.",
        ": the note terminates while the static book's vanillas remain open, leaving desk P&amp;L exposed to the market alone. The rebalanced book unwinds them at call, locking in P&amp;L.",
    ),
    (
        " : l’investisseur porte désormais la baisse du sous-jacent, la note verse ",
        ": the investor now bears the underlying's drop; the note pays ",
    ),
    (
        " du nominal à l’échéance. Sans couverture, le desk vendeur encaisse cette baisse (",
        " of notional at maturity. Unhedged, the short desk collects this drop (",
    ),
    (" à la fin), le book rebalancé finit à ", " at expiry), while the rebalanced book ends at "),
    ("Jusqu’à l’échéance : la note verse ", "Held to maturity: the note pays "),
    (
        ". Le delta rebalancé suit la note pas à pas, le book statique ne la suit qu’en moyenne.",
        ". Dynamic delta rebalancing tracks the note step by step; the static book only matches it on average.",
    ),
    (" et franchit le seuil de rappel : la note est remboursée, le P&L du desk statique vaut alors ", " and crosses the autocall trigger: the note redeems, static desk P&L is "),
    (" et franchit le seuil de rappel : la note est remboursée, le P&amp;L du desk statique vaut alors ", " and crosses the autocall trigger: the note redeems, static desk P&amp;L is "),
    (", celui du book rebalancé ", ", and the rebalanced book is at "),
    (", le spot touche ", ", spot touches "),
    (", sous la barrière KI de ", ", below the KI barrier of "),
    (" : la note vaut alors ", ": the note is then worth "),
    (" du nominal, le P&L du desk non couvert ", " of notional, unhedged desk P&L "),
    (" du nominal, le P&amp;L du desk non couvert ", " of notional, unhedged desk P&amp;L "),
    (", le statique ", ", static "),
    (", le rebalancé ", ", rebalanced "),
    ("À l’échéance (", "At maturity ("),
    ("), le spot vaut ", "), spot is "),
    (" : la note verse ", ": the note pays "),
    (" du nominal, le P&L du desk statique vaut ", " of notional, static desk P&L is "),
    (" du nominal, le P&amp;L du desk statique vaut ", " of notional, static desk P&amp;L is "),
    (
        "Sur toute la grille, le book couvert ne perd pas : la couverture compense la note, même aux bords. Le gain n’est pas garanti pour autant, il dépend du modèle de repricing.",
        "Across the entire grid, the hedged book never loses: the hedge offsets the note even at the edges. Gains are not guaranteed, however—they depend on the repricing model.",
    ),
    (
        "Près de l’origine, la surface reste plate : la couverture compense les petits chocs. Elle tombe là où la couverture casse : les grands sauts du spot, où la note est non linéaire (barrière, rappel), et les chocs de vol que les vanilles ne suivent pas.",
        "Near the origin the surface stays flat as the hedge offsets small shocks. It drops where the hedge breaks: large spot jumps (barrier and autocall nonlinearity) and vol shocks the vanillas cannot track.",
    ),
    (
        "Le book perd déjà sur de petits chocs : la couverture ne neutralise pas le voisinage de l’origine, et les bords ne perdent pas beaucoup plus. C’est une couverture à revoir avant de regarder les grands chocs.",
        "The book already loses on small shocks: the hedge fails to neutralize the neighborhood of the origin, and the edges lose little more. Revisit the hedge before assessing tail shocks.",
    ),
    (
        " Chaque ligne et chaque colonne passant par zéro est un choc seul du graphique ci-dessus.",
        " Each row and column through zero corresponds to a single-factor shock in the chart above.",
    ),
    ("Repricing instantané à t = 0 sous ", "Instantaneous repricing at t = 0 under "),
    (
        ", en % du nominal. Net = −Δ note + Δ couverture : positif, le desk gagne. ",
        ", in % of notional. Net = -Δ note + Δ hedge: positive means a desk gain. ",
    ),
    (
        "Sous GBM, la vol plate ne voit pas le skew : Δ note nul.",
        "Under GBM, flat vol ignores skew: Δ note is zero.",
    ),
    (
        ", pas de choc de pente : il ne se traduit qu’en paramètres de GBM ou de Heston.",
        ", no skew slope shock: it only maps onto GBM or Heston parameters.",
    ),
    ("Sous Heston, la pente passe par ρ, de ", "Under Heston, slope maps via ρ, from "),
    (", ρ borné à ±", ", ρ capped at ±"),
    (", atteint ici.", ", hit here."),
    (
        "Lire par colonne : dans un monde donné (modèle de rejeu), la diagonale est la couverture construite avec le bon modèle. ",
        "Read by column: in a given world (replay model), the diagonal is the hedge built with the right model. ",
    ),
    (
        "Appariement des buckets : chaque modèle couvre ses propres buckets de vega.",
        "Bucket matching: each model hedges its own vega buckets.",
    ),
    (
        "Variance minimale : ajustée sur une graine, évaluée hors échantillon sur une autre.",
        "Minimum variance: fitted on one seed, evaluated out of sample on another.",
    ),
    (
        " Couvertures aux réglages par défaut, écart type en % du nominal.",
        " Default hedge settings; std dev in % of notional.",
    ),
    (
        "Une couverture calibrée dans un monde rate les dynamiques de l’autre : GBM ignore le skew et la vol de vol que Heston rejoue.",
        "A hedge calibrated in one world misses the other's dynamics: GBM ignores the skew and vol-of-vol that Heston replays.",
    ),
    (
        "Un hedge calibré dans un modèle rate les dynamiques de l’autre : GBM ignore le skew et la vol de vol que Heston capture.",
        "A hedge calibrated in one model misses the other's dynamics: GBM ignores the skew and vol-of-vol that Heston captures.",
    ),
    (
        "Une couverture calibrée dans un monde rate les dynamiques des autres : la couverture construite avec le bon modèle l’emporte ",
        "A hedge calibrated in one world misses the dynamics of others: the correctly specified hedge wins ",
    ),
    ("dans aucun monde", "in no world"),
    ("Un seul modèle choisi : la couverture ", "Single model selected: the "),
    ("Un seul modèle choisi : le hedge ", "Single model selected: the "),
    (" rejouée dans son propre monde a un écart type de ", " hedge replayed in its own world has std dev "),
    (" backtesté dans son propre marché a un écart type de ", " hedge backtested in its own market has std dev "),
    (" du nominal, sans autre couverture à comparer.", " of notional, with no other hedge to compare."),
    (" du nominal, sans autre hedge à comparer.", " of notional, with no other hedge to compare."),
    ("Dans le monde ", "In the "),
    ("Sur cette note, la couverture GBM l’emporte pourtant : ", "On this note, the GBM hedge wins nonetheless: "),
    (" l’emporte pourtant : ", " wins nonetheless: "),
    ("écart type ", "std dev "),
    (" pour la couverture ", " for the "),
    ("Le risque de modèle ne joue pas toujours dans le sens attendu.", "Model risk does not always act in the expected direction."),
    (
        "Prix au taux sans risque : le coût de réplication du desk, sans le financement de l’émetteur (voir Structurer).",
        "Risk-free price: the desk's replication cost, excluding issuer funding (see Structure).",
    ),
    # --- Deep dive expander titles ---
    ("vega par strike avant et après le choc", "vega by strike before and after shock"),
    ("méthodes numériques, AAD contre différences finies", "numerical methods, AAD vs. finite differences"),
    ("surface de volatilité implicite du marché", "market implied volatility surface"),
    ("frontière coût contre résidu", "cost vs. residual frontier"),
    ("réplication statique d’une barrière (DEK)", "static barrier replication (DEK)"),
    ("delta-hedge dynamique", "dynamic delta hedging"),
    ("tableau de risque et termes de la moyenne", "risk table and mean decomposition"),
    ("stress instantané du book et grille spot × vol", "instantaneous book stress and spot × vol grid"),
    ("matrice de risque de modèle", "model-risk matrix"),
    # --- Hover templates & short labels ---
    ("erreur type ", "std error "),
    ("erreur type", "std error"),
    ("Δ Prix :", "Δ Price:"),
    ("Δ Prix", "Δ Price"),
    ("Écart =", "Spread ="),
    ("Rouge = perte du desk.", "Red = desk loss."),
    ("Saut : ", "Jump: "),
    ("Saut :", "Jump:"),
    (
        "En barrière européenne (évaluée uniquement à l’échéance), l’écart reste marqué de part et d’autre de la barrière KI, puis s’efface aux extrêmes où le remboursement devient certain ou linéaire.",
        "With a European barrier (checked at maturity only), the spread stays pronounced on both sides of the KI barrier, then fades at the extremes where redemption becomes certain or linear.",
    ),
    (
        "L’écart forme un relief autour de la barrière KI (crête juste au bord, vallée plus haut). Sous celle-ci en suivi continu, la barrière s’efface au profit d’un put ATM vendu à 100 %, dont le risque de modèle ne s’éteint vraiment que très bas ou près de l’échéance.",
        "The spread forms a ridge around the KI barrier (peak right at the edge, valley higher up). Below it under continuous monitoring, the barrier turns into a short ATM put at 100%, whose model risk only fades deep below the barrier or near maturity.",
    ),
    (
        "En barrière européenne à l’échéance, les crêtes longent les barrières KI et coupon sans s’éteindre immédiatement sous la KI en cours de vie, puis la surface s’aplatit au-dessus du rappel anticipé.",
        "With a European maturity barrier, ridges run along the KI and coupon barriers without immediately vanishing below KI mid-life, then the surface flattens above the autocall trigger.",
    ),
    (
        " Cette note ne vend pas de put bas. L’investisseur achète un call acheté, dont le prix dépend de la vol au-dessus du spot et de sa structure par terme plus que du skew.",
        " This note does not sell a downside put. The investor buys a long call whose price depends on upside volatility and its term structure rather than skew.",
    ),
    (
        ", rend le put bas plus cher qu’une vol plate à la monnaie. L’investisseur vend ce put KI à maturité, il en porte donc le coût.",
        ", makes the downside put more expensive than flat ATM vol. The investor sells this maturity-barrier KI put and therefore bears its cost.",
    ),
    (
        ", rend le put bas plus cher qu’une vol plate ATM. L’investisseur vend ce put KI à maturité, il en porte donc le coût.",
        ", makes the downside put more expensive than flat ATM vol. The investor sells this maturity-barrier KI put and therefore bears its cost.",
    ),
    (
        " Le skew rend le put bas plus cher qu’une vol plate à la monnaie. L’investisseur vend ce put KI à maturité, il en porte donc le coût.",
        " Skew makes the downside put more expensive than flat ATM vol. The investor sells this maturity-barrier KI put and therefore bears its cost.",
    ),
    (
        " Le skew rend le put bas plus cher qu’une vol plate ATM. L’investisseur vend ce put KI à maturité, il en porte donc le coût.",
        " Skew makes the downside put more expensive than flat ATM vol. The investor sells this maturity-barrier KI put and therefore bears its cost.",
    ),
    (
        "l’indice finit à ou sous la barrière de ",
        "the index ends at or below the ",
    ),
    (
        " à l’échéance.",
        " barrier at maturity.",
    ),
    (
        "l’indice passe sous la barrière de ",
        "the index drops below the ",
    ),
    (
        " à une date d’observation et finit sous son niveau initial.",
        " barrier on an observation date and ends below its initial level.",
    ),
    ("Plafonné", "Capped"),
    ("construit sous ", "built under "),
    (", rejoué sous ", ", replayed under "),
    (", backtesté sous ", ", backtested under "),
    (" Ajustée sur la graine ", " Fitted on seed "),
    (", backtestée sur une autre graine.", ", backtested on a separate seed."),
    ("Observation à ", "Observation at "),
    ("Rappel à ", "Autocall at "),
    ("rappel à ", "called at "),
    ("niveau ", "level "),
    ("reçu ", "received "),
    ("% du nominal reçus", "% of notional received"),
    ("poids du coût ", "cost weight "),
    ("écart au delta analytique", "deviation from analytic delta"),
    ("intervalle ", "interval "),
    ("itération ", "iteration "),
    ("strike ", "strike "),
    ("P&L près de ", "P&L near "),
    ("P&amp;L près de ", "P&amp;L near "),
    ("des trajectoires", "of paths"),
    ("de la note", "of note"),
    ("de la prime", "of premium"),
    ("du spot", "of spot"),
    ("du nominal", "of notional"),
    ("du fixing", "of fixing"),
    ("Rappel : nominal remboursé", "Autocall: par repaid"),
    ("Coupon payé : ", "Coupon paid: "),
    ("Rendement ", "Return "),
    ("Saut =", "Jump ="),
    ("Rappel =", "Autocall ="),
    ("Marge =", "Margin ="),
    ("Plafond =", "Cap ="),
    ("Valeur =", "Value ="),
    ("Rappel (%)", "Autocall (%)"),
    ("Marge (%)", "Margin (%)"),
    ("Plafond (%)", "Cap (%)"),
    ("Valeur (%)", "Value (%)"),
    ("valeur is ", "value is "),
    ("Barrière KI (%)", "KI barrier (%)"),
    ("Barrière KI =", "KI barrier ="),
    ("écart type, non couvert", "std dev, unhedged"),
    ("écart type, couvert", "std dev, hedged"),
    (", statique débouclé au rappel", ", static unwound at call"),
    (", statique tenu", ", static held"),
    (", non couvert", ", unhedged"),
    # --- Theory references & PDF section names ---
    ("Références du PDF (bibliographie, section 6) : ", "PDF references (bibliography, section 6): "),
    ("Giles et Glasserman (2006)", "Giles & Glasserman (2006)"),
    ("Derman, Ergener et Kani (1995)", "Derman, Ergener & Kani (1995)"),
    ("Breeden et Litzenberger (1978)", "Breeden & Litzenberger (1978)"),
    ("Carr et Madan (1999)", "Carr & Madan (1999)"),
    ("Castagna et Mercurio (2007)", "Castagna & Mercurio (2007)"),
    ("« Atelier de structuration »", '"Structuring Workshop"'),
    ("« Atelier de couverture »", '"Hedging Workshop"'),
    ("« Backtest et risque »", '"Backtest & Risk"'),
    # --- Reusable short terms (safe, multi-word or unambiguous) ---
    ("Barrière KI", "KI barrier"),
    ("Seuil de rappel", "Autocall trigger"),
    ("Seuil de coupon", "Coupon barrier"),
    ("Marge émetteur", "Issuer margin"),
    ("Coupon équitable", "Fair coupon"),
    ("Valeur estimée", "Estimated value"),
    ("Rappel anticipé", "Early call"),
    ("Barrière intacte", "Barrier intact"),
    ("Pair à l’échéance", "Par at maturity"),
    ("Pair à l'échéance", "Par at maturity"),
    ("Touchée, capital rendu", "Touched, par returned"),
    ("Perte en capital", "Capital loss"),
    ("Perte couverte", "Covered loss"),
    ("Capital protégé", "Capital protected"),
    ("Hausse partagée", "Shared upside"),
    ("Hausse plafonnée", "Capped upside"),
    ("statique débouclé au rappel", "static unwound at call"),
    ("statique tenu", "static held"),
    ("non couvert", "unhedged"),
    ("cpn mém.", "mem. cpn"),
    ("Produit européen sans barrière activante : les Greeks reflètent le call spread entre 100 % et le plafond.",
     "European product with no knock-in barrier: Greeks reflect the call spread between 100% and the cap."),
    ("Même note sans le plafond : le gamma et le vega restent de même signe partout, sans retournement à la hausse.",
     "Same note without the cap: gamma and vega keep one sign everywhere with no upside flip."),
    ("Produit européen sans barrière activante ni plafond : les Greeks sont ceux d’un call à la monnaie porté par la participation.",
     "European product with no barrier or cap: Greeks are those of an ATM call scaled by participation."),
    ("Produit européen sans barrière activante ni plafond : les Greeks sont ceux d’un call ATM porté par la participation.",
     "European product with no barrier or cap: Greeks are those of an ATM call scaled by participation."),
    ("Barrière observée uniquement à maturité : aucun état « déjà touchée » n’existe avant l’échéance.",
     "Barrier checked at maturity only: no 'already hit' state exists before expiry."),
    ("Put activant (down-and-in) encore intact : la falaise, le pic de gamma et l’inversion de vega se concentrent sur la barrière.",
     "Down-and-in put still intact: the cliff, gamma spike, and vega sign flip gather around the barrier."),
    ("Put activant (down-and-in) encore intact : la discontinuité, le pic de gamma et l’inversion de vega se concentrent sur la barrière.",
     "Down-and-in put still intact: the discontinuity, gamma spike, and vega sign flip gather around the barrier."),
    ("Barrière déjà franchie : la note dégénère en put vanille à la monnaie (100 %), la falaise sur la barrière disparaît.",
     "Barrier already breached: the note collapses into an ATM vanilla put (100%), and the barrier cliff vanishes."),
    ("Barrière déjà franchie : la note dégénère en put vanille ATM (100 %), la discontinuité sur la barrière disparaît.",
     "Barrier already breached: the note collapses into an ATM vanilla put (100%), and the barrier discontinuity vanishes."),
    ("Barrière KI vérifiée uniquement à maturité : les Greeks combinent l’effet rappel, les coupons et la barrière finale.",
     "KI barrier checked at maturity only: Greeks combine autocall, coupons, and the terminal barrier."),
    ("Note vivante et barrière KI intacte : double non-linéarité entre la falaise KI en bas et le rappel anticipé en haut.",
     "Live note with intact KI barrier: dual non-linearity between the downside KI cliff and upside autocall."),
    ("Note active et barrière KI intacte : double non-linéarité entre la discontinuité KI en bas et le rappel anticipé en haut.",
     "Active note with intact KI barrier: dual non-linearity between the downside KI discontinuity and upside autocall."),
    ("Barrière KI déjà franchie : la protection conditionnelle disparaît et laisse un put vanille à 100 %, couplé aux coupons et au rappel.",
     "KI barrier already hit: conditional protection vanishes, leaving an ATM put at 100% plus coupons and autocall."),
    ("La pente selon Δσ montre le vanna (sensibilité du delta à la volatilité), et la lecture dans le temps révèle le charm.",
     "The slope along Δσ reveals vanna (delta sensitivity to volatility), and time playback reveals charm."),
    ("Quand t s’approche des dates d’observation puis de l’échéance, le gamma se concentre en crêtes étroites autour des seuils critiques.",
     "As t approaches observation dates and maturity, gamma concentrates into sharp ridges around critical levels."),
    ("Observer la surface selon Δσ montre comment le vega se déforme avec le régime de volatilité (volga et bascule du « peak vega »).",
     'Reading the surface along Δσ shows how vega shifts across volatility regimes (volga and the "peak vega" flip).'),
    ("En lançant la lecture, la surface rejoint progressivement le profil de remboursement à l’échéance, et sa courbure donne directement le gamma.",
     "Playing through time morphs the surface toward the terminal payoff, and its curvature directly reflects gamma."),
    ("la période non rappelable maintient la sensibilité au-dessus du seuil de rappel.",
     "the non-call period keeps sensitivity active above the autocall trigger."),
    ("Avant ", "Before "),
    ("Barrière intacte avec jusqu’à ", "Intact barrier with up to "),
    ("Barrière déjà touchée et jusqu’à ", "Already-hit barrier with up to "),
    ("Accumule jusqu’à ", "Accumulates up to "),
    (" en mémoire au fil des dates d’observation : le saut digital au seuil de coupon amplifie delta, gamma et vega.",
     " in memory as observation dates pass: the digital jump at the coupon barrier amplifies delta, gamma, and vega."),
    (" accumulés en mémoire : la sensibilité autour du seuil de coupon est démultipliée.",
     " accumulated in memory: sensitivity around the coupon barrier is amplified."),
    (" en mémoire : exposition actions pleine sur le capital et fort levier digital autour du seuil de coupon.",
     " in memory: full equity exposure on principal plus strong digital leverage around the coupon barrier."),
    ("Les modèles comparés restent très proches sur toute la grille (dispersion maximale sous 0,10 % du nominal). Le risque de modèle demeure marginal sur cette structure.",
     "The compared models stay very close across the whole grid (max dispersion under 0.10% of notional). Model risk remains marginal on this structure."),
    ("Les zones sombres localisent les régimes (spot, maturité restante) où les modèles calibrés sur les mêmes vanilles divergent le plus.",
     "Darker regions pinpoint the (spot, remaining maturity) regimes where models calibrated to the same vanillas diverge the most."),
    ("Sur un capital protégé plafonné, le skew inverse le signe entre le fixing S₀ (call acheté, vallée) et le plafond (call vendu, crête), avant de s’aplatir aux extrêmes.",
     "On a capped capital-protected note, skew flips the sign between the S₀ fixing (long call, valley) and the cap (short call, ridge), before flattening at the extremes."),
    ("Sans barrière ni plafond, l’écart reste concentré près du fixing S₀ où la convexité du call culmine, puis s’efface quand la note devient linéaire.",
     "With no barrier or cap, the spread stays concentrated near the S₀ fixing where call convexity peaks, then fades as the note becomes linear."),
    ("Sans barrière ni plafond, le skew négatif valorise davantage le call à S₀ dès que le spot dépasse le fixing (strike dans la monnaie), et la divergence ne s’éteint que très bas sous S₀ ou près de l’échéance.",
     "With no barrier or cap, negative skew raises the value of the call at S₀ as spot rises above the fixing (in-the-money strike), and the divergence only fades deep below S₀ or close to maturity."),
    ("L’écart forme un relief autour de la barrière KI (crête juste au bord, vallée plus haut) puis s’efface sous celle-ci en suivi continu, où le billet devient linéaire et obéit à la même valeur actualisée sous tous les modèles.",
     "The spread forms a relief around the KI barrier (ridge right at the edge, valley higher up) then vanishes below it under continuous monitoring, where the note becomes linear and shares the same discounted value across all models."),
    ("Les crêtes longent les barrières KI et coupon (où un rebond ou un régime calme change l’issue), puis la surface s’aplatit sous la KI et au-dessus du rappel anticipé.",
     "Ridges run along the KI and coupon barriers (where a rebound or calm regime flips the outcome), then the surface flattens below KI and above the autocall trigger."),
    ("Les crêtes longent les barrières KI et coupon (où un rebond ou un régime calme change l’issue). Sous la KI, la note conserve un put ATM vendu, les coupons et le rappel, et le relief ne s’aplatit vraiment qu’au-dessus du rappel anticipé ou près de l’échéance.",
     "Ridges run along the KI and coupon barriers (where a rebound or calm regime flips the outcome). Below KI, the note still carries a short ATM put, coupons, and autocall, so the surface only truly flattens above the autocall trigger or close to maturity."),
    # --- Targeted 3D scenario-Greek insights & comparative readings ---
    ("Sans plafond, le delta du desk descend de façon monotone de 0 vers ",
     "Without a cap, desk delta falls monotonically from 0 toward "),
    ("Sans plafond, le delta monte de façon monotone de 0 vers ",
     "Without a cap, delta rises monotonically from 0 toward "),
    (" au-dessus du fixing 100 %.", " above the 100% fixing."),
    ("Call nu à la monnaie : le gamma garde un seul signe partout et culmine autour de 100 %.",
     "Naked ATM call: gamma keeps a single sign everywhere and peaks around 100%."),
    ("Call ATM : le gamma garde un seul signe partout et culmine autour de 100 %.",
     "ATM call: gamma keeps a single sign everywhere and peaks around 100%."),
    ("Sans call vendu en haut, le vega garde un seul signe (négatif pour le desk) sur tout le spot, avec un extremum près du fixing 100 %.",
     "With no short call at the top, vega keeps a single sign (negative for the desk) across all spots, peaking near the 100% fixing."),
    ("Sans call vendu en haut, le vega garde un seul signe (positif pour l’investisseur) sur tout le spot, avec un extremum près du fixing 100 %.",
     "With no short call at the top, vega keeps a single sign (positive for the investor) across all spots, peaking near the 100% fixing."),
    ("Sans call vendu en haut, le vega reste de même signe sur tout le spot, avec un maximum près du fixing 100 %.",
     "With no short call at the top, vega keeps one sign across all spots, peaking near the 100% fixing."),
    ("Sous 100 %, la protection actualisée forme un plancher. Au-dessus, la valeur progresse sans borne avec la participation.",
     "Below 100%, discounted protection forms a floor. Above, value rises without bound at the participation rate."),
    ("Call spread 100 % / ", "Call spread 100% / "),
    (" : le delta du desk se creuse entre le fixing et le plafond, puis revient vers 0 au-dessus de ",
     ": desk delta deepens between the fixing and the cap, then returns toward 0 above "),
    (" : le delta culmine entre le fixing et le plafond, puis retombe vers 0 au-dessus de ",
     ": delta peaks between the fixing and the cap, then drops back toward 0 above "),
    ("Le call vendu au plafond inverse le signe du gamma du desk entre 100 % (gamma négatif, call vendu) et ",
     "The short call at the cap flips desk gamma sign between 100% (negative gamma, short call) and "),
    (" (gamma positif, call racheté).", " (positive gamma, long call)."),
    ("Le call vendu au plafond inverse le signe du gamma entre 100 % (convexité acheteuse) et ",
     "The short call at the cap flips gamma sign between 100% (long convexity) and "),
    (" (convexité vendeuse).", " (short convexity)."),
    ("Le vega change de signe à mi-chemin entre 100 % et le plafond ",
     "Vega flips sign midway between 100% and the cap "),
    (" sous l’effet du call vendu.", " due to the short call."),
    ("La valeur est encadrée par le plancher de protection sous 100 % et le remboursement plafonné au-dessus de ",
     "Value is bounded by the protection floor below 100% and the capped redemption above "),
    ("Barrière KI déjà franchie : la note équivaut à un put vanille à 100 % et le delta reste borné entre 0 et 1 en valeur absolue.",
     "KI barrier already breached: the note collapses into a 100% vanilla put and |delta| stays bounded between 0 and 1."),
    ("Barrière KI européenne (échéance) : le delta se creuse fortement autour de ",
     "European KI barrier (maturity): delta deepens sharply around "),
    ("Barrière KI européenne (échéance) : le delta se raidit fortement autour de ",
     "European KI barrier (maturity): delta steepens sharply around "),
    (", car seul le niveau final détermine l’exercice du put.",
     ", because only the final fixing determines put exercise."),
    (" car la hausse de volatilité modifie directement la probabilité de finir sous la barrière.",
     " because higher volatility directly changes the probability of finishing below the barrier."),
    (" sépare le remboursement au pair au-dessus de la barrière de l’exposition pleine au sous-jacent à l’échéance.",
     " separates par redemption above the barrier from full underlying exposure at maturity."),
    ("La falaise en ", "The cliff at "),
    ("La discontinuité en ", "The discontinuity at "),
    (" a disparu. Le gamma devient lisse, de signe constant, centré sur la monnaie (100 %).",
     " has vanished. Gamma turns smooth, single-signed, and centered at the money (100%)."),
    (" a disparu. Le gamma devient lisse, de signe constant, centré sur ATM (100 %).",
     " has vanished. Gamma turns smooth, single-signed, and centered ATM (100%)."),
    ("Put vanille pur : le vega ne change plus de signe et atteint son extremum autour du fixing 100 %.",
     "Pure vanilla put: vega no longer flips sign and peaks around the 100% fixing."),
    ("Sans protection conditionnelle, la valeur suit le sous-jacent sous 100 % et converge vers le pair plus les coupons au-dessus.",
     "Without conditional protection, value tracks the underlying below 100% and converges to par plus coupons above."),
    ("Put down-and-in intact : le delta se creuse fortement juste au-dessus de ",
     "Intact down-and-in put: delta deepens sharply just above "),
    ("Put down-and-in intact : le delta se raidit fortement juste au-dessus de ",
     "Intact down-and-in put: delta steepens sharply just above "),
    (", car un franchissement entraîne une perte immédiate.",
     ", because breaching the barrier triggers an immediate loss."),
    ("Un pic de gamma très aigu se forme sur la barrière ",
     "A very sharp gamma spike forms on the barrier "),
    (" et s’intensifie à l’approche de l’échéance (risque de pin).",
     " and intensifies approaching maturity (pin risk)."),
    ("Le vega atteint un extremum marqué près de ",
     "Vega reaches a marked extremum near "),
    (" car la hausse de volatilité augmente directement la probabilité de franchir la barrière.",
     " because higher volatility directly raises the barrier-breach probability."),
    (" sépare le remboursement au pair au-dessus de la barrière de l’exposition pleine au sous-jacent en dessous.",
     " separates par redemption above the barrier from full underlying exposure below."),
    ("la période non rappelable maintient la sensibilité active au-dessus du seuil de rappel.",
     "the non-call period keeps sensitivity active above the autocall trigger."),
    ("KI déjà touchée : la falaise en ", "KI already hit: the cliff at "),
    ("KI déjà touchée : la discontinuité en ", "KI already hit: the discontinuity at "),
    (" disparaît, le delta s’étale comme un put à 100 % tout en restant sensible au seuil de coupon (",
     " vanishes; delta spreads like a 100% put while remaining sensitive to the coupon barrier ("),
    (") et au rappel (", ") and autocall ("),
    (") et du rappel (", ") and autocall ("),
    ("Sans falaise KI, le gamma reste modéré en bas et se concentre autour du seuil de coupon (",
     "Without the KI cliff, gamma stays moderate below and gathers around the coupon barrier ("),
    ("Sans discontinuité KI, le gamma reste modéré en bas et se concentre autour du seuil de coupon (",
     "Without the KI discontinuity, gamma stays moderate below and gathers around the coupon barrier ("),
    ("Le vega reste dominé par le put vanille activé en bas et s’inverse vers le seuil de rappel (",
     "Vega is dominated by the activated vanilla put below and flips near the autocall trigger ("),
    ("Sous 100 %, la note porte déjà la perte en capital du put vanille, amortie par les coupons payés au-dessus de ",
     "Below 100%, the note already carries the vanilla put principal loss, cushioned by coupons paid above "),
    ("Avec des coupons accumulés en mémoire, le saut digital au seuil de coupon (",
     "With accumulated memory coupons, the digital jump at the coupon barrier ("),
    (") s’ajoute à la falaise KI (", ") compounds the KI cliff ("),
    (") s’ajoute à la discontinuité KI (", ") compounds the KI discontinuity ("),
    (") et amplifie nettement l’amplitude du delta.", ") and markedly amplifies delta magnitude."),
    (") et amplifie nettement le delta.", ") and markedly amplifies delta."),
    ("Les coupons en mémoire créent une seconde crête de gamma très marquée sur ",
     "Memory coupons create a sharp second gamma ridge at "),
    (", en plus du risque de pin sur la barrière KI (", ", on top of pin risk on the KI barrier ("),
    ("L’effet mémoire renforce le levier digital autour de ",
     "The memory effect reinforces digital leverage around "),
    (" et accentue la bascule de signe du vega avec le régime de volatilité.",
     " and sharpens the vega sign flip across volatility regimes."),
    ("Dès que le spot dépasse ", "As soon as spot exceeds "),
    (", les coupons mémorisés sont rattrapés d’un bloc, ce qui rehausse brutalement la surface.",
     ", unpaid memory coupons are paid at once, lifting the surface sharply."),
    ("Capital déjà exposé (KI touchée) et coupons en mémoire : le delta combine l’exposition actions du put à 100 % et le fort saut digital autour de ",
     "Principal already exposed (KI hit) plus memory coupons: delta combines the 100% put equity exposure with the sharp digital jump around "),
    ("La falaise KI est absente, mais les coupons en mémoire produisent une crête de gamma marquée sur le seuil de coupon (",
     "The KI cliff is gone, yet memory coupons create a pronounced gamma ridge on the coupon barrier ("),
    ("La discontinuité KI est absente, mais les coupons en mémoire produisent un pic de gamma marqué sur le seuil de coupon (",
     "The KI discontinuity is gone, yet memory coupons create a pronounced gamma spike on the coupon barrier ("),
    ("Le vega reflète la compétition entre le put vanille activé et l’option digitale de rattrapage des coupons en ",
     "Vega reflects the interplay between the activated vanilla put and the digital memory-coupon catch-up at "),
    ("La valeur réunit la perte en capital sous 100 % et le rattrapage massif de coupons dès que le spot repasse au-dessus de ",
     "Value combines principal loss below 100% with the large coupon catch-up once spot rises back above "),
    ("Double non-linéarité : le delta se creuse près de la barrière KI (",
     "Dual non-linearity: delta deepens near the KI barrier ("),
    ("Double non-linéarité : le delta grimpe près de la barrière KI (",
     "Dual non-linearity: delta climbs near the KI barrier ("),
    (") puis revient vers zéro au-dessus du rappel (", ") then returns toward zero above the call trigger ("),
    (") puis retombe vers zéro au-dessus du rappel (", ") then drops toward zero above the call trigger ("),
    ("aucune option vanille à déboucler au rappel.", "no vanilla option to unwind at call."),
    ("Sans option vanille dans le book, le débouclage au rappel ne change rien.",
     "With no vanilla option in the book, unwinding at call makes no difference."),
    ("La couverture statique laisse la queue inchangée par rapport à la note seule (",
     "The static hedge leaves the tail unchanged vs. the bare note ("),
    ("Les coupes passant par zéro (Δσ = 0 et saut = 0) isolent chacune un choc seul.",
     "Slices through zero (Δσ = 0 and jump = 0) each isolate a single shock."),
    ("Rappel : nominal + coupon ", "Call: notional + coupon "),
    ("KI & cpn ", "KI & cpn "),
    ("KI, coupon & rappel", "KI, coupon & call"),
    ("Coupon & rappel", "Coupon & call"),
    ("Barrière KI (échéance) & rappel", "KI barrier (maturity) & call"),
    ("Barrière KI (échéance) & fixing", "KI barrier (maturity) & fixing"),
    ("(échéance)", "(maturity)"),
    ("Barrière KI & rappel", "KI barrier & call"),
    ("Barrière KI & fixing", "KI barrier & fixing"),
    ("Le losange marque le term sheet actuel.", "The diamond marks the current term sheet."),
    ("ce put KI à maturité", "this maturity KI put"),
    ("un call acheté", "a long call"),
    ("exécutée par le moteur Rust", "run by the Rust engine"),
    ("du temps au tirage Sobol", "of time in Sobol draw"),
    ("ms de tirage Sobol.", "ms in Sobol draw."),
    ("Put européen + digital vendus, barrière ", "Short European + digital put, barrier "),
    ("Choc testé sous ", "Shock tested under "),
    ("un plafond à 140 % (au lieu de sans plafond)", "a 140% cap (instead of uncapped)"),
    ("coût inchangé", "cost unchanged"),
    ("Passer le poids du coût de 0 à ", "Raising cost weight from 0 to "),
    ("Erreur de réplication de ", "Replication error from "),
    (" put sur la barrière", " put on the barrier"),
    ("GBM calibre un plan plat à σ = ", "GBM calibrates a flat surface at σ = "),
    (" pour le pricing, et découpe son vega par intervalle de maturité sans voir le skew en strike.",
     " for pricing, and splits its vega by maturity interval without seeing strike skew."),
    ("Écart max (", "Max gap ("),
    ("Plus grand écart absolu (", "Largest absolute gap ("),
    ("Moyenne de |", "Mean of |"),
    ("Différence (", "Difference ("),
    ("Observation à ", "Observation at "),
    (" (non rappelable)", " (non-callable)"),
    ("l’indice finit à ou sous la barrière de ", "the index closes at or below the "),
    (" à l’échéance.", " barrier at maturity."),
    ("l’indice passe sous la barrière de ", "the index falls below the "),
    (" à une date d’observation et finit sous son niveau initial.", " barrier on an observation date and closes below its initial level."),
    ("La couverture retire ", "Hedge removes "),
    (" du vega", " of vega"),
    ("Vega en vol forward par intervalle, ± 1 erreur type, ", "Forward-vol vega by interval, ± 1 std error, "),
    (" · invest.", " · inv."),
    ("Les crêtes de gamma se forment sur la barrière KI (",
     "Gamma ridges form along the KI barrier ("),
    (") et changent de signe vers le seuil de rappel (", ") and flip sign near the autocall trigger ("),
    (") à l’approche des dates d’observation.", ") approaching observation dates."),
    ("Le vega bascule de signe entre le bas (put KI en ",
     "Vega flips sign between the downside (KI put at "),
    (") et le haut (rappel en ", ") and upside (autocall at "),
    (") autour du régime de « peak vega ».", ') around the "peak vega" regime.'),
    ("La surface combine la falaise KI en ", "The surface combines the KI cliff at "),
    ("La surface combine la discontinuité KI en ", "The surface combines the KI discontinuity at "),
    (", la marche de coupon en ", ", the coupon step at "),
    (" et le plafonnement par rappel anticipé en ", " and early-redemption capping at "),
    ("Comparer « Avec plafond » et « Sans plafond » isole directement le call vendu à ",
     'Comparing "Capped" and "Uncapped" directly isolates the short call at '),
    (" : au-dessus du fixing, il écrase le delta, inverse le signe du gamma et fait basculer le vega.",
     ": above the fixing it flattens delta, flips gamma sign, and reverses vega."),
    ("Passer de « KI intacte » à « KI touchée » efface la falaise sur ",
     'Moving from "KI intact" to "KI hit" erases the cliff at '),
    ("Passer de « KI intacte » à « KI touchée » efface la discontinuité sur ",
     'Moving from "KI intact" to "KI hit" erases the discontinuity at '),
    (" et transforme le put down-and-in en put vanille à 100 %, ce qui lisse fortement les pics près de la barrière (écart mesuré sur le domaine commun S > ",
     " and turns the down-and-in put into a 100% vanilla put, strongly smoothing barrier spikes (difference measured on common domain S > "),
    ("L’ajout des coupons en mémoire amplifie le saut digital autour du seuil de coupon (",
     "Adding memory coupons amplifies the digital jump around the coupon barrier ("),
    (") dès les premières dates d’observation, creusant l’écart sur les sensibilités au voisinage de ce niveau.",
     ") from the earliest observation dates, widening the sensitivity gap near that level."),
    (" scénarios partagent la même grille et les mêmes tirages Monte-Carlo (CRN) : l’écart sur le ",
     " scenarios share the same grid and common random numbers (CRN): the difference in "),
    (" isole l’effet pur du changement d’état de la note.",
     " isolates the pure effect of the note's state transition."),
    ("Valeur 3D · ", "Value 3D · "),
    ("Delta 3D · ", "Delta 3D · "),
    ("Gamma 3D · ", "Gamma 3D · "),
    ("Vega 3D · ", "Vega 3D · "),
    ("KI intacte + mém.", "KI intact + mem."),
    ("KI touchée + mém.", "KI hit + mem."),
    ("Mémoire (", "Memory ("),
    ("KI intacte", "KI intact"),
    ("KI touchée", "KI hit"),
    ("Barrière européenne", "European barrier"),
    ("Avec plafond", "Capped"),
    ("Sans plafond", "Uncapped"),
    ("Note active", "Active note"),
    ("Plafond ", "Cap "),
    ("Rappel ", "Call "),
    ("Cpn ", "Cpn "),
    ("Fixing 100 %", "Fixing 100%"),
    ("Vol marché", "Market vol"),
    ("signe de l’investisseur", "investor sign"),
    ("signe du desk", "desk sign"),
    ("Variable de contrôle", "Control variate"),
    ("variable de contrôle", "control variate"),
    ("Antithétiques", "Antithetic"),
    ("antithétiques", "antithetic"),
    ("Les trois", "All three"),
    ("les trois", "all three"),
    ("Différences finies", "Finite differences"),
    ("différences finies", "finite differences"),
    ("La cellule ", "Cell "),
    ("L’intervalle de ", "Interval "),
    ("L’intervalle ", "Interval "),
    ("trajectoires", "paths"),
    ("trajectoire", "path"),
    ("Sous ", "Under "),
    (" sous ", " under "),
    ("Rappelée à ", "Called at "),
    ("puis rappelée à ", "then called at "),
    ("Barrière KI touchée à ", "KI barrier touched at "),
    ("le spot vaut ", "spot is "),
    ("coût ", "cost "),
    ("options, coût", "options, cost"),
    ("à la monnaie", "ATM"),
    (" à ", " to "),
    (" sur ", " of "),
    (" et ", " and "),
    (" ou ", " or "),
    ("entre ", "between "),
)


# Normalize curly apostrophes in phrase keys to ASCII ``'`` so core.Translator's
# regex builder cleanly matches both ``'`` and ``’`` without nested-set issues.
_NORMALIZED_PHRASES: tuple[tuple[str, str], ...] = tuple(
    (src.replace("’", "'").replace("‘", "'"), dst) for src, dst in _PHRASES
)


_TOOLTIP_EXAMPLE_SPLIT = re.compile(rf"\n\n\*\*Exemple\*\*{_SP}:{_SP1}")


class _ReplicationTranslator(Translator):
    """Split ``plot_chart`` help+example strings so anchored example patterns match."""

    def translate(self, text: str) -> str:
        if isinstance(text, str) and "\n\n**Exemple**" in text:
            m = _TOOLTIP_EXAMPLE_SPLIT.search(text)
            if m:
                head = text[: m.start()]
                tail = text[m.end() :]
                return (
                    f"{super().translate(head)}\n\n"
                    f"**Example**: {super().translate(tail)}"
                )
        return super().translate(text)


REPLICATION_FR_TO_EN = _ReplicationTranslator(
    target_lang="en",
    exact=_EXACT,
    patterns=_PATTERNS,
    phrases=_NORMALIZED_PHRASES,
)

__all__ = ["REPLICATION_FR_TO_EN"]

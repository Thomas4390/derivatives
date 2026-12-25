"""
Curated English -> French translation catalog for App 1 (Options Greeks Explorer)
=================================================================================

Translates all UI headings, sidebar controls, strategy presets/descriptions,
exotic/structured builders, metric cards, Plotly charts, and the full
Black-Scholes & Greeks Reference Guide into idiomatic quant French while
preserving standard financial anglicisms (spot, strike, call, put, payoff,
delta, gamma, vega, theta, rho, vanna, volga, charm, speed, zomma, color,
ultima, P&L, breakeven, straddle, strangle, butterfly, iron condor, spread,
autocall, knock-in, knock-out, pricing, Monte-Carlo, Black-Scholes, DTE, IV,
long, short, ITM, ATM, OTM, etc.).

Author: Thomas Vaudescal
Created: 2026
"""

from __future__ import annotations

import re

from streamlit_app.i18n.core import Translator

# --------------------------------------------------------------------------- #
# Exact string translations (whitespace & curly-apostrophe normalized)
# --------------------------------------------------------------------------- #

_EXACT: dict[str, str] = {
    # -----------------------------------------------------------------------
    # App chrome, headers, tabs, spinners & banners
    # -----------------------------------------------------------------------
    "Options Greeks Explorer": "Explorateur des Greeks d’options",
    "Interactive visualization of option pricing and risk metrics using the Black-Scholes model": (
        "Visualisation interactive du pricing d’options et des métriques de risque "
        "selon le modèle de Black-Scholes"
    ),
    "Educational Tool": "Outil pédagogique",
    "Black-Scholes Model": "Modèle de Black-Scholes",
    "Options Greeks Explorer · Black-Scholes Model": (
        "Explorateur des Greeks d’options · Modèle de Black-Scholes"
    ),
    "Educational tool for quantitative finance": "Outil pédagogique de finance quantitative",
    "Calculating structured product surfaces (MC, may take a few minutes)...": (
        "Calcul des surfaces du produit structuré (Monte-Carlo, peut prendre quelques minutes)..."
    ),
    "Calculating options data...": "Calcul des données d’options...",
    "Pricing...": "Pricing en cours...",
    "P&L Profile": "Profil de P&L",
    "First-Order Greeks": "Greeks de 1er ordre",
    "Second-Order Greeks": "Greeks de 2e ordre",
    "Third-Order Greeks": "Greeks de 3e ordre",
    "3D Surface": "Surface 3D",
    "Reference Guide": "Guide de référence",
    "P&L Profile for structured products — under development. This feature will be available in a future update.": (
        "Profil de P&L pour les produits structurés — en cours de développement. "
        "Cette fonctionnalité sera disponible dans une prochaine mise à jour."
    ),
    "Greeks for structured products — under development. This feature will be available in a future update.": (
        "Greeks pour les produits structurés — en cours de développement. "
        "Cette fonctionnalité sera disponible dans une prochaine mise à jour."
    ),
    # -----------------------------------------------------------------------
    # Sidebar: Market Parameters
    # -----------------------------------------------------------------------
    "Market Parameters": "Paramètres de marché",
    "Spot Price ($)": "Prix spot ($)",
    "Current underlying price": "Prix actuel du sous-jacent",
    "Risk-Free Rate": "Taux sans risque",
    "Annual risk-free rate": "Taux sans risque annuel",
    "Dividend Yield (q)": "Rendement du dividende (q)",
    "Annual continuous dividend yield": "Rendement annuel continu du dividende",
    "Dividend Yield (y)": "Rendement du dividende (y)",
    # -----------------------------------------------------------------------
    # Sidebar: Strategy Builder & Presets
    # -----------------------------------------------------------------------
    "Strategy Builder": "Constructeur de stratégie",
    "Strategy": "Stratégie",
    "Select a strategy...": "Sélectionner une stratégie...",
    "Select a strategy to begin": "Sélectionnez une stratégie pour commencer",
    "Choose from vanilla options, spreads,": "Choisissez parmi des options vanilles, spreads,",
    "straddles, and more complex strategies": "straddles et stratégies plus complexes",
    "🎨  Custom Strategy": "🎨  Stratégie personnalisée",
    "Custom Strategy": "Stratégie personnalisée",
    "🎲  Chooser Option": "🎲  Option Chooser",
    "Chooser Option": "Option Chooser",
    "📐  Log Contract": "📐  Contrat Log",
    "📐  Log Option": "📐  Option Log",
    "🔮  Double Barrier Call": "🔮  Call double barrière",
    "🔮  Discrete Barrier Call": "🔮  Call barrière discrète",
    "🔮  Partial-Time Barrier Call": "🔮  Call barrière partielle",
    "🔮  Binary Barrier": "🔮  Barrière binaire",
    "Log Contract (Neuberger)": "Contrat Log (Neuberger)",
    "Log Option (Wilmott)": "Option Log (Wilmott)",
    "Double Barrier Call (Ikeda-Kunitomo)": "Call double barrière (Ikeda-Kunitomo)",
    "Discrete Barrier Call (BGK)": "Call barrière discrète (BGK)",
    "Partial-Time Barrier Call (Heynen-Kat)": "Call barrière partielle (Heynen-Kat)",
    "Binary Barrier (Reiner-Rubinstein)": "Barrière binaire (Reiner-Rubinstein)",
    "Multi-Leg": "Multi-jambes",
    "Single": "Simple",
    "✓  Apply Changes": "✓  Appliquer les modifications",
    # Strategy descriptions (hover tooltips)
    "Bullish bet: unlimited upside, max loss = premium paid.": (
        "Pari haussier : potentiel de gain illimité, perte max. = prime payée."
    ),
    "Bearish/neutral: collect premium, unlimited risk if stock rises.": (
        "Baissier/neutre : encaisse la prime, risque illimité si l’action monte."
    ),
    "Bearish bet: profits when stock falls, max loss = premium paid.": (
        "Pari baissier : gagne quand l’action baisse, perte max. = prime payée."
    ),
    "Bullish/neutral: collect premium, risk if stock drops below strike.": (
        "Haussier/neutre : encaisse la prime, risque si l’action passe sous le strike."
    ),
    "Moderately bullish: buy lower-strike call, sell higher-strike call. Capped profit & loss.": (
        "Modérément haussier : achat call strike bas, vente call strike haut. Gain et perte plafonnés."
    ),
    "Moderately bearish: buy higher-strike put, sell lower-strike put. Capped profit & loss.": (
        "Modérément baissier : achat put strike haut, vente put strike bas. Gain et perte plafonnés."
    ),
    "Bullish credit spread: sell higher-strike put, buy lower-strike put for protection.": (
        "Credit spread haussier : vente put strike haut, achat put strike bas en protection."
    ),
    "Bearish credit spread: sell lower-strike call, buy higher-strike call for protection.": (
        "Credit spread baissier : vente call strike bas, achat call strike haut en protection."
    ),
    "Bet on high volatility: buy ATM call + put. Profits from large moves in either direction.": (
        "Pari sur une forte volatilité : achat call + put ATM. Gagne sur un grand mouvement dans les deux sens."
    ),
    "Bet on low volatility: sell ATM call + put. Profits if stock stays near strike.": (
        "Pari sur une faible volatilité : vente call + put ATM. Gagne si le spot reste proche du strike."
    ),
    "Cheaper volatility bet: buy OTM call + put. Needs a larger move than straddle.": (
        "Pari de volatilité moins coûteux : achat call + put OTM. Nécessite un mouvement plus ample que le straddle."
    ),
    "Wider neutral zone: sell OTM call + put. Profits if stock stays between strikes.": (
        "Zone neutre plus large : vente call + put OTM. Gagne si le spot reste entre les strikes."
    ),
    "Neutral strategy: sell inner strangle + buy outer wings. Max profit if stock stays in range.": (
        "Stratégie neutre : vente d’un strangle interne + achat des ailes externes. Gain max. si le spot reste dans le range."
    ),
    "Neutral pinning bet: profits if stock finishes near middle strike at expiry.": (
        "Stratégie neutre : gagne si le spot termine proche du strike central à maturité."
    ),
    "Income strategy: long stock + short OTM call. Caps upside for premium income.": (
        "Stratégie de rendement : action long + call OTM short. Plafonne la hausse en échange de la prime."
    ),
    "Insurance: long stock + long OTM put. Protects against downside.": (
        "Assurance : action long + put OTM long. Protège contre la baisse."
    ),
    "Hedged position: long stock + protective put + covered call. Limits both upside and downside.": (
        "Position couverte : action long + protective put + covered call. Encadre hausse et baisse."
    ),
    "Cheaper call that dies if stock rises above the barrier. Knock-In + Knock-Out = Vanilla.": (
        "Call moins cher qui s’annule si le spot dépasse la barrière. Knock-In + Knock-Out = Vanille."
    ),
    "Cheaper put that dies if stock drops below the barrier.": (
        "Put moins cher qui s’annule si le spot passe sous la barrière."
    ),
    "Binary payoff: pays a fixed amount if stock > strike at expiry, else zero.": (
        "Payoff binaire : verse un montant fixe si spot > strike à maturité, sinon zéro."
    ),
    "Binary payoff: pays a fixed amount if stock < strike at expiry, else zero.": (
        "Payoff binaire : verse un montant fixe si spot < strike à maturité, sinon zéro."
    ),
    "Binary payoff: pays a fixed amount if stock": (
        "Payoff binaire : verse un montant fixe si spot"
    ),
    "Pays if stock finishes between two strikes. Built from two digital calls.": (
        "Paie si le spot termine entre deux strikes. Construit avec deux digital calls."
    ),
    "Choose call or put at time t_c. Price >= max(call, put). Decomposes via put-call parity.": (
        "Choix entre call et put à la date t_c. Prix >= max(call, put). Se décompose via la parité put-call."
    ),
    "Pays the asset price S if S > K at expiry, else zero.": (
        "Paie le prix de l’actif S si S > K à maturité, sinon zéro."
    ),
    "Pays the asset price S if S < K at expiry, else zero.": (
        "Paie le prix de l’actif S si S < K à maturité, sinon zéro."
    ),
    "Pays the asset price S if S": "Paie le prix de l’actif S si S",
    "Payoff on S^n instead of S. n=2 gives quadratic payoff. Adjusted vol = n * sigma.": (
        "Payoff sur S^n au lieu de S. n=2 donne un payoff quadratique. Volatilité ajustée = n * sigma."
    ),
    "Two strikes: K1 (payment) and K2 (trigger). Pays (S-K1) if S > K2.": (
        "Deux strikes : K1 (paiement) et K2 (déclenchement). Paie (S-K1) si S > K2."
    ),
    "Esser powered payoff max(S-K, 0)^i. Convex, leverages deep-ITM moves.": (
        "Payoff puissance d’Esser max(S-K, 0)^i. Convexe, amplifie les mouvements deep-ITM."
    ),
    "Esser power payoff min(max(S^i - K, 0), cap). Capped upside.": (
        "Payoff puissance plafonné d’Esser min(max(S^i - K, 0), cap). Hausse plafonnée."
    ),
    "Neuberger log contract: pays ln(S/K). Variance-swap building block.": (
        "Contrat log de Neuberger : paie ln(S/K). Brique de base des variance swaps."
    ),
    "Wilmott log option: pays max(ln(S/K), 0).": (
        "Option log de Wilmott : paie max(ln(S/K), 0)."
    ),
    "Hakansson supershare: pays S/X_L if X_L < S < X_H at expiry.": (
        "Supershare de Hakansson : paie S/X_L si X_L < S < X_H à maturité."
    ),
    "Hakansson supershare: pays S/X_L if X_L": (
        "Supershare de Hakansson : paie S/X_L si X_L"
    ),
    "Ikeda-Kunitomo corridor: knocks out if the path leaves [L, U].": (
        "Corridor d’Ikeda-Kunitomo : knock-out si la trajectoire sort de [L, U]."
    ),
    "Barrier monitored at discrete dates only (BGK).": (
        "Barrière observée uniquement à des dates discrètes (BGK)."
    ),
    "Heynen-Kat: barrier live only over a partial window.": (
        "Heynen-Kat : barrière active uniquement sur une fenêtre partielle."
    ),
    "Reiner-Rubinstein binary barrier: cash/asset gated by a path hit.": (
        "Barrière binaire de Reiner-Rubinstein : cash/actif conditionné au franchissement."
    ),
    "Capital Protected Note: bond floor guarantees capital at maturity, upside via participation in the underlying with optional cap.": (
        "Capital Protected Note : le plancher obligataire garantit le capital à maturité, "
        "avec participation à la hausse du sous-jacent et cap optionnel."
    ),
    "Reverse Convertible: high coupon in exchange for downside risk — if underlying breaches barrier, investor receives shares instead of notional.": (
        "Reverse Convertible : coupon élevé en échange d’un risque baissier — si le sous-jacent "
        "franchit la barrière, l’investisseur reçoit des actions au lieu du nominal."
    ),
    "Autocallable: pays periodic coupons if underlying stays above coupon barrier; auto-redeems early if above autocall trigger; knock-in put risk at maturity.": (
        "Autocallable : verse des coupons périodiques si le sous-jacent reste au-dessus de la barrière coupon ; "
        "remboursement anticipé au-dessus du seuil d’autocall ; risque put knock-in à maturité."
    ),
    # -----------------------------------------------------------------------
    # Sidebar: Add Leg & Leg Editors (Vanilla, Exotic, Stock)
    # -----------------------------------------------------------------------
    "➕ Vanilla": "➕ Vanille",
    "➕ Exotic": "➕ Exotique",
    "➕ Stock": "➕ Action",
    "Exotic type": "Type d’exotique",
    "✓ Add Exotic Leg": "✓ Ajouter une jambe exotique",
    "Build your custom strategy": "Construisez votre stratégie personnalisée",
    "Add options or stock positions": "Ajoutez des positions en options ou en actions",
    "ADDED": "AJOUTÉE",
    "EXOTIC": "EXOTIQUE",
    "Remove this leg": "Supprimer cette jambe",
    "Contracts": "Contrats",
    "Premium:": "Prime :",
    "Barrier ($)": "Barrière ($)",
    "Up": "Haute (Up)",
    "Down": "Basse (Down)",
    "Payout ($)": "Versement ($)",
    "Choice time (% of maturity)": "Date de choix (% de la maturité)",
    "Time at which the holder chooses call or put, as fraction of maturity.": (
        "Instant auquel le détenteur choisit call ou put, en fraction de la maturité."
    ),
    "Power exponent (n)": "Exposant puissance (n)",
    "Payoff = max(S^n - K, 0). n=1 is vanilla, n=2 is quadratic.": (
        "Payoff = max(S^n - K, 0). n=1 correspond à une vanille, n=2 à une quadratique."
    ),
    "Trigger strike K2 ($)": "Strike de déclenchement K2 ($)",
    "Call pays (S-K1) if S>K2. When K1=K2, equals vanilla.": (
        "Le call paie (S-K1) si S>K2. Quand K1=K2, équivaut à une vanille."
    ),
    "Power exponent (i, integer)": "Exposant puissance (i, entier)",
    "Payoff = max(S - K, 0)^i. Integer power (Esser/Haug 4.4.4).": (
        "Payoff = max(S - K, 0)^i. Puissance entière (Esser/Haug 4.4.4)."
    ),
    "Power (i)": "Puissance (i)",
    "Maximum payoff. For a put, must be below the strike.": (
        "Payoff maximal. Pour un put, doit être inférieur au strike."
    ),
    "Lower X_L ($)": "Borne basse X_L ($)",
    "Pays S/X_L if X_L < S < X_H at expiry, else 0.": (
        "Paie S/X_L si X_L < S < X_H à maturité, sinon 0."
    ),
    "Upper X_H ($)": "Borne haute X_H ($)",
    "Upper band boundary (must exceed X_L).": (
        "Borne supérieure du corridor (doit dépasser X_L)."
    ),
    "Log payoff on ln(S_T / K) — direction (call/put) is ignored.": (
        "Payoff logarithmique sur ln(S_T / K) — le type (call/put) est ignoré."
    ),
    "Lower barrier L ($)": "Barrière basse L ($)",
    "Upper barrier U ($)": "Barrière haute U ($)",
    "Knock-in (activates on touch) vs knock-out (default).": (
        "Knock-in (s’active au toucher) vs knock-out (par défaut)."
    ),
    "Barrier H ($)": "Barrière H ($)",
    "Monitoring points": "Points d’observation",
    "Equally-spaced monitoring dates (BGK continuity correction).": (
        "Dates d’observation équidistantes (correction de continuité BGK)."
    ),
    "Window boundary t1 (% of maturity)": "Borne de fenêtre t1 (% de la maturité)",
    "Monitoring type": "Type d’observation",
    "Cash payout K ($)": "Versement cash K ($)",
    "Cash-or-nothing payout (ignored for asset-or-nothing types).": (
        "Versement cash-or-nothing (ignoré pour les types asset-or-nothing)."
    ),
    "Binary type (Reiner-Rubinstein, 1..28)": "Type binaire (Reiner-Rubinstein, 1..28)",
    "Averaging elapsed (w)": "Fraction écoulée du moyennage (w)",
    "Fraction of the averaging window already elapsed. 0 = fresh option; the ITM payoff slope becomes (1-w).": (
        "Fraction de la fenêtre de moyennage déjà écoulée. 0 = option neuve ; "
        "la pente du payoff ITM devient (1-w)."
    ),
    "Realized average SA ($)": "Moyenne réalisée SA ($)",
    "Arithmetic average realized so far. Ignored while w = 0.": (
        "Moyenne arithmétique réalisée jusqu’ici. Ignorée tant que w = 0."
    ),
    "Stock Position": "Position en actions",
    "Underlying": "Sous-jacent",
    "Remove stock position": "Supprimer la position en actions",
    "Shares": "Actions",
    "Entry Price ($)": "Prix d’entrée ($)",
    # Exotic instrument classes & display names
    "Barrier": "Barrière",
    "Digital": "Digitale",
    "Log Contract": "Contrat Log",
    "Log Option": "Option Log",
    "Double Barrier": "Double barrière",
    "Discrete Barrier": "Barrière discrète",
    "Partial-Time Barrier": "Barrière partielle",
    "Binary Barrier": "Barrière binaire",
    "Asian (Arithmetic)": "Asiatique (arithmétique)",
    "Barrier Option": "Option barrière",
    "Digital Option (Cash-or-Nothing)": "Option digitale (Cash-or-Nothing)",
    "Asset-or-Nothing Option": "Option Asset-or-Nothing",
    "Power Option": "Option Power",
    "Gap Option": "Option Gap",
    "Powered Option (Esser)": "Option Powered (Esser)",
    "Capped Power Option (Esser)": "Option Power plafonnée (Esser)",
    "Double Barrier Option (Ikeda-Kunitomo)": "Option double barrière (Ikeda-Kunitomo)",
    "Discrete Barrier Option (BGK correction)": "Option barrière discrète (correction BGK)",
    "Partial-Time Barrier Option (Heynen-Kat)": "Option barrière partielle (Heynen-Kat)",
    "Binary Barrier Option (Reiner-Rubinstein)": "Option barrière binaire (Reiner-Rubinstein)",
    "Arithmetic Asian (Turnbull-Wakeman)": "Asiatique arithmétique (Turnbull-Wakeman)",
    # Partial barrier types
    "Down-out, start window [0, t1]": "Down-out, fenêtre initiale [0, t1]",
    "Up-out, start window [0, t1]": "Up-out, fenêtre initiale [0, t1]",
    "Knock-out (any touch), end window [t1, T]": "Knock-out (tout toucher), fenêtre finale [t1, T]",
    "Down-out, end window [t1, T]": "Down-out, fenêtre finale [t1, T]",
    "Up-out, end window [t1, T]": "Up-out, fenêtre finale [t1, T]",
    # Binary barrier types (1..28)
    "1 — Down-in cash (at hit)": "1 — Down-in cash (au toucher)",
    "2 — Up-in cash (at hit)": "2 — Up-in cash (au toucher)",
    "3 — Down-in asset (at hit)": "3 — Down-in actif (au toucher)",
    "4 — Up-in asset (at hit)": "4 — Up-in actif (au toucher)",
    "5 — Down-in cash (at expiry)": "5 — Down-in cash (à maturité)",
    "6 — Up-in cash (at expiry)": "6 — Up-in cash (à maturité)",
    "7 — Down-in asset (at expiry)": "7 — Down-in actif (à maturité)",
    "8 — Up-in asset (at expiry)": "8 — Up-in actif (à maturité)",
    "9 — Down-out cash": "9 — Down-out cash",
    "10 — Up-out cash": "10 — Up-out cash",
    "11 — Down-out asset": "11 — Down-out actif",
    "12 — Up-out asset": "12 — Up-out actif",
    "13 — Down-in cash call": "13 — Down-in cash call",
    "14 — Up-in cash call": "14 — Up-in cash call",
    "15 — Down-in asset call": "15 — Down-in actif call",
    "16 — Up-in asset call": "16 — Up-in actif call",
    "17 — Down-in cash put": "17 — Down-in cash put",
    "18 — Up-in cash put": "18 — Up-in cash put",
    "19 — Down-in asset put": "19 — Down-in actif put",
    "20 — Up-in asset put": "20 — Up-in actif put",
    "21 — Down-out cash call": "21 — Down-out cash call",
    "22 — Up-out cash call": "22 — Up-out cash call",
    "23 — Down-out asset call": "23 — Down-out actif call",
    "24 — Up-out asset call": "24 — Up-out actif call",
    "25 — Down-out cash put": "25 — Down-out cash put",
    "26 — Up-out cash put": "26 — Up-out cash put",
    "27 — Down-out asset put": "27 — Down-out actif put",
    "28 — Up-out asset put": "28 — Up-out actif put",
    # Exotic sweep slider labels
    "Sweep power exponent n": "Faire varier l’exposant puissance n",
    "Sweep cash payout": "Faire varier le versement cash",
    "Sweep realized average SA (what-if)": "Faire varier la moyenne réalisée SA (scénario)",
    "Sweep this parameter to see how the terminal payoff changes. Your leg is left unchanged.": (
        "Faites varier ce paramètre pour observer l’effet sur le payoff terminal. "
        "Votre jambe reste inchangée."
    ),
    # Exotic educational descriptions
    "**Barrier options** activate (knock-in) or deactivate (knock-out) when the underlying hits a specified barrier level. **Key identity:** Knock-In + Knock-Out = Vanilla option (for same strike and barrier). Barriers are cheaper than vanilla because they can become worthless (knock-out) or may never activate (knock-in).": (
        "Les **options barrière** s’activent (knock-in) ou se désactivent (knock-out) lorsque le sous-jacent "
        "atteint un niveau de barrière donné. **Identité clé :** Knock-In + Knock-Out = Option vanille "
        "(à strike et barrière identiques). Les barrières sont moins chères que les vanilles car elles peuvent "
        "devenir nulles (knock-out) ou ne jamais s’activer (knock-in)."
    ),
    "**Digital (Cash-or-Nothing) options** pay a fixed amount if the option expires in-the-money, and zero otherwise. The price equals PV(probability of ITM) x Payout. **Key identity:** Digital Call + Digital Put = e^(-rT) x Payout.": (
        "Les **options digitales (Cash-or-Nothing)** versent un montant fixe si l’option expire ITM, "
        "et zéro sinon. Le prix vaut VA(probabilité ITM) × Payout. "
        "**Identité clé :** Digital Call + Digital Put = e^(-rT) × Payout."
    ),
    "**Floating-strike lookback options** (Goldman-Sosin-Gatto 1979) have a strike set by the path extremum. Call payoff: S_T - min(S). Put payoff: max(S) - S_T. They are always in-the-money and more expensive than fixed-strike lookbacks.": (
        "Les **options lookback à strike flottant** (Goldman-Sosin-Gatto 1979) ont un strike fixé par "
        "l’extremum de la trajectoire. Payoff du call : S_T - min(S). Payoff du put : max(S) - S_T. "
        "Elles expirent toujours ITM et coûtent plus cher que les lookbacks à strike fixe."
    ),
    "**Chooser options** (Rubinstein 1991) let the holder choose at a predetermined time t_c whether the option becomes a call or put. The price is always >= max(call, put). **Decomposition:** V = BS_call(S,K,T) + exp(-q*(T-t_c)) * BS_put(S, K*exp(-(r-q)*(T-t_c)), t_c).": (
        "Les **options Chooser** (Rubinstein 1991) permettent au détenteur de choisir à une date prédéterminée t_c "
        "si l’option devient un call ou un put. Le prix est toujours >= max(call, put). "
        "**Décomposition :** V = BS_call(S,K,T) + exp(-q*(T-t_c)) * BS_put(S, K*exp(-(r-q)*(T-t_c)), t_c)."
    ),
    "**Asset-or-Nothing options** pay the asset price S if the option expires ITM, and zero otherwise. Call: S*exp(-qT)*N(d1). Put: S*exp(-qT)*N(-d1). **Key identity:** Asset-or-Nothing Call - K * Digital Call = Vanilla Call (unit payout Digital).": (
        "Les **options Asset-or-Nothing** paient le prix de l’actif S si l’option expire ITM, et zéro sinon. "
        "Call : S*exp(-qT)*N(d1). Put : S*exp(-qT)*N(-d1). "
        "**Identité clé :** Asset-or-Nothing Call - K * Digital Call = Call vanille (Digital à versement unitaire)."
    ),
    "**Power options** have payoff based on S^n instead of S. Call: max(S_T^n - K, 0). The adjusted volatility is n*sigma and the drift includes an extra n*(n-1)*sigma^2/2 term. For n=1, the power option reduces to a vanilla option.": (
        "Les **options Power** reposent sur un payoff en S^n au lieu de S. Call : max(S_T^n - K, 0). "
        "La volatilité ajustée vaut n*sigma et le drift intègre un terme supplémentaire n*(n-1)*sigma^2/2. "
        "Pour n=1, l’option Power se ramène à une option vanille."
    ),
    "**Gap options** have two strikes: K1 (payment) and K2 (trigger). Call pays (S-K1) if S>K2. The gap option price **can be negative** when K1 > K2. When K1 = K2, the gap option equals a vanilla option.": (
        "Les **options Gap** comportent deux strikes : K1 (paiement) et K2 (déclenchement). "
        "Le call paie (S-K1) si S>K2. Le prix d’une option Gap **peut être négatif** lorsque K1 > K2. "
        "Lorsque K1 = K2, l’option Gap équivaut à une option vanille."
    ),
    "**Powered options** (Esser 2003) raise the *standard* payoff to an integer power i: a call pays max(S_T - K, 0)^i, a put max(K - S_T, 0)^i. The exponent sharply amplifies in-the-money payoffs. For i=1 it reduces to a vanilla option. Distinct from the Power option, which raises the *asset* itself (S^n - K).": (
        "Les **options Powered** (Esser 2003) élèvent le payoff *standard* à une puissance entière i : "
        "un call paie max(S_T - K, 0)^i, un put max(K - S_T, 0)^i. L’exposant amplifie fortement "
        "les payoffs ITM. Pour i=1, on retrouve une vanille. À distinguer de l’option Power, "
        "qui élève l’*actif* lui-même (S^n - K)."
    ),
    "**Capped power options** (Esser 2003) are power options whose payoff is capped at C: a call pays min(max(S_T^i - K, 0), C). The cap bounds the otherwise unbounded power payoff and lowers the premium. Relaxing C -> infinity recovers the standard power option. For a put, the cap must be below the strike.": (
        "Les **options Power plafonnées** (Esser 2003) sont des options Power dont le payoff est plafonné à C : "
        "un call paie min(max(S_T^i - K, 0), C). Le cap borne un payoff autrement non borné et réduit la prime. "
        "Quand C -> infini, on retrouve l’option Power standard. Pour un put, le cap doit être inférieur au strike."
    ),
    "**Log contracts** (Neuberger 1994) pay ln(S_T / K) at maturity — not strictly an option (the payoff can be negative), but the building block of variance/volatility swaps. K=1 gives the pure log(S) contract. Call/put is irrelevant here.": (
        "Les **contrats Log** (Neuberger 1994) paient ln(S_T / K) à maturité — ce n’est pas strictement une option "
        "(le payoff peut être négatif), mais la brique de base des variance/volatility swaps. "
        "K=1 donne le contrat pur log(S). La distinction call/put ne s’applique pas ici."
    ),
    "**Log options** (Wilmott 2000) pay max(ln(S_T / K), 0) — an option on the asset's log-return, struck at ln(K). The payoff grows only logarithmically in S, so it is far cheaper than a vanilla call. Call/put is irrelevant here.": (
        "Les **options Log** (Wilmott 2000) paient max(ln(S_T / K), 0) — une option sur le rendement logarithmique "
        "de l’actif, de strike ln(K). Le payoff ne croît que logarithmiquement en S, ce qui la rend beaucoup moins "
        "chère qu’un call vanille. La distinction call/put ne s’applique pas ici."
    ),
    "**Supershare options** (Hakansson 1976) pay S_T / X_L if X_L < S_T < X_H at maturity, and zero otherwise — a normalised asset-or-nothing band. Portfolios of supershares form the classic 'superfund'. Priced as a scaled difference of two asset-or-nothing calls.": (
        "Les **options Supershare** (Hakansson 1976) paient S_T / X_L si X_L < S_T < X_H à maturité, "
        "et zéro sinon — une bande asset-or-nothing normalisée. Les portefeuilles de supershares forment le "
        "classique « superfund ». Pricée comme la différence normalisée de deux calls asset-or-nothing."
    ),
    "**Double-barrier options** (Ikeda-Kunitomo 1992) knock out (or in) if the underlying touches *either* a lower barrier L or an upper barrier U before expiry. A double knock-out is the cheapest barrier — it survives only if the asset stays inside the (L, U) corridor for the whole life.": (
        "Les **options double barrière** (Ikeda-Kunitomo 1992) se désactivent (knock-out) ou s’activent (knock-in) "
        "si le sous-jacent touche *soit* une barrière basse L, *soit* une barrière haute U avant maturité. "
        "Un double knock-out est la barrière la moins chère : elle ne survit que si l’actif reste dans le corridor (L, U)."
    ),
    "**Discrete-barrier options** are single barriers monitored only at a finite set of dates (e.g. daily), not continuously. Priced by the Broadie-Glasserman-Kou (1997) continuity correction: the barrier is shifted by exp(±0.5826·σ·√(T/m)). Fewer monitoring points make a knock-out more valuable (harder to knock).": (
        "Les **options à barrière discrète** sont des barrières observées uniquement à un nombre fini de dates "
        "(ex. quotidiennes), et non en continu. Pricées via la correction de continuité de Broadie-Glasserman-Kou (1997) : "
        "la barrière est décalée de exp(±0,5826·σ·√(T/m)). Moins il y a d’observations, plus un knock-out vaut cher."
    ),
    "**Partial-time barrier options** (Heynen-Kat 1994) monitor the barrier only over part of the life: start types (*_A) watch [0, t1]; end types (B1/B2) watch [t1, T]. Because the barrier is live for less time, they are more valuable (knock-out) than the fully-monitored barrier.": (
        "Les **options à barrière partielle** (Heynen-Kat 1994) n’observent la barrière que sur une partie de la vie "
        "de l’option : les types initiaux (*_A) couvrent [0, t1] ; les types finaux (B1/B2) couvrent [t1, T]. "
        "La barrière étant active moins longtemps, le knock-out vaut plus cher qu’une barrière continue."
    ),
    "**Binary-barrier options** (Reiner-Rubinstein 1991) are barrier digitals: they pay a fixed cash amount or one unit of the asset, contingent on the barrier being hit (in) or not (out) — 28 variants in Haug's catalogue. Building blocks of one-touch / no-touch and barrier rebate structures.": (
        "Les **options barrière binaires** (Reiner-Rubinstein 1991) sont des digitales à barrière : elles versent un "
        "montant fixe en cash ou une unité de l’actif selon que la barrière est touchée (in) ou non (out) — "
        "28 variantes dans le catalogue de Haug. Briques de base des one-touch / no-touch et rebates."
    ),
    "Average-rate option on the arithmetic mean of the underlying over the averaging window (Turnbull-Wakeman). The realized average so far acts as a dead weight: once a fraction w of the window has elapsed, the terminal payoff responds to the remaining path with slope (1-w) only.": (
        "Option sur moyenne arithmétique du sous-jacent sur la fenêtre d’observation (Turnbull-Wakeman). "
        "La moyenne déjà réalisée agit comme un poids figé : une fois une fraction w de la fenêtre écoulée, "
        "le payoff terminal ne réagit plus à la trajectoire restante qu’avec une pente (1-w)."
    ),
    # -----------------------------------------------------------------------
    # Sidebar: Active Positions & Net Summary
    # -----------------------------------------------------------------------
    "Active Positions": "Positions actives",
    "No active positions": "Aucune position active",
    "Apply a strategy above to begin": "Appliquez une stratégie ci-dessus pour commencer",
    "🗑️  Clear All": "🗑️  Tout effacer",
    "Total Debit": "Débit total",
    "Total Credit": "Crédit total",
    "Incl. stock": "Actions incluses",
    "Options only": "Options uniquement",
    "Net Credit": "Crédit net",
    "Net Debit": "Débit net",
    "Net Position": "Position nette",
    "LONG STOCK": "ACTION LONG",
    "SHORT STOCK": "ACTION SHORT",
    "per contract": "par contrat",
    "per share": "par action",
    "Debit:": "Débit :",
    "Credit:": "Crédit :",
    "Cost:": "Coût :",
    "💰 Credit": "💰 Crédit",
    "💸 Debit": "💸 Débit",
    "⚖️ Neutral": "⚖️ Neutre",
    # -----------------------------------------------------------------------
    # Sidebar: Save / Load Setup
    # -----------------------------------------------------------------------
    "💾 Save / Load Setup": "💾 Sauvegarder / Charger",
    "Save your market + positions as a code, and paste it back next session to pick up where you left off. Nothing is downloaded — just copy the code.": (
        "Sauvegardez votre marché et vos positions sous forme de code, puis collez-le lors d’une prochaine "
        "session pour reprendre où vous en étiez. Aucun fichier n’est téléchargé — copiez simplement le code."
    ),
    "**Save** — copy this setup code:": "**Sauvegarder** — copiez ce code de configuration :",
    "View as readable JSON": "Afficher en JSON lisible",
    "**Load** — paste a setup code (or JSON):": "**Charger** — collez un code de configuration (ou du JSON) :",
    "Load setup": "Charger la configuration",
    "Paste a setup code first.": "Collez d’abord un code de configuration.",
    "Setup loaded — restoring…": "Configuration chargée — restauration en cours…",
    # -----------------------------------------------------------------------
    # Sidebar & Charts: Structured Products
    # -----------------------------------------------------------------------
    "Model": "Modèle",
    "Market": "Marché",
    "Heston (Stochastic Vol)": "Heston (Vol. stochastique)",
    "Volatility": "Volatilité",
    "MC Paths": "Trajectoires MC",
    "Random Seed (0 = random)": "Graine aléatoire (0 = aléatoire)",
    "Fair Value": "Juste valeur",
    "of notional": "du nominal",
    "Price": "Prix",
    "Structured": "Structuré",
    "Common Parameters": "Paramètres communs",
    "Notional": "Nominal",
    "Maturity (years)": "Maturité (années)",
    "Maturity": "Maturité",
    "Observation Frequency": "Fréquence d’observation",
    "Obs. Freq.": "Fréq. d’obs.",
    "Monthly": "Mensuelle",
    "Quarterly": "Trimestrielle",
    "Semi-Annual": "Semestrielle",
    "Annual": "Annuelle",
    "Protection & Participation": "Protection & Participation",
    "Coupon & Barrier": "Coupon & Barrière",
    "Triggers & Barriers": "Seuils & Barrières",
    "Phoenix Parameters": "Paramètres Phoenix",
    "Shark Fin Parameters": "Paramètres Shark Fin",
    "Twin Win Parameters": "Paramètres Twin Win",
    "Snowball Parameters": "Paramètres Snowball",
    "Summary": "Synthèse",
    "Protection Level": "Niveau de protection",
    "Capital protection at maturity (1.0 = 100%)": "Protection du capital à maturité (1,0 = 100 %)",
    "Participation Rate": "Taux de participation",
    "Participation in upside performance": "Participation à la performance haussière",
    "Cap upside": "Plafonner la hausse (cap)",
    "Cap Level": "Niveau de cap",
    "Maximum performance level (e.g., 1.50 = 150%)": "Niveau de performance maximal (ex. 1,50 = 150 %)",
    "Coupon Rate (annual)": "Taux de coupon (annuel)",
    "Fixed annual coupon rate": "Taux de coupon annuel fixe",
    "Conditional annual coupon rate": "Taux de coupon annuel conditionnel",
    "Knock-In Barrier": "Barrière knock-in",
    "Barrier as fraction of initial spot (e.g., 0.60 = 60%)": (
        "Barrière en fraction du spot initial (ex. 0,60 = 60 %)"
    ),
    "Barrier Monitoring": "Observation de la barrière",
    "continuous": "continue",
    "discrete": "discrète",
    "Continuous": "Continue",
    "Discrete": "Discrète",
    "Autocall Trigger": "Seuil d’autocall",
    "Performance level that triggers early redemption": (
        "Niveau de performance déclenchant le remboursement anticipé"
    ),
    "Coupon Barrier": "Barrière coupon",
    "Minimum performance for coupon payment": "Performance minimale pour le versement du coupon",
    "Capital protection barrier (below = capital at risk)": (
        "Barrière de protection du capital (en dessous = capital à risque)"
    ),
    "Capital protection barrier": "Barrière de protection du capital",
    "Memory Coupon": "Coupon mémoire",
    "Unpaid coupons accumulate and are paid when barrier is above coupon level": (
        "Les coupons non versés s’accumulent et sont payés dès que le niveau de barrière est franchi"
    ),
    "Unpaid coupons accumulate and are paid when barrier is met": (
        "Les coupons non versés s’accumulent et sont payés dès que la barrière est atteinte"
    ),
    "Knock-Out Barrier": "Barrière knock-out",
    "Upper barrier (e.g., 1.40 = 140% of initial)": "Barrière haute (ex. 1,40 = 140 % du niveau initial)",
    "Fixed rebate if knocked out (fraction of notional)": (
        "Rebate fixe en cas de knock-out (en fraction du nominal)"
    ),
    "Leveraged participation in upside": "Participation avec effet de levier à la hausse",
    "Participation in absolute performance": "Participation à la performance absolue",
    "If breached, twin-win becomes capital loss": (
        "En cas de franchissement, le twin-win entraîne une perte en capital"
    ),
    "Snowball Coupon Rate": "Taux de coupon snowball",
    "Annualized coupon rate (grows with time)": "Taux de coupon annualisé (croît avec le temps)",
    "Performance level for early redemption": "Niveau de performance pour le remboursement anticipé",
    "100% capital protection + capped upside participation": (
        "Protection du capital à 100 % + participation haussière plafonnée"
    ),
    "High fixed coupon with capital at risk via knock-in put": (
        "Coupon fixe élevé avec capital à risque via un put knock-in"
    ),
    "Conditional coupons with early redemption trigger and capital protection barrier": (
        "Coupons conditionnels avec seuil de remboursement anticipé et barrière de protection"
    ),
    "Monthly conditional coupons with memory + autocall + knock-in put": (
        "Coupons mensuels conditionnels à mémoire + autocall + put knock-in"
    ),
    "Capital protected + capped upside with knock-out barrier and rebate": (
        "Capital protégé + hausse plafonnée avec barrière knock-out et rebate"
    ),
    "Profit from both up and down moves, capital at risk if barrier breached": (
        "Profite des mouvements haussiers et baissiers, capital à risque si barrière franchie"
    ),
    "Autocall + growing snowball coupon + knock-in put": (
        "Autocall + coupon snowball croissant + put knock-in"
    ),
    "Protection": "Protection",
    "Particip.": "Particip.",
    "None": "Aucun",
    "Monitoring": "Observation",
    "Cpn Barrier": "Barrière cpn",
    "KI Barrier": "Barrière KI",
    "KO Barrier": "Barrière KO",
    "Memory": "Mémoire",
    "About this product": "À propos de ce produit",
    "DTE/IV variation is approximated by re-pricing with adjusted maturity/volatility. 2nd and 3rd order Greeks are set to zero (MC limitation).": (
        "La variation DTE/IV est approximée en recalculant le prix avec maturité/volatilité ajustées. "
        "Les Greeks de 2e et 3e ordre sont mis à zéro (limite du Monte-Carlo)."
    ),
    "MC Error": "Erreur MC",
    "Expected Return": "Rendement espéré",
    "total return": "rendement total",
    "Value Decomposition (% of Notional)": "Décomposition de la valeur (% du nominal)",
    "Bond Floor": "Plancher obligataire",
    "Option Value": "Valeur optionnelle",
    "Expected Coupon": "Coupon espéré",
    "Autocall Prob.": "Prob. d’autocall",
    "Not applicable": "Non applicable",
    "Capital Loss Prob.": "Prob. de perte en capital",
    "Worst Case (5th)": "Pire cas (5e perc.)",
    "Best Case (95th)": "Meilleur cas (95e perc.)",
    "A **Capital Protected Note** guarantees return of the notional at maturity (bond floor) while offering participation in the upside. The upside may be capped. Decomposition: zero-coupon bond + call option spread.": (
        "Une **Capital Protected Note** garantit le remboursement du nominal à maturité (plancher obligataire) "
        "tout en offrant une participation à la hausse, éventuellement plafonnée. "
        "Décomposition : obligation zéro-coupon + call spread."
    ),
    "A **Reverse Convertible** pays an above-market fixed coupon in exchange for the investor bearing downside risk via a knock-in put. If the underlying breaches the barrier, the investor receives depreciated shares at maturity.": (
        "Une **Reverse Convertible** verse un coupon fixe supérieur au marché en contrepartie d’un risque baissier "
        "via un put knock-in. Si le sous-jacent franchit la barrière, l’investisseur reçoit des actions dépréciées à maturité."
    ),
    "An **Autocallable** pays conditional coupons if the underlying stays above a coupon barrier. If above the autocall trigger at any observation date, it terminates early returning notional + coupon. Capital is at risk via a knock-in put.": (
        "Un **Autocallable** verse des coupons conditionnels tant que le sous-jacent reste au-dessus de la barrière coupon. "
        "Au-dessus du seuil d’autocall à une date d’observation, il est remboursé par anticipation (nominal + coupon). "
        "Le capital est exposé via un put knock-in."
    ),
    # -----------------------------------------------------------------------
    # Metrics Cards, Controls & Banners
    # -----------------------------------------------------------------------
    "Breakeven Points": "Points de breakeven",
    "price levels": "niveaux de prix",
    "Unlimited": "Illimité",
    "theoretically infinite": "théoriquement infini",
    "Maximum Profit": "Profit maximal",
    "maximum gain": "gain maximal",
    "Maximum Loss": "Perte maximale",
    "maximum risk": "risque maximal",
    "Guaranteed Min Profit": "Profit min. garanti",
    "minimum gain (no loss)": "gain minimal (sans perte)",
    "no downside risk": "aucun risque de perte",
    "Breakeven Prices": "Prix de breakeven",
    "at expiration": "à maturité",
    "No Positions": "Aucune position",
    "Add positions using the sidebar to begin analysis": (
        "Ajoutez des positions dans la barre latérale pour commencer l’analyse"
    ),
    "Stock position only - add options to create a strategy": (
        "Position en actions uniquement — ajoutez des options pour créer une stratégie"
    ),
    "Vary By": "Faire varier",
    "Vary by:": "Faire varier :",
    "Days to Expiration": "Jours jusqu’à maturité (DTE)",
    "· Fixed IV: 25%": "· IV fixe : 25 %",
    "Implied Volatility": "Volatilité implicite (IV)",
    "· Fixed DTE: 31 days": "· DTE fixe : 31 jours",
    "Strike Price": "Prix d’exercice (Strike)",
    "Unlimited Risk Position": "Position à risque illimité",
    "This position has theoretically unlimited loss potential. Consider adding protective positions.": (
        "Cette position présente un potentiel de perte théoriquement illimité. "
        "Envisagez d’ajouter des positions de protection."
    ),
    "Defined Risk Position": "Position à risque défini",
    "This position has unlimited profit potential with limited, defined risk.": (
        "Cette position offre un potentiel de profit illimité pour un risque limité et défini."
    ),
    # -----------------------------------------------------------------------
    # Charts: P&L, Greeks, Exotics, 3D Surface
    # -----------------------------------------------------------------------
    "No positions — add a leg in the sidebar to see the payoff diagram.": (
        "Aucune position — ajoutez une jambe dans la barre latérale pour afficher le diagramme de payoff."
    ),
    "No positions — add a leg in the sidebar to see the Greeks.": (
        "Aucune position — ajoutez une jambe dans la barre latérale pour afficher les Greeks."
    ),
    "No positions — add a leg in the sidebar to see the 3D surface.": (
        "Aucune position — ajoutez une jambe dans la barre latérale pour afficher la surface 3D."
    ),
    "Path-dependent legs: both conditional outcomes are overlaid on the payoff chart below (each shown only over the region where it can occur), so you can compare them without toggling.": (
        "Jambes path-dependent : les deux scénarios conditionnels sont superposés sur le graphique de payoff "
        "ci-dessous (chacun tracé uniquement sur sa zone réalisable), afin de les comparer sans basculer."
    ),
    "Second-order Greeks (vanna, volga, charm, veta) are not defined for the exotic legs in this position, so they are hidden here rather than drawn as flat zeros. First-order Greeks remain available in the Greeks tab.": (
        "Les Greeks de 2e ordre (vanna, volga, charm, veta) ne sont pas définis pour les jambes exotiques "
        "de cette position ; ils sont donc masqués ici plutôt que tracés à zéro. Les Greeks de 1er ordre "
        "restent disponibles dans l’onglet dédié."
    ),
    "Third-order Greeks (speed, zomma, color, ultima) are not defined for the exotic legs in this position, so they are hidden here rather than drawn as flat zeros. First-order Greeks remain available in the Greeks tab.": (
        "Les Greeks de 3e ordre (speed, zomma, color, ultima) ne sont pas définis pour les jambes exotiques "
        "de cette position ; ils sont donc masqués ici plutôt que tracés à zéro. Les Greeks de 1er ordre "
        "restent disponibles dans l’onglet dédié."
    ),
    "Strike variation is not available for exotic options (DTE and IV variation still work).": (
        "La variation du strike n’est pas disponible pour les options exotiques "
        "(les variations DTE et IV restent actives)."
    ),
    "Show Legs": "Afficher les jambes",
    "Display Greeks for each leg separately (dotted lines) alongside the aggregate (solid line)": (
        "Afficher les Greeks de chaque jambe séparément (pointillés) en plus de l’agrégat (ligne pleine)"
    ),
    "Underlying Price": "Prix du sous-jacent",
    "Underlying Price ($)": "Prix du sous-jacent ($)",
    "Underlying:": "Sous-jacent :",
    "Profit / Loss ($)": "Profit / Perte ($)",
    "Current Price": "Prix actuel",
    "P&L at Expiration": "P&L à maturité",
    "At Expiration": "À maturité",
    "P&L at Expiry:": "P&L à maturité :",
    "Max Profit:": "Profit max. :",
    "Max Loss:": "Perte max. :",
    "Days to Expiration:": "Jours avant maturité (DTE) :",
    "Days to Expiration: ": "Jours avant maturité (DTE) : ",
    "Implied Volatility:": "Volatilité implicite (IV) :",
    "Implied Volatility: ": "Volatilité implicite (IV) : ",
    "Strike Price:": "Strike :",
    "Strike Price: ": "Strike : ",
    "DTE (days)": "DTE (jours)",
    "DTE (days):": "DTE (jours) :",
    "IV (%):": "IV (%) :",
    "Strike (% of Spot)": "Strike (% du spot)",
    "Strike (% of Spot):": "Strike (% du spot) :",
    "Option Price (V)": "Prix de l’option (V)",
    "Option Price (V):": "Prix de l’option (V) :",
    "Option Price": "Prix de l’option",
    "Option Price ($)": "Prix de l’option ($)",
    "Exotic vs Vanilla Price": "Prix exotique vs vanille",
    "Exotic Price:": "Prix exotique :",
    "Vanilla Price:": "Prix vanille :",
    "Price:": "Prix :",
    "Vanilla": "Vanille",
    "Exotic": "Exotique",
    "Vanilla Payoff": "Payoff vanille",
    "Vanilla Payoff (upper bound)": "Payoff vanille (borne supérieure)",
    "Terminal Payoff at Expiration": "Payoff terminal à maturité",
    "Illustrative Asian Payoff": "Payoff asiatique illustratif",
    "Illustrative Lookback Payoff": "Payoff lookback illustratif",
    "Note: Geometric averaging compresses payoff by 1/√3. Actual payoff depends on price path.": (
        "Note : la moyenne géométrique comprime le payoff d’un facteur 1/√3. "
        "Le payoff réel dépend de la trajectoire du prix."
    ),
    "Floating lookback: call pays S_T - min(S). Always ITM. Curve assumes 10% path excursion from spot.": (
        "Lookback flottant : le call paie S_T - min(S). Toujours ITM. "
        "La courbe suppose une excursion de 10 % par rapport au spot."
    ),
    "Fixed lookback payoff: max(M_max - K, 0) for call. Vanilla payoff shown as lower bound; upper curve assumes 10% path excursion.": (
        "Payoff lookback fixe : max(M_max - K, 0) pour un call. Payoff vanille en borne inférieure ; "
        "la courbe supérieure suppose une excursion de 10 %."
    ),
    "No exotic legs in the portfolio. Add an exotic option from the sidebar to see analysis here.": (
        "Aucune jambe exotique dans le portefeuille. Ajoutez une option exotique dans la barre latérale "
        "pour afficher l’analyse."
    ),
    "Select exotic leg to analyze": "Sélectionner la jambe exotique à analyser",
    "Surface Configuration": "Configuration de la surface",
    "Select which Greek to visualize": "Sélectionner le Greek à visualiser",
    "Color Scheme": "Palette de couleurs",
    "Choose the color palette for the surface": "Choisir la palette de couleurs de la surface",
    "Current Parameters": "Paramètres actuels",
    "Greek:": "Greek :",
    "Varying:": "Variable :",
    "Options:": "Options :",
    "Stock:": "Action :",
    "Yes": "Oui",
    "No": "Non",
    "3D Navigation": "Navigation 3D",
    "Rotate:": "Rotation :",
    "Zoom:": "Zoom :",
    "Left click + drag": "Clic gauche + glisser",
    "Scroll wheel": "Molette de la souris",
    "Pan:": "Déplacement :",
    "Right click + drag": "Clic droit + glisser",
    # Discrete-event scenario labels
    "Chose the call": "Call choisi",
    "Chose the put": "Put choisi",
    "Chose call": "Call choisi",
    "Chose put": "Put choisi",
    "Never activated — stayed in the corridor": "Jamais activée — restée dans le corridor",
    "Activated — touched a barrier": "Activée — barrière touchée",
    "Stayed in the corridor [L, U]": "Restée dans le corridor [L, U]",
    "Knocked out — touched a barrier": "Désactivée (knock-out) — barrière touchée",
    "Never activated — never rose to the barrier": "Jamais activée — barrière haute non touchée",
    "Activated — rose to the barrier": "Activée — barrière haute touchée",
    "Never activated — never fell to the barrier": "Jamais activée — barrière basse non touchée",
    "Activated — fell to the barrier": "Activée — barrière basse touchée",
    "Survived — never rose to the barrier": "Active — barrière haute non touchée",
    "Knocked out — rose to the barrier": "Désactivée (knock-out) — barrière haute touchée",
    "Survived — never fell to the barrier": "Active — barrière basse non touchée",
    "Knocked out — fell to the barrier": "Désactivée (knock-out) — barrière basse touchée",
    "Barrier not touched": "Barrière non touchée",
    "Barrier touched": "Barrière touchée",
    "Not touched": "Non touchée",
    "Touched": "Touchée",
    "Stayed in corridor": "Restée dans le corridor",
    "Touched a barrier": "Barrière touchée",
    "Not touched in window": "Non touchée dans la fenêtre",
    "Touched in window": "Touchée dans la fenêtre",
    "Barrier not hit": "Barrière non franchie",
    "Barrier hit": "Barrière franchie",
    # -----------------------------------------------------------------------
    # Reference Guide (guide_formula.py)
    # -----------------------------------------------------------------------
    "The Complete Guide to Option Pricing": "Guide complet du pricing d’options",
    "Black-Scholes Theory & Greeks Encyclopedia": "Théorie de Black-Scholes et encyclopédie des Greeks",
    "Foundation": "Fondements",
    "Trading Applications": "Applications de trading",
    "## The Black-Scholes-Merton Framework": "## Le cadre de Black-Scholes-Merton",
    "Historical Context": "Contexte historique",
    "Published in 1973 by Fischer Black, Myron Scholes, and Robert Merton, the Black-Scholes model revolutionized financial markets by providing the first closed-form solution for pricing European options. This breakthrough earned Scholes and Merton the 1997 Nobel Prize in Economics (Black had passed away in 1995).": (
        "Publié en 1973 par Fischer Black, Myron Scholes et Robert Merton, le modèle de Black-Scholes "
        "a révolutionné les marchés financiers en fournissant la première formule fermée pour le pricing "
        "d’options européennes. Cette avancée a valu à Scholes et Merton le prix Nobel d’économie en 1997 "
        "(Black étant décédé en 1995)."
    ),
    "### Model Assumptions": "### Hypothèses du modèle",
    "Market Assumptions": "Hypothèses de marché",
    "No arbitrage:": "Absence d’arbitrage :",
    "Risk-free profits impossible": "Aucun profit sans risque possible",
    "Frictionless markets:": "Marchés sans friction :",
    "No transaction costs or taxes": "Aucun coût de transaction ni impôt",
    "Continuous trading:": "Cotation continue :",
    "Assets trade without interruption": "Les actifs s’échangent sans interruption",
    "Short selling:": "Vente à découvert :",
    "Allowed without restrictions": "Autorisée sans restriction",
    "Divisibility:": "Divisibilité :",
    "Assets infinitely divisible": "Actifs infiniment divisibles",
    "Asset Assumptions": "Hypothèses sur l’actif",
    "Log-normal prices:": "Prix log-normaux :",
    "S follows geometric Brownian motion": "S suit un mouvement brownien géométrique",
    "Constant volatility:": "Volatilité constante :",
    "sigma fixed over option life": "sigma fixe sur la durée de vie de l’option",
    "Constant rates:": "Taux constants :",
    "Risk-free rate r fixed": "Taux sans risque r constant",
    "No dividends:": "Sans dividende :",
    "Or known continuous dividend yield": "Ou rendement continu du dividende connu",
    "European exercise:": "Exercice européen :",
    "Exercise only at expiry": "Exercice uniquement à maturité",
    "### The Pricing Formula": "### La formule de pricing",
    "Black-Scholes Pricing Equations": "Équations de pricing de Black-Scholes",
    "#### Call Option": "#### Option Call",
    "#### Put Option": "#### Option Put",
    "#### Key Components": "#### Composantes clés",
    "Variable Definitions": "Définition des variables",
    "Current underlying asset price (spot price)": "Prix actuel du sous-jacent (prix spot)",
    "Strike price (exercise price)": "Strike (prix d’exercice)",
    "Time to expiration (in years)": "Temps jusqu’à maturité (en années)",
    "Risk-free interest rate (continuously compounded)": "Taux d’intérêt sans risque (en composition continue)",
    "Continuous dividend yield": "Rendement continu du dividende",
    "Volatility (annualized standard deviation of returns)": "Volatilité (écart-type annualisé des rendements)",
    "Cumulative standard normal distribution function": "Fonction de répartition de la loi normale centrée réduite",
    "### Understanding the Formula": "### Comprendre la formule",
    "Intuitive Interpretation": "Interprétation intuitive",
    "The Black-Scholes formula can be understood as an expected payoff calculation:": (
        "La formule de Black-Scholes peut s’interpréter comme le calcul d’un payoff espéré :"
    ),
    "= Probability the option expires in-the-money (risk-neutral)": (
        "= Probabilité risque-neutre que l’option expire ITM"
    ),
    "= Delta-weighted probability (accounts for expected stock movement)": (
        "= Probabilité pondérée par le delta (intègre la dynamique espérée du sous-jacent)"
    ),
    "= Present value of expected strike payment": (
        "= Valeur actuelle du paiement espéré du strike"
    ),
    "= Present value of expected stock receipt": (
        "= Valeur actuelle de la réception espérée de l’actif"
    ),
    "The option price is the difference between what you expect to receive and what you expect to pay, discounted to present value.": (
        "Le prix de l’option est la différence entre ce que vous espérez recevoir et ce que vous espérez payer, "
        "actualisée à aujourd’hui."
    ),
    "### Put-Call Parity": "### Parité Put-Call",
    "Fundamental Relationship": "Relation fondamentale",
    "Put-call parity is a no-arbitrage relationship that must hold for European options:": (
        "La parité put-call est une relation d’absence d’arbitrage qui doit être vérifiée pour les options européennes :"
    ),
    "This relationship implies: - A call and put with the same strike and expiry are intimately connected - You can synthetically create any option from the others - Violations create arbitrage opportunities (rare and short-lived)": (
        "Cette relation implique que :\n"
        "- Un call et un put de même strike et même maturité sont intimement liés\n"
        "- On peut répliquer synthétiquement n’importe quelle option à partir des autres instruments\n"
        "- Toute violation crée une opportunité d’arbitrage (rare et éphémère)"
    ),
    "Synthetic Position Construction": "Construction de positions synthétiques",
    "| **Target** | **Construction** | |-----------|------------------| | Synthetic Long Call | Buy Put + Buy Stock + Borrow PV(K) | | Synthetic Long Put | Buy Call + Short Stock + Lend PV(K) | | Synthetic Long Stock | Buy Call + Sell Put + Lend PV(K) | | Synthetic Short Stock | Sell Call + Buy Put + Borrow PV(K) |": (
        "| **Cible** | **Construction** |\n"
        "|-----------|------------------|\n"
        "| Long Call synthétique | Achat Put + Achat Action + Emprunt VA(K) |\n"
        "| Long Put synthétique | Achat Call + Vente Action + Prêt VA(K) |\n"
        "| Long Action synthétique | Achat Call + Vente Put + Prêt VA(K) |\n"
        "| Short Action synthétique | Vente Call + Achat Put + Emprunt VA(K) |"
    ),
    "Standard Normal Distribution Properties": "Propriétés de la loi normale centrée réduite",
    "#### Key Relationships": "#### Relations clés",
    "**Symmetry Properties:**": "**Propriétés de symétrie :**",
    "**Density Function (PDF):**": "**Fonction de densité (PDF) :**",
    "**CDF Relationship:**": "**Lien avec la fonction de répartition (CDF) :**",
    "Key Identity for Greeks:": "Identité clé pour les Greeks :",
    "The relationship between N(d1) and N(d2) appears frequently in Greek calculations:": (
        "La relation entre N(d1) et N(d2) intervient fréquemment dans le calcul des Greeks :"
    ),
    # First-order Greeks guide
    "## First-Order Greeks": "## Greeks de 1er ordre",
    "First-order Greeks measure the sensitivity of option price to changes in a single underlying variable. They form the foundation of options risk management and are essential for delta hedging and portfolio construction.": (
        "Les Greeks de 1er ordre mesurent la sensibilité du prix de l’option à la variation d’une seule "
        "variable sous-jacente. Ils forment le socle de la gestion des risques sur options et sont "
        "indispensables au delta hedging et à la construction de portefeuille."
    ),
    "### Quick Reference": "### Mémento rapide",
    "Price sensitivity": "Sensibilité au spot",
    "Delta sensitivity": "Sensibilité du delta",
    "Vol sensitivity": "Sensibilité à la vol.",
    "Time decay": "Érosion temporelle",
    "Rate sensitivity": "Sensibilité aux taux",
    "### Delta - Directional Exposure": "### Delta — Exposition directionnelle",
    "Delta measures the rate of change of option value with respect to changes in the underlying asset price. It is the most fundamental Greek and serves multiple purposes: 1. **Hedge ratio:** Number of shares needed to delta-hedge the option 2. **Probability proxy:** Approximate probability of expiring ITM 3. **Equivalent position:** Dollar exposure in terms of stock shares": (
        "Le delta mesure le taux de variation de la valeur de l’option par rapport au prix du sous-jacent. "
        "C’est le Greek le plus fondamental, utilisé à plusieurs titres :\n\n"
        "1. **Ratio de hedge :** nombre d’actions nécessaires pour delta-hedger l’option\n"
        "2. **Approximation de probabilité :** probabilité approximative d’expirer ITM\n"
        "3. **Position équivalente :** exposition en dollars exprimée en actions"
    ),
    "Range:": "Plage :",
    "#### Mathematical Definition": "#### Définition mathématique",
    "**Call Delta:**": "**Delta du Call :**",
    "**Put Delta:**": "**Delta du Put :**",
    "#### Delta Behavior by Moneyness": "#### Comportement du Delta selon la moneyness",
    "| **Moneyness** | **Call Delta** | **Put Delta** | **Interpretation** | |--------------|----------------|---------------|-------------------| | Deep ITM | approaches 1.0 | approaches -1.0 | Behaves like stock | | ATM | approximately 0.5 | approximately -0.5 | 50/50 probability | | Deep OTM | approaches 0.0 | approaches 0.0 | Minimal exposure |": (
        "| **Moneyness** | **Delta Call** | **Delta Put** | **Interprétation** |\n"
        "|--------------|----------------|---------------|-------------------|\n"
        "| Deep ITM | tend vers 1,0 | tend vers -1,0 | Se comporte comme l’action |\n"
        "| ATM | environ 0,5 | environ -0,5 | Probabilité ~50/50 |\n"
        "| Deep OTM | tend vers 0,0 | tend vers 0,0 | Exposition minimale |"
    ),
    "Delta Trading Insights": "Points clés de trading — Delta",
    "**Delta Hedging:** - To delta-hedge a long call, short Delta shares of stock - To delta-hedge a long put, buy |Delta| shares of stock - Hedge must be rebalanced as delta changes (gamma risk) **Delta as Probability:** - N(d2) is the exact risk-neutral probability of ITM expiry - Delta approximately equals N(d1) is slightly higher due to stock drift adjustment - The difference becomes significant for longer-dated options **Position Delta:** - Long calls have positive delta (bullish) - Long puts have negative delta (bearish) - Portfolio delta = sum of individual position deltas x quantity **Dollar Delta:** - Dollar Delta = Delta x S x Position Size - Represents the equivalent dollar notional exposure in the underlying (P&L for a 1% move ≈ Dollar Delta x 0.01; P&L for a $1 move ≈ Delta x Position Size)": (
        "**Delta Hedging :**\n"
        "- Pour delta-hedger un call long, vendre à découvert Delta actions\n"
        "- Pour delta-hedger un put long, acheter |Delta| actions\n"
        "- Le hedge doit être rebalancé lorsque le delta évolue (risque gamma)\n\n"
        "**Delta comme probabilité :**\n"
        "- N(d2) est la probabilité risque-neutre exacte d’expirer ITM\n"
        "- Le delta ≈ N(d1) est légèrement supérieur en raison de l’ajustement de drift\n"
        "- L’écart devient notable pour les options à maturité longue\n\n"
        "**Delta de position :**\n"
        "- Les calls long ont un delta positif (haussier)\n"
        "- Les puts long ont un delta négatif (baissier)\n"
        "- Delta du portefeuille = somme des deltas individuels × quantité\n\n"
        "**Dollar Delta :**\n"
        "- Dollar Delta = Delta × S × Taille de position\n"
        "- Représente l’exposition notionnelle équivalente en dollars sur le sous-jacent (P&L pour +1 % ≈ Dollar Delta × 0,01, P&L pour +1 $ ≈ Delta × Taille de position)"
    ),
    "### Gamma - Convexity": "### Gamma — Convexité",
    "Gamma measures the rate of change of delta with respect to changes in the underlying price. It represents the **convexity** or **curvature** of the option's price profile and is identical for calls and puts with the same parameters. High gamma means delta changes rapidly, requiring frequent hedge adjustments.": (
        "Le gamma mesure le taux de variation du delta par rapport au prix du sous-jacent. Il représente la "
        "**convexité** ou la **courbure** du profil de prix de l’option et est identique pour un call et un put "
        "de mêmes paramètres.\n\n"
        "Un gamma élevé signifie que le delta varie rapidement, nécessitant des ajustements fréquents du hedge."
    ),
    "Always positive": "Toujours positif",
    "for long options": "pour les options long",
    "Maximum at ATM": "Maximal à l’ATM",
    "Increases": "Augmente",
    "near expiry": "à l’approche de la maturité",
    "#### Gamma Characteristics": "#### Caractéristiques du Gamma",
    "ATM Options": "Options ATM",
    "Highest gamma - delta changes most rapidly around the strike price": (
        "Gamma maximal — le delta varie le plus vite autour du strike"
    ),
    "Near Expiry": "Proche de la maturité",
    "Gamma spikes for ATM options as time compresses uncertainty": (
        "Le gamma s’envole pour les options ATM à mesure que le temps comprime l’incertitude"
    ),
    "ITM/OTM Options": "Options ITM/OTM",
    "Lower gamma - delta is relatively stable": (
        "Gamma plus faible — le delta reste relativement stable"
    ),
    "Gamma Trading Insights": "Points clés de trading — Gamma",
    "**Gamma Scalping:** - Long gamma positions profit from realized volatility > implied volatility - Delta-hedge frequently to \"scalp\" profits from price movements - P&L from gamma: 0.5 x Gamma x (Delta S)^2 per rebalance **Gamma Risk:** - Short gamma positions (sold options) face unlimited risk from large moves - Near expiry, short gamma on ATM options is extremely dangerous - Known as \"gamma risk\" or \"pin risk\" **Dollar Gamma:** - Dollar Gamma = 0.5 x Gamma x S^2 x (0.01)^2 - Approximate convexity P&L for a 1% move in the underlying (ΔS = 0.01 x S) **Gamma-Theta Relationship:** - Long gamma comes with negative theta (time decay cost) - This is the fundamental gamma-theta tradeoff - You pay theta to be long gamma (insurance premium)": (
        "**Gamma Scalping :**\n"
        "- Les positions long gamma profitent lorsque la volatilité réalisée > volatilité implicite\n"
        "- Rebalancer fréquemment le delta hedge pour « scalper » les variations du spot\n"
        "- P&L issu du gamma : 0,5 × Gamma × (ΔS)² par rebalancement\n\n"
        "**Risque Gamma :**\n"
        "- Les positions short gamma (options vendues) subissent un risque majeur lors de forts mouvements\n"
        "- Près de la maturité, être short gamma sur des options ATM est extrêmement risqué\n"
        "- C’est le « risque gamma » ou « pin risk »\n\n"
        "**Dollar Gamma :**\n"
        "- Dollar Gamma = 0,5 × Gamma × S² × (0,01)²\n"
        "- P&L de convexité approximatif pour un mouvement de 1 % du sous-jacent (ΔS = 0,01 × S)\n\n"
        "**Relation Gamma-Theta :**\n"
        "- Être long gamma s’accompagne d’un theta négatif (coût du passage du temps)\n"
        "- C’est l’arbitrage fondamental gamma-theta\n"
        "- On paie le theta pour détenir la convexité du gamma (prime d’assurance)"
    ),
    "### Vega - Volatility Sensitivity": "### Vega — Sensibilité à la volatilité",
    "Vega measures the sensitivity of option value to changes in implied volatility. Unlike the Greek letter name suggests, vega is not actually a Greek letter - it was invented by options traders. Vega is identical for calls and puts with the same parameters, and is always positive for long option positions.": (
        "Le vega mesure la sensibilité de la valeur de l’option aux variations de la volatilité implicite. "
        "Contrairement à ce que son nom laisse penser, vega n’est pas une lettre grecque — le terme a été "
        "inventé par les traders d’options.\n\n"
        "Le vega est identique pour un call et un put de mêmes paramètres, et toujours positif pour les positions long."
    ),
    "Expressed per 1%": "Exprimé pour 1 %",
    "change in IV": "de variation d’IV",
    "with time to expiry": "avec la maturité",
    "#### Vega Characteristics": "#### Caractéristiques du Vega",
    "| **Factor** | **Effect on Vega** | **Intuition** | |-----------|-------------------|---------------| | Time to Expiry up | Vega up | More time for volatility to matter | | ATM vs OTM | ATM highest | Most uncertainty about final payoff | | Volatility up | Complex | Can increase or decrease vega |": (
        "| **Facteur** | **Effet sur le Vega** | **Intuition** |\n"
        "|-----------|-------------------|---------------|\n"
        "| Maturité en hausse | Vega en hausse | Plus de temps pour que la volatilité joue |\n"
        "| ATM vs OTM | Maximal à l’ATM | Incertitude maximale sur le payoff final |\n"
        "| Volatilité en hausse | Complexe | Peut augmenter ou diminuer le vega |"
    ),
    "Vega Trading Insights": "Points clés de trading — Vega",
    "**Volatility Trading:** - Long vega = betting that realized or implied volatility will increase - Short vega = betting that volatility will decrease - Straddles and strangles are common vega plays **Vega Decay:** - Vega decreases as expiration approaches (unlike gamma) - Long-dated options have more vega exposure - Use LEAPS for maximum vega exposure **Weighted Vega:** - Adjust vega by time: Weighted Vega = Vega x sqrt(30/DTE) - Normalizes vega across different expirations - Useful for calendar spread analysis **Volatility Term Structure:** - Different expirations have different implied volatilities - Calendar spreads trade the vol term structure - Vega exposure depends on which expiration you're in": (
        "**Trading de volatilité :**\n"
        "- Long vega = pari sur une hausse de la volatilité réalisée ou implicite\n"
        "- Short vega = pari sur une baisse de la volatilité\n"
        "- Les straddles et strangles sont des stratégies vega classiques\n\n"
        "**Décroissance du Vega :**\n"
        "- Le vega diminue à l’approche de la maturité (contrairement au gamma)\n"
        "- Les options longues ont une exposition vega plus forte\n"
        "- Les LEAPS maximisent l’exposition vega\n\n"
        "**Vega pondéré :**\n"
        "- Ajustement temporel : Vega pondéré = Vega × sqrt(30/DTE)\n"
        "- Normalise le vega entre différentes maturités\n"
        "- Utile pour analyser les calendar spreads\n\n"
        "**Structure par terme de la volatilité :**\n"
        "- Chaque maturité possède sa propre volatilité implicite\n"
        "- Les calendar spreads jouent la structure par terme de la vol.\n"
        "- L’exposition vega dépend de l’échéance détenue"
    ),
    "### Theta - Time Decay": "### Theta — Érosion temporelle",
    "Theta measures the rate of change of option value with respect to the passage of time, holding all else constant. It represents the **time decay** or **time erosion** of an option's extrinsic value. Theta is typically expressed as the dollar amount the option loses per day.": (
        "Le theta mesure le taux de variation de la valeur de l’option avec le passage du temps, "
        "toutes choses égales par ailleurs. Il représente la **décroissance temporelle** (time decay) "
        "de la valeur temps de l’option.\n\n"
        "Le theta s’exprime généralement en dollars perdus par jour."
    ),
    "Usually negative": "Généralement négatif",
    "Accelerates": "S’accélère",
    "ATM options": "Les options ATM",
    "decay fastest": "s’érodent le plus vite",
    "**Call Theta:**": "**Theta du Call :**",
    "**Put Theta:**": "**Theta du Put :**",
    "#### Time Decay Characteristics": "#### Caractéristiques de l’érosion temporelle",
    "Theta Acceleration": "Accélération du Theta",
    "Time decay is not linear - it accelerates as expiration approaches. The \"square root of time\" relationship means an option loses more value in its final weeks than in earlier periods.": (
        "L’érosion temporelle n’est pas linéaire — elle s’accélère à l’approche de l’échéance. "
        "La loi en « racine carrée du temps » implique qu’une option perd davantage de valeur "
        "durant ses dernières semaines qu’au début de sa vie."
    ),
    "Weekend Decay": "Effet week-end",
    "Markets price in weekend decay over the week. Some models suggest Friday afternoons have higher theta, while others spread it evenly. Earnings and events create similar dynamics.": (
        "Les marchés intègrent la décroissance du week-end au fil de la semaine. Certains modèles concentrent "
        "un theta plus fort le vendredi après-midi, tandis que d’autres le lissent. Les publications de résultats "
        "et événements créent des dynamiques similaires."
    ),
    "Theta Trading Insights": "Points clés de trading — Theta",
    "**Theta Collection Strategies:** - Covered calls: Collect theta while owning stock - Cash-secured puts: Collect theta while waiting to buy - Iron condors: Collect theta from both sides - Calendar spreads: Long far-dated, short near-dated **Theta-Gamma Tradeoff:** - Theta approximately equals -0.5 x Gamma x S^2 x sigma^2 (approximately, for ATM options) - This relationship shows theta \"pays\" for gamma - You cannot be long gamma without paying theta **Daily Theta:** - Divide annual theta by 365 for daily theta - Some use 252 (trading days) for more accuracy - Adjust for weekends and holidays **Theta Burn Rate:** - ATM options: lose approximately 1/sqrt(T) of their value per day - Weekend/holiday adjustment may be needed - Implied volatility changes can offset theta": (
        "**Stratégies de collecte de Theta :**\n"
        "- Covered calls : encaisser le theta en détenant l’action\n"
        "- Cash-secured puts : encaisser le theta en attendant d’acheter le titre\n"
        "- Iron condors : encaisser le theta des deux côtés\n"
        "- Calendar spreads : long maturité lointaine, short maturité proche\n\n"
        "**Arbitrage Theta-Gamma :**\n"
        "- Theta ≈ -0,5 × Gamma × S² × σ² (approximation pour les options ATM)\n"
        "- Cette relation montre que le theta « finance » le gamma\n"
        "- On ne peut pas être long gamma sans payer de theta\n\n"
        "**Theta journalier :**\n"
        "- Diviser le theta annuel par 365 pour obtenir le theta journalier\n"
        "- Certains desks utilisent 252 jours de bourse pour plus de précision\n"
        "- Ajuster pour les week-ends et jours fériés\n\n"
        "**Vitesse d’érosion :**\n"
        "- Options ATM : perte proportionnelle à 1/√T par jour\n"
        "- Un ajustement week-end/jours fériés peut être nécessaire\n"
        "- Les variations d’IV peuvent compenser l’effet du theta"
    ),
    "### Rho - Interest Rate Sensitivity": "### Rho — Sensibilité aux taux d’intérêt",
    "Rho measures the sensitivity of option value to changes in the risk-free interest rate. While often considered the \"forgotten Greek\" due to typically stable interest rates, rho becomes important for long-dated options and in changing rate environments.": (
        "Le rho mesure la sensibilité de la valeur de l’option aux variations du taux sans risque. "
        "Souvent considéré comme le « Greek oublié » lorsque les taux sont stables, le rho devient "
        "déterminant sur les options longues et dans les régimes de variation des taux."
    ),
    "Calls:": "Calls :",
    "Positive rho": "Rho positif",
    "Puts:": "Puts :",
    "Negative rho": "Rho négatif",
    "Larger": "Plus élevé",
    "for longer maturities": "pour les maturités longues",
    "**Call Rho:**": "**Rho du Call :**",
    "**Put Rho:**": "**Rho du Put :**",
    "Rho Trading Insights": "Points clés de trading — Rho",
    "**Why Calls Have Positive Rho:** - Higher rates -> higher forward price -> calls worth more - Higher rates -> lower PV of strike -> calls worth more **Why Puts Have Negative Rho:** - Higher rates -> lower PV of strike -> puts worth less - Higher rates -> higher cost of carry on stock -> offsetting effect **When Rho Matters:** - LEAPS and other long-dated options - Periods of Fed rate changes - Cross-currency options - Fixed income derivatives **Dividend Rho (phi):** - Sensitivity to dividend yield changes - phi_call = -T x S x e^(-qT) x N(d1) - phi_put = T x S x e^(-qT) x N(-d1)": (
        "**Pourquoi les Calls ont un Rho positif :**\n"
        "- Taux plus élevés -> prix forward plus haut -> calls plus chers\n"
        "- Taux plus élevés -> valeur actuelle du strike plus faible -> calls plus chers\n\n"
        "**Pourquoi les Puts ont un Rho négatif :**\n"
        "- Taux plus élevés -> valeur actuelle du strike plus faible -> puts moins chers\n"
        "- Taux plus élevés -> coût de portage de l’action plus élevé -> effet compensateur\n\n"
        "**Quand le Rho compte :**\n"
        "- LEAPS et options à maturité longue\n"
        "- Périodes de variations des taux directeurs\n"
        "- Options de change (FX)\n"
        "- Dérivés de taux (Fixed Income)\n\n"
        "**Rho dividende (phi) :**\n"
        "- Sensibilité aux variations du rendement du dividende\n"
        "- phi_call = -T × S × e^(-qT) × N(d1)\n"
        "- phi_put = T × S × e^(-qT) × N(-d1)"
    ),
    # Second-order Greeks guide
    "## Second-Order Greeks": "## Greeks de 2e ordre",
    "Second-order Greeks measure how first-order Greeks change with respect to various factors. They are crucial for understanding the stability of hedges and the risks of large market moves. These are essential for sophisticated risk management.": (
        "Les Greeks de 2e ordre mesurent l’évolution des Greeks de 1er ordre face aux différents facteurs "
        "de marché. Ils sont essentiels pour évaluer la stabilité des hedges et le risque lors de forts "
        "mouvements de marché."
    ),
    "Delta-Vol cross": "Croisé Delta-Vol",
    "Vega convexity": "Convexité du Vega",
    "Delta decay": "Érosion du Delta",
    "Vega decay": "Érosion du Vega",
    "### Vanna - Delta-Volatility Cross Sensitivity": "### Vanna — Sensibilité croisée Delta-Volatilité",
    "Vanna measures how delta changes when volatility changes, or equivalently, how vega changes when the underlying price changes. This cross-sensitivity is crucial for understanding how your delta hedge will behave in a volatility shock. Vanna is particularly important for exotic options and volatility trading strategies.": (
        "Le vanna mesure comment le delta varie avec la volatilité, ou de façon équivalente comment le vega "
        "varie avec le spot. Cette sensibilité croisée est cruciale pour anticiper la tenue de votre delta hedge "
        "lors d’un choc de volatilité.\n\n"
        "Le vanna est particulièrement important pour les options exotiques et les stratégies de trading de volatilité."
    ),
    "Equivalent definitions:": "Définitions équivalentes :",
    "Zero at ATM": "Nul à l’ATM",
    "Positive": "Positif",
    "for OTM calls": "pour les calls OTM",
    "*Alternative form:*": "*Forme alternative :*",
    "Vanna Trading Insights": "Points clés de trading — Vanna",
    "**Vanna Sign Convention:** | Position | d2 > 0 (ITM call/OTM put) | d2 < 0 (OTM call/ITM put) | |----------|---------------------------|---------------------------| | Vanna | Negative | Positive | **Practical Implications:** - If vol rises and you're long OTM calls, your delta increases (vanna effect) - Market makers adjust hedges not just for gamma but also for vanna - Vanna flows can amplify or dampen market moves **Vanna Exposure:** - Long risk reversals (long OTM calls, short OTM puts) have significant vanna - Vanna can cause delta hedges to fail in vol spikes - Important for understanding \"vol-of-vol\" risk": (
        "**Convention de signe du Vanna :**\n\n"
        "| Position | d2 > 0 (call ITM / put OTM) | d2 < 0 (call OTM / put ITM) |\n"
        "|----------|---------------------------|---------------------------|\n"
        "| Vanna | Négatif | Positif |\n\n"
        "**Implications pratiques :**\n"
        "- Si la vol. monte et que vous êtes long calls OTM, votre delta augmente (effet vanna)\n"
        "- Les market makers ajustent leurs hedges pour le gamma mais aussi pour le vanna\n"
        "- Les flux vanna peuvent amplifier ou amortir les mouvements de marché\n\n"
        "**Exposition Vanna :**\n"
        "- Les risk reversals long (long call OTM, short put OTM) portent un vanna significatif\n"
        "- Le vanna peut dégrader un delta hedge lors d’un pic de volatilité\n"
        "- Essentiel pour comprendre le risque de « vol-of-vol »"
    ),
    "### Volga (Vomma) - Vega Convexity": "### Volga (Vomma) — Convexité du Vega",
    "Volga (also called Vomma) measures the rate of change of vega with respect to changes in implied volatility. It represents the **convexity of the vega profile** and is important for volatility-of-volatility exposure. A positive volga position benefits from large volatility moves in either direction.": (
        "Le volga (ou vomma) mesure le taux de variation du vega par rapport à la volatilité implicite. "
        "Il représente la **convexité du profil de vega** et pilote l’exposition à la volatilité de la volatilité.\n\n"
        "Une position à volga positif profite des fortes variations de volatilité, à la hausse comme à la baisse."
    ),
    "Maximum": "Maximal",
    "for OTM options": "pour les options OTM",
    "Key for": "Clé pour la",
    "Volga Trading Insights": "Points clés de trading — Volga",
    "**Volga Characteristics:** - ATM options have near-zero volga (d1 approximately 0 or d2 approximately 0) - OTM options have positive volga - Volga is symmetric around ATM **Volga in Practice:** - Long straddles/strangles have positive volga - Beneficial when you expect vol to move significantly - Important for pricing exotic options **Volatility Smile:** - Volga helps explain the volatility smile - OTM options need higher IV to compensate for volga - This creates the characteristic \"smile\" shape **Volga Hedging:** - Dealers must hedge volga exposure - Creates feedback loops in the options market - Contributes to \"volatility clustering\"": (
        "**Caractéristiques du Volga :**\n"
        "- Les options ATM ont un volga proche de zéro (d1 ≈ 0 ou d2 ≈ 0)\n"
        "- Les options OTM ont un volga positif\n"
        "- Le volga est symétrique autour de l’ATM\n\n"
        "**Volga en pratique :**\n"
        "- Les straddles/strangles long ont un volga positif\n"
        "- Favorable lorsqu’on anticipe un fort décalage de volatilité\n"
        "- Crucial pour le pricing d’options exotiques\n\n"
        "**Smile de volatilité :**\n"
        "- Le volga contribue à expliquer le smile de volatilité\n"
        "- Les options OTM exigent une IV plus élevée pour rémunérer leur volga\n"
        "- Cela génère la forme caractéristique en « smile »\n\n"
        "**Hedging du Volga :**\n"
        "- Les desks doivent couvrir leur exposition volga\n"
        "- Crée des boucles de rétroaction sur le marché des options\n"
        "- Contribue au regroupement de volatilité (« volatility clustering »)"
    ),
    "### Charm (Delta Bleed) - Delta Decay": "### Charm (Delta Bleed) — Érosion du Delta",
    "Charm measures the rate of change of delta with respect to time, showing how delta \"bleeds\" or decays as time passes. This is crucial for understanding how your delta hedge will drift even if the underlying price doesn't move. Also known as **DdeltaDtime** or **delta decay**.": (
        "Le charm mesure le taux de variation du delta par rapport au temps, montrant comment le delta "
        "dérive avec l’écoulement du temps. C’est essentiel pour anticiper la dérive de votre delta hedge "
        "même si le spot ne bouge pas.\n\n"
        "Aussi appelé **DdeltaDtime** ou **delta decay**."
    ),
    "Critical near expiry": "Critique près de la maturité",
    "Hedging drift": "Dérive du hedge",
    "**Call Charm:**": "**Charm du Call :**",
    "**Put Charm:**": "**Charm du Put :**",
    "Charm Trading Insights": "Points clés de trading — Charm",
    "**Why Charm Matters:** - Your delta hedge drifts over time even without price movement - Near expiry, charm can cause rapid delta changes - Weekend and overnight charm effects can be significant **Charm Behavior:** | Moneyness | Effect on Call Delta | Effect on Put Delta | |-----------|---------------------|---------------------| | ITM | Delta -> 1 over time | Delta -> -1 over time | | ATM | Relatively stable | Relatively stable | | OTM | Delta -> 0 over time | Delta -> 0 over time | **Overnight Risk:** - Charm tells you how much to adjust hedges overnight - Important for market makers holding positions - Particularly relevant over weekends/holidays": (
        "**Pourquoi le Charm compte :**\n"
        "- Votre delta hedge dérive dans le temps même à spot constant\n"
        "- Près de la maturité, le charm peut provoquer des variations rapides du delta\n"
        "- Les effets de charm sur un week-end ou overnight peuvent être importants\n\n"
        "**Comportement du Charm :**\n\n"
        "| Moneyness | Effet sur le Delta Call | Effet sur le Delta Put |\n"
        "|-----------|---------------------|---------------------|\n"
        "| ITM | Delta -> 1 dans le temps | Delta -> -1 dans le temps |\n"
        "| ATM | Relativement stable | Relativement stable |\n"
        "| OTM | Delta -> 0 dans le temps | Delta -> 0 dans le temps |\n\n"
        "**Risque overnight :**\n"
        "- Le charm indique l’ajustement de hedge nécessaire en overnight\n"
        "- Important pour les market makers portant un book\n"
        "- Particulièrement pertinent avant les week-ends et jours fériés"
    ),
    "### Veta (DvegaDtime) - Vega Decay": "### Veta (DvegaDtime) — Érosion du Vega",
    "Veta measures how vega changes with the passage of time. As expiration approaches, vega typically decreases, but the rate of this decrease varies with moneyness and other factors. Important for calendar spread traders and long-dated option positions.": (
        "Le veta mesure comment le vega évolue avec le passage du temps. À l’approche de la maturité, "
        "le vega diminue généralement, à un rythme qui dépend de la moneyness et d’autres paramètres.\n\n"
        "Important pour les traders de calendar spreads et les positions sur options longues."
    ),
    "Calendar spreads": "Calendar spreads",
    "Term structure": "Structure par terme",
    "Veta Trading Insights": "Points clés de trading — Veta",
    "**Veta in Calendar Spreads:** - Long calendar: long veta (benefit from vega decay difference) - Short calendar: short veta - Veta helps predict how calendar P&L evolves **Veta Characteristics:** - Generally negative: vega decreases over time - Effect is larger for ATM options - Important for LEAPS and long-dated strategies **Practical Application:** - Adjust vega hedges for time decay - Understand calendar spread \"theta-like\" behavior - Plan for vega exposure changes over time": (
        "**Le Veta dans les Calendar Spreads :**\n"
        "- Long calendar : long veta (profite de l’écart d’érosion du vega)\n"
        "- Short calendar : short veta\n"
        "- Le veta aide à anticiper l’évolution du P&L d’un calendar spread\n\n"
        "**Caractéristiques du Veta :**\n"
        "- Généralement négatif : le vega décroît avec le temps\n"
        "- Effet plus marqué sur les options ATM\n"
        "- Important pour les LEAPS et stratégies long terme\n\n"
        "**Application pratique :**\n"
        "- Ajuster les hedges vega à l’érosion temporelle\n"
        "- Comprendre le comportement « quasi-theta » d’un calendar spread\n"
        "- Anticiper l’évolution de l’exposition vega dans le temps"
    ),
    # Third-order Greeks guide
    "## Third-Order Greeks": "## Greeks de 3e ordre",
    "Third-order Greeks measure how second-order Greeks change with respect to various factors. They are primarily used by sophisticated market makers, exotic option traders, and for stress testing large portfolios. While rarely hedged directly, understanding them helps anticipate risk during extreme market conditions.": (
        "Les Greeks de 3e ordre mesurent l’évolution des Greeks de 2e ordre face aux facteurs de marché. "
        "Ils sont surtout utilisés par les desks de market making, les traders d’exotiques et pour les "
        "stress tests de grands books. Rarement hedgés directement, ils permettent d’anticiper les risques "
        "en régime de marché extrême."
    ),
    "Gamma sensitivity": "Sensibilité du Gamma",
    "Gamma-vol cross": "Croisé Gamma-Vol",
    "Gamma decay": "Érosion du Gamma",
    "Vol cubed sensitivity": "Sensibilité vol³",
    "### Speed (DgammaDspot) - Gamma Sensitivity to Price": "### Speed (DgammaDspot) — Sensibilité du Gamma au Spot",
    "Speed measures how gamma changes as the underlying price moves. It indicates whether gamma is increasing or decreasing as the stock moves, which is important for understanding how rapidly your hedge effectiveness changes. Also known as **DgammaDspot** or the third derivative of price with respect to spot.": (
        "Le speed mesure comment le gamma évolue lorsque le spot bouge. Il indique si le gamma augmente "
        "ou diminue avec le mouvement de l’actif, ce qui renseigne sur la vitesse de dégradation du hedge.\n\n"
        "Aussi appelé **DgammaDspot** ou dérivée troisième du prix par rapport au spot."
    ),
    "Third derivative": "Dérivée troisième",
    "Gamma acceleration": "Accélération du Gamma",
    "Large move risk": "Risque de fort mouvement",
    "Speed Trading Insights": "Points clés de trading — Speed",
    "**Speed Characteristics:** - Positive below ATM (gamma rising toward the peak), negative above ATM (gamma falling past the peak) - Tells you whether gamma is increasing or decreasing as price moves - Important for predicting hedge adjustments **Practical Use:** - Anticipate gamma changes during trending markets - Understand convexity risk for large positions - Important for stress testing **Speed vs. Gamma:** - Gamma tells you current convexity - Speed tells you how convexity will change - Together they give a complete picture of price risk": (
        "**Caractéristiques du Speed :**\n"
        "- Positif sous l’ATM (le gamma croît vers le pic), négatif au-dessus (le gamma décroît après le pic)\n"
        "- Indique si le gamma croît ou décroît lorsque le spot évolue\n"
        "- Utile pour anticiper les ajustements de hedge\n\n"
        "**Usage pratique :**\n"
        "- Anticiper l’évolution du gamma en marché directionnel\n"
        "- Évaluer le risque de convexité sur de grosses positions\n"
        "- Important pour les stress tests\n\n"
        "**Speed vs Gamma :**\n"
        "- Le gamma mesure la convexité instantanée\n"
        "- Le speed mesure comment cette convexité va évoluer\n"
        "- Ensemble, ils offrent une vision complète du risque de prix"
    ),
    "### Zomma (DgammaDvol) - Gamma-Volatility Cross": "### Zomma (DgammaDvol) — Croisé Gamma-Volatilité",
    "Zomma measures how gamma changes when implied volatility changes. This cross-Greek is important during volatility shocks, as it tells you whether your gamma exposure will increase or decrease when the market becomes more volatile.": (
        "Le zomma mesure comment le gamma varie lorsque la volatilité implicite change. Ce Greek croisé "
        "est crucial lors des chocs de volatilité, car il indique si votre exposition gamma va augmenter "
        "ou diminuer lorsque le marché devient plus volatil."
    ),
    "Vol shock risk": "Risque de choc de vol.",
    "Cross-gamma": "Gamma croisé",
    "Zomma Trading Insights": "Points clés de trading — Zomma",
    "**Zomma Behavior:** - Positive when |d1*d2| > 1 (far from ATM) - Negative when |d1*d2| < 1 (near ATM) - Zero when d1*d2 = 1 **Vol Spike Scenarios:** - When vol spikes, your gamma exposure changes - Zomma tells you the direction and magnitude - Critical for large option portfolios **Risk Management:** - Include zomma in stress tests - Understand how hedges behave in crises - Important for exotic option pricing": (
        "**Comportement du Zomma :**\n"
        "- Positif quand |d1·d2| > 1 (loin de l’ATM)\n"
        "- Négatif quand |d1·d2| < 1 (proche de l’ATM)\n"
        "- Nul quand d1·d2 = 1\n\n"
        "**Scénarios de pic de volatilité :**\n"
        "- Lors d’un pic de vol., votre exposition gamma change\n"
        "- Le zomma donne le sens et l’ampleur de cette variation\n"
        "- Critique pour les grands portefeuilles d’options\n\n"
        "**Gestion des risques :**\n"
        "- Intégrer le zomma aux stress tests\n"
        "- Comprendre la tenue des hedges en période de crise\n"
        "- Important pour le pricing d’options exotiques"
    ),
    "### Color (Gamma Decay) - Gamma Change Over Time": "### Color (Gamma Decay) — Évolution du Gamma dans le temps",
    "Color measures how gamma changes as time passes. Near expiration, gamma can change dramatically, and color quantifies this rate of change. Critical for understanding the \"pin risk\" as options approach expiration.": (
        "Le color mesure comment le gamma évolue avec le passage du temps. Près de la maturité, le gamma "
        "peut varier brutalement, et le color quantifie ce taux de variation. Essentiel pour appréhender "
        "le « pin risk » à l’approche de l’échéance."
    ),
    "Gamma evolution": "Évolution du Gamma",
    "Expiration dynamics": "Dynamique à l’échéance",
    "Pin risk": "Pin risk",
    "Color Trading Insights": "Points clés de trading — Color",
    "**Color Characteristics:** - Positive near ATM: gamma increases as time passes toward expiry - Accelerates dramatically in final days - Important for weekly options **Pin Risk:** - ATM gamma spikes near expiry - Color quantifies this spike rate - Critical for market makers **Weekend/Overnight:** - Color tells you how much gamma changes overnight - Important for position sizing - Helps anticipate Monday opening risk": (
        "**Caractéristiques du Color :**\n"
        "- Positif près de l’ATM : le gamma augmente à mesure que l’on se rapproche de l’échéance\n"
        "- S’accélère fortement dans les derniers jours\n"
        "- Important pour les options hebdomadaires (weeklies)\n\n"
        "**Pin Risk :**\n"
        "- Le gamma ATM explose près de la maturité\n"
        "- Le color quantifie la vitesse de ce pic\n"
        "- Critique pour les market makers\n\n"
        "**Week-end / Overnight :**\n"
        "- Le color indique la variation du gamma en overnight\n"
        "- Important pour le dimensionnement des positions\n"
        "- Aide à anticiper le risque d’ouverture du lundi"
    ),
    "### Ultima (DvommaDvol) - Third-Order Volatility Sensitivity": (
        "### Ultima (DvommaDvol) — Sensibilité à la volatilité de 3e ordre"
    ),
    "Ultima measures how volga (vomma) changes with respect to volatility. It represents the \"vol of vol of vol\" exposure and is important for understanding tail risk in volatility itself. Primarily used in exotic options pricing and extreme scenario analysis.": (
        "L’ultima mesure comment le volga (vomma) varie par rapport à la volatilité. Il représente l’exposition "
        "« vol de vol de vol » et aide à comprendre le risque extrême sur la volatilité elle-même.\n\n"
        "Utilisé principalement en pricing d’options exotiques et en analyse de scénarios extrêmes."
    ),
    "Tail vol risk": "Risque de queue de vol.",
    "Exotic pricing": "Pricing d’exotiques",
    "Ultima Trading Insights": "Points clés de trading — Ultima",
    "**Ultima Characteristics:** - Highly complex behavior - Important for variance swaps and vol derivatives - Rarely hedged directly **When Ultima Matters:** - Extreme volatility scenarios - Variance swap pricing - Vol surface modeling **Practical Application:** - Stress testing vol exposure - Understanding vol surface dynamics - Exotic option risk assessment": (
        "**Caractéristiques de l’Ultima :**\n"
        "- Comportement très complexe\n"
        "- Important pour les variance swaps et dérivés de volatilité\n"
        "- Rarement hedgé directement\n\n"
        "**Quand l’Ultima compte :**\n"
        "- Scénarios de volatilité extrême\n"
        "- Pricing de variance swaps\n"
        "- Modélisation de la surface de volatilité\n\n"
        "**Application pratique :**\n"
        "- Stress testing de l’exposition vol.\n"
        "- Compréhension de la dynamique de la surface de vol.\n"
        "- Évaluation du risque sur options exotiques"
    ),
    # Trading Applications guide
    "## Trading Applications": "## Applications de trading",
    "Understanding Greeks in isolation is only the first step. This section covers how to apply Greek analysis to real trading scenarios, portfolio construction, and risk management frameworks.": (
        "Comprendre chaque Greek isolément n’est qu’une première étape. Cette section présente comment "
        "appliquer l’analyse des Greeks à des scénarios réels de trading, à la construction de portefeuille "
        "et aux dispositifs de gestion des risques."
    ),
    "### Hedging Strategies": "### Stratégies de hedging",
    "#### Delta Hedging Framework": "#### Cadre du Delta Hedging",
    "Delta hedging is the foundation of options market making and risk management. The goal is to neutralize directional exposure while maintaining other Greek exposures.": (
        "Le delta hedging est le fondement du market making d’options et de la gestion des risques. "
        "L’objectif est de neutraliser l’exposition directionnelle tout en conservant les autres expositions en Greeks."
    ),
    "Continuous Hedging": "Hedging continu",
    "Rebalance as delta changes": "Rebalancer dès que le delta varie",
    "Higher frequency = lower gamma P&L variance": (
        "Fréquence plus élevée = variance plus faible du P&L gamma"
    ),
    "Trade-off: more transaction costs": "Arbitrage : coûts de transaction plus élevés",
    "Discrete Hedging": "Hedging discret",
    "Rebalance at fixed intervals": "Rebalancer à intervalles fixes",
    "Lower costs but more variance": "Coûts moindres mais variance plus élevée",
    "Common: daily or weekly": "Fréquent : quotidien ou hebdomadaire",
    "#### Gamma Hedging": "#### Gamma Hedging",
    "To hedge gamma, you need other options (the underlying only provides delta). The process involves: 1. Calculate portfolio gamma 2. Find offsetting option position 3. Adjust delta hedge for the new options": (
        "Pour hedger le gamma, il faut d’autres options (le sous-jacent n’apporte que du delta). "
        "La démarche consiste à :\n\n"
        "1. Calculer le gamma du portefeuille\n"
        "2. Identifier une position optionnelle compensatrice\n"
        "3. Réajuster le delta hedge suite à l’ajout des nouvelles options"
    ),
    "#### Vega Hedging": "#### Vega Hedging",
    "Vega hedging protects against implied volatility changes:": (
        "Le vega hedging protège contre les variations de la volatilité implicite :"
    ),
    "**Key considerations:** - Different expirations have different vegas (term structure) - ATM options have highest vega per dollar - Calendar spreads can provide vega without gamma": (
        "**Points d’attention :**\n"
        "- Les différentes maturités ont des vegas distincts (structure par terme)\n"
        "- Les options ATM offrent le vega le plus élevé par dollar\n"
        "- Les calendar spreads apportent du vega tout en limitant le gamma"
    ),
    "### Portfolio Greek Management": "### Gestion des Greeks de portefeuille",
    "#### Aggregating Greeks": "#### Agrégation des Greeks",
    "Portfolio Greeks are the weighted sum of individual position Greeks:": (
        "Les Greeks du portefeuille sont la somme pondérée des Greeks de chaque position :"
    ),
    "Where n_i is the position size (positive for long, negative for short).": (
        "Où n_i est la taille de la position (positive pour un long, négative pour un short)."
    ),
    "#### Greek Limits and Targets": "#### Limites et cibles de Greeks",
    "| Greek | Typical Limits | Management Approach | |-------|---------------|---------------------| | Delta | +/- 100 delta per $1M | Continuous hedging | | Gamma | Position-specific | Option spreads | | Vega | +/- 10 vega per $1M | Time spreads | | Theta | Monitor daily P&L | Accept or offset |": (
        "| Greek | Limites usuelles | Approche de gestion |\n"
        "|-------|---------------|---------------------|\n"
        "| Delta | +/- 100 delta par 1 M$ | Hedging continu |\n"
        "| Gamma | Selon la position | Spreads d’options |\n"
        "| Vega | +/- 10 vega par 1 M$ | Calendar spreads |\n"
        "| Theta | Suivi du P&L quotidien | Accepter ou compenser |"
    ),
    "#### P&L Attribution": "#### Attribution de P&L",
    "Daily P&L can be decomposed into Greek contributions:": (
        "Le P&L quotidien peut être décomposé en contributions par Greek :"
    ),
    "Where epsilon represents unexplained P&L (model error, cross-Greeks, etc.).": (
        "Où epsilon représente le P&L inexpliqué (erreur de modèle, Greeks croisés, etc.)."
    ),
    "### Key Greek Relationships": "### Relations clés entre Greeks",
    "#### The Black-Scholes PDE": "#### L’EDP de Black-Scholes",
    "The fundamental relationship between Greeks comes from the Black-Scholes partial differential equation:": (
        "La relation fondamentale entre Greeks découle de l’équation aux dérivées partielles (EDP) de Black-Scholes :"
    ),
    "This equation must hold for any correctly priced option and connects theta, delta, and gamma.": (
        "Cette équation doit être satisfaite par toute option correctement pricée et relie theta, delta et gamma."
    ),
    "#### Gamma-Theta Tradeoff": "#### Arbitrage Gamma-Theta",
    "For ATM options, there's an approximate relationship:": (
        "Pour les options ATM, on dispose de la relation approchée :"
    ),
    "This shows that: - Long gamma costs theta (you pay for convexity) - Short gamma earns theta (you collect for taking convexity risk) - The ratio depends on volatility": (
        "Cela montre que :\n"
        "- Être long gamma coûte du theta (on paie pour la convexité)\n"
        "- Être short gamma rapporte du theta (on est rémunéré pour porter le risque de convexité)\n"
        "- Le ratio dépend directement de la volatilité"
    ),
    "#### Cross-Greek Symmetries": "#### Symétries entre Greeks croisés",
    "| Relationship | Implication | |-------------|-------------| | Vanna = ∂Δ/∂σ = ∂ν/∂S | Delta and vega are connected | | Charm = ∂Δ/∂t = ∂Θ/∂S | Delta decay equals theta sensitivity | | Zomma = ∂Γ/∂σ = ∂Vanna/∂S | Gamma and vanna are connected | | Veta = ∂ν/∂t = ∂Θ/∂σ | Vega decay equals theta-vol sensitivity |": (
        "| Relation | Implication |\n"
        "|-------------|-------------|\n"
        "| Vanna = ∂Δ/∂σ = ∂ν/∂S | Delta et vega sont couplés |\n"
        "| Charm = ∂Δ/∂t = ∂Θ/∂S | L’érosion du delta égale la sensibilité du theta |\n"
        "| Zomma = ∂Γ/∂σ = ∂Vanna/∂S | Gamma et vanna sont couplés |\n"
        "| Veta = ∂ν/∂t = ∂Θ/∂σ | L’érosion du vega égale la sensibilité theta-vol. |"
    ),
    "### Risk Scenarios": "### Scénarios de risque",
    "#### Scenario Analysis Framework": "#### Cadre d’analyse par scénarios",
    "Use Greeks for first-order approximations, but run full revaluation for accuracy:": (
        "Utilisez les Greeks pour les approximations au 1er ordre, mais effectuez une réévaluation complète "
        "pour la précision :"
    ),
    "#### Common Stress Scenarios": "#### Scénarios de stress courants",
    "Market Crash (-20%)": "Krach de marché (-20 %)",
    "Test delta and gamma impact": "Tester l’impact delta et gamma",
    "Vol typically spikes (test vega)": "La volatilité s’envole généralement (tester le vega)",
    "Correlation goes to 1": "Les corrélations convergent vers 1",
    "Vol Spike (VIX +50%)": "Pic de volatilité (VIX +50 %)",
    "Test vega and volga impact": "Tester l’impact vega et volga",
    "Vanna effects on delta": "Effets vanna sur le delta",
    "Margin requirements increase": "Augmentation des appels de marge",
    "#### Greek Limits by Strategy": "#### Limites de Greeks par stratégie",
    "| Strategy | Key Greeks | Risk Focus | |----------|-----------|------------| | Delta Hedging | Gamma, Vanna | Rebalancing frequency | | Vol Trading | Vega, Volga | Term structure | | Theta Collection | Theta, Gamma | Tail risk | | Dispersion | Correlation | Index vs components |": (
        "| Stratégie | Greeks clés | Point de vigilance |\n"
        "|----------|-----------|------------|\n"
        "| Delta Hedging | Gamma, Vanna | Fréquence de rebalancement |\n"
        "| Trading de vol. | Vega, Volga | Structure par terme |\n"
        "| Collecte de Theta | Theta, Gamma | Risque de queue (tail risk) |\n"
        "| Dispersion | Corrélation | Indice vs composantes |"
    ),
    "Final Thoughts": "Conclusion",
    "Greeks are approximations that work well for small moves but break down for large moves. Always combine Greek analysis with full scenario revaluation, stress testing, and common sense. The best risk management combines quantitative tools with qualitative judgment about market conditions and regime changes.": (
        "Les Greeks sont des approximations fiables pour de petits mouvements, mais qui se dégradent lors "
        "de chocs importants. Combinez toujours l’analyse des Greeks avec une réévaluation complète par scénarios, "
        "des stress tests et du bon sens. La meilleure gestion des risques allie outils quantitatifs et jugement "
        "qualitatif sur les conditions de marché et les changements de régime."
    ),
}


# --------------------------------------------------------------------------- #
# Dynamic regex patterns (numbers, interpolated labels, warnings)
# --------------------------------------------------------------------------- #


def _legs_badge_fr(match: re.Match[str]) -> str:
    n = int(match.group(1))
    has_shares = bool(match.group(2))
    noun = "jambe" if n == 1 else "jambes"
    suffix = " + 100 actions" if has_shares else ""
    return f"{n} {noun}{suffix}"


def _leg_label_fr(match: re.Match[str]) -> str:
    prefix = match.group(1) or ""
    num = match.group(2)
    return f"{prefix}Jambe {num}"


_PATTERNS: tuple[tuple[re.Pattern[str], str | object], ...] = (
    # Strategy header leg counter: "2 legs + 100 shares", "1 leg"
    (re.compile(r"^(\d+)\s+legs?(\s*\+\s*100\s+shares)?$"), _legs_badge_fr),
    # Leg header badges: "Leg 1", "+ Leg 2"
    (re.compile(r"^(\+\s*)?Leg (\d+)$"), _leg_label_fr),
    # Exotic leg selector: "Leg 1 — Barrier Option Call K=100.0"
    (re.compile(r"^Leg (\d+) — "), r"Jambe \1 — "),
    # Stock position banners & cards
    (
        re.compile(r"^([\d,]+) shares (LONG|SHORT) @ \$([\d,\.]+)$"),
        r"\1 actions \2 @ $\3",
    ),
    (re.compile(r"^([\d,]+) shares @ \$([\d,\.]+)$"), r"\1 actions @ $\2"),
    # Strike range info pill
    (
        re.compile(r"^· Range: \$([\d,\.]+) - \$([\d,\.]+)$"),
        r"· Plage : $\1 – $\2",
    ),
    # Hovertemplate DTE days
    (re.compile(r"\b(\d+) days\b"), r"\1 jours"),
    # 3D spinner message
    (
        re.compile(r"^Calculating 3D surface for (.+)\.\.\.$"),
        r"Calcul de la surface 3D pour \1...",
    ),
    # Barrier warnings in leg editor
    (
        re.compile(
            r"^Warning: Up-barrier \(([\d\.]+)\) is at or below spot \(([\d\.]+)\) — option is already knocked\.$"
        ),
        r"Attention : la barrière haute (\1) est au niveau ou sous le spot (\2) — l’option est déjà désactivée.",
    ),
    (
        re.compile(
            r"^Warning: Down-barrier \(([\d\.]+)\) is at or above spot \(([\d\.]+)\) — option is already knocked\.$"
        ),
        r"Attention : la barrière basse (\1) est au niveau ou au-dessus du spot (\2) — l’option est déjà désactivée.",
    ),
    # Chart annotations & trace names
    (re.compile(r"^Expiry — "), "Maturité — "),
    (re.compile(r"^barrier ([\d\.]+)$"), r"barrière \1"),
    (re.compile(r"^Barrier = ([\d\.]+)$"), r"Barrière = \1"),
    (re.compile(r"^Trigger K2 = ([\d\.]+)$"), r"Déclencheur K2 = \1"),
    (re.compile(r"^Stock \((Long|Short)\)$"), r"Action (\1)"),
    (re.compile(r"^(.+) \(current\)$"), r"\1 (actuel)"),
    (re.compile(r"^(.+) Payoff$"), r"Payoff \1"),
    # Arithmetic Asian diagram footer note
    (
        re.compile(
            r"^Averaging: A_T = ([\d]+%)·SA \+ ([\d]+%)·S_T \(SA = ([\d\.]+)\) — "
            r"assumes the remaining averaging path sits at S_T\.$"
        ),
        r"Moyennage : A_T = \1·SA + \2·S_T (SA = \3) — suppose que le reste de la trajectoire vaut S_T.",
    ),
    # Structured products dynamic subtexts / bars / errors
    (re.compile(r"^Notional: \$([\d,\.]+)$"), r"Nominal : $\1"),
    (re.compile(r"^([\d,]+) paths$"), r"\1 trajectoires"),
    (re.compile(r"^Bond Floor \(([\d\.]+%)\)$"), r"Plancher obligataire (\1)"),
    (re.compile(r"^Option Value \(([\d\.]+%)\)$"), r"Valeur optionnelle (\1)"),
    (re.compile(r"^Expected Coupon \(([\d\.]+%)\)$"), r"Coupon espéré (\1)"),
    (re.compile(r"^Could not load: (.+)$"), r"Impossible de charger : \1"),
    (re.compile(r"^(\d+(?:\.\d+)?)Y$"), r"\1 ans"),
)


# --------------------------------------------------------------------------- #
# Phrase-level fallback replacements (longest-first, safe multi-word phrases)
# --------------------------------------------------------------------------- #

_PHRASES: tuple[tuple[str, str], ...] = (
    # Scenario labels inside composite trace names ("Expiry — A · B")
    ("Never activated — stayed in the corridor", "Jamais activée — restée dans le corridor"),
    ("Never activated — never rose to the barrier", "Jamais activée — barrière haute non touchée"),
    ("Never activated — never fell to the barrier", "Jamais activée — barrière basse non touchée"),
    ("Knocked out — rose to the barrier", "Désactivée (knock-out) — barrière haute touchée"),
    ("Knocked out — fell to the barrier", "Désactivée (knock-out) — barrière basse touchée"),
    ("Knocked out — touched a barrier", "Désactivée (knock-out) — barrière touchée"),
    ("Survived — never rose to the barrier", "Active — barrière haute non touchée"),
    ("Survived — never fell to the barrier", "Active — barrière basse non touchée"),
    ("Stayed in the corridor [L, U]", "Restée dans le corridor [L, U]"),
    ("Activated — touched a barrier", "Activée — barrière touchée"),
    ("Activated — rose to the barrier", "Activée — barrière haute touchée"),
    ("Activated — fell to the barrier", "Activée — barrière basse touchée"),
    ("Chose the call", "Call choisi"),
    ("Chose the put", "Put choisi"),
    # Structured product hover / tooltip phrases
    ("of notional", "du nominal"),
    ("Bond Floor", "Plancher obligataire"),
    ("Option Value", "Valeur optionnelle"),
    ("Expected Coupon", "Coupon espéré"),
    ("Option Price (V)", "Prix de l’option (V)"),
    # Structured product HTML descriptions (fragments around <b> tags)
    (
        "guarantees return of the notional at maturity (bond floor) while offering participation in the upside. The upside may be capped. Decomposition: zero-coupon bond + call option spread.",
        "garantit le remboursement du nominal à maturité (plancher obligataire) tout en offrant une participation à la hausse, éventuellement plafonnée. Décomposition : obligation zéro-coupon + call spread.",
    ),
    (
        "pays an above-market fixed coupon in exchange for the investor bearing downside risk via a knock-in put. If the underlying breaches the barrier, the investor receives depreciated shares at maturity.",
        "verse un coupon fixe supérieur au marché en contrepartie d’un risque baissier via un put knock-in. Si le sous-jacent franchit la barrière, l’investisseur reçoit des actions dépréciées à maturité.",
    ),
    (
        "pays conditional coupons if the underlying stays above a coupon barrier. If above the autocall trigger at any observation date, it terminates early returning notional + coupon. Capital is at risk via a knock-in put.",
        "verse des coupons conditionnels tant que le sous-jacent reste au-dessus de la barrière coupon. Au-dessus du seuil d’autocall à une date d’observation, il est remboursé par anticipation (nominal + coupon). Le capital est exposé via un put knock-in.",
    ),
    (
        "pays frequent conditional coupons (monthly) with memory feature. If the underlying is above the autocall trigger, it terminates early. Capital is protected by a knock-in put barrier.",
        "verse des coupons conditionnels fréquents (mensuels) avec effet mémoire. Si le sous-jacent dépasse le seuil d’autocall, il est remboursé par anticipation. Le capital est protégé par une barrière put knock-in.",
    ),
    (
        "offers capital protection at maturity plus leveraged participation in the upside. If the underlying touches the upper knock-out barrier, participation is replaced by a fixed rebate.",
        "offre une protection du capital à maturité plus une participation avec effet de levier à la hausse. Si le sous-jacent touche la barrière haute knock-out, la participation est remplacée par un rebate fixe.",
    ),
    (
        "certificate profits from both upside and downside moves (absolute performance). If the knock-in barrier is breached, the investor bears the full downside loss.",
        "profite des mouvements haussiers comme baissiers (performance absolue). Si la barrière knock-in est franchie, l’investisseur supporte l’intégralité de la perte baissière.",
    ),
    (
        "features a growing coupon that increases with time (snowball effect). Combined with autocall trigger and knock-in put for capital protection.",
        "offre un coupon croissant au fil du temps (effet boule de neige), combiné à un seuil d’autocall et à un put knock-in pour la protection du capital.",
    ),
    # Portfolio snapshot decode error phrases
    ("Empty input — paste a setup code or JSON.", "Entrée vide — collez un code de configuration ou du JSON."),
    ("Input is too large.", "L’entrée est trop volumineuse."),
    ("This does not look like a valid setup code.", "Ce texte ne ressemble pas à un code de configuration valide."),
    ("Setup code is too large.", "Le code de configuration est trop volumineux."),
    ("Malformed JSON:", "JSON malformé :"),
    ("Snapshot must be a JSON object.", "La sauvegarde doit être un objet JSON."),
    ("Invalid market parameters:", "Paramètres de marché invalides :"),
    # Slider prefixes when trailing space is stripped or preserved
    ("Days to Expiration: ", "Jours avant maturité (DTE) : "),
    ("Implied Volatility: ", "Volatilité implicite (IV) : "),
    ("Strike Price: ", "Strike : "),
    ("Underlying Price", "Prix du sous-jacent"),
    ("Profit / Loss ($)", "Profit / Perte ($)"),
    ("P&L at Expiry:", "P&L à maturité :"),
    ("P&L at Expiration", "P&L à maturité"),
    ("At Expiration", "À maturité"),
    ("Max Profit:", "Profit max. :"),
    ("Max Loss:", "Perte max. :"),
    ("Premium:", "Prime :"),
    ("Debit:", "Débit :"),
    ("Credit:", "Crédit :"),
    ("Cost:", "Coût :"),
    ("per share", "par action"),
    ("per contract", "par contrat"),
    ("Barrier Option", "Option barrière"),
    ("Digital Option", "Option digitale"),
    ("Chooser Option", "Option Chooser"),
    ("Power Option", "Option Power"),
    ("Gap Option", "Option Gap"),
    ("Double Barrier Option", "Option double barrière"),
    ("Discrete Barrier Option", "Option barrière discrète"),
    ("Partial-Time Barrier Option", "Option barrière partielle"),
    ("Binary Barrier Option", "Option barrière binaire"),
    ("Arithmetic Asian", "Asiatique arithmétique"),
    ("Log Contract", "Contrat Log"),
    ("Log Option", "Option Log"),
)


OPTIONS_GREEKS_EN_TO_FR = Translator(
    target_lang="fr",
    exact=_EXACT,
    patterns=_PATTERNS,
    phrases=_PHRASES,
)

__all__ = ["OPTIONS_GREEKS_EN_TO_FR"]

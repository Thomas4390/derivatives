"""
Curated English → French i18n catalog for App 3 (Monte Carlo Simulation Explorer)
=================================================================================

Translates every UI label, tab, sidebar control, tooltip, metric card, chart
title/axis/legend/hovertemplate, equation heading, structured-product label,
custom-model validation message, and table header in ``streamlit_app/simulation/``
into crisp, idiomatic quant French while preserving standard financial anglicisms
(spot, strike, payoff, autocall, knock-in, knock-out, call, put, long, short,
delta, gamma, vega, theta, rho, smile, skew, pricing, P&L, VaR, CVaR, breakeven,
straddle, strangle, butterfly, iron condor, spread, collar, drift, Monte-Carlo,
GBM, Heston, Bates, Merton, GARCH, NGARCH, GJR-GARCH, FFT, IV, DTE, mark-to-market,
cap, rebate, lookback, chooser, power, gap, supershare, etc.).

Author: Thomas Vaudescal
Created: 2026
"""

from __future__ import annotations

import re
from collections.abc import Callable

from streamlit_app.i18n.core import Translator

# ═════════════════════════════════════════════════════════════════════════
# 1. EXACT LOOKUP TABLE (whitespace & apostrophe normalized automatically)
# ═════════════════════════════════════════════════════════════════════════

_EXACT: dict[str, str] = {
    # ── App header, page chrome & footer ────────────────────────────────
    "Monte Carlo Simulation Explorer": "Explorateur de simulation Monte-Carlo",
    "Option Strategy Analysis with 7+ Stochastic Models": (
        "Analyse de stratégies d'options avec 7+ modèles stochastiques"
    ),
    "Option Strategy & Structured Product Analysis with 7+ Stochastic Models": (
        "Analyse de stratégies d'options & produits structurés avec 7+ modèles stochastiques"
    ),
    "Educational Tool": "Outil pédagogique",
    "Educational tool for stochastic processes and volatility modeling": (
        "Outil pédagogique pour les processus stochastiques et la modélisation de la volatilité"
    ),
    "Parameters changed. Re-run simulation to see updated results.": (
        "Les paramètres ont changé. Relancez la simulation pour voir les résultats à jour."
    ),
    "Physical measure - uses expected return as drift": (
        "Mesure physique — utilise le rendement espéré comme drift"
    ),
    "Risk-neutral measure - drift is the risk-free rate; calibrated to option prices": (
        "Mesure risque-neutre — le drift est le taux sans risque ; calibrée sur les prix d'options"
    ),
    # ── Main tabs ───────────────────────────────────────────────────────
    "Simulation": "Simulation",
    "P&L Analysis": "Analyse du P&L",
    "Greeks": "Greeks",
    "Pricing Comparison": "Comparaison de pricing",
    "Path Explorer": "Explorateur de trajectoire",
    "Custom Model": "Modèle personnalisé",
    # ── Sidebar headers & run buttons ───────────────────────────────────
    "📐 Model Selection": "📐 Sélection du modèle",
    "📐 Model": "📐 Modèle",
    "📊 Market Parameters": "📊 Paramètres de marché",
    "⚙️ Model Parameters": "⚙️ Paramètres du modèle",
    "🎲 Simulation Settings": "🎲 Paramètres de simulation",
    "Strategy Builder": "Constructeur de stratégie",
    "Option Parameters": "Paramètres de l'option",
    "Run Simulation": "Lancer la simulation",
    "Re-run Simulation": "Relancer la simulation",
    "Running simulation...": "Simulation en cours...",
    # ── Empty / info / warning banners ──────────────────────────────────
    "Configure parameters in the sidebar and click **Run Simulation**.": (
        "Configurez les paramètres dans la barre latérale et cliquez sur **Lancer la simulation**."
    ),
    "Run a simulation first to see pricing comparison results.": (
        "Lancez d'abord une simulation pour afficher la comparaison de pricing."
    ),
    "Run a simulation first to explore individual paths.": (
        "Lancez d'abord une simulation pour explorer des trajectoires individuelles."
    ),
    "Greeks for structured products — under development. This feature will be available in a future update.": (
        "Greeks pour produits structurés — en cours de développement. "
        "Cette fonctionnalité sera disponible dans une prochaine mise à jour."
    ),
    "Model-consistent Greeks are available for vanilla strategies under GBM/Heston/Merton/Bates/GARCH — showing practitioner Black-Scholes Greeks only.": (
        "Les Greeks cohérents avec le modèle sont disponibles pour les stratégies vanilles "
        "sous GBM/Heston/Merton/Bates/GARCH — affichage des Greeks Black-Scholes praticien uniquement."
    ),
    "Model-consistent GARCH Greeks are Monte-Carlo estimates: delta/gamma are robust; vega/theta/rho carry some MC noise.": (
        "Les Greeks GARCH cohérents avec le modèle sont estimés par Monte-Carlo : "
        "delta/gamma sont robustes ; vega/theta/rho comportent un léger bruit MC."
    ),
    "Exotic analytic reference pricing is only available with the **GBM** model. Switch to GBM to see reference prices, or compare using MC convergence below.": (
        "Le pricing analytique de référence pour les exotiques n'est disponible qu'avec le modèle **GBM**. "
        "Passez en GBM pour voir les prix de référence, ou comparez via la convergence MC ci-dessous."
    ),
    "Exotic analytic pricing returned no result. Check terminal logs for details.": (
        "Le pricing analytique exotique n'a retourné aucun résultat. Consultez les logs du terminal."
    ),
    "Reference pricing (FFT/Analytical) returned no result. If you just updated the code, try restarting the Streamlit server. Check terminal logs for details.": (
        "Le pricing de référence (FFT/Analytique) n'a retourné aucun résultat. "
        "Si vous venez de mettre à jour le code, redémarrez le serveur Streamlit. Consultez les logs du terminal."
    ),
    "No strategy defined — pricing a single ATM Call option.": (
        "Aucune stratégie définie — pricing d'un Call ATM unique."
    ),
    # ── Model selector, names, categories, volatility badges & descriptions
    "Select Model": "Choisir le modèle",
    "Choose simulation model": "Choisir le modèle de simulation",
    "Continuous Time": "Temps continu",
    "GARCH Family": "Famille GARCH",
    "Continuous Diffusion": "Diffusion continue",
    "Discrete Time (GARCH)": "Temps discret (GARCH)",
    "Jump-Diffusion": "Diffusion avec sauts",
    "Stochastic Volatility": "Volatilité stochastique",
    "**Stochastic Volatility**": "**Volatilité stochastique**",
    "**Jump Parameters**": "**Paramètres de sauts**",
    "Geometric Brownian Motion": "Mouvement brownien géométrique (GBM)",
    "Geometric Brownian Motion (GBM)": "Mouvement brownien géométrique (GBM)",
    "Heston Stochastic Volatility": "Heston (volatilité stochastique)",
    "Merton Jump-Diffusion": "Merton (sauts-diffusion)",
    "Merton Jump Diffusion": "Merton (sauts-diffusion)",
    "Bates (Heston + Jumps)": "Bates (Heston + sauts)",
    "Bates Model (Heston + Jumps)": "Modèle de Bates (Heston + sauts)",
    "SABR Model": "Modèle SABR",
    "GARCH(1,1)": "GARCH(1,1)",
    "NGARCH (Nonlinear)": "NGARCH (non linéaire)",
    "NGARCH (NAGARCH)": "NGARCH (NAGARCH)",
    "GJR-GARCH (Threshold)": "GJR-GARCH (à seuil)",
    "GJR-GARCH": "GJR-GARCH",
    "📈 Geometric Brownian Motion": "📈 Mouvement brownien géométrique (GBM)",
    "🌊 Heston Stochastic Volatility": "🌊 Heston (volatilité stochastique)",
    "⚡ Merton Jump-Diffusion": "⚡ Merton (sauts-diffusion)",
    "🔀 Bates (Heston + Jumps)": "🔀 Bates (Heston + sauts)",
    "📊 GARCH(1,1)": "📊 GARCH(1,1)",
    "📉 NGARCH (Nonlinear)": "📉 NGARCH (non linéaire)",
    "⚖️ GJR-GARCH (Threshold)": "⚖️ GJR-GARCH (à seuil)",
    "Classic log-normal model. Constant volatility, continuous paths.": (
        "Modèle log-normal classique. Volatilité constante, trajectoires continues."
    ),
    "Mean-reverting stochastic variance. Captures volatility smile.": (
        "Variance stochastique à retour à la moyenne. Capture le smile de volatilité."
    ),
    "GBM with random jumps. Models crash risk and fat tails.": (
        "GBM avec sauts aléatoires. Modélise le risque de krach et les queues épaisses."
    ),
    "Combines stochastic vol and jumps. Most flexible continuous-time model.": (
        "Combine volatilité stochastique et sauts. Modèle en temps continu le plus flexible."
    ),
    "Volatility clustering from past returns. Industry standard.": (
        "Clustering de volatilité issu des rendements passés. Standard de l'industrie."
    ),
    "GARCH with leverage effect. Bad news increases vol more than good news.": (
        "GARCH avec effet de levier. Les mauvaises nouvelles accroissent davantage la vol que les bonnes."
    ),
    "GARCH with asymmetric response to negative shocks.": (
        "GARCH à réponse asymétrique aux chocs négatifs."
    ),
    "Custom user-defined model": "Modèle personnalisé défini par l'utilisateur",
    "Log-normal model with constant volatility": "Modèle log-normal à volatilité constante",
    "Mean-reverting stochastic variance": "Variance stochastique à retour à la moyenne",
    "GBM with random jumps": "GBM avec sauts aléatoires",
    "Stochastic vol + jumps": "Volatilité stochastique + sauts",
    "Volatility clustering from past returns": "Clustering de volatilité issu des rendements passés",
    "GARCH with leverage effect": "GARCH avec effet de levier",
    "Asymmetric response to negative shocks": "Réponse asymétrique aux chocs négatifs",
    "σ Constant": "σ constante",
    "σ Time-Varying": "σ dynamique",
    "σ Stochastic": "σ stochastique",
    "Jumps": "Sauts",
    "Custom": "Personnalisé",
    "Constant": "Constante",
    "Time-Varying (GARCH)": "Dynamique (GARCH)",
    "Stochastic": "Stochastique",
    "Volatility": "Volatilité",
    "Unknown": "Inconnu",
    # ── Market, model & simulation parameter inputs & tooltips ──────────
    "Spot Price": "Prix spot",
    "Spot Price (S₀)": "Prix spot (S₀)",
    "Current asset price": "Prix actuel du sous-jacent",
    "Risk-Free Rate (r)": "Taux sans risque (r)",
    "Annualized risk-free rate": "Taux sans risque annualisé",
    "Annualized risk-free interest rate": "Taux d'intérêt sans risque annualisé",
    "Expected Return (μ)": "Rendement espéré (μ)",
    "Annualized expected return": "Rendement espéré annualisé",
    "Dividend Yield (q)": "Taux de dividende (q)",
    "Annual continuous dividend yield (reduces price drift to μ − q)": (
        "Rendement de dividende continu annuel (réduit le drift du prix à μ − q)"
    ),
    "Time Horizon (T)": "Horizon temporel (T)",
    "Simulation horizon in years": "Horizon de simulation en années",
    "Volatility (σ)": "Volatilité (σ)",
    "Annualized volatility": "Volatilité annualisée",
    "Annualized volatility (0.20 = 20%)": "Volatilité annualisée (0,20 = 20 %)",
    "Initial Variance (V₀)": "Variance initiale (V₀)",
    "Initial variance level": "Niveau de variance initiale",
    "Initial variance level (0.04 = 20% vol)": "Niveau de variance initiale (0,04 = 20 % de vol)",
    "Mean Reversion (κ)": "Retour à la moyenne (κ)",
    "Speed of variance mean reversion": "Vitesse de retour à la moyenne de la variance",
    "Long-Run Var (σ²)": "Var. long terme (σ²)",
    "Long-Run Variance (σ²)": "Variance long terme (σ²)",
    "Long-run variance level": "Niveau de variance de long terme",
    "Vol of Vol (α)": "Vol de vol (α)",
    "Volatility of variance": "Volatilité de la variance",
    "Volatility of variance process": "Volatilité du processus de variance",
    "Correlation (ρ)": "Corrélation (ρ)",
    "Price-variance correlation": "Corrélation prix-variance",
    "Correlation between price and variance": "Corrélation entre le prix et la variance",
    "Diffusion Vol (σ)": "Vol de diffusion (σ)",
    "Diffusion volatility": "Volatilité de diffusion",
    "Jump Intensity (λ)": "Intensité de sauts (λ)",
    "Expected jumps per year": "Nombre moyen de sauts par an",
    "Expected number of jumps per year": "Nombre espéré de sauts par an",
    "Mean Jump (α_J)": "Saut moyen (α_J)",
    "Mean Jump Size (α_J)": "Taille moyenne de saut (α_J)",
    "Mean of log-jump size": "Moyenne de la taille des log-sauts",
    "Jump Vol (σ_J)": "Vol des sauts (σ_J)",
    "Volatility of log-jump size": "Volatilité de la taille des log-sauts",
    "Initial Vol (σ₀)": "Vol initiale (σ₀)",
    "Initial volatility level": "Niveau de volatilité initiale",
    "Constant (ω)": "Constante (ω)",
    "Variance intercept — long-run vol ≈ √(ω / (1 − α − β))": (
        "Constante de variance — vol long terme ≈ √(ω / (1 − α − β))"
    ),
    "Variance constant — long-run vol ≈ √(ω/(1-α-β))": (
        "Constante de variance — vol long terme ≈ √(ω/(1-α-β))"
    ),
    "ARCH Coef (α)": "Coef. ARCH (α)",
    "Response to past shocks": "Réaction aux chocs passés",
    "Reaction to past shocks — must satisfy α + β < 1": (
        "Réaction aux chocs passés — doit vérifier α + β < 1"
    ),
    "GARCH Coef (β)": "Coef. GARCH (β)",
    "Persistence of volatility": "Persistance de la volatilité",
    "Volatility persistence — must satisfy α + β < 1": (
        "Persistance de la volatilité — doit vérifier α + β < 1"
    ),
    "Leverage (γ)": "Effet de levier (γ)",
    "Leverage effect parameter": "Paramètre d'effet de levier",
    "Asymmetry (γ)": "Asymétrie (γ)",
    "Asymmetry coefficient for negative shocks": "Coefficient d'asymétrie pour les chocs négatifs",
    "Extra vol reaction to negative shocks — persistence = α + γ/2 + β": (
        "Réaction supplémentaire de la vol aux chocs négatifs — persistance = α + γ/2 + β"
    ),
    "Number of Paths": "Nombre de trajectoires",
    "Number of Monte Carlo paths": "Nombre de trajectoires Monte-Carlo",
    "Time Steps": "Pas de temps",
    "Steps per path (252 = daily)": "Pas par trajectoire (252 = journalier)",
    "Number of time steps (252 = daily)": "Nombre de pas de temps (252 = journalier)",
    "Random Seed": "Graine aléatoire",
    "0 = random seed": "0 = graine aléatoire",
    "Random seed for reproducibility (0 = random)": (
        "Graine aléatoire pour la reproductibilité (0 = aléatoire)"
    ),
    "Feller Condition": "Condition de Feller",
    "Stationarity": "Stationnarité",
    "Stationarity Condition": "Condition de stationnarité",
    "Ensures variance stays positive": "Garantit que la variance reste positive",
    "Variance may become negative (use Full Truncation scheme)": (
        "La variance peut devenir négative (schéma Full Truncation utilisé)"
    ),
    "Variance may become negative. Consider using Full Truncation scheme.": (
        "La variance peut devenir négative. Envisagez le schéma Full Truncation."
    ),
    "Volatility mean-reverts": "La volatilité revient vers sa moyenne",
    "Volatility mean-reverts to long-run level": (
        "La volatilité revient vers son niveau de long terme"
    ),
    "Integrated GARCH - volatility doesn't mean-revert": (
        "GARCH intégré — la volatilité ne revient pas vers sa moyenne"
    ),
    "Non-stationary - volatility explodes": "Non stationnaire — la volatilité diverge",
    "Non-stationary: volatility may explode over time": (
        "Non stationnaire : la volatilité peut diverger dans le temps"
    ),
    # ── Pricing method labels ───────────────────────────────────────────
    "Black-Scholes (analytic)": "Black-Scholes (analytique)",
    "FFT (Carr-Madan)": "FFT (Carr-Madan)",
    "Risk-neutral Monte-Carlo": "Monte-Carlo risque-neutre",
    "Risk-neutral Monte-Carlo (full path)": "Monte-Carlo risque-neutre (trajectoire complète)",
    "Black-Scholes (fallback)": "Black-Scholes (repli)",
    "Exotic Analytic": "Analytique exotique",
    "Bond + Call Spread (BS)": "Obligation + Call Spread (BS)",
    "Black-Scholes (per-leg IV)": "Black-Scholes (IV par jambe)",
    "Model-consistent": "Cohérent avec le modèle",
    # ── Strategy Builder UI & Strategy Names ────────────────────────────
    "Strategy": "Stratégie",
    "Select a strategy...": "Choisir une stratégie...",
    "Select a strategy to begin": "Sélectionnez une stratégie pour commencer",
    "Choose from vanilla options,": "Choisissez parmi des options vanilles,",
    "spreads, exotics, and more": "spreads, exotiques et plus encore",
    "Choose from options, spreads,": "Choisissez parmi des options, spreads,",
    "structured products, and more": "produits structurés, et plus encore",
    "Merton (analytic series)": "Merton (série analytique)",
    "Build your custom strategy": "Construisez votre stratégie personnalisée",
    "Add options or stock positions": "Ajoutez des options ou une position action",
    "── Custom ──": "── Personnalisée ──",
    "🎨  Custom Strategy": "🎨  Stratégie personnalisée",
    "Custom Strategy": "Stratégie personnalisée",
    "── Directional ──": "── Directionnel ──",
    "── Vertical Spreads ──": "── Spreads verticaux ──",
    "── Volatility ──": "── Volatilité ──",
    "── Advanced ──": "── Avancé ──",
    "── Stock + Options ──": "── Action + Options ──",
    "── Exotic - Barrier ──": "── Exotique - Barrière ──",
    "── Exotic - Digital ──": "── Exotique - Digitale ──",
    "── Exotic - Path-Dependent ──": "── Exotique - Path-Dependent ──",
    "── Exotic - Other ──": "── Exotique - Autres ──",
    "── Exotic - Haug Power ──": "── Exotique - Power (Haug) ──",
    "── Exotic - Haug Analytic ──": "── Exotique - Analytique (Haug) ──",
    "── Exotic - Haug Barriers ──": "── Exotique - Barrières (Haug) ──",
    # Keep well-known quant strategy names idiomatic in French
    "🔮  Up-and-Out Call": "🔮  Call Up-and-Out",
    "🔮  Down-and-Out Put": "🔮  Put Down-and-Out",
    "🔮  Down-and-In Call": "🔮  Call Down-and-In",
    "🎯  Digital Call": "🎯  Call Digital",
    "🎯  Digital Put": "🎯  Put Digital",
    "🎯  Digital Range Bet": "🎯  Digital Range Bet",
    "📊  Asian Call (Geometric)": "📊  Call Asiatique (géométrique)",
    "🔍  Lookback Call (Floating)": "🔍  Call Lookback (strike flottant)",
    "🔍  Lookback Call (Fixed)": "🔍  Call Lookback (strike fixe)",
    "🎲  Chooser Option": "🎲  Option Chooser",
    "💎  Asset-or-Nothing Call": "💎  Call Asset-or-Nothing",
    "💎  Asset-or-Nothing Put": "💎  Put Asset-or-Nothing",
    "⚡  Power Call (n=2)": "⚡  Call Power (n=2)",
    "📐  Gap Call": "📐  Call Gap",
    "⚡  Powered Call (Esser)": "⚡  Call Powered (Esser)",
    "⚡  Capped Power Call (Esser)": "⚡  Call Power cappé (Esser)",
    "📐  Log Contract": "📐  Contrat Log",
    "📐  Log Option": "📐  Option Log",
    "💠  Supershare": "💠  Supershare",
    "🔮  Double Barrier Call": "🔮  Call Double Barrière",
    "🔮  Discrete Barrier Call": "🔮  Call Barrière Discrète",
    "🔮  Partial-Time Barrier Call": "🔮  Call Barrière Partielle",
    "🔮  Binary Barrier": "🔮  Barrière Binaire",
    # Clean names (without emojis)
    "Up-and-Out Call": "Call Up-and-Out",
    "Down-and-Out Put": "Put Down-and-Out",
    "Down-and-In Call": "Call Down-and-In",
    "Digital Call": "Call Digital",
    "Digital Put": "Put Digital",
    "Digital Call (Cash-or-Nothing)": "Call Digital (Cash-or-Nothing)",
    "Digital Put (Cash-or-Nothing)": "Put Digital (Cash-or-Nothing)",
    "Asian Call (Geometric)": "Call Asiatique (géométrique)",
    "Asian Call (Geometric Average)": "Call Asiatique (moyenne géométrique)",
    "Lookback Call (Floating)": "Call Lookback (strike flottant)",
    "Lookback Call (Floating Strike)": "Call Lookback (strike flottant)",
    "Lookback Call (Fixed)": "Call Lookback (strike fixe)",
    "Lookback Call (Fixed Strike)": "Call Lookback (strike fixe)",
    "Chooser Option": "Option Chooser",
    "Asset-or-Nothing Call": "Call Asset-or-Nothing",
    "Asset-or-Nothing Put": "Put Asset-or-Nothing",
    "Power Call (n=2)": "Call Power (n=2)",
    "Power Call (n = 2)": "Call Power (n = 2)",
    "Gap Call": "Call Gap",
    "Powered Call (Esser)": "Call Powered (Esser)",
    "Capped Power Call (Esser)": "Call Power cappé (Esser)",
    "Log Contract": "Contrat Log",
    "Log Contract (Neuberger)": "Contrat Log (Neuberger)",
    "Log Option": "Option Log",
    "Log Option (Wilmott)": "Option Log (Wilmott)",
    "Double Barrier Call": "Call Double Barrière",
    "Double Barrier Call (Ikeda-Kunitomo)": "Call Double Barrière (Ikeda-Kunitomo)",
    "Discrete Barrier Call": "Call Barrière Discrète",
    "Discrete Barrier Call (BGK)": "Call Barrière Discrète (BGK)",
    "Partial-Time Barrier Call": "Call Barrière Partielle",
    "Partial-Time Barrier Call (Heynen-Kat)": "Call Barrière Partielle (Heynen-Kat)",
    "Binary Barrier": "Barrière Binaire",
    "Binary Barrier (Reiner-Rubinstein)": "Barrière Binaire (Reiner-Rubinstein)",
    "Butterfly Spread": "Butterfly Spread",
    # Instrument class badges
    "Barrier": "Barrière",
    "Asian (Geo)": "Asiatique (Géo)",
    "Asian": "Asiatique",
    "Digital": "Digitale",
    "Lookback (Floating)": "Lookback (Flottant)",
    "Lookback (Fixed)": "Lookback (Fixe)",
    "Lookback Floating": "Lookback Flottant",
    "Lookback Fixed": "Lookback Fixe",
    "Asset Or Nothing": "Asset-or-Nothing",
    "Capped Power (Esser)": "Power cappé (Esser)",
    "Capped Power": "Power cappé",
    "Double Barrier": "Double Barrière",
    "Discrete Barrier": "Barrière Discrète",
    "Partial-Time Barrier": "Barrière Partielle",
    "Partial Barrier": "Barrière Partielle",
    "Vanilla": "Vanille",
    # Strategy descriptions (hover tooltips)
    "Bullish bet: unlimited upside, max loss = premium paid.": (
        "Pari haussier : potentiel illimité, perte max = prime payée."
    ),
    "Bearish/neutral: collect premium, unlimited risk if stock rises.": (
        "Baissier/neutre : encaisse la prime, risque illimité si le sous-jacent monte."
    ),
    "Bearish bet: profits when stock falls, max loss = premium paid.": (
        "Pari baissier : gain si le sous-jacent baisse, perte max = prime payée."
    ),
    "Bullish/neutral: collect premium, risk if stock drops below strike.": (
        "Haussier/neutre : encaisse la prime, risque si le spot passe sous le strike."
    ),
    "Moderately bullish: buy lower-strike call, sell higher-strike call. Capped profit & loss.": (
        "Modérément haussier : achat d'un call strike bas, vente d'un call strike haut. Gain et perte plafonnés."
    ),
    "Moderately bearish: buy higher-strike put, sell lower-strike put. Capped profit & loss.": (
        "Modérément baissier : achat d'un put strike haut, vente d'un put strike bas. Gain et perte plafonnés."
    ),
    "Bullish credit spread: sell higher-strike put, buy lower-strike put for protection.": (
        "Credit spread haussier : vente d'un put strike haut, achat d'un put strike bas en protection."
    ),
    "Bearish credit spread: sell lower-strike call, buy higher-strike call for protection.": (
        "Credit spread baissier : vente d'un call strike bas, achat d'un call strike haut en protection."
    ),
    "Bet on high volatility: buy ATM call + put. Profits from large moves in either direction.": (
        "Pari sur une forte volatilité : achat d'un call + put ATM. Profite d'un fort mouvement dans un sens ou l'autre."
    ),
    "Bet on low volatility: sell ATM call + put. Profits if stock stays near strike.": (
        "Pari sur une faible volatilité : vente d'un call + put ATM. Profite si le spot reste proche du strike."
    ),
    "Cheaper volatility bet: buy OTM call + put. Needs a larger move than straddle.": (
        "Pari volatilité moins cher : achat d'un call + put OTM. Exige un mouvement plus large qu'un straddle."
    ),
    "Wider neutral zone: sell OTM call + put. Profits if stock stays between strikes.": (
        "Zone neutre élargie : vente d'un call + put OTM. Profite si le spot reste entre les strikes."
    ),
    "Neutral strategy: sell inner strangle + buy outer wings. Max profit if stock stays in range.": (
        "Stratégie neutre : vente d'un strangle interne + achat des ailes externes. Gain max si le spot reste dans le corridor."
    ),
    "Neutral pinning bet: profits if stock finishes near middle strike at expiry.": (
        "Pari neutre de pinning : profite si le spot termine proche du strike central à maturité."
    ),
    "Income strategy: long stock + short OTM call. Caps upside for premium income.": (
        "Stratégie de rendement : long action + short call OTM. Plafonne la hausse en échange de la prime."
    ),
    "Insurance: long stock + long OTM put. Protects against downside.": (
        "Assurance de portefeuille : long action + long put OTM. Protège contre la baisse."
    ),
    "Hedged position: long stock + protective put + covered call. Limits both upside and downside.": (
        "Position couverte : long action + protective put + covered call. Borne la hausse et la baisse."
    ),
    "Cheaper call that dies if stock rises above the barrier. Knock-In + Knock-Out = Vanilla.": (
        "Call moins cher désactivé si le spot franchit la barrière à la hausse. Knock-In + Knock-Out = Vanille."
    ),
    "Cheaper put that dies if stock drops below the barrier.": (
        "Put moins cher désactivé si le spot passe sous la barrière."
    ),
    "Call that activates only if stock first dips below the barrier. Path-dependent payoff.": (
        "Call activé uniquement si le spot passe d'abord sous la barrière. Payoff path-dependent."
    ),
    "Binary payoff: pays a fixed amount if stock > strike at expiry, else zero.": (
        "Payoff binaire : verse un montant fixe si spot > strike à maturité, sinon zéro."
    ),
    "Binary payoff: pays a fixed amount if stock < strike at expiry, else zero.": (
        "Payoff binaire : verse un montant fixe si spot < strike à maturité, sinon zéro."
    ),
    "Pays if stock finishes between two strikes. Built from two digital calls.": (
        "Paie si le spot termine entre deux strikes. Construit à partir de deux calls digitaux."
    ),
    "Payoff based on geometric average price. Cheaper than vanilla (averaging reduces vol).": (
        "Payoff basé sur la moyenne géométrique des prix. Moins cher qu'une vanille (la moyenne réduit la vol)."
    ),
    "Floating strike: payoff = S_T - min(S). Strike set to path minimum, always ITM.": (
        "Strike flottant : payoff = S_T - min(S). Strike fixé au minimum de la trajectoire, toujours ITM."
    ),
    "Payoff based on the maximum price observed vs fixed strike.": (
        "Payoff basé sur le prix maximum observé par rapport à un strike fixe."
    ),
    "Choose call or put at time t_c. Price >= max(call, put). Decomposes via put-call parity.": (
        "Choix entre call et put à la date t_c. Prix >= max(call, put). Se décompose via la parité call-put."
    ),
    "Pays the asset price S if S > K at expiry, else zero.": (
        "Paie le prix du sous-jacent S si S > K à maturité, sinon zéro."
    ),
    "Pays the asset price S if S < K at expiry, else zero.": (
        "Paie le prix du sous-jacent S si S < K à maturité, sinon zéro."
    ),
    "Payoff on S^n instead of S. n=2 gives quadratic payoff. Adjusted vol = n * sigma.": (
        "Payoff sur S^n au lieu de S. n=2 donne un payoff quadratique. Vol ajustée = n * sigma."
    ),
    "Two strikes: K1 (payment) and K2 (trigger). Pays (S-K1) if S > K2.": (
        "Deux strikes : K1 (paiement) et K2 (déclenchement). Paie (S-K1) si S > K2."
    ),
    "Esser powered payoff max(S-K, 0)^i. Convex, leverages deep-ITM moves.": (
        "Payoff puissance d'Esser max(S-K, 0)^i. Convexe, amplifie les mouvements deep-ITM."
    ),
    "Esser power payoff min(max(S^i - K, 0), cap). Capped upside.": (
        "Payoff puissance d'Esser min(max(S^i - K, 0), cap). Hausse plafonnée."
    ),
    "Neuberger log contract: pays ln(S/K). Building block for variance swaps.": (
        "Contrat log de Neuberger : paie ln(S/K). Brique de base des variance swaps."
    ),
    "Wilmott log option: pays max(ln(S/K), 0). Convex in log-moneyness.": (
        "Option log de Wilmott : paie max(ln(S/K), 0). Convexe en log-moneyness."
    ),
    "Hakansson supershare: pays S/X_L if X_L < S < X_H at expiry, else zero.": (
        "Supershare d'Hakansson : paie S/X_L si X_L < S < X_H à maturité, sinon zéro."
    ),
    "Ikeda-Kunitomo corridor: knocks out if the path leaves [L, U].": (
        "Corridor d'Ikeda-Kunitomo : knock-out si la trajectoire sort de [L, U]."
    ),
    "Barrier monitored at discrete dates only (BGK correction).": (
        "Barrière observée uniquement à des dates discrètes (correction BGK)."
    ),
    "Heynen-Kat: barrier live only over a partial window [0, t1] (or [t1, T]).": (
        "Heynen-Kat : barrière active uniquement sur une fenêtre partielle [0, t1] (ou [t1, T])."
    ),
    "Reiner-Rubinstein binary barrier: cash/asset gated by a path hit (28 types).": (
        "Barrière binaire de Reiner-Rubinstein : cash/actif conditionné à un franchissement (28 types)."
    ),
    # Leg editors & strategy summary
    "Multi-Leg": "Multi-jambes",
    "Single": "Simple",
    "ADDED": "AJOUTÉE",
    "EXOTIC": "EXOTIQUE",
    "Remove this leg": "Supprimer cette jambe",
    "Remove stock position": "Supprimer la position action",
    "Type": "Type",
    "Direction": "Sens",
    "Strike ($)": "Strike ($)",
    "Contracts": "Contrats",
    "Premium:": "Prime :",
    "Barrier ($)": "Barrière ($)",
    "Barrier Dir": "Sens barrière",
    "Up": "Haute (Up)",
    "Down": "Basse (Down)",
    "Barrier Type": "Type barrière",
    "Rebate ($)": "Rebate ($)",
    "Payout ($)": "Payout ($)",
    "Choice time (% of maturity)": "Date de choix (% de la maturité)",
    "Power exponent (n)": "Exposant (n)",
    "Payoff = max(S^n - K, 0). n=1 is vanilla, n=2 is quadratic.": (
        "Payoff = max(S^n - K, 0). n=1 est vanille, n=2 est quadratique."
    ),
    "Trigger strike K2 ($)": "Strike déclencheur K2 ($)",
    "Call pays (S-K1) if S>K2. When K1=K2, equals vanilla.": (
        "Le call paie (S-K1) si S>K2. Si K1=K2, équivaut à une vanille."
    ),
    "Power exponent (i)": "Exposant (i)",
    "Esser powered payoff max(η(S-K), 0)^i. Integer exponent.": (
        "Payoff puissance d'Esser max(η(S-K), 0)^i. Exposant entier."
    ),
    "Cap ($)": "Cap ($)",
    "Payoff = min(max(η(S^i - K), 0), cap).": (
        "Payoff = min(max(η(S^i - K), 0), cap)."
    ),
    "Pays ln(S/K)": "Paie ln(S/K)",
    "Pays max(ln(S/K), 0)": "Paie max(ln(S/K), 0)",
    "Lower X_L ($)": "Borne basse X_L ($)",
    "Upper X_H ($)": "Borne haute X_H ($)",
    "Lower L ($)": "Barrière basse L ($)",
    "Upper U ($)": "Barrière haute U ($)",
    "Monitoring dates": "Dates d'observation",
    "Number of discrete monitoring points (BGK correction).": (
        "Nombre de points d'observation discrets (correction BGK)."
    ),
    "Monitoring": "Observation",
    "Window end t1 (% of maturity)": "Fin de fenêtre t1 (% de la maturité)",
    "Cash ($)": "Cash ($)",
    "Reiner-Rubinstein type (1-28)": "Type Reiner-Rubinstein (1-28)",
    "28 binary-barrier variants (down/up x in/out x cash/asset x gate).": (
        "28 variantes de barrière binaire (down/up × in/out × cash/actif × condition)."
    ),
    "Stock Position": "Position action",
    "Underlying": "Sous-jacent",
    "Shares": "Actions",
    "Entry Price ($)": "Prix d'entrée ($)",
    "➕ Option": "➕ Option",
    "➕ Exotic": "➕ Exotique",
    "➕ Stock": "➕ Action",
    "Total Debit": "Débit total",
    "Total Credit": "Crédit total",
    "Incl. stock": "Action incluse",
    "Options only": "Options uniquement",
    # ── Structured Product Builder ──────────────────────────────────────
    "Monthly": "Mensuelle",
    "Quarterly": "Trimestrielle",
    "Semi-Annual": "Semestrielle",
    "Annual": "Annuelle",
    "Structured": "Structuré",
    "Summary": "Synthèse",
    "Common Parameters": "Paramètres communs",
    "Protection & Participation": "Protection & Participation",
    "Coupon & Barrier": "Coupon & Barrière",
    "Triggers & Barriers": "Seuils & Barrières",
    "Phoenix Parameters": "Paramètres Phoenix",
    "Shark Fin Parameters": "Paramètres Shark Fin",
    "Twin Win Parameters": "Paramètres Twin Win",
    "Snowball Parameters": "Paramètres Snowball",
    "Notional": "Nominal",
    "Maturity": "Maturité",
    "Maturity (years)": "Maturité (années)",
    "Observation Frequency": "Fréquence d'observation",
    "Obs. Freq.": "Fréq. obs.",
    "Protection": "Protection",
    "Protection Level": "Niveau de protection",
    "Capital protection at maturity (1.0 = 100%)": (
        "Protection du capital à maturité (1,0 = 100 %)"
    ),
    "Participation": "Participation",
    "Particip.": "Particip.",
    "Participation Rate": "Taux de participation",
    "Participation in upside performance": "Participation à la performance haussière",
    "Leveraged participation in upside": "Participation avec levier à la hausse",
    "Participation in absolute performance": "Participation à la performance absolue",
    "Cap upside": "Plafonner la hausse (cap)",
    "Cap Level": "Niveau de cap",
    "Maximum performance level (e.g., 1.50 = 150%)": (
        "Niveau maximal de performance (ex. 1,50 = 150 %)"
    ),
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
    "Autocall Trigger": "Seuil d'autocall",
    "Performance level that triggers early redemption": (
        "Niveau de performance déclenchant le remboursement anticipé"
    ),
    "Performance level for early redemption": (
        "Niveau de performance pour remboursement anticipé"
    ),
    "Coupon Barrier": "Barrière coupon",
    "Cpn Barrier": "Barrière cpn",
    "KI Barrier": "Barrière KI",
    "KO Barrier": "Barrière KO",
    "Minimum performance for coupon payment": (
        "Performance minimale pour le versement du coupon"
    ),
    "Capital protection barrier (below = capital at risk)": (
        "Barrière de protection du capital (en dessous = capital à risque)"
    ),
    "Capital protection barrier": "Barrière de protection du capital",
    "Memory Coupon": "Coupon mémoire",
    "Memory": "Mémoire",
    "Unpaid coupons accumulate and are paid when barrier is above coupon level": (
        "Les coupons non versés s'accumulent et sont payés dès que le niveau dépasse la barrière coupon"
    ),
    "Unpaid coupons accumulate and are paid when barrier is met": (
        "Les coupons non versés s'accumulent et sont payés lorsque la barrière est franchie"
    ),
    "Knock-Out Barrier": "Barrière knock-out",
    "Upper barrier (e.g., 1.40 = 140% of initial)": (
        "Barrière haute (ex. 1,40 = 140 % du spot initial)"
    ),
    "Rebate": "Rebate",
    "Fixed rebate if knocked out (fraction of notional)": (
        "Rebate fixe en cas de knock-out (fraction du nominal)"
    ),
    "If breached, twin-win becomes capital loss": (
        "En cas de franchissement, le twin-win subit la perte en capital"
    ),
    "Snowball Coupon Rate": "Taux de coupon Snowball",
    "Annualized coupon rate (grows with time)": (
        "Taux de coupon annualisé (croissant avec le temps)"
    ),
    "Yes": "Oui",
    "No": "Non",
    "None": "Aucun",
    "A": "Un",
    "An": "Un",
    # Structured product short help & full descriptions
    "100% capital protection + capped upside participation": (
        "Protection à 100 % du capital + participation haussière cappée"
    ),
    "High fixed coupon with capital at risk via knock-in put": (
        "Coupon fixe élevé avec capital à risque via un put knock-in"
    ),
    "Conditional coupons with early redemption trigger and capital protection barrier": (
        "Coupons conditionnels avec seuil d'autocall et barrière de protection du capital"
    ),
    "Monthly conditional coupons with memory + autocall + knock-in put": (
        "Coupons mensuels conditionnels avec mémoire + autocall + put knock-in"
    ),
    "Capital protected + capped upside with knock-out barrier and rebate": (
        "Capital protégé + hausse cappée avec barrière knock-out et rebate"
    ),
    "Profit from both up and down moves, capital at risk if barrier breached": (
        "Gain à la hausse comme à la baisse, capital à risque si barrière franchie"
    ),
    "Autocall + growing snowball coupon + knock-in put": (
        "Autocall + coupon croissant snowball + put knock-in"
    ),
    "Capital Protected Note: 100% capital protection + capped upside participation": (
        "Capital Protected Note : protection à 100 % du capital + participation haussière cappée"
    ),
    "Reverse Convertible: High fixed coupon with capital at risk via knock-in put": (
        "Reverse Convertible : coupon fixe élevé avec capital à risque via un put knock-in"
    ),
    "Autocallable: Conditional coupons with early redemption trigger and capital protection barrier": (
        "Autocallable : coupons conditionnels avec seuil d'autocall et barrière de protection du capital"
    ),
    "Phoenix Autocallable: Monthly conditional coupons with memory + annual autocall + knock-in put": (
        "Phoenix Autocallable : coupons mensuels conditionnels à mémoire + autocall annuel + put knock-in"
    ),
    "Shark Note: Capital protected + capped upside with knock-out barrier and rebate": (
        "Shark Note : capital protégé + hausse cappée avec barrière knock-out et rebate"
    ),
    "Twin Win: Profit from both up and down moves, capital at risk if knock-in barrier breached": (
        "Twin Win : gain à la hausse comme à la baisse, capital à risque si la barrière knock-in est franchie"
    ),
    "Snowball Autocallable: Autocall + growing snowball coupon + knock-in put": (
        "Snowball Autocallable : autocall + coupon croissant snowball + put knock-in"
    ),
    "A <b>Capital Protected Note</b> guarantees return of the notional at maturity (bond floor) while offering participation in the upside. The upside may be capped. Decomposition: zero-coupon bond + call option spread.": (
        "Un <b>Capital Protected Note</b> garantit le remboursement du nominal à maturité (plancher obligataire) tout en offrant une participation à la hausse, éventuellement cappée. Décomposition : obligation zéro-coupon + call spread."
    ),
    "A <b>Reverse Convertible</b> pays an above-market fixed coupon in exchange for the investor bearing downside risk via a knock-in put. If the underlying breaches the barrier, the investor receives depreciated shares at maturity.": (
        "Un <b>Reverse Convertible</b> verse un coupon fixe supérieur au marché en échange d'un risque baissier via un put knock-in. Si le sous-jacent franchit la barrière, l'investisseur reçoit des actions dépréciées à maturité."
    ),
    "An <b>Autocallable</b> pays conditional coupons if the underlying stays above a coupon barrier. If above the autocall trigger at any observation date, it terminates early returning notional + coupon. Capital is at risk via a knock-in put.": (
        "Un <b>Autocallable</b> verse des coupons conditionnels si le sous-jacent reste au-dessus de la barrière coupon. Au-dessus du seuil d'autocall à une date d'observation, il est remboursé par anticipation (nominal + coupon). Capital à risque via un put knock-in."
    ),
    "A <b>Phoenix Autocallable</b> pays frequent conditional coupons (monthly) with memory feature. If the underlying is above the autocall trigger, it terminates early. Capital is protected by a knock-in put barrier.": (
        "Un <b>Phoenix Autocallable</b> verse des coupons conditionnels fréquents (mensuels) avec effet mémoire. Au-dessus du seuil d'autocall, il se termine par anticipation. Le capital est protégé par une barrière put knock-in."
    ),
    "A <b>Shark Note</b> offers capital protection at maturity plus leveraged participation in the upside. If the underlying touches the upper knock-out barrier, participation is replaced by a fixed rebate.": (
        "Une <b>Shark Note</b> offre une protection du capital à maturité et une participation avec levier à la hausse. Si le sous-jacent touche la barrière knock-out haute, la participation est remplacée par un rebate fixe."
    ),
    "A <b>Twin Win</b> certificate profits from both upside and downside moves (absolute performance). If the knock-in barrier is breached, the investor bears the full downside loss.": (
        "Un certificat <b>Twin Win</b> profite des mouvements haussiers comme baissiers (performance absolue). Si la barrière knock-in est franchie, l'investisseur supporte l'intégralité de la perte baissière."
    ),
    "A <b>Snowball Autocallable</b> features a growing coupon that increases with time (snowball effect). Combined with autocall trigger and knock-in put for capital protection.": (
        "Un <b>Snowball Autocallable</b> offre un coupon croissant avec le temps (effet boule de neige), combiné à un seuil d'autocall et un put knock-in pour la protection du capital."
    ),
    # ── Metric cards & empirical statistics ─────────────────────────────
    "Fair Value": "Juste valeur",
    "% of notional": "% du nominal",
    "Expected Return": "Rendement espéré",
    "P(Capital Loss)": "P(Perte en capital)",
    "P(Autocall)": "P(Autocall)",
    "Model": "Modèle",
    "Paths": "Trajectoires",
    "Steps": "Pas",
    "Time": "Temps",
    "P(Profit)": "P(Profit)",
    "Worst 5%": "Pires 5 %",
    "Best 95%": "Meilleurs 95 %",
    "Std Error": "Erreur std",
    "Breakeven": "Breakeven",
    "Expected P&L": "P&L espéré",
    "VaR 95%": "VaR 95 %",
    "5th percentile of the P&L at expiry — 1 path in 20 ends at or below this level": (
        "5e percentile du P&L à maturité — 1 trajectoire sur 20 termine à ce niveau ou en dessous"
    ),
    "E[S(T)]": "E[S(T)]",
    "Std[S(T)]": "Écart-type[S(T)]",
    "E[Return]": "E[Rendement]",
    "5th Percentile": "5e percentile",
    "Worst 5% of outcomes": "Pires 5 % des issues",
    "Terminal Price": "Prix terminal",
    "Return": "Rendement",
    "Initial Vol": "Vol initiale",
    "Path P&L": "P&L trajectoire",
    "Status": "Statut",
    "Profit": "Profit",
    "Loss": "Perte",
    "N/A": "N/D",
    # ── Visualization options expander ──────────────────────────────────
    "Visualization Options": "Options de visualisation",
    "Display": "Affichage",
    "Path view": "Vue des trajectoires",
    "Lines": "Lignes",
    "Density": "Densité",
    "Lines: individual sampled trajectories. Density: a 2D histogram of all paths — green/red shows the profit/loss balance per region with no overplotting.": (
        "Lignes : trajectoires individuelles échantillonnées. "
        "Densité : histogramme 2D de toutes les trajectoires — vert/rouge montre l'équilibre profit/perte "
        "par région sans superposition."
    ),
    "Show 5-95% Bands": "Afficher les bandes 5–95 %",
    "Display Paths": "Trajectoires affichées",
    "Path Opacity": "Opacité des trajectoires",
    "Per-line transparency. The default auto-scales down as you show more paths, so dense plots read as a density field instead of a solid wall of color.": (
        "Transparence par courbe. La valeur par défaut décroît automatiquement avec le nombre de "
        "trajectoires pour rester lisible comme un champ de densité."
    ),
    "Balanced P&L sampling": "Échantillonnage P&L équilibré",
    "Sample profitable and losing paths in equal numbers so a rare outcome stays visible, instead of a purely random subset.": (
        "Échantillonne à parts égales trajectoires gagnantes et perdantes afin qu'un scénario rare reste visible."
    ),
    "Vol paths: P&L extremes": "Trajectoires de vol : extrêmes de P&L",
    "Show the most profitable N/2 and most losing N/2 volatility paths (worst behind, best on top) for an overview of the regimes driving the best and worst outcomes. Stochastic-vol models only.": (
        "Affiche les N/2 trajectoires de volatilité les plus gagnantes et les N/2 les plus perdantes "
        "(pires à l'arrière, meilleures au premier plan) pour visualiser les régimes associés. Modèles à vol stochastique uniquement."
    ),
    "Exotic Overlays": "Superpositions exotiques",
    "Show exotic overlays": "Afficher les superpositions exotiques",
    "Hit markers": "Marqueurs de franchissement",
    "Grey knocked-out": "Griser après knock-out",
    "Overlay paths": "Trajectoires avec marqueurs",
    "Paths showing barrier hit markers and KO segments": (
        "Trajectoires affichant les marqueurs de barrière et segments KO"
    ),
    "Running average paths": "Trajectoires moyenne courante",
    "Paths showing the running geometric mean": (
        "Trajectoires affichant la moyenne géométrique courante"
    ),
    "Running min/max paths": "Trajectoires min/max courants",
    "Paths showing the running extreme": (
        "Trajectoires affichant l'extrême courant"
    ),
    "Digital / Asset-or-Nothing": "Digitale / Asset-or-Nothing",
    "Payoff zone shading": "Zone de payoff ombrée",
    "Product Overlays": "Superpositions produit",
    "Reverse Convertible — Barrier": "Reverse Convertible — Barrière",
    "Breach marker paths": "Trajectoires avec marqueurs de franchissement",
    "Paths showing KI barrier breach markers": (
        "Trajectoires affichant les marqueurs de franchissement de la barrière KI"
    ),
    "Autocallable — Events": "Autocallable — Événements",
    "Event marker paths": "Trajectoires avec marqueurs d'événements",
    "Paths showing autocall event markers": (
        "Trajectoires affichant les marqueurs d'événements d'autocall"
    ),
    # ── P&L Analysis tab ────────────────────────────────────────────────
    "P&L Distribution & Simulated Returns": "Distribution du P&L & rendements simulés",
    "Realized Volatility vs P&L": "Volatilité réalisée vs P&L",
    "Realized Volatility / Terminal Price / P&L": "Volatilité réalisée / Prix terminal / P&L",
    "Payoff Diagram & Mark-to-Market P&L": "Diagramme de payoff & P&L mark-to-market",
    "Terminal Price S(T)": "Prix terminal S(T)",
    "Spot Price S(t)": "Prix spot S(t)",
    "Mark-to-Market P&L ($)": "P&L mark-to-market ($)",
    "P&L ($)": "P&L ($)",
    "Count": "Effectif",
    "Realized Volatility (%)": "Volatilité réalisée (%)",
    "Mean P&L | vol": "P&L moyen | vol",
    "Days to Expiration: ": "Jours avant échéance (DTE) : ",
    "Days to Expiration:": "Jours avant échéance (DTE) :",
    "Each dot is one simulated path — its realized volatility against its terminal P&L. The amber line is the conditional mean E[P&L | realized vol] with its ±1σ band: its slope is the link between volatility and the strategy's P&L.": (
        "Chaque point représente une trajectoire simulée — sa volatilité réalisée en fonction de son P&L "
        "terminal. La courbe ambre est la moyenne conditionnelle E[P&L | vol réalisée] avec sa bande ±1σ : "
        "sa pente mesure le lien entre volatilité et P&L de la stratégie."
    ),
    "Each dot is one path — its realized volatility up to the selected DTE against its mark-to-market P&L there. The amber line is E[P&L | realized vol] with its ±1σ band; its slope is the vol → P&L link. Slide the DTE to watch the relationship build up over the trade's life (DTE 0 = expiry).": (
        "Chaque point représente une trajectoire — sa volatilité réalisée jusqu'au DTE sélectionné face à "
        "son P&L mark-to-market. La courbe ambre est E[P&L | vol réalisée] avec sa bande ±1σ ; sa pente "
        "montre le lien vol → P&L. Faites glisser le DTE pour observer la relation se construire au fil "
        "de la vie de la position (DTE 0 = échéance)."
    ),
    # ── Greeks tab ──────────────────────────────────────────────────────
    "3D Greeks Surface": "Surface 3D des Greeks",
    "Greek": "Greek",
    "Color Scheme": "Palette de couleurs",
    "Underlying Price ($)": "Prix du sous-jacent ($)",
    "DTE (days)": "DTE (jours)",
    "Price (V)": "Prix (V)",
    "Delta (∂V/∂S)": "Delta (∂V/∂S)",
    "Gamma (∂²V/∂S²)": "Gamma (∂²V/∂S²)",
    "Vega (∂V/∂σ)": "Vega (∂V/∂σ)",
    "Theta (∂V/∂t)": "Theta (∂V/∂t)",
    "Rho (∂V/∂r)": "Rho (∂V/∂r)",
    # ── Pricing Comparison tab ──────────────────────────────────────────
    "MC Price Convergence": "Convergence du prix MC",
    "Pricing Error Convergence": "Convergence de l'erreur de pricing",
    "MC Price ($)": "Prix MC ($)",
    "Number of Scenarios (log scale)": "Nombre de scénarios (échelle log)",
    "|Error| ($)": "|Erreur| ($)",
    "Std Error ($)": "Erreur std ($)",
    "|Error|": "|Erreur|",
    "Error (%)": "Erreur (%)",
    "Reference": "Référence",
    "Method": "Méthode",
    "Instrument": "Instrument",
    "Position": "Position",
    "Qty": "Qté",
    "Leg": "Jambe",
    "Parameter": "Paramètre",
    "Value": "Valeur",
    "Product Type": "Type de produit",
    "Reference Price": "Prix de référence",
    "MC only": "MC uniquement",
    "MC only (no closed-form)": "MC uniquement (pas de formule fermée)",
    "SP Fair Value (PV)": "Juste valeur PS (VA)",
    "▶  Play": "▶  Lire",
    "⏸  Pause": "⏸  Pause",
    "❚❚  Pause": "❚❚  Pause",
    # ── Path Explorer & Simulation Charts ───────────────────────────────
    "Seed": "Graine",
    "Fixed seed — same random draws across parameter changes": (
        "Graine fixe — mêmes tirages aléatoires lors des changements de paramètres"
    ),
    "Seeds to overlay": "Graines à superposer",
    "Overlay this many independent seeds (identical parameters) to see how much the random seed alone moves the path.": (
        "Superpose autant de graines indépendantes (paramètres identiques) pour visualiser "
        "l'impact de la seule graine aléatoire sur la trajectoire."
    ),
    "Price ($)": "Prix ($)",
    "Time (years)": "Temps (années)",
    "Volatility Paths": "Trajectoires de volatilité",
    "Volatility (Constant)": "Volatilité (constante)",
    "Volatility (%)": "Volatilité (%)",
    "Volatility (constant %)": "Volatilité (constante %)",
    "Path": "Trajectoire",
    "Vol Path": "Trajectoire vol",
    "95th pct": "95e pct",
    "5th pct": "5e pct",
    "Vol 95th": "Vol 95e",
    "Vol 5th": "Vol 5e",
    "Profitable density": "Densité gagnante",
    "Losing density": "Densité perdante",
    "Activated": "Activée (KI)",
    "Knocked Out": "Désactivée (KO)",
    "Geo. Average": "Moy. géométrique",
    "Running Max": "Max courant",
    "Running Min": "Min courant",
    "other seeds": "autres graines",
    "Post-autocall": "Post-autocall",
    "Barrier Breach": "Franchissement barrière",
    # Hovertemplate fragments (trimmed between HTML tags & Plotly tokens)
    "Time:": "Temps :",
    "Price:": "Prix :",
    "Volatility:": "Volatilité :",
    "95th Percentile:": "95e percentile :",
    "5th Percentile:": "5e percentile :",
    "Volatility 95th:": "Volatilité 95e :",
    "Volatility 5th:": "Volatilité 5e :",
    "Profitable paths:": "Trajectoires gagnantes :",
    "Losing paths:": "Trajectoires perdantes :",
    "Paths:": "Trajectoires :",
    "Realized Vol:": "Vol réalisée :",
    "Mean P&L:": "P&L moyen :",
    "Count:": "Effectif :",
    "Breakeven:": "Breakeven :",
    "N Paths:": "N trajectoires :",
    "MC Price:": "Prix MC :",
    "|Error|:": "|Erreur| :",
    "Std Error:": "Erreur std :",
    "Spot: $": "Spot : $",
    "Spot:": "Spot :",
    "Value:": "Valeur :",
    "Geo. Avg:": "Moy. géo. :",
    "Running Max:": "Max courant :",
    "Running Min:": "Min courant :",
    "yr": "an",
    # ── Custom Model tab ────────────────────────────────────────────────
    "### Define Your Own Stochastic Model": "### Définir votre propre modèle stochastique",
    "Write a Python class inheriting from `Model` with `drift()` and `diffusion()` methods. After validation, the model appears in the sidebar dropdown and works with all tabs.": (
        "Écrivez une classe Python héritant de `Model` avec les méthodes `drift()` et `diffusion()`. "
        "Après validation, le modèle apparaît dans le menu de la barre latérale et fonctionne dans tous les onglets."
    ),
    "Remove": "Supprimer",
    "**Step 1:** Write your model code": "**Étape 1 :** Écrire le code du modèle",
    "**Step 2:** Validate your model": "**Étape 2 :** Valider le modèle",
    "**Step 3:** Register your model": "**Étape 3 :** Enregistrer le modèle",
    "Start from template": "Partir d'un modèle de base",
    "Select a template — code loads automatically": (
        "Sélectionnez un modèle de base — le code se charge automatiquement"
    ),
    "GBM (Simple)": "GBM (Simple)",
    "CEV (Constant Elasticity of Variance)": "CEV (Constant Elasticity of Variance)",
    "Mean-Reverting (Ornstein-Uhlenbeck)": "Retour à la moyenne (Ornstein-Uhlenbeck)",
    "Square-Root / CIR Process": "Processus racine carrée / CIR",
    "Exponential OU (Schwartz)": "OU exponentiel (Schwartz)",
    "Heston-Like (Stochastic Volatility)": "Type Heston (volatilité stochastique)",
    "GBM with FFT (Characteristic Function)": "GBM avec FFT (fonction caractéristique)",
    "Validate Model": "Valider le modèle",
    "Running validation suite...": "Exécution de la suite de validation...",
    "All validation tests passed!": "Tous les tests de validation ont réussi !",
    "Some tests failed. Fix the issues above and re-validate.": (
        "Certains tests ont échoué. Corrigez les erreurs ci-dessus et relancez la validation."
    ),
    "Register Model": "Enregistrer le modèle",
    "Validate your model first. All tests must pass before registration.": (
        "Validez d'abord votre modèle. Tous les tests doivent réussir avant l'enregistrement."
    ),
    # Custom model validation test names & messages
    "Compilation": "Compilation",
    "Code compiled successfully": "Code compilé avec succès",
    "Class Discovery": "Détection de classe",
    "No Model subclass found. Define a class inheriting from Model.": (
        "Aucune sous-classe de Model trouvée. Définissez une classe héritant de Model."
    ),
    "Class must have a PARAMETER_SPECS class attribute (list of dicts).": (
        "La classe doit définir un attribut de classe PARAMETER_SPECS (liste de dicts)."
    ),
    "PARAMETER_SPECS must be a non-empty list of dicts.": (
        "PARAMETER_SPECS doit être une liste non vide de dicts."
    ),
    "Instantiation": "Instanciation",
    "Created instance with default parameters": (
        "Instance créée avec les paramètres par défaut"
    ),
    "Interface Compliance": "Conformité de l'interface",
    "SDE Test": "Test EDS",
    "Jump Test": "Test de sauts",
    "jump() method works correctly": "La méthode jump() fonctionne correctement",
    "Stoch Vol Test": "Test vol stochastique",
    "CF Test": "Test fonction caractéristique",
    "Characteristic function passed all checks": (
        "La fonction caractéristique a passé tous les contrôles"
    ),
    "Simulation Test": "Test de simulation",
    # ── Bottom Equation Expanders (Model, Strategy & Structured Products)
    "**Stochastic Dynamics**": "**Dynamique stochastique**",
    "Volatility dynamics:": "Dynamique de volatilité :",
    "Jump distribution:": "Distribution des sauts :",
    "**Pricing Methods**": "**Méthodes de pricing**",
    "Analytical (Black-Scholes):": "Analytique (Black-Scholes) :",
    "FFT — Characteristic Function:": "FFT — Fonction caractéristique :",
    "Monte Carlo — Discretization:": "Monte-Carlo — Discrétisation :",
    # Strategy equations labels & descriptions
    "Black-Scholes d₁ / d₂": "Black-Scholes d₁ / d₂",
    "Call Price (Black-Scholes)": "Prix du Call (Black-Scholes)",
    "Put Price (Black-Scholes)": "Prix du Put (Black-Scholes)",
    "Payoff at Maturity": "Payoff à maturité",
    "Profit / Loss": "Profit / Perte",
    "Max Profit / Max Loss": "Profit max / Perte max",
    "Breakeven Points": "Points de breakeven",
    "Cost": "Coût",
    "Credit Received": "Crédit encaissé",
    "Combined Payoff": "Payoff combiné",
    "Simplified Payoff": "Payoff simplifié",
    "Max Profit / Breakeven": "Profit max / Breakeven",
    "Max Loss / Breakeven": "Perte max / Breakeven",
    "Range": "Fourchette",
    "Knock-In / Knock-Out Parity": "Parité Knock-In / Knock-Out",
    "Payoff": "Payoff",
    "Key Parameters": "Paramètres clés",
    "Parity (used for pricing)": "Parité (utilisée pour le pricing)",
    "Price": "Prix",
    "Decomposition": "Décomposition",
    "Adjusted Volatility": "Volatilité ajustée",
    "Adjusted Cost of Carry": "Coût de portage ajusté",
    "BS-like Price with Adjusted Parameters": "Prix de type BS avec paramètres ajustés",
    "Adjusted d₁ / d₂": "d₁ / d₂ ajustés",
    "Analytical Price (b = r − q)": "Prix analytique (b = r − q)",
    "Analytical Price (b = r − q, M = max so far)": (
        "Prix analytique (b = r − q, M = max observé)"
    ),
    "Key Terms": "Termes clés",
    "Value at Choosing Time tₓ": "Valeur à la date de choix tₓ",
    "Closed-Form Price (at t = 0)": "Prix en formule fermée (à t = 0)",
    "Intuition": "Intuition",
    "Equivalent Spot (for BS mapping)": "Spot équivalent (correspondance BS)",
    "Price via Adjusted BS": "Prix via BS ajusté",
    "d₁ / d₂ (computed with trigger strike K₁)": (
        "d₁ / d₂ (calculés avec le strike déclencheur K₁)"
    ),
    # Structured product equations labels & descriptions
    "Bond floor (zero-coupon) + capped upside participation on the underlying.": (
        "Plancher obligataire (zéro-coupon) + participation haussière cappée sur le sous-jacent."
    ),
    "Fixed coupon stream + knock-in put exposure at maturity.": (
        "Flux de coupons fixes + exposition put knock-in à maturité."
    ),
    "Conditional coupons with memory, autocall trigger for early redemption, and knock-in put protection.": (
        "Coupons conditionnels avec mémoire, seuil d'autocall pour remboursement anticipé et protection put knock-in."
    ),
    "Performance": "Performance",
    "Fair Value (MC)": "Juste valeur (MC)",
    "Coupon Payments": "Versements de coupons",
    "Terminal Payoff": "Payoff terminal",
    "Knock-In Condition": "Condition de knock-in",
    "Total PV": "VA totale",
    "Autocall Condition (at observation $t_j$)": (
        "Condition d'autocall (à l'observation $t_j$)"
    ),
    "**Autocall Condition (at observation $t_j$)**": (
        "**Condition d'autocall (à l'observation $t_j$)**"
    ),
    "Conditional Coupon": "Coupon conditionnel",
    "Terminal Payoff (if not autocalled)": "Payoff terminal (sans autocall)",
    # Strategy equations descriptions
    "Buy a European call option.": "Achat d'une option call européenne.",
    "Sell a European call option.": "Vente d'une option call européenne.",
    "Buy a European put option.": "Achat d'une option put européenne.",
    "Sell a European put option.": "Vente d'une option put européenne.",
    "Buy a call at K₁ and sell a call at K₂ > K₁ (net debit).": (
        "Achat d'un call à K₁ et vente d'un call à K₂ > K₁ (débit net)."
    ),
    "Buy a put at K₂ and sell a put at K₁ < K₂ (net debit).": (
        "Achat d'un put à K₂ et vente d'un put à K₁ < K₂ (débit net)."
    ),
    "Sell a put at K₂ and buy a put at K₁ < K₂ (net credit).": (
        "Vente d'un put à K₂ et achat d'un put à K₁ < K₂ (crédit net)."
    ),
    "Sell a call at K₁ and buy a call at K₂ > K₁ (net credit).": (
        "Vente d'un call à K₁ et achat d'un call à K₂ > K₁ (crédit net)."
    ),
    "Buy a call and a put at the same strike K (profit from large moves).": (
        "Achat d'un call et d'un put au même strike K (profite des forts mouvements)."
    ),
    "Sell a call and a put at the same strike K (profit from low volatility).": (
        "Vente d'un call et d'un put au même strike K (profite d'une faible volatilité)."
    ),
    "Buy an OTM put at K₁ and an OTM call at K₂ > K₁.": (
        "Achat d'un put OTM à K₁ et d'un call OTM à K₂ > K₁."
    ),
    "Sell an OTM put at K₁ and an OTM call at K₂ > K₁.": (
        "Vente d'un put OTM à K₁ et d'un call OTM à K₂ > K₁."
    ),
    "Combine a bull put spread (K₁, K₂) and a bear call spread (K₃, K₄) for a range-bound bet.": (
        "Combine un bull put spread (K₁, K₂) et un bear call spread (K₃, K₄) pour un pari en corridor."
    ),
    "Buy 1 call at K₁, sell 2 calls at K₂, buy 1 call at K₃ with K₂ = (K₁+K₃)/2.": (
        "Achat d'1 call à K₁, vente de 2 calls à K₂, achat d'1 call à K₃ avec K₂ = (K₁+K₃)/2."
    ),
    "Hold the underlying stock and sell a call option.": (
        "Détention du sous-jacent et vente d'une option call."
    ),
    "Hold the underlying stock and buy a put option (portfolio insurance).": (
        "Détention du sous-jacent et achat d'une option put (assurance de portefeuille)."
    ),
    "Hold the stock, buy a protective put at K₁, sell a covered call at K₂ > K₁.": (
        "Détention de l'action, achat d'un protective put à K₁, vente d'un covered call à K₂ > K₁."
    ),
    "European call that is extinguished if the spot reaches H > K from below.": (
        "Call européen désactivé si le spot atteint H > K par le bas."
    ),
    "European put that is extinguished if the spot reaches H < K from above.": (
        "Put européen désactivé si le spot atteint H < K par le haut."
    ),
    "European call that activates only if the spot falls to H < S₀.": (
        "Call européen activé uniquement si le spot descend jusqu'à H < S₀."
    ),
    "Pays a fixed amount P if S_T > K, zero otherwise.": (
        "Verse un montant fixe P si S_T > K, zéro sinon."
    ),
    "Pays a fixed amount P if S_T < K, zero otherwise.": (
        "Verse un montant fixe P si S_T < K, zéro sinon."
    ),
    "Pays P if K₁ < S_T < K₂ — combination of two digital calls.": (
        "Verse P si K₁ < S_T < K₂ — combinaison de deux calls digitaux."
    ),
    "Payoff based on the geometric average price — Kemna & Vorst (1990) closed-form.": (
        "Payoff basé sur le prix moyen géométrique — formule fermée de Kemna & Vorst (1990)."
    ),
    "Strike set at the minimum price over the life — Goldman, Sosin & Gatto (1979).": (
        "Strike fixé au prix minimum sur la durée de vie — Goldman, Sosin & Gatto (1979)."
    ),
    "Payoff based on the maximum price over the life — Conze & Viswanathan (1991).": (
        "Payoff basé sur le prix maximum sur la durée de vie — Conze & Viswanathan (1991)."
    ),
    "Holder chooses at tₓ whether the option is a call or a put — Rubinstein (1991).": (
        "Le détenteur choisit à tₓ si l'option est un call ou un put — Rubinstein (1991)."
    ),
    "Pays the asset S_T if S_T > K, zero otherwise.": (
        "Verse le sous-jacent S_T si S_T > K, zéro sinon."
    ),
    "Pays the asset S_T if S_T < K, zero otherwise.": (
        "Verse le sous-jacent S_T si S_T < K, zéro sinon."
    ),
    "Payoff is a power function of the spot — Esser (2003).": (
        "Payoff en fonction puissance du spot — Esser (2003)."
    ),
    "Two strikes: K₁ triggers the payoff, K₂ determines the amount paid.": (
        "Deux strikes : K₁ déclenche le payoff, K₂ détermine le montant versé."
    ),
    # Misc table headers (styles.py helpers)
    "Confidence": "Confiance",
    "Metric": "Métrique",
    "Theoretical": "Théorique",
    "Simulated": "Simulé",
    "Error": "Erreur",
    "Mean P&L": "P&L moyen",
    "Std Dev": "Écart-type",
    "VaR 99%": "VaR 99 %",
    "CVaR 95%": "CVaR 95 %",
    "Max Profit": "Profit max",
    "Max Loss": "Perte max",
    "Skewness": "Asymétrie (skewness)",
    "Kurtosis": "Aplatissement (kurtosis)",
}


# ═════════════════════════════════════════════════════════════════════════
# 2. REGEX PATTERNS FOR DYNAMIC / INTERPOLATED UI STRINGS
# ═════════════════════════════════════════════════════════════════════════


def _tr_inner(text: str) -> str:
    """Look up an inner fragment in ``_EXACT`` (fallback: unchanged)."""
    return _EXACT.get(text.strip(), text)


def _tr_methods(method_str: str) -> str:
    """Translate dot-separated pricing method names."""
    mapping = {
        "Analytical": "Analytique",
        "FFT": "FFT",
        "Fft": "FFT",
        "Monte Carlo": "Monte-Carlo",
    }
    parts = [p.strip() for p in method_str.split("·")]
    return " · ".join(mapping.get(p, p) for p in parts)


def _tr_bold_wrapper(m: re.Match[str]) -> str:
    inner = m.group(1)
    tr = _EXACT.get(inner)
    if tr is not None:
        return f"**{tr}**"
    return m.group(0)


def _tr_legs_text(m: re.Match[str]) -> str:
    n = int(m.group(1))
    has_stock = bool(m.group(2))
    unit = "jambe" if n == 1 else "jambes"
    stock_part = " + 100 actions" if has_stock else ""
    return f"{n} {unit}{stock_part}"


def _tr_validation_line(m: re.Match[str]) -> str:
    status_color = m.group(1)
    status = "OK" if m.group(2) == "PASS" else "ÉCHEC"
    name = _tr_inner(m.group(3))
    msg = _tr_inner(m.group(4))
    # Dynamic message patterns inside validation results
    msg = re.sub(r"^Found class: (.+)$", r"Classe détectée : \1", msg)
    msg = re.sub(r"^(\d+) parameter\(s\) defined$", r"\1 paramètre(s) défini(s)", msg)
    msg = re.sub(r"^10 paths OK, mean=(.+)$", r"10 trajectoires OK, moyenne=\1", msg)
    msg = re.sub(r"^variance SDE OK, rho=(.+)$", r"EDS de variance OK, rho=\1", msg)
    msg = re.sub(r"^Syntax error on line (\d+): (.+)$", r"Erreur de syntaxe ligne \1 : \2", msg)
    msg = re.sub(r"^Compilation error: (.+)$", r"Erreur de compilation : \1", msg)
    msg = re.sub(r"^Failed to instantiate: (.+)$", r"Échec de l'instanciation : \1", msg)
    msg = re.sub(r"^SDE test failed: (.+)$", r"Échec du test EDS : \1", msg)
    msg = re.sub(r"^Jump test failed: (.+)$", r"Échec du test de sauts : \1", msg)
    msg = re.sub(r"^Stoch vol test failed: (.+)$", r"Échec du test vol stochastique : \1", msg)
    msg = re.sub(r"^CF test failed: (.+)$", r"Échec du test CF : \1", msg)
    msg = re.sub(r"^Simulation test failed: (.+)$", r"Échec du test de simulation : \1", msg)
    return f"&ensp; :{status_color}[{status}] **{name}** — {msg}"


_PATTERNS: tuple[tuple[re.Pattern[str], str | Callable[[re.Match[str]], str]], ...] = (
    # Markdown bold wrapper for exact entries (model names, equation labels, etc.)
    (re.compile(r"^\*\*([^*]+)\*\*$"), _tr_bold_wrapper),
    # Spinner: model-consistent Greeks
    (
        re.compile(r"^Computing model-consistent Greeks under (.+?)(…|\.\.\.)$"),
        lambda m: f"Calcul des Greeks cohérents sous {_tr_inner(m.group(1))}…",
    ),
    # Sidebar pricing engine caption (supports compound " · " methods)
    (
        re.compile(r"^Premiums priced under (.+?) · (.+)$"),
        lambda m: (
            f"Primes pricées sous {_tr_inner(m.group(1))} · "
            + " · ".join(_tr_inner(p) for p in m.group(2).split(" · "))
        ),
    ),
    # VaR floor explanatory caption
    (
        re.compile(
            r"^The P&L floor \((.+?), the net debit\) is hit on more than 5% of the paths, "
            r"so VaR 95% sits exactly on it\. Expected shortfall beyond it: (.+)\.$"
        ),
        (
            r"Le plancher de P&L (\1, le débit net) est atteint sur plus de 5 % des trajectoires : "
            r"la VaR 95 % s'y situe exactement. Expected shortfall (CVaR) au-delà : \2."
        ),
    ),
    # Pricing comparison captions & spinners
    (
        re.compile(r"^MC Convergence — (.+)$"),
        lambda m: f"Convergence MC — {_tr_inner(m.group(1))}",
    ),
    (
        re.compile(r"^Computing SP convergence \((\d+) simulations up to N=([\d,]+)\)\.\.\.$"),
        r"Calcul de la convergence PS (\1 simulations jusqu'à N=\2)...",
    ),
    (
        re.compile(r"^Computing convergence \((\d+) simulations up to N=([\d,]+)\)(…|\.\.\.)$"),
        r"Calcul de la convergence (\1 simulations jusqu'à N=\2)…",
    ),
    (
        re.compile(r"^Available methods for (.+?): \*\*(.+?)\*\*$"),
        lambda m: (
            f"Méthodes disponibles pour {_tr_inner(m.group(1))} : "
            f"**{_tr_methods(m.group(2))}**"
        ),
    ),
    (
        re.compile(r"^Final Convergence \(N = ([\d,]+)\)$"),
        r"Convergence finale (N = \1)",
    ),
    (
        re.compile(r"^Final Comparison \(N = ([\d,]+)\)$"),
        r"Comparaison finale (N = \1)",
    ),
    (
        re.compile(r"^MC Price \(([\d,]+)\)$"),
        r"Prix MC (\1)",
    ),
    # Bottom equation expanders
    (
        re.compile(r"^Strategy Equations — (.+)$"),
        lambda m: f"Équations de la stratégie — {_tr_inner(m.group(1))}",
    ),
    (
        re.compile(r"^Product Equations — (.+)$"),
        lambda m: f"Équations du produit — {_tr_inner(m.group(1))}",
    ),
    (
        re.compile(r"^Model Equations — (.+)$"),
        lambda m: f"Équations du modèle — {_tr_inner(m.group(1))}",
    ),
    # Model selector & parameter panel dynamic captions/warnings
    (
        re.compile(r"^Parameters for (.+)$"),
        lambda m: f"Paramètres de {_tr_inner(m.group(1))}",
    ),
    (
        re.compile(r"^\*\*Volatility:\*\* ([^\s]+) (.+)$"),
        lambda m: f"**Volatilité :** {m.group(1)} {_tr_inner(m.group(2))}",
    ),
    (re.compile(r"^Initial vol = (.+)$"), r"Vol initiale = \1"),
    (re.compile(r"^Long-run vol = (.+)$"), r"Vol long terme = \1"),
    (
        re.compile(r"^✓ Feller: (.+)$"),
        r"✓ Feller respectée : \1",
    ),
    (
        re.compile(
            r"^⚠️ Feller violated: (.+?)\n\nVariance may become negative\. "
            r"Full Truncation scheme will be used\.$"
        ),
        (
            r"⚠️ Condition de Feller violée : \1\n\n"
            r"La variance peut devenir négative. Le schéma Full Truncation sera utilisé."
        ),
    ),
    (
        re.compile(r"^Feller OK: (.+)$"),
        r"Feller OK : \1",
    ),
    (
        re.compile(r"^⚠️ Feller violated: (.+)$"),
        r"⚠️ Condition de Feller violée : \1",
    ),
    (
        re.compile(r"^✓ Stationary: (.+?) · LR vol ≈ (.+)$"),
        r"✓ Stationnaire : \1 · Vol LT ≈ \2",
    ),
    (
        re.compile(r"^✓ Stationary: (.+)$"),
        r"✓ Stationnaire : \1",
    ),
    (
        re.compile(
            r"^⚠️ Non-stationary: (.+?)\n\nVolatility may explode\. "
            r"Consider reducing α or β\.$"
        ),
        (
            r"⚠️ Non stationnaire : \1\n\n"
            r"La volatilité peut diverger. Envisagez de réduire α ou β."
        ),
    ),
    (
        re.compile(r"^⚠️ (.+?) = (.+?) ≥ 1 — non-stationary$"),
        r"⚠️ \1 = \2 ≥ 1 — non stationnaire",
    ),
    (
        re.compile(r"^Persistence (.+?) = (.+?) · Long-run vol ≈ (.+)$"),
        r"Persistance \1 = \2 · Vol long terme ≈ \3",
    ),
    # Sidebar condition warning: "⚠️ {c['name']}: {c['description']}"
    (
        re.compile(r"^⚠️ ([^:]+): (.+)$"),
        lambda m: f"⚠️ {_tr_inner(m.group(1))} : {_tr_inner(m.group(2))}",
    ),
    # Strategy builder leg labels & counters
    (re.compile(r"^\+ Leg (\d+)$"), r"+ Jambe \1"),
    (re.compile(r"^Leg (\d+)$"), r"Jambe \1"),
    (re.compile(r"^(\d+) legs?( \+ 100 shares)?$"), _tr_legs_text),
    (re.compile(r"^([\d,]+) shares @ \$(.+)$"), r"\1 actions @ $\2"),
    (
        re.compile(r"^Up barrier \$(.+?) <= spot \$(.+)$"),
        r"Barrière haute $\1 ≤ spot $\2",
    ),
    (
        re.compile(r"^Down barrier \$(.+?) >= spot \$(.+)$"),
        r"Barrière basse $\1 ≥ spot $\2",
    ),
    # Custom model editor status & validation lines
    (
        re.compile(r"^Active custom model: \*\*(.+?)\*\*$"),
        r"Modèle personnalisé actif : **\1**",
    ),
    (
        re.compile(
            r"^Model \*\*(.+?)\*\* registered and selected in the sidebar\.$"
        ),
        r"Modèle **\1** enregistré et sélectionné dans la barre latérale.",
    ),
    (
        re.compile(r"^&ensp; :(green|red)\[(PASS|FAIL)\] \*\*(.+?)\*\* — (.+)$"),
        _tr_validation_line,
    ),
    # Errors & progress
    (re.compile(r"^Simulation error: (.+)$"), r"Erreur de simulation : \1"),
    (re.compile(r"^Model Greeks: (.+)$"), r"Greeks modèle : \1"),
    (re.compile(r"^MC Greeks: (.+)$"), r"Greeks MC : \1"),
    # Structured product summary & chart annotations
    (
        re.compile(r"^\$([\d,.]+) \(Bond \+ Call Spread \(BS\)\)$"),
        r"$\1 (Obligation + Call Spread (BS))",
    ),
    (
        re.compile(r"^(\d+(?:\.\d+)?)Y$"),
        lambda m: f"{m.group(1)} an" if float(m.group(1)) <= 1.0 else f"{m.group(1)} ans",
    ),
    (re.compile(r"^Choice t=(.+)y$"), r"Choix t=\1 an"),
    (re.compile(r"^KI Barrier \((.+)\)$"), r"Barrière KI (\1)"),
    (re.compile(r"^Protection \((.+)\)$"), r"Protection (\1)"),
    (re.compile(r"^Ref (.+): \$(.+)$"), r"Réf. \1 : $\2"),
    (re.compile(r"^Barrier breached at t=(.+)$"), r"Barrière franchie à t=\1"),
    (re.compile(r"^Barrier breach t=(.+)$"), r"Franchissement barrière t=\1"),
    (re.compile(r"^Autocalled t=(.+)$"), r"Autocallé à t=\1"),
    (re.compile(r"^(Obs \d+: S=.+?) \| AUTOCALLED$"), r"\1 | AUTOCALLÉ"),
    (re.compile(r"^(Obs \d+: S=.+?) \| Coupon paid$"), r"\1 | Coupon versé"),
    (re.compile(r"^(Obs \d+: S=.+?) \| Coupon missed$"), r"\1 | Coupon manqué"),
)


# ═════════════════════════════════════════════════════════════════════════
# 3. LONGEST-FIRST SAFE MULTI-WORD PHRASES (for composite HTML/tooltip prose)
# ═════════════════════════════════════════════════════════════════════════

_PHRASES: tuple[tuple[str, str], ...] = (
    # Structured product rich-HTML hover tooltips (split around <b> tags by core.py)
    (
        "guarantees return of the notional at maturity (bond floor) while offering participation in the upside. The upside may be capped. Decomposition: zero-coupon bond + call option spread.",
        "garantit le remboursement du nominal à maturité (plancher obligataire) tout en offrant une participation à la hausse, éventuellement cappée. Décomposition : obligation zéro-coupon + call spread.",
    ),
    (
        "pays an above-market fixed coupon in exchange for the investor bearing downside risk via a knock-in put. If the underlying breaches the barrier, the investor receives depreciated shares at maturity.",
        "verse un coupon fixe supérieur au marché en échange d'un risque baissier via un put knock-in. Si le sous-jacent franchit la barrière, l'investisseur reçoit des actions dépréciées à maturité.",
    ),
    (
        "pays conditional coupons if the underlying stays above a coupon barrier. If above the autocall trigger at any observation date, it terminates early returning notional + coupon. Capital is at risk via a knock-in put.",
        "verse des coupons conditionnels si le sous-jacent reste au-dessus de la barrière coupon. Au-dessus du seuil d'autocall à une date d'observation, il est remboursé par anticipation (nominal + coupon). Capital à risque via un put knock-in.",
    ),
    (
        "pays frequent conditional coupons (monthly) with memory feature. If the underlying is above the autocall trigger, it terminates early. Capital is protected by a knock-in put barrier.",
        "verse des coupons conditionnels fréquents (mensuels) avec effet mémoire. Au-dessus du seuil d'autocall, il se termine par anticipation. Le capital est protégé par une barrière put knock-in.",
    ),
    (
        "offers capital protection at maturity plus leveraged participation in the upside. If the underlying touches the upper knock-out barrier, participation is replaced by a fixed rebate.",
        "offre une protection du capital à maturité et une participation avec levier à la hausse. Si le sous-jacent touche la barrière knock-out haute, la participation est remplacée par un rebate fixe.",
    ),
    (
        "certificate profits from both upside and downside moves (absolute performance). If the knock-in barrier is breached, the investor bears the full downside loss.",
        "profite des mouvements haussiers comme baissiers (performance absolue). Si la barrière knock-in est franchie, l'investisseur supporte l'intégralité de la perte baissière.",
    ),
    (
        "features a growing coupon that increases with time (snowball effect). Combined with autocall trigger and knock-in put for capital protection.",
        "offre un coupon croissant avec le temps (effet boule de neige), combiné à un seuil d'autocall et un put knock-in pour la protection du capital.",
    ),
    # Safe multi-word phrases for any remaining composite text
    ("Geometric Brownian Motion", "Mouvement brownien géométrique"),
    ("Heston Stochastic Volatility", "Heston (volatilité stochastique)"),
    ("Merton Jump-Diffusion", "Merton (sauts-diffusion)"),
    ("Bates (Heston + Jumps)", "Bates (Heston + sauts)"),
    ("NGARCH (Nonlinear)", "NGARCH (non linéaire)"),
    ("GJR-GARCH (Threshold)", "GJR-GARCH (à seuil)"),
    ("Capital Protected Note", "Capital Protected Note"),
    ("Days to Expiration:", "Jours avant échéance (DTE) :"),
    ("Realized Volatility", "Volatilité réalisée"),
    ("Underlying Price", "Prix du sous-jacent"),
    ("Terminal Price", "Prix terminal"),
    ("Mark-to-Market P&L", "P&L mark-to-market"),
    ("Expected Return", "Rendement espéré"),
    ("Risk-Free Rate", "Taux sans risque"),
    ("Dividend Yield", "Taux de dividende"),
    ("Time Horizon", "Horizon temporel"),
    ("Number of Paths", "Nombre de trajectoires"),
    ("Time Steps", "Pas de temps"),
    ("Random Seed", "Graine aléatoire"),
    ("Monte Carlo", "Monte-Carlo"),
)


SIMULATION_EN_TO_FR = Translator(
    target_lang="fr",
    exact=_EXACT,
    patterns=_PATTERNS,
    phrases=_PHRASES,
)

__all__ = ["SIMULATION_EN_TO_FR"]

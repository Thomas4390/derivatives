"""
Curated English → French i18n catalog for App 2 (Model Calibration Explorer)
=============================================================================

Covers ``streamlit_app/calibration/`` (app header, sidebar panels, equations
panel, glossary, live progress, custom model editor, all 7 tabs, theory prose,
and Plotly charts / DataFrames) while preserving standard quant anglicisms
(spot, strike, skew, smile, moneyness, RMSE, MSE, IV, Feller, Jacobian, solver,
loss landscape, QQ-plot, SPX, DTE, bid-ask, spread, vega, ATM, OTM, pricing,
payoff, Monte-Carlo, FFT, MLE, NLL, AIC, BIC, multi-start, warm start, etc.).

Author: Thomas Vaudescal
Created: 2026
"""

from __future__ import annotations

import re
from collections.abc import Callable

from streamlit_app.i18n.core import Translator

# ── Exact translations (fast-path lookup, whitespace/quote normalised) ────

EXACT: dict[str, str] = {
    # ── Page header & app.py banners ───────────────────────────────────────
    "Model Calibration Explorer": "Explorateur de calibration de modèles",
    "Educational Tool": "Outil pédagogique",
    (
        "Watch stochastic-model calibration converge in real time — "
        "compare LM-JAX, Differential Evolution, Nelder-Mead and L-BFGS-B "
        "on synthetic ground truth or real SPX option chains."
    ): (
        "Observez la calibration de modèles stochastiques converger en temps réel — "
        "comparez LM-JAX, Differential Evolution, Nelder-Mead et L-BFGS-B "
        "sur une surface synthétique de référence ou sur des chaînes d'options SPX réelles."
    ),
    (
        "Calibration stopped — the best-so-far point of the interrupted run "
        "was kept (look for the ⏸ stopped badge in the Compare / Diagnostics "
        "tabs). Any previously completed run is unchanged."
    ): (
        "Calibration arrêtée — le meilleur point atteint lors du run interrompu "
        "a été conservé (repérez le badge ⏸ arrêté dans les onglets Comparaison / "
        "Diagnostics). Tout run déjà terminé reste inchangé."
    ),
    "Loading market data…": "Chargement des données de marché…",
    "Computing loss landscape…": "Calcul du loss landscape…",
    "No solver selected — pick at least one in the sidebar.": (
        "Aucun solver sélectionné — choisissez-en au moins un dans la barre latérale."
    ),
    "No candidate model selected — pick at least one in the sidebar.": (
        "Aucun modèle candidat sélectionné — choisissez-en au moins un dans la barre latérale."
    ),
    # ── Main tabs ──────────────────────────────────────────────────────────
    "🌐 Setup & Data": "🌐 Configuration & Données",
    "▶️ Live Calibration": "▶️ Calibration live",
    "🗺️ Loss Landscape": "🗺️ Paysage de perte",
    "🔬 Diagnostics": "🔬 Diagnostics",
    "⚖️ Compare & Restarts": "⚖️ Comparaison & Restarts",
    "🧪 Custom Model": "🧪 Modèle custom",
    "📚 Theory": "📚 Théorie",
    # ── Glossary popover ───────────────────────────────────────────────────
    "📖 Glossary": "📖 Glossaire",
    "Alphabetical symbol reference": "Référence alphabétique des symboles",
    "**Symbol reference** — same definitions used everywhere in the app.": (
        "**Référence des symboles** — mêmes définitions partout dans l'application."
    ),
    # ── Sidebar: Run button & family picker ────────────────────────────────
    "▶  Run calibration": "▶  Lancer la calibration",
    "Run every selected solver on every candidate model and stream live progress.": (
        "Exécute chaque solver sélectionné sur chaque modèle candidat avec suivi en temps réel."
    ),
    "🗂️ Data Family": "🗂️ Famille de données",
    "ℚ · Surface": "ℚ · Surface",
    "ℙ · Returns": "ℙ · Rendements",
    "📖 About the P and Q measures": "📖 À propos des mesures P et Q",
    "What is the difference between the P and Q measures?": (
        "Quelle est la différence entre les mesures P et Q ?"
    ),
    r"""
### Two probability measures, one asset

In financial modelling, an asset's dynamics are described under a
**probability measure** — a rule that assigns probabilities to future
scenarios. The *same* underlying can be modelled under different
measures, each one tailored to a different question.

#### 📈 **P — the physical (real-world) measure**

Under **P** the stock drifts at its *true* expected return $\mu$:

$$
\mathrm{d}S_t \,=\, \mu\, S_t\,\mathrm{d}t \,+\, \sigma\, S_t\,\mathrm{d}W_t^{\mathbb{P}}.
$$

- **What it answers** — *What will actually happen?*
  Forecasting, risk management, VaR, expected P&L.
- **How we estimate it** — fit to the **historical return series**
  (e.g. a GARCH likelihood). Whatever drift the data exhibit is what $\mu$ is.

#### 💰 **Q — the risk-neutral measure**

Under **Q** the drift is *replaced* by the risk-free rate $r$ (net of
the dividend yield $q$):

$$
\mathrm{d}S_t \,=\, (r - q)\, S_t\,\mathrm{d}t \,+\, \sigma\, S_t\,\mathrm{d}W_t^{\mathbb{Q}}.
$$

- **What it answers** — *What is a derivative worth today?*
  Option pricing, hedging, calibration to traded quotes.
- **How we estimate it** — fit so the **model reproduces today's option
  prices** (the implied-volatility surface). The real-world drift $\mu$
  is irrelevant: no-arbitrage forces it to $r - q$.

#### 🔄 The bridge — Girsanov's theorem

P and Q are linked by a **change of measure**: the *volatility
structure* is preserved, only the *drift* changes. That is also why a
P-fit GARCH can be mapped to a Q surface via the **Duan (1995)
LRNVR** — used here for the *Returns* family's Diagnostics surface with
risk premium $\lambda = 0$.

#### How this app uses them

| Family | Measure | Data source | Estimation |
|---|---|---|---|
| **Surface (options)** | $\mathbb{Q}$ | implied-vol grid | least squares on option prices |
| **Returns (GARCH)** | $\mathbb{P}$ | log-return time series | maximum likelihood |

The two consume **different data** and answer **different questions**,
so they cannot share a single calibration run. Switching family here
resets the model dropdowns to that family's defaults.
""".strip(): r"""
### Deux mesures de probabilité, un même actif

En modélisation financière, la dynamique d'un actif est décrite sous une
**mesure de probabilité** — une règle attribuant des probabilités aux
scénarios futurs. Le *même* sous-jacent peut être modélisé sous différentes
mesures, chacune répondant à une question distincte.

#### 📈 **P — la mesure physique (monde réel)**

Sous **P**, l'actif dérive à son *véritable* rendement espéré $\mu$ :

$$
\mathrm{d}S_t \,=\, \mu\, S_t\,\mathrm{d}t \,+\, \sigma\, S_t\,\mathrm{d}W_t^{\mathbb{P}}.
$$

- **Ce à quoi elle répond** — *Que va-t-il réellement se passer ?*
  Prévision, gestion des risques, VaR, P&L espéré.
- **Comment on l'estime** — ajustement sur la **série historique des rendements**
  (ex. vraisemblance GARCH). Le drift observé dans les données correspond à $\mu$.

#### 💰 **Q — la mesure risque-neutre**

Sous **Q**, le drift est *remplacé* par le taux sans risque $r$ (net du
taux de dividende $q$) :

$$
\mathrm{d}S_t \,=\, (r - q)\, S_t\,\mathrm{d}t \,+\, \sigma\, S_t\,\mathrm{d}W_t^{\mathbb{Q}}.
$$

- **Ce à quoi elle répond** — *Que vaut un produit dérivé aujourd'hui ?*
  Pricing d'options, hedging, calibration sur les cotations de marché.
- **Comment on l'estime** — ajustement afin que le **modèle reproduise les prix
  d'options du jour** (la surface d'implied vol). Le drift réel $\mu$
  n'intervient pas : l'absence d'arbitrage le fixe à $r - q$.

#### 🔄 Le pont — théorème de Girsanov

P et Q sont reliées par un **changement de mesure** : la *structure de
volatilité* est préservée, seul le *drift* change. C'est aussi pourquoi un
GARCH estimé sous P peut être projeté vers une surface sous Q via la
**LRNVR de Duan (1995)** — utilisée ici pour la surface Diagnostics de la
famille *Rendements* avec prime de risque $\lambda = 0$.

#### Utilisation dans cette application

| Famille | Mesure | Source de données | Estimation |
|---|---|---|---|
| **Surface (options)** | $\mathbb{Q}$ | grille d'implied vol | moindres carrés sur les prix d'options |
| **Rendements (GARCH)** | $\mathbb{P}$ | série de log-returns | maximum de vraisemblance (MLE) |

Les deux consomment des **données différentes** et répondent à des **questions
différentes** ; elles ne peuvent donc pas partager un même run de calibration.
Changer de famille réinitialise les sélecteurs de modèles par défaut.
""".strip(),
    # ── Sidebar: Data source ───────────────────────────────────────────────
    "📡 Data Source": "📡 Source de données",
    (
        "⚙️ Returns-based models (GARCH family) are calibrated on a "
        "synthetic log-return series — real-data switch is hidden."
    ): (
        "⚙️ Les modèles sur rendements (famille GARCH) sont calibrés sur une "
        "série synthétique de log-returns — l'option données réelles est masquée."
    ),
    "⚙️ No SPX snapshot bundled — falling back to synthetic data.": (
        "⚙️ Aucun snapshot SPX embarqué — bascule sur les données synthétiques."
    ),
    "Synthetic (ground truth)": "Synthétique (vérité terrain)",
    "Real (SPX)": "Réel (SPX)",
    "No embedded SPX snapshots found.": "Aucun snapshot SPX embarqué trouvé.",
    "SPX snapshot": "Snapshot SPX",
    "Filtering": "Filtrage",
    "DTE range (days)": "Plage de DTE (jours)",
    (
        "Keep only quotes whose days-to-expiry fall in this "
        "window. Very short tenors (< 7 days) have unstable "
        "bid-ask spreads, and SPX trades thinly past 60 DTE in "
        "some snapshots."
    ): (
        "Conserve uniquement les cotations dont le DTE se situe dans cette "
        "fenêtre. Les maturités très courtes (< 7 jours) ont des spreads "
        "bid-ask instables, et le SPX est moins liquide au-delà de 60 DTE dans "
        "certains snapshots."
    ),
    "Moneyness range": "Plage de moneyness",
    ("Keep only quotes with K/S₀ in this range. Deep OTM wings are usually noisy."): (
        "Conserve uniquement les cotations avec K/S₀ dans cette plage. Les ailes "
        "deep OTM sont généralement bruitées."
    ),
    "Risk-free rate": "Taux sans risque",
    (
        "Annual continuously-compounded risk-free rate used in the "
        "Black-Scholes IV inversion."
    ): (
        "Taux sans risque annuel composé en continu, utilisé pour "
        "l'inversion d'IV Black-Scholes."
    ),
    "Dividend yield": "Taux de dividende",
    "Annual continuous dividend yield. SPX hovers around 1.3–1.6 %.": (
        "Taux de dividende continu annuel. Le SPX se situe généralement autour de 1,3–1,6 %."
    ),
    # ── Sidebar: Model pickers ─────────────────────────────────────────────
    "🧬 Generator (ground truth)": "🧬 Générateur (vérité terrain)",
    "🎯 Candidate Models": "🎯 Modèles candidats",
    # ── Sidebar: True params ───────────────────────────────────────────────
    "🎯 True Params (synthetic only)": "🎯 Vrais paramètres (synthétique)",
    "Switch back to synthetic to control the ground truth.": (
        "Repassez en mode synthétique pour contrôler la vérité terrain."
    ),
    "🎯 True Parameters": "🎯 Vrais paramètres",
    "These generate the synthetic data we'll calibrate against.": (
        "Ces paramètres génèrent les données synthétiques servant de cible à la calibration."
    ),
    # ParamSpec labels & descriptions (config/model_registry.py)
    "v₀ (initial variance)": "v₀ (variance initiale)",
    "κ (mean-reversion speed)": "κ (vitesse de retour à la moyenne)",
    "σ² (long-run variance)": "σ² (variance long terme)",
    "α (vol of vol)": "α (vol-of-vol)",
    "ρ (spot-vol correlation)": "ρ (corrélation spot-vol)",
    "σ (diffusion vol)": "σ (vol de diffusion)",
    "λ (jump intensity, annualised)": "λ (intensité de sauts, annualisée)",
    "α_J (mean log-jump)": "α_J (moyenne des log-sauts)",
    "σ_J (jump std)": "σ_J (écart-type des sauts)",
    "ω (variance intercept)": "ω (constante de variance)",
    "α (ARCH effect)": "α (effet ARCH)",
    "β (GARCH persistence)": "β (persistance GARCH)",
    "γ (risk-neutral leverage)": "γ (levier risque-neutre)",
    "h₀ (initial variance)": "h₀ (variance initiale)",
    "γ (risk-neutral asymmetry)": "γ (asymétrie risque-neutre)",
    "ω (intercept)": "ω (constante)",
    "γ (leverage, physical)": "γ (levier, mesure physique)",
    "σ (volatility)": "σ (volatilité)",
    "Initial spot variance — square of initial vol.": (
        "Variance spot initiale — carré de la volatilité initiale."
    ),
    "Speed at which variance reverts to its long-run mean.": (
        "Vitesse de retour de la variance vers sa moyenne de long terme."
    ),
    "Long-run variance level — square of the long-run vol.": (
        "Niveau de variance long terme — carré de la volatilité long terme."
    ),
    "Diffusion coefficient of the variance process — controls smile curvature.": (
        "Coefficient de diffusion du processus de variance — contrôle la courbure du smile."
    ),
    (
        "Correlation between spot and variance Brownian motions — negative "
        "for equities (leverage effect)."
    ): (
        "Corrélation entre les mouvements browniens du spot et de la variance — "
        "négative sur les actions (effet de levier)."
    ),
    "Brownian diffusion volatility (continuous component).": (
        "Volatilité de diffusion brownienne (composante continue)."
    ),
    "Expected number of jumps per year.": "Nombre espéré de sauts par an.",
    "Mean of the log-jump size — usually negative for equity tail risk.": (
        "Moyenne de la taille des log-sauts — généralement négative pour le risque de queue actions."
    ),
    "Standard deviation of the log-jump distribution.": (
        "Écart-type de la distribution des log-sauts."
    ),
    "Constant term ω of the variance recursion.": (
        "Terme constant ω de la récurrence de variance."
    ),
    "Sensitivity of variance to last squared return.": (
        "Sensibilité de la variance au dernier rendement au carré."
    ),
    "Persistence of past variance — α + β must be < 1 for stationarity.": (
        "Persistance de la variance passée — α + β doit être < 1 pour la stationnarité."
    ),
    "Constant term ω of the risk-neutral variance recursion (per period).": (
        "Terme constant ω de la récurrence de variance risque-neutre (par période)."
    ),
    "ARCH coefficient — sensitivity of variance to the squared shock.": (
        "Coefficient ARCH — sensibilité de la variance au choc au carré."
    ),
    "GARCH persistence of past variance.": ("Persistance GARCH de la variance passée."),
    (
        "Risk-neutral leverage — asymmetric shock shift. Large (O(100)) because "
        "it scales √hₜ; stationarity requires β + αγ² < 1."
    ): (
        "Levier risque-neutre — décalage asymétrique du choc. Grand (O(100)) car "
        "il multiplie √hₜ ; la stationnarité exige β + αγ² < 1."
    ),
    "Initial conditional variance h₁ (per period).": (
        "Variance conditionnelle initiale h₁ (par période)."
    ),
    (
        "Risk-neutral asymmetry γ* = γ + λ. Unlike Heston-Nandi (O(100)) it is "
        "O(1) here, entering as (z − γ)²; stationarity requires β + α(1+γ²) < 1."
    ): (
        "Asymétrie risque-neutre γ* = γ + λ. Contrairement à Heston-Nandi (O(100)), "
        "elle est ici d'ordre O(1) via (z − γ)² ; la stationnarité exige β + α(1+γ²) < 1."
    ),
    "GARCH persistence of past variance. Stationarity needs β + α < 1.": (
        "Persistance GARCH de la variance passée. La stationnarité exige β + α < 1."
    ),
    "Symmetric ARCH coefficient (applies to every shock).": (
        "Coefficient ARCH symétrique (s'applique à tous les chocs)."
    ),
    (
        "GARCH persistence of past variance. With α and γ, stationarity "
        "needs β + α + γ/2 < 1 (default keeps it ≈ 0.97)."
    ): (
        "Persistance GARCH de la variance passée. Avec α et γ, la stationnarité "
        "exige β + α + γ/2 < 1 (la valeur par défaut la maintient à ≈ 0,97)."
    ),
    (
        "Risk-neutral leverage-indicator coefficient (γ* = γ + λ): extra "
        "ARCH on negative shocks → skew. Stationarity needs β + α + γ/2 < 1."
    ): (
        "Coefficient indicateur de levier risque-neutre (γ* = γ + λ) : effet ARCH "
        "supplémentaire sur les chocs négatifs → skew. La stationnarité exige β + α + γ/2 < 1."
    ),
    (
        "Physical-measure (P) leverage — negative shocks raise variance "
        "more when γ > 0. Under risk-neutral pricing it maps to "
        "γ* = γ + λ (the app's forward map assumes λ = 0)."
    ): (
        "Levier sous mesure physique (P) — les chocs négatifs augmentent davantage "
        "la variance lorsque γ > 0. En pricing risque-neutre, il devient "
        "γ* = γ + λ (la projection de l'app suppose λ = 0)."
    ),
    (
        "Physical-measure (P) leverage-indicator coefficient "
        "(non-negative). Risk-neutral pricing uses γ* = γ + λ "
        "(forward map assumes λ = 0)."
    ): (
        "Coefficient indicateur de levier sous mesure physique (P) "
        "(positif ou nul). Le pricing risque-neutre utilise γ* = γ + λ "
        "(la projection suppose λ = 0)."
    ),
    "Constant Black-Scholes implied volatility.": (
        "Implied vol Black-Scholes constante."
    ),
    # ── Sidebar: Synthetic data config ─────────────────────────────────────
    "⚙️ Synthetic Data Config": "⚙️ Config. données synthétiques",
    "# Strikes": "Nb de strikes",
    (
        "Number of strike points across the synthetic surface. "
        "More strikes → smoother smile but more quotes to fit."
    ): (
        "Nombre de strikes sur la surface synthétique. "
        "Plus de strikes → smile plus lisse mais plus de cotations à calibrer."
    ),
    "Spot S₀": "Spot S₀",
    (
        "Synthetic underlying price. Strikes auto-size around each "
        "maturity's forward F = S₀·e^{(r−q)T}."
    ): (
        "Prix du sous-jacent synthétique. Les strikes s'adaptent automatiquement "
        "autour du forward F = S₀·e^{(r−q)T} de chaque maturité."
    ),
    "Risk-free rate r": "Taux sans risque r",
    "Annual continuously-compounded risk-free rate.": (
        "Taux sans risque annuel composé en continu."
    ),
    "# Maturities": "Nb de maturités",
    "Number of maturity slices on the surface.": (
        "Nombre de tranches de maturité sur la surface."
    ),
    "Dividend yield q": "Taux de dividende q",
    "Annual continuous dividend yield used in forward pricing.": (
        "Taux de dividende continu annuel utilisé dans le pricing forward."
    ),
    "Seed": "Seed",
    (
        "RNG seed for the synthetic noise. Same seed + same params "
        "= reproducible quotes."
    ): (
        "Seed du générateur aléatoire pour le bruit synthétique. Même seed + "
        "mêmes paramètres = cotations reproductibles."
    ),
    "Strike span (± σ√T)": "Étendue des strikes (± σ√T)",
    (
        "Half-width of the strike grid in standard deviations (σ√T) around the "
        "forward. Strikes auto-size to each maturity's vol — K = F·exp(m·σ_T·√T) — "
        "so the surface fills for every model (low-vol GARCH as well as jump "
        "models) and each maturity's smile is shown in the same moneyness frame."
    ): (
        "Demi-largeur de la grille de strikes en écarts-types (σ√T) autour du "
        "forward. Les strikes s'ajustent à la vol de chaque maturité — "
        "K = F·exp(m·σ_T·√T) — afin que la surface se remplisse pour tout modèle "
        "(GARCH basse vol comme modèles à sauts) dans un repère de moneyness commun."
    ),
    "Maturity range (years)": "Plage de maturités (années)",
    (
        "Maturity bounds. Very short tenors stress the variance "
        "process (Heston small-time behaviour); long tenors stress θ."
    ): (
        "Bornes de maturité. Les maturités très courtes testent le processus "
        "de variance (comportement court terme de Heston) ; les longues testent σ²."
    ),
    "Bid-ask noise": "Bruit bid-ask",
    "Proportional Gaussian noise on prices (relative standard deviation).": (
        "Bruit gaussien proportionnel sur les prix (écart-type relatif)."
    ),
    "X-axis": "Axe X",
    (
        "How to label the surface/smile x-axis. The synthetic grid is always "
        "built on σ√T-moneyness (so it fills without gaps); this only changes "
        "the displayed units — no re-fit, no regeneration. Standard axes are "
        "per-maturity, so the surface fans out with maturity (a real vol "
        "surface's natural shape)."
    ): (
        "Unité affichée sur l'axe X des surfaces et smiles. La grille synthétique "
        "est toujours générée en moneyness σ√T (sans trous) ; ce choix ne change "
        "que l'affichage — sans recalibration ni régénération. Les axes standards "
        "varient par maturité, donnant à la surface son éventail naturel."
    ),
    "Log-moneyness  ln(K/F)": "Log-moneyness  ln(K/F)",
    "σ√T-moneyness": "Moneyness σ√T",
    "Strike  K ($)": "Strike  K ($)",
    "Moneyness  K / F": "Moneyness  K / F",
    "# Periods (days)": "Nb de périodes (jours)",
    (
        "Length of the synthetic log-return series. GARCH MLE needs "
        "≥ ~500 observations for stable parameter estimates."
    ): (
        "Longueur de la série synthétique de log-returns. Le MLE GARCH requiert "
        "≥ ~500 observations pour des estimations stables."
    ),
    "Annualisation": "Annualisation",
    (
        "Periods per year — 252 = daily, 52 = weekly, 12 = monthly. "
        "Affects the σ-annualised display only, not the fit itself."
    ): (
        "Périodes par an — 252 = journalier, 52 = hebdomadaire, 12 = mensuel. "
        "Affecte uniquement l'affichage de σ annualisée, pas la calibration."
    ),
    "Initial S₀": "Spot initial S₀",
    "Starting price level for the simulated path.": (
        "Niveau de prix initial de la trajectoire simulée."
    ),
    "Drift μ": "Drift μ",
    (
        "Annualised expected log-return. GARCH families filter out "
        "the mean before fitting variance so this rarely matters."
    ): (
        "Log-rendement espéré annualisé. Les modèles GARCH centrent la moyenne "
        "avant d'estimer la variance, son impact reste donc minime."
    ),
    "RNG seed for the simulated returns. Same seed = reproducible.": (
        "Seed du générateur aléatoire pour les rendements simulés. Même seed = reproductible."
    ),
    # ── Sidebar: Solver panel ──────────────────────────────────────────────
    "🚀 Solvers": "🚀 Solvers",
    "Pick at least one candidate model to enable solver selection.": (
        "Sélectionnez au moins un modèle candidat pour activer le choix des solvers."
    ),
    (
        "iv_gbm uses closed-form inversion — no iterative solver. "
        "Pick another candidate to enable a solver."
    ): (
        "iv_gbm utilise une inversion fermée — aucun solver itératif. "
        "Choisissez un autre modèle candidat pour activer un solver."
    ),
    "Active solvers": "Solvers actifs",
    "Max function evaluations": "Max évaluations de fonction",
    (
        "Per-restart evaluation budget, honoured by every solver. LM "
        "converges in ~50–200; DE / NM are derivative-free and need "
        "1000+ to actually explore. DE rounds the budget to whole "
        "generations and stops at the cap (overshoot ≤ one generation)."
    ): (
        "Budget d'évaluations par restart, respecté par chaque solver. LM "
        "converge en ~50–200 ; DE / NM sont sans dérivées et nécessitent "
        "1000+ pour bien explorer. DE arrondit le budget à des générations "
        "entières et s'arrête au plafond (dépassement ≤ une génération)."
    ),
    (
        "**DE budget is low** — the global solver typically needs ≥ 1000 "
        "evaluations to actually explore the parameter space. Increase "
        "`Max function evaluations` above before running."
    ): (
        "**Budget DE faible** — ce solver global nécessite en général ≥ 1000 "
        "évaluations pour explorer l'espace des paramètres. Augmentez "
        "`Max évaluations de fonction` ci-dessus avant de lancer."
    ),
    "⚙️ Advanced settings": "⚙️ Paramètres avancés",
    "Multi-start restarts": "Restarts multi-start",
    (
        "Multi-start is disabled for this selection — GARCH MLE runs a "
        "single L-BFGS-B fit, the nonaffine GARCH-Q surface models run a "
        "single seeded start, and the custom model has no restart loop. "
        "Switch to a built-in surface model (Heston / Bates / Merton) to "
        "use restarts."
    ): (
        "Le multi-start est désactivé pour cette sélection — GARCH MLE exécute un "
        "seul fit L-BFGS-B, les modèles de surface GARCH-Q non affines un seul "
        "départ initialisé, et le modèle custom n'a pas de boucle de restarts. "
        "Sélectionnez un modèle de surface intégré (Heston / Bates / Merton) pour "
        "utiliser les restarts."
    ),
    (
        "Number of independent restarts run by each surface "
        "calibrator. More restarts → better odds of finding the "
        "global minimum at the cost of `n_restarts × max_nfev` "
        "evaluations per (model, solver) pair."
    ): (
        "Nombre de restarts indépendants exécutés par chaque calibrateur de surface. "
        "Plus de restarts → meilleures chances de trouver le minimum global, "
        "au prix de `n_restarts × max_nfev` évaluations par paire (modèle, solver)."
    ),
    "Seed (DE)": "Seed (DE)",
    (
        "Random seed forwarded to Differential Evolution. "
        "DE is the only stochastic solver wired here — changing "
        "the seed produces a different exploration trajectory "
        "(and usually a slightly different final fit). Hold it "
        "fixed to make a run exactly reproducible; vary it to "
        "study how much of the result depends on luck."
    ): (
        "Seed aléatoire transmise à Differential Evolution. "
        "DE est le seul solver stochastique ici — modifier la seed produit "
        "une trajectoire d'exploration différente (et un fit final légèrement "
        "différent). Gardez-la fixe pour la reproductibilité ; faites-la varier "
        "pour mesurer la sensibilité au tirage."
    ),
    # ── Sidebar: Objective panel ───────────────────────────────────────────
    "🎯 Objective functions": "🎯 Fonctions objectif",
    "Pick at least one candidate model to enable objective selection.": (
        "Sélectionnez au moins un modèle candidat pour activer le choix d'objectif."
    ),
    (
        "GARCH-family calibration uses maximum-likelihood on log-returns — "
        "the loss is the log-likelihood, not a price-error norm."
    ): (
        "La calibration de la famille GARCH utilise le maximum de vraisemblance "
        "(MLE) sur les log-returns — la loss est la log-vraisemblance, pas une "
        "norme d'erreur de prix."
    ),
    "Selected model uses a closed-form inversion — no iterative loss to choose.": (
        "Le modèle sélectionné utilise une inversion fermée — aucune loss itérative à choisir."
    ),
    "Active objectives": "Objectifs actifs",
    "⚙️ Objective settings": "⚙️ Paramètres d'objectif",
    "Huber threshold δ (price units)": "Seuil de Huber δ (unités de prix)",
    (
        "Below δ: quadratic penalty (sensitive to small errors). "
        "Above δ: linear penalty (robust to outliers). "
        "Rule of thumb: 5% of the median quote price."
    ): (
        "En dessous de δ : pénalité quadratique (sensible aux petites erreurs). "
        "Au-dessus de δ : pénalité linéaire (robuste aux outliers). "
        "Règle pratique : 5 % du prix médian des cotations."
    ),
    "Log-price mode": "Mode log-prix",
    (
        "Checked: residual = log(P_mod) − log(P_mkt). "
        "Otherwise: (P_mod − P_mkt) / P_mkt. Log mode is more "
        "stable for large errors but asymmetric on over/under-pricing."
    ): (
        "Coché : résidu = log(P_mod) − log(P_mkt). "
        "Sinon : (P_mod − P_mkt) / P_mkt. Le mode log est plus stable "
        "pour les grandes erreurs mais asymétrique entre sur- et sous-pricing."
    ),
    (
        "ℹ️  **IV MSE** is JAX-traceable via the implicit function theorem: "
        "the forward IV inversion runs through `jax.pure_callback`, and the "
        "JVP propagates $\\partial\\sigma/\\partial P = 1/\\mathcal{V}^{BS}(\\sigma^\\star)$ "
        "— the same identity that motivates `vega_weighted` as a first-order "
        "approximation, but evaluated *exactly* at the converged $\\sigma^\\star$."
    ): (
        "ℹ️  **IV MSE** est traçable dans JAX via le théorème des fonctions implicites : "
        "l'inversion d'IV passe par `jax.pure_callback`, et le JVP propage "
        "$\\partial\\sigma/\\partial P = 1/\\mathcal{V}^{BS}(\\sigma^\\star)$ "
        "— la même identité qui motive `vega_weighted` au premier ordre, "
        "mais évaluée *exactement* au $\\sigma^\\star$ convergé."
    ),
    "📖 Compare the objective functions (literature)": (
        "📖 Comparer les fonctions objectif (littérature)"
    ),
    r"""
**Why several?** Each objective function $L(\theta)$ encodes a different *definition*
of "good fit". The choice depends on the data (liquidity, moneyness range) and on
the end use (vanilla pricing / exotics / hedging / market-making).

#### Catalogue (6 objectives, signed residual $r_i$ — LM minimises $\tfrac{1}{2}\sum_i r_i^2$)

| Objective | Residual $r_i$ | Strength | Risk |
|---|---|---|---|
| **Price MSE** | $P^{\mathrm{mod}}_i - P^{\mathrm{mkt}}_i$ | Standard, JAX-friendly, numerically robust | ATM (large prices) dominate |
| **IV MSE** | $\sigma^{\mathrm{mod}}_i - \sigma^{\mathrm{mkt}}_i$ | Uniform across moneyness; **exact** under LM-JAX via implicit-function-theorem JVP ($1/\mathcal{V}^{BS}$) | One IV inversion per quote per eval (slower than vega-weighted) |
| **Vega-weighted** | $\dfrac{P^{\mathrm{mod}}_i - P^{\mathrm{mkt}}_i}{\mathcal{V}^{BS}_i}$ | Approximates IV-MSE at near-zero cost | Assumes spread $\propto$ vega |
| **Spread-weighted** | $\dfrac{P^{\mathrm{mod}}_i - P^{\mathrm{mkt}}_i}{\mathrm{spread}^{BA}_i}$ | Down-weights illiquid quotes | Requires clean bid-asks |
| **Relative / Log** | $\dfrac{P^{\mathrm{mod}}_i - P^{\mathrm{mkt}}_i}{P^{\mathrm{mkt}}_i}$ or $\log\tfrac{P^{\mathrm{mod}}_i}{P^{\mathrm{mkt}}_i}$ | Scale-invariant across maturities | Unstable for deep OTM |
| **Huber** | $\sqrt{w_i}\,r_i,\;w_i=\min(1,\delta/|r_i|)$ | Robust to outliers (Schoutens 2003) | Requires δ calibration |

#### Rule of thumb (industry recommendation)
- **Clean synthetic** → `price_mse` or `vega_weighted` (gold-standard Heston).
- **Real SPX surface with spreads** → `spread_weighted` or `vega_weighted`.
- **Crypto / low liquidity** → `huber` ($\delta\approx$ 5–10% of the median price).
- **Wide maturity range** → `relative` or `log` to avoid long-dated dominance.
- **Pure pedagogy** → `iv_mse` with a scalar solver (DE/NM) to see the *direct* effect on implied volatility.

#### The calibration "triangle"
$$
\big(\textbf{model},\;\textbf{solver},\;\textbf{objective}\big)
$$
Changing **one** of these three dimensions generally moves the global optimum and modifies parameter sensitivity. The *Loss Landscape* and *Diagnostics* tabs let you visualise this effect by varying the objective without recalibrating the model.

**Sources**: Cont & Tankov (2004) §13.1; Schoutens, Simons & Tistaert (2003);
Guillaume & Schoutens (2014); Pacati, Pompa & Renò (2018); Huber (1964); arxiv 2207.02989.
""".strip(): r"""
**Pourquoi plusieurs objectifs ?** Chaque fonction objectif $L(\theta)$ encode une
*définition* différente d'un « bon fit ». Le choix dépend des données (liquidité,
plage de moneyness) et de l'usage final (pricing vanille / exotiques / hedging / market-making).

#### Catalogue (6 objectifs, résidu signé $r_i$ — LM minimise $\tfrac{1}{2}\sum_i r_i^2$)

| Objectif | Résidu $r_i$ | Point fort | Risque |
|---|---|---|---|
| **Price MSE** | $P^{\mathrm{mod}}_i - P^{\mathrm{mkt}}_i$ | Standard, compatible JAX, numériquement robuste | Les options ATM (prix élevés) dominent |
| **IV MSE** | $\sigma^{\mathrm{mod}}_i - \sigma^{\mathrm{mkt}}_i$ | Uniforme en moneyness ; **exact** sous LM-JAX via JVP implicite ($1/\mathcal{V}^{BS}$) | Une inversion d'IV par cotation et par évaluation (plus lent que vega-weighted) |
| **Vega-weighted** | $\dfrac{P^{\mathrm{mod}}_i - P^{\mathrm{mkt}}_i}{\mathcal{V}^{BS}_i}$ | Approxime IV-MSE à coût quasi nul | Suppose spread $\propto$ vega |
| **Spread-weighted** | $\dfrac{P^{\mathrm{mod}}_i - P^{\mathrm{mkt}}_i}{\mathrm{spread}^{BA}_i}$ | Sous-pondère les cotations peu liquides | Exige des bid-asks propres |
| **Relatif / Log** | $\dfrac{P^{\mathrm{mod}}_i - P^{\mathrm{mkt}}_i}{P^{\mathrm{mkt}}_i}$ ou $\log\tfrac{P^{\mathrm{mod}}_i}{P^{\mathrm{mkt}}_i}$ | Invariant d'échelle entre maturités | Instable en deep OTM |
| **Huber** | $\sqrt{w_i}\,r_i,\;w_i=\min(1,\delta/|r_i|)$ | Robuste aux outliers (Schoutens 2003) | Exige de calibrer δ |

#### Règle pratique (recommandation de marché)
- **Synthétique propre** → `price_mse` ou `vega_weighted` (référence sur Heston).
- **Surface SPX réelle avec spreads** → `spread_weighted` ou `vega_weighted`.
- **Crypto / faible liquidité** → `huber` ($\delta\approx$ 5–10 % du prix médian).
- **Large plage de maturités** → `relative` ou `log` pour éviter la domination des maturités longues.
- **Pédagogie pure** → `iv_mse` avec un solver scalaire (DE/NM) pour voir l'effet *direct* sur l'implied vol.

#### Le « triangle » de la calibration
$$
\big(\textbf{modèle},\;\textbf{solver},\;\textbf{objectif}\big)
$$
Changer **une seule** de ces trois dimensions déplace généralement l'optimum global et modifie la sensibilité des paramètres. Les onglets *Loss Landscape* et *Diagnostics* permettent de visualiser cet effet en variant l'objectif sans recalibrer.

**Sources** : Cont & Tankov (2004) §13.1 ; Schoutens, Simons & Tistaert (2003) ;
Guillaume & Schoutens (2014) ; Pacati, Pompa & Renò (2018) ; Huber (1964) ; arxiv 2207.02989.
""".strip(),
    # ── Sidebar: Constraints panel ─────────────────────────────────────────
    "⛓️ Optimisation constraints": "⛓️ Contraintes d'optimisation",
    "Feller condition  2κθ > α²": "Condition de Feller  2κθ > α²",
    "GARCH stationarity  (persistence < 1)": "Stationnarité GARCH  (persistance < 1)",
    "Off": "Désactivé",
    "Soft penalty": "Pénalité soft",
    "Hard enforce": "Contrainte hard",
    "ℹ️ Off": "ℹ️ Désactivé",
    "⚖️ Soft penalty": "⚖️ Pénalité soft",
    "✅ Hard enforce": "✅ Contrainte hard",
    (
        "How the Feller condition **2κθ > α²** (strictly positive variance) is "
        "treated during calibration:\n\n"
        "- **Off** — no constraint; the optimiser is free to land in the "
        "Feller-violating region (the empirically realistic regime for equity "
        "index surfaces).\n"
        "- **Soft penalty** — violations are penalised in the loss with the weight "
        "below; Feller is *discouraged* but still reachable (legacy default).\n"
        "- **Hard enforce** — α is reparametrised so α ≤ √(2κθ) always holds; "
        "Feller is *guaranteed* at the cost of fit quality."
    ): (
        "Comment la condition de Feller **2κθ > α²** (variance strictement positive) "
        "est traitée durant la calibration :\n\n"
        "- **Désactivé** — aucune contrainte ; l'optimizer est libre d'aller dans "
        "la région violant Feller (régime empiriquement réaliste sur les indices actions).\n"
        "- **Pénalité soft** — les violations sont pénalisées dans la loss avec le "
        "poids ci-dessous ; Feller est *découragée* mais reste atteignable (défaut).\n"
        "- **Contrainte hard** — α est reparamétré pour que α ≤ √(2κθ) soit toujours "
        "vérifié ; Feller est *garantie* au détriment de la qualité du fit."
    ),
    (
        "How the GARCH variance-stationarity condition (**persistence < 1**) is "
        "treated during calibration. The persistence is variant-specific — "
        "β + αγ² (Heston-Nandi), β + α(1+γ²) (NGARCH-Q), β + α (GARCH-Q), "
        "β + α + γ/2 (GJR-Q):\n\n"
        "- **Off** — no constraint; the fit may be non-stationary (finite-maturity "
        "prices stay valid, only the unconditional variance diverges).\n"
        "- **Soft penalty** — violations are penalised in the loss with the weight "
        "below (default).\n"
        "- **Hard enforce** — the leverage γ (or α for symmetric GARCH-Q) is capped "
        "so the condition always holds; stationarity is *guaranteed*."
    ): (
        "Comment la condition de stationnarité de variance GARCH (**persistance < 1**) "
        "est traitée durant la calibration. Sa forme dépend de la variante — "
        "β + αγ² (Heston-Nandi), β + α(1+γ²) (NGARCH-Q), β + α (GARCH-Q), "
        "β + α + γ/2 (GJR-Q) :\n\n"
        "- **Désactivé** — aucune contrainte ; le fit peut être non stationnaire "
        "(les prix à maturité finie restent valides, seule la variance inconditionnelle diverge).\n"
        "- **Pénalité soft** — les violations sont pénalisées dans la loss avec le "
        "poids ci-dessous (défaut).\n"
        "- **Contrainte hard** — le levier γ (ou α pour GARCH-Q symétrique) est borné "
        "pour que la condition soit toujours satisfaite ; stationnarité *garantie*."
    ),
    "Feller penalty weight": "Poids pénalité Feller",
    (
        "Strength of the soft Feller penalty added to the loss. "
        "0 ≈ Off; higher values push the fit harder toward the "
        "Feller-satisfying region (default 1000)."
    ): (
        "Intensité de la pénalité soft Feller ajoutée à la loss. "
        "0 ≈ Désactivé ; des valeurs plus élevées poussent le fit vers la "
        "zone satisfaisant Feller (défaut : 1000)."
    ),
    (
        "ℹ️  Feller free — calibrated κ, θ, α may violate 2κθ > α² "
        "(variance can touch zero)."
    ): (
        "ℹ️  Feller libre — les paramètres κ, θ, α calibrés peuvent violer 2κθ > α² "
        "(la variance peut toucher zéro)."
    ),
    "✅  Feller guaranteed — α is capped at √(2κθ) by reparametrisation.": (
        "✅  Feller garantie — α est plafonné à √(2κθ) par reparamétrisation."
    ),
    "⚖️  Feller penalised — violations are discouraged, not forbidden.": (
        "⚖️  Feller pénalisée — les violations sont découragées, pas interdites."
    ),
    "Stationarity penalty weight": "Poids pénalité stationnarité",
    (
        "Strength of the soft stationarity penalty added to the "
        "loss. 0 ≈ Off; higher values push the fit toward "
        "β + αγ² < 1 (default 1000)."
    ): (
        "Intensité de la pénalité soft de stationnarité ajoutée à la "
        "loss. 0 ≈ Désactivé ; des valeurs plus élevées poussent le fit vers "
        "β + αγ² < 1 (défaut : 1000)."
    ),
    (
        "ℹ️  Stationarity free — calibrated β + αγ² may exceed 1 "
        "(unconditional variance diverges)."
    ): (
        "ℹ️  Stationnarité libre — le β + αγ² calibré peut dépasser 1 "
        "(la variance inconditionnelle diverge)."
    ),
    (
        "✅  Stationarity guaranteed — γ is capped so β + αγ² < 1 by reparametrisation."
    ): (
        "✅  Stationnarité garantie — γ est plafonné afin que β + αγ² < 1 par "
        "reparamétrisation."
    ),
    "⚖️  Stationarity penalised — violations are discouraged, not forbidden.": (
        "⚖️  Stationnarité pénalisée — les violations sont découragées, pas interdites."
    ),
    "📖 About the Feller condition": "📖 À propos de la condition de Feller",
    r"""
The variance of Heston / Bates follows a CIR process

$$
\mathrm{d}v_t = \kappa(\sigma^2 - v_t)\,\mathrm{d}t + \alpha\sqrt{v_t}\,\mathrm{d}W_t .
$$

The **Feller condition** $2\kappa\sigma^2 > \alpha^2$ guarantees that $v_t$ stays
*strictly positive* and never touches zero. When it is violated the variance
can hit zero (and reflect), which is harder to simulate but perfectly valid as
a pricing model.

**Why expose three modes?** Empirically, equity-index option surfaces almost
always calibrate a Heston model that *violates* Feller — forcing the condition
typically **degrades the fit**. The trade-off is real and worth seeing:

| Mode | Guarantee | Effect on fit |
|---|---|---|
| **Off** | none | best fit, may touch zero variance |
| **Soft** | discouraged | small fit cost, lands near the boundary |
| **Hard** | $\alpha \le \sqrt{2\kappa\sigma^2}$ always | larger fit cost, always positive |

The *Loss Landscape* tab draws the boundary $2\kappa\sigma^2 = \alpha^2$ so you can
watch where each mode places the calibrated point relative to it.

**Sources**: Feller (1951); Andersen (2008) §2; Gatheral (2006) ch. 2.
""".strip(): r"""
La variance des modèles Heston / Bates suit un processus CIR :

$$
\mathrm{d}v_t = \kappa(\sigma^2 - v_t)\,\mathrm{d}t + \alpha\sqrt{v_t}\,\mathrm{d}W_t .
$$

La **condition de Feller** $2\kappa\sigma^2 > \alpha^2$ garantit que $v_t$ reste
*strictement positive* et n'atteint jamais zéro. Lorsqu'elle est violée, la variance
peut toucher zéro (puis rebondir), ce qui complique la simulation mais reste tout à
fait valide comme modèle de pricing.

**Pourquoi proposer trois modes ?** Empiriquement, les surfaces d'options sur indices
actions calibrent presque toujours un Heston qui *viole* Feller — imposer la condition
**dégrade généralement le fit**. Ce compromis mérite d'être observé :

| Mode | Garantie | Effet sur le fit |
|---|---|---|
| **Désactivé** | aucune | meilleur fit, peut toucher zéro |
| **Soft** | découragée | faible coût de fit, proche de la frontière |
| **Hard** | $\alpha \le \sqrt{2\kappa\sigma^2}$ toujours | coût de fit plus élevé, variance toujours positive |

L'onglet *Loss Landscape* trace la frontière $2\kappa\sigma^2 = \alpha^2$ pour visualiser
où chaque mode place le point calibré par rapport à elle.

**Sources** : Feller (1951) ; Andersen (2008) §2 ; Gatheral (2006) ch. 2.
""".strip(),
    # ── Sidebar: Search space ──────────────────────────────────────────────
    "🔍 Search space": "🔍 Espace de recherche",
    "Parameter search universe": "Univers de recherche des paramètres",
    "Default": "Par défaut",
    "Tight around truth": "Resserré autour de la vérité",
    "Custom": "Personnalisé",
    (
        "The **search universe** is the ``[min, max]`` box the optimiser explores "
        "for each parameter — a sub-interval of the model's admissible region.\n\n"
        "- **Default** — full admissible box (the standard search).\n"
        "- **Tight around truth** — brackets each true value (synthetic only); "
        "shows how a well-located universe isolates *local* identifiability from the "
        "*global* search.\n"
        "- **Custom** — tighten each parameter's range by hand.\n\n"
        "Tightening the box can speed up and stabilise the fit, but a box that "
        "*excludes* the truth makes recovery impossible — a useful thing to witness."
    ): (
        "L'**univers de recherche** est la boîte ``[min, max]`` explorée par l'optimizer "
        "pour chaque paramètre — un sous-intervalle de la région admissible du modèle.\n\n"
        "- **Par défaut** — boîte admissible complète (recherche standard).\n"
        "- **Resserré autour de la vérité** — encadre chaque vraie valeur (synthétique uniquement) ; "
        "montre comment un univers bien centré isole l'identifiabilité *locale* de la recherche *globale*.\n"
        "- **Personnalisé** — resserrez manuellement la plage de chaque paramètre.\n\n"
        "Resserrer la boîte accélère et stabilise souvent le fit, mais une boîte qui "
        "*exclut* la vérité rend le recouvrement impossible — un phénomène instructif à observer."
    ),
    "ℹ️  Real data — no ground truth, so 'Tight around truth' is unavailable.": (
        "ℹ️  Données réelles — pas de vérité terrain, le mode « Resserré autour de la vérité » est indisponible."
    ),
    "Each model searches its full admissible parameter box (default).": (
        "Chaque modèle explore l'ensemble de sa boîte admissible (par défaut)."
    ),
    "Window around truth (±%)": "Fenêtre autour de la vérité (±%)",
    "Half-width of the box around each true value, as a percentage of |true value|.": (
        "Demi-largeur de la boîte autour de chaque vraie valeur, en pourcentage de |vraie valeur|."
    ),
    (
        "Brackets each parameter's true value — the optimiser starts already "
        "near the answer, isolating local identifiability."
    ): (
        "Encadre chaque vraie valeur — l'optimizer démarre déjà proche de la "
        "solution, isolant l'identifiabilité locale."
    ),
    "Tighten each parameter's [min, max] to a sub-interval of its admissible box.": (
        "Resserrez le [min, max] de chaque paramètre dans un sous-intervalle de sa boîte admissible."
    ),
    # ── Equations panel & model_equations.py ───────────────────────────────
    "📐 Equations for the current selection": "📐 Équations de la sélection actuelle",
    (
        "Live reference for whatever you've picked in the sidebar. "
        "Equations update as you change the generator, candidates, "
        "solvers, or objectives. Full pedagogy lives in the 📚 Theory "
        "tab."
    ): (
        "Référence dynamique correspondant à vos choix dans la barre latérale. "
        "Les équations se mettent à jour selon le générateur, les candidats, "
        "les solvers ou les objectifs. La pédagogie complète figure dans l'onglet 📚 Théorie."
    ),
    "🎲 Generator": "🎲 Générateur",
    "Pick a generator in the sidebar to see the true data-generating dynamics.": (
        "Sélectionnez un générateur dans la barre latérale pour afficher la dynamique réelle."
    ),
    (
        r"GBM baseline. A constant volatility $\sigma$ gives a flat "
        r"smile. Calibrating against an iv_gbm-generated surface is "
        r"just a closed-form Black-Scholes IV inversion per quote, "
        r"with no iterative loss."
    ): (
        r"Référence GBM. Une volatilité constante $\sigma$ produit un smile "
        r"plat. Calibrer sur une surface générée par iv_gbm revient à une "
        r"simple inversion fermée d'IV Black-Scholes par cotation, sans loss itérative."
    ),
    "Pick at least one candidate model in the sidebar to populate this tab.": (
        "Sélectionnez au moins un modèle candidat dans la barre latérale pour alimenter cet onglet."
    ),
    "Pick at least one solver in the sidebar to see its update rule and intuition.": (
        "Sélectionnez au moins un solver dans la barre latérale pour voir sa règle de mise à jour et son intuition."
    ),
    (
        "Returns mode (GARCH MLE) uses a scalar negative-log-likelihood. "
        "L-BFGS-B is the default. NM is a derivative-free sanity check."
    ): (
        "Le mode rendements (GARCH MLE) minimise une log-vraisemblance négative scalaire. "
        "L-BFGS-B est le choix par défaut ; NM sert de vérification sans dérivées."
    ),
    "**Update rule**": "**Règle de mise à jour**",
    (
        "No closed-form update rule. The simplex moves "
        "geometrically (see 📚 Theory for the four-move "
        "sequence)."
    ): (
        "Pas de règle de mise à jour analytique. Le simplexe évolue "
        "géométriquement (voir 📚 Théorie pour la séquence en quatre mouvements)."
    ),
    "Full mechanics and references live in the 📚 Theory tab.": (
        "La mécanique détaillée et les références se trouvent dans l'onglet 📚 Théorie."
    ),
    (
        "Selected candidates use a closed-form IV inversion "
        "(`iv_gbm`). There is no iterative loss to choose."
    ): (
        "Les modèles sélectionnés utilisent une inversion d'IV fermée "
        "(`iv_gbm`). Il n'y a pas de loss itérative à choisir."
    ),
    (
        "Pick at least one objective in the sidebar to see its residual "
        "and scalar-loss formulas."
    ): (
        "Sélectionnez au moins un objectif dans la barre latérale pour voir "
        "les formules de résidus et de loss scalaire."
    ),
    "**Generic surface objective (template)**": "**Objectif de surface générique (modèle)**",
    (
        r"Each candidate exposes the residual $r_i$ defined by the "
        r"chosen objective. The scalar loss is the RMSE of $r$. "
        r"Huber uses its own aggregate."
    ): (
        r"Chaque candidat expose le résidu $r_i$ défini par l'objectif "
        r"choisi. La loss scalaire correspond au RMSE de $r$. "
        r"Huber utilise sa propre agrégation."
    ),
    "**Per-quote residual**": "**Résidu par cotation**",
    "**Scalar loss**": "**Loss scalaire**",
    (
        "**GARCH scale convention** — sliders show **ω at the per-period "
        "(daily) scale**; α, β, γ are dimensionless. Under Duan's LRNVR "
        "the one-step-ahead conditional variance is invariant under "
        "ℙ → ℚ, so the ω/α/β sliders for `garch ↔ garch_q`, "
        "`ngarch ↔ ngarch_q`, `gjr_garch ↔ gjr_q` share the same range. "
        "Only γ is measure-specific (γ\\* = γ + λ). Heston-Nandi is a "
        "separate case — its γ is 𝒪(100) and its α is 𝒪(10⁻⁶)."
    ): (
        "**Convention d'échelle GARCH** — les curseurs affichent **ω à l'échelle "
        "par période (journalière)** ; α, β, γ sont sans dimension. Sous la LRNVR "
        "de Duan, la variance conditionnelle à un pas est invariante sous "
        "ℙ → ℚ : les curseurs ω/α/β pour `garch ↔ garch_q`, "
        "`ngarch ↔ ngarch_q`, `gjr_garch ↔ gjr_q` partagent la même plage. "
        "Seul γ dépend de la mesure (γ\\* = γ + λ). Heston-Nandi fait "
        "exception — son γ est d'ordre 𝒪(100) et son α d'ordre 𝒪(10⁻⁶)."
    ),
    "Physical measure - uses expected return as drift": (
        "Mesure physique — utilise le rendement espéré comme drift"
    ),
    "Risk-neutral measure - drift is the risk-free rate; calibrated to option prices": (
        "Mesure risque-neutre — le drift est le taux sans risque ; calibrée sur les prix d'options"
    ),
    "**Underlying dynamics**": "**Dynamique du sous-jacent**",
    "**Surface calibration objective**": "**Objectif de calibration de surface**",
    (
        r"- $\mathrm{IV}^{\text{model}}_{ij}(\theta)$ is obtained by "
        r"inverting Black-Scholes on the model price "
        r"$C^{\text{model}}_{ij}(\theta)$ (Fourier / FFT pricer)."
    ): (
        r"- $\mathrm{IV}^{\text{model}}_{ij}(\theta)$ s'obtient en inversant "
        r"Black-Scholes sur le prix modèle "
        r"$C^{\text{model}}_{ij}(\theta)$ (pricer Fourier / FFT)."
    ),
    (
        r"- $w_{ij} = 1$ for equal-weight calibration, "
        r"or $w_{ij} = \mathrm{vega}_{ij}$ for vega-weighted. "
        r"Vega weighting puts ATM and wing errors on the same scale."
    ): (
        r"- $w_{ij} = 1$ pour une calibration équipondérée, "
        r"ou $w_{ij} = \mathrm{vega}_{ij}$ en vega-weighted. "
        r"La pondération par le vega place les erreurs ATM et d'ailes sur la même échelle."
    ),
    "**Soft penalty: Feller condition**": "**Pénalité soft : condition de Feller**",
    (
        r"Kicks in only when $2\kappa\sigma^2 < \alpha^2$. Keeps the "
        r"variance process strictly positive so paths never touch zero."
    ): (
        r"Ne s'active que lorsque $2\kappa\sigma^2 < \alpha^2$. Maintient le "
        r"processus de variance strictement positif afin que les trajectoires ne touchent jamais zéro."
    ),
    "**Tikhonov regularisation**": "**Régularisation de Tikhonov**",
    (
        r"Pins the diffusion volatility $\sigma$ near the ATM IV. "
        r"Without it, the calibrator can trade jumps for diffusion "
        r"and the parameters stop being identifiable."
    ): (
        r"Ancre la volatilité de diffusion $\sigma$ près de l'IV ATM. "
        r"Sans elle, le calibrateur peut compenser les sauts par la diffusion "
        r"et les paramètres perdent leur identifiabilité."
    ),
    "**Soft penalty: stationarity**": "**Pénalité soft : stationnarité**",
    (
        r"Kicks in when the persistence $\rho(\theta)$ gets close to "
        r"or crosses 1. HARD mode reparametrises $\rho < 1$ through "
        r"an interior transform. SOFT adds the quadratic penalty "
        r"above."
    ): (
        r"S'active lorsque la persistance $\rho(\theta)$ approche ou dépasse 1. "
        r"Le mode HARD reparamètre $\rho < 1$ via une transformation intérieure. "
        r"Le mode SOFT ajoute la pénalité quadratique ci-dessus."
    ),
    "**Risk-neutral parameterisation: Duan LRNVR forward map**": (
        "**Paramétrisation risque-neutre : projection LRNVR de Duan**"
    ),
    (
        r"Here the leverage $\gamma$ already lives under $\mathbb{Q}$ "
        r"because the surface fit is itself a $\mathbb{Q}$-measure "
        r"calibration. The relation $\gamma^* = \gamma + \lambda$ is "
        r"how it links back to a physical-measure ($\mathbb{P}$) "
        r"leverage. The app's diagnostics assume $\lambda = 0$ in "
        r"that forward map. "
        r"**$\omega$, $\alpha$, $\beta$ are LRNVR-invariant**: the "
        r"one-step-ahead conditional variance does not change "
        r"$\mathbb{P} \to \mathbb{Q}$, so the sliders for the P and "
        r"Q variants of the same recursion share the same range "
        r"(Heston-Nandi excepted — its $\gamma$ is $\mathcal{O}(100)$ "
        r"and absorbs scale differently)."
    ): (
        r"Ici le levier $\gamma$ vit déjà sous $\mathbb{Q}$ car le fit de "
        r"surface est une calibration sous mesure $\mathbb{Q}$. La relation "
        r"$\gamma^* = \gamma + \lambda$ fait le lien avec un levier sous mesure "
        r"physique ($\mathbb{P}$). Les diagnostics de l'app supposent $\lambda = 0$ "
        r"dans cette projection. **$\omega$, $\alpha$, $\beta$ sont invariants "
        r"sous LRNVR** : la variance conditionnelle à un pas ne change pas sous "
        r"$\mathbb{P} \to \mathbb{Q}$, donc les curseurs des variantes P et Q "
        r"partagent la même plage (sauf Heston-Nandi — son $\gamma$ est "
        r"$\mathcal{O}(100)$ et absorbe l'échelle différemment)."
    ),
    "**GARCH MLE objective (negative log-likelihood)**": (
        "**Objectif GARCH MLE (log-vraisemblance négative)**"
    ),
    (
        r"The recursion in $\sigma^2_t$ means the calibrator unrolls the "
        r"whole filter at every function evaluation. JAX returns exact "
        r"gradients via automatic differentiation."
    ): (
        r"La récurrence sur $\sigma^2_t$ implique que le calibrateur déroule tout "
        r"le filtre à chaque évaluation. JAX fournit les gradients exacts par "
        r"différentiation automatique."
    ),
    "**From P to Q: Duan LRNVR forward map**": (
        "**De P vers Q : projection LRNVR de Duan**"
    ),
    (
        r"This fit lives under the **physical measure $\mathbb{P}$** "
        r"(real returns). Pricing options means mapping it to the "
        r"**risk-neutral measure $\mathbb{Q}$** through the Duan (1995) "
        r"Local Risk-Neutral Valuation Relationship. The drift becomes "
        r"the risk-free rate. The leverage shifts to "
        r"$\gamma^* = \gamma + \lambda$, where $\lambda$ is the unit "
        r"market price of risk. **$\omega$, $\alpha$, $\beta$ are "
        r"LRNVR-invariant** — the one-step-ahead conditional variance is "
        r"the same under $\mathbb{P}$ and $\mathbb{Q}$, so the sliders "
        r"and calibration bounds for $\omega/\alpha/\beta$ match between "
        r"`garch` $\leftrightarrow$ `garch_q`, `ngarch` $\leftrightarrow$ "
        r"`ngarch_q`, `gjr_garch` $\leftrightarrow$ `gjr_q`. The "
        r"Diagnostics IV surface assumes $\lambda = 0$, so "
        r"$\gamma^* = \gamma$. That is a forward map, not a fit to "
        r"option quotes. To calibrate a risk-neutral GARCH directly "
        r"against a surface, use the Surface family: the Heston-Nandi "
        r"affine model, or the MC-priced NGARCH-Q / GARCH-Q / GJR-Q."
    ): (
        r"Ce fit est estimé sous la **mesure physique $\mathbb{P}$** "
        r"(rendements réels). Pour pricer des options, on le projette sous la "
        r"**mesure risque-neutre $\mathbb{Q}$** via la relation LRNVR de Duan (1995). "
        r"Le drift devient le taux sans risque et le levier se décale en "
        r"$\gamma^* = \gamma + \lambda$, où $\lambda$ est le prix unitaire du risque. "
        r"**$\omega$, $\alpha$, $\beta$ sont invariants sous LRNVR** — la variance "
        r"conditionnelle à un pas est identique sous $\mathbb{P}$ et $\mathbb{Q}$, "
        r"les curseurs et bornes coïncident donc entre "
        r"`garch` $\leftrightarrow$ `garch_q`, `ngarch` $\leftrightarrow$ "
        r"`ngarch_q`, `gjr_garch` $\leftrightarrow$ `gjr_q`. La surface IV "
        r"des Diagnostics suppose $\lambda = 0$, donc $\gamma^* = \gamma$ : c'est "
        r"une projection directe, pas un fit sur cotations. Pour calibrer un GARCH "
        r"risque-neutre directement sur une surface, utilisez la famille Surface : "
        r"Heston-Nandi affine ou NGARCH-Q / GARCH-Q / GJR-Q en Monte-Carlo."
    ),
    # ── Live progress ──────────────────────────────────────────────────────
    "⏹  Stop calibration": "⏹  Arrêter la calibration",
    (
        "Signals every running solver to exit at its next iteration. "
        "Cancellation is cooperative — DE / NM may take up to one "
        "poll interval (~50 ms) to actually stop."
    ): (
        "Demande à chaque solver actif de s'arrêter à la prochaine itération. "
        "L'arrêt est coopératif — DE / NM peuvent prendre jusqu'à un intervalle "
        "de rafraîchissement (~50 ms) pour s'interrompre."
    ),
    "Solver": "Solver",
    "solver": "solver",
    "waiting for first iteration…": "en attente de la première itération…",
    "current loss": "loss actuelle",
    "best loss": "meilleure loss",
    "monotone minimum": "minimum monotone",
    "latest params": "derniers paramètres",
    "natural scale": "échelle naturelle",
    "loss  (log₁₀, best-so-far)": "loss  (log₁₀, meilleur point)",
    # ── Custom model editor & tab ──────────────────────────────────────────
    "### Define Your Own Model": "### Définir votre propre modèle",
    (
        "Write a Python class inheriting from `Model`. Provide either the SDE "
        "coefficients `drift()` / `diffusion()` (Monte-Carlo route) or a "
        "`characteristic_function()` (FFT route). Validate, register, then "
        "calibrate it to the current surface below."
    ): (
        "Écrivez une classe Python héritant de `Model`. Fournissez soit les "
        "coefficients EDS `drift()` / `diffusion()` (voie Monte-Carlo), soit une "
        "`characteristic_function()` (voie FFT). Validez, enregistrez, puis "
        "calibrez-la sur la surface courante."
    ),
    "Remove": "Supprimer",
    "**Step 1:** Write your model code": "**Étape 1 :** Écrivez le code de votre modèle",
    "Start from template": "Partir d'un modèle exemple",
    "Select a template — code loads automatically.": (
        "Sélectionnez un modèle exemple — le code se charge automatiquement."
    ),
    "GBM (Black–Scholes)": "GBM (Black–Scholes)",
    "GBM + FFT (characteristic function)": "GBM + FFT (fonction caractéristique)",
    "CEV (local volatility)": "CEV (volatilité locale)",
    "Merton jump-diffusion (MC + FFT)": "Merton jump-diffusion (MC + FFT)",
    "Heston-like stochastic vol (MC + FFT)": "Volatilité stochastique type Heston (MC + FFT)",
    "Kou double-exponential jumps (MC + FFT)": "Sauts double-exponentiels de Kou (MC + FFT)",
    "Variance-Gamma pure jumps (MC + FFT)": "Variance-Gamma à sauts purs (MC + FFT)",
    "SABR-like lognormal vol (MC)": "Volatilité log-normale type SABR (MC)",
    (
        "Edits sync automatically when you click away or the **Apply** button; "
        "then Validate."
    ): (
        "Les modifications se synchronisent automatiquement en cliquant hors de "
        "l'éditeur ou sur **Apply** ; cliquez ensuite sur Valider."
    ),
    "**Step 2:** Validate your model": "**Étape 2 :** Validez votre modèle",
    "Validate Model": "Valider le modèle",
    "Running validation suite…": "Exécution de la suite de validation…",
    "All validation tests passed!": "Tous les tests de validation ont réussi !",
    "Some tests failed. Fix the issues above and re-validate.": (
        "Certains tests ont échoué. Corrigez les problèmes ci-dessus puis revalidez."
    ),
    "**Step 3:** Register your model": "**Étape 3 :** Enregistrez votre modèle",
    "Register Model": "Enregistrer le modèle",
    "Code changed since validation — re-validate before registering.": (
        "Le code a changé depuis la validation — revalidez avant d'enregistrer."
    ),
    "Validate your model first. All tests must pass before registration.": (
        "Validez d'abord votre modèle. Tous les tests doivent réussir avant l'enregistrement."
    ),
    (
        "Tip: pick a built-in model (e.g. Heston) as the Generator and your "
        "custom model as a Candidate to fit it to a known surface — or set "
        "your model as the Generator to calibrate other models against it."
    ): (
        "Astuce : choisissez un modèle intégré (ex. Heston) comme Générateur et "
        "votre modèle custom comme Candidat pour le calibrer sur une surface connue "
        "— ou utilisez votre modèle comme Générateur pour y confronter d'autres modèles."
    ),
    # ── Tab 1: Setup & Data ────────────────────────────────────────────────
    (
        "Adjust the sidebar configuration (model, parameters, or "
        "synthetic surface bounds) and the data will load on the "
        "next interaction."
    ): (
        "Ajustez la configuration dans la barre latérale (modèle, paramètres ou "
        "bornes de la surface synthétique) et les données se chargeront à la "
        "prochaine interaction."
    ),
    "Show on chart": "Afficher sur le graphique",
    "Inspect model": "Inspecter le modèle",
    "Inspect objective": "Inspecter l'objectif",
    "Quotes": "Cotations",
    "after filtering": "après filtrage",
    "underlying": "sous-jacent",
    "annual, cont. comp.": "annuel, comp. continu",
    "IV surface (3D)": "Surface d'IV (3D)",
    "🎨 Surface visual settings": "🎨 Réglages visuels de la surface",
    "Market point size": "Taille des points marché",
    "Market point opacity": "Opacité des points marché",
    "Surface opacity": "Opacité de la surface",
    "Market point colour": "Couleur des points marché",
    "Fill market points": "Remplir les points marché",
    (
        "Several model surfaces overlaid — the 2D smile slices below "
        "stay readable with more fits than the 3D view."
    ): (
        "Plusieurs surfaces modèles superposées — les coupes de smiles 2D "
        "ci-dessous restent plus lisibles que la vue 3D."
    ),
    "Show fits on smiles": "Afficher les fits sur les smiles",
    "No fit selected — re-enable at least one above to overlay.": (
        "Aucun fit sélectionné — réactivez-en au moins un ci-dessus pour superposer."
    ),
    "True parameters used": "Vrais paramètres utilisés",
    "Surface fit progression + parameter roles": (
        "Progression du fit de surface + rôle des paramètres"
    ),
    "Run a calibration to overlay the model surface here.": (
        "Lancez une calibration pour superposer la surface du modèle ici."
    ),
    "Periods": "Périodes",
    "log-return observations": "observations de log-returns",
    "σ annualised": "σ annualisée",
    "sample": "échantillon",
    "Ann. factor": "Facteur d'ann.",
    "obs / year": "obs / an",
    "Mean return / yr": "Rendement moy. / an",
    "annualised": "annualisé",
    "Synthetic returns": "Rendements synthétiques",
    (
        "No iteration history to animate yet — run a calibration with a "
        "solver that logs callbacks, then pick it here."
    ): (
        "Aucun historique d'itérations à animer — lancez une calibration avec "
        "un solver enregistrant des callbacks, puis sélectionnez-le ici."
    ),
    "Animate models": "Animer les modèles",
    "No model selected — pick at least one above to animate.": (
        "Aucun modèle sélectionné — choisissez-en au moins un ci-dessus pour animer."
    ),
    (
        "Every model's surfaces are overlaid on the same 3D scene, but each "
        "model gets its own column of parameter panels on the right: their "
        "parameter spaces are not comparable, so same-named parameters are "
        "never merged onto one axis. Drag to rotate."
    ): (
        "Toutes les surfaces sont superposées sur la même scène 3D, mais chaque "
        "modèle dispose de sa propre colonne de paramètres à droite : leurs espaces "
        "de paramètres n'étant pas comparables, ils ne sont jamais fusionnés sur "
        "un même axe. Glissez pour faire pivoter."
    ),
    "🎨 Animation visual settings": "🎨 Réglages visuels de l'animation",
    "Animation frames": "Images d'animation",
    (
        "Re-prices the intermediate surfaces — unlike the other "
        "settings here, this one is not purely cosmetic."
    ): (
        "Recalcule le pricing des surfaces intermédiaires — contrairement aux "
        "autres réglages ici, ce paramètre n'est pas purement visuel."
    ),
    "Ghost trajectory opacity": "Opacité de la trajectoire fantôme",
    "Model surface opacity": "Opacité de la surface modèle",
    "Frame duration (ms)": "Durée par image (ms)",
    "Variations to overlay": "Variantes à superposer",
    "No variation selected — re-enable at least one to animate.": (
        "Aucune variante sélectionnée — réactivez-en au moins une pour animer."
    ),
    "Pricing intermediate surfaces…": "Pricing des surfaces intermédiaires…",
    (
        "No usable frames — the selected solvers logged no callbacks, or every "
        "snapshot raised during pricing."
    ): (
        "Aucune image exploitable — les solvers sélectionnés n'ont pas enregistré "
        "de callbacks ou chaque snapshot a échoué au pricing."
    ),
    # ── Tab 2: Live Calibration ────────────────────────────────────────────
    (
        "Click the **▶ Run calibration** button in the sidebar to start. "
        "Once a solver is running, the fit anatomy — the loss descent and "
        "each parameter's path — will stream into this tab."
    ): (
        "Cliquez sur **▶ Lancer la calibration** dans la barre latérale pour "
        "démarrer. Dès qu'un solver s'exécute, l'anatomie du fit — descente de "
        "la loss et trajectoire de chaque paramètre — s'affiche dans cet onglet."
    ),
    "Select at least one run above to display its convergence.": (
        "Sélectionnez au moins un run ci-dessus pour afficher sa convergence."
    ),
    "Convergence · all models · ▶ replay": "Convergence · tous les modèles · ▶ replay",
    "active fit": "fit actif",
    "RMSE price": "RMSE prix",
    "price units": "unités de prix",
    "Elapsed": "Temps écoulé",
    "wall-clock": "temps réel",
    "Iterations": "Itérations",
    "logged callbacks": "callbacks enregistrés",
    "Fit anatomy · loss + parameter roles · ▶ replay": (
        "Anatomie du fit · loss + rôle des paramètres · ▶ replay"
    ),
    (
        "Top: the objective's descent. Below: each parameter's path to its fitted "
        "value (red dashed = true value on synthetic data). Scrub or ▶ Replay to "
        "watch the loss fall as the parameters settle into place."
    ): (
        "En haut : la descente de l'objectif. En bas : la trajectoire de chaque "
        "paramètre vers sa valeur calibrée (tirets rouges = vraie valeur en synthétique). "
        "Faites glisser le curseur ou cliquez sur ▶ Replay pour suivre la convergence."
    ),
    # ── Tab 3: Loss Landscape & _landscape_panels.py ───────────────────────
    "Loss landscape · 2-D slice": "Loss landscape · coupe 2D",
    (
        "Pick two parameters to vary while every other parameter is held at its "
        "current value. The contour (or 3-D surface) shows the calibration loss "
        "under each selected run's objective. Use the **Overlay runs** picker below "
        "to choose which calibration runs to show — each adds its objective's loss "
        "surface and overlays its solver's trajectory across the basin."
    ): (
        "Choisissez deux paramètres à faire varier pendant que tous les autres "
        "restent figés à leur valeur courante. Les courbes de niveau (ou la surface 3D) "
        "affichent la loss de calibration selon l'objectif de chaque run sélectionné. "
        "Utilisez **Runs superposés** ci-dessous pour choisir les runs à afficher — "
        "chacun ajoute sa surface de loss et superpose la trajectoire de son solver."
    ),
    "Pick at least one candidate model in the sidebar.": (
        "Sélectionnez au moins un modèle candidat dans la barre latérale."
    ),
    "Data unavailable — fix the sidebar config first.": (
        "Données indisponibles — corrigez d'abord la configuration dans la barre latérale."
    ),
    "Model has < 2 parameters — nothing to slice.": (
        "Le modèle a moins de 2 paramètres — impossible de tracer une coupe 2D."
    ),
    "Parameter X": "Paramètre X",
    "Parameter Y": "Paramètre Y",
    "Grid": "Grille",
    (
        "Higher resolution = smoother contour but quadratic compute. "
        "Monte-Carlo models re-price the surface at every cell, so "
        "they default coarser (15 ≈ 5-15 s); FFT / NLL backends run "
        "20 ≈ 1-2 s and 60 ≈ 8-20 s."
    ): (
        "Plus haute résolution = contours plus lisses, mais coût quadratique. "
        "Les modèles Monte-Carlo recalculent le pricing à chaque cellule et "
        "utilisent donc une grille plus grossière par défaut (15 ≈ 5–15 s) ; "
        "les moteurs FFT / NLL tournent en 1–2 s à 20 et 8–20 s à 60."
    ),
    "Overlay runs · loss surface + solver path": (
        "Runs superposés · surface de loss + trajectoire solver"
    ),
    "Linear loss scale — the NLL can be negative.": (
        "Échelle de loss linéaire — la NLL peut être négative."
    ),
    "Log scale": "Échelle log",
    "Show log₁₀(loss). Reveals the basin near the optimum.": (
        "Affiche log₁₀(loss). Révèle la forme du bassin près de l'optimum."
    ),
    "Full spec range": "Plage complète",
    (
        "Off: zoom around the estimated point (±3×|estimate|). "
        "On: use the full parameter bounds from the registry."
    ): (
        "Désactivé : zoom autour du point estimé (±3×|estimé|). "
        "Activé : utilise les bornes complètes du modèle."
    ),
    "3-D view": "Vue 3D",
    "Swap the contour for a Plotly 3-D surface. The basin becomes a literal valley.": (
        "Remplace les courbes de niveau par une surface 3D Plotly : le bassin "
        "devient une véritable vallée."
    ),
    "📖 How to read this chart (read once before exploring)": (
        "📖 Comment lire ce graphique (à lire avant d'explorer)"
    ),
    """
**What is a loss landscape?**

Calibration tunes the model parameters $\\theta$ to reproduce the market.
For every candidate $\\theta$, we measure how badly the model misses its
target — that number is the **loss** $L(\\theta)$. The set of all
$(\\theta, L(\\theta))$ pairs is a high-dimensional landscape; calibration
is the descent from a starting guess down into a valley.

For a model with $p$ parameters, the landscape lives in $\\mathbb{R}^p$ and
you cannot see it. **What this tab shows is a 2-D *slice*** of that
landscape: two parameters vary on the $(x, y)$ axes, every other parameter
is **frozen** at the values listed at the bottom of the chart.

**What "loss" means per family**

- **Surface models (FFT)** — Heston, Bates, Merton, Heston-Nandi and an
  FFT-capable custom model: the surface is re-priced in closed form at
  every cell and the loss is the calibration objective you selected
  (Price MSE, IV MSE, …).
- **Monte-Carlo surface models** — the risk-neutral GARCH-Q trio and
  MC-only custom models: same objective, but each cell prices by MC with a
  **fixed seed** (common random numbers). The surface is smooth and
  deterministic; only its *level* shifts slightly vs the full-path
  objective the solver saw, never the basin shape.
- **Returns models (GARCH / NGARCH / GJR)** — the loss is the **negative
  log-likelihood** of the return series, the very objective the MLE
  calibrator minimises. Axes are in per-period (daily) units — ω is the
  per-period intercept, exactly the scale the solver searched. The NLL can
  be negative, so the log-scale toggle is disabled.

**How to read the colour map**

- **Dark blue / purple** → low loss → model fits the target well.
- **Yellow / red** → high loss → model misses the target.
- The **valley** (lowest dark region) is the slice's local optimum.

**The overlays**

| Marker | Meaning |
|---|---|
| 🟢 *Green star (2-D) / green diamond (3-D)* | Synthetic-mode ground truth — the parameters that **generated** the data. The solver should land here. (Plotly's 3-D `Scatter3d` has no star symbol, so the 3-D view falls back to a diamond.) |
| ⬤ *Dark circle (white ring)* | The solver's **initial guess** $x_0$ — typically a heuristic (ATM IV for Heston, etc.). |
| *Solver-coloured polyline* | The **trajectory** — every step the optimiser made, from $x_0$ to its final answer. Each solver keeps its own colour (LM-JAX teal, DE amber, NM purple, L-BFGS-B blue). |
| 🩷 *Pink open diamonds* | **Multi-start endpoints** (LM-JAX only) — final point of each restart. They tell you whether all restarts agreed. |
| ⚪ *Dotted curve* | The **Feller boundary** $2\\kappa\\sigma^2 = \\alpha^2$ (Heston/Bates only). Crossing it makes variance negative. |
| ⚪ *Dashed curve* | The **stationarity boundary** (GARCH families) — persistence = 1 (e.g. $\\alpha + \\beta = 1$). Beyond it the variance process explodes; the soft barrier in the likelihood starts at persistence ≈ 0.995, so the loss wall is visible just inside the line. |

**Why doesn't the colour cover the whole rectangle?**

The blank / white regions are **not bugs** — they are **infeasible
regions** of parameter space:

1. **Feller violation (Heston/Bates).** If $2\\kappa\\sigma^2 < \\alpha^2$, the
   variance process can hit zero in finite time and the model is rejected.
   The pricer returns `NaN`, the contour stays blank.
2. **Pricing failures.** Some configurations make the characteristic
   function or the FFT inversion diverge (e.g. $\\alpha \\to 0$, extreme
   correlations $|\\rho| \\to 1$). The cell is left as `NaN` and stays
   blank.
3. **Numerical exceptions** (overflow, division by zero in the closed-form
   formulas) are caught and reported as `NaN` so a single bad cell does
   not crash the whole grid.

This is also why **the contour map is sometimes very narrow**: the user
toggle "Full spec range" is OFF by default and we zoom **±3 ×|estimate|**
around the solver's best point — a tight window where the curvature is
visible. Turn the toggle ON to see the full bounded region, including
how much of it is actually infeasible.

**Caveat: 2-D slice ≠ full optimisation problem**

The solver does not walk along this slice. It walks in $\\mathbb{R}^p$,
varying *all* parameters at once. The trajectory you see is **projected**
onto the $(x, y)$ plane. A point that looks like a yellow plateau here
may actually be a deep valley in the full $p$-dimensional space because
the hidden parameters were different at that step. Use this chart to
build intuition, not to second-guess the optimiser.
""".strip(): """
**Qu'est-ce qu'un loss landscape ?**

La calibration ajuste les paramètres du modèle $\\theta$ afin de reproduire le marché.
Pour chaque candidat $\\theta$, on mesure l'écart entre le modèle et sa cible — ce
nombre est la **loss** $L(\\theta)$. L'ensemble des couples $(\\theta, L(\\theta))$
forme un paysage en grande dimension ; la calibration consiste à descendre d'un point
initial vers le fond d'une vallée.

Pour un modèle à $p$ paramètres, le paysage vit dans $\\mathbb{R}^p$ et n'est pas
directement visualisable. **Cet onglet affiche une *coupe* 2D** de ce paysage :
deux paramètres varient sur les axes $(x, y)$, tandis que tous les autres restent
**figés** aux valeurs listées en bas du graphique.

**Ce que représente la « loss » selon la famille**

- **Modèles de surface (FFT)** — Heston, Bates, Merton, Heston-Nandi et modèle custom
  compatible FFT : la surface est repricée en forme fermée sur chaque cellule et la
  loss correspond à l'objectif choisi (Price MSE, IV MSE, …).
- **Modèles de surface Monte-Carlo** — le trio GARCH-Q risque-neutre et les modèles
  custom MC uniquement : même objectif, mais chaque cellule est pricée par MC avec une
  **seed fixe** (common random numbers). La surface reste lisse et déterministe ; seul
  son *niveau* se décale légèrement par rapport à l'objectif plein budget vu par le
  solver, jamais la forme du bassin.
- **Modèles sur rendements (GARCH / NGARCH / GJR)** — la loss est la **log-vraisemblance
  négative (NLL)** de la série de rendements, l'objectif exact minimisé par le MLE.
  Les axes sont en unités par période (journalières) — ω est la constante journalière.
  La NLL pouvant être négative, le mode échelle log est désactivé.

**Comment lire la carte de couleurs**

- **Bleu foncé / violet** → loss faible → le modèle ajuste bien la cible.
- **Jaune / rouge** → loss élevée → le modèle s'écarte de la cible.
- La **vallée** (zone sombre la plus basse) correspond à l'optimum local de la coupe.

**Les superpositions**

| Marqueur | Signification |
|---|---|
| 🟢 *Étoile verte (2D) / losange vert (3D)* | Vérité terrain en mode synthétique — les paramètres ayant **généré** les données. Le solver doit converger ici. (`Scatter3d` n'ayant pas d'étoile dans Plotly, la vue 3D utilise un losange.) |
| ⬤ *Cercle foncé (contour blanc)* | **Point initial** $x_0$ du solver — généralement une heuristique (IV ATM pour Heston, etc.). |
| *Polyligne colorée par solver* | La **trajectoire** — chaque étape suivie par l'optimizer de $x_0$ jusqu'à sa solution finale (LM-JAX sarcelle, DE ambre, NM violet, L-BFGS-B bleu). |
| 🩷 *Losanges roses creux* | **Points d'arrivée multi-start** (LM-JAX uniquement) — solution de chaque restart, indiquant si tous convergent vers le même bassin. |
| ⚪ *Courbe en pointillés* | **Frontière de Feller** $2\\kappa\\sigma^2 = \\alpha^2$ (Heston/Bates uniquement). La franchir autorise la variance à toucher zéro. |
| ⚪ *Courbe en tirets* | **Frontière de stationnarité** (familles GARCH) — persistance = 1 (ex. $\\alpha + \\beta = 1$). Au-delà, la variance explose ; la barrière soft démarre vers 0,995, d'où le mur visible juste avant la ligne. |

**Pourquoi la couleur ne couvre-t-elle pas tout le rectangle ?**

Les zones blanches ne sont **pas des bugs** — ce sont des **zones infaisables**
de l'espace des paramètres :

1. **Violation de Feller (Heston/Bates).** Si $2\\kappa\\sigma^2 < \\alpha^2$, le
   processus de variance peut atteindre zéro en temps fini et le modèle est rejeté.
   Le pricer renvoie `NaN`, le contour reste blanc.
2. **Échecs de pricing.** Certaines configurations font diverger la fonction
   caractéristique ou l'inversion FFT (ex. $\\alpha \\to 0$, corrélations extrêmes
   $|\\rho| \\to 1$). La cellule reste à `NaN`.
3. **Exceptions numériques** (overflow, division par zéro dans les formules fermées)
   sont interceptées en `NaN` pour qu'une seule cellule ne fasse pas échouer la grille.

C'est aussi pourquoi **la carte est parfois très étroite** : l'option « Plage complète »
est désactivée par défaut et la vue zoome à **±3 × |estimé|** autour du meilleur point
du solver afin de révéler la courbure locale. Activez-la pour voir toute la boîte bornée.

**Mise en garde : coupe 2D ≠ problème d'optimisation complet**

Le solver ne se déplace pas le long de cette coupe : il évolue dans $\\mathbb{R}^p$ en
faisant varier *tous* les paramètres simultanément. La trajectoire affichée est **projetée**
sur le plan $(x, y)$. Un point qui semble sur un plateau jaune ici peut être au fond d'une
vallée dans l'espace complet car les paramètres cachés différaient à cette étape. Servez-vous
de ce graphique pour l'intuition, pas pour juger à tort l'optimizer.
""".strip(),
    "Slice diagnostics": "Diagnostics de la coupe",
    "Slice minimum": "Minimum de la coupe",
    "Min ↔ optimum gap": "Écart min ↔ optimum",
    "Condition κ(H)": "Conditionnement κ(H)",
    "well-conditioned": "bien conditionné",
    "moderately elongated": "modérément allongé",
    "highly elongated": "très allongé",
    "ℹ️ How to read this slice": "ℹ️ Comment interpréter cette coupe",
    (
        "Large gaps between the **slice minimum** and the **solver "
        "optimum** mean the basin curves through the *hidden* parameters."
    ): (
        "Un écart important entre le **minimum de la coupe** et l'**optimum du "
        "solver** indique que le bassin se courbe le long des paramètres *cachés*."
    ),
    (
        "Gradient-free solvers (NM, DE) struggle when the condition "
        "number κ(H) ≫ 1 — the basin is a long, narrow valley."
    ): (
        "Les solvers sans dérivées (NM, DE) peinent lorsque le conditionnement "
        "κ(H) ≫ 1 — le bassin forme alors une vallée longue et étroite."
    ),
    (
        "Slice anchored at the **synthetic ground truth** parameters "
        "(no calibration has run yet). Run a calibration to anchor the "
        "slice at the optimiser's optimum instead."
    ): (
        "Coupe ancrée sur les paramètres de **vérité terrain synthétique** "
        "(aucune calibration lancée). Lancez une calibration pour ancrer la "
        "coupe sur l'optimum de l'optimizer."
    ),
    (
        "Slice anchored at the model's **registry defaults** (no run "
        "yet). Run a calibration to anchor the slice at the optimum."
    ): (
        "Coupe ancrée sur les **valeurs par défaut du modèle** (aucun run "
        "lancé). Lancez une calibration pour ancrer la coupe sur l'optimum."
    ),
    # ── Tab 4: Diagnostics ─────────────────────────────────────────────────
    "Run a calibration to populate this view.": (
        "Lancez une calibration pour alimenter cette vue."
    ),
    "Select at least one run above to display its diagnostics.": (
        "Sélectionnez au moins un run ci-dessus pour afficher ses diagnostics."
    ),
    "Reload the data tab once the market data is available.": (
        "Rechargez l'onglet Données dès que les données de marché sont disponibles."
    ),
    (
        "Residual diagnostics unavailable for the selected runs. "
        "Try a different solver or re-run after adjusting the data config."
    ): (
        "Diagnostics des résidus indisponibles pour les runs sélectionnés. "
        "Essayez un autre solver ou relancez après avoir ajusté la config des données."
    ),
    "Residual heatmaps · model − market": "Heatmaps des résidus · modèle − marché",
    "Residual normality · QQ vs N(0, 1)": "Normalité des résidus · QQ-plot vs N(0, 1)",
    "Reload the data tab once the input returns are available.": (
        "Rechargez l'onglet Données dès que les rendements d'entrée sont disponibles."
    ),
    (
        "**GARCH scale convention** — `ω` is stored on the **annualised** "
        "scale (× `annualization_factor`, 252 by default). The per-period "
        "diagnostics below divide `ω` by that factor before running the "
        "variance filter; `σ_t` is then re-annualised by √252 for "
        "display. α, β, γ, θ are dimensionless and unchanged."
    ): (
        "**Convention d'échelle GARCH** — `ω` est stocké à l'échelle **annualisée** "
        "(× `annualization_factor`, 252 par défaut). Les diagnostics par période "
        "ci-dessous divisent `ω` par ce facteur avant d'exécuter le filtre de "
        "variance ; `σ_t` est ensuite ré-annualisée par √252 pour l'affichage. "
        "α, β, γ, θ sont sans dimension et inchangés."
    ),
    (
        "Could not run the variance filter at the calibrated optimum "
        "for any selected run."
    ): (
        "Impossible d'exécuter le filtre de variance à l'optimum calibré "
        "pour les runs sélectionnés."
    ),
    "Conditional volatility (P) · model-implied σ_t over the sample": (
        "Volatilité conditionnelle (P) · σ_t implicite du modèle sur l'échantillon"
    ),
    "Standardised residuals · QQ vs N(0, 1)": (
        "Résidus standardisés · QQ-plot vs N(0, 1)"
    ),
    "ACF of squared residuals · remaining ARCH effect?": (
        "ACF des résidus au carré · effet ARCH résiduel ?"
    ),
    "Model-implied IV surface · risk-neutral (Duan LRNVR)": (
        "Surface d'IV implicite du modèle · risque-neutre (Duan LRNVR)"
    ),
    "Pricing model-implied surfaces by Monte-Carlo…": (
        "Pricing Monte-Carlo des surfaces implicites du modèle…"
    ),
    "Model-implied surface unavailable for the selected runs.": (
        "Surface implicite du modèle indisponible pour les runs sélectionnés."
    ),
    "Standard errors & 95% CI · Gauss-Newton / BHHH": (
        "Erreurs standards & IC à 95 % · Gauss-Newton / BHHH"
    ),
    "No uncertainty quantification available for the selected runs.": (
        "Aucune quantification d'incertitude disponible pour les runs sélectionnés."
    ),
    # Diagnostics table columns
    "Series": "Série",
    "Parameter": "Paramètre",
    "Estimate": "Estimé",
    "Std error": "Erreur std",
    "95 % CI low": "IC 95 % bas",
    "95 % CI high": "IC 95 % haut",
    "True": "Vrai",
    "Rel. error": "Erreur rel.",
    # ── Tab 5: Compare & Restarts + info_criteria_table ────────────────────
    (
        "Pick ≥ 1 candidate model and ≥ 1 solver in the sidebar, then click "
        "**▶ Run calibration** to populate this comparison."
    ): (
        "Sélectionnez ≥ 1 modèle candidat et ≥ 1 solver dans la barre latérale, puis "
        "cliquez sur **▶ Lancer la calibration** pour alimenter cette comparaison."
    ),
    "Cross-model selection · AIC / BIC / LR-test": (
        "Sélection inter-modèles · AIC / BIC / LR-test"
    ),
    (
        "Information criteria are unavailable. Run the calibration first; "
        "this section needs at least one candidate that has produced an "
        "RMSE (surface) or log-likelihood (GARCH)."
    ): (
        "Critères d'information indisponibles. Lancez d'abord une calibration ; "
        "cette section requiert au moins un candidat ayant produit un RMSE "
        "(surface) ou une log-vraisemblance (GARCH)."
    ),
    "🏅 Best AIC": "🏅 Meilleur AIC",
    "🏅 Best BIC": "🏅 Meilleur BIC",
    "🟢 LR p < 0.05": "🟢 LR p < 0.05",
    "🟡 Overfit?": "🟡 Surajustement ?",
    (
        "AIC = 2k − 2·log L, BIC = k·log N − 2·log L. Lower is better. "
        "Surface log-likelihoods use a Gaussian iid approximation on the IV "
        "residuals (σ ≈ RMSE), so AIC/BIC are valid as a *relative* model "
        "ranking but not for absolute statistical inference. The LR-test "
        "p-value compares each model to its nested baseline (Heston ⊂ Bates, "
        "GARCH ⊂ NGARCH, GARCH ⊂ GJR-GARCH)."
    ): (
        "AIC = 2k − 2·log L, BIC = k·log N − 2·log L. Plus bas est meilleur. "
        "Les log-vraisemblances de surface utilisent une approximation gaussienne "
        "i.i.d. sur les résidus d'IV (σ ≈ RMSE) : AIC/BIC fournissent un classement "
        "*relatif* pertinent mais pas une inférence statistique absolue. La p-value "
        "du LR-test compare chaque modèle à son modèle imbriqué de référence "
        "(Heston ⊂ Bates, GARCH ⊂ NGARCH, GARCH ⊂ GJR-GARCH)."
    ),
    # Table columns
    "Model": "Modèle",
    "Best solver": "Meilleur solver",
    "RMSE IV (bps)": "RMSE IV (bps)",
    "AICc": "AICc",
    "LR p-value": "p-value LR",
    "Objective": "Objectif",
    "Status": "Statut",
    "Final loss": "Loss finale",
    "Grad norm": "Norme grad.",
    "Elapsed (s)": "Durée (s)",
    "Error": "Erreur",
    (
        "Solver failure message — empty when the run completed. "
        "Click a cell to see the full text; the complete traceback "
        "is logged to the console where the app was started."
    ): (
        "Message d'erreur du solver — vide lorsque le run a réussi. "
        "Cliquez sur une cellule pour lire le message complet ; la trace "
        "complète est journalisée dans la console."
    ),
    "⊘ skipped": "⊘ ignoré",
    "✗ failed": "✗ échec",
    "⏸ stopped": "⏸ arrêté",
    (
        "ℹ️ For GARCH-family models, **ω is stored on the annualised "
        "scale** (multiplied by `annualization_factor`, 252 by default); "
        "per-period diagnostics divide ω by that factor before running "
        "the variance filter. α, β, γ and θ are dimensionless and "
        "unchanged."
    ): (
        "ℹ️ Pour les modèles de la famille GARCH, **ω est stocké à l'échelle "
        "annualisée** (multiplié par `annualization_factor`, 252 par défaut) ; "
        "les diagnostics par période divisent ω par ce facteur avant d'exécuter "
        "le filtre de variance. α, β, γ et θ sont sans dimension et inchangés."
    ),
    "Nothing to plot — select at least one run above.": (
        "Rien à tracer — sélectionnez au moins un run ci-dessus."
    ),
    "Pareto frontier · speed × accuracy": "Frontière de Pareto · vitesse × précision",
    "Each run has a distinct colour · shape = solver.": (
        "Chaque run a sa propre couleur · forme = solver."
    ),
    "Loss overlay · every (model, solver)": "Superposition des loss · chaque (modèle, solver)",
    (
        "Bars show |estimated − true| / |true| per parameter (log scale). "
        "Recovery is scoped to the generator model — only it has a ground "
        "truth; other candidates compare their fit quality via RMSE / Pareto "
        "above instead."
    ): (
        "Les barres affichent |estimé − vrai| / |vrai| par paramètre (échelle log). "
        "Le recouvrement est limité au modèle générateur — le seul disposant d'une "
        "vérité terrain ; les autres candidats se comparent via RMSE / Pareto ci-dessus."
    ),
    "Identified aggregates · persistence & long-run vol": (
        "Agrégats identifiés · persistance & vol long terme"
    ),
    "Run": "Run",
    "🎯 True (generator)": "🎯 Vrai (générateur)",
    "Persistence": "Persistance",
    "σ_LT ann (%)": "σ_LT ann (%)",
    (
        "An option surface only weakly identifies ω, γ and h₀ "
        "individually (Christoffersen-Jacobs 2004) — many (ω, γ, h₀) "
        "triples price almost the same smile, so judge the bars above "
        "with caution. What the surface **does** pin down are the "
        "variance **persistence** and the annualised **long-run "
        "volatility** σ_LT; read recovery off these aggregates."
    ): (
        "Une surface d'options n'identifie que faiblement ω, γ et h₀ "
        "individuellement (Christoffersen-Jacobs 2004) — de nombreux triplets "
        "(ω, γ, h₀) pricent quasiment le même smile, il faut donc lire les barres "
        "ci-dessus avec prudence. Ce que la surface **fixe** bien, ce sont la "
        "**persistance** de variance et la **volatilité long terme** annualisée σ_LT ; "
        "évaluez le recouvrement sur ces agrégats."
    ),
    (
        "Parameter recovery requires synthetic data with the generator "
        "among the calibrated candidates."
    ): (
        "Le recouvrement des paramètres nécessite des données synthétiques "
        "avec le modèle générateur parmi les candidats calibrés."
    ),
    "🔁 LM-JAX multi-start landscape (per model)": (
        "🔁 Multi-start LM-JAX (par modèle)"
    ),
    (
        "Expand to inspect basins of attraction across LM-JAX restarts. "
        "Available only for surface models (Heston / Merton / Bates) where "
        "the calibrator loops over `n_restarts` independent starts."
    ): (
        "Dépliez pour inspecter les bassins d'attraction entre restarts LM-JAX. "
        "Disponible uniquement pour les modèles de surface (Heston / Merton / Bates) "
        "où le calibrateur exécute `n_restarts` départs indépendants."
    ),
    (
        "No multi-start history captured for any candidate. Enable LM-JAX "
        "as a solver and set **n_restarts > 1** in the sidebar advanced "
        "settings before re-running."
    ): (
        "Aucun historique multi-start enregistré. Activez LM-JAX comme solver "
        "et réglez **n_restarts > 1** dans les paramètres avancés de la barre "
        "latérale avant de relancer."
    ),
    # ── Tab 7: Theory & config/solver_theory.py ────────────────────────────
    "Theory": "Théorie",
    (
        "Understand **what each solver actually does** and **when to "
        "pick it**. The page is layered: every block opens at "
        "undergraduate level; each *Want more detail?* expander pushes "
        "to M2-quant depth (update rules, convergence, references)."
    ): (
        "Comprenez **ce que fait réellement chaque solver** et **quand le choisir**. "
        "La page est à deux niveaux : chaque bloc s'ouvre sur une lecture accessible, "
        "et chaque encart *Plus de détails ?* approfondit au niveau M2 quant "
        "(règles de mise à jour, convergence, références)."
    ),
    "What is a solver, really?": "Qu'est-ce qu'un solver, concrètement ?",
    (
        "**Calibration is optimisation.** You hand the calibrator a vector "
        "of parameters $\\theta$ (e.g. for Heston: $v_0, \\kappa, \\sigma^2, "
        "\\alpha, \\rho$) and a **loss function** $L(\\theta)$ that measures "
        "how far the model's prices or returns are from the market. "
        "A *solver* is an algorithm that searches the parameter space for the "
        "$\\theta^\\star$ that minimises $L$.\n\n"
        "Think of $L$ as the elevation of a hilly landscape and $\\theta$ as "
        "the coordinates of a hiker — the solver is the hiker's strategy for "
        "reaching the lowest valley. **The right strategy depends on the "
        "shape of the terrain.** A smooth bowl rewards a careful Newton-like "
        "approach; a wrinkled landscape full of false valleys requires a "
        "scout that explores widely before zooming in. This page explains "
        "the four solvers shipped in this app and when each one shines."
    ): (
        "**Calibrer, c'est optimiser.** On confie au calibrateur un vecteur de "
        "paramètres $\\theta$ (ex. pour Heston : $v_0, \\kappa, \\sigma^2, "
        "\\alpha, \\rho$) et une **fonction de loss** $L(\\theta)$ mesurant l'écart "
        "entre les prix ou rendements du modèle et le marché. Un *solver* est "
        "l'algorithme qui explore l'espace des paramètres pour trouver le "
        "$\\theta^\\star$ minimisant $L$.\n\n"
        "Imaginez $L$ comme l'altitude d'un relief vallonné et $\\theta$ comme les "
        "coordonnées d'un randonneur — le solver est sa stratégie pour atteindre "
        "la vallée la plus basse. **La bonne stratégie dépend du terrain.** Une "
        "cuvette lisse récompense une approche de type Newton ; un relief accidenté "
        "rempli de faux minima demande un éclaireur qui explore largement avant de "
        "raffiner. Cette page présente les quatre solvers de l'application et leurs "
        "domaines d'excellence."
    ),
    "📖 Optimisation vocabulary in plain English": (
        "📖 Vocabulaire de l'optimisation en clair"
    ),
    (
        "- **Objective / loss / cost function** — the single number "
        "$L(\\theta)$ the solver tries to make as small as possible.\n"
        "- **Iteration** — one round of the solver's update rule. Typical "
        "calibration runs use anywhere from 20 to a few thousand iterations.\n"
        "- **Convergence** — the solver has stopped because either the loss "
        "stopped improving or the parameters stopped moving (within a "
        "tolerance you set).\n"
        "- **Gradient** $\\nabla L$ — the vector of partial derivatives of "
        "$L$ with respect to each parameter; it points in the direction of "
        "steepest ascent. The solver walks against it to descend.\n"
        "- **Hessian** $\\nabla^2 L$ — the matrix of second derivatives. It "
        "encodes the local curvature of the landscape (how bowl-like it is).\n"
        "- **Local vs global minimum** — a local minimum is the bottom of "
        "the nearest valley; a global minimum is the deepest valley anywhere. "
        "Some solvers can only find the former.\n"
        "- **Derivative-free** — a solver that needs *only* function values, "
        "not gradients. Useful when the loss is noisy, non-differentiable, "
        "or the gradient is too expensive to compute."
    ): (
        "- **Fonction objectif / loss / coût** — le scalaire $L(\\theta)$ que le "
        "solver cherche à rendre aussi petit que possible.\n"
        "- **Itération** — une étape de la règle de mise à jour du solver. Une "
        "calibration typique requiert de 20 à quelques milliers d'itérations.\n"
        "- **Convergence** — le solver s'arrête car la loss ne diminue plus ou les "
        "paramètres ne bougent plus (selon la tolérance fixée).\n"
        "- **Gradient** $\\nabla L$ — vecteur des dérivées partielles de $L$ par "
        "rapport à chaque paramètre ; il pointe dans la direction de plus forte "
        "pente montante. Le solver avance en sens opposé pour descendre.\n"
        "- **Hessienne** $\\nabla^2 L$ — matrice des dérivées secondes, encodant "
        "la courbure locale du paysage.\n"
        "- **Minimum local vs global** — un minimum local est le fond de la vallée "
        "la plus proche ; le minimum global est la vallée la plus profonde de tout "
        "l'espace. Certains solvers ne trouvent que le premier.\n"
        "- **Sans dérivées (derivative-free)** — solver n'utilisant *que* les "
        "évaluations de la fonction, sans gradient. Utile lorsque la loss est "
        "bruitée, non différentiable ou trop coûteuse à dériver."
    ),
    "Three axes that distinguish the four solvers": (
        "Trois axes pour distinguer les quatre solvers"
    ),
    (
        "Our four solvers are not random samples of the optimisation zoo — "
        "they cover **three orthogonal design axes**. Once you understand "
        "where a solver sits on these three axes, its strengths and "
        "weaknesses follow mechanically.\n\n"
        "1. **Local vs Global** — *Where does it search?* A local solver "
        "trusts your initial guess and refines it. A global solver scouts "
        "the entire parameter box, paying the cost of many more function "
        "evaluations in exchange for robustness against local minima.\n"
        "2. **Scalar vs Least-squares** — *What shape of loss does it need?* "
        "Most solvers minimise a scalar $L(\\theta)$. Levenberg-Marquardt "
        "exploits the special **least-squares structure** $L = \\sum_i r_i^2$ "
        "by working directly with the residual vector $r$ and its Jacobian "
        "$J = \\partial r / \\partial \\theta$ — it converges much faster "
        "when this structure is available.\n"
        "3. **Gradient-based vs Derivative-free** — *Does it need the slope?* "
        "Gradient-based solvers ask for $\\nabla L$ at each iterate (cheap "
        "in JAX thanks to autodiff). Derivative-free solvers only call $L$ "
        "as a black box — they work even when no gradient is available, but "
        "they pay for it in iterations."
    ): (
        "Nos quatre solvers ne sont pas choisis au hasard — ils couvrent **trois "
        "axes de conception orthogonaux**. Une fois qu'on sait où se situe un "
        "solver sur ces trois axes, ses forces et faiblesses en découlent naturellement.\n\n"
        "1. **Local vs Global** — *Où cherche-t-il ?* Un solver local fait confiance "
        "au point initial et le raffine. Un solver global explore toute la boîte de "
        "paramètres, au prix d'évaluations bien plus nombreuses, pour résister aux "
        "minima locaux.\n"
        "2. **Scalaire vs Moindres carrés** — *Quelle structure de loss attend-il ?* "
        "La plupart minimisent un scalaire $L(\\theta)$. Levenberg-Marquardt exploite "
        "la structure **moindres carrés** $L = \\sum_i r_i^2$ en travaillant "
        "directement sur le vecteur de résidus $r$ et son Jacobian "
        "$J = \\partial r / \\partial \\theta$ — il converge bien plus vite lorsque "
        "cette structure existe.\n"
        "3. **Avec gradient vs Sans dérivées** — *A-t-il besoin de la pente ?* "
        "Les méthodes à gradient évaluent $\\nabla L$ à chaque itération (peu coûteux "
        "dans JAX grâce à l'autodiff). Les méthodes sans dérivées traitent $L$ comme "
        "une boîte noire — elles fonctionnent sans gradient, mais demandent plus d'itérations."
    ),
    "Local / Global": "Local / Global",
    "Loss shape": "Forme de la loss",
    "Derivative info": "Info. dérivée",
    "Local": "Local",
    "Global": "Global",
    "Global (stochastic)": "Global (stochastique)",
    "Scalar": "Scalaire",
    "Derivative-free": "Sans dérivées",
    "Least-squares (vector residuals)": "Moindres carrés (vecteur de résidus)",
    "Analytical Jacobian (JAX)": "Jacobian analytique (JAX)",
    "Gradient (or finite-diff fallback)": "Gradient (ou différences finies)",
    (
        "These three binary axes carve out a $2 \\times 2 \\times 2$ cube "
        "of eight possible designs. Our four solvers occupy four distinct "
        "corners — together they cover the practical use cases a calibration "
        "engine actually meets."
    ): (
        "Ces trois axes binaires forment un cube $2 \\times 2 \\times 2$ de huit "
        "architectures possibles. Nos quatre solvers occupent quatre sommets "
        "distincts — couvrant ensemble les cas pratiques rencontrés en calibration."
    ),
    "Key properties": "Propriétés clés",
    "Needs gradient": "Nécessite le gradient",
    "Needs residuals": "Nécessite les résidus",
    "Typical iterations": "Itérations typiques",
    "Compute cost vs LM": "Coût de calcul vs LM",
    "Yes (Jacobian, exact via JAX)": "Oui (Jacobian exact via JAX)",
    "Yes": "Oui",
    "No": "Non",
    "1× (baseline)": "1× (référence)",
    "500 – 5000 function evaluations": "500 – 5000 évaluations de fonction",
    "Yes (autodiff or finite-diff)": "Oui (autodiff ou diff. finies)",
    "No (scalar loss)": "Non (loss scalaire)",
    "≈ 1.5–3× on surfaces; baseline for MLE": "≈ 1,5–3× sur surfaces ; référence pour MLE",
    "📖 Want more detail? (M2 deep dive)": "📖 Plus de détails ? (approfondissement M2)",
    "**References**": "**Références**",
    "**✅ When it shines**": "**✅ Quand il excelle**",
    "**⚠️ When it struggles**": "**⚠️ Ses limites**",
    # Solver badges
    "Local • Least-squares • Gradient": "Local • Moindres carrés • Gradient",
    "Global • Scalar • Derivative-free": "Global • Scalaire • Sans dérivées",
    "Local • Scalar • Derivative-free": "Local • Scalaire • Sans dérivées",
    "Local • Scalar • Gradient": "Local • Scalaire • Gradient",
    # Objective badges
    "Local • Smooth • Baseline": "Local • Lisse • Référence",
    "Moneyness-uniform • Costly": "Uniforme en moneyness • Coûteux",
    "Smooth • Fast • Industry-default": "Lisse • Rapide • Standard marché",
    "Liquidity-aware • Needs spreads": "Sensible liquidité • Exige spreads",
    "Scale-invariant • Maturity-uniform": "Invariant d'échelle • Uniforme maturité",
    "Outlier-robust • Threshold δ": "Robuste outliers • Seuil δ",
    # Solver deep dive prose (exact matches including LaTeX & Theory/Equations prefixes)
    "LM-JAX · Levenberg-Marquardt (Trust-Region-Reflective) · analytical JAX Jacobian": (
        "LM-JAX · Levenberg-Marquardt (Trust-Region-Reflective) · Jacobian JAX analytique"
    ),
    "DE · Differential Evolution (population-based stochastic global search)": (
        "DE · Differential Evolution (recherche globale stochastique par population)"
    ),
    "NM · Nelder-Mead simplex (geometric, derivative-free)": (
        "NM · Simplexe de Nelder-Mead (géométrique, sans dérivées)"
    ),
    "L-BFGS-B · Limited-memory BFGS with box bounds (quasi-Newton)": (
        "L-BFGS-B · BFGS à mémoire limitée avec bornes (quasi-Newton)"
    ),
    (
        "**🎯 Intuition** — **Newton's method with a leash.** It asks *where is downhill?*, "
        "takes a confident step assuming the loss is locally a perfect "
        "bowl, and if reality disagrees it shortens the leash and tries "
        "a smaller step."
    ): (
        "**🎯 Intuition** — **La méthode de Newton tenue en laisse.** Elle cherche "
        "*où descend la pente*, fait un pas franc en supposant la loss localement "
        "quadratique, et si la réalité contredit ce modèle, elle raccourcit la laisse "
        "pour tenter un pas plus prudent."
    ),
    (
        "**Intuition.** **Newton's method with a leash.** It asks *where is downhill?*, "
        "takes a confident step assuming the loss is locally a perfect "
        "bowl, and if reality disagrees it shortens the leash and tries "
        "a smaller step."
    ): (
        "**Intuition.** **La méthode de Newton tenue en laisse.** Elle cherche "
        "*où descend la pente*, fait un pas franc en supposant la loss localement "
        "quadratique, et si la réalité contredit ce modèle, elle raccourcit la laisse "
        "pour tenter un pas plus prudent."
    ),
    (
        "**⚙️ How it works** — LM works on **least-squares problems**: the loss is a sum of "
        "squared residuals $\\sum_i r_i(\\theta)^2$, so the calibrator "
        "exposes both the residual vector $r$ and its Jacobian $J$. At "
        "each iteration LM solves a damped linear system that blends "
        "**Gauss-Newton** (aggressive, assumes a quadratic bowl) and "
        "**gradient descent** (conservative, no curvature assumption). "
        "A damping parameter $\\lambda$ adapts on the fly: if the step "
        "succeeded, $\\lambda$ shrinks (more Gauss-Newton, faster); if "
        "it failed, $\\lambda$ grows (more gradient descent, safer). "
        "In our app the Jacobian comes from JAX autodiff — exact, fast, "
        "and free of finite-difference noise."
    ): (
        "**⚙️ Fonctionnement** — LM s'applique aux **problèmes de moindres carrés** : "
        "la loss est une somme de résidus au carré $\\sum_i r_i(\\theta)^2$, le "
        "calibrateur expose donc le vecteur de résidus $r$ et son Jacobian $J$. "
        "À chaque itération, LM résout un système linéaire amorti combinant "
        "**Gauss-Newton** (rapide, suppose une cuvette quadratique) et **descente "
        "de gradient** (prudente, sans hypothèse de courbure). Un facteur "
        "d'amortissement $\\lambda$ s'adapte dynamiquement : si le pas réussit, "
        "$\\lambda$ diminue (plus Gauss-Newton) ; s'il échoue, $\\lambda$ augmente "
        "(plus descente de gradient). Ici, le Jacobian provient de l'autodiff JAX — "
        "exact, rapide et sans bruit de différences finies."
    ),
    (
        "The trust-region-reflective variant we use (SciPy's `method='trf'` "
        "wrapping the MINPACK heritage) replaces the explicit damping "
        "$\\lambda I$ with an adaptive trust-region radius $\\Delta_k$, "
        "and reflects steps that hit box bounds. The local model is "
        "$m_k(\\delta) = \\tfrac{1}{2}\\|r_k + J_k \\delta\\|_2^2$, "
        "minimised inside $\\|\\delta\\| \\le \\Delta_k$. If the "
        "**actual reduction** matches the **predicted reduction**, "
        "$\\Delta_{k+1}$ grows; otherwise it shrinks. Convergence to a "
        "local minimum is **superlinear** (often quadratic) on smooth "
        "well-posed problems — that is why LM-JAX is the production "
        "default whenever the loss is a least-squares surface. The "
        "only thing it can't do is fit a non-residual scalar like a "
        "GARCH log-likelihood."
    ): (
        "La variante trust-region-reflective utilisée (`method='trf'` de SciPy, "
        "héritée de MINPACK) remplace l'amortissement explicite $\\lambda I$ par "
        "un rayon de région de confiance adaptatif $\\Delta_k$, et réfléchit les "
        "pas qui touchent les bornes. Le modèle local est "
        "$m_k(\\delta) = \\tfrac{1}{2}\\|r_k + J_k \\delta\\|_2^2$, minimisé sous "
        "$\\|\\delta\\| \\le \\Delta_k$. Si la **réduction réelle** correspond à la "
        "**réduction prédite**, $\\Delta_{k+1}$ grandit ; sinon il rétrécit. La "
        "convergence vers un minimum local est **superlinéaire** (souvent quadratique) "
        "sur les problèmes lisses bien posés — d'où le choix de LM-JAX par défaut "
        "en production sur les surfaces. Sa seule limite : il ne traite pas une loss "
        "scalaire sans résidus comme la log-vraisemblance GARCH."
    ),
    (
        "**🎯 Intuition** — **Natural selection on parameter vectors.** Each generation, a "
        "population of candidate $\\theta$ vectors mutates by stealing "
        "the difference between two random peers; only the fittest "
        "survives, and the swarm slowly converges on the optimum."
    ): (
        "**🎯 Intuition** — **Sélection naturelle sur des vecteurs de paramètres.** "
        "À chaque génération, une population de vecteurs $\\theta$ mute en ajoutant "
        "la différence pondérée entre deux pairs tirés au hasard ; seuls les meilleurs "
        "survivent et l'essaim converge progressivement vers l'optimum."
    ),
    (
        "**Intuition.** **Natural selection on parameter vectors.** Each generation, a "
        "population of candidate $\\theta$ vectors mutates by stealing "
        "the difference between two random peers; only the fittest "
        "survives, and the swarm slowly converges on the optimum."
    ): (
        "**Intuition.** **Sélection naturelle sur des vecteurs de paramètres.** "
        "À chaque génération, une population de vecteurs $\\theta$ mute en ajoutant "
        "la différence pondérée entre deux pairs tirés au hasard ; seuls les meilleurs "
        "survivent et l'essaim converge progressivement vers l'optimum."
    ),
    (
        "**⚙️ How it works** — DE maintains a **population** of $N$ candidate parameter "
        "vectors (typically 15–50 for our problems). For each target "
        "$\\mathbf{x}_i$, it picks three other random members "
        "$\\mathbf{x}_{r_1}, \\mathbf{x}_{r_2}, \\mathbf{x}_{r_3}$ and "
        "builds a **mutant** $\\mathbf{v}_i = \\mathbf{x}_{r_1} + F\\,"
        "(\\mathbf{x}_{r_2} - \\mathbf{x}_{r_3})$, where $F \\in [0, 2]$ "
        "is the mutation scale. A **crossover** mixes coordinates of "
        "$\\mathbf{v}_i$ and $\\mathbf{x}_i$ with probability $CR$, and "
        "the resulting trial replaces $\\mathbf{x}_i$ only if it has a "
        "lower loss. The whole population marches downhill in parallel, "
        "naturally diversified across the parameter box."
    ): (
        "**⚙️ Fonctionnement** — DE maintient une **population** de $N$ vecteurs "
        "candidats (typiquement 15–50 ici). Pour chaque individu $\\mathbf{x}_i$, "
        "il tire trois autres membres $\\mathbf{x}_{r_1}, \\mathbf{x}_{r_2}, "
        "\\mathbf{x}_{r_3}$ et construit un **mutant** $\\mathbf{v}_i = "
        "\\mathbf{x}_{r_1} + F\\,(\\mathbf{x}_{r_2} - \\mathbf{x}_{r_3})$, où "
        "$F \\in [0, 2]$ est le facteur de mutation. Un **crossover** combine les "
        "coordonnées de $\\mathbf{v}_i$ et $\\mathbf{x}_i$ avec probabilité $CR$, "
        "et l'essai remplace $\\mathbf{x}_i$ seulement si sa loss est plus basse. "
        "Toute la population descend en parallèle tout en restant diversifiée."
    ),
    (
        "Storn & Price (1997) showed DE was surprisingly competitive "
        "with simulated annealing and genetic algorithms despite its "
        "minimal control parameter set ($N$, $F$, $CR$). The mutation "
        "operator is the secret sauce: because the step "
        "$F(\\mathbf{x}_{r_2} - \\mathbf{x}_{r_3})$ is *scaled by the "
        "current population spread*, DE automatically slows down as the "
        "swarm tightens — no annealing schedule required. Convergence "
        "is only **probabilistic**: DE has no termination proof, only "
        "empirical tolerance heuristics. SciPy's `differential_evolution` "
        "uses the `best1bin` strategy by default and re-seeds with Latin "
        "Hypercube sampling. In our calibration stack DE is the "
        "**warm-start workhorse**: run it first to localise the global "
        "basin, then hand off to LM-JAX to polish the last 3 digits."
    ): (
        "Storn & Price (1997) ont montré que DE rivalise remarquablement avec le "
        "recuit simulé et les algorithmes génétiques malgré très peu d'hyperparamètres "
        "($N$, $F$, $CR$). Sa force vient de la mutation : le pas "
        "$F(\\mathbf{x}_{r_2} - \\mathbf{x}_{r_3})$ s'adapte automatiquement à "
        "l'dispersion de la population, donc DE ralentit naturellement lorsque "
        "l'essaim se resserre, sans schéma de refroidissement. La convergence reste "
        "**probabiliste** (critères d'arrêt heuristiques). `differential_evolution` "
        "de SciPy utilise `best1bin` par défaut avec échantillonnage Latin Hypercube. "
        "En pratique, DE sert de **warm start global** : il localise le bon bassin, "
        "puis LM-JAX raffine les dernières décimales."
    ),
    (
        "**🎯 Intuition** — **A geometric amoeba.** A simplex (a triangle in 2-D, a tetra"
        "hedron in 3-D, …) flips, stretches, and shrinks itself across "
        "the loss landscape, always discarding its worst-performing "
        "corner — oozing downhill toward a local minimum."
    ): (
        "**🎯 Intuition** — **Une amibe géométrique.** Un simplexe (triangle en 2D, "
        "tétraèdre en 3D, …) se retourne, s'étire et se contracte sur le loss "
        "landscape en remplaçant toujours son pire sommet — glissant ainsi vers un "
        "minimum local."
    ),
    (
        "**Intuition.** **A geometric amoeba.** A simplex (a triangle in 2-D, a tetra"
        "hedron in 3-D, …) flips, stretches, and shrinks itself across "
        "the loss landscape, always discarding its worst-performing "
        "corner — oozing downhill toward a local minimum."
    ): (
        "**Intuition.** **Une amibe géométrique.** Un simplexe (triangle en 2D, "
        "tétraèdre en 3D, …) se retourne, s'étire et se contracte sur le loss "
        "landscape en remplaçant toujours son pire sommet — glissant ainsi vers un "
        "minimum local."
    ),
    (
        "**⚙️ How it works** — In $p$ dimensions the solver maintains a **simplex** of $p+1$ "
        "vertices. At each iteration it ranks them by their loss and "
        "tries four moves in sequence: **reflect** the worst vertex "
        "through the centroid of the others; if the reflection improves "
        "the best so far, **expand** further in that direction; if it's "
        "worse than the second-worst, **contract** inward; and if "
        "contraction fails too, **shrink** the whole simplex toward the "
        "best vertex. Watching the simplex on a 2-D Rosenbrock looks "
        "exactly like an amoeba navigating a narrow valley."
    ): (
        "**⚙️ Fonctionnement** — En dimension $p$, le solver maintient un **simplexe** "
        "de $p+1$ sommets. À chaque itération, il les classe selon leur loss et tente "
        "quatre mouvements : **réflexion** du pire sommet par rapport au centroïde des "
        "autres ; si cela bat le meilleur point, **expansion** plus loin ; si le point "
        "reste pire que l'avant-dernier, **contraction** vers l'intérieur ; en cas "
        "d'échec, **rétrécissement** complet du simplexe vers le meilleur sommet. "
        "Sur une fonction de Rosenbrock 2D, le simplexe évoque exactement une amibe "
        "longeant une vallée étroite."
    ),
    (
        "Nelder & Mead (1965) introduced this simplex method long "
        "before autodiff existed, and it remains the canonical example "
        "of a **derivative-free** local optimiser. The geometric moves "
        "are: reflection coefficient $\\alpha = 1$, expansion $\\gamma "
        "= 2$, contraction $\\rho = 0.5$, shrink $\\sigma = 0.5$. "
        "Convergence is **not guaranteed**: McKinnon (1998) constructed "
        "smooth functions where the simplex degenerates and converges "
        "to a non-stationary point, which is why high-dimensional or "
        "ill-conditioned problems can stall. In practice NM is great as "
        "a sanity check on a gradient-based result (does a black-box "
        "method agree?), or when the loss is too noisy / discontinuous "
        "for gradient-based methods to work at all."
    ): (
        "Nelder & Mead (1965) ont introduit cette méthode du simplexe bien avant "
        "l'autodiff ; elle reste l'exemple canonique d'optimizer local **sans dérivées**. "
        "Les coefficients géométriques standards sont : réflexion $\\alpha = 1$, "
        "expansion $\\gamma = 2$, contraction $\\rho = 0.5$, rétrécissement "
        "$\\sigma = 0.5$. La convergence n'est **pas garantie** : McKinnon (1998) "
        "a exhibé des fonctions lisses où le simplexe dégénère vers un point non "
        "stationnaire, ce qui explique les blocages en haute dimension ou sur "
        "problèmes mal conditionnés. En pratique, NM est un excellent contrôle "
        "indépendant ou un recours quand la loss est bruitée ou discontinue."
    ),
    (
        "**🎯 Intuition** — **Newton's method that forgot how to compute Hessians.** It "
        "fakes the curvature matrix from the last handful of gradients "
        "— cheap, scalable, and it respects the walls of a box (lower "
        "and upper bounds on each parameter)."
    ): (
        "**🎯 Intuition** — **Une méthode de Newton qui ne calcule plus la Hessienne.** "
        "Elle reconstruit la courbure à partir des derniers gradients — peu coûteuse, "
        "scalable et respectant nativement les bornes de la boîte sur chaque paramètre."
    ),
    (
        "**Intuition.** **Newton's method that forgot how to compute Hessians.** It "
        "fakes the curvature matrix from the last handful of gradients "
        "— cheap, scalable, and it respects the walls of a box (lower "
        "and upper bounds on each parameter)."
    ): (
        "**Intuition.** **Une méthode de Newton qui ne calcule plus la Hessienne.** "
        "Elle reconstruit la courbure à partir des derniers gradients — peu coûteuse, "
        "scalable et respectant nativement les bornes de la boîte sur chaque paramètre."
    ),
    (
        "**⚙️ How it works** — BFGS approximates the **inverse Hessian** $H_k$ recursively "
        "from successive gradient differences without ever forming the "
        "true second-derivative matrix. The **limited-memory** variant "
        "stores only the last $m \\approx 10{-}20$ pairs "
        "$(\\mathbf{s}_i, \\mathbf{y}_i) = (\\theta_{i+1} - \\theta_i,\\,"
        "\\nabla L_{i+1} - \\nabla L_i)$ — memory cost stays $O(mp)$ "
        "instead of $O(p^2)$, which matters when $p$ is large. At each "
        "iteration the solver picks a search direction "
        "$\\mathbf{d}_k = -H_k\\,\\nabla L_k$, does a **line search** "
        "for a step size $\\alpha_k$ satisfying the Wolfe conditions, "
        "and takes the step. The **B** suffix adds **box-bound** "
        "handling so a parameter can never escape its physical range."
    ): (
        "**⚙️ Fonctionnement** — BFGS approxime récursivement l'**inverse de la "
        "Hessienne** $H_k$ à partir des différences successives de gradient sans "
        "jamais former la matrice des dérivées secondes. La variante **à mémoire "
        "limitée** ne stocke que les $m \\approx 10{-}20$ dernières paires "
        "$(\\mathbf{s}_i, \\mathbf{y}_i) = (\\theta_{i+1} - \\theta_i,\\,"
        "\\nabla L_{i+1} - \\nabla L_i)$ — coût mémoire $O(mp)$ au lieu de $O(p^2)$. "
        "À chaque itération, le solver calcule la direction $\\mathbf{d}_k = "
        "-H_k\\,\\nabla L_k$, effectue un **line search** pour trouver un pas "
        "$\\alpha_k$ satisfaisant les conditions de Wolfe, puis avance. Le suffixe "
        "**B** gère les **bornes de boîte** pour garder chaque paramètre dans sa plage physique."
    ),
    (
        "L-BFGS-B (Byrd, Lu, Nocedal & Zhu 1995) extends limited-memory "
        "BFGS to bound-constrained problems via the *gradient projection* "
        "method: at each step, variables hitting a bound are temporarily "
        "fixed (the **active set**), and L-BFGS runs on the remaining "
        "free coordinates. Convergence is **superlinear under standard "
        "Wolfe line search** when the loss is twice continuously "
        "differentiable. The trade-off vs LM-JAX is structural: L-BFGS-B "
        "minimises a *scalar* objective and consumes a *single gradient*, "
        "so it shines on **MLE problems** (e.g. our GARCH negative "
        "log-likelihood) where there is no natural residual vector. "
        "Used as the SciPy `minimize(method='L-BFGS-B')` backend; gradients "
        "come from JAX autodiff or finite differences if not provided."
    ): (
        "L-BFGS-B (Byrd, Lu, Nocedal & Zhu 1995) étend L-BFGS aux contraintes "
        "de bornes par *projection du gradient* : à chaque étape, les variables "
        "en butée sont temporairement fixées (**active set**) et L-BFGS agit sur "
        "les coordonnées libres. La convergence est **superlinéaire sous line search "
        "de Wolfe** pour une loss $C^2$. La différence face à LM-JAX est structurelle : "
        "L-BFGS-B minimise un objectif *scalaire* avec un *seul gradient*, ce qui en "
        "fait le standard des **problèmes MLE** (comme la NLL GARCH) sans vecteur "
        "de résidus naturel. Implémenté via `scipy.optimize.minimize(method='L-BFGS-B')`, "
        "avec gradients JAX autodiff ou différences finies."
    ),
    # Theory comparison matrix + decision tree + further reading
    "Which solver should I pick?": "Quel solver choisir ?",
    "Criterion": "Critère",
    "Scope": "Portée",
    "Loss shape required": "Forme de loss requise",
    "Derivative information": "Information dérivée",
    "Wall-clock speed": "Vitesse réelle",
    "Robustness to local minima": "Robustesse aux minima locaux",
    "Parallelism": "Parallélisme",
    "Supports box bounds": "Gestion des bornes",
    "Best for": "Idéal pour",
    "Least-squares (residuals)": "Moindres carrés (résidus)",
    "Any scalar": "Tout scalaire",
    "Jacobian (exact, JAX)": "Jacobian (exact, JAX)",
    "None": "Aucune",
    "Gradient (exact or FD)": "Gradient (exact ou DF)",
    "🟢 Fastest (~1×)": "🟢 Le plus rapide (~1×)",
    "🔴 Slow (~10×)": "🔴 Lent (~10×)",
    "🟡 Medium (~3–5×)": "🟡 Moyen (~3–5×)",
    "🟢 Fast (~1.5–3×)": "🟢 Rapide (~1,5–3×)",
    "🔴 Low — needs warm start": "🔴 Faible — nécessite un warm start",
    "🟢 High — explores the box": "🟢 Élevée — explore toute la boîte",
    "🟡 Medium": "🟡 Moyenne",
    "Serial": "Séquentiel",
    "🟢 Trivially parallel (population)": "🟢 Parallélisable (population)",
    "✅ (reflective)": "✅ (réflexif)",
    "✅ (native)": "✅ (natif)",
    "Workaround only": "Contournement seul.",
    "IV surfaces": "Surfaces d'IV",
    "Multimodal / unknown landscape": "Landscape multimodal / inconnu",
    "Sanity check, noisy loss": "Vérification, loss bruitée",
    "GARCH MLE, scalar losses": "GARCH MLE, loss scalaires",
    (
        "- **Are you fitting a GARCH-family model** (scalar negative "
        "log-likelihood)?\n"
        "    - ✅ **Yes** → **L-BFGS-B**, the workhorse for MLE. Use NM as "
        "a sanity check when the likelihood surface looks numerically noisy.\n"
        "    - ❌ No → you have an IV-surface problem with residuals.\n"
        "        - **Do you trust your initial guess** "
        "(e.g. previous-day calibration as warm start)?\n"
        "            - ✅ Yes → **LM-JAX**. Production default — fastest "
        "and most accurate when the basin is right.\n"
        "            - ❌ No → run **DE first** to localise the basin, then "
        "**hand off to LM-JAX** to polish. This *DE → LM* warm-start "
        "pattern is how the Bates scenario is calibrated end-to-end.\n"
        "- **Is your loss non-smooth, noisy, or has discontinuous payoffs?** "
        "Add **NM** to the comparison run — it's the only solver here that "
        "makes zero smoothness assumptions about $L$."
    ): (
        "- **Calibrez-vous un modèle de la famille GARCH** (log-vraisemblance "
        "négative scalaire) ?\n"
        "    - ✅ **Oui** → **L-BFGS-B**, la référence pour le MLE. Ajoutez NM "
        "comme garde-fou si la vraisemblance semble numériquement bruitée.\n"
        "    - ❌ Non → vous avez un problème de surface d'IV avec résidus.\n"
        "        - **Faites-vous confiance au point initial** "
        "(ex. calibration de la veille en warm start) ?\n"
        "            - ✅ Oui → **LM-JAX**. Standard de production — le plus "
        "rapide et le plus précis dans le bon bassin.\n"
        "            - ❌ Non → lancez d'abord **DE** pour localiser le bassin, "
        "puis **passez la main à LM-JAX** pour raffiner. Ce schéma *DE → LM* "
        "est celui utilisé pour calibrer Bates de bout en bout.\n"
        "- **Votre loss est-elle non lisse, bruitée ou issue de payoffs discontinus ?** "
        "Ajoutez **NM** à la comparaison — c'est le seul solver ici qui ne fait "
        "aucune hypothèse de régularité sur $L$."
    ),
    (
        "This is a *heuristic*, not a rule. The whole point of running "
        "several solvers in parallel (the **⚖️ Compare & Restarts** tab) "
        "is that you can confirm any one solver's answer with an "
        "independent method."
    ): (
        "Il s'agit d'une *heuristique*, pas d'une règle absolue. Tout l'intérêt "
        "de lancer plusieurs solvers en parallèle (onglet **⚖️ Comparaison & Restarts**) "
        "est de confirmer la solution d'un solver par une méthode indépendante."
    ),
    "Further reading": "Pour aller plus loin",
    "📚 Citations, textbooks and online tutorials": (
        "📚 Références, ouvrages et tutoriels en ligne"
    ),
    (
        "**Textbook foundations**\n"
        "- Nocedal & Wright, *Numerical Optimization* (Springer, 2nd ed. "
        "2006). The reference. Chapter 3 covers line search, chapter 6 "
        "quasi-Newton (BFGS / L-BFGS), chapter 10 nonlinear least-squares "
        "(Gauss-Newton / Levenberg-Marquardt).\n"
        "- Boyd & Vandenberghe, *Convex Optimization* (Cambridge, 2004). "
        "Free PDF. Chapters 9–11 cover unconstrained minimisation, "
        "Newton's method, and interior-point methods.\n\n"
        "**Original papers**\n"
        "- Levenberg, *A method for the solution of certain non-linear "
        "problems in least squares* (Quart. Appl. Math., 1944).\n"
        "- Marquardt, *An algorithm for least-squares estimation of "
        "nonlinear parameters* (SIAM J. Appl. Math., 1963).\n"
        "- Nelder & Mead, *A simplex method for function minimization* "
        "(Computer Journal, 1965).\n"
        "- Storn & Price, *Differential Evolution — a simple and efficient "
        "heuristic for global optimization over continuous spaces* (J. "
        "Global Optim., 1997).\n"
        "- Byrd, Lu, Nocedal & Zhu, *A limited memory algorithm for bound "
        "constrained optimization* (SIAM J. Sci. Comput., 1995).\n\n"
        "**Online tutorials (modern, visual)**\n"
        "- [Gavin (Duke) — Levenberg-Marquardt for nonlinear least squares](https://people.duke.edu/~hpgavin/lm.pdf)\n"
        "- [NEOS Guide — Levenberg-Marquardt Method](https://neos-guide.org/guide/algorithms/lmm/)\n"
        "- [Cornell Optimization Wiki — Differential Evolution](https://optimization.cbe.cornell.edu/index.php?title=Differential_evolution)\n"
        "- [Rodriguez-Mier — DE tutorial in Python](https://pablormier.github.io/2017/09/05/a-tutorial-on-differential-evolution-with-python/)\n"
        "- [Dowad — Visualizing Nelder-Mead (interactive)](https://alexdowad.github.io/visualizing-nelder-mead/)\n"
        "- [Scholarpedia — Nelder-Mead algorithm](http://www.scholarpedia.org/article/Nelder-Mead_algorithm)\n"
        "- [aria42 — Understanding L-BFGS](https://aria42.com/blog/2014/12/understanding-lbfgs)\n"
        "- [Towards Data Science — BFGS in a Nutshell](https://towardsdatascience.com/bfgs-in-a-nutshell-an-introduction-to-quasi-newton-methods-21b0e13ee504/)\n\n"
        "**SciPy documentation** — the actual implementations behind LM-JAX, "
        "DE, NM and L-BFGS-B all sit one wrapper away from "
        "[`scipy.optimize`](https://docs.scipy.org/doc/scipy/reference/optimize.html). "
        "Worth reading once."
    ): (
        "**Ouvrages de référence**\n"
        "- Nocedal & Wright, *Numerical Optimization* (Springer, 2e éd., "
        "2006). La référence. Chapitre 3 : line search ; chapitre 6 : "
        "quasi-Newton (BFGS / L-BFGS) ; chapitre 10 : moindres carrés non linéaires "
        "(Gauss-Newton / Levenberg-Marquardt).\n"
        "- Boyd & Vandenberghe, *Convex Optimization* (Cambridge, 2004). "
        "PDF libre. Chapitres 9–11 : minimisation sans contraintes, "
        "méthode de Newton et méthodes de points intérieurs.\n\n"
        "**Articles fondateurs**\n"
        "- Levenberg, *A method for the solution of certain non-linear "
        "problems in least squares* (Quart. Appl. Math., 1944).\n"
        "- Marquardt, *An algorithm for least-squares estimation of "
        "nonlinear parameters* (SIAM J. Appl. Math., 1963).\n"
        "- Nelder & Mead, *A simplex method for function minimization* "
        "(Computer Journal, 1965).\n"
        "- Storn & Price, *Differential Evolution — a simple and efficient "
        "heuristic for global optimization over continuous spaces* (J. "
        "Global Optim., 1997).\n"
        "- Byrd, Lu, Nocedal & Zhu, *A limited memory algorithm for bound "
        "constrained optimization* (SIAM J. Sci. Comput., 1995).\n\n"
        "**Tutoriels en ligne (modernes et visuels)**\n"
        "- [Gavin (Duke) — Levenberg-Marquardt pour les moindres carrés non linéaires](https://people.duke.edu/~hpgavin/lm.pdf)\n"
        "- [NEOS Guide — Méthode de Levenberg-Marquardt](https://neos-guide.org/guide/algorithms/lmm/)\n"
        "- [Cornell Optimization Wiki — Differential Evolution](https://optimization.cbe.cornell.edu/index.php?title=Differential_evolution)\n"
        "- [Rodriguez-Mier — Tutoriel DE en Python](https://pablormier.github.io/2017/09/05/a-tutorial-on-differential-evolution-with-python/)\n"
        "- [Dowad — Visualiser Nelder-Mead (interactif)](https://alexdowad.github.io/visualizing-nelder-mead/)\n"
        "- [Scholarpedia — Algorithme de Nelder-Mead](http://www.scholarpedia.org/article/Nelder-Mead_algorithm)\n"
        "- [aria42 — Comprendre L-BFGS](https://aria42.com/blog/2014/12/understanding-lbfgs)\n"
        "- [Towards Data Science — BFGS en bref](https://towardsdatascience.com/bfgs-in-a-nutshell-an-introduction-to-quasi-newton-methods-21b0e13ee504/)\n\n"
        "**Documentation SciPy** — les implémentations derrière LM-JAX, DE, NM "
        "et L-BFGS-B reposent directement sur "
        "[`scipy.optimize`](https://docs.scipy.org/doc/scipy/reference/optimize.html). "
        "À parcourir au moins une fois."
    ),
    # ── MODEL_DESCRIPTIONS (exact matches with LaTeX intact) ───────────────
    (
        r"Heston (1993) stochastic-volatility model. Five parameters: "
        r"$v_0$ (initial variance), $\kappa$ (mean-reversion speed), "
        r"$\sigma^2$ (long-run variance), $\alpha$ (vol-of-vol), $\rho$ "
        r"(spot-vol correlation). The Feller condition "
        r"$2\kappa\sigma^2 \geq \alpha^2$ is enforced via a soft penalty "
        r"during calibration."
    ): (
        r"Modèle à volatilité stochastique de Heston (1993). Cinq paramètres : "
        r"$v_0$ (variance initiale), $\kappa$ (vitesse de retour à la moyenne), "
        r"$\sigma^2$ (variance long terme), $\alpha$ (vol-of-vol), $\rho$ "
        r"(corrélation spot-vol). La condition de Feller "
        r"$2\kappa\sigma^2 \geq \alpha^2$ est contrôlée via une pénalité soft "
        r"durant la calibration."
    ),
    (
        r"Merton (1976) jump-diffusion model. Combines a Brownian "
        r"diffusion (volatility $\sigma$) with a compound-Poisson jump "
        r"process (intensity $\lambda$, log-normal sizes with mean "
        r"$\alpha_J$ and std $\sigma_J$). Tikhonov regularisation pulls "
        r"$\sigma$ toward the ATM IV to lift the diffusion / jump "
        r"identifiability issue."
    ): (
        r"Modèle jump-diffusion de Merton (1976). Combine une diffusion brownienne "
        r"(volatilité $\sigma$) et un processus de sauts de Poisson composé "
        r"(intensité $\lambda$, tailles log-normales de moyenne $\alpha_J$ et "
        r"d'écart-type $\sigma_J$). La régularisation de Tikhonov ancre "
        r"$\sigma$ près de l'IV ATM pour lever le problème d'identifiabilité "
        r"diffusion / sauts."
    ),
    (
        r"Bates (1996) = Heston stochastic vol + Merton compound-Poisson "
        r"jumps. Eight parameters jointly calibrated via a 3-phase "
        r"semi-sequential procedure (Heston warm-up, then jumps-only, "
        r"then joint LM) to dodge the high-dimensional local minima."
    ): (
        r"Bates (1996) = volatilité stochastique de Heston + sauts de Poisson "
        r"composés de Merton. Huit paramètres calibrés conjointement via une "
        r"procédure semi-séquentielle en 3 phases (warm-up Heston, puis sauts seuls, "
        r"puis LM conjoint) afin d'éviter les minima locaux en haute dimension."
    ),
    (
        r"AGARCH: the Heston-Nandi (2000) affine, risk-neutral "
        r"GARCH(1,1) that prices options in closed form. Variance "
        r"recursion "
        r"$h_{t+1} = \omega + \beta h_t + \alpha (z_t - \gamma\sqrt{h_t})^2$. "
        r"Calibrated to the option SURFACE (not a return series) by "
        r"Levenberg-Marquardt on a closed-form characteristic function. "
        r"Stationarity $\beta + \alpha\gamma^2 < 1$ is enforced via "
        r"OFF / soft / hard modes."
    ): (
        r"AGARCH : le GARCH(1,1) affine risque-neutre de Heston-Nandi (2000), "
        r"permettant le pricing fermé d'options. Récurrence de variance "
        r"$h_{t+1} = \omega + \beta h_t + \alpha (z_t - \gamma\sqrt{h_t})^2$. "
        r"Calibré sur la SURFACE d'options (et non sur des rendements) par "
        r"Levenberg-Marquardt via fonction caractéristique fermée. "
        r"La stationnarité $\beta + \alpha\gamma^2 < 1$ est gérée en mode "
        r"désactivé / soft / hard."
    ),
    (
        r"Duan (1995) NGARCH: the *nonaffine* risk-neutral GARCH(1,1) "
        r"(Engle-Ng 1993 dynamics, Dorion-François §7.2.1). Variance "
        r"recursion "
        r"$h_{t+1} = \omega + \alpha h_t (z_t - \gamma)^2 + \beta h_t$ "
        r"under $\mathbb{Q}$, where $\gamma$ is the risk-neutral "
        r"asymmetry $\gamma^* = \gamma + \lambda$. Unlike the affine "
        r"Heston-Nandi it has no closed-form characteristic function, "
        r"so it is calibrated to the option SURFACE by Monte-Carlo "
        r"(Duan LRNVR). Slower than the affine version but a better "
        r"empirical fit (Christoffersen-Jacobs 2004). Stationarity "
        r"$\beta + \alpha(1 + \gamma^2) < 1$ via OFF / soft / hard modes."
    ): (
        r"NGARCH de Duan (1995) : GARCH(1,1) risque-neutre *non affine* "
        r"(dynamique Engle-Ng 1993, Dorion-François §7.2.1). Récurrence "
        r"$h_{t+1} = \omega + \alpha h_t (z_t - \gamma)^2 + \beta h_t$ "
        r"sous $\mathbb{Q}$, où $\gamma$ est l'asymétrie risque-neutre "
        r"$\gamma^* = \gamma + \lambda$. Sans fonction caractéristique fermée, "
        r"il est calibré sur la SURFACE d'options par Monte-Carlo (Duan LRNVR). "
        r"Plus lent que Heston-Nandi mais meilleur fit empirique "
        r"(Christoffersen-Jacobs 2004). Stationnarité "
        r"$\beta + \alpha(1 + \gamma^2) < 1$ en mode désactivé / soft / hard."
    ),
    (
        r"Symmetric risk-neutral GARCH(1,1) under $\mathbb{Q}$ "
        r"(Duan LRNVR), priced to the option SURFACE by Monte-Carlo. "
        r"Variance recursion "
        r"$h_{t+1} = \omega + \alpha h_t z_t^2 + \beta h_t$. "
        r"**No leverage**, so it produces a symmetric smile and cannot "
        r"reproduce an equity skew (instructive baseline). "
        r"Stationarity $\beta + \alpha < 1$ via OFF / soft / hard modes."
    ): (
        r"GARCH(1,1) symétrique risque-neutre sous $\mathbb{Q}$ (Duan LRNVR), "
        r"pricé sur la SURFACE d'options par Monte-Carlo. Récurrence "
        r"$h_{t+1} = \omega + \alpha h_t z_t^2 + \beta h_t$. "
        r"**Sans levier**, il génère un smile symétrique incapable de reproduire "
        r"un skew actions (référence pédagogique). "
        r"Stationnarité $\beta + \alpha < 1$ en mode désactivé / soft / hard."
    ),
    (
        r"Risk-neutral GJR-GARCH(1,1) under $\mathbb{Q}$ "
        r"(Glosten-Jagannathan-Runkle), priced to the option SURFACE by "
        r"Monte-Carlo. Leverage enters through a negative-shock "
        r"indicator: "
        r"$h_{t+1} = \omega + (\alpha + \gamma\,\mathbf{1}_{\{z_t < 0\}})\,h_t\,z_t^2 + \beta h_t$, "
        r"so $\gamma > 0$ generates a downward skew. Stationarity "
        r"$\beta + \alpha + \gamma/2 < 1$ via OFF / soft / hard modes."
    ): (
        r"GJR-GARCH(1,1) risque-neutre sous $\mathbb{Q}$ "
        r"(Glosten-Jagannathan-Runkle), pricé sur la SURFACE d'options par "
        r"Monte-Carlo. Le levier agit via une indicatrice de choc négatif : "
        r"$h_{t+1} = \omega + (\alpha + \gamma\,\mathbf{1}_{\{z_t < 0\}})\,h_t\,z_t^2 + \beta h_t$, "
        r"donc $\gamma > 0$ crée un skew baissier. Stationnarité "
        r"$\beta + \alpha + \gamma/2 < 1$ en mode désactivé / soft / hard."
    ),
    (
        r"GARCH(1,1) (Bollerslev 1986). Recursive volatility filter on "
        r"daily log-returns: "
        r"$\sigma_t^2 = \omega + \alpha\,r_{t-1}^2 + \beta\,\sigma_{t-1}^2$. "
        r"Calibrated by maximum likelihood with an exact JAX gradient."
    ): (
        r"GARCH(1,1) (Bollerslev 1986). Filtre récursif de volatilité sur "
        r"log-returns journaliers : "
        r"$\sigma_t^2 = \omega + \alpha\,r_{t-1}^2 + \beta\,\sigma_{t-1}^2$. "
        r"Calibré par maximum de vraisemblance avec gradient JAX exact."
    ),
    (
        r"NGARCH (Engle & Ng 1993): asymmetric variant adding a leverage "
        r"term $\gamma$ that lets negative shocks raise variance more "
        r"than positive ones of equal magnitude."
    ): (
        r"NGARCH (Engle & Ng 1993) : variante asymétrique ajoutant un levier "
        r"$\gamma$ afin que les chocs négatifs accroissent davantage la variance "
        r"que les chocs positifs de même amplitude."
    ),
    (
        r"GJR-GARCH (Glosten, Jagannathan & Runkle 1993): uses an "
        r"indicator-based asymmetry term "
        r"$\gamma\,\mathbf{1}_{\{r_t < 0\}}\,r_t^2$. Captures the "
        r"leverage effect with one extra parameter."
    ): (
        r"GJR-GARCH (Glosten, Jagannathan & Runkle 1993) : utilise un terme "
        r"d'asymétrie par indicatrice $\gamma\,\mathbf{1}_{\{r_t < 0\}}\,r_t^2$. "
        r"Capture l'effet de levier avec un seul paramètre supplémentaire."
    ),
    (
        r"GBM (Black-Scholes) constant-volatility baseline. Calibrated "
        r"by Black-Scholes IV inversion on each quote, then averaged "
        r"(equal-weight or vega-weighted)."
    ): (
        r"Référence GBM (Black-Scholes) à volatilité constante. Calibrée par "
        r"inversion d'IV Black-Scholes sur chaque cotation, puis moyennée "
        r"(équipondérée ou pondérée par le vega)."
    ),
    # ── OBJECTIVE_DESCRIPTIONS (exact matches with LaTeX intact) ───────────
    (
        r"Standard $\|P^{\text{mod}} - P^{\text{mkt}}\|^2$. Robust and "
        r"JAX-friendly but ATM-dominated, since nominal prices grow with "
        r"maturity. Historical baseline (Heston 1993)."
    ): (
        r"Standard $\|P^{\text{mod}} - P^{\text{mkt}}\|^2$. Robuste et "
        r"compatible JAX mais dominé par les options ATM, les prix nominaux "
        r"croissant avec la maturité. Référence historique (Heston 1993)."
    ),
    (
        r"$\|\sigma^{\text{mod}} - \sigma^{\text{mkt}}\|^2$. "
        r"Moneyness-uniform; one IV inversion per quote per evaluation. "
        r"LM-JAX uses the implicit function theorem to get an *exact* "
        r"Jacobian without re-implementing the inversion in JAX "
        r"(custom JVP = $1/\mathcal{V}^{\text{BS}}(\sigma^\star)$)."
    ): (
        r"$\|\sigma^{\text{mod}} - \sigma^{\text{mkt}}\|^2$. "
        r"Uniforme en moneyness ; une inversion d'IV par cotation et évaluation. "
        r"LM-JAX exploite le théorème des fonctions implicites pour obtenir un "
        r"Jacobian *exact* sans réimplémenter l'inversion dans JAX "
        r"(JVP custom = $1/\mathcal{V}^{\text{BS}}(\sigma^\star)$)."
    ),
    (
        r"$(P^{\text{mod}} - P^{\text{mkt}}) / \mathcal{V}^{\text{BS}}$. "
        r"Fast linear approximation of IV-MSE. Industry default (Cont & "
        r"Tankov 2004)."
    ): (
        r"$(P^{\text{mod}} - P^{\text{mkt}}) / \mathcal{V}^{\text{BS}}$. "
        r"Approximation linéaire rapide de l'IV-MSE. Standard de marché "
        r"(Cont & Tankov 2004)."
    ),
    (
        r"$(P^{\text{mod}} - P^{\text{mkt}}) / \mathrm{spread}^{\text{BA}}$. "
        r"Down-weights options with a wide bid-ask. Relevant for SPX and "
        r"crypto."
    ): (
        r"$(P^{\text{mod}} - P^{\text{mkt}}) / \mathrm{spread}^{\text{BA}}$. "
        r"Sous-pondère les options à large spread bid-ask. Pertinent pour SPX "
        r"et crypto."
    ),
    (
        r"$(P^{\text{mod}} - P^{\text{mkt}}) / P^{\text{mkt}}$. "
        r"Scale-invariant, so short and long maturities count equally."
    ): (
        r"$(P^{\text{mod}} - P^{\text{mkt}}) / P^{\text{mkt}}$. "
        r"Invariant d'échelle : maturités courtes et longues pèsent autant."
    ),
    (
        r"Quadratic for $|r| < \delta$, linear beyond. Reduces the "
        r"influence of outliers and stale ticks (Huber 1964, "
        r"Schoutens 2003)."
    ): (
        r"Quadratique pour $|r| < \delta$, linéaire au-delà. Réduit l'influence "
        r"des outliers et cotations obsolètes (Huber 1964, Schoutens 2003)."
    ),
    # ── Plotly chart labels, titles, axes, buttons, empty states ───────────
    "Market": "Marché",
    "Market quote": "Cotation Marché",
    "Market IV quotes": "Cotations IV Marché",
    "Implied Volatility Surface": "Surface d'implied vol",
    "Target vs calibrated surface": "Surface cible vs calibrée",
    "Time to Maturity T (days)": "Maturité T (jours)",
    "Maturity T (days)": "Maturité T (jours)",
    "Implied Volatility σ (%)": "Implied vol σ (%)",
    "All maturities": "Toutes les maturités",
    "Maturities": "Maturités",
    "Fits": "Fits",
    "▶  Play": "▶  Lecture",
    "▶  Replay": "▶  Rejouer",
    "❚❚  Pause": "❚❚  Pause",
    "snapshot: ": "snapshot : ",
    "snapshot": "snapshot",
    "iter: ": "iter : ",
    "Synthetic price path": "Trajectoire de prix synthétique",
    "Return distribution": "Distribution des rendements",
    "price": "prix",
    "returns": "rendements",
    "Time step t (index)": "Pas de temps t (indice)",
    "Time Step t  (observation index)": "Pas de temps t  (indice d'observation)",
    "Underlying price Sₜ (level)": "Prix du sous-jacent Sₜ (niveau)",
    "Daily log-return rₜ = ln(Sₜ / Sₜ₋₁)": "Log-return journalier rₜ = ln(Sₜ / Sₜ₋₁)",
    "Frequency (observation count)": "Fréquence (nombre d'observations)",
    "No animation frames available — calibration may have failed.": (
        "Aucune image d'animation disponible — la calibration a peut-être échoué."
    ),
    "Run a calibration to see the convergence trace.": (
        "Lancez une calibration pour voir la courbe de convergence."
    ),
    "Run a calibration to see the fit anatomy.": (
        "Lancez une calibration pour voir l'anatomie du fit."
    ),
    "No iteration history available.": "Aucun historique d'itérations disponible.",
    "No multi-start history captured for this run.": (
        "Aucun historique multi-start enregistré pour ce run."
    ),
    "Objective Evaluation Count": "Nombre d'évaluations de l'objectif",
    "Objective  ½‖r‖²": "Objectif  ½‖r‖²",
    "Objective  ½‖r‖²  (log scale)": "Objectif  ½‖r‖²  (échelle log)",
    "Objective  ½‖r‖²  (linear)": "Objectif  ½‖r‖²  (linéaire)",
    "Loss  (log scale)": "Loss  (échelle log)",
    "Loss  (linear)": "Loss  (linéaire)",
    "log scale": "échelle log",
    "linear": "linéaire",
    "evaluation": "évaluation",
    "best so far": "meilleur point",
    "Multi-start convergence  ·  best-so-far per restart": (
        "Convergence multi-start  ·  meilleur point par restart"
    ),
    "Fit anatomy  ·  loss + parameter roles": (
        "Anatomie du fit  ·  loss + rôle des paramètres"
    ),
    "Fit anatomy  ·  loss + parameter roles  ·  red dashed line = true value": (
        "Anatomie du fit  ·  loss + rôle des paramètres  ·  tirets rouges = vraie valeur"
    ),
    "Parameter trajectories  ·  every selected run superimposed": (
        "Trajectoires des paramètres  ·  tous les runs sélectionnés superposés"
    ),
    "Parameter trajectories  ·  every selected run superimposed  ·  red dashed line = true value": (
        "Trajectoires des paramètres  ·  tous les runs sélectionnés superposés  ·  tirets rouges = vraie valeur"
    ),
    # Simulation registry parameter display names (fit anatomy subplot titles)
    "Volatility (σ)": "Volatilité (σ)",
    "Initial Variance (V₀)": "Variance initiale (V₀)",
    "Mean Reversion (κ)": "Retour à la moyenne (κ)",
    "Long-Run Variance (σ²)": "Variance long terme (σ²)",
    "Vol of Vol (α)": "Vol-of-vol (α)",
    "Correlation (ρ)": "Corrélation (ρ)",
    "Diffusion Vol (σ)": "Vol de diffusion (σ)",
    "Jump Intensity (λ)": "Intensité de sauts (λ)",
    "Mean Jump Size (α_J)": "Taille moyenne des sauts (α_J)",
    "Jump Vol (σ_J)": "Vol des sauts (σ_J)",
    "Initial Vol (σ₀)": "Vol initiale (σ₀)",
    "Constant (ω)": "Constante (ω)",
    "ARCH Coef (α)": "Coef. ARCH (α)",
    "GARCH Coef (β)": "Coef. GARCH (β)",
    "Leverage (γ)": "Levier (γ)",
    "Asymmetry (γ)": "Asymétrie (γ)",
    # Landscape chart
    "Feller boundary  2κθ = α²": "Frontière de Feller  2κθ = α²",
    "Feller boundary": "Frontière de Feller",
    "stationarity boundary": "frontière de stationnarité",
    "stationarity boundary  α + β = 1": "frontière de stationnarité  α + β = 1",
    "stationarity boundary  β + α(1+γ²) = 1": "frontière de stationnarité  β + α(1+γ²) = 1",
    "stationarity boundary  α + β + γ/2 = 1": "frontière de stationnarité  α + β + γ/2 = 1",
    "stationarity boundary  β + αγ² = 1": "frontière de stationnarité  β + αγ² = 1",
    "multi-start endpoints": "points d'arrivée multi-start",
    "multi-start endpoint": "point d'arrivée multi-start",
    "ground truth": "vérité terrain",
    "initial guess (x₀)": "point initial (x₀)",
    "loss surface": "surface de loss",
    "truth → surface": "vérité → surface",
    "truth dropline": "ligne de rappel vérité",
    "gap between the truth's exact slice loss and the drawn surface": (
        "écart entre la loss exacte de la vérité sur la coupe et la surface tracée"
    ),
    # Diagnostics & returns diagnostics charts
    "No residuals available for this run.": "Aucun résidu disponible pour ce run.",
    "Model − Market<br>(price units)": "Modèle − Marché<br>(unités de prix)",
    "Residual heatmap  ·  model − market price": (
        "Heatmap des résidus  ·  prix modèle − marché"
    ),
    "No covariance available for this run.": "Aucune covariance disponible pour ce run.",
    "Parameter correlation  ·  large |ρ| → identifiability issue": (
        "Corrélation des paramètres  ·  |ρ| élevé → problème d'identifiabilité"
    ),
    "Not enough residuals for a QQ-plot.": "Pas assez de résidus pour un QQ-plot.",
    "Not enough standardised residuals for a QQ-plot.": (
        "Pas assez de résidus standardisés pour un QQ-plot."
    ),
    "empirical": "empirique",
    "QQ-plot  ·  standardised residuals vs N(0, 1)": (
        "QQ-plot  ·  résidus standardisés vs N(0, 1)"
    ),
    "QQ-plot · standardised residuals z_t = r_t / σ_t vs N(0, 1)": (
        "QQ-plot · résidus standardisés z_t = r_t / σ_t vs N(0, 1)"
    ),
    "Theoretical Quantiles  N(0, 1)": "Quantiles théoriques  N(0, 1)",
    "Empirical Quantiles  (standardised residuals)": (
        "Quantiles empiriques  (résidus standardisés)"
    ),
    "Empirical Quantiles  zₜ = rₜ / σₜ": "Quantiles empiriques  zₜ = rₜ / σₜ",
    "Conditional volatility · model-implied σ_t over the sample": (
        "Volatilité conditionnelle · σ_t implicite du modèle sur l'échantillon"
    ),
    "Log-Return rₜ (%)": "Log-return rₜ (%)",
    "Conditional Volatility σₜ  (annualised, %)": (
        "Volatilité conditionnelle σₜ  (annualisée, %)"
    ),
    "log-returns (%)": "log-returns (%)",
    "σ_t (annualised, %)": "σ_t (annualisée, %)",
    (
        "ACF of squared standardised residuals · "
        "bars outside ±2/√T (dotted) → remaining ARCH effect"
    ): (
        "ACF des résidus standardisés au carré · "
        "barres hors ±2/√T (pointillés) → effet ARCH résiduel"
    ),
    "Lag k  (observations)": "Retard k  (observations)",
    "Autocorrelation  ρ(z²ₜ, z²ₜ₋ₖ)": "Autocorrélation  ρ(z²ₜ, z²ₜ₋ₖ)",
    # Comparison charts
    "Wall-clock Time (seconds)": "Temps réel (secondes)",
    "Pricing RMSE ($) (log scale)": "RMSE de pricing ($) (échelle log)",
    "Pricing RMSE ($)": "RMSE de pricing ($)",
    "Objective loss (NLL) (log scale)": "Loss objectif (NLL) (échelle log)",
    "Objective loss (NLL)": "Loss objectif (NLL)",
    "Model Parameter": "Paramètre du modèle",
    "Relative Recovery Error (%, log)": "Erreur relative de recouvrement (%, log)",
    # Solver gallery concept charts
    "optimum (1, 1)": "optimum (1, 1)",
    "trajectory": "trajectoire",
    "LM-JAX · Levenberg-Marquardt (trust-region Gauss-Newton)": (
        "LM-JAX · Levenberg-Marquardt (Gauss-Newton à région de confiance)"
    ),
    (
        "Locally quadratic model + adaptive trust radius. Fastest convergence "
        "when residuals are smooth and a Jacobian is available."
    ): (
        "Modèle localement quadratique + rayon de confiance adaptatif. "
        "Convergence la plus rapide quand les résidus sont lisses avec Jacobian."
    ),
    "DE · Differential Evolution": "DE · Differential Evolution",
    (
        "Population-based stochastic search. Robust against local minima at "
        "the cost of ~10× more function evaluations than LM."
    ): (
        "Recherche stochastique par population. Robuste aux minima locaux, "
        "au prix de ~10× plus d'évaluations que LM."
    ),
    "NM · Nelder-Mead simplex": "NM · Simplexe de Nelder-Mead",
    (
        "Derivative-free reflections, expansions, contractions of a triangle. "
        "Intuitive geometry but slow on problems with > 5 parameters."
    ): (
        "Réflexions, expansions et contractions sans dérivées d'un triangle. "
        "Géométrie intuitive mais lent au-delà de 5 paramètres."
    ),
    "L-BFGS-B · quasi-Newton with box bounds": (
        "L-BFGS-B · quasi-Newton avec bornes de boîte"
    ),
    (
        "Approximates the Hessian from gradient history. Default for GARCH "
        "MLE; on surface problems it lacks the residual structure LM exploits."
    ): (
        "Approxime la Hessienne via l'historique des gradients. Défaut pour "
        "GARCH MLE ; sur surfaces, n'exploite pas la structure de résidus de LM."
    ),
}


# ── Dynamic regex patterns (interpolated strings, counters, templates) ────


def _plural_s(n_str: str) -> str:
    return "s" if int(n_str) > 1 else ""


PATTERNS: tuple[tuple[re.Pattern[str], str | Callable[[re.Match[str]], str]], ...] = (
    # Header badge: "2 solvers · ready to inspect"
    (
        re.compile(r"^(\d+) solvers? · ready to inspect$"),
        lambda m: (
            f"{m.group(1)} solver{_plural_s(m.group(1))} · "
            f"prêt{_plural_s(m.group(1))} à inspecter"
        ),
    ),
    # Wing-clamp caption (app.py)
    (
        re.compile(
            r"^Strike grid clamped to −([0-9.]+)σ√T … \+([0-9.]+)σ√T: deeper "
            r"wings price below the numerical floor \(no invertible IV\) and would "
            r"render as gaps\.$"
        ),
        (
            r"Grille de strikes bornée à −\1σ√T … +\2σ√T : les ailes plus profondes "
            r"pricent sous le plancher numérique (IV non inversible) et créeraient des trous."
        ),
    ),
    # Error banners in app.py
    (
        re.compile(
            r"^SPX snapshot contains non-finite quotes: (.+?)\. "
            r"The snapshot is corrupted or the moneyness / DTE filter "
            r"is too aggressive — try widening the range in the sidebar\.$"
        ),
        (
            r"Le snapshot SPX contient des cotations non finies : \1. "
            r"Le snapshot est corrompu ou le filtre moneyness / DTE est trop strict "
            r"— essayez d'élargir la plage dans la barre latérale."
        ),
    ),
    (
        re.compile(r"^Could not load SPX snapshot: (.+)$"),
        r"Impossible de charger le snapshot SPX : \1",
    ),
    (
        re.compile(
            r"^Synthetic surface contains non-finite IV cells: (.+?)\. "
            r"The true parameters likely sit in a pathological region "
            r"\(Feller violation, extreme jump intensity\) — adjust them "
            r"in the sidebar before re-running\.$"
        ),
        (
            r"La surface synthétique contient des cellules d'IV non finies : \1. "
            r"Les vrais paramètres se trouvent probablement dans une zone pathologique "
            r"(violation de Feller, intensité de sauts extrême) — ajustez-les dans la "
            r"barre latérale avant de relancer."
        ),
    ),
    (
        re.compile(
            r"^Could not generate synthetic surface for `([^`]+)`: (.+?)\. "
            r"Try adjusting the true parameters or surface bounds in the sidebar\.$"
        ),
        (
            r"Impossible de générer la surface synthétique pour `\1` : \2. "
            r"Ajustez les vrais paramètres ou les bornes de la surface dans la barre latérale."
        ),
    ),
    (
        re.compile(
            r"^Synthetic returns series contains non-finite values: (.+?)\. "
            r"The GARCH parameters likely violate stationarity \(α \+ β ≥ 1\) "
            r"— adjust them in the sidebar before re-running\.$"
        ),
        (
            r"La série synthétique de rendements contient des valeurs non finies : \1. "
            r"Les paramètres GARCH violent probablement la stationnarité (α + β ≥ 1) "
            r"— ajustez-les dans la barre latérale avant de relancer."
        ),
    ),
    (
        re.compile(
            r"^Could not generate synthetic returns for `([^`]+)`: (.+?)\. "
            r"Try adjusting the GARCH parameters in the sidebar\.$"
        ),
        (
            r"Impossible de générer les rendements synthétiques pour `\1` : \2. "
            r"Ajustez les paramètres GARCH dans la barre latérale."
        ),
    ),
    # render_tab_safe error boundary (_helpers.py)
    (
        re.compile(
            r"^The (.+?) tab hit an error and was skipped: (.+?)\. "
            r"The other tabs are unaffected — adjust the sidebar or re-run to recover\.$"
        ),
        (
            r"L'onglet \1 a rencontré une erreur et a été ignoré : \2. "
            r"Les autres onglets ne sont pas affectés — ajustez la barre latérale ou relancez."
        ),
    ),
    # Sidebar warnings & captions
    (
        re.compile(r"^No candidate selected → defaulted to (.+)\.$"),
        r"Aucun candidat sélectionné → valeur par défaut : \1.",
    ),
    (
        re.compile(r"^No solver selected → defaulted to (.+)\.$"),
        r"Aucun solver sélectionné → valeur par défaut : \1.",
    ),
    (
        re.compile(r"^No objective selected → falling back to (.+)\.$"),
        r"Aucun objectif sélectionné → repli sur \1.",
    ),
    (
        re.compile(
            r"^Closed-form \(no solver\): (.+?) — calibrated by "
            r"direct inversion, not by the solvers below\.$"
        ),
        (
            r"Forme fermée (sans solver) : \1 — calibré par inversion directe, "
            r"pas par les solvers ci-dessous."
        ),
    ),
    (
        re.compile(
            r"^ℹ️\s+Solvers not shared across all candidates are hidden: (.+)\.$"
        ),
        r"ℹ️  Les solvers non communs à tous les candidats sont masqués : \1.",
    ),
    (
        re.compile(
            r"^Feller violated: 2κθ − α² = ([-0-9.]+) < 0 — soft penalty active\.$"
        ),
        r"Feller violée : 2κθ − α² = \1 < 0 — pénalité soft active.",
    ),
    (
        re.compile(
            r"^Stationarity violated: β \+ αγ² = ([-0-9.]+) ≥ 1 — "
            r"finite-maturity prices still valid \(soft penalty active\)\.$"
        ),
        (
            r"Stationnarité violée : β + αγ² = \1 ≥ 1 — "
            r"les prix à maturité finie restent valides (pénalité soft active)."
        ),
    ),
    (
        re.compile(
            r"^Stationarity violated: (.+?) = ([-0-9.]+) ≥ 1\. "
            r"The variance recursion would diverge — the run button is disabled\.$"
        ),
        (
            r"Stationnarité violée : \1 = \2 ≥ 1. "
            r"La récurrence de variance divergerait — le bouton de lancement est désactivé."
        ),
    ),
    # Search space per-model expander & warnings
    (
        re.compile(r"^(.+?) bounds$"),
        r"Bornes \1",
    ),
    (
        re.compile(r"^(.+?): min ≥ max → using the full admissible range\.$"),
        r"\1 : min ≥ max → utilisation de la plage admissible complète.",
    ),
    (
        re.compile(
            r"^(.+?) · (.+?): true value ([^\s]+) lies outside the search box "
            r"\[([^\]]+)\] — recovery is impossible\.$"
        ),
        (
            r"\1 · \2 : la vraie valeur \3 se situe hors de la boîte de recherche "
            r"[\4] — le recouvrement est impossible."
        ),
    ),
    # Equations panel inner tabs & headers
    (re.compile(r"^🧪 Candidates \((\d+)\)$"), r"🧪 Candidats (\1)"),
    (re.compile(r"^🛠 Optimizers \((\d+)\)$"), r"🛠 Optimizers (\1)"),
    (re.compile(r"^🎯 Objectives \((\d+)\)$"), r"🎯 Objectifs (\1)"),
    (
        re.compile(r"^No pedagogical material registered for solver `([^`]+)`\.$"),
        r"Aucun contenu pédagogique enregistré pour le solver `\1`.",
    ),
    (
        re.compile(
            r"^\*\*Active triangles\*\*\. (.+?) = \*\*(\d+) runs?\*\*\. "
            r"Each one minimises the chosen objective \$L\(\\theta\)\$ over the "
            r"candidate's parameters using the chosen solver\.$"
        ),
        lambda m: (
            f"**Triangles actifs**. {m.group(1)} = **{m.group(2)} "
            f"run{_plural_s(m.group(2))}**. Chacun minimise l'objectif choisi "
            r"$L(\theta)$ sur les paramètres du candidat avec le solver choisi."
        ),
    ),
    (re.compile(r"^📐 Equations · (.+)$"), r"📐 Équations · \1"),
    (
        re.compile(r"^Parameter cheat sheet · (.+)$"),
        r"Aide-mémoire des paramètres · \1",
    ),
    # Header badge dynamic count (models · solvers · runs)
    (
        re.compile(r"^(\d+) models? · (\d+) solvers? · (\d+) runs?$"),
        lambda m: (
            f"{m.group(1)} modèle{_plural_s(m.group(1))} · "
            f"{m.group(2)} solver{_plural_s(m.group(2))} · "
            f"{m.group(3)} run{_plural_s(m.group(3))}"
        ),
    ),
    # Live progress dynamic strings
    (
        re.compile(
            r"^Calibrating (\d+) model\(s\) × (\d+) solver\(s\) × (\d+) objective\(s\) = (\d+) runs…$"
        ),
        r"Calibration de \1 modèle(s) × \2 solver(s) × \3 objectif(s) = \4 runs…",
    ),
    (
        re.compile(r"^Calibration complete · (\d+) run\(s\) finished$"),
        r"Calibration terminée · \1 run(s) achevé(s)",
    ),
    (
        re.compile(r"^⊘\s+(.+?) not supported for (.+?) — skipped\.$"),
        r"⊘  \1 non supporté pour \2 — ignoré.",
    ),
    (
        re.compile(r"^Solver (.+?) \((.+?)\) failed: (.+)$"),
        r"Échec du solver \1 (\2) : \3",
    ),
    (
        re.compile(r"^✓ (.+?) done in ([0-9.]+)s · (.+)$"),
        r"✓ \1 terminé en \2 s · \3",
    ),
    (
        re.compile(r"^restart (\d+)/(\d+) · (\d+) evals · ([0-9.]+)s$"),
        r"restart \1/\2 · \3 évals · \4 s",
    ),
    (
        re.compile(r"^(\d+) evals · ([0-9.]+)s$"),
        r"\1 évals · \2 s",
    ),
    # Custom model editor dynamic strings
    (
        re.compile(r"^Active custom model: \*\*(.+?)\*\* · engines: (.+)$"),
        r"Modèle custom actif : **\1** · moteurs : \2",
    ),
    (
        re.compile(r"^Model \*\*(.+?)\*\* registered — calibrate it below\.$"),
        r"Modèle **\1** enregistré — calibrez-le ci-dessous.",
    ),
    (
        re.compile(
            r"^\*\*(.+?)\*\* is registered\. It now appears in the sidebar under "
            r"\*\*🧬 Generator\*\* and \*\*🎯 Candidate Models\*\* \(surface family\)\. "
            r"Select it there and press \*\*▶ Run calibration\*\* to fit it — results "
            r"show up in the Live, Diagnostics and Compare & Restarts tabs like any "
            r"built-in model\.$"
        ),
        (
            r"**\1** est enregistré. Il apparaît maintenant dans la barre latérale sous "
            r"**🧬 Générateur** et **🎯 Modèles candidats** (famille Surface). "
            r"Sélectionnez-le et cliquez sur **▶ Lancer la calibration** — les résultats "
            r"s'affichent dans Calibration live, Diagnostics et Comparaison & Restarts "
            r"comme pour tout modèle intégré."
        ),
    ),
    # Setup tab dynamic strings
    (
        re.compile(
            r"^Snapshot: \*\*(.+?)\*\* · (\d+) raw quotes · (\d+) dropped after filtering$"
        ),
        r"Snapshot : **\1** · \2 cotations brutes · \3 filtrées",
    ),
    (
        re.compile(r"^IV smiles · (\d+) maturities \(in days\)$"),
        r"Smiles d'IV · \1 maturités (en jours)",
    ),
    (
        re.compile(
            r"^Animating \*\*(.+?)\*\* — every selected variation \(solver / objective\) "
            r"is overlaid: each morphing 3D surface and its parameter paths share a "
            r"colour, and the legend toggles a variation on or off\. Drag to rotate\.$"
        ),
        (
            r"Animation de **\1** — chaque variante sélectionnée (solver / objectif) "
            r"est superposée : chaque surface 3D et ses trajectoires de paramètres "
            r"partagent une couleur, et la légende permet d'afficher/masquer une variante. "
            r"Glissez pour faire pivoter."
        ),
    ),
    (
        re.compile(r"^Variations to overlay — (.+)$"),
        r"Variantes à superposer — \1",
    ),
    (
        re.compile(
            r"^Overlaying (\d+) series — charts get hard to read past (\d+)\. "
            r"Deselect some above to declutter\.$"
        ),
        (
            r"\1 séries superposées — les graphiques deviennent chargés au-delà de \2. "
            r"Désélectionnez-en ci-dessus pour alléger la vue."
        ),
    ),
    # Landscape tab dynamic strings
    (
        re.compile(r"^Landscape unavailable for (.+?): (.+)$"),
        r"Loss landscape indisponible pour \1 : \2",
    ),
    (
        re.compile(
            r"^🎲 Monte-Carlo pricing at every cell \(([0-9,]+) paths, fixed seed → "
            r"common random numbers keep the surface smooth and deterministic; the "
            r"calibrator used ([0-9,]+) paths\)\. The loss \*level\* therefore differs "
            r"from the solver's objective value — the diagnostics card below shows both, "
            r"labelled; the basin shape does not move\.$"
        ),
        (
            r"🎲 Pricing Monte-Carlo à chaque cellule (\1 trajectoires, seed fixe → "
            r"les nombres aléatoires communs gardent la surface lisse et déterministe ; "
            r"le calibrateur a utilisé \2 trajectoires). Le *niveau* de loss diffère donc "
            r"de l'objectif du solver — la carte de diagnostics ci-dessous affiche les deux ; "
            r"la forme du bassin ne bouge pas."
        ),
    ),
    (
        re.compile(r"^Evaluating (\d+) loss surface\(s\) × (\d+) configurations…$"),
        r"Évaluation de \1 surface(s) de loss × \2 configurations…",
    ),
    (
        re.compile(
            r"^Ground-truth height = loss at \(true ([^,]+), true ([^)]+)\) with the "
            r"remaining parameters frozen at the \*\*fit\*\* — a point on this slice, "
            r"not the loss of the full true vector \(≈ 0\)\. The valley floor passes "
            r"through the fit, so the truth sits up the wall unless the fit recovered "
            r"every parameter; the dotted dropline measures that gap \(markers also "
            r"carry a small constant anti-clipping lift\)\.$"
        ),
        (
            r"Hauteur vérité terrain = loss en (vrai \1, vrai \2) avec les autres "
            r"paramètres figés au **fit** — un point sur cette coupe, pas la loss du "
            r"vrai vecteur complet (≈ 0). Le fond de vallée passe par le fit, donc la "
            r"vérité se situe sur le flanc sauf recouvrement parfait ; la ligne pointillée "
            r"mesure cet écart (les marqueurs ont aussi un léger décalage vertical anti-clipping)."
        ),
    ),
    (
        re.compile(
            r"^ℹ️ (.+?) converged right at the seed\. On synthetic surfaces "
            r"the ATM-IV-derived x₀ already sits inside the basin, so the "
            r"trajectory spans less than 1% of the window and hides under "
            r"the x₀ marker\. Change the true parameters in the sidebar to "
            r"displace the optimum and watch the path stretch out\.$"
        ),
        (
            r"ℹ️ \1 a convergé dès le point initial. Sur surface synthétique, "
            r"le x₀ issu de l'IV ATM se trouve déjà dans le bassin, la trajectoire "
            r"couvre moins de 1 % de la fenêtre et se cache sous le marqueur x₀. "
            r"Modifiez les vrais paramètres dans la barre latérale pour déplacer "
            r"l'optimum et voir la trajectoire s'étirer."
        ),
    ),
    (re.compile(r"^(.+?) optimum$"), r"Optimum \1"),
    (
        re.compile(
            r"^⚠ (\d+) trajectory point\(s\) fall outside the slice window — "
            r"toggle \*\*Full spec range\*\* above to widen the view\.$"
        ),
        (
            r"⚠ \1 point(s) de trajectoire sort(ent) de la fenêtre — activez "
            r"**Plage complète** ci-dessus pour élargir la vue."
        ),
    ),
    (
        re.compile(
            r"^Legend: 🟢 ground truth \(green star in 2-D, diamond in 3-D\) · "
            r"⬤ initial guess x₀ \(dark circle, white ring\) · "
            r"solver-coloured trajectory · 🩷 pink multi-start endpoints \(LM-JAX\) · "
            r"⚪ Feller \(dotted\) / stationarity \(dashed\) boundary\.\s+"
            r"Trajectories overlaid: (.+)\.$"
        ),
        (
            r"Légende : 🟢 vérité terrain (étoile verte 2D, losange 3D) · "
            r"⬤ point initial x₀ (cercle foncé, contour blanc) · "
            r"trajectoire colorée par solver · 🩷 points d'arrivée multi-start (LM-JAX) · "
            r"⚪ frontière Feller (pointillés) / stationnarité (tirets).  "
            r"Trajectoires superposées : \1."
        ),
    ),
    (
        re.compile(
            r"^\*\*⚠ This is a 2-D slice of a high-dimensional objective\.\*\* The "
            r"contour shows the loss with hidden parameters frozen at (.+?)\. "
            r"Solver trajectories pass through \*different\* hidden-param values "
            r"along the way, so the true loss at a trajectory point is generally "
            r"lower than what the contour reads at the same \(x, y\) location\.$"
        ),
        (
            r"**⚠ Ceci est une coupe 2D d'un objectif en grande dimension.** Les "
            r"contours montrent la loss avec les paramètres cachés figés à \1. "
            r"Les trajectoires des solvers traversent *d'autres* valeurs des paramètres "
            r"cachés, la vraie loss le long du chemin est donc généralement plus basse "
            r"que celle lue sur la coupe au même point (x, y)."
        ),
    ),
    (
        re.compile(
            r"^Slice anchored at the \*\*(.+?)\*\* estimated point\.(.*) "
            r"Toggle \*\*Center on solver optimum\*\* is implicit here — the "
            r"hidden parameters and zoom window are derived from (.+?)'s fit\.$"
        ),
        (
            r"Coupe ancrée sur le point estimé par **\1**.\2 "
            r"Le centrage sur l'optimum est implicite ici — les paramètres cachés et "
            r"la fenêtre de zoom proviennent du fit de \3."
        ),
    ),
    # Diagnostics tab dynamic strings
    (
        re.compile(
            r"^Forward map only — the GARCH was estimated by \*\*maximum likelihood on "
            r"returns\*\* \(under P\), then its European options are priced under Q by "
            r"Monte-Carlo \(Duan 1995 LRNVR; assumed risk-free r = ([^,]+), market "
            r"price of risk λ = 0\)\. This is the \*same\* IV-surface view the "
            r"surface-family models show — not a fit to option quotes\.$"
        ),
        (
            r"Projection directe uniquement — le GARCH a été estimé par **maximum de "
            r"vraisemblance sur rendements** (sous P), puis ses options européennes "
            r"sont pricées sous Q par Monte-Carlo (Duan 1995 LRNVR ; taux sans risque "
            r"supposé r = \1, prix du risque λ = 0). Il s'agit de la *même* vue de "
            r"surface IV que les modèles Surface — et non d'un fit sur cotations."
        ),
    ),
    (
        re.compile(
            r"^Showing \*\*(.+?)\*\* \(no synthetic ground truth to overlay\)\.$"
        ),
        r"Affichage de **\1** (aucune vérité terrain synthétique à superposer).",
    ),
    # Comparison tab dynamic strings
    (
        re.compile(r"^Recap · (\d+) model\(s\) × ≤(\d+) solvers = (\d+) runs$"),
        r"Récapitulatif · \1 modèle(s) × ≤\2 solvers = \3 runs",
    ),
    (
        re.compile(r"^Parameter recovery · (.+?) \(generator\)$"),
        r"Recouvrement des paramètres · \1 (générateur)",
    ),
    (
        re.compile(r"^⏱ Calibrated at ([0-9:]+) · data `([^`]+)` · config `([^`]+)`$"),
        r"⏱ Calibré à \1 · données `\2` · config `\3`",
    ),
    (
        re.compile(r"^\*\*(.+?)\*\* · (\d+) restart\(s\)$"),
        r"**\1** · \2 restart(s)",
    ),
    # Plotly chart dynamic titles, hovertemplates, annotations
    (
        re.compile(r"^Loss landscape · \(([^,]+), ([^)]+)\) slice(.*)$"),
        r"Loss landscape · coupe (\1, \2)\3",
    ),
    (
        re.compile(r"^Loss landscape · \(([^,]+), ([^)]+)\) — 3-D view(.*)$"),
        r"Loss landscape · (\1, \2) — vue 3D\3",
    ),
    (
        re.compile(r"(\d+) objectives overlaid"),
        r"\1 objectifs superposés",
    ),
    (
        re.compile(
            r"^Surface fit progression \+ parameter roles  ·  (.+?)  ·  (\d+) frames$"
        ),
        r"Progression du fit + rôle des paramètres  ·  \1  ·  \2 images",
    ),
    (
        re.compile(r"^Surface fit progression  ·  (.+?)  ·  (\d+) frames$"),
        r"Progression du fit de surface  ·  \1  ·  \2 images",
    ),
    (re.compile(r"\b(\d+) models\b"), r"\1 modèles"),
    (re.compile(r"\b(\d+) variations\b"), r"\1 variantes"),
    (re.compile(r"^(\d+) evaluations$"), r"\1 évaluations"),
    (re.compile(r"^(\d+) runs$"), r"\1 runs"),
    (re.compile(r"^(.+?) IV quotes$"), r"Cotations IV \1"),
    (re.compile(r"^(.+?) quote$"), r"Cotation \1"),
    (re.compile(r"^(.+?) IV fit$"), r"Fit IV \1"),
    (re.compile(r"^(.+?) fit$"), r"Fit \1"),
    (re.compile(r"^(.+?) trajectory(.*)$"), r"Trajectoire \1\2"),
    (re.compile(r"^(.+?) \(natural scale\)$"), r"\1 (échelle naturelle)"),
    (re.compile(r"^start (\d+) ★ best$"), r"départ \1 ★ meilleur"),
    (re.compile(r"^start (\d+)$"), r"départ \1"),
    (re.compile(r"^generation (\d+)$"), r"génération \1"),
    (re.compile(r"^step (\d+)$"), r"étape \1"),
    (
        re.compile(
            r"^Need at least (\d+) residuals for a (\d+)-lag ACF — got (\d+)\.$"
        ),
        r"Au moins \1 résidus sont requis pour une ACF à \2 retards — \3 obtenus.",
    ),
    (
        re.compile(
            r"^⚠ (\d+) returns-family run\(s\) not shown on the price axis: (.+)$"
        ),
        r"⚠ \1 run(s) de la famille rendements masqué(s) sur l'axe des prix : \2",
    ),
    (re.compile(r"\+(\d+) more$"), r"+\1 autres"),
    (
        re.compile(r"^log₁₀ (.+?) loss$"),
        r"log₁₀ loss \1",
    ),
    (
        re.compile(r"^(.+?) loss$"),
        r"loss \1",
    ),
    # Termination reason strings (_helpers.py / live.py)
    (
        re.compile(r"stopped by user — best of (\d+) evaluations"),
        r"arrêté par l'utilisateur — meilleur sur \1 évaluations",
    ),
    (
        re.compile(r"\bfailed: "),
        "échec : ",
    ),
    (
        re.compile(r"\*\*(\d+) models?\*\* selected —"),
        lambda m: (
            f"**{m.group(1)} modèle{_plural_s(m.group(1))}** "
            f"sélectionné{_plural_s(m.group(1))} —"
        ),
    ),
    (
        re.compile(r"\b(\d+) evals\b"),
        r"\1 évals",
    ),
    # Maturity labels "T = 30d" -> "T = 30 j"
    (re.compile(r"^T = (\d+)d$"), r"T = \1 j"),
    # Validation test messages (custom_model_service.py)
    (
        re.compile(r"Found class: (\S+)"),
        r"Classe détectée : \1",
    ),
    (
        re.compile(r"(\d+) parameter\(s\) defined"),
        r"\1 paramètre(s) défini(s)",
    ),
    (
        re.compile(r"Entry (\d+) is not a dict\."),
        r"L'entrée \1 n'est pas un dictionnaire.",
    ),
    (
        re.compile(r"Compilation error: "),
        "Erreur de compilation : ",
    ),
    (
        re.compile(r"Failed to instantiate: "),
        "Échec d'instanciation : ",
    ),
    (
        re.compile(r"SDE test failed: "),
        "Échec du test EDS : ",
    ),
    (
        re.compile(r"CF test failed: "),
        "Échec du test de fonction caractéristique : ",
    ),
    (
        re.compile(r"Pricing test failed: "),
        "Échec du test de pricing : ",
    ),
)


# ── Phrase replacements (longest-first, composite strings & prose chunks) ──

PHRASES: tuple[tuple[str, str], ...] = (
    # ── Group helps & hover blurbs (compose_help tooltips) ─────────────────
    (
        (
            "Candidate models are fitted independently against the same market "
            "data — total runs = candidates x solvers. Pick two or more to "
            "compare fit quality and model misspecification. Hover a button for "
            "that model's specifics."
        ),
        (
            "Les modèles candidats sont calibrés indépendamment sur les mêmes données "
            "de marché — nombre total de runs = candidats × solvers. Sélectionnez-en "
            "deux ou plus pour comparer qualité de fit et erreur de spécification."
        ),
    ),
    (
        (
            "The generator's true parameters produce the synthetic ground-truth "
            "data the candidate models are calibrated against; a different "
            "generator demonstrates model misspecification. Hover a button for "
            "that model's specifics."
        ),
        (
            "Les vrais paramètres du générateur produisent les données synthétiques "
            "de référence sur lesquelles les candidats sont calibrés ; choisir un "
            "générateur différent illustre l'erreur de spécification de modèle."
        ),
    ),
    (
        (
            "A solver is the optimisation algorithm that searches for the "
            "parameters minimising the objective. Pick one or more to compare; "
            "each runs on every candidate model. Rule of thumb: LM-JAX for "
            "speed, DE for a global sanity check, NM / L-BFGS-B as scalar "
            "counter-examples. Hover a button for that solver's specifics."
        ),
        (
            "Un solver est l'algorithme d'optimisation qui recherche les paramètres "
            "minimisant l'objectif. Choisissez-en un ou plusieurs pour comparer ; "
            "chacun tourne sur chaque candidat. Règle pratique : LM-JAX pour la "
            "vitesse, DE pour un contrôle global, NM / L-BFGS-B comme références scalaires."
        ),
    ),
    (
        (
            "An objective is the loss that defines what 'a good fit' means. Pick "
            "one or more to compare side-by-side. Price MSE is the safe default; "
            "weighted / relative / Huber variants trade robustness for "
            "liquidity- or scale-awareness. Hover a button for that objective's "
            "specifics."
        ),
        (
            "Un objectif est la fonction de loss qui définit un « bon fit ». "
            "Sélectionnez-en un ou plusieurs pour comparer côte à côte. Price MSE "
            "est le défaut sûr ; les variantes pondérées / relatives / Huber ajustent "
            "le compromis entre robustesse, liquidité et invariance d'échelle."
        ),
    ),
    # MODEL_HOVER
    (
        (
            "Stochastic-volatility model (5 params). Mean-reverting variance "
            "with spot-vol correlation; Feller enforced via a soft penalty."
        ),
        (
            "Modèle à volatilité stochastique (5 param.). Variance à retour à la "
            "moyenne corrélée au spot ; condition de Feller via pénalité soft."
        ),
    ),
    (
        (
            "Jump-diffusion (4 params): Brownian diffusion plus log-normal "
            "Poisson jumps. Tikhonov-regularised."
        ),
        (
            "Jump-diffusion (4 param.) : diffusion brownienne + sauts de Poisson "
            "log-normaux. Régularisé par Tikhonov."
        ),
    ),
    (
        (
            "Heston volatility + Merton jumps (8 params). Fitted with a "
            "3-phase semi-sequential procedure."
        ),
        (
            "Volatilité de Heston + sauts de Merton (8 param.). Calibré par une "
            "procédure semi-séquentielle en 3 phases."
        ),
    ),
    (
        (
            "Risk-neutral GARCH(1,1) with a closed-form CF (5 params). "
            "Calibrates to the option surface like Heston; stationarity β + αγ² "
            "< 1 controllable (off / soft / hard)."
        ),
        (
            "GARCH(1,1) risque-neutre à fonction caractéristique fermée (5 param.). "
            "Se calibre sur la surface d'options comme Heston ; stationnarité "
            "β + αγ² < 1 contrôlable (désactivé / soft / hard)."
        ),
    ),
    (
        (
            "Nonaffine risk-neutral NGARCH (Duan 1995, 5 params). Fits the option "
            "surface by Monte-Carlo — no closed form, slower than affine HN, but "
            "empirically a better fit. Stationarity β + α(1+γ²) < 1 controllable."
        ),
        (
            "NGARCH risque-neutre non affine (Duan 1995, 5 param.). Calibré sur "
            "surface par Monte-Carlo — sans forme fermée, plus lent que HN affine, "
            "mais meilleur fit empirique. Stationnarité β + α(1+γ²) < 1 contrôlable."
        ),
    ),
    (
        (
            "Symmetric risk-neutral GARCH-Q (4 params). MC surface fit; no leverage "
            "→ symmetric smile (no skew). Stationarity β + α < 1 controllable."
        ),
        (
            "GARCH-Q risque-neutre symétrique (4 param.). Fit de surface par MC ; "
            "sans levier → smile symétrique (sans skew). Stationnarité β + α < 1 contrôlable."
        ),
    ),
    (
        (
            "Risk-neutral GJR-GARCH-Q (5 params). MC surface fit; leverage via a "
            "negative-shock indicator → skew. Stationarity β + α + γ/2 < 1 controllable."
        ),
        (
            "GJR-GARCH-Q risque-neutre (5 param.). Fit de surface par MC ; levier par "
            "indicatrice de choc négatif → skew. Stationnarité β + α + γ/2 < 1 contrôlable."
        ),
    ),
    (
        (
            "GARCH(1,1) variance recursion on daily log-returns (3 params). "
            "Maximum-likelihood with an exact JAX gradient."
        ),
        (
            "Récurrence de variance GARCH(1,1) sur log-returns journaliers (3 param.). "
            "Maximum de vraisemblance avec gradient JAX exact."
        ),
    ),
    (
        (
            "Asymmetric GARCH (4 params): a leverage term lets negative "
            "shocks raise variance more than positive ones."
        ),
        (
            "GARCH asymétrique (4 param.) : un terme de levier amplifie l'effet des "
            "chocs négatifs sur la variance par rapport aux chocs positifs."
        ),
    ),
    (
        (
            "GJR-GARCH (4 params): indicator-based leverage term for the "
            "asymmetric variance response."
        ),
        (
            "GJR-GARCH (4 param.) : terme de levier par indicatrice pour la réponse "
            "asymétrique de la variance."
        ),
    ),
    (
        (
            "Black-Scholes constant-vol baseline (1 param). Per-quote IV "
            "inversion, then averaged."
        ),
        (
            "Référence Black-Scholes à vol constante (1 param.). Inversion d'IV "
            "par cotation, puis moyenne."
        ),
    ),
    # SOLVER_HOVER
    (
        (
            "Levenberg-Marquardt with an analytical JAX Jacobian. Fast local "
            "least-squares solver — the production default for option-surface "
            "fits. Needs a residual vector, so it cannot run GARCH MLE."
        ),
        (
            "Levenberg-Marquardt avec Jacobian JAX analytique. Solver local de "
            "moindres carrés rapide — défaut production sur surfaces d'options. "
            "Exige un vecteur de résidus, donc incompatible avec GARCH MLE."
        ),
    ),
    (
        (
            "Differential Evolution: population-based stochastic GLOBAL "
            "solver. Robust against local minima but ~10x slower than LM on "
            "smooth problems."
        ),
        (
            "Differential Evolution : solver GLOBAL stochastique par population. "
            "Robuste aux minima locaux mais ~10× plus lent que LM sur problèmes lisses."
        ),
    ),
    (
        (
            "Nelder-Mead simplex: derivative-free LOCAL solver using "
            "geometric reflections. Intuitive but slow above ~5 parameters."
        ),
        (
            "Simplexe de Nelder-Mead : solver LOCAL sans dérivées par réflexions "
            "géométriques. Intuitif mais lent au-delà de ~5 paramètres."
        ),
    ),
    (
        (
            "Limited-memory BFGS with box bounds: quasi-Newton LOCAL solver "
            "on a scalar objective. Uses the gradient when available; the "
            "default for GARCH MLE."
        ),
        (
            "BFGS à mémoire limitée avec bornes : solver LOCAL quasi-Newton sur "
            "objectif scalaire. Exploite le gradient si disponible ; défaut pour GARCH MLE."
        ),
    ),
    # OBJECTIVE_HOVER
    (
        (
            "Plain price least-squares. Robust and JAX-friendly but "
            "dominated by large at-the-money prices."
        ),
        (
            "Moindres carrés simples sur les prix. Robuste et compatible JAX, "
            "mais dominé par les forts prix ATM."
        ),
    ),
    (
        (
            "Implied-vol least-squares — uniform across moneyness but "
            "inverts IV every evaluation; falls back to vega-weighted under "
            "LM-JAX."
        ),
        (
            "Moindres carrés sur l'implied vol — uniforme en moneyness mais "
            "inverse l'IV à chaque évaluation ; JVP implicite exact sous LM-JAX."
        ),
    ),
    (
        (
            "Price error divided by Black-Scholes vega — a fast IV-MSE proxy "
            "and the industry default."
        ),
        (
            "Erreur de prix divisée par le vega Black-Scholes — proxy rapide "
            "de l'IV-MSE et standard de marché."
        ),
    ),
    (
        (
            "Price error divided by the bid-ask spread — down-weights "
            "illiquid quotes (SPX / crypto)."
        ),
        (
            "Erreur de prix divisée par le spread bid-ask — sous-pondère les "
            "cotations peu liquides (SPX / crypto)."
        ),
    ),
    (
        (
            "Relative price error — scale-invariant, so short and long "
            "maturities count equally."
        ),
        (
            "Erreur relative de prix — invariante d'échelle, donnant le même "
            "poids aux maturités courtes et longues."
        ),
    ),
    (
        (
            "Quadratic for small errors, linear beyond a threshold — robust "
            "to outliers and stale ticks."
        ),
        (
            "Quadratique pour les petites erreurs, linéaire au-delà d'un seuil — "
            "robuste aux outliers et cotations obsolètes."
        ),
    ),
    # ── Model & objective display names (composite headers, legends, pills) ─
    ("AGARCH (Heston-Nandi) (5 params)", "AGARCH (Heston-Nandi) (5 param.)"),
    ("Duan NGARCH (risk-neutral, 5 params)", "Duan NGARCH (risque-neutre, 5 param.)"),
    ("GARCH-Q (risk-neutral, 4 params)", "GARCH-Q (risque-neutre, 4 param.)"),
    ("GJR-GARCH-Q (risk-neutral, 5 params)", "GJR-GARCH-Q (risque-neutre, 5 param.)"),
    ("Merton Jump-Diffusion (4 params)", "Merton Jump-Diffusion (4 param.)"),
    ("Bates SV+Jumps (8 params)", "Bates SV+Sauts (8 param.)"),
    ("Heston (5 params)", "Heston (5 param.)"),
    ("GARCH(1,1) (3 params)", "GARCH(1,1) (3 param.)"),
    ("NGARCH (4 params)", "NGARCH (4 param.)"),
    ("GJR-GARCH (4 params)", "GJR-GARCH (4 param.)"),
    ("GBM Implied-Vol (1 param)", "GBM Implied-Vol (1 param.)"),
    ("Duan NGARCH (risk-neutral)", "Duan NGARCH (risque-neutre)"),
    ("GARCH-Q (risk-neutral)", "GARCH-Q (risque-neutre)"),
    ("GJR-GARCH-Q (risk-neutral)", "GJR-GARCH-Q (risque-neutre)"),
    ("Relative / Log", "Relatif / Log"),
    ("Returns NLL", "NLL rendements"),
    ("Synthetic ground truth", "Vérité terrain synthétique"),
    ("Real SPX market", "Marché SPX réel"),
    ("Real market", "Marché réel"),
    (" · ground-truth dynamics", " · dynamique vérité terrain"),
    (
        " · also the generator (recovery test)",
        " · également générateur (test de recouvrement)",
    ),
    # ── Setup onboarding quickstart card ───────────────────────────────────
    ("**Three-step quickstart**", "**Démarrage rapide en trois étapes**"),
    (
        (
            "**Model family**: Surface · Heston / Merton / Bates / IV-GBM — change in the "
            "sidebar's *Data family* picker."
        ),
        (
            "**Famille de modèles** : Surface · Heston / Merton / Bates / IV-GBM — "
            "modifiable dans la barre latérale."
        ),
    ),
    (
        (
            "**Model family**: Returns · GARCH / NGARCH / GJR-GARCH — change in the "
            "sidebar's *Data family* picker."
        ),
        (
            "**Famille de modèles** : Rendements · GARCH / NGARCH / GJR-GARCH — "
            "modifiable dans la barre latérale."
        ),
    ),
    ("**Candidate models**:", "**Modèles candidats** :"),
    (
        "add more in the sidebar to compare them in one run.",
        "ajoutez-en d'autres dans la barre latérale pour les comparer en un seul run.",
    ),
    (
        "**no model selected** — pick at least one in the sidebar.",
        "**aucun modèle sélectionné** — choisissez-en au moins un dans la barre latérale.",
    ),
    (
        "3. **Click ▶ Run calibration** in the sidebar.",
        "3. **Cliquez sur ▶ Lancer la calibration** dans la barre latérale.",
    ),
    (
        (
            "_The Live, Loss Landscape, Diagnostics and Compare tabs populate "
            "as soon as the first solver finishes._"
        ),
        (
            "_Les onglets Calibration live, Loss Landscape, Diagnostics et Comparaison "
            "se remplissent dès que le premier solver se termine._"
        ),
    ),
    # ── Theory shines & struggles bullets ──────────────────────────────────
    (
        "Smooth IV-surface calibration with analytical residuals",
        "Calibration lisse de surfaces d'IV avec résidus analytiques",
    ),
    (
        "Excellent local accuracy — superlinear convergence near the basin",
        "Excellente précision locale — convergence superlinéaire près du bassin",
    ),
    (
        "JAX Jacobian = noise-free derivatives, cache-friendly",
        "Jacobian JAX = dérivées sans bruit et compilées",
    ),
    (
        "Fastest wall-clock time of the four (typical 20-60 iterations)",
        "Temps réel le plus rapide des quatre (typiquement 20–60 itérations)",
    ),
    (
        "Cannot fit a scalar loss (no GARCH MLE)",
        "Ne peut pas optimiser une loss scalaire (pas de GARCH MLE)",
    ),
    (
        "Sensitive to initial guess — bad start ⇒ local minimum",
        "Sensible au point initial — mauvais départ ⇒ minimum local",
    ),
    (
        "Mildly hostile to discontinuous payoffs or noisy residuals",
        "Peu adapté aux payoffs discontinus ou aux résidus bruités",
    ),
    (
        "Needs a Jacobian or it falls back to slow finite differences",
        "Exige un Jacobian sous peine de basculer en différences finies lentes",
    ),
    (
        "Robust against multimodal / rugged loss landscapes",
        "Robuste aux loss landscapes multimodaux ou accidentés",
    ),
    (
        "Needs no gradient, no residuals — pure black-box loss",
        "Ne requiert ni gradient ni résidus — loss boîte noire pure",
    ),
    (
        "Population diversity sidesteps local minima naturally",
        "La diversité de la population évite naturellement les minima locaux",
    ),
    (
        "Trivially parallel across the population (free speedup)",
        "Trivialement parallélisable sur la population",
    ),
    (
        "Roughly 10× slower than LM-JAX in wall-clock time",
        "Environ 10× plus lent que LM-JAX en temps réel",
    ),
    (
        "Stochastic — two runs with the same seed-free config diverge",
        "Stochastique — deux runs sans seed fixe peuvent diverger",
    ),
    (
        "No formal convergence guarantee; uses heuristic tolerances",
        "Aucune garantie formelle de convergence ; tolérances heuristiques",
    ),
    (
        "Final polish is coarse — chain with a local solver afterwards",
        "Finition grossière — à chaîner avec un solver local ensuite",
    ),
    (
        "Tiny code footprint — no derivatives, no Hessian, no Jacobian",
        "Empreinte minimale — sans dérivées, Hessienne ni Jacobian",
    ),
    (
        "Intuitive geometric behaviour you can literally draw on paper",
        "Comportement géométrique intuitif, facilement traçable sur papier",
    ),
    (
        "Robust to mildly noisy or non-smooth loss surfaces",
        "Robuste aux surfaces de loss légèrement bruitées ou non lisses",
    ),
    (
        "Great pedagogical baseline and sanity-check on harder solvers",
        "Excellente référence pédagogique et contrôle sur les solvers plus complexes",
    ),
    (
        "Slow to converge — many more iterations than gradient methods",
        "Convergence lente — bien plus d'itérations que les méthodes à gradient",
    ),
    (
        "Degenerates badly in > 5–10 parameter dimensions",
        "Dégénère nettement au-delà de 5–10 paramètres",
    ),
    (
        "No global guarantee, no rigorous convergence proof",
        "Aucune garantie globale ni preuve rigoureuse de convergence",
    ),
    (
        "Cannot exploit residual structure (vector loss → scalar collapse)",
        "N'exploite pas la structure de résidus (réduit le vecteur à un scalaire)",
    ),
    (
        "Workhorse default for scalar / MLE objectives (GARCH family)",
        "Standard pour les objectifs scalaires / MLE (famille GARCH)",
    ),
    (
        "Scales gracefully to large parameter dimensions (low memory)",
        "Passe bien à l'échelle en grande dimension (faible mémoire)",
    ),
    (
        "Respects box bounds natively — parameters stay in physical range",
        "Respecte nativement les bornes — les paramètres restent dans leur plage physique",
    ),
    (
        "Fast in practice when gradients are cheap (JAX autodiff)",
        "Rapide en pratique quand les gradients sont peu coûteux (autodiff JAX)",
    ),
    (
        "Still a *local* solver — sensitive to initialisation",
        "Reste un solver *local* — sensible à l'initialisation",
    ),
    (
        "Cannot exploit least-squares structure (LM wins on surfaces)",
        "N'exploite pas la structure moindres carrés (LM l'emporte sur surfaces)",
    ),
    (
        "Needs gradient — finite-difference fallback is slow and noisy",
        "Nécessite un gradient — le repli en différences finies est lent et bruité",
    ),
    (
        "Can stall on flat or pathological landscapes (curvature ill-defined)",
        "Peut stagner sur des paysages plats ou pathologiques (courbure mal définie)",
    ),
    # ── Glossary definitions & special terms (config/formulas.py) ──────────
    (
        (
            "Heston/Bates vol-of-vol (diffusion of the variance process); "
            "in the GARCH family, the ARCH effect — weight of yesterday's squared return."
        ),
        (
            "Vol-of-vol de Heston/Bates (diffusion du processus de variance) ; "
            "dans la famille GARCH, effet ARCH — poids du rendement au carré de la veille."
        ),
    ),
    (
        "Mean of the log-jump distribution (Merton/Bates), J ~ N(α_J, σ_J²).",
        "Moyenne de la distribution des log-sauts (Merton/Bates), J ~ N(α_J, σ_J²).",
    ),
    (
        "GARCH persistence: weight of yesterday's variance on today's variance.",
        "Persistance GARCH : poids de la variance d'hier sur celle d'aujourd'hui.",
    ),
    (
        (
            "Asymmetry / leverage parameter — NGARCH leverage, GJR-GARCH leverage "
            "indicator, and AGARCH (Heston-Nandi) risk-neutral leverage."
        ),
        (
            "Paramètre d'asymétrie / levier — levier NGARCH, indicatrice GJR-GARCH "
            "et levier risque-neutre AGARCH (Heston-Nandi)."
        ),
    ),
    (
        (
            "Generic vector of calibrated parameters — the optimisation variable in L(θ). "
            "Not a model parameter (Heston long-run variance is σ²)."
        ),
        (
            "Vecteur générique des paramètres calibrés — variable d'optimisation dans L(θ). "
            "Ce n'est pas un paramètre spécifique (la variance long terme de Heston est σ²)."
        ),
    ),
    (
        "Heston mean-reversion speed for the variance process.",
        "Vitesse de retour à la moyenne du processus de variance de Heston.",
    ),
    (
        "Jump intensity — expected number of jumps per year (Merton/Bates).",
        "Intensité de sauts — nombre espéré de sauts par an (Merton/Bates).",
    ),
    (
        "Spot-vol correlation between asset and variance Brownian motions.",
        "Corrélation spot-vol entre les browniens du sous-jacent et de la variance.",
    ),
    (
        "Diffusion volatility (Merton, iv_gbm).",
        "Volatilité de diffusion (Merton, iv_gbm).",
    ),
    (
        (
            "Heston/Bates long-run variance — the level the variance reverts to "
            "(square-root = long-run vol)."
        ),
        (
            "Variance long terme de Heston/Bates — niveau vers lequel la variance "
            "revient (racine carrée = vol long terme)."
        ),
    ),
    (
        "Standard deviation of the log-jump distribution (Merton/Bates).",
        "Écart-type de la distribution des log-sauts (Merton/Bates).",
    ),
    (
        "Conditional volatility at time t (GARCH-style filtered).",
        "Volatilité conditionnelle à l'instant t (filtrée par GARCH).",
    ),
    (
        "GARCH intercept term — sets the unconditional variance.",
        "Terme constant GARCH — fixe la variance inconditionnelle.",
    ),
    (
        "Heston initial variance v — square of the short-dated ATM IV.",
        "Variance initiale de Heston v₀ — carré de l'IV ATM court terme.",
    ),
    (
        "Underlying spot price at calibration time.",
        "Prix spot du sous-jacent au moment de la calibration.",
    ),
    (
        "Continuously-compounded risk-free rate.",
        "Taux sans risque composé en continu.",
    ),
    (
        "Continuous dividend yield.",
        "Taux de dividende continu.",
    ),
    (
        "Time to maturity (years).",
        "Temps jusqu'à maturité (années).",
    ),
    (
        "Strike price.",
        "Prix d'exercice (strike).",
    ),
    (
        "Black-Scholes implied volatility — inverted from price quotes.",
        "Implied vol Black-Scholes — inversée à partir des prix cotés.",
    ),
    (
        "Root mean squared error of the model residuals.",
        "Racine de l'erreur quadratique moyenne (RMSE) des résidus du modèle.",
    ),
    (
        "Akaike Information Criterion: 2·k − 2·log L. Lower is better.",
        "Critère d'information d'Akaike : 2·k − 2·log L. Plus bas est meilleur.",
    ),
    (
        "Bayesian Information Criterion: k·log N − 2·log L. Penalises more harshly than AIC.",
        "Critère d'information bayésien : k·log N − 2·log L. Pénalise plus fortement que l'AIC.",
    ),
    (
        "Likelihood Ratio test statistic: 2·(log L_full − log L_nested).",
        "Statistique du test du rapport de vraisemblance (LR) : 2·(log L_complet − log L_imbriqué).",
    ),
    (
        "2κσ² ≥ α² — prevents the Heston variance process from hitting zero.",
        "2κσ² ≥ α² — empêche le processus de variance de Heston d'atteindre zéro.",
    ),
    (
        "Adds (σ − IV_ATM)² to the Merton loss to pin σ near the ATM vol and break the σ/jumps identifiability.",
        "Ajoute (σ − IV_ATM)² à la loss de Merton pour ancrer σ près de la vol ATM et lever l'indétermination σ / sauts.",
    ),
    (
        "Set of solutions that aren't dominated on both speed AND accuracy.",
        "Ensemble des solutions non dominées à la fois en vitesse ET en précision.",
    ),
    ("Feller condition", "Condition de Feller"),
    ("Tikhonov regularisation", "Régularisation de Tikhonov"),
    ("Pareto frontier", "Frontière de Pareto"),
    # ── Parameter cheat-sheet table headers & cells ────────────────────────
    (
        "| Symbol | Name | Typical range | Smile effect |",
        "| Symbole | Nom | Plage typique | Effet sur le smile |",
    ),
    (
        "| Symbol | Name | Typical range | Returns effect |",
        "| Symbole | Nom | Plage typique | Effet sur les rendements |",
    ),
    (
        "front-month ATM level (square-root = ATM σ short-dated)",
        "niveau ATM court terme (racine = σ ATM court terme)",
    ),
    (
        "term-structure curvature; large κ → ATM σ flattens toward √σ²",
        "courbure de la structure par terme ; grand κ → σ ATM s'aplatit vers √σ²",
    ),
    (
        "long-dated ATM level (square-root = ATM σ long-dated)",
        "niveau ATM long terme (racine = σ ATM long terme)",
    ),
    (
        "smile convexity (wings); large α → deeper smile",
        "convexité du smile (ailes) ; grand α → smile plus prononcé",
    ),
    (
        "skew; negative → left wing lifted, equities typical",
        "skew ; négatif → relève l'aile gauche (typique actions)",
    ),
    (
        "ATM level; identified jointly with jumps (Tikhonov anchors it)",
        "niveau ATM ; identifié conjointement avec les sauts (ancré par Tikhonov)",
    ),
    (
        "rate at which jumps occur per year (Poisson)",
        "fréquence annuelle d'occurrence des sauts (Poisson)",
    ),
    (
        "skew direction; negative → left-skewed smile",
        "sens du skew ; négatif → smile incliné à gauche",
    ),
    (
        "smile kurtosis (fat tails); small σ_J → sharp wings",
        "kurtosis du smile (queues épaisses) ; petit σ_J → ailes marquées",
    ),
    (
        "flat smile — fitted as a weighted average of quote-level IV inversions",
        "smile plat — moyenne pondérée des inversions d'IV par cotation",
    ),
    (
        "anchors the unconditional variance; small absolute scale (per-period units)",
        "ancre la variance inconditionnelle ; petite échelle absolue (par période)",
    ),
    (
        "weight of the squared shock — multiplies (z − γ√h)² so it stays tiny",
        "poids du choc au carré — multiplie (z − γ√h)² donc reste très petit",
    ),
    (
        "memory of past variance; closed-form CF holds while β + αγ² < 1",
        "mémoire de la variance passée ; CF fermée valide tant que β + αγ² < 1",
    ),
    (
        "asymmetry shift on the shock; large O(100) because it scales √h",
        "décalage asymétrique du choc ; grand O(100) car il multiplie √h",
    ),
    (
        "seed for the recursion — square is the short-dated front-month variance",
        "initialisation de la récurrence — variance court terme",
    ),
    (
        "long-run per-period variance ≈ ω / (1 − β − α(1+γ²))",
        "variance long terme par période ≈ ω / (1 − β − α(1+γ²))",
    ),
    (
        "weight of the centred squared shock (z − γ)²",
        "poids du choc centré au carré (z − γ)²",
    ),
    (
        "memory of past variance; stationarity requires β + α(1+γ²) < 1",
        "mémoire de la variance passée ; stationnarité exige β + α(1+γ²) < 1",
    ),
    (
        "Duan leverage shift, O(1) here — generates the equity skew",
        "décalage de levier de Duan, O(1) ici — génère le skew actions",
    ),
    (
        "seed for the recursion — short-dated front-month variance",
        "initialisation de la récurrence — variance court terme",
    ),
    (
        "long-run per-period variance ≈ ω / (1 − β − α)",
        "variance long terme par période ≈ ω / (1 − β − α)",
    ),
    ("weight of the squared shock z²", "poids du choc au carré z²"),
    (
        "memory of past variance; stationarity requires β + α < 1",
        "mémoire de la variance passée ; stationnarité exige β + α < 1",
    ),
    (
        "no leverage → smile stays symmetric (no equity skew)",
        "sans levier → le smile reste symétrique (pas de skew actions)",
    ),
    (
        "long-run per-period variance ≈ ω / (1 − β − α − γ/2)",
        "variance long terme par période ≈ ω / (1 − β − α − γ/2)",
    ),
    (
        "weight of the squared shock z² on every observation",
        "poids du choc au carré z² sur chaque observation",
    ),
    (
        "memory of past variance; stationarity requires β + α + γ/2 < 1",
        "mémoire de la variance passée ; stationnarité exige β + α + γ/2 < 1",
    ),
    (
        "extra ARCH on negative shocks only — generates the downward skew",
        "effet ARCH supplémentaire sur chocs négatifs seuls — génère le skew baissier",
    ),
    ("long-run variance ≈ ω / (1 − α − β)", "variance long terme ≈ ω / (1 − α − β)"),
    (
        "short-term shock reaction (yesterday's squared return)",
        "réaction court terme aux chocs (rendement au carré de la veille)",
    ),
    (
        "memory of past variance; α + β → 1 ⇒ near-IGARCH",
        "mémoire de la variance passée ; α + β → 1 ⇒ quasi-IGARCH",
    ),
    (
        "negative-return amplification; equity γ > 0 typical",
        "amplification des rendements négatifs ; typiquement γ > 0 sur actions",
    ),
    (
        "extra ARCH effect on **negative** shocks only",
        "effet ARCH supplémentaire sur les chocs **négatifs** uniquement",
    ),
    ("variance intercept (per period)", "constante de variance (par période)"),
    ("initial variance (per period)", "variance initiale (par période)"),
    ("ARCH coefficient (symmetric)", "coefficient ARCH (symétrique)"),
    ("risk-neutral asymmetry γ\\* = γ + λ", "asymétrie risque-neutre γ\\* = γ + λ"),
    ("risk-neutral leverage indicator", "indicatrice de levier risque-neutre"),
    ("risk-neutral leverage", "levier risque-neutre"),
    ("mean-reversion speed", "vitesse de retour à la moyenne"),
    ("spot-vol correlation", "corrélation spot-vol"),
    ("long-run variance", "variance long terme"),
    ("initial variance", "variance initiale"),
    ("ARCH coefficient", "coefficient ARCH"),
    ("GARCH persistence", "persistance GARCH"),
    ("Black-Scholes vol", "vol Black-Scholes"),
    ("diffusion vol", "vol de diffusion"),
    ("jump intensity", "intensité de sauts"),
    ("mean log-jump", "moyenne des log-sauts"),
    ("jump std-dev", "écart-type des sauts"),
    ("leverage / asymmetry", "levier / asymétrie"),
    ("leverage indicator", "indicatrice de levier"),
    ("ARCH effect", "effet ARCH"),
    ("as Heston", "comme Heston"),
    ("as Merton", "comme Merton"),
    ("as GARCH", "comme GARCH"),
    # ── Miscellaneous safe phrases (composite tooltips, captions, cards) ───
    ("**Active triangles**.", "**Triangles actifs**."),
    ("Each one minimises the chosen objective", "Chacun minimise l'objectif choisi"),
    (
        "over the candidate's parameters using the chosen solver.",
        "sur les paramètres du candidat avec le solver choisi.",
    ),
    (" *(best-so-far — solver was stopped)*", " *(meilleur point — solver arrêté)*"),
    (" · solver objective ", " · objectif solver "),
    ("snapshots dropped (UI throttled)", "snapshots ignorés (limite UI)"),
    ("RMSE price = ", "RMSE prix = "),
    ("MLE done", "MLE terminé"),
    ("none selected", "aucune sélectionnée"),
    (
        "did not converge (max evaluations reached?)",
        "non convergé (max évaluations atteint ?)",
    ),
    ("converged", "convergé"),
    ("well-conditioned", "bien conditionné"),
    ("moderately elongated", "modérément allongé"),
    ("highly elongated", "très allongé"),
    ("ω (variance intercept)", "ω (constante de variance)"),
    ("h₀ (initial variance)", "h₀ (variance initiale)"),
    ("α (ARCH effect)", "α (effet ARCH)"),
    ("ω (intercept)", "ω (constante)"),
    ("candidates", "candidats"),
    ("candidate", "candidat"),
    ("objectives", "objectifs"),
    ("objective", "objectif"),
    (":green[PASS]", ":green[OK]"),
    (":red[FAIL]", ":red[ÉCHEC]"),
    (
        "register a custom model in the 🧪 Custom Model tab first.",
        "enregistrez d'abord un modèle custom dans l'onglet 🧪 Modèle custom.",
    ),
    (
        "Need ≥ 2 parameters to render a 2-D slice.",
        "Au moins 2 paramètres sont requis pour tracer une coupe 2D.",
    ),
    # Multi-model MODEL_DESCRIPTIONS fragments (when joined with "---" in Setup)
    (
        "Heston (1993) stochastic-volatility model. Five parameters:",
        "Modèle à volatilité stochastique de Heston (1993). Cinq paramètres :",
    ),
    ("(initial variance),", "(variance initiale),"),
    ("(mean-reversion speed),", "(vitesse de retour à la moyenne),"),
    ("(long-run variance),", "(variance long terme),"),
    (
        "(spot-vol correlation). The Feller condition",
        "(corrélation spot-vol). La condition de Feller",
    ),
    (
        "is enforced via a soft penalty during calibration.",
        "est contrôlée via une pénalité soft durant la calibration.",
    ),
    (
        "Merton (1976) jump-diffusion model. Combines a Brownian diffusion (volatility",
        "Modèle jump-diffusion de Merton (1976). Combine une diffusion brownienne (volatilité",
    ),
    (
        ") with a compound-Poisson jump process (intensity",
        ") et un processus de sauts de Poisson composé (intensité",
    ),
    (", log-normal sizes with mean", ", tailles log-normales de moyenne"),
    ("and std", "et d'écart-type"),
    ("). Tikhonov regularisation pulls", "). La régularisation de Tikhonov ancre"),
    (
        "toward the ATM IV to lift the diffusion / jump identifiability issue.",
        "près de l'IV ATM pour lever l'indétermination diffusion / sauts.",
    ),
    (
        (
            "Bates (1996) = Heston stochastic vol + Merton compound-Poisson "
            "jumps. Eight parameters jointly calibrated via a 3-phase "
            "semi-sequential procedure (Heston warm-up, then jumps-only, "
            "then joint LM) to dodge the high-dimensional local minima."
        ),
        (
            "Bates (1996) = volatilité stochastique de Heston + sauts de Poisson "
            "composés de Merton. Huit paramètres calibrés conjointement via une "
            "procédure semi-séquentielle en 3 phases (warm-up Heston, puis sauts seuls, "
            "puis LM conjoint) afin d'éviter les minima locaux en haute dimension."
        ),
    ),
    # Custom model validation test names / messages
    ("Code compiled successfully", "Code compilé avec succès"),
    ("Class Discovery", "Détection de classe"),
    ("Instantiation", "Instanciation"),
    ("Interface Compliance", "Conformité d'interface"),
    ("Characteristic function passed all checks", "Fonction caractéristique validée"),
    ("SDE Test", "Test EDS"),
    ("CF Test", "Test CF"),
    ("Pricing Test", "Test de pricing"),
    ("Compilation", "Compilation"),
    (
        "min_value / max_value / step / default must be finite numbers",
        "min_value / max_value / step / default doivent être des nombres finis",
    ),
    # Hovertemplate fragments
    ("residual=", "résidu="),
    ("(price units)", "(unités de prix)"),
    ("elapsed ", "durée "),
    ("empirical", "empirique"),
    ("theory", "théorique"),
    ("loss:", "loss :"),
)


CALIBRATION_EN_TO_FR = Translator(
    target_lang="fr",
    exact=EXACT,
    patterns=PATTERNS,
    phrases=PHRASES,
)

__all__ = ["CALIBRATION_EN_TO_FR"]

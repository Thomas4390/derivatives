"""
Per-model parameter specifications
====================================

Single source of truth for each model's calibratable parameters: name,
display label, range (lo/hi), default true-value, formatting.  Used by
the sidebar's "True Parameters" panel to render model-specific sliders.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from config.constants import GARCH_FAMILY


@dataclass(frozen=True)
class ParamSpec:
    name: str
    label: str
    lo: float
    hi: float
    default: float
    step: float
    fmt: str
    description: str = ""
    # SI-style unit hint appended to the slider label as "[units]" when
    # populated. Left blank for dimensionless quantities and for params
    # whose meaning is already obvious from the symbol (e.g. ρ, log-jump
    # statistics) — adding "[—]" everywhere is visual noise.
    units: str = ""
    # Render as a typed ``st.number_input`` (with a min/max caption) instead
    # of a slider. Reserved for genuinely tiny log-scale params (ω, h₀, the
    # Heston-Nandi ARCH α) whose ~[1e-9, 1e-3] range a slider cannot resolve.
    # Replaces the old ``p.lo < 1e-3`` heuristic, which mis-routed every param
    # with a non-positive lower bound (ρ, λ, α_J, all GARCH α/β/γ) into a box.
    log_scale: bool = False


@dataclass(frozen=True)
class ModelSpec:
    key: str
    display_name: str
    params: tuple[ParamSpec, ...]
    extras: dict = field(default_factory=dict)

    @property
    def n_params(self) -> int:
        return len(self.params)

    def param_names(self) -> tuple[str, ...]:
        return tuple(p.name for p in self.params)

    def true_param_dict(self) -> dict[str, float]:
        return {p.name: p.default for p in self.params}


# Canonical parameter descriptions, shared by every model that uses them
# so Bates / NGARCH / GJR carry the same tooltip text as Heston / Merton
# / GARCH without copy-paste drift.
_HESTON_DESCRIPTIONS = {
    "v0": "Initial spot variance — square of initial vol.",
    "kappa": "Speed at which variance reverts to its long-run mean.",
    "theta": "Long-run variance level — square of the long-run vol.",
    "alpha": (
        "Diffusion coefficient of the variance process — controls smile " "curvature."
    ),
    "rho": (
        "Correlation between spot and variance Brownian motions — negative "
        "for equities (leverage effect)."
    ),
}
_MERTON_DESCRIPTIONS = {
    "lam": "Expected number of jumps per year.",
    "alpha_j": "Mean of the log-jump size — usually negative for equity tail risk.",
    "sigma_j": "Standard deviation of the log-jump distribution.",
}
_GARCH_DESCRIPTIONS = {
    "omega": "Constant term ω of the variance recursion.",
    "alpha": "Sensitivity of variance to last squared return.",
    "beta": ("Persistence of past variance — α + β must be < 1 for stationarity."),
}

HESTON_SPEC = ModelSpec(
    key="heston",
    display_name="Heston",
    params=(
        # Defaults are deliberately OFFSET from the calibrator's ATM-IV seed
        # ([atm², 2.0, atm², 0.3, -0.7] in heston_calibrator.py) so that, on the
        # default synthetic surface, every solver starts genuinely far from the
        # optimum and shows a real descent — instead of the seed landing exactly
        # on the truth (which made gradient-free NM look frozen at the optimum).
        # Stays inside bounds and satisfies Feller 2κθ > α² (0.36 > 0.25).
        ParamSpec(
            "v0",
            "v₀ (initial variance)",
            0.001,
            0.5,
            0.03,
            0.001,
            "%.4f",
            _HESTON_DESCRIPTIONS["v0"],
            units="σ²",
        ),
        ParamSpec(
            "kappa",
            "κ (mean-reversion speed)",
            0.1,
            10.0,
            3.0,
            0.1,
            "%.2f",
            _HESTON_DESCRIPTIONS["kappa"],
            units="yr⁻¹",
        ),
        ParamSpec(
            "theta",
            "σ² (long-run variance)",
            0.001,
            0.5,
            0.06,
            0.001,
            "%.4f",
            _HESTON_DESCRIPTIONS["theta"],
            units="σ²",
        ),
        ParamSpec(
            "alpha",
            "α (vol of vol)",
            0.01,
            1.5,
            0.5,
            0.01,
            "%.3f",
            _HESTON_DESCRIPTIONS["alpha"],
        ),
        ParamSpec(
            "rho",
            "ρ (spot-vol correlation)",
            -0.999,
            0.999,
            -0.4,
            0.01,
            "%.3f",
            _HESTON_DESCRIPTIONS["rho"],
        ),
    ),
)

MERTON_SPEC = ModelSpec(
    key="merton",
    display_name="Merton",
    params=(
        ParamSpec(
            "sigma",
            "σ (diffusion vol)",
            0.01,
            1.0,
            0.18,
            0.01,
            "%.3f",
            "Brownian diffusion volatility (continuous component).",
        ),
        ParamSpec(
            "lam",
            "λ (jump intensity, annualised)",
            0.0,
            5.0,
            0.5,
            0.05,
            "%.2f",
            _MERTON_DESCRIPTIONS["lam"],
            units="yr⁻¹",
        ),
        ParamSpec(
            "alpha_j",
            "α_J (mean log-jump)",
            -0.5,
            0.1,
            -0.10,
            0.01,
            "%.3f",
            _MERTON_DESCRIPTIONS["alpha_j"],
        ),
        ParamSpec(
            "sigma_j",
            "σ_J (jump std)",
            0.01,
            0.5,
            0.20,
            0.01,
            "%.3f",
            _MERTON_DESCRIPTIONS["sigma_j"],
        ),
    ),
)

BATES_SPEC = ModelSpec(
    key="bates",
    display_name="Bates",
    params=(
        ParamSpec(
            "v0",
            "v₀",
            0.001,
            0.5,
            0.04,
            0.001,
            "%.4f",
            _HESTON_DESCRIPTIONS["v0"],
            units="σ²",
        ),
        ParamSpec(
            "kappa",
            "κ",
            0.1,
            10.0,
            1.5,
            0.1,
            "%.2f",
            _HESTON_DESCRIPTIONS["kappa"],
            units="yr⁻¹",
        ),
        ParamSpec(
            "theta",
            "σ²",
            0.001,
            0.5,
            0.04,
            0.001,
            "%.4f",
            _HESTON_DESCRIPTIONS["theta"],
            units="σ²",
        ),
        ParamSpec(
            "alpha", "α", 0.01, 1.5, 0.3, 0.01, "%.3f", _HESTON_DESCRIPTIONS["alpha"]
        ),
        ParamSpec(
            "rho", "ρ", -0.999, 0.999, -0.65, 0.01, "%.3f", _HESTON_DESCRIPTIONS["rho"]
        ),
        ParamSpec(
            "lam",
            "λ",
            0.0,
            5.0,
            0.5,
            0.05,
            "%.2f",
            _MERTON_DESCRIPTIONS["lam"],
            units="yr⁻¹",
        ),
        ParamSpec(
            "alpha_j",
            "α_J",
            -0.5,
            0.1,
            -0.10,
            0.01,
            "%.3f",
            _MERTON_DESCRIPTIONS["alpha_j"],
        ),
        ParamSpec(
            "sigma_j",
            "σ_J",
            0.01,
            0.5,
            0.15,
            0.01,
            "%.3f",
            _MERTON_DESCRIPTIONS["sigma_j"],
        ),
    ),
)

_HESTON_NANDI_DESCRIPTIONS = {
    "omega": "Constant term ω of the risk-neutral variance recursion (per period).",
    "alpha": "ARCH coefficient — sensitivity of variance to the squared shock.",
    "beta": "GARCH persistence of past variance.",
    "gamma": (
        "Risk-neutral leverage — asymmetric shock shift. Large (O(100)) because "
        "it scales √hₜ; stationarity requires β + αγ² < 1."
    ),
    "h0": "Initial conditional variance h₁ (per period).",
}

HESTON_NANDI_SPEC = ModelSpec(
    key="heston_nandi",
    display_name="AGARCH (Heston-Nandi)",
    params=(
        ParamSpec(
            "omega",
            "ω (variance intercept)",
            1e-9,
            1e-4,
            2e-6,
            1e-7,
            "%.2e",
            _HESTON_NANDI_DESCRIPTIONS["omega"],
            log_scale=True,
        ),
        ParamSpec(
            "alpha",
            "α (ARCH effect)",
            1e-9,
            1e-3,
            3e-6,
            1e-7,
            "%.2e",
            _HESTON_NANDI_DESCRIPTIONS["alpha"],
            log_scale=True,
        ),
        ParamSpec(
            "beta",
            "β (GARCH persistence)",
            0.0,
            0.999,
            0.82,
            0.01,
            "%.3f",
            _HESTON_NANDI_DESCRIPTIONS["beta"],
        ),
        ParamSpec(
            "gamma",
            "γ (risk-neutral leverage)",
            0.0,
            1000.0,
            180.0,
            5.0,
            "%.1f",
            _HESTON_NANDI_DESCRIPTIONS["gamma"],
        ),
        ParamSpec(
            "h0",
            "h₀ (initial variance)",
            1e-7,
            1e-2,
            1.2e-4,
            1e-6,
            "%.2e",
            _HESTON_NANDI_DESCRIPTIONS["h0"],
            log_scale=True,
        ),
    ),
)

_NGARCH_Q_DESCRIPTIONS = {
    "omega": "Constant term ω of the risk-neutral variance recursion (per period).",
    "alpha": "ARCH coefficient — sensitivity of variance to the squared shock.",
    "beta": "GARCH persistence of past variance.",
    "gamma": (
        "Risk-neutral asymmetry γ* = γ + λ. Unlike Heston-Nandi (O(100)) it is "
        "O(1) here, entering as (z − γ)²; stationarity requires β + α(1+γ²) < 1."
    ),
    "h0": "Initial conditional variance h₁ (per period).",
}

NGARCH_Q_SPEC = ModelSpec(
    key="ngarch_q",
    display_name="Duan NGARCH (risk-neutral)",
    params=(
        # omega/alpha/beta sliders mirror the P-family ranges: under Duan's
        # LRNVR the one-step-ahead conditional variance is invariant P -> Q,
        # so the same numerical box applies to both measures. Only γ is
        # Q-specific (γ* = γ + λ).
        ParamSpec(
            "omega",
            "ω (variance intercept)",
            1e-6,
            1e-3,
            2e-6,
            1e-7,
            "%.2e",
            _NGARCH_Q_DESCRIPTIONS["omega"],
            log_scale=True,
        ),
        ParamSpec(
            "alpha",
            "α (ARCH effect)",
            0.0,
            0.5,
            0.04,
            0.005,
            "%.3f",
            _NGARCH_Q_DESCRIPTIONS["alpha"],
        ),
        ParamSpec(
            "beta",
            "β (GARCH persistence)",
            0.0,
            0.999,
            # Offset from the calibrator's hard-coded seed (β₀ = 0.80 in
            # ngarch_q_calibrator.py) — same trick as Heston above — so the
            # synthetic truth is NOT the seed and the solver shows a real
            # descent instead of the x₀ marker occluding the truth star.
            # Persistence β + α(1+γ²) = 0.85 + 0.04·1.64 = 0.9156 < 1 (stationary).
            0.85,
            0.01,
            "%.3f",
            _NGARCH_Q_DESCRIPTIONS["beta"],
        ),
        ParamSpec(
            "gamma",
            "γ (risk-neutral asymmetry)",
            0.0,
            4.0,
            0.8,
            0.05,
            "%.3f",
            _NGARCH_Q_DESCRIPTIONS["gamma"],
        ),
        ParamSpec(
            "h0",
            "h₀ (initial variance)",
            1e-7,
            1e-2,
            4e-5,
            1e-6,
            "%.2e",
            _NGARCH_Q_DESCRIPTIONS["h0"],
            log_scale=True,
        ),
    ),
)

# Sibling risk-neutral GARCH-Q surface models (MC-priced, like ngarch_q). All
# per-period parameters. garch_q is symmetric (no γ); gjr_q carries leverage.
GARCH_Q_SPEC = ModelSpec(
    key="garch_q",
    display_name="GARCH-Q (risk-neutral)",
    params=(
        # omega/alpha/beta sliders aligned with the P-family — LRNVR-invariant.
        ParamSpec(
            "omega",
            "ω (variance intercept)",
            1e-6,
            1e-3,
            3e-6,
            1e-7,
            "%.2e",
            "Constant term ω of the risk-neutral variance recursion (per period).",
            log_scale=True,
        ),
        ParamSpec(
            "alpha",
            "α (ARCH effect)",
            0.0,
            0.5,
            0.06,
            0.005,
            "%.3f",
            "ARCH coefficient — sensitivity of variance to the squared shock.",
        ),
        ParamSpec(
            "beta",
            "β (GARCH persistence)",
            0.0,
            0.999,
            0.90,
            0.01,
            "%.3f",
            "GARCH persistence of past variance. Stationarity needs β + α < 1.",
        ),
        ParamSpec(
            "h0",
            "h₀ (initial variance)",
            1e-7,
            1e-2,
            4e-5,
            1e-6,
            "%.2e",
            "Initial conditional variance h₁ (per period).",
            log_scale=True,
        ),
    ),
)

GJR_Q_SPEC = ModelSpec(
    key="gjr_q",
    display_name="GJR-GARCH-Q (risk-neutral)",
    params=(
        # omega/alpha/beta sliders aligned with the P-family — LRNVR-invariant.
        # Under Duan (1995) LRNVR (z = z* - λ), GJR-GARCH becomes
        # (α + γ·1{z* < λ})(z* - λ)^2 rather than a pure additive shift γ* = γ + λ;
        # the Q-measure model here calibrates an effective risk-neutral γ directly
        # under Q (coinciding with the P-measure forward map when λ = 0).
        ParamSpec(
            "omega",
            "ω (variance intercept)",
            1e-6,
            1e-3,
            2.5e-6,
            1e-7,
            "%.2e",
            "Constant term ω of the risk-neutral variance recursion (per period).",
            log_scale=True,
        ),
        ParamSpec(
            "alpha",
            "α (ARCH effect)",
            0.0,
            0.5,
            0.04,
            0.005,
            "%.3f",
            "Symmetric ARCH coefficient (applies to every shock).",
        ),
        ParamSpec(
            "beta",
            "β (GARCH persistence)",
            0.0,
            0.999,
            0.78,
            0.01,
            "%.3f",
            "GARCH persistence of past variance. With α and γ, stationarity "
            "needs β + α + γ/2 < 1 (default keeps it ≈ 0.97).",
        ),
        ParamSpec(
            "gamma",
            "γ (risk-neutral leverage)",
            0.0,
            2.0,
            0.3,
            0.02,
            "%.3f",
            "Risk-neutral leverage-indicator coefficient under Q (extra ARCH on "
            "negative shocks → skew). Stationarity needs β + α + γ/2 < 1.",
        ),
        ParamSpec(
            "h0",
            "h₀ (initial variance)",
            1e-7,
            1e-2,
            4e-5,
            1e-6,
            "%.2e",
            "Initial conditional variance h₁ (per period).",
            log_scale=True,
        ),
    ),
)

GARCH_SPEC = ModelSpec(
    key="garch",
    display_name="GARCH(1,1)",
    params=(
        ParamSpec(
            "omega",
            "ω (intercept)",
            1e-6,
            1e-3,
            2e-6,
            1e-7,
            "%.2e",
            _GARCH_DESCRIPTIONS["omega"],
            log_scale=True,
        ),
        ParamSpec(
            "alpha",
            "α (ARCH effect)",
            0.0,
            0.5,
            0.08,
            0.01,
            "%.3f",
            _GARCH_DESCRIPTIONS["alpha"],
        ),
        ParamSpec(
            "beta",
            "β (GARCH persistence)",
            0.0,
            0.999,
            0.90,
            0.01,
            "%.3f",
            _GARCH_DESCRIPTIONS["beta"],
        ),
    ),
)

NGARCH_SPEC = ModelSpec(
    key="ngarch",
    display_name="NGARCH",
    params=(
        ParamSpec(
            "omega",
            "ω",
            1e-6,
            1e-3,
            2e-6,
            1e-7,
            "%.2e",
            _GARCH_DESCRIPTIONS["omega"],
            log_scale=True,
        ),
        ParamSpec(
            "alpha", "α", 0.0, 0.5, 0.08, 0.01, "%.3f", _GARCH_DESCRIPTIONS["alpha"]
        ),
        ParamSpec(
            "beta", "β", 0.0, 0.999, 0.88, 0.01, "%.3f", _GARCH_DESCRIPTIONS["beta"]
        ),
        ParamSpec(
            "gamma",
            "γ (leverage, physical)",
            -2.0,
            2.0,
            0.5,
            0.05,
            "%.3f",
            "Physical-measure (P) leverage — negative shocks raise variance "
            "more when γ > 0. Under risk-neutral pricing it maps to "
            "γ* = γ + λ (the app's forward map assumes λ = 0).",
        ),
    ),
)

GJR_SPEC = ModelSpec(
    key="gjr_garch",
    display_name="GJR-GARCH",
    params=(
        ParamSpec(
            "omega",
            "ω",
            1e-6,
            1e-3,
            2e-6,
            1e-7,
            "%.2e",
            _GARCH_DESCRIPTIONS["omega"],
            log_scale=True,
        ),
        ParamSpec(
            "alpha", "α", 0.0, 0.5, 0.05, 0.01, "%.3f", _GARCH_DESCRIPTIONS["alpha"]
        ),
        ParamSpec(
            "beta", "β", 0.0, 0.999, 0.88, 0.01, "%.3f", _GARCH_DESCRIPTIONS["beta"]
        ),
        ParamSpec(
            "gamma",
            "γ (leverage, physical)",
            0.0,
            0.5,
            0.04,
            0.01,
            "%.3f",
            "Physical-measure (P) leverage-indicator coefficient (non-negative). "
            "Under Duan LRNVR with λ != 0 the indicator threshold shifts to z* < λ "
            "(unlike NGARCH's pure γ* = γ + λ); the Diagnostics forward map assumes λ = 0.",
        ),
    ),
)

IV_SPEC = ModelSpec(
    key="iv_gbm",
    display_name="GBM (IV)",
    params=(
        ParamSpec(
            "sigma",
            "σ (volatility)",
            0.05,
            1.0,
            0.20,
            0.01,
            "%.3f",
            "Constant Black-Scholes implied volatility.",
        ),
    ),
)

REGISTRY: dict[str, ModelSpec] = {
    "heston": HESTON_SPEC,
    "merton": MERTON_SPEC,
    "bates": BATES_SPEC,
    "heston_nandi": HESTON_NANDI_SPEC,
    "ngarch_q": NGARCH_Q_SPEC,
    "garch_q": GARCH_Q_SPEC,
    "gjr_q": GJR_Q_SPEC,
    "garch": GARCH_SPEC,
    "ngarch": NGARCH_SPEC,
    "gjr_garch": GJR_SPEC,
    "iv_gbm": IV_SPEC,
}


def get_spec(model_key: str) -> ModelSpec:
    if model_key not in REGISTRY:
        raise KeyError(f"Unknown model '{model_key}'. Available: {list(REGISTRY)}")
    return REGISTRY[model_key]


def supported_solvers(model_key: str) -> tuple[str, ...]:
    """Solvers the user can pick for this model."""
    if model_key == "custom":
        # User-defined surface model: scalar objective (MC or numpy-FFT priced),
        # no JAX-differentiable residual, so LM-JAX is rejected.
        return ("DE", "NM", "L-BFGS-B")
    if model_key in GARCH_FAMILY:
        # GARCH MLE is scalar — LM is rejected
        return ("L-BFGS-B", "DE", "NM")
    if model_key in ("ngarch_q", "garch_q", "gjr_q"):
        # Nonaffine MC surface fit — scalar objective, no analytical Jacobian,
        # so LM-JAX is rejected (it needs a residual vector + Jacobian).
        return ("DE", "NM", "L-BFGS-B")
    if model_key == "iv_gbm":
        # IV is a closed-form inversion, optimisers don't apply
        return ()
    return ("LM-JAX", "DE", "NM", "L-BFGS-B")


def default_solver(model_key: str) -> str | None:
    """The solver the sidebar pre-selects for this model absent a user choice.

    Returns ``None`` for models with no iterative solver (``iv_gbm`` is a
    closed-form inversion). The nonaffine risk-neutral GARCH-Q trio defaults are
    **measured**, not generic (see ``docs/calibration/garch_surface_calibration.md``):

    * ``ngarch_q`` / ``garch_q`` → **Nelder-Mead** — its simplex gives the best
      accuracy on these smooth-enough MC objectives at the interactive budget
      (~8 / ~13 bp RMSE_iv vs ~26 / ~40 bp for L-BFGS-B);
    * ``gjr_q`` → **L-BFGS-B** — the negative-shock indicator ``1{z<0}`` makes the
      objective rough; the finite-difference quasi-Newton step (valid because
      common random numbers make the objective deterministic) recovers the
      parameters (~73 bp, persistence to 1e-3) where Nelder-Mead stalls (~164 bp).

    Differential Evolution is a global explorer that is always *starved* at
    interactive budgets for the trio (it needs ≥ 1000 evals ≈ 3 min), so it is
    never a default here even though it is offered.
    """
    if model_key == "custom":
        return "NM"  # derivative-free default for an arbitrary user objective
    if model_key in ("ngarch_q", "garch_q"):
        return "NM"
    if model_key == "gjr_q":
        return "L-BFGS-B"
    if model_key in GARCH_FAMILY:
        return "L-BFGS-B"  # GARCH MLE default (analytical JAX gradient)
    if model_key == "iv_gbm":
        return None  # closed-form IV inversion — no solver
    return "LM-JAX"  # surface models: production trust-region default


def supported_objectives(model_key: str) -> tuple[str, ...]:
    """Objective functions the user can pick for this model.

    Surface models (Heston/Bates/Merton/Heston-Nandi/GARCH-Q) support the full
    catalogue: price MSE, IV MSE (natively JAX-differentiated under LM-JAX via
    an implicit-function-theorem custom JVP), vega-weighted, spread-weighted,
    relative/log, and Huber. GARCH-family calibration is MLE-on-returns and
    does not consume an objective function in the same sense — we return an
    empty tuple so the UI masks the selector.
    """
    if model_key == "custom":
        # Same catalogue minus spread_weighted — synthetic / most snapshot
        # quotes carry no bid/ask spread for the custom model to weight by.
        return ("price_mse", "iv_mse", "vega_weighted", "relative", "huber")
    if model_key in GARCH_FAMILY:
        return ()
    if model_key == "iv_gbm":
        # IV-GBM is a closed-form IV inversion; no objective to choose.
        return ()
    return (
        "price_mse",
        "iv_mse",
        "vega_weighted",
        "spread_weighted",
        "relative",
        "huber",
    )

"""Reusable per-model equation card.

Renders one model's SDE / variance recursion, its calibration loss
shape, the penalty terms relevant under the user-selected constraint
mode, and a Markdown parameter cheat-sheet — sharing identical content
between the Theory tab (full pedagogy) and the Setup-tab Equations
panel (live, sidebar-coupled view).

The Theory tab keeps its existing visual signature by setting
``wrap_in_expander=True`` (default), which renders the loss section
inside an ``st.expander`` titled "📐 Equations · <model name>". The
Setup-tab panel sits already inside an outer expander + tabs container,
so it passes ``wrap_in_expander=False`` to render the same content flat.
"""

from __future__ import annotations

import streamlit as st

from config.constants import (
    GARCH_FAMILY,
    MODEL_DISPLAY_NAMES,
    SURFACE_FAMILY,
)
from config.formulas import (
    DUAN_LRNVR_LATEX,
    FELLER_PENALTY_LATEX,
    GARCH_LOSS_LATEX,
    MODEL_SDE_LATEX,
    PARAM_CHEATSHEET,
    STATIONARITY_PENALTY_LATEX,
    STATIONARITY_PERSISTENCE_LATEX,
    SURFACE_LOSS_LATEX,
    TIKHONOV_PENALTY_LATEX,
)
from streamlit_app.simulation.config.styles import section_header_html  # type: ignore

# Q-measure surface GARCH variants — calibrated by Levenberg-Marquardt
# on a closed-form characteristic function (heston_nandi) or by
# Monte-Carlo under Duan's LRNVR (ngarch_q / garch_q / gjr_q).
_Q_GARCH_MODELS: tuple[str, ...] = ("heston_nandi", "ngarch_q", "garch_q", "gjr_q")

# Q-measure variants whose Duan (1995) LRNVR is a pure additive leverage shift
# γ* = γ + λ (exact for NGARCH and affine Heston-Nandi; GJR-GARCH also shifts
# the indicator threshold z* < λ and is documented separately).
_Q_GARCH_LEVERAGE_MODELS: tuple[str, ...] = ("heston_nandi", "ngarch_q")


def render_model_card(
    model_key: str,
    *,
    wrap_in_expander: bool = True,
    show_cheatsheet: bool = True,
    feller_mode: str | None = None,
    stationarity_mode: str | None = None,
) -> None:
    """Render one model's equation card.

    Parameters
    ----------
    model_key:
        Canonical model key — must be present in ``MODEL_SDE_LATEX``.
    wrap_in_expander:
        ``True`` (default) wraps the loss section in an ``st.expander``
        with label ``"📐 Equations · <display name>"`` — the Theory-tab
        voice. ``False`` renders flat for callers that already provide
        their own container (the Setup-tab panel).
    show_cheatsheet:
        Render the Markdown parameter cheat-sheet under the loss
        section. ``True`` by default to keep the Theory tab unchanged.
    feller_mode, stationarity_mode:
        Constraint modes (``"off" | "soft" | "hard"``) read from the
        sidebar. ``None`` keeps the historical Theory-tab behaviour of
        always showing the relevant penalty (educational default).
    """
    if wrap_in_expander:
        label = MODEL_DISPLAY_NAMES.get(model_key, model_key)
        with st.expander(f"📐 Equations · {label}", expanded=False):
            _render_loss_section(model_key, feller_mode, stationarity_mode)
    else:
        _render_loss_section(model_key, feller_mode, stationarity_mode)

    if show_cheatsheet:
        _render_cheatsheet_section(model_key)


# ─────────────────────────────────────────────────────────────────────
# Loss section (SDE + objective + penalties + Duan note)
# ─────────────────────────────────────────────────────────────────────


def _render_loss_section(
    model_key: str,
    feller_mode: str | None,
    stationarity_mode: str | None,
) -> None:
    sde_latex = MODEL_SDE_LATEX.get(model_key)
    if sde_latex:
        st.markdown("**Underlying dynamics**")
        st.latex(sde_latex)

    if model_key in SURFACE_FAMILY:
        st.markdown("**Surface calibration objective**")
        st.latex(SURFACE_LOSS_LATEX)
        st.markdown(
            r"- Each residual $r_i(\theta)$ depends on the chosen objective: "
            r"**Price MSE** uses $P^{\text{mod}}_i - P^{\text{mkt}}_i$, "
            r"**Vega-weighted** rescales price errors by $1/\mathcal{V}^{\text{BS}}_i$ "
            r"(first-order IV proxy), and **IV MSE** minimises "
            r"$\sigma^{\text{mod}}_i - \sigma^{\text{mkt}}_i$ directly."
        )
        st.markdown(
            r"- Optimisers minimise the half sum of squares $\tfrac{1}{2}\sum r_i^2$ "
            r"plus any active penalty term; summary tables report the corresponding "
            r"RMSE $\sqrt{\tfrac{1}{N}\sum r_i^2}$."
        )
        if model_key in ("heston", "bates") and _should_show(feller_mode):
            st.markdown("**Soft penalty: Feller condition**")
            st.latex(FELLER_PENALTY_LATEX)
            st.caption(
                r"Kicks in only when $2\kappa\sigma^2 < \alpha^2$. Keeps the "
                r"variance process strictly positive so paths never touch zero."
            )
        if model_key == "merton":
            st.markdown("**Optional Tikhonov regularisation**")
            st.latex(TIKHONOV_PENALTY_LATEX)
            st.caption(
                r"Optional anchor pulling diffusion volatility $\sigma$ toward "
                r"ATM IV (`reg_weight = 0` by default to avoid biasing $\lambda$ "
                r"on clean surfaces)."
            )
        if model_key in _Q_GARCH_MODELS and _should_show(stationarity_mode):
            st.markdown("**Soft penalty: stationarity**")
            persistence = STATIONARITY_PERSISTENCE_LATEX.get(model_key)
            if persistence:
                st.latex(persistence)
            st.latex(STATIONARITY_PENALTY_LATEX)
            st.caption(
                r"Kicks in when the persistence $\rho(\theta)$ exceeds 1. "
                r"HARD mode guarantees $\rho(\theta) < 1$ by construction; "
                r"SOFT adds the quadratic penalty above."
            )
        if model_key in _Q_GARCH_LEVERAGE_MODELS:
            st.markdown("**Risk-neutral parameterisation: Duan LRNVR forward map**")
            st.latex(DUAN_LRNVR_LATEX)
            st.caption(
                r"Here the leverage $\gamma$ already lives under $\mathbb{Q}$ "
                r"because the surface fit is itself a $\mathbb{Q}$-measure "
                r"calibration. For NGARCH / Heston-Nandi, $\gamma^* = \gamma + \lambda$ "
                r"links the $\mathbb{Q}$-measure asymmetry back to the physical "
                r"($\mathbb{P}$) leverage. **$\omega$, $\alpha$, $\beta$ are "
                r"LRNVR-invariant**: the one-step-ahead conditional variance "
                r"does not change under $\mathbb{P} \to \mathbb{Q}$."
            )
        elif model_key == "gjr_q":
            st.markdown("**Risk-neutral parameterisation: Duan LRNVR note**")
            st.caption(
                r"Under Duan (1995) LRNVR ($z_t = z_t^* - \lambda$), GJR-GARCH "
                r"transforms to $(\alpha + \gamma\,\mathbf{1}_{\{z_t^* < \lambda\}})"
                r"(z_t^* - \lambda)^2$ — the indicator threshold shifts along with "
                r"the shock, so it does **not** collapse to $\gamma^* = \gamma + \lambda$ "
                r"(unlike NGARCH). Here $\gamma$ is calibrated directly under $\mathbb{Q}$."
            )
    elif model_key in GARCH_FAMILY:
        st.markdown("**GARCH MLE objective (negative log-likelihood)**")
        st.latex(GARCH_LOSS_LATEX)
        st.caption(
            r"The recursion in $\sigma^2_t$ means the calibrator unrolls the "
            r"whole filter at every function evaluation. JAX returns exact "
            r"gradients via automatic differentiation."
        )
        st.markdown("**From P to Q: Duan LRNVR forward map**")
        if model_key != "gjr_garch":
            st.latex(DUAN_LRNVR_LATEX)
        st.caption(
            r"This fit lives under the **physical measure $\mathbb{P}$** "
            r"(real returns). Pricing options maps it to the **risk-neutral "
            r"measure $\mathbb{Q}$** via the Duan (1995) Local Risk-Neutral "
            r"Valuation Relationship: for NGARCH the leverage shifts as "
            r"$\gamma^* = \gamma + \lambda$ (while for GJR-GARCH, "
            r"$\lambda \ne 0$ also shifts the indicator threshold to "
            r"$z_t^* < \lambda$). **$\omega$, $\alpha$, $\beta$ are "
            r"LRNVR-invariant**. The Diagnostics IV surface assumes "
            r"$\lambda = 0$ (forward map only, not a fit to option quotes)."
        )


def _should_show(mode: str | None) -> bool:
    """Whether to render a constraint-mode-dependent penalty block.

    ``None`` keeps the Theory-tab default of always showing the
    pedagogical block. ``"off"`` hides it; ``"soft"`` / ``"hard"`` show
    it. Anything else (including empty strings, defensive against UI
    drift) falls back to showing it.
    """
    if mode is None:
        return True
    normalised = str(mode).strip().lower()
    return normalised != "off"


# ─────────────────────────────────────────────────────────────────────
# Cheat-sheet section (Markdown table of parameter symbols)
# ─────────────────────────────────────────────────────────────────────


def _render_cheatsheet_section(model_key: str) -> None:
    rows = PARAM_CHEATSHEET.get(model_key)
    if not rows:
        return
    st.markdown(
        section_header_html(
            "📋",
            f"Parameter cheat sheet · {MODEL_DISPLAY_NAMES.get(model_key, model_key)}",
        ),
        unsafe_allow_html=True,
    )
    family_label = "smile effect" if model_key in SURFACE_FAMILY else "returns effect"
    md_lines = [
        "| Symbol | Name | Typical range | " + family_label.capitalize() + " |",
        "|---|---|---|---|",
    ]
    for sym, name, rng, effect in rows:
        md_lines.append(f"| `{sym}` | {name} | {rng} | {effect} |")
    st.markdown("\n".join(md_lines))


__all__ = ["render_model_card"]

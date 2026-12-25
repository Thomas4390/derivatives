"""Cross-model information-criteria table rendering."""

from __future__ import annotations

import numpy as np
import pandas as pd
import streamlit as st

from config.constants import OBJECTIVE_DISPLAY_NAMES
from services.model_selection_service import ModelSelectionRow


def _format_solver_label(raw: str) -> str:
    """Format ``'LM-JAX/price_mse'`` as ``'LM-JAX · Price MSE'``."""
    if "/" not in raw:
        return raw
    solver, obj = raw.split("/", 1)
    return f"{solver} · {OBJECTIVE_DISPLAY_NAMES.get(obj, obj)}"


def _fmt_num(val: float | None, fmt: str) -> str:
    if val is None or not np.isfinite(val):
        return "—"
    return fmt.format(float(val))


def _badge(text: str, color: str) -> str:
    return (
        f"<span style='display:inline-block;padding:2px 8px;border-radius:4px;"
        f"background:{color};color:white;font-size:0.72rem;font-weight:600'>"
        f"{text}</span>"
    )


def render_info_criteria_table(rows: list[ModelSelectionRow]) -> None:
    """Render the AIC/BIC/AICc cross-model table with model-selection badges.

    Adds three pedagogical badges:
    - 🏅 Best AIC / Best BIC: lowest AIC and BIC respectively
    - 🟢 Significantly better: nested LR-test p-value < 0.05
    - 🟡 Overfit suspected: more complex model has worse BIC than its
      simpler nested counterpart (penalty wins over fit improvement)
    """
    if not rows:
        st.info(
            "Information criteria are unavailable. Run the calibration first; "
            "this section needs at least one candidate that has produced an "
            "RMSE (surface) or log-likelihood (GARCH)."
        )
        return

    best_aic = min(r.aic for r in rows)
    best_bic = min(r.bic for r in rows)
    by_key = {r.model_key: r for r in rows}

    def _badges_for(r: ModelSelectionRow) -> str:
        out: list[str] = []
        if r.aic == best_aic:
            out.append(_badge("🏅 Best AIC", "#0f766e"))
        if r.bic == best_bic:
            out.append(_badge("🏅 Best BIC", "#6d28d9"))
        if r.lr_p_value is not None and r.lr_p_value < 0.05:
            out.append(_badge("🟢 LR p < 0.05", "#047857"))
        # Overfit detection: complex model has *worse* BIC than its
        # simpler nested counterpart → the extra parameters didn't earn
        # their penalty.
        nested_keys = {"bates": "heston", "ngarch": "garch", "gjr_garch": "garch"}
        nk = nested_keys.get(r.model_key)
        if nk and nk in by_key and r.bic > by_key[nk].bic:
            out.append(_badge("🟡 Overfit?", "#b45309"))
        return " ".join(out)

    # Format numeric cells explicitly as strings so all-NaN columns (e.g.
    # LR p-value when no nested pair is present) render as "—" rather than
    # literal "None" under Streamlit 1.67's Arrow serialisation.
    df = pd.DataFrame(
        [
            {
                "Model": r.model_label,
                "Best solver": _format_solver_label(r.best_solver),
                "k": r.k,
                "N": r.n,
                "RMSE IV (bps)": _fmt_num(r.rmse_iv, "{:.2f}"),
                "log L": _fmt_num(r.log_likelihood, "{:.2f}"),
                "AIC": _fmt_num(r.aic, "{:.2f}"),
                "AICc": _fmt_num(r.aicc, "{:.2f}"),
                "ΔAIC": _fmt_num(r.delta_aic, "{:.2f}"),
                "BIC": _fmt_num(r.bic, "{:.2f}"),
                "LR p-value": _fmt_num(r.lr_p_value, "{:.4f}"),
            }
            for r in rows
        ]
    )

    st.dataframe(df, width="stretch", hide_index=True)
    # Render the badges below as a "verdict per model" caption. We use
    # ``st.html`` rather than ``st.markdown(unsafe_allow_html=True)``
    # because recent Streamlit releases sanitise inline ``style`` attrs
    # inside markdown, which would strip the badge colours and leak the
    # raw HTML into the page.
    verdict_html = "<br>".join(
        f"<b>{r.model_label}:</b> {_badges_for(r) or '—'}"
        for r in rows
    )
    st.html(
        f"<div style='margin-top:0.3rem;font-size:0.9rem;line-height:1.6'>"
        f"{verdict_html}</div>"
    )
    st.caption(
        "AIC = 2k − 2·log L, AICc = AIC + 2k(k+1)/(N−k−1), BIC = k·log N − 2·log L. "
        "Lower is better. Surface models count k = n_params + 1 (including the "
        "estimated residual variance σ² ≈ RMSE_IV²) over finite-IV quotes, using "
        "a Gaussian i.i.d. approximation valid for *relative* ranking. The LR-test "
        "p-value uses the standard χ² reference (conservative on boundary nulls "
        "such as Bates λ = 0 or GJR γ = 0)."
    )

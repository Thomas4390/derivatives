"""
Stage stepper and « à recalculer » banner
=========================================

``render_stepper(state)`` draws the five stages at the top of the page with the
status of each link of the chain. ``render_stale_banner(state, stage)`` is the
banner a tab shows instead of a result its upstream no longer backs.

Author: Thomas Vaudescal
Created: 2026
"""

from __future__ import annotations

import streamlit as st

from streamlit_app.replication.config.styles import stale_banner_html
from streamlit_app.replication.services.state import (
    STAGES,
    ReplicationState,
    StageStatus,
)

__all__ = [
    "INVALID_LABELS",
    "INVALID_SHEET_MESSAGE",
    "STAGE_LABELS",
    "STATUS_LABELS",
    "render_stale_banner",
    "render_stepper",
    "stepper_html",
]

STAGE_LABELS: dict[str, str] = {
    "structure": "Structurer",
    "price": "Pricer",
    "measure": "Mesurer",
    "hedge": "Couvrir",
    "backtest": "Backtester",
}

STATUS_LABELS: dict[StageStatus, str] = {
    "empty": "à faire",
    "ready": "à jour",
    "stale": "à recalculer",
    "invalid": "entrées invalides",
}
# Stage-specific wording of the "invalid" status.
INVALID_LABELS: dict[str, str] = {"structure": "term sheet invalide"}

INVALID_SHEET_MESSAGE = (
    "Le term sheet affiché est invalide. Les résultats ci-dessous portent sur le "
    "dernier term sheet valide."
)


def _status_label(stage: str, status: StageStatus) -> str:
    if status == "invalid":
        return INVALID_LABELS.get(stage, STATUS_LABELS["invalid"])
    return STATUS_LABELS[status]


def stepper_html(state: ReplicationState) -> str:
    """HTML of the stepper (one pill per stage, coloured by status)."""
    items = []
    for i, stage in enumerate(STAGES, start=1):
        status = state.status(stage)
        label = _status_label(stage, status)
        items.append(
            f'<div class="rep-step {status}" role="listitem" title="{label}">'
            f'<span class="rep-step-index">{i}</span>'
            '<span class="rep-step-body">'
            f'<span class="rep-step-label">{STAGE_LABELS[stage]}</span>'
            f'<span class="rep-step-status">{label}</span>'
            "</span></div>"
        )
    return (
        '<div class="rep-stepper" role="list" aria-label="Étapes">'
        + "".join(items)
        + "</div>"
    )


def render_stepper(state: ReplicationState) -> None:
    """Draw the stepper."""
    st.markdown(stepper_html(state), unsafe_allow_html=True)


def render_stale_banner(state: ReplicationState, stage: str) -> bool:
    """Show the banner of a ``stage`` whose upstream no longer backs it.

    Two cases (``ReplicationState.stale_reason``):

    - ``"chain"``: an upstream stage changed. The « à recalculer » banner is
      shown and the function returns True, so the tab skips the stale result.
    - ``"invalid"``: an upstream stage holds invalid inputs (an invalid term
      sheet) while this result still matches the last valid ones. Chosen
      behaviour: the result stays visible under ``INVALID_SHEET_MESSAGE``,
      which says it refers to the last valid term sheet, and the function
      returns False. Blocking would hide everything on each typing slip.

    Returns False when ``stage`` is not stale.
    """
    reason = state.stale_reason(stage)
    if reason is None:
        return False
    if reason == "invalid":
        st.markdown(stale_banner_html(INVALID_SHEET_MESSAGE), unsafe_allow_html=True)
        return False
    upstream = STAGES[STAGES.index(stage) - 1]
    st.markdown(
        stale_banner_html(
            f"Résultat à recalculer. L’étape «\u00a0{STAGE_LABELS[upstream]}\u00a0» a changé "
            "depuis le dernier calcul, ce résultat ne lui correspond plus."
        ),
        unsafe_allow_html=True,
    )
    return True

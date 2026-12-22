"""
Model picker: the six models of the app, with their fit to the market
=====================================================================

Each option shows the model name only. The widget's single « ? » tooltip
lists every model with its fit error on the synthetic market (root mean square
implied-vol gap, in vol points, ``services.models.fit_rmse``) and its
one-sentence description.

- ``model_select``: one model (Structurer, Mesurer), a drop-down menu like the
  preset menu of the panel.
- ``model_pills``: several models (Pricer), the pair by default. An empty
  selection falls back to the default, said in a caption.
- ``model_multiselect``: several models with a cap (the model-risk matrix,
  whose cost grows as the square of the count).

``model_names`` joins names in French (« GBM, Heston et Merton »).

Author: Thomas Vaudescal
Created: 2026
"""

from __future__ import annotations

from collections.abc import Sequence

import streamlit as st

from streamlit_app.replication.components.format import NNBSP, fr_num
from streamlit_app.replication.services.models import (
    ALL_MODEL_NAMES,
    DEFAULT_MODEL_PAIR,
    MODEL_DESCRIPTIONS,
    fit_rmse,
)

__all__ = [
    "fit_text",
    "model_help",
    "model_multiselect",
    "model_names",
    "model_pills",
    "model_select",
]

_FIT_FLOOR_PTS = 0.01  # below this the fit rounds to zero at two decimals
_FIT_HELP = (
    "Le nombre entre parenthèses est l’erreur d’ajustement au marché "
    "synthétique : l’écart quadratique moyen de vol implicite sur toutes les "
    "cotations, en points de vol."
)


def fit_text(name: str) -> str:
    """Fit error of ``name`` in vol points: ``4,68 pt``, or ``< 0,01 pt``."""
    pts = 100.0 * fit_rmse(name)
    if pts < _FIT_FLOOR_PTS:
        return f"< {fr_num(_FIT_FLOOR_PTS)} pt"
    return f"{fr_num(pts)} pt"


def model_help(intro: str, names: Sequence[str] = ALL_MODEL_NAMES) -> str:
    """Tooltip: ``intro``, how to read the fit, then one line per model."""
    lines = "\n\n".join(
        f"**{name}** ({fit_text(name)}){NNBSP}: {MODEL_DESCRIPTIONS[name]}"
        for name in names
    )
    return f"{intro}\n\n{_FIT_HELP}\n\n{lines}"


def model_names(names: Sequence[str]) -> str:
    """French list of model names: ``GBM``, ``GBM et Heston``, ``A, B et C``."""
    names = list(names)
    if len(names) < 2:
        return "".join(names)
    return f"{', '.join(names[:-1])} et {names[-1]}"


def model_select(label: str, *, key: str, intro: str, default: str = "Heston") -> str:
    """One model of ``ALL_MODEL_NAMES`` in a drop-down menu, ``default`` preselected."""
    options = list(ALL_MODEL_NAMES)
    choice = st.selectbox(
        label,
        options,
        index=options.index(default),
        key=key,
        help=model_help(intro),
    )
    return str(choice)


def model_pills(
    label: str,
    *,
    key: str,
    intro: str,
    default: Sequence[str] = DEFAULT_MODEL_PAIR,
) -> tuple[str, ...]:
    """Several models as pills, in the order of ``ALL_MODEL_NAMES``.

    An empty selection falls back to ``default`` and a caption says so.
    """
    picked = st.pills(
        label,
        list(ALL_MODEL_NAMES),
        selection_mode="multi",
        default=list(default),
        key=key,
        help=model_help(intro),
    )
    chosen = [name for name in ALL_MODEL_NAMES if name in (picked or [])]
    if not chosen:
        st.caption(f"Aucun modèle choisi{NNBSP}: {model_names(default)} par défaut.")
        return tuple(default)
    return tuple(chosen)


def model_multiselect(
    label: str,
    *,
    key: str,
    intro: str,
    max_models: int,
    default: Sequence[str] = DEFAULT_MODEL_PAIR,
) -> tuple[str, ...]:
    """Up to ``max_models`` models, in the order of ``ALL_MODEL_NAMES``.

    An empty selection falls back to ``default`` and a caption says so.
    """
    picked = st.multiselect(
        label,
        list(ALL_MODEL_NAMES),
        default=list(default),
        max_selections=max_models,
        key=key,
        help=model_help(intro),
        placeholder="Choisir des modèles",
    )
    chosen = [name for name in ALL_MODEL_NAMES if name in picked]
    if not chosen:
        st.caption(f"Aucun modèle choisi{NNBSP}: {model_names(default)} par défaut.")
        return tuple(default)
    return tuple(chosen)

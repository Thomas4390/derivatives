"""
Relief 3D or 2D map: the view picker of the bucket charts
=========================================================

Author: Thomas Vaudescal
Created: 2026
"""

from __future__ import annotations

import streamlit as st

__all__ = [
    "FORWARD",
    "MAP",
    "PARALLEL",
    "RELIEF",
    "SHOCK",
    "STEPWISE",
    "bucket_view",
    "stepwise_bucket_view",
]

STEPWISE = "Profil 2D"
RELIEF = "Surface 3D"
MAP = "Carte"
SHOCK = "Choc sur le term sheet"
FORWARD = "Vol forward"
PARALLEL = "Vega parallèle"


def bucket_view(
    key: str,
    *,
    options: list[str] | None = None,
    default: str | None = None,
) -> str:
    """View selector for bucket vega (3D relief, 2D map, or term-sheet shock)."""
    opts = options or [RELIEF, MAP, SHOCK]
    chosen_default = default or opts[0]
    if key in st.session_state and st.session_state[key] not in opts:
        st.session_state[key] = chosen_default
    kwargs: dict[str, object] = {
        "key": key,
        "label_visibility": "collapsed",
        "help": "Surface 3D pour la forme, carte pour lire chaque cotation, ou choc "
        "sur le term sheet pour voir le déplacement du vega par strike.",
    }
    if key not in st.session_state:
        kwargs["default"] = chosen_default
    view = st.segmented_control("Vue des buckets", opts, **kwargs)
    return view or chosen_default


def stepwise_bucket_view(key: str) -> str:
    """``RELIEF`` (default), ``MAP`` or ``STEPWISE`` for the Couvrir tab."""
    view = st.segmented_control(
        "Vue de la couverture",
        [RELIEF, MAP, STEPWISE],
        default=RELIEF,
        key=key,
        label_visibility="collapsed",
        help="Surface 3D animée par défaut, carte K × T ou profil 2D par strike.",
    )
    return view or RELIEF

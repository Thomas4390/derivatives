"""
Point of view: investor or desk
===============================

Every sensitivity of the app is computed « en signe de la note », the sign of
the note's holder (the investor). The desk that sold the note holds the mirror
position. The sidebar toggle ``render_toggle`` picks the point of view, and the
displays multiply note-signed values by ``note_sign()``. The toggle sits under
the stepper, as two option cards, beside the banner, and ``render_intro`` adds
a collapsed explanation of the two roles:

- ``"desk"`` (default): ``note_sign() = -1``, the desk is short the note.
- ``"investor"``: ``note_sign() = +1``, the values as computed.

The Backtester always reports the desk's P&L, whatever the toggle says. The
banner (``render_banner``) names who holds what, under the stepper.

Author: Thomas Vaudescal
Created: 2026
"""

from __future__ import annotations

import html
from typing import Literal

import streamlit as st

__all__ = [
    "VIEW_KEY",
    "INTRO_MARKDOWN",
    "VIEW_LABELS",
    "Viewpoint",
    "banner_text",
    "note_sign",
    "render_banner",
    "render_intro",
    "render_toggle",
    "sign_label",
    "viewpoint",
]

Viewpoint = Literal["desk", "investor"]
VIEW_KEY = "replication_viewpoint"
DEFAULT_VIEW: Viewpoint = "desk"
VIEW_LABELS: dict[Viewpoint, str] = {
    "desk": "🏦 Desk",
    "investor": "👤 Investisseur",
}
VIEW_CAPTIONS: dict[Viewpoint, str] = {
    "desk": "A vendu la note et la couvre",
    "investor": "Détient la note et touche le coupon",
}

INTRO_MARKDOWN = (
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
)


def viewpoint() -> Viewpoint:
    """The active point of view, ``"desk"`` by default."""
    value = st.session_state.get(VIEW_KEY, DEFAULT_VIEW)
    return "investor" if value == "investor" else "desk"


def note_sign() -> float:
    """Multiplier from note-signed values to the active point of view."""
    return 1.0 if viewpoint() == "investor" else -1.0


def sign_label() -> str:
    """Short French phrase for chart captions: « signe du desk »…"""
    return "signe de l’investisseur" if viewpoint() == "investor" else "signe du desk"


def banner_text(view: Viewpoint) -> str:
    """Who holds what, in two sentences."""
    if view == "investor":
        return (
            "Point de vue de l’investisseur\u202f: il détient la note, soit une obligation "
            "et des options. Sur un Phénix ou un reverse convertible, il est vendeur "
            "d’un put down-and-in, et le coupon est la prime de ce put."
        )
    return (
        "Point de vue du desk\u202f: il a vendu la note et détient la position miroir "
        "de l’investisseur. Sur un Phénix ou un reverse convertible, il est acheteur "
        "du put down-and-in, et il couvre ce risque avec des vanilles."
    )


def render_toggle() -> None:
    """Point-of-view radio, drawn as two option cards (CSS ``.st-key-…``)."""
    st.radio(
        "Point de vue",
        options=list(VIEW_LABELS),
        format_func=VIEW_LABELS.__getitem__,
        captions=[VIEW_CAPTIONS[v] for v in VIEW_LABELS],
        horizontal=True,
        key=VIEW_KEY,
        index=list(VIEW_LABELS).index(DEFAULT_VIEW),
        help="Change le signe des Greeks et des vegas affichés. Le P&L du "
        "Backtester reste toujours celui du desk.",
    )


def render_banner() -> None:
    """One-line banner under the stepper."""
    st.markdown(
        f'<div class="rep-viewpoint">{html.escape(banner_text(viewpoint()))}</div>',
        unsafe_allow_html=True,
    )


def render_intro() -> None:
    """Collapsed explanation of the two roles and of what the toggle changes."""
    with st.expander(
        "Comprendre le point de vue\u202f: desk ou investisseur", expanded=False
    ):
        st.markdown(INTRO_MARKDOWN)

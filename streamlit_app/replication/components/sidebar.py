"""
Sidebar of the replication app
==============================

The configuration lives in the sidebar, as in the three other apps, and the
sidebar follows the open tab: it shows the panel of that tab only (« Produit
et modèle » on Structurer, « Pricer » on Pricer, and so on). The open tab
comes from ``st.tabs(key=TAB_KEY, on_change="rerun")`` (Streamlit 1.67).

Every panel is still drawn on every run, and the panels of the other tabs are
hidden by CSS (``show_only``). Two reasons:

- a widget that is not drawn in a run loses its value, so the term sheet
  would fall back to its preset each time the student leaves Structurer
- all five tabs run on each rerun (the chain of ``put`` calls and the
  stepper rely on it), and each tab reads its own widgets

Each tab module draws every configuration parameter inside ``panel(stage)``,
with its usual widget keys, so page bodies carry no parameter inputs and the
fingerprints do not move. Outside Structurer, a one-line reminder names the
active note.

Author: Thomas Vaudescal
Created: 2026
"""

from __future__ import annotations

import html
from typing import TYPE_CHECKING

import streamlit as st
from streamlit.delta_generator import DeltaGenerator

from streamlit_app.replication.components.format import fr_pct, fr_pct_trim, fr_years

if TYPE_CHECKING:
    from streamlit_app.replication.services.termsheet import TermSheet

__all__ = [
    "PANEL_LABELS",
    "SUMMARY",
    "TAB_KEY",
    "active_note_card",
    "brand",
    "panel",
    "panel_note",
    "show_only",
]

TAB_KEY = "replication_tab"
SUMMARY = "summary"
PANEL_LABELS: dict[str, str] = {
    "structure": "📝 Produit et modèle",
    "price": "💶 Pricer",
    "measure": "📐 Mesurer",
    "hedge": "🛡️ Couvrir",
    "backtest": "📉 Backtester",
    SUMMARY: "🧾 Note active",
}


def brand() -> None:
    """Centred title block at the top of the sidebar, as in options_greeks."""
    st.sidebar.markdown(
        '<div class="rep-brand"><span class="rep-brand-icon">🧩</span>'
        '<div class="rep-brand-title">Réplication</div>'
        '<div class="rep-brand-sub">Configuration de la note</div></div>',
        unsafe_allow_html=True,
    )


def panel(stage: str) -> DeltaGenerator:
    """Keyed sidebar block of ``stage`` (``PANEL_LABELS``), titled.

    The title is the section label of the other sidebars: the icon, then the
    name in small capitals. Draw it once per run: the key is unique.
    ``show_only`` hides it unless its tab is open.
    """
    icon, _, name = PANEL_LABELS[stage].partition(" ")
    box = st.sidebar.container(key=f"rep_panel_{stage}")
    box.markdown(
        f'<div class="rep-panel-title"><span class="rep-panel-icon">{icon}</span>'
        f'<span class="rep-panel-label">{html.escape(name)}</span></div>',
        unsafe_allow_html=True,
    )
    return box


def show_only(stage: str) -> None:
    """Hide every panel but the one of ``stage`` (and its wrapper so no flex gap remains)."""
    visible = {stage} | ({SUMMARY} if stage != "structure" else set())
    hidden = [s for s in PANEL_LABELS if s not in visible]
    selectors: list[str] = []
    for s in hidden:
        cls = f".st-key-rep_panel_{s}"
        selectors.extend(
            [
                cls,
                f'[data-testid="stLayoutWrapper"]:has(> {cls})',
                f'[data-testid="stElementContainer"]:has(> {cls})',
            ]
        )
    rule = ", ".join(selectors)
    st.markdown(f"<style>{rule} {{ display: none; }}</style>", unsafe_allow_html=True)


def active_note_card(preset_name: str, ts: TermSheet) -> None:
    """Compact white card summarising the active note's key terms on tabs 2 to 5."""
    chips = [fr_years(ts.maturity)]
    if ts.kind == "phoenix":
        chips.append(f"KI {fr_pct(ts.ki_barrier, 0)}")
        chips.append(f"Rappel {fr_pct(ts.autocall_trigger, 0)}")
        chips.append(f"Coupon {fr_pct(ts.coupon_rate, 2)}")
    elif ts.kind == "reverse_convertible":
        chips.append(f"KI {fr_pct(ts.ki_barrier, 0)}")
        chips.append(f"Coupon {fr_pct(ts.coupon_rate, 2)}")
    else:
        chips.append(f"Prot. {fr_pct(ts.protection_level, 0)}")
        chips.append(f"Part. {fr_pct_trim(ts.participation_rate)}")
        if ts.cap is not None:
            chips.append(f"Cap {fr_pct(ts.cap, 0)}")
    chips_html = "".join(
        f'<span class="rep-note-chip">{html.escape(c)}</span>' for c in chips
    )
    st.markdown(
        '<div class="rep-note-card">'
        f'<div class="rep-note-name">{html.escape(preset_name)}</div>'
        f'<div class="rep-note-chips">{chips_html}</div>'
        '<p class="rep-note-hint">Se règle dans l’onglet «\u00a0Structurer\u00a0».</p>'
        "</div>",
        unsafe_allow_html=True,
    )


def panel_note(text: str) -> None:
    """One muted line under a group of fields (escaped, no Markdown)."""
    st.markdown(
        f'<p class="rep-panel-note">{html.escape(text)}</p>', unsafe_allow_html=True
    )

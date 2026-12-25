"""
Stat cards: uniform KPI cards matching the other apps' ``.metric-card`` look
============================================================================

``stat_strip`` renders each key figure as a crisp white card (slate border,
soft shadow, hover lift, uppercase label, bold JetBrains Mono value) arranged
in a responsive CSS grid. An optional ``help`` text becomes the card's tooltip,
and ``tone`` highlights a loss or gain.

``approfondir(title)`` is the collapsed « Approfondir » expander that holds
secondary studies when needed.

Author: Thomas Vaudescal
Created: 2026
"""

from __future__ import annotations

import html
from collections.abc import Sequence
from contextlib import AbstractContextManager
from dataclasses import dataclass
from typing import Literal

import streamlit as st

__all__ = ["Stat", "approfondir", "stat_strip", "stat_strip_html"]

Tone = Literal["neutral", "loss", "gain"]


@dataclass(frozen=True)
class Stat:
    """One figure of a strip: label, formatted value, optional tooltip and tone."""

    label: str
    value: str
    help: str = ""
    tone: Tone = "neutral"


def stat_strip_html(stats: Sequence[Stat]) -> str:
    """HTML of the strip (escaped), with an exact column-count helper class."""
    items = []
    for s in stats:
        title = f' title="{html.escape(s.help)}"' if s.help else ""
        items.append(
            f'<div class="rep-stat rep-stat-{s.tone}" role="listitem"{title}>'
            f'<span class="rep-stat-label">{html.escape(s.label)}</span>'
            f'<span class="rep-stat-value">{html.escape(s.value)}</span></div>'
        )
    n = len(items)
    col_cls = f" rep-stats-{n}" if 1 <= n <= 6 else ""
    return (
        '<div class="rep-stats-wrap">'
        f'<div class="rep-stats{col_cls}" role="list">'
        + "".join(items)
        + "</div></div>"
    )


def stat_strip(stats: Sequence[Stat]) -> None:
    """Draw the strip."""
    st.markdown(stat_strip_html(stats), unsafe_allow_html=True)


def approfondir(title: str) -> AbstractContextManager:
    """Collapsed expander « Approfondir : <title> » for secondary content."""
    return st.expander(f"Approfondir : {title}", expanded=False)

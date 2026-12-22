"""
Reading lines (formerly « Prédis d'abord »)
===========================================

The app no longer asks the student anything (Thomas, 2026-12-02). What the
question cards used to reveal is shown at once, and their explanation stays as
a reading line under the figures: the mechanism, quoted with the computed
answer.

``predict_first`` keeps its former signature so the call sites keep working
while they are cleaned up. It draws no question, no option and no button:

- with ``why``, it shows the reading line (a callable ``why`` receives the
  answer, so ``answer_fn`` runs only then),
- without ``why``, it draws nothing,

and it always returns True, so the figures the cards used to hold back show.

Author: Thomas Vaudescal
Created: 2026
"""

from __future__ import annotations

import html
from collections.abc import Callable

import streamlit as st

__all__ = ["Why", "predict_first", "reading_line"]

Why = str | Callable[[str], str] | None


def reading_line(text: str) -> None:
    """One « Lecture » line (escaped, no Markdown)."""
    st.markdown(
        f'<div class="rep-predict-why"><strong>Lecture.</strong> {html.escape(text)}</div>',
        unsafe_allow_html=True,
    )


def predict_first(
    question: str,
    options: list[str],
    answer_fn: Callable[[], str],
    context_key: str = "",
    why: Why = None,
) -> bool:
    """Show the reading line of a former question card, and return True.

    ``question``, ``options`` and ``context_key`` are ignored (kept for the
    former call sites). ``answer_fn`` runs only when ``why`` is a callable.
    """
    del question, options, context_key
    if why is not None:
        reading_line(why(answer_fn()) if callable(why) else why)
    return True

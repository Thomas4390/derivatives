"""
Shared FR / EN internationalisation (i18n) layer for the four Streamlit apps
============================================================================

Provides a single ``EN | FR`` sidebar language selector (defaulting to English
across all four apps), an inline ``t(en, fr)`` helper, curated app catalogs
(preserving standard quant anglicisms in French), and a safe runtime bridge
that translates Streamlit widgets, Markdown, DataFrames and Plotly figures
without altering widget keys or internal option values.

Author: Thomas Vaudescal
Created: 2026
"""

from __future__ import annotations

from streamlit_app.i18n.core import (
    DEFAULT_LANG,
    LANG_KEY,
    Lang,
    Translator,
    get_lang,
    language_selector,
    set_lang,
    t,
    translate_dataframe,
    translate_figure,
    use_lang,
)
from streamlit_app.i18n.runtime import activate_translation, deactivate_translation

__all__ = [
    "DEFAULT_LANG",
    "LANG_KEY",
    "Lang",
    "Translator",
    "activate_translation",
    "deactivate_translation",
    "get_lang",
    "language_selector",
    "set_lang",
    "t",
    "translate_dataframe",
    "translate_figure",
    "use_lang",
]

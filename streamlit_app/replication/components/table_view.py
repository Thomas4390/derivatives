"""
Table-view twin of a chart
==========================

Every chart of the app has a table view: an ``st.expander`` holding the plotted
values as an ``st.dataframe``, French-formatted. It is the accessible
equivalent of the chart, so a tooltip is never the only access to a value.

Formats are per column (``formats``): a callable ``float -> str``, or a preset
name, ``"integer"``, ``"percent:n"`` (a value already in %), ``"fixed:n"``,
``"significant:n"``, ``"trimmed:n"`` (trailing zeros dropped) or ``"scientific:n"`` (« 1,19 × 10⁻⁵ »). A numeric column
without an entry is ``"integer"`` when its dtype is an integer, else
``fixed:decimals``. ``formatted_frame`` returns the strings shown, so tests can
check them without Streamlit.

Kept apart from ``charts/viz/`` so the chart tokens stay importable without
Streamlit.

Author: Thomas Vaudescal
Created: 2026
"""

from __future__ import annotations

from collections.abc import Callable, Mapping

import pandas as pd
import streamlit as st

from streamlit_app.replication.components.format import (
    NNBSP,
    fr_num,
    fr_sci,
    fr_sig,
    fr_trim,
)

__all__ = ["TABLE_LABEL", "Format", "column_formatter", "formatted_frame", "table_view"]

TABLE_LABEL = "Voir les données"

Format = str | Callable[[float], str]


def column_formatter(spec: Format) -> Callable[[float], str]:
    """The ``float -> str`` function of a preset name or a callable."""
    if callable(spec):
        return spec
    name, _, arg = spec.partition(":")
    n = int(arg) if arg else 2
    presets: dict[str, Callable[[float], str]] = {
        "integer": lambda v: fr_num(float(v), 0),
        "percent": lambda v: fr_num(float(v), n) + NNBSP + "%",
        "fixed": lambda v: fr_num(float(v), n),
        "trimmed": lambda v: fr_trim(float(v), n),
        "significant": lambda v: fr_sig(float(v), n),
        "scientific": lambda v: fr_sci(float(v), n),
    }
    if name not in presets:
        raise ValueError(f"unknown format {spec!r}, expected one of {sorted(presets)}")
    return presets[name]


def _formatters(
    df: pd.DataFrame, formats: Mapping[str, Format] | None, decimals: int
) -> dict[str, Callable[[float], str]]:
    formats = dict(formats or {})
    unknown = set(formats) - set(df.columns)
    if unknown:
        raise KeyError(f"formats for missing columns: {sorted(unknown)}")
    out = {}
    for col in df.select_dtypes("number").columns:
        default = (
            "integer" if pd.api.types.is_integer_dtype(df[col]) else f"fixed:{decimals}"
        )
        out[col] = _blank_missing(column_formatter(formats.get(col, default)))
    return out


MISSING = "—"


def _blank_missing(fn: Callable[[float], str]) -> Callable[[float], str]:
    """A missing value (NaN, None: an impossible state) reads « — », never « None »."""
    return lambda v: MISSING if v is None or pd.isna(v) else fn(v)


def formatted_frame(
    df: pd.DataFrame,
    formats: Mapping[str, Format] | None = None,
    decimals: int = 2,
) -> pd.DataFrame:
    """The strings the table view shows (numeric columns formatted, others kept)."""
    out = df.copy()
    for col, fn in _formatters(df, formats, decimals).items():
        out[col] = df[col].map(fn)
    return out


def table_view(
    df: pd.DataFrame,
    label: str = TABLE_LABEL,
    decimals: int = 2,
    formats: Mapping[str, Format] | None = None,
) -> None:
    """Expander with ``df`` as a French-formatted dataframe (index hidden)."""
    fns = _formatters(df, formats, decimals)
    # st.dataframe shows a missing cell as « None » whatever the Styler says, so a
    # column with gaps is sent as its formatted strings (« — » for the gaps).
    gaps = [c for c in fns if df[c].isna().any()]
    shown = df.copy()
    for col in gaps:
        shown[col] = df[col].map(fns.pop(col))
    styled = shown.style.format(fns)
    with st.expander(label):
        st.dataframe(styled, hide_index=True, width="stretch")

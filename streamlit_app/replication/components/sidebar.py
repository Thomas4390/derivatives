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

import contextlib
import functools
import html
from collections.abc import Callable, Iterator
from contextvars import ContextVar
from typing import TYPE_CHECKING, Any

import streamlit as st
from streamlit.delta_generator import DeltaGenerator
from streamlit.runtime.scriptrunner_utils.script_run_context import get_script_run_ctx

from streamlit_app.replication.components.format import fr_pct, fr_pct_trim, fr_years

if TYPE_CHECKING:
    from streamlit_app.replication.services.termsheet import TermSheet

__all__ = [
    "FORCE_WEBGL_DEFER_KEY",
    "OPEN_STAGE_KEY",
    "PANEL_LABELS",
    "RENDERING_STAGE_KEY",
    "SUMMARY",
    "TAB_KEY",
    "WEBGL_TRACE_TYPES",
    "active_note_card",
    "brand",
    "has_webgl_trace",
    "install_webgl_guard",
    "is_apptest_session",
    "panel",
    "panel_note",
    "should_defer_webgl",
    "show_only",
    "webgl_defer_context",
]

TAB_KEY = "replication_tab"
OPEN_STAGE_KEY = "_replication_open_stage"
RENDERING_STAGE_KEY = "_replication_rendering_stage"
FORCE_WEBGL_DEFER_KEY = "_replication_force_webgl_defer"
WEBGL_TRACE_TYPES: frozenset[str] = frozenset(
    {
        "surface",
        "scatter3d",
        "mesh3d",
        "cone",
        "streamtube",
        "volume",
        "isosurface",
        "scattergl",
        "heatmapgl",
        "splom",
        "parcoords",
        "pointcloud",
        "scatterpolargl",
    }
)
_DEFER_WEBGL_CTX: ContextVar[bool] = ContextVar("_rep_defer_webgl", default=False)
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


def _trace_type(trace: Any) -> str:
    if isinstance(trace, dict):
        return str(trace.get("type", "")).lower()
    return str(getattr(trace, "type", "")).lower()


def has_webgl_trace(fig: Any) -> bool:
    """Return True when ``fig`` mounts at least one Plotly WebGL trace or 3D scene."""
    if fig is None:
        return False
    traces = fig.get("data") if isinstance(fig, dict) else getattr(fig, "data", None)
    if traces is not None:
        for tr in traces:
            if _trace_type(tr) in WEBGL_TRACE_TYPES:
                return True
    frames = (
        fig.get("frames") if isinstance(fig, dict) else getattr(fig, "frames", None)
    )
    if frames:
        for frame in frames:
            fdata = (
                frame.get("data")
                if isinstance(frame, dict)
                else getattr(frame, "data", None)
            )
            if fdata:
                for tr in fdata:
                    if _trace_type(tr) in WEBGL_TRACE_TYPES:
                        return True
    layout = (
        fig.get("layout") if isinstance(fig, dict) else getattr(fig, "layout", None)
    )
    if isinstance(layout, dict):
        return any(k.startswith("scene") for k in layout)
    if layout is not None and hasattr(layout, "to_plotly_json"):
        layout_json = layout.to_plotly_json()
        if isinstance(layout_json, dict):
            return any(k.startswith("scene") for k in layout_json)
    return False


def is_apptest_session() -> bool:
    """Return True inside Streamlit's headless ``AppTest`` harness."""
    ctx = get_script_run_ctx()
    if ctx is None:
        return False
    if getattr(ctx, "session_id", None) == "test session id":
        return True
    try:
        return "$$STREAMLIT_INTERNAL_KEY_TESTING" in st.session_state
    except (AttributeError, KeyError, RuntimeError, TypeError):
        return False


def should_defer_webgl(
    rendering_stage: str | None,
    open_stage: str | None,
) -> bool:
    """Defer mounting WebGL charts in hidden tabs during live browser sessions.

    All five tabs execute on every rerun to preserve sidebar widgets and the
    ``ReplicationState`` chain, yet mounting every hidden 3D surface at once
    exhausts Chromium's 16-context WebGL cap and leaves active 3D charts blank.
    Inside headless ``AppTest`` (which inspects hidden tabs without firing tab
    click reruns), WebGL charts still render unless ``FORCE_WEBGL_DEFER_KEY``
    is explicitly set to ``True``.
    """
    if not rendering_stage or not open_stage or rendering_stage == open_stage:
        return False
    try:
        forced = st.session_state.get(FORCE_WEBGL_DEFER_KEY)
    except (AttributeError, KeyError, RuntimeError, TypeError):
        forced = None
    if isinstance(forced, bool):
        return forced
    return not is_apptest_session()


@contextlib.contextmanager
def webgl_defer_context(defer: bool) -> Iterator[None]:
    """Scope WebGL deferral for the currently rendering tab."""
    token = _DEFER_WEBGL_CTX.set(defer)
    try:
        yield
    finally:
        _DEFER_WEBGL_CTX.reset(token)


def _wrap_plotly_for_webgl(orig: Callable[..., Any]) -> Callable[..., Any]:
    if getattr(orig, "_rep_webgl_guard", False):
        return orig

    @functools.wraps(orig)
    def wrapper(*args: Any, **kwargs: Any) -> Any:
        if _DEFER_WEBGL_CTX.get():
            idx = 1 if (args and isinstance(args[0], DeltaGenerator)) else 0
            fig = args[idx] if len(args) > idx else kwargs.get("figure_or_data")
            if has_webgl_trace(fig):
                dg = args[0] if (args and isinstance(args[0], DeltaGenerator)) else st
                return dg.empty()
        return orig(*args, **kwargs)

    wrapper._rep_webgl_guard = True  # type: ignore[attr-defined]
    return wrapper


def install_webgl_guard() -> None:
    """Idempotently guard ``st.plotly_chart`` against hidden-tab WebGL mounts."""
    if hasattr(st, "plotly_chart"):
        st.plotly_chart = _wrap_plotly_for_webgl(st.plotly_chart)
    if hasattr(DeltaGenerator, "plotly_chart"):
        DeltaGenerator.plotly_chart = _wrap_plotly_for_webgl(  # type: ignore[method-assign]
            DeltaGenerator.plotly_chart
        )


def uninstall_webgl_guard() -> None:
    """Remove any ``_wrap_plotly_for_webgl`` wrapper from Streamlit."""
    for target in (st, DeltaGenerator):
        fn = getattr(target, "plotly_chart", None)
        while (
            fn is not None
            and getattr(fn, "_rep_webgl_guard", False)
            and hasattr(fn, "__wrapped__")
        ):
            fn = fn.__wrapped__
        if fn is not None and getattr(target, "plotly_chart", None) is not fn:
            target.plotly_chart = fn  # type: ignore[method-assign]

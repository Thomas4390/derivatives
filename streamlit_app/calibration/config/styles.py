"""Calibration-app CSS overrides (Streamlit 1.67 responsive & WCAG AA).

Layered on top of ``streamlit_app.simulation.config.styles.inject_styles()``
without modifying the simulation app's stylesheet. Fixes:
- Streamlit 1.67 sidebar sizing (replaces the dead ``[aria-expanded="true"]``
  selector with a responsive desktop media query while keeping mobile free);
- Compact 7-tab strip so all 7 tabs (including ``📚 Theory``) fit at 1440 px
  without horizontal overflow;
- WCAG 2.1 AA contrast (>= 4.5:1) on metric subtexts, header badge, primary
  buttons, selected tabs, and active pills.
"""

from __future__ import annotations

import streamlit as st

CALIBRATION_OVERRIDES_CSS = """
<style>
/* Responsive sidebar sizing compatible with Streamlit >= 1.67 */
@media (min-width: 992px) {
    section[data-testid="stSidebar"] {
        min-width: 340px !important;
        max-width: 380px !important;
    }
}
@media (max-width: 991px) {
    section[data-testid="stSidebar"] {
        min-width: 0 !important;
        width: auto !important;
    }
}

/* Compact 7-tab bar so all 7 tabs fit cleanly at 1440px desktop width */
.stTabs [role="tablist"] {
    gap: 0.15rem !important;
    padding: 0.25rem !important;
    flex-wrap: nowrap;
}
.stTabs [role="tab"] {
    padding: 0.45rem 0.78rem !important;
    font-size: 0.83rem !important;
    white-space: nowrap !important;
    color: #334155 !important;
}
.stTabs [role="tab"][aria-selected="true"] {
    background: linear-gradient(135deg, #0f766e 0%, #115e59 100%) !important;
    color: #ffffff !important;
}

/* WCAG 2.1 AA contrast >= 4.5:1 */
.metric-card .label {
    color: #475569 !important;
}
.metric-card .subtext {
    color: #475569 !important;
}
.compact-header-left p {
    color: rgba(255, 255, 255, 0.96) !important;
}
.compact-header-badge,
.header-badge {
    background: rgba(15, 23, 42, 0.78) !important;
    color: #fde68a !important;
    border: 1px solid rgba(253, 230, 138, 0.35);
}
.stButton > button[kind="primary"],
button[data-testid="stBaseButton-primary"] {
    background: #0f766e !important;
    border-color: #0f766e !important;
    color: #ffffff !important;
}
.stButton > button[kind="primary"]:hover,
button[data-testid="stBaseButton-primary"]:hover {
    background: #115e59 !important;
    border-color: #115e59 !important;
    color: #ffffff !important;
}
button[data-testid="stBaseButton-pillsActive"],
button[data-testid="stBaseButton-segmented_controlActive"] {
    background-color: #f0fdfa !important;
    color: #0f766e !important;
    border-color: #0f766e !important;
}
.param-group-header,
.sidebar-header {
    color: #0f766e !important;
}
</style>
"""


def inject_calibration_styles() -> None:
    """Inject calibration-specific responsive and WCAG AA CSS overrides."""
    st.markdown(CALIBRATION_OVERRIDES_CSS, unsafe_allow_html=True)

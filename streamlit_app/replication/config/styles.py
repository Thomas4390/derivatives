"""
Styles of the replication app
=============================

Single source of truth: the palette, the base CSS (tab pills, sliders, cards)
and the HTML helpers come from ``streamlit_app/simulation/config/styles.py`` and
are re-exported here. This module only adds the replication-specific CSS
(stepper, « à recalculer » banner, theory box, « prédis d'abord » card) and the
French footer naming the active simulation engine. That CSS reuses the
vocabulary of the other apps: metric cards, flat sidebar sections with small
capitalised labels, banners with a 4 px left accent.

Author: Thomas Vaudescal
Created: 2026
"""

from __future__ import annotations

import html
import inspect

import streamlit as st

from streamlit_app.simulation.config.styles import (
    COLORS,
    CUSTOM_CSS,
    info_box_html,
    metric_card_html,
    render_compact_header,
    render_header,
    render_metric_row,
    section_header_html,
)
from streamlit_app.simulation.config.styles import inject_styles as _inject_base

__all__ = [
    "COLORS",
    "CUSTOM_CSS",
    "METRIC_LABEL_MAX_CHARS",
    "PLOTLY_PAUSE_GUARD_HTML",
    "REPLICATION_CSS",
    "engine_label",
    "footer_html",
    "info_box_html",
    "inject_styles",
    "metric_card_html",
    "render_compact_header",
    "render_header",
    "render_metric_row",
    "section_header_html",
    "stale_banner_html",
]

_ENGINE_NAMES = {"rust": "Rust", "numba": "Numba (repli)"}

# Metric labels must fit their column without an ellipsis. Metric and
# term-sheet rows sit in a « field grid » (CSS below) whose columns never get
# narrower than 200 px: four per line at 1440 px (about 213 px each), two per
# line at 1024 px with the sidebar open (about 237 px each). Each metric is a
# card (padding 0.9 rem a side and a 1 px border, 31 px in all). Take off the
# help icon (24 px), and 158 px remain at the 12.8 px card label (about
# 0.55 em, 7 px per glyph): 22 characters. The label stays in sentence case,
# since capitals would not fit. The unit rides the value.
METRIC_LABEL_MAX_CHARS = 22

# Shades of the shared stylesheet (``CUSTOM_CSS``) that ``COLORS`` does not
# name: the grey of the metric-card labels, the teal tint of ``.info-box``.
_LABEL_GREY = "#64748b"
_INFO_BG = "#f0fdfa"
_INFO_BORDER = "#99f6e4"
_CARD_SHADOW = "0 1px 3px rgba(0, 0, 0, 0.08), 0 1px 2px rgba(0, 0, 0, 0.06)"
_CARD_SHADOW_HOVER = (
    "0 4px 6px -1px rgba(0, 0, 0, 0.1), 0 2px 4px -1px rgba(0, 0, 0, 0.06)"
)

REPLICATION_CSS = f"""
<style>
    /* ========== Layout breathing room & browser surfaces ========== */
    ::selection {{
        background: rgba(13, 148, 136, 0.16);
        color: {COLORS["text_primary"]};
    }}
    [data-testid="stMainBlockContainer"] {{
        padding: 3.25rem 2.25rem 3rem 2.25rem!important;
    }}
    section[data-testid="stSidebar"][aria-expanded="true"],
    section[data-testid="stSidebar"][data-collapsed="false"] {{
        min-width: 368px!important;
        width: 368px!important;
    }}
    section[data-testid="stSidebar"] > div:first-child,
    section[data-testid="stSidebar"] [data-testid="stSidebarContent"] {{
        width: 100%!important;
        max-width: 100%!important;
        box-sizing: border-box;
    }}
    section[data-testid="stSidebar"] [data-testid="stSidebarContent"] {{
        padding-left: 0.65rem!important;
        padding-right: 0.65rem!important;
        box-sizing: border-box;
    }}
    section[data-testid="stSidebar"] [data-testid="stSidebarHeader"],
    section[data-testid="stSidebar"] [data-testid="stSidebarUserContent"] {{
        padding-left: 0.2rem!important;
        padding-right: 0.2rem!important;
        box-sizing: border-box;
    }}
    section[data-testid="stSidebar"] [data-testid="stHorizontalBlock"] {{
        gap: 0.5rem!important;
    }}
    section[data-testid="stSidebar"] [data-testid="stColumn"] {{
        min-width: 0!important;
    }}
    section[data-testid="stSidebar"] [data-testid="stWidgetLabel"] {{
        display: flex;
        align-items: flex-start;
        gap: 0.25rem;
        width: 100%;
        max-width: 100%;
        min-height: 1.35rem;
    }}
    section[data-testid="stSidebar"] [data-testid="stWidgetLabel"] > div {{
        min-width: 0;
        flex: 1 1 auto;
    }}
    section[data-testid="stSidebar"] [data-testid="stWidgetLabel"] p {{
        font-size: 0.78rem!important;
        line-height: 1.25!important;
        white-space: normal!important;
        overflow-wrap: break-word!important;
        word-break: normal!important;
        text-wrap: pretty;
    }}
    section[data-testid="stSidebar"] [data-testid="stTooltipIcon"] {{
        flex-shrink: 0!important;
    }}
    /* Streamlit 1.67 wraps buttons that carry help=... inside an inline-flex
       stTooltipIcon span, which shrinks width="stretch" buttons to fit-content.
       Expand those wrappers so stretched sidebar buttons fill their column. */
    section[data-testid="stSidebar"] [data-testid="stButton"] [data-testid="stTooltipIcon"],
    section[data-testid="stSidebar"] [data-testid="stButton"] [data-testid="stTooltipHoverTarget"] {{
        display: flex!important;
        width: 100%!important;
        flex: 1 1 auto!important;
    }}
    section[data-testid="stSidebar"] [data-testid="stButton"] button {{
        max-width: 100%!important;
        height: auto!important;
    }}
    section[data-testid="stSidebar"] [data-testid="stButton"] button p,
    section[data-testid="stSidebar"] [data-testid="stRadio"] p,
    section[data-testid="stSidebar"] [data-testid="stCheckbox"] p {{
        white-space: normal!important;
        overflow-wrap: break-word!important;
        word-break: normal!important;
        line-height: 1.25!important;
    }}
    section[data-testid="stSidebar"] [data-testid="stNumberInput"] button {{
        width: 1.55rem!important;
        min-width: 1.55rem!important;
        padding: 0!important;
    }}
    section[data-testid="stSidebar"] [data-testid="stNumberInput"] input {{
        padding-left: 0.45rem!important;
        padding-right: 0.25rem!important;
    }}
    /* Graceful overflow handling for sidebar selectboxes (Streamlit 1.67 React Aria
       ComboBox + BaseWeb fallback): clean ellipsis inside the single-line input and
       balanced multi-line wrapping inside open dropdown menus. */
    section[data-testid="stSidebar"] [data-testid="stSelectbox"] .react-aria-ComboBox [role="group"] {{
        min-height: 2.35rem!important;
    }}
    section[data-testid="stSidebar"] [data-testid="stSelectbox"] input[role="combobox"] {{
        font-size: 0.83rem!important;
        padding-left: 0.55rem!important;
        padding-right: 0.35rem!important;
        overflow: hidden!important;
        text-overflow: ellipsis!important;
        white-space: nowrap!important;
        -webkit-mask-image: linear-gradient(90deg, #000 calc(100% - 22px), transparent 100%);
        mask-image: linear-gradient(90deg, #000 calc(100% - 22px), transparent 100%);
    }}
    section[data-testid="stSidebar"] [data-testid="stSelectbox"] [data-baseweb="select"] > div {{
        height: auto!important;
        min-height: 2.35rem!important;
        padding: 0.3rem 0.28rem 0.3rem 0.48rem!important;
        font-size: 0.83rem!important;
        align-items: center!important;
    }}
    section[data-testid="stSidebar"] [data-testid="stSelectbox"] [data-baseweb="select"] > div > div:first-child {{
        white-space: normal!important;
        overflow: visible!important;
        text-overflow: clip!important;
        line-height: 1.28!important;
        overflow-wrap: break-word!important;
        word-break: normal!important;
        min-width: 0!important;
    }}
    section[data-testid="stSidebar"] [data-testid="stSelectbox"] [data-baseweb="select"] > div > div:first-child div {{
        white-space: normal!important;
        overflow: visible!important;
        text-overflow: clip!important;
        line-height: 1.28!important;
    }}
    section[data-testid="stSidebar"] [data-testid="stSelectbox"] [data-baseweb="select"] svg {{
        width: 1rem!important;
        height: 1rem!important;
        flex-shrink: 0!important;
    }}
    [role="listbox"] [role="option"],
    [data-baseweb="popover"] [role="option"],
    [data-baseweb="menu"] li {{
        white-space: normal!important;
        line-height: 1.32!important;
        height: auto!important;
        min-height: 2.15rem!important;
        padding-top: 0.42rem!important;
        padding-bottom: 0.42rem!important;
        overflow-wrap: break-word!important;
        word-break: normal!important;
    }}
    [role="listbox"] [role="option"] * {{
        white-space: normal!important;
        overflow: visible!important;
        text-overflow: clip!important;
    }}
    .st-key-rep_structure_cfg_sheet [data-testid="stHorizontalBlock"] {{
        gap: 0.5rem!important;
    }}
    [data-testid="stElementContainer"]:has(> .stMarkdown style:only-child) {{
        display: none;
    }}

    /* ========== Stepper ========== */
    .rep-stepper {{
        display: grid;
        grid-template-columns: repeat(5, minmax(0, 1fr));
        gap: 0.45rem;
        margin: 0.1rem 0 0.6rem 0;
        min-height: 2.95rem;
    }}
    .rep-step {{
        min-width: 0;
        display: flex;
        align-items: center;
        gap: 0.48rem;
        padding: 0.42rem 0.62rem;
        border-radius: 999px;
        border: 1px solid {COLORS["border"]};
        background: {COLORS["background_alt"]};
        transition: background 0.2s ease, border-color 0.2s ease;
    }}
    .rep-step-index {{
        flex: none;
        width: 1.45rem;
        height: 1.45rem;
        border-radius: 999px;
        display: grid;
        place-items: center;
        font-size: 0.76rem;
        font-weight: 700;
        color: {COLORS["text_secondary"]};
        background: {COLORS["border"]};
    }}
    .rep-step-body {{
        display: flex;
        flex-direction: column;
        min-width: 0;
        line-height: 1.15;
    }}
    .rep-step-label {{
        font-size: 0.82rem;
        font-weight: 600;
        color: {COLORS["text_primary"]};
        white-space: nowrap;
        overflow: hidden;
        text-overflow: ellipsis;
    }}
    .rep-step-status {{
        font-size: 0.7rem;
        color: {COLORS["text_muted"]};
        white-space: nowrap;
        overflow: hidden;
        text-overflow: ellipsis;
    }}
    @container (max-width: 780px) {{
        .rep-stepper {{
            grid-template-columns: repeat(auto-fit, minmax(8.5rem, 1fr));
        }}
    }}
    @media (max-width: 900px) {{
        .rep-stepper {{
            grid-template-columns: repeat(auto-fit, minmax(8.5rem, 1fr));
        }}
    }}
    .rep-step.ready {{
        background: {COLORS["success_bg"]};
        border-color: {COLORS["success"]};
    }}
    .rep-step.ready .rep-step-index {{
        background: {COLORS["primary"]};
        color: #ffffff;
    }}
    .rep-step.ready .rep-step-status {{ color: {COLORS["primary_dark"]}; }}
    .rep-step.stale {{
        background: {COLORS["warning_bg"]};
        border-color: {COLORS["warning"]};
    }}
    .rep-step.stale .rep-step-index {{
        background: {COLORS["warning"]};
        color: #ffffff;
    }}
    .rep-step.stale .rep-step-status {{ color: {COLORS["accent_dark"]}; }}
    .rep-step.invalid {{
        background: {COLORS["danger_bg"]};
        border-color: {COLORS["danger"]};
    }}
    .rep-step.invalid .rep-step-index {{
        background: {COLORS["danger"]};
        color: #ffffff;
    }}
    .rep-step.invalid .rep-step-status {{ color: {COLORS["danger"]}; font-weight: 600; }}

    /* ========== Theory box (st.expander titled "Théorie · ...") ========== */
    [data-testid="stExpander"] details summary p {{ font-weight: 600; }}

    /* ========== Predict-first card, viewpoint banner, why note ==========
       One recipe: 1 px border, 8 px radius, no one-sided accent bar.
       The card is white like the
       .stats-card, the two notes take the teal tint of the .info-box. */
    .rep-predict {{
        background: {COLORS["background"]};
        border: 1px solid {COLORS["border"]};
        border-radius: 8px;
        box-shadow: {_CARD_SHADOW};
        padding: 0.75rem 1rem;
        margin: 0.75rem 0 0.5rem 0;
    }}
    .rep-predict-kicker {{
        font-size: 0.7rem;
        font-weight: 700;
        letter-spacing: 0.05em;
        text-transform: uppercase;
        color: {COLORS["primary"]};
    }}
    .rep-predict-question {{
        font-size: 0.95rem;
        font-weight: 600;
        color: {COLORS["text_primary"]};
        margin-top: 0.25rem;
    }}
    /* ========== Outcome key (tabs/journeys.py) ========== */
    .rep-key-wrap {{
        container-type: inline-size;
    }}
    /* Higher specificity than the markdown table rules of Streamlit. */
    div.rep-key-wrap table.rep-key th,
    div.rep-key-wrap table.rep-key td {{
        border-left: none;
        border-right: none;
        border-top: none;
        background: transparent;
    }}
    .rep-key {{
        width: 100%;
        border-collapse: collapse;
        margin: 0.25rem 0 0.25rem 0;
        font-size: 0.84rem;
        line-height: 1.4;
        color: {COLORS["text_secondary"]};
    }}
    .rep-key th {{
        text-align: left;
        font-size: 0.75rem;
        font-weight: 600;
        color: {_LABEL_GREY};
        padding: 0 0.75rem 0.4rem 0;
        border-bottom: 1px solid {COLORS["border"]};
    }}
    .rep-key td {{
        vertical-align: top;
        padding: 0.55rem 0.75rem 0.55rem 0;
        border-bottom: 1px solid {COLORS["border_light"]};
    }}
    .rep-key td.rep-key-name {{
        width: 11rem;
        font-weight: 600;
        color: {COLORS["text_primary"]};
    }}
    .rep-key-label {{
        display: grid;
        grid-template-columns: 0.7rem 1fr;
        column-gap: 0.5rem;
        align-items: baseline;
    }}
    .rep-key-dot {{
        width: 0.7rem;
        height: 0.7rem;
        border-radius: 50%;
        align-self: center;
    }}
    .rep-key-share {{
        grid-column: 2;
        font-weight: 500;
        font-variant-numeric: tabular-nums;
        color: {_LABEL_GREY};
    }}
    .rep-key-absent td {{
        opacity: 0.55;
    }}
    @container (max-width: 640px) {{
        .rep-key thead {{ display: none; }}
        .rep-key tr, .rep-key td {{ display: block; width: auto; }}
        .rep-key td {{ border-bottom: none; padding: 0.15rem 0; }}
        .rep-key tr {{ padding: 0.5rem 0; border-bottom: 1px solid {COLORS["border"]}; }}
        .rep-key td.rep-key-name {{ width: auto; }}
        .rep-key td[data-label]::before {{
            content: attr(data-label);
            font-weight: 600;
            color: {COLORS["text_primary"]};
        }}
    }}
    /* ========== Point-of-view toggle (components/viewpoint.py) ==========
       Each option of the keyed radio is a wrapper div (label + caption): it
       becomes a card, the radio dot is hidden, and the after pseudo-element of the label covers
       the whole card so a click on the caption selects it too. */
    .st-key-replication_viewpoint [role="radiogroup"] {{
        display: grid;
        grid-template-columns: 1fr 1fr;
        gap: 0.5rem;
        width: 100%;
    }}
    .st-key-replication_viewpoint [role="radiogroup"] > div {{
        position: relative;
        display: flex;
        flex-direction: column;
        justify-content: center;
        height: 100%;
        margin: 0;
        padding: 0.44rem 0.72rem;
        border: 1px solid {COLORS["border"]};
        border-radius: 10px;
        background: #ffffff;
        transition: border-color 0.15s ease, background 0.15s ease;
    }}
    .st-key-replication_viewpoint [role="radiogroup"] > div:hover {{
        border-color: {COLORS["primary_light"]};
    }}
    .st-key-replication_viewpoint [role="radiogroup"] > div[data-selected="true"] {{
        border-color: {COLORS["primary"]};
        background: {_INFO_BG};
        box-shadow: inset 0 0 0 1px {COLORS["primary"]};
    }}
    .st-key-replication_viewpoint label[data-testid="stRadioOption"] {{
        position: static;
        margin: 0;
        cursor: pointer;
    }}
    .st-key-replication_viewpoint label[data-testid="stRadioOption"]::after {{
        content: "";
        position: absolute;
        inset: 0;
        z-index: 1;
    }}
    .st-key-replication_viewpoint label[data-testid="stRadioOption"] > div > div:first-child {{
        display: none;
    }}
    .st-key-replication_viewpoint label[data-testid="stRadioOption"] p {{
        font-weight: 600;
        color: {COLORS["text_primary"]};
    }}
    .st-key-replication_viewpoint [data-testid="stRadioCaption"] {{
        padding-left: 0;
        margin-top: 0.1rem;
    }}
    .st-key-replication_viewpoint [data-testid="stRadioCaption"] p {{
        color: {_LABEL_GREY};
        font-size: 0.78rem;
        line-height: 1.3;
    }}
    .rep-viewpoint {{
        background: {_INFO_BG};
        border: 1px solid {_INFO_BORDER};
        border-radius: 8px;
        padding: 0.48rem 0.8rem;
        margin: 0;
        font-size: 0.84rem;
        line-height: 1.38;
        font-weight: 500;
        color: {COLORS["primary_dark"]};
    }}
    /* ========== Stat cards (components/stat_strip.py) ==========
       Uniform with .metric-card across the other three apps: white card,
       slate border, soft shadow and lift on hover, uppercase slate label,
       bold JetBrains Mono value in balanced zero-orphan grids. */
    .rep-stats-wrap {{
        container-type: inline-size;
        margin: 0.4rem 0 0.95rem 0;
    }}
    .rep-stats {{
        display: grid;
        grid-template-columns: repeat(auto-fit, minmax(10.5rem, 1fr));
        gap: 0.75rem;
    }}
    .rep-stats-2 {{
        grid-template-columns: repeat(2, minmax(0, 1fr));
    }}
    .rep-stats-3 {{
        grid-template-columns: repeat(3, minmax(0, 1fr));
    }}
    .rep-stats-4 {{
        grid-template-columns: repeat(4, minmax(0, 1fr));
    }}
    .rep-stats-5 {{
        grid-template-columns: repeat(5, minmax(0, 1fr));
    }}
    .rep-stats-6 {{
        grid-template-columns: repeat(3, minmax(0, 1fr));
    }}
    @container (max-width: 780px) {{
        .rep-stats-5 {{
            grid-template-columns: repeat(auto-fit, minmax(9.2rem, 1fr));
        }}
        .rep-stats-4 {{
            grid-template-columns: repeat(2, minmax(0, 1fr));
        }}
    }}
    @container (max-width: 560px) {{
        .rep-stats-3,
        .rep-stats-6 {{
            grid-template-columns: repeat(2, minmax(0, 1fr));
        }}
    }}
    .rep-stat {{
        display: flex;
        flex-direction: column;
        justify-content: space-between;
        min-width: 0;
        background: {COLORS["background"]};
        border: 1px solid {COLORS["border"]};
        border-radius: 12px;
        box-shadow: {_CARD_SHADOW};
        padding: 0.78rem 0.95rem;
        height: 100%;
        transition: box-shadow 0.2s ease, transform 0.2s ease, border-color 0.2s ease;
    }}
    .rep-stat[title] {{
        cursor: help;
    }}
    .rep-stat:hover {{
        box-shadow: {_CARD_SHADOW_HOVER};
        border-color: {COLORS["primary_light"]};
        transform: translateY(-2px);
    }}
    .rep-stat-label {{
        font-size: 0.7rem;
        font-weight: 600;
        color: {_LABEL_GREY};
        text-transform: uppercase;
        letter-spacing: 0.04em;
        line-height: 1.28;
        margin-bottom: 0.36rem;
    }}
    .rep-stat-value {{
        font-family: 'JetBrains Mono', monospace;
        font-size: clamp(0.98rem, 1.32vw, 1.28rem);
        font-weight: 700;
        color: {COLORS["text_primary"]};
        font-variant-numeric: tabular-nums;
        line-height: 1.22;
        overflow-wrap: break-word;
    }}
    .rep-spread-banner {{
        display: flex;
        flex-wrap: wrap;
        align-items: center;
        justify-content: space-between;
        gap: 0.6rem;
        background: {_INFO_BG};
        border: 1px solid {_INFO_BORDER};
        border-radius: 10px;
        padding: 0.6rem 0.95rem;
        margin: 0.25rem 0 0.7rem 0;
    }}
    .rep-spread-label {{
        font-size: 0.76rem;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.04em;
        color: {COLORS["primary_dark"]};
    }}
    .rep-spread-value {{
        font-family: 'JetBrains Mono', monospace;
        font-variant-numeric: tabular-nums;
        font-size: 0.94rem;
        font-weight: 700;
        color: {COLORS["text_primary"]};
    }}
    .rep-spread-hint {{
        font-size: 0.8rem;
        color: {COLORS["text_secondary"]};
        flex-basis: 100%;
    }}
    .rep-empty-gate {{
        background: #ffffff;
        border: 1px solid {COLORS["border"]};
        border-radius: 12px;
        box-shadow: {_CARD_SHADOW};
        padding: 1rem 1.15rem;
        margin: 0.5rem 0 1rem 0;
    }}
    .rep-stat-loss {{
        border-top: 3px solid {COLORS["danger"]};
    }}
    .rep-stat-loss .rep-stat-value {{ color: {COLORS["danger"]}; }}
    .rep-stat-gain {{
        border-top: 3px solid {COLORS["success"]};
    }}
    .rep-stat-gain .rep-stat-value {{ color: {COLORS["success"]}; }}
    .rep-example {{
        font-size: 0.85rem;
        color: {COLORS["text_secondary"]};
        margin: 0.35rem 0 1rem 0;
    }}
    .rep-predict-why {{
        background: {_INFO_BG};
        border: 1px solid {_INFO_BORDER};
        border-radius: 8px;
        padding: 0.6rem 0.9rem;
        margin: 0.5rem 0 0.75rem 0;
        font-size: 0.9rem;
        color: {COLORS["primary_dark"]};
    }}

    /* ========== Metric cards ==========
       The native st.metric of the tabs drawn as the .metric-card of the other
       apps: white card, slate border, soft shadow and lift on hover, grey
       label, JetBrains Mono value. The label keeps sentence case
       (METRIC_LABEL_MAX_CHARS). The doubled test-id outranks Streamlit's own
       class without an important flag. */
    div[data-testid="stMetric"] {{
        background: {COLORS["background"]};
        border: 1px solid {COLORS["border"]};
        border-radius: 12px;
        box-shadow: {_CARD_SHADOW};
        padding: 0.75rem 0.9rem;
        height: 100%;
        transition: box-shadow 0.2s ease, transform 0.2s ease;
    }}
    div[data-testid="stMetric"]:hover {{
        box-shadow: {_CARD_SHADOW_HOVER};
        transform: translateY(-2px);
    }}
    div[data-testid="stMetric"] [data-testid="stMetricLabel"] p {{
        font-size: 0.8rem;
        font-weight: 600;
        color: {_LABEL_GREY};
    }}
    div[data-testid="stMetric"] [data-testid="stMetricValue"] {{
        font-family: 'JetBrains Mono', monospace;
        font-size: 1.5rem;
        font-weight: 700;
        line-height: 1.2;
        color: {COLORS["text_primary"]};
    }}

    /* ========== Chart grid ==========
       Two charts side by side only while each column keeps the 420 px the
       chart titles are budgeted for (charts/viz/layout.py). Narrower, they
       wrap to full width. Wrap a row in st.container(key="rep_chart_grid_…").
       The attribute + test-id selectors outrank the column class without an important flag. */
    [class*="st-key-rep_chart_grid"] [data-testid="stHorizontalBlock"] {{
        flex-wrap: wrap;
    }}
    [class*="st-key-rep_chart_grid"] [data-testid="stColumn"] {{
        flex: 1 1 420px;
        min-width: min(100%, 420px);
    }}

    /* ========== Field grid ==========
       Metric and input rows: four per line while each column keeps 200 px,
       two per line below (see METRIC_LABEL_MAX_CHARS).
       Wrap a row in st.container(key="rep_field_grid_…"). */
    [class*="st-key-rep_field_grid"] [data-testid="stHorizontalBlock"] {{
        flex-wrap: wrap;
    }}
    [class*="st-key-rep_field_grid"] [data-testid="stColumn"] {{
        flex: 1 1 200px;
        min-width: min(100%, 200px);
    }}

    /* ========== Side grid ==========
       A chart next to a narrow panel: the column weights hold while both
       keep their minimum, then the panel wraps under the chart.
       Wrap a row in st.container(key="rep_side_grid_…"). */
    [class*="st-key-rep_side_grid"] [data-testid="stHorizontalBlock"] {{
        flex-wrap: wrap;
    }}
    [class*="st-key-rep_side_grid"] [data-testid="stColumn"] {{
        min-width: min(100%, 300px);
    }}

    /* ========== Sidebar ==========
       As in options_greeks: a centred brand block over a thin rule, then flat
       sections on the sidebar background, each opened by an icon and a small
       capitalised slate label, and closed by the same thin rule. */
    .rep-brand {{
        text-align: center;
        padding: 0.75rem 0 1.25rem 0;
        margin-bottom: 0.25rem;
        border-bottom: 1px solid {COLORS["border"]};
    }}
    .rep-brand-icon {{
        display: block;
        font-size: 1.75rem;
        margin-bottom: 0.25rem;
    }}
    .rep-brand-title {{
        font-size: 1rem;
        font-weight: 600;
        color: {COLORS["secondary"]};
    }}
    .rep-brand-sub {{
        font-size: 0.7rem;
        color: {COLORS["text_muted"]};
        margin-top: 0.15rem;
    }}
    /* The markdown container sets the paragraph size: outrank it. */
    [data-testid="stMarkdownContainer"] p.rep-panel-note {{
        font-size: 0.8rem;
        line-height: 1.4;
        color: {_LABEL_GREY};
        margin: -0.25rem 0 0.4rem 0;
    }}
    /* The note reminder sits above the panel of the open tab: close it with
       the rule that separates two sections in the other sidebars. */
    .st-key-rep_panel_summary {{
        padding-bottom: 0.75rem;
        border-bottom: 1px solid {COLORS["border"]};
    }}
    .rep-panel-title {{
        display: flex;
        align-items: center;
        gap: 0.5rem;
        margin: 0.25rem 0 0.25rem 0;
    }}
    .rep-panel-icon {{ font-size: 1rem; }}
    .rep-panel-label {{
        font-size: 0.75rem;
        font-weight: 700;
        letter-spacing: 0.05em;
        text-transform: uppercase;
        color: {COLORS["text_secondary"]};
    }}

    /* ========== Chart reading line ========== */
    .rep-read {{
        font-size: 0.86rem;
        color: {COLORS["text_secondary"]};
        margin: 0.1rem 0 0.6rem 0;
    }}

    /* ========== Hedge configuration panel & buttons ========== */
    .st-key-hedge_mode {{
        width: 100%;
        margin-bottom: 0.55rem;
    }}
    .st-key-hedge_mode [data-testid="stRadio"] {{
        width: 100%;
    }}
    .st-key-hedge_mode [data-testid="stWidgetLabel"] p {{
        font-size: 0.76rem;
        font-weight: 600;
        color: {COLORS["text_secondary"]};
        margin-bottom: 0.35rem;
    }}
    .st-key-hedge_mode [role="radiogroup"] {{
        display: grid!important;
        grid-template-columns: minmax(0, 1fr)!important;
        gap: 4px;
        width: 100%!important;
        padding: 4px;
        border-radius: 12px;
        background: {COLORS["border_light"]};
        border: 1px solid {COLORS["border"]};
        box-sizing: border-box;
    }}
    .st-key-hedge_mode [role="radiogroup"] > div {{
        position: relative;
        width: 100%!important;
        max-width: 100%!important;
        box-sizing: border-box;
        margin: 0;
        padding: 0.48rem 0.68rem;
        border-radius: 8px;
        border: 1px solid transparent;
        background: transparent;
        transition: background 0.15s ease, border-color 0.15s ease, box-shadow 0.15s ease;
    }}
    .st-key-hedge_mode [role="radiogroup"] > div:not([data-selected="true"]):hover {{
        background: #ffffff;
        border-color: {COLORS["border"]};
    }}
    .st-key-hedge_mode [role="radiogroup"] > div[data-selected="true"] {{
        background: {COLORS["primary"]};
        border-color: {COLORS["primary_dark"]};
        box-shadow: 0 2px 6px rgba(13, 148, 136, 0.22);
    }}
    .st-key-hedge_mode label[data-testid="stRadioOption"] {{
        position: static;
        width: 100%;
        margin: 0;
        cursor: pointer;
    }}
    .st-key-hedge_mode label[data-testid="stRadioOption"]::after {{
        content: "";
        position: absolute;
        inset: 0;
        z-index: 1;
    }}
    .st-key-hedge_mode label[data-testid="stRadioOption"] > div > div:first-child {{
        display: none;
    }}
    .st-key-hedge_mode label[data-testid="stRadioOption"] p {{
        font-size: 0.84rem;
        font-weight: 600;
        color: {COLORS["text_primary"]};
        line-height: 1.25;
    }}
    .st-key-hedge_mode [data-testid="stRadioCaption"] {{
        padding-left: 0;
        margin-top: 0.12rem;
    }}
    .st-key-hedge_mode [data-testid="stRadioCaption"] p {{
        font-size: 0.74rem;
        line-height: 1.3;
        color: {_LABEL_GREY};
    }}
    .st-key-hedge_mode [data-selected="true"] label[data-testid="stRadioOption"] p {{
        color: #ffffff;
    }}
    .st-key-hedge_mode [data-selected="true"] [data-testid="stRadioCaption"] p {{
        color: rgba(255, 255, 255, 0.88);
    }}
    .st-key-hedge_mode label[data-testid="stRadioOption"][data-focus-visible="true"] {{
        outline: 2px solid {COLORS["primary_dark"]};
        outline-offset: 2px;
        border-radius: 8px;
    }}

    /* Grouped sidebar cards across all five tabs */
    .st-key-rep_structure_cfg_product,
    .st-key-rep_structure_cfg_sheet,
    .st-key-rep_structure_cfg_margin,
    .st-key-rep_structure_cfg_spot,
    .st-key-rep_price_cfg_models,
    .st-key-rep_measure_cfg_model,
    .st-key-rep_hedge_cfg_builder,
    .st-key-rep_hedge_cfg_optim,
    .st-key-rep_hedge_cfg_delta,
    .st-key-rep_backtest_cfg_book,
    .st-key-rep_backtest_cfg_stress {{
        background: #ffffff;
        border: 1px solid {COLORS["border"]};
        border-radius: 10px;
        padding: 0.68rem 0.76rem;
        margin-bottom: 0.55rem;
        box-shadow: 0 1px 2px rgba(15, 23, 42, 0.04);
    }}
    .rep-note-card {{
        background: #ffffff;
        border: 1px solid {COLORS["border"]};
        border-radius: 10px;
        padding: 0.62rem 0.74rem;
        box-shadow: 0 1px 2px rgba(15, 23, 42, 0.04);
    }}
    .rep-note-name {{
        font-size: 0.83rem;
        font-weight: 700;
        color: {COLORS["text_primary"]};
        line-height: 1.3;
        margin-bottom: 0.35rem;
        overflow-wrap: break-word;
        word-break: normal;
        text-wrap: pretty;
    }}
    .rep-note-chips {{
        display: flex;
        flex-wrap: wrap;
        gap: 0.28rem;
        margin-bottom: 0.32rem;
    }}
    .rep-note-chip {{
        font-family: 'JetBrains Mono', monospace;
        font-variant-numeric: tabular-nums;
        font-size: 0.71rem;
        font-weight: 600;
        color: {COLORS["text_secondary"]};
        background: {COLORS["background_alt"]};
        border: 1px solid {COLORS["border"]};
        border-radius: 6px;
        padding: 0.1rem 0.42rem;
    }}
    .rep-note-hint {{
        font-size: 0.73rem;
        color: {_LABEL_GREY};
        margin: 0;
    }}
    section[data-testid="stSidebar"] .st-key-structure_apply_coupon button {{
        background: {_INFO_BG}!important;
        color: {COLORS["primary_dark"]}!important;
        border: 1px solid {_INFO_BORDER}!important;
        border-radius: 8px!important;
        font-size: 0.8rem!important;
        font-weight: 600!important;
        min-height: 2.25rem!important;
        transition: background 0.15s ease, color 0.15s ease, border-color 0.15s ease, transform 0.15s ease!important;
    }}
    section[data-testid="stSidebar"] .st-key-structure_apply_coupon button:hover:not(:disabled) {{
        background: {COLORS["primary"]}!important;
        color: #ffffff!important;
        border-color: {COLORS["primary_dark"]}!important;
        transform: translateY(-1px)!important;
    }}
    section[data-testid="stSidebar"] .st-key-structure_apply_coupon button:disabled {{
        background: {COLORS["border_light"]}!important;
        color: {COLORS["text_muted"]}!important;
        border-color: {COLORS["border"]}!important;
        opacity: 0.78!important;
    }}
    .rep-cfg-head {{
        display: flex;
        flex-wrap: wrap;
        align-items: center;
        justify-content: space-between;
        gap: 0.35rem 0.5rem;
        margin-bottom: 0.45rem;
    }}
    .rep-cfg-title {{
        min-width: 0;
        flex: 1 1 auto;
        font-size: 0.82rem;
        font-weight: 700;
        color: {COLORS["text_primary"]};
        letter-spacing: -0.01em;
        line-height: 1.28;
        overflow-wrap: break-word;
        word-break: normal;
        text-wrap: pretty;
    }}
    .rep-cfg-badge {{
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.72rem;
        font-weight: 600;
        font-variant-numeric: tabular-nums;
        white-space: nowrap;
        flex-shrink: 0;
        color: {COLORS["primary_dark"]};
        background: {_INFO_BG};
        border: 1px solid {_INFO_BORDER};
        border-radius: 999px;
        padding: 0.08rem 0.5rem;
    }}
    .rep-cfg-divider {{
        height: 1px;
        background: {COLORS["border_light"]};
        margin: 0.55rem 0 0.5rem 0;
    }}

    /* Quick-add Call / Put buttons: soft-primary teal affordance */
    section[data-testid="stSidebar"] .st-key-hedge_add_call button,
    section[data-testid="stSidebar"] .st-key-hedge_add_put button {{
        background: {_INFO_BG}!important;
        color: {COLORS["primary_dark"]}!important;
        border: 1px solid {_INFO_BORDER}!important;
        border-radius: 8px!important;
        font-size: 0.82rem!important;
        font-weight: 600!important;
        min-height: 2.35rem!important;
        padding: 0.42rem 0.65rem!important;
        box-shadow: 0 1px 2px rgba(13, 148, 136, 0.08)!important;
        transition: background 0.15s ease, color 0.15s ease, border-color 0.15s ease, transform 0.15s ease, box-shadow 0.15s ease!important;
    }}
    section[data-testid="stSidebar"] .st-key-hedge_add_call button:hover:not(:disabled),
    section[data-testid="stSidebar"] .st-key-hedge_add_put button:hover:not(:disabled) {{
        background: {COLORS["primary"]}!important;
        color: #ffffff!important;
        border-color: {COLORS["primary_dark"]}!important;
        box-shadow: 0 3px 8px rgba(13, 148, 136, 0.24)!important;
        transform: translateY(-1px)!important;
    }}
    section[data-testid="stSidebar"] .st-key-hedge_add_call button:active:not(:disabled),
    section[data-testid="stSidebar"] .st-key-hedge_add_put button:active:not(:disabled) {{
        transform: translateY(0)!important;
    }}

    /* Strategy add CTA: solid primary teal */
    section[data-testid="stSidebar"] .st-key-hedge_add_strategy button {{
        background: {COLORS["primary"]}!important;
        color: #ffffff!important;
        border: 1px solid {COLORS["primary_dark"]}!important;
        border-radius: 8px!important;
        font-size: 0.82rem!important;
        font-weight: 600!important;
        min-height: 2.35rem!important;
        padding: 0.45rem 0.75rem!important;
        box-shadow: 0 2px 6px rgba(13, 148, 136, 0.20)!important;
        transition: background 0.15s ease, transform 0.15s ease, box-shadow 0.15s ease!important;
    }}
    section[data-testid="stSidebar"] .st-key-hedge_add_strategy button:hover:not(:disabled) {{
        background: {COLORS["primary_dark"]}!important;
        box-shadow: 0 4px 10px rgba(13, 148, 136, 0.28)!important;
        transform: translateY(-1px)!important;
    }}

    /* Utility buttons: seed from optimiser & clear basket */
    section[data-testid="stSidebar"] .st-key-hedge_seed_from_optimiser button {{
        background: #ffffff!important;
        color: {COLORS["text_primary"]}!important;
        border: 1px solid #cbd5e1!important;
        border-radius: 8px!important;
        font-size: 0.76rem!important;
        font-weight: 600!important;
        height: 2.25rem!important;
        min-height: 2.25rem!important;
        padding: 0.35rem 0.5rem!important;
        white-space: nowrap!important;
        box-shadow: 0 1px 2px rgba(15, 23, 42, 0.04)!important;
    }}
    section[data-testid="stSidebar"] .st-key-hedge_seed_from_optimiser button:hover:not(:disabled) {{
        background: {_INFO_BG}!important;
        border-color: {COLORS["primary"]}!important;
        color: {COLORS["primary_dark"]}!important;
        transform: translateY(-1px)!important;
    }}
    section[data-testid="stSidebar"] .st-key-hedge_clear_legs button,
    section[data-testid="stSidebar"] [class*="st-key-hedge_leg_"][class*="_delete"] button {{
        background: #ffffff!important;
        color: {_LABEL_GREY}!important;
        border: 1px solid {COLORS["border"]}!important;
        border-radius: 8px!important;
        font-size: 0.76rem!important;
        font-weight: 600!important;
        height: 2.25rem!important;
        min-height: 2.25rem!important;
        padding: 0.35rem 0.45rem!important;
        white-space: nowrap!important;
        box-shadow: none!important;
    }}
    section[data-testid="stSidebar"] [class*="st-key-hedge_leg_"][class*="_delete"] button {{
        height: 2.5rem!important;
        min-height: 2.5rem!important;
    }}
    section[data-testid="stSidebar"] .st-key-hedge_clear_legs button:hover:not(:disabled),
    section[data-testid="stSidebar"] [class*="st-key-hedge_leg_"][class*="_delete"] button:hover:not(:disabled) {{
        background: {COLORS["danger_bg"]}!important;
        border-color: #fca5a5!important;
        color: {COLORS["danger"]}!important;
        transform: translateY(-1px)!important;
    }}
    section[data-testid="stSidebar"] .st-key-rep_panel_hedge button:disabled {{
        background: {COLORS["border_light"]}!important;
        color: {COLORS["text_muted"]}!important;
        border-color: {COLORS["border"]}!important;
        box-shadow: none!important;
        transform: none!important;
        opacity: 0.75!important;
    }}
    section[data-testid="stSidebar"] .st-key-rep_panel_hedge [data-testid="stExpander"] {{
        background: {COLORS["background_alt"]};
        border: 1px solid {COLORS["border"]};
        border-radius: 8px;
        margin-bottom: 0.4rem;
    }}
    section[data-testid="stSidebar"] .st-key-rep_panel_hedge [data-testid="stExpander"] details summary p {{
        font-size: 0.78rem;
        font-variant-numeric: tabular-nums;
    }}

    /* Main-pane challenge & mode action bar buttons */
    .st-key-rep_hedge_challenge {{
        background: #ffffff;
        border: 1px solid #cbd5e1;
        border-radius: 12px;
        box-shadow: {_CARD_SHADOW};
    }}
    .st-key-rep_hedge_mode_bar {{
        background: #ffffff;
        border: 1px solid {COLORS["border"]};
        border-radius: 12px;
        box-shadow: 0 1px 2px rgba(15, 23, 42, 0.04);
        margin-bottom: 0.65rem;
    }}
    .st-key-hedge_optimise button {{
        min-height: 2.55rem;
        border-radius: 9px;
        font-weight: 600;
        font-size: 0.86rem;
    }}
    .st-key-hedge_corrige button,
    .st-key-hedge_to_manual button,
    .st-key-backtest_replay_other button {{
        min-height: 2.55rem;
        border-radius: 9px;
        font-weight: 600;
        font-size: 0.84rem;
        white-space: nowrap;
        background: #ffffff;
        color: {COLORS["primary_dark"]};
        border: 1px solid #cbd5e1;
        box-shadow: 0 1px 2px rgba(15, 23, 42, 0.05);
    }}
    .st-key-hedge_corrige button:hover,
    .st-key-hedge_to_manual button:hover,
    .st-key-backtest_replay_other button:hover {{
        background: {_INFO_BG};
        border-color: {COLORS["primary"]};
        color: {COLORS["primary_dark"]};
        transform: translateY(-1px);
    }}
    .st-key-backtest_recompute button {{
        min-height: 2.55rem;
        border-radius: 9px;
        font-weight: 600;
        font-size: 0.86rem;
    }}
    /* Inline horizontal pill radio for replay scenario selector */
    .st-key-backtest_replay_scenario [role="radiogroup"] {{
        display: flex!important;
        flex-wrap: wrap!important;
        gap: 6px!important;
        padding: 4px;
        border-radius: 10px;
        background: {COLORS["border_light"]};
        border: 1px solid {COLORS["border"]};
    }}
    .st-key-backtest_replay_scenario [role="radiogroup"] > div {{
        position: relative;
        margin: 0!important;
        padding: 0.36rem 0.68rem;
        border-radius: 7px;
        border: 1px solid transparent;
        background: transparent;
        transition: background 0.15s ease, border-color 0.15s ease;
    }}
    .st-key-backtest_replay_scenario [role="radiogroup"] > div:not([data-selected="true"]):hover {{
        background: #ffffff;
        border-color: {COLORS["border"]};
    }}
    .st-key-backtest_replay_scenario [role="radiogroup"] > div[data-selected="true"] {{
        background: {COLORS["primary"]};
        border-color: {COLORS["primary_dark"]};
        box-shadow: 0 2px 5px rgba(13, 148, 136, 0.20);
    }}
    .st-key-backtest_replay_scenario label[data-testid="stRadioOption"] {{
        position: static;
        margin: 0;
        cursor: pointer;
    }}
    .st-key-backtest_replay_scenario label[data-testid="stRadioOption"]::after {{
        content: "";
        position: absolute;
        inset: 0;
        z-index: 1;
    }}
    .st-key-backtest_replay_scenario label[data-testid="stRadioOption"] > div > div:first-child {{
        display: none;
    }}
    .st-key-backtest_replay_scenario label[data-testid="stRadioOption"] p {{
        font-size: 0.8rem;
        font-weight: 600;
        color: {COLORS["text_primary"]};
    }}
    .st-key-backtest_replay_scenario [data-selected="true"] label[data-testid="stRadioOption"] p {{
        color: #ffffff;
    }}
    /* Backtester sidebar summary card (2x2 micro-tiles) & 1-click crisis preset buttons */
    .st-key-rep_backtest_cfg_book {{
        padding: 0.66rem 0.74rem;
    }}
    .rep-bt-grid {{
        display: grid;
        grid-template-columns: repeat(2, minmax(0, 1fr));
        gap: 0.38rem;
    }}
    .rep-bt-tile {{
        background: {COLORS["background_alt"]};
        border: 1px solid {COLORS["border_light"]};
        border-radius: 7px;
        padding: 0.38rem 0.44rem;
        display: flex;
        flex-direction: column;
        gap: 0.1rem;
        min-width: 0;
    }}
    .rep-bt-k {{
        font-size: 0.66rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.04em;
        color: {_LABEL_GREY};
        line-height: 1.2;
    }}
    .rep-bt-v {{
        font-size: 0.74rem;
        font-weight: 600;
        color: {COLORS["text_primary"]};
        line-height: 1.25;
        white-space: normal;
        overflow-wrap: break-word;
        word-break: normal;
    }}
    .rep-bt-v-mono {{
        font-family: 'JetBrains Mono', monospace;
        font-variant-numeric: tabular-nums;
    }}
    .rep-bt-dot {{
        display: inline-block;
        width: 0.5rem;
        height: 0.5rem;
        border-radius: 999px;
        margin-right: 0.34rem;
        vertical-align: middle;
    }}
    .rep-bt-status {{
        margin-top: 0.44rem;
        padding: 0.34rem 0.52rem;
        border-radius: 7px;
        font-size: 0.74rem;
        line-height: 1.32;
        font-weight: 500;
    }}
    .rep-bt-status-warn {{
        background: {COLORS["warning_bg"]};
        border: 1px solid #fcd34d;
        color: {COLORS["accent_dark"]};
    }}
    .rep-bt-status-ok {{
        background: {_INFO_BG};
        border: 1px solid {_INFO_BORDER};
        color: {COLORS["primary_dark"]};
    }}
    section[data-testid="stSidebar"] [class*="st-key-backtest_preset_"] button {{
        width: 100%!important;
        background: {_INFO_BG}!important;
        color: {COLORS["primary_dark"]}!important;
        border: 1px solid {_INFO_BORDER}!important;
        border-radius: 8px!important;
        font-size: 0.75rem!important;
        font-weight: 600!important;
        height: auto!important;
        min-height: 2.2rem!important;
        padding: 0.3rem 0.45rem!important;
        white-space: normal!important;
        line-height: 1.2!important;
        box-shadow: 0 1px 2px rgba(13, 148, 136, 0.08)!important;
        transition: background 0.15s ease, color 0.15s ease, border-color 0.15s ease, transform 0.15s ease, box-shadow 0.15s ease!important;
    }}
    section[data-testid="stSidebar"] [class*="st-key-backtest_preset_"] button p {{
        font-size: 0.75rem!important;
        white-space: normal!important;
        overflow-wrap: break-word!important;
        line-height: 1.2!important;
    }}
    section[data-testid="stSidebar"] [class*="st-key-backtest_preset_"] button:hover:not(:disabled) {{
        background: {COLORS["primary"]}!important;
        color: #ffffff!important;
        border-color: {COLORS["primary_dark"]}!important;
        box-shadow: 0 3px 8px rgba(13, 148, 136, 0.24)!important;
        transform: translateY(-1px)!important;
    }}
    section[data-testid="stSidebar"] [class*="st-key-backtest_preset_"] button:active:not(:disabled) {{
        transform: translateY(0)!important;
    }}
    .st-key-rep_panel_hedge button:focus-visible,
    .st-key-rep_panel_backtest button:focus-visible,
    .st-key-hedge_optimise button:focus-visible,
    .st-key-hedge_corrige button:focus-visible,
    .st-key-hedge_to_manual button:focus-visible,
    .st-key-backtest_recompute button:focus-visible,
    .st-key-backtest_replay_other button:focus-visible {{
        outline: 2px solid {COLORS["primary_dark"]};
        outline-offset: 2px;
    }}

    /* ========== Unified pedagogical cards (all 5 tabs) ========== */
    .rep-pedagogy-intro,
    .rep-pedagogy-card {{
        container-type: inline-size;
        background: #ffffff;
        border: 1px solid {COLORS["border"]};
        border-radius: 12px;
        box-shadow: 0 1px 2px rgba(15, 23, 42, 0.04);
        padding: 0.85rem 1rem;
        margin: 0.4rem 0 1rem 0;
    }}
    .rep-pedagogy-head {{
        display: flex;
        flex-wrap: wrap;
        align-items: center;
        justify-content: space-between;
        gap: 0.45rem;
        margin: 0 0 0.48rem 0;
    }}
    .rep-pedagogy-title {{
        font-size: 0.93rem;
        font-weight: 700;
        color: {COLORS["text_primary"]};
        margin: 0;
    }}
    .rep-pedagogy-badges {{
        display: flex;
        align-items: center;
        gap: 0.42rem;
        flex-wrap: wrap;
    }}
    .rep-pedagogy-formula {{
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.75rem;
        font-weight: 600;
        color: {COLORS["primary_dark"]};
        background: {_INFO_BG};
        border: 1px solid {_INFO_BORDER};
        border-radius: 999px;
        padding: 0.1rem 0.52rem;
    }}
    .rep-pedagogy-unit {{
        font-size: 0.75rem;
        font-weight: 500;
        color: {_LABEL_GREY};
    }}
    [data-testid="stMarkdownContainer"] p.rep-pedagogy-def {{
        font-size: 0.83rem;
        line-height: 1.42;
        color: {COLORS["text_secondary"]};
        margin: 0 0 0.55rem 0;
    }}
    .rep-pedagogy-grid {{
        display: grid;
        grid-template-columns: repeat(3, minmax(0, 1fr));
        gap: 0.65rem;
    }}
    @container (max-width: 640px) {{
        .rep-pedagogy-grid {{
            grid-template-columns: 1fr;
        }}
    }}
    .rep-pedagogy-col {{
        min-width: 0;
        background: {COLORS["background_alt"]};
        border: 1px solid {COLORS["border_light"]};
        border-radius: 8px;
        padding: 0.58rem 0.74rem;
    }}
    .rep-pedagogy-col-title {{
        font-size: 0.79rem;
        font-weight: 700;
        color: {COLORS["primary_dark"]};
        margin: 0 0 0.24rem 0;
    }}
    .rep-pedagogy-col p {{
        font-size: 0.81rem;
        line-height: 1.44;
        color: {COLORS["text_secondary"]};
        margin: 0;
    }}
    .rep-pedagogy-takeaway {{
        background: {_INFO_BG};
        border: 1px solid {_INFO_BORDER};
        border-radius: 8px;
        padding: 0.54rem 0.76rem;
        margin-top: 0.62rem;
        font-size: 0.82rem;
        line-height: 1.43;
        color: {COLORS["primary_dark"]};
    }}

    /* ========== Targeted 3D Greek guide card (aligned with pedagogy card) ========== */
    .rep-greek-guide {{
        container-type: inline-size;
        background: {COLORS["background"]};
        border: 1px solid {COLORS["border"]};
        border-radius: 12px;
        box-shadow: 0 1px 2px rgba(15, 23, 42, 0.04);
        padding: 0.82rem 1rem;
        margin: 0.45rem 0 0.85rem 0;
    }}
    .rep-greek-guide-head {{
        display: flex;
        flex-wrap: wrap;
        align-items: center;
        justify-content: space-between;
        gap: 0.5rem;
        margin-bottom: 0.35rem;
    }}
    .rep-greek-guide-title {{
        font-size: 0.93rem;
        font-weight: 700;
        color: {COLORS["text_primary"]};
    }}
    .rep-greek-guide-badges {{
        display: flex;
        align-items: center;
        gap: 0.45rem;
        flex-wrap: wrap;
    }}
    .rep-greek-badge {{
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.75rem;
        font-weight: 600;
        color: {COLORS["primary_dark"]};
        background: {_INFO_BG};
        border: 1px solid {_INFO_BORDER};
        border-radius: 999px;
        padding: 0.1rem 0.52rem;
    }}
    .rep-greek-unit {{
        font-size: 0.75rem;
        font-weight: 500;
        color: {_LABEL_GREY};
    }}
    [data-testid="stMarkdownContainer"] p.rep-greek-guide-def {{
        font-size: 0.83rem;
        line-height: 1.42;
        color: {COLORS["text_secondary"]};
        margin: 0 0 0.55rem 0;
    }}
    .rep-greek-guide-grid {{
        display: grid;
        grid-template-columns: repeat(3, minmax(0, 1fr));
        gap: 0.65rem;
        margin-bottom: 0.55rem;
    }}
    @container (max-width: 640px) {{
        .rep-greek-guide-grid {{
            grid-template-columns: 1fr;
        }}
    }}
    .rep-greek-cue {{
        min-width: 0;
        background: {COLORS["background_alt"]};
        border: 1px solid {COLORS["border_light"]};
        border-radius: 8px;
        padding: 0.54rem 0.7rem;
        font-size: 0.8rem;
        line-height: 1.4;
        color: {COLORS["text_secondary"]};
        display: flex;
        flex-direction: column;
        gap: 0.2rem;
    }}
    .rep-greek-cue-kicker {{
        font-size: 0.78rem;
        font-weight: 700;
        color: {COLORS["primary_dark"]};
    }}
    .rep-greek-guide-foot {{
        font-size: 0.82rem;
        line-height: 1.42;
        color: {COLORS["text_primary"]};
        padding-top: 0.45rem;
        border-top: 1px solid {COLORS["border_light"]};
    }}
    .rep-greek-guide-compare {{
        font-size: 0.82rem;
        line-height: 1.42;
        color: {COLORS["primary_dark"]};
        background: {_INFO_BG};
        border: 1px solid {_INFO_BORDER};
        border-radius: 8px;
        padding: 0.5rem 0.7rem;
        margin-top: 0.5rem;
    }}

    /* ========== Collapsible per-chart glossary (components/glossary.py) ========== */
    .rep-glossary-wrap {{
        container-type: inline-size;
        margin: 0.15rem 0 0.2rem 0;
    }}
    .rep-glossary-grid {{
        display: grid;
        grid-template-columns: repeat(2, minmax(0, 1fr));
        gap: 0.62rem;
    }}
    @container (max-width: 640px) {{
        .rep-glossary-grid {{
            grid-template-columns: 1fr;
        }}
    }}
    .rep-glossary-item {{
        min-width: 0;
        background: {COLORS["background_alt"]};
        border: 1px solid {COLORS["border_light"]};
        border-radius: 8px;
        padding: 0.6rem 0.76rem;
        display: flex;
        flex-direction: column;
        gap: 0.28rem;
    }}
    .rep-glossary-term {{
        font-size: 0.82rem;
        font-weight: 700;
        color: {COLORS["text_primary"]};
        line-height: 1.3;
        padding-bottom: 0.24rem;
        border-bottom: 1px solid {COLORS["border"]};
        margin-bottom: 0.06rem;
    }}
    [data-testid="stMarkdownContainer"] p.rep-glossary-line {{
        font-size: 0.8rem;
        line-height: 1.44;
        color: {COLORS["text_secondary"]};
        margin: 0;
    }}
    [data-testid="stMarkdownContainer"] p.rep-glossary-behavior {{
        color: {COLORS["primary_dark"]};
        background: {_INFO_BG};
        border: 1px solid {_INFO_BORDER};
        border-radius: 6px;
        padding: 0.36rem 0.52rem;
        margin-top: 0.12rem;
    }}
    .rep-glossary-kicker {{
        font-weight: 700;
        color: {COLORS["text_primary"]};
    }}
    .rep-glossary-behavior .rep-glossary-kicker {{
        color: {COLORS["primary_dark"]};
    }}
</style>
"""


_PLOTLY_PAUSE_GUARD_JS = r"""
(function () {
  if (window.__repPlotlyPauseGuard) return;
  window.__repPlotlyPauseGuard = true;
  window.addEventListener("unhandledrejection", function (ev) {
    if (ev && ev.reason === undefined) {
      ev.preventDefault();
    }
  });
})();
""".strip()

PLOTLY_PAUSE_GUARD_HTML = (
    "<style>"
    '[data-testid="stElementContainer"]:has(.rep-plotly-pause-guard)'
    "{display:none!important;}"
    "</style>"
    '<span class="rep-plotly-pause-guard" aria-hidden="true"></span>'
    f"<script>{_PLOTLY_PAUSE_GUARD_JS}</script>"
)

_HTML_ALLOWS_JS: bool | None = None


def _html_allows_js() -> bool:
    global _HTML_ALLOWS_JS
    if _HTML_ALLOWS_JS is None:
        try:
            _HTML_ALLOWS_JS = (
                "unsafe_allow_javascript" in inspect.signature(st.html).parameters
            )
        except (TypeError, ValueError):
            _HTML_ALLOWS_JS = False
    return _HTML_ALLOWS_JS


def inject_styles() -> None:
    """Inject the shared CSS of the three apps, then the replication additions."""
    _inject_base()
    st.markdown(REPLICATION_CSS, unsafe_allow_html=True)
    if _html_allows_js():
        st.html(PLOTLY_PAUSE_GUARD_HTML, unsafe_allow_javascript=True)


def engine_label(engine: str) -> str:
    """Footer label of the simulation engine (``backend.accel.ENGINE``)."""
    return f"Moteur de simulation : {_ENGINE_NAMES.get(engine, engine)}"


def stale_banner_html(message: str) -> str:
    """Amber « à recalculer » banner, reusing the shared ``.stale-warning`` style."""
    return (
        '<div class="stale-warning" role="status">'
        '<span class="stale-warning-icon">⚠️</span>'
        f'<span class="stale-warning-text">{html.escape(message)}</span>'
        "</div>"
    )


def footer_html(engine: str) -> str:
    """French footer of the replication app, naming the active engine."""
    return (
        '<div class="app-footer">'
        "<p>Réplication de notes structurées</p>"
        "<p>Outil pédagogique : structurer, pricer, mesurer, couvrir, backtester</p>"
        f"<p>{html.escape(engine_label(engine))}</p>"
        "</div>"
    )

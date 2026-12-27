"""
Réplication de notes structurées
================================

Fourth Streamlit app: structure a note, price it, measure its sensitivities,
hedge it with vanillas and backtest the hedged book. The five tabs share one
``ReplicationState`` (``st.session_state["replication"]``) whose stepper, at the
top of the page, shows which links of the chain are up to date.

Run with ``uv run streamlit run streamlit_app/replication/app.py``.

Author: Thomas Vaudescal
Created: 2026
"""

from __future__ import annotations

import logging
import os
import sys
import tempfile
from pathlib import Path

# --- JAX cache & XLA noise suppression (same setup as the calibration app) ---
_JAX_CACHE_DIR = os.environ.get(
    "JAX_CACHE_DIR",
    os.path.join(tempfile.gettempdir(), "jax_cache_derivatives"),
)
os.makedirs(_JAX_CACHE_DIR, exist_ok=True)
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
os.environ.setdefault("TF_CPP_MIN_VLOG_LEVEL", "0")
logging.getLogger("jax._src.xla_bridge").addFilter(
    lambda record: "An NVIDIA GPU may be present" not in record.getMessage()
)

# --- Path bootstrap: absolute ``streamlit_app.replication`` imports only -----
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from streamlit_app.common.cloud_reload import ensure_fresh_modules

ensure_fresh_modules(PROJECT_ROOT)

import streamlit as st

from backend.utils.logging import get_logger
from streamlit_app.common.plotly_fullscreen_fix import inject_plotly_fullscreen_fix
from streamlit_app.i18n import (
    activate_translation,
    language_selector,
    t,
)
from streamlit_app.i18n.catalog_replication import REPLICATION_FR_TO_EN
from streamlit_app.replication.components.product_guide import render_product_guide
from streamlit_app.replication.components.sidebar import (
    OPEN_STAGE_KEY,
    RENDERING_STAGE_KEY,
    TAB_KEY,
    brand,
    install_webgl_guard,
    should_defer_webgl,
    show_only,
    webgl_defer_context,
)
from streamlit_app.replication.components.stepper import stepper_html
from streamlit_app.replication.components.viewpoint import (
    render_banner,
    render_intro,
    render_toggle,
)
from streamlit_app.replication.config.styles import (
    footer_html,
    inject_styles,
    render_compact_header,
)
from streamlit_app.replication.services.resources import prewarm
from streamlit_app.replication.services.state import STAGES, get_state
from streamlit_app.replication.tabs import TAB_LABELS, TAB_MODULES

logger = get_logger(__name__)

st.set_page_config(
    page_title=t("Structured Note Replication", "Réplication de notes structurées"),
    page_icon="🧩",
    layout="wide",
    initial_sidebar_state="expanded",
)
inject_styles()
inject_plotly_fullscreen_fix()
lang = language_selector()
activate_translation(REPLICATION_FR_TO_EN, source_lang="fr")
install_webgl_guard()

engine = prewarm()
state = get_state()

render_compact_header(
    title="Réplication de notes structurées",
    subtitle="Structurer une note, la pricer, mesurer ses sensibilités, la couvrir "
    "par des vanilles, puis backtester le book hedgé.",
    badge="Outil pédagogique",
)
# Render the stepper and viewpoint controls immediately in place so reruns
# never collapse the header block and cause a vertical layout jump. The
# stepper and product guide refresh in place after the tabs update state.
initial_stepper_html = stepper_html(state)
stepper_slot = st.empty()
stepper_slot.markdown(initial_stepper_html, unsafe_allow_html=True)

toggle_col, banner_col = st.columns([2, 3], vertical_alignment="center")
with toggle_col:
    render_toggle()
with banner_col:
    render_banner()
render_intro()

initial_ts = state.get("structure")
guide_slot = st.empty()
if initial_ts is not None:
    with guide_slot.container():
        render_product_guide(initial_ts)

# The tabs draw their configuration panels into the sidebar, in stage order,
# and the sidebar shows the panel of the open tab only. Every tab still runs on
# each rerun (no ``.open`` guard): the stage chain and the stepper need it.
# WebGL 3D charts in hidden tabs are deferred so Chromium never exhausts its
# active WebGL context cap.
brand()
en_tab_labels = tuple(REPLICATION_FR_TO_EN.translate(lbl) for lbl in TAB_LABELS)
label_to_stage = {
    **dict(zip(TAB_LABELS, STAGES, strict=True)),
    **dict(zip(en_tab_labels, STAGES, strict=True)),
}
current_labels = en_tab_labels if lang == "en" else TAB_LABELS
stage_to_current = dict(zip(STAGES, current_labels, strict=True))
open_label = st.session_state.get(TAB_KEY)
if open_label in label_to_stage:
    mapped_label = stage_to_current[label_to_stage[open_label]]
    if mapped_label != open_label:
        st.session_state[TAB_KEY] = mapped_label
tabs = st.tabs(list(TAB_LABELS), key=TAB_KEY, on_change="rerun")
open_label = st.session_state.get(TAB_KEY) or current_labels[0]
open_stage = label_to_stage.get(open_label, STAGES[0])
st.session_state[OPEN_STAGE_KEY] = open_stage
show_only(open_stage)

try:
    for tab, module, label, stage in zip(
        tabs, TAB_MODULES, TAB_LABELS, STAGES, strict=True
    ):
        st.session_state[RENDERING_STAGE_KEY] = stage
        with tab, webgl_defer_context(should_defer_webgl(stage, open_stage)):
            try:
                module.render(state)
            except Exception as exc:
                logger.exception("tab %s failed", label)
                st.error(f"L’onglet « {label} » a rencontré une erreur.")
                st.exception(exc)
finally:
    st.session_state[RENDERING_STAGE_KEY] = None

final_stepper_html = stepper_html(state)
if final_stepper_html != initial_stepper_html:
    stepper_slot.markdown(final_stepper_html, unsafe_allow_html=True)

final_ts = state.get("structure")
if final_ts != initial_ts:
    with guide_slot.container():
        render_product_guide(final_ts)

st.markdown(footer_html(engine), unsafe_allow_html=True)

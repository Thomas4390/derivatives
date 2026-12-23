"""
Core i18n primitives: language state, selector, HTML/Plotly/DataFrame translation
=================================================================================

Author: Thomas Vaudescal
Created: 2026
"""

from __future__ import annotations

import contextlib
import copy
import html
import re
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from typing import Any, Literal

import pandas as pd

Lang = Literal["en", "fr"]
DEFAULT_LANG: Lang = "en"
LANG_KEY = "app_language"

_FALLBACK_LANG: Lang = DEFAULT_LANG

# Regexes for protecting CSS/JS, LaTeX math, HTML tags, and Plotly template vars.
_STYLE_OR_SCRIPT = re.compile(
    r"(<(?:style|script)\b[^>]*>.*?</(?:style|script)>)", re.IGNORECASE | re.DOTALL
)
_HTML_TAG = re.compile(r"(<[^>]+>)")
_TITLE_ATTR = re.compile(r'(\b(?:title|aria-label)=")([^"]*)(")')
_MATH_BLOCK = re.compile(r"(\$\$[\s\S]*?\$\$|\$(?!\s)[^$\n]+?(?<!\s)\$)")
_PLOTLY_VAR = re.compile(r"(%\{[^}]+\}|<extra>.*?</extra>)")

# French number formatting → English when translating fr -> en.
_FR_THOUSANDS = re.compile(r"(?<=\d)[\u202f\u00a0](?=\d{3}\b)")
_FR_DECIMAL = re.compile(r"(?<=\d),(?=\d)")
_FR_PCT_SPACE = re.compile(r"(?<=\d)[\u202f\u00a0 ]%")
_FR_PT_SPACE = re.compile(r"(?<=\d)[\u202f\u00a0](?=pts?\b)")
_FR_COLON_SPACE = re.compile(r"[\u202f\u00a0]([:?!])")
_FR_GUILLEMETS = re.compile(r"«[\u00a0\u202f ]?([^»]+?)[\u00a0\u202f ]?»")

# English number formatting → French when translating en -> fr (light touch: keep
# numbers readable without corrupting versions or code).
_WS_NORM = re.compile(r"[\u202f\u00a0\s]+")
_FR_NUMERIC_ONLY = re.compile(r"^[+\-−]?\d[\d\u202f\u00a0]*(?:,\d+)?$")


def _normalize_key(text: str) -> str:
    """Canonical lookup key (collapses spaces/NBSP/NNBSP and straightens quotes)."""
    s = _WS_NORM.sub(" ", text.strip())
    return s.replace("’", "'").replace("‘", "'")


def get_lang() -> Lang:
    """Active UI language (``'en'`` by default across all four apps)."""
    try:
        import streamlit as st
        from streamlit.runtime.scriptrunner_utils.script_run_context import (
            get_script_run_ctx,
        )

        if get_script_run_ctx() is not None:
            val = st.session_state.get(LANG_KEY, DEFAULT_LANG)
            if val in ("en", "fr"):
                return val
            return DEFAULT_LANG
    except Exception:  # noqa: BLE001, S110
        pass
    return _FALLBACK_LANG


def set_lang(lang: Lang) -> None:
    """Set the active language (session state when inside Streamlit, else fallback)."""
    global _FALLBACK_LANG
    _FALLBACK_LANG = lang
    try:
        import streamlit as st
        from streamlit.runtime.scriptrunner_utils.script_run_context import (
            get_script_run_ctx,
        )

        if get_script_run_ctx() is not None:
            st.session_state[LANG_KEY] = lang
    except Exception:  # noqa: BLE001, S110
        pass


@contextlib.contextmanager
def use_lang(lang: Lang) -> Iterator[None]:
    """Temporarily switch language (handy in unit tests)."""
    prev = get_lang()
    set_lang(lang)
    try:
        yield
    finally:
        set_lang(prev)


def t(en: str, fr: str) -> str:
    """Return ``en`` when the active language is English, else ``fr``."""
    return en if get_lang() == "en" else fr


# Brand accent shared with ``.streamlit/config.toml`` (``theme.primaryColor``).
_SELECTOR_ACCENT = "#0d9488"


def _selector_css(key: str) -> str:
    """CSS that turns the keyed sidebar radio into a two-segment control.

    The rules hang off Streamlit's ``.st-key-<key>`` container class, so they
    win over any app-wide ``.stRadio`` styling and touch no other radio. Text
    colours inherit from the theme (with opacity), like the other sidebar
    widgets. The focus ring shows for keyboard focus only (react-aria sets
    ``data-focus-visible`` on the option label).
    """
    root = f".st-key-{key}"
    return f"""<style>
{root} {{ width: 100% !important; margin-bottom: 0.35rem; }}
{root} [data-testid="stRadio"] {{ width: 100%; }}
{root} [data-testid="stWidgetLabel"] p {{
    font-size: 0.7rem; font-weight: 600; letter-spacing: 0.08em;
    text-transform: uppercase; opacity: 0.65;
}}
{root} [role="radiogroup"] {{
    display: grid; grid-template-columns: 1fr 1fr; gap: 3px; width: 100%;
    padding: 3px; border-radius: 10px;
    background: rgba(148, 163, 184, 0.14);
    border: 1px solid rgba(148, 163, 184, 0.35);
}}
{root} [role="radiogroup"] > div {{
    margin: 0; border-radius: 7px;
    transition: background 0.15s ease, box-shadow 0.15s ease;
}}
{root} [role="radiogroup"] > div:not([data-selected="true"]):hover {{
    background: rgba(13, 148, 136, 0.10);
}}
{root} [role="radiogroup"] > div[data-selected="true"] {{
    background: {_SELECTOR_ACCENT};
    box-shadow: 0 1px 3px rgba(15, 23, 42, 0.18);
}}
{root} label[data-testid="stRadioOption"] {{
    width: 100%; margin: 0; padding: 0.4rem 0.5rem; cursor: pointer;
}}
{root} label[data-testid="stRadioOption"] > div {{
    width: 100%; justify-content: center;
}}
{root} label[data-testid="stRadioOption"] > div > div:first-child {{ display: none; }}
{root} label[data-testid="stRadioOption"] p {{
    font-size: 0.82rem; font-weight: 500; white-space: nowrap; opacity: 0.8;
}}
{root} [data-selected="true"] label[data-testid="stRadioOption"] p {{
    color: #ffffff; font-weight: 600; opacity: 1;
}}
{root} label[data-testid="stRadioOption"][data-focus-visible="true"] {{
    outline: 2px solid {_SELECTOR_ACCENT}; outline-offset: 2px; border-radius: 7px;
}}
</style>"""


def language_selector(key: str = LANG_KEY) -> Lang:
    """Render a uniform ``EN | FR`` language selector at the top of ``st.sidebar``.

    Always calls the unwrapped Streamlit radio so the selector itself stays
    bilingual and never breaks across reruns. A style-only ``st.html`` block
    restyles that radio as a segmented control. Streamlit routes style-only
    HTML to its event container, so it adds no vertical space.
    """
    import streamlit as st

    from streamlit_app.i18n.runtime import raw_sidebar_radio

    st.html(_selector_css(key))
    if key not in st.session_state:
        st.session_state[key] = DEFAULT_LANG
    chosen = raw_sidebar_radio(
        "🌐 Language / Langue",
        options=["en", "fr"],
        format_func=lambda code: "EN · English" if code == "en" else "FR · Français",
        horizontal=True,
        key=key,
    )
    lang: Lang = "fr" if chosen == "fr" else "en"
    global _FALLBACK_LANG
    _FALLBACK_LANG = lang
    return lang


@dataclass
class Translator:
    """Curated bilingual translator: exact map + regex templates + phrase map."""

    target_lang: Lang
    exact: dict[str, str] = field(default_factory=dict)
    patterns: tuple[tuple[re.Pattern[str], str | Callable[[re.Match[str]], str]], ...] = ()
    phrases: tuple[tuple[str, str], ...] = ()
    _norm_exact: dict[str, str] = field(init=False, default_factory=dict)
    _phrase_rx: re.Pattern[str] | None = field(init=False, default=None)
    _phrase_map: dict[str, str] = field(init=False, default_factory=dict)

    def __post_init__(self) -> None:
        self._norm_exact = {_normalize_key(k): v for k, v in self.exact.items()}
        if self.phrases:
            ordered = sorted(self.phrases, key=lambda kv: -len(kv[0]))
            self._phrase_map = {_normalize_key(k): v for k, v in ordered}
            # Match any phrase while tolerating NBSP/NNBSP/curly apostrophes.
            alts = []
            for src, _ in ordered:
                esc = re.escape(src)
                esc = esc.replace(r"\ ", r"[\s\u00a0\u202f]+")
                esc = re.sub(r"['’]", "['’]", esc)
                alts.append(esc)
            self._phrase_rx = re.compile("|".join(alts))

    def _post_format(self, text: str) -> str:
        if self.target_lang == "en":
            # Decimal comma FIRST so thousands separators added next stay commas.
            s = _FR_DECIMAL.sub(".", text)
            s = _FR_THOUSANDS.sub(",", s)
            s = _FR_PCT_SPACE.sub("%", s)
            s = _FR_PT_SPACE.sub(" ", s)
            s = _FR_COLON_SPACE.sub(r"\1", s)
            s = _FR_GUILLEMETS.sub(r'"\1"', s)
            return s.replace("\u202f", " ").replace("−", "-")
        return text

    def translate_plain(self, text: str) -> str:
        """Translate a plain (non-HTML, non-LaTeX) text chunk."""
        if not text or not text.strip():
            return text
        # Preserve leading/trailing whitespace around the translated core.
        lead_len = len(text) - len(text.lstrip())
        trail_len = len(text) - len(text.rstrip())
        lead = text[:lead_len]
        trail = text[len(text) - trail_len :] if trail_len else ""
        if self.target_lang == "en":
            lead = lead.replace("\u202f", " ")
            trail = trail.replace("\u202f", " ")
        core = text[lead_len : len(text) - trail_len if trail_len else len(text)]

        hit = self.exact.get(core) or self._norm_exact.get(_normalize_key(core))
        if hit is not None:
            return lead + hit + trail

        out = core
        for rx, repl in self.patterns:
            out = rx.sub(repl, out)
        if self._phrase_rx is not None:
            out = self._phrase_rx.sub(
                lambda m: self._phrase_map.get(_normalize_key(m.group(0)), m.group(0)),
                out,
            )
        out = self._post_format(out)
        return lead + out + trail

    def _translate_math_safe(self, text: str) -> str:
        """Translate text while leaving ``$...$`` / ``$$...$$`` LaTeX untouched."""
        if "$" not in text:
            return self.translate_plain(text)
        parts = _MATH_BLOCK.split(text)
        for i in range(0, len(parts), 2):
            if parts[i]:
                parts[i] = self.translate_plain(parts[i])
        return "".join(parts)

    def translate_hover(self, template: str) -> str:
        """Translate a Plotly hovertemplate while protecting ``%{...}`` tokens."""
        if not template:
            return template
        parts = _PLOTLY_VAR.split(template)
        for i, part in enumerate(parts):
            if not part:
                continue
            if i % 2 == 0:
                # Keep the edge spaces: "rappel à %{x}" must not become "called at%{x}".
                core = part.strip()
                if core:
                    lead = part[: len(part) - len(part.lstrip())]
                    trail = part[len(part.rstrip()) :]
                    parts[i] = lead + self.translate(core) + trail
            elif part.startswith("<extra>"):
                inner = part[7:-8]
                if inner:
                    parts[i] = f"<extra>{self.translate_plain(inner)}</extra>"
        joined = "".join(parts)
        if self.target_lang == "en":
            joined = re.sub(r"\}[\u202f\u00a0 ]%", "}%", joined)
        return joined

    def translate(self, text: str) -> str:
        """Translate plain text, Markdown, or HTML (preserving tags, CSS, LaTeX)."""
        if not isinstance(text, str) or not text or not text.strip():
            return text
        # Fast path: exact match on full string (including strings with <br>).
        hit = self.exact.get(text)
        if hit is not None:
            return hit
        lead_len = len(text) - len(text.lstrip())
        trail_len = len(text) - len(text.rstrip())
        core = text[lead_len : len(text) - trail_len if trail_len else len(text)]
        norm_hit = self._norm_exact.get(_normalize_key(core))
        if norm_hit is not None:
            lead = text[:lead_len]
            trail = text[len(text) - trail_len :] if trail_len else ""
            if self.target_lang == "en":
                lead = lead.replace("\u202f", " ")
                trail = trail.replace("\u202f", " ")
            return lead + norm_hit + trail

        if "<" not in text:
            return self._translate_math_safe(text)

        # Protect <style> and <script> blocks verbatim.
        blocks = _STYLE_OR_SCRIPT.split(text)
        for b_idx in range(0, len(blocks), 2):
            chunk = blocks[b_idx]
            if not chunk:
                continue
            tokens = _HTML_TAG.split(chunk)
            for t_idx, tok in enumerate(tokens):
                if not tok:
                    continue
                if t_idx % 2 == 1:
                    # HTML tag: translate title="..." and aria-label="..." attributes.
                    if "title=" in tok or "aria-label=" in tok:
                        tokens[t_idx] = _TITLE_ATTR.sub(
                            lambda m: (
                                m.group(1)
                                + html.escape(
                                    self._translate_math_safe(html.unescape(m.group(2))),
                                    quote=True,
                                )
                                + m.group(3)
                            ),
                            tok,
                        )
                else:
                    if "&" in tok:
                        tokens[t_idx] = html.escape(
                            self._translate_math_safe(html.unescape(tok)),
                            quote=False,
                        )
                    else:
                        tokens[t_idx] = self._translate_math_safe(tok)
            blocks[b_idx] = "".join(tokens)
        return "".join(blocks)


def _translate_axis(axis: dict[str, Any], fn: Callable[[str], str]) -> None:
    title = axis.get("title")
    if isinstance(title, str):
        axis["title"] = fn(title)
    elif isinstance(title, dict) and isinstance(title.get("text"), str):
        title["text"] = fn(title["text"])
    ticktext = axis.get("ticktext")
    if isinstance(ticktext, list):
        axis["ticktext"] = [fn(x) if isinstance(x, str) else x for x in ticktext]
    tickvals = axis.get("tickvals")
    if isinstance(tickvals, list):
        axis["tickvals"] = [fn(x) if isinstance(x, str) else x for x in tickvals]
    cat_arr = axis.get("categoryarray")
    if isinstance(cat_arr, list):
        axis["categoryarray"] = [fn(x) if isinstance(x, str) else x for x in cat_arr]


def _translate_layout_dict(
    layout: dict[str, Any], tr: Translator
) -> None:
    fn = tr.translate
    title = layout.get("title")
    if isinstance(title, str):
        layout["title"] = fn(title)
    elif isinstance(title, dict):
        if isinstance(title.get("text"), str):
            title["text"] = fn(title["text"])
        sub = title.get("subtitle")
        if isinstance(sub, str):
            title["subtitle"] = fn(sub)
        elif isinstance(sub, dict) and isinstance(sub.get("text"), str):
            sub["text"] = fn(sub["text"])

    layout["separators"] = ".," if tr.target_lang == "en" else ",\u202f"

    for k, v in list(layout.items()):
        if isinstance(v, dict) and k.startswith(("xaxis", "yaxis")):
            _translate_axis(v, fn)
            uht = v.get("unifiedhovertitle")
            if isinstance(uht, dict) and isinstance(uht.get("text"), str):
                uht["text"] = tr.translate_hover(uht["text"])
        elif isinstance(v, dict) and k.startswith("scene"):
            for ax_name in ("xaxis", "yaxis", "zaxis"):
                if isinstance(v.get(ax_name), dict):
                    _translate_axis(v[ax_name], fn)
            for ann in v.get("annotations") or ():
                if isinstance(ann, dict) and isinstance(ann.get("text"), str):
                    ann["text"] = fn(ann["text"])
        elif isinstance(v, dict) and k.startswith("coloraxis"):
            cb = v.get("colorbar")
            if isinstance(cb, dict):
                ct = cb.get("title")
                if isinstance(ct, str):
                    cb["title"] = fn(ct)
                elif isinstance(ct, dict) and isinstance(ct.get("text"), str):
                    ct["text"] = fn(ct["text"])

    legend = layout.get("legend")
    if isinstance(legend, dict):
        ltitle = legend.get("title")
        if isinstance(ltitle, str):
            legend["title"] = fn(ltitle)
        elif isinstance(ltitle, dict) and isinstance(ltitle.get("text"), str):
            ltitle["text"] = fn(ltitle["text"])

    for ann in layout.get("annotations") or ():
        if isinstance(ann, dict) and isinstance(ann.get("text"), str):
            ann["text"] = fn(ann["text"])

    for menu in layout.get("updatemenus") or ():
        if isinstance(menu, dict):
            for btn in menu.get("buttons") or ():
                if isinstance(btn, dict) and isinstance(btn.get("label"), str):
                    btn["label"] = fn(btn["label"])

    for slider in layout.get("sliders") or ():
        if isinstance(slider, dict):
            cv = slider.get("currentvalue")
            if isinstance(cv, dict):
                if isinstance(cv.get("prefix"), str):
                    cv["prefix"] = fn(cv["prefix"])
                if isinstance(cv.get("suffix"), str):
                    cv["suffix"] = fn(cv["suffix"])
            for step in slider.get("steps") or ():
                if isinstance(step, dict) and isinstance(step.get("label"), str):
                    step["label"] = fn(step["label"])


def _translate_nested_text(obj: Any, tr: Translator) -> Any:
    """Translate a scalar, 1D/2D list, or numpy array of trace ``text`` strings."""
    if isinstance(obj, str):
        if tr.target_lang == "en" and _FR_NUMERIC_ONLY.match(obj):
            return tr._post_format(obj)
        return tr.translate(obj)
    if isinstance(obj, list):
        return [_translate_nested_text(x, tr) for x in obj]
    if isinstance(obj, tuple):
        return [_translate_nested_text(x, tr) for x in obj]
    if hasattr(obj, "ndim") and hasattr(obj, "tolist"):
        import numpy as np

        translated = _translate_nested_text(obj.tolist(), tr)
        return np.array(translated, dtype=object)
    return obj


def _has_string(obj: Any) -> bool:
    """Return True if ``obj`` contains at least one string (scalar or nested)."""
    if isinstance(obj, str):
        return True
    if isinstance(obj, (list, tuple)):
        return any(_has_string(x) for x in obj)
    if (
        hasattr(obj, "dtype")
        and hasattr(obj, "tolist")
        and obj.dtype.kind in ("U", "S", "O")
    ):
        return _has_string(obj.tolist())
    return False


def _translate_cat_axis(vals: Any, fn: Any) -> Any:
    """Translate 1-D or nested multi-level categorical axis arrays."""
    seq = vals.tolist() if hasattr(vals, "tolist") else vals
    if not isinstance(seq, (list, tuple)) or not seq:
        return vals
    if isinstance(seq[0], str):
        return [fn(v) if isinstance(v, str) else v for v in seq]
    if isinstance(seq[0], (list, tuple)) and any(_has_string(row) for row in seq):
        return [_translate_cat_axis(row, fn) for row in seq]
    return vals


def _translate_trace_dict(trace: dict[str, Any], tr: Translator) -> None:
    fn = tr.translate
    if isinstance(trace.get("name"), str):
        trace["name"] = fn(trace["name"])
    lgt = trace.get("legendgrouptitle")
    if isinstance(lgt, str):
        trace["legendgrouptitle"] = fn(lgt)
    elif isinstance(lgt, dict) and isinstance(lgt.get("text"), str):
        lgt["text"] = fn(lgt["text"])
    if isinstance(trace.get("hovertemplate"), str):
        trace["hovertemplate"] = tr.translate_hover(trace["hovertemplate"])
    elif isinstance(trace.get("hovertemplate"), list):
        trace["hovertemplate"] = [
            tr.translate_hover(h) if isinstance(h, str) else h
            for h in trace["hovertemplate"]
        ]
    txt = trace.get("text")
    if txt is not None and (
        isinstance(txt, (str, list, tuple)) or hasattr(txt, "tolist")
    ):
        trace["text"] = _translate_nested_text(txt, tr)
    cd = trace.get("customdata")
    if cd is not None and _has_string(cd):
        trace["customdata"] = _translate_nested_text(cd, tr)
    for axis_key in ("x", "y"):
        vals = trace.get(axis_key)
        if vals is not None:
            translated = _translate_cat_axis(vals, fn)
            if translated is not vals:
                trace[axis_key] = translated
    for cb_owner in (trace, trace.get("marker")):
        if isinstance(cb_owner, dict):
            cb = cb_owner.get("colorbar")
            if isinstance(cb, dict):
                ct = cb.get("title")
                if isinstance(ct, str):
                    cb["title"] = fn(ct)
                elif isinstance(ct, dict) and isinstance(ct.get("text"), str):
                    ct["text"] = fn(ct["text"])


def translate_figure(fig: Any, tr: Translator) -> Any:
    """Return a translated copy of a Plotly ``Figure`` (never mutates cached figs)."""
    if not hasattr(fig, "to_dict"):
        return fig
    import plotly.graph_objects as go

    spec = copy.deepcopy(fig.to_dict())
    if isinstance(spec.get("layout"), dict):
        _translate_layout_dict(spec["layout"], tr)
    for trace in spec.get("data") or ():
        if isinstance(trace, dict):
            _translate_trace_dict(trace, tr)
    for frame in spec.get("frames") or ():
        if isinstance(frame, dict):
            if isinstance(frame.get("layout"), dict):
                _translate_layout_dict(frame["layout"], tr)
            for trace in frame.get("data") or ():
                if isinstance(trace, dict):
                    _translate_trace_dict(trace, tr)
    return go.Figure(spec)


def _translate_df(df: pd.DataFrame, tr: Translator) -> pd.DataFrame:
    out = df.copy()
    out.columns = [
        tr.translate(c) if isinstance(c, str) else c for c in out.columns
    ]
    if isinstance(out.index.name, str):
        out.index.name = tr.translate(out.index.name)
    if out.index.dtype == object:
        out.index = out.index.map(lambda v: tr.translate(v) if isinstance(v, str) else v)
    for col in out.columns:
        if out[col].dtype == object or pd.api.types.is_string_dtype(out[col]):
            out[col] = out[col].map(
                lambda v: tr.translate(v) if isinstance(v, str) else v
            )
    return out


def translate_dataframe(obj: Any, tr: Translator) -> Any:
    """Translate a DataFrame or pandas Styler (headers & string cells only)."""
    if isinstance(obj, pd.DataFrame):
        return _translate_df(obj, tr)
    # pandas Styler: translate a lightweight clone of its underlying data and
    # preserve formatting cleanly where possible.
    if hasattr(obj, "data") and isinstance(obj.data, pd.DataFrame):
        try:
            rendered = obj.data.copy()
            # Keep formatted string values if display_funcs are present.
            # Build object-typed replacement columns so pandas 3+ never drops
            # string assignments into numeric float64/int64 columns.
            fmt_funcs = getattr(obj, "_display_funcs", None)
            if fmt_funcs:
                n_rows, n_cols = rendered.shape
                col_updates: dict[int, dict[int, str]] = {}
                for (r_idx, c_idx), fn in fmt_funcs.items():
                    if r_idx < n_rows and c_idx < n_cols:
                        val = rendered.iat[r_idx, c_idx]
                        try:
                            formatted = fn(val)
                            if isinstance(formatted, str):
                                col_updates.setdefault(c_idx, {})[r_idx] = (
                                    tr.translate(formatted)
                                )
                        except Exception:  # noqa: BLE001, S110
                            pass
                if col_updates:
                    cols_list = [
                        rendered.iloc[:, i].astype(object)
                        if i in col_updates
                        else rendered.iloc[:, i]
                        for i in range(n_cols)
                    ]
                    for c_idx, rows_map in col_updates.items():
                        s = cols_list[c_idx].copy()
                        for r_idx, text_val in rows_map.items():
                            s.iat[r_idx] = text_val
                        cols_list[c_idx] = s
                    rendered = pd.concat(cols_list, axis=1)
                    rendered.columns = obj.data.columns
                    rendered.index = obj.data.index
            return _translate_df(rendered, tr)
        except Exception:  # noqa: BLE001
            return obj
    return obj

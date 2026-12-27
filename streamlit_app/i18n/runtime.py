"""
Non-invasive Streamlit runtime translation bridge
=================================================

Installs lightweight wrappers on ``streamlit`` and ``DeltaGenerator`` once per
process. When ``get_lang() == source_lang`` the wrappers pass straight through
with zero overhead; when ``get_lang() != source_lang`` they translate displayed
labels, tooltips, Markdown, Plotly figures, and DataFrames while leaving all
widget ``key``s and internal option values completely untouched.

Author: Thomas Vaudescal
Created: 2026
"""

from __future__ import annotations

import dataclasses
import functools
import logging
import re
from collections.abc import Callable, Iterator
from contextlib import nullcontext
from contextvars import ContextVar
from typing import Any

import streamlit as st
from streamlit.delta_generator import DeltaGenerator
from streamlit.runtime.scriptrunner_utils.script_run_context import get_script_run_ctx

from streamlit_app.i18n.core import (
    Lang,
    Translator,
    _normalize_key,
    get_lang,
    translate_dataframe,
    translate_figure,
)

_ACTIVE_SOURCE: Lang = "en"
_ACTIVE_TRANSLATOR: Translator | None = None
_INSTALLED = False
_DG_ORIGINALS: dict[str, Any] = {}
_ST_ORIGINALS: dict[str, Any] = {}
_LANG_SWITCHED_CTX: ContextVar[bool] = ContextVar("_i18n_lang_switched", default=False)
_OPTIONS_CTX: ContextVar[dict[str, Any] | None] = ContextVar(
    "_i18n_options_ctx", default=None
)
_SYNC_DELTA_TYPES = frozenset(
    {"selectbox", "radio", "multiselect", "slider", "button_group"}
)

_TEXT_METHODS = (
    "markdown",
    "caption",
    "title",
    "header",
    "subheader",
    "info",
    "warning",
    "error",
    "success",
    "text",
    "html",
)
_LABEL_FIRST_WIDGETS = (
    "button",
    "checkbox",
    "toggle",
    "slider",
    "number_input",
    "text_input",
    "text_area",
    "expander",
    "popover",
    "metric",
    "download_button",
)
_LATEX_TEXT_CMD = re.compile(r"(\\text\{)([^{}]*)(\})")
_OPTIONS_WIDGETS = (
    "selectbox",
    "multiselect",
    "radio",
    "pills",
    "segmented_control",
    "select_slider",
)


def _current_translator() -> Translator | None:
    if _ACTIVE_TRANSLATOR is None or get_lang() == _ACTIVE_SOURCE:
        return None
    return _ACTIVE_TRANSLATOR


def _tr_str(val: Any, tr: Translator) -> Any:
    return tr.translate(val) if isinstance(val, str) else val


def _wrap_text(orig: Callable[..., Any]) -> Callable[..., Any]:
    @functools.wraps(orig)
    def wrapper(*args: Any, **kwargs: Any) -> Any:
        tr = _current_translator()
        if tr is None:
            return orig(*args, **kwargs)
        args_l = list(args)
        # DeltaGenerator bound method: args[0] is self, args[1] is body;
        # module-level st.fn: args[0] is body.
        idx = 1 if (args_l and isinstance(args_l[0], DeltaGenerator)) else 0
        if len(args_l) > idx and isinstance(args_l[idx], str):
            args_l[idx] = tr.translate(args_l[idx])
        elif "body" in kwargs and isinstance(kwargs["body"], str):
            kwargs = {**kwargs, "body": tr.translate(kwargs["body"])}
        if "help" in kwargs and isinstance(kwargs["help"], str):
            kwargs = {**kwargs, "help": tr.translate(kwargs["help"])}
        return orig(*args_l, **kwargs)

    return wrapper


def _wrap_write(orig: Callable[..., Any]) -> Callable[..., Any]:
    @functools.wraps(orig)
    def wrapper(*args: Any, **kwargs: Any) -> Any:
        tr = _current_translator()
        if tr is None:
            return orig(*args, **kwargs)
        start = 1 if (args and isinstance(args[0], DeltaGenerator)) else 0
        new_args = list(args[:start]) + [
            tr.translate(a) if isinstance(a, str) else a for a in args[start:]
        ]
        return orig(*new_args, **kwargs)

    return wrapper


def _wrap_label_widget(orig: Callable[..., Any]) -> Callable[..., Any]:
    @functools.wraps(orig)
    def wrapper(*args: Any, **kwargs: Any) -> Any:
        tr = _current_translator()
        if tr is None:
            return orig(*args, **kwargs)
        args_l = list(args)
        idx = 1 if (args_l and isinstance(args_l[0], DeltaGenerator)) else 0
        if len(args_l) > idx and isinstance(args_l[idx], str):
            args_l[idx] = tr.translate(args_l[idx])
        elif "label" in kwargs and isinstance(kwargs["label"], str):
            kwargs = {**kwargs, "label": tr.translate(kwargs["label"])}
        # For st.metric(label, value, delta=...)
        if (
            orig.__name__ == "metric"
            and len(args_l) > idx + 1
            and isinstance(args_l[idx + 1], str)
        ):
            args_l[idx + 1] = tr.translate(args_l[idx + 1])
        str_kws = (
            ("help", "placeholder", "delta", "value")
            if orig.__name__ == "metric"
            else ("help", "placeholder")
        )
        for kw in str_kws:
            if kw in kwargs and isinstance(kwargs[kw], str):
                kwargs = {**kwargs, kw: tr.translate(kwargs[kw])}
        return orig(*args_l, **kwargs)

    return wrapper


def _build_wire_aliases(
    options: Any,
    base_fmt: Any,
    translator: Translator,
    *,
    is_source_lang: bool,
) -> dict[str, str]:
    if options is None:
        return {}
    try:
        opt_iter = iter(options)
    except TypeError:
        return {}
    fmt = base_fmt if callable(base_fmt) else str
    pairs: list[tuple[str, str]] = []
    for opt in opt_iter:
        try:
            src_lbl = str(fmt(opt))
        except (AttributeError, IndexError, KeyError, TypeError, ValueError) as exc:
            logging.getLogger(__name__).debug(
                "Skipping wire alias for option %r: %s", opt, exc
            )
            continue
        dst_lbl = str(_tr_str(src_lbl, translator))
        cur_lbl, other_lbl = (
            (src_lbl, dst_lbl) if is_source_lang else (dst_lbl, src_lbl)
        )
        pairs.append((cur_lbl, other_lbl))
    current_labels = {cur for cur, _ in pairs}
    aliases: dict[str, str] = {}
    ambiguous: set[str] = set()
    for cur_lbl, other_lbl in pairs:
        if (
            other_lbl == cur_lbl
            or other_lbl in current_labels
            or other_lbl in ambiguous
        ):
            continue
        if other_lbl in aliases and aliases[other_lbl] != cur_lbl:
            del aliases[other_lbl]
            ambiguous.add(other_lbl)
        else:
            aliases[other_lbl] = cur_lbl
    return aliases


def _wrap_options_widget(orig: Callable[..., Any]) -> Callable[..., Any]:
    @functools.wraps(orig)
    def wrapper(*args: Any, **kwargs: Any) -> Any:
        translator = _ACTIVE_TRANSLATOR
        if translator is None:
            return orig(*args, **kwargs)
        args_l = list(args)
        idx = 1 if (args_l and isinstance(args_l[0], DeltaGenerator)) else 0
        kwargs = dict(kwargs)

        has_pos_options = len(args_l) > idx + 1
        options = args_l[idx + 1] if has_pos_options else kwargs.get("options")
        if isinstance(options, Iterator):
            options = list(options)
            if has_pos_options:
                args_l[idx + 1] = options
            else:
                kwargs["options"] = options

        has_pos_fmt = len(args_l) > idx + 3
        base_fmt = args_l[idx + 3] if has_pos_fmt else kwargs.get("format_func")

        tr = _current_translator()
        aliases = _build_wire_aliases(
            options, base_fmt, translator, is_source_lang=(tr is None)
        )

        if tr is not None:
            if len(args_l) > idx and isinstance(args_l[idx], str):
                args_l[idx] = tr.translate(args_l[idx])
            elif "label" in kwargs and isinstance(kwargs["label"], str):
                kwargs["label"] = tr.translate(kwargs["label"])
            if isinstance(kwargs.get("help"), str):
                kwargs["help"] = tr.translate(kwargs["help"])
            if isinstance(kwargs.get("placeholder"), str):
                kwargs["placeholder"] = tr.translate(kwargs["placeholder"])
            if isinstance(kwargs.get("captions"), (list, tuple)):
                kwargs["captions"] = [_tr_str(c, tr) for c in kwargs["captions"]]
            # Wrap format_func so displayed labels translate while internal option
            # values returned to Python stay 100 % identical!
            if callable(base_fmt):

                def wrapped_fmt(
                    v: Any, _f: Callable[..., Any] = base_fmt, _t: Translator = tr
                ) -> Any:
                    return _tr_str(_f(v), _t)

            else:

                def wrapped_fmt(v: Any, _t: Translator = tr) -> str:
                    return _t.translate(str(v))

            if has_pos_fmt:
                args_l[idx + 3] = wrapped_fmt
            else:
                kwargs["format_func"] = wrapped_fmt

        token = _OPTIONS_CTX.set(
            {
                "lang_switched": _LANG_SWITCHED_CTX.get(),
                "aliases": aliases,
            }
        )
        try:
            return orig(*args_l, **kwargs)
        finally:
            _OPTIONS_CTX.reset(token)

    return wrapper


def _wrap_tabs(orig: Callable[..., Any]) -> Callable[..., Any]:
    @functools.wraps(orig)
    def wrapper(*args: Any, **kwargs: Any) -> Any:
        tr = _current_translator()
        if tr is None:
            return orig(*args, **kwargs)
        args_l = list(args)
        idx = 1 if (args_l and isinstance(args_l[0], DeltaGenerator)) else 0
        if len(args_l) > idx and isinstance(args_l[idx], (list, tuple)):
            args_l[idx] = [_tr_str(lbl, tr) for lbl in args_l[idx]]
        elif "tabs" in kwargs and isinstance(kwargs["tabs"], (list, tuple)):
            kwargs = {**kwargs, "tabs": [_tr_str(lbl, tr) for lbl in kwargs["tabs"]]}
        return orig(*args_l, **kwargs)

    return wrapper


def _wrap_plotly_chart(orig: Callable[..., Any]) -> Callable[..., Any]:
    @functools.wraps(orig)
    def wrapper(*args: Any, **kwargs: Any) -> Any:
        tr = _current_translator()
        if tr is None:
            return orig(*args, **kwargs)
        args_l = list(args)
        idx = 1 if (args_l and isinstance(args_l[0], DeltaGenerator)) else 0
        if len(args_l) > idx:
            args_l[idx] = translate_figure(args_l[idx], tr)
        elif "figure_or_data" in kwargs:
            kwargs = {
                **kwargs,
                "figure_or_data": translate_figure(kwargs["figure_or_data"], tr),
            }
        return orig(*args_l, **kwargs)

    return wrapper


def _translate_latex(text: str, tr: Translator) -> str:
    """Translate a raw LaTeX expression without corrupting macros.

    Checks exact/normalised full-string matches first (for curated equation
    translations in catalogs), then translates only plain prose inside
    ``\\text{...}`` blocks so KaTeX commands remain untouched.
    """
    if not text or not text.strip():
        return text
    hit = tr.exact.get(text)
    if hit is not None:
        return hit
    lead_len = len(text) - len(text.lstrip())
    trail_len = len(text) - len(text.rstrip())
    core = text[lead_len : len(text) - trail_len if trail_len else len(text)]
    norm_hit = tr._norm_exact.get(_normalize_key(core))
    if norm_hit is not None:
        lead = text[:lead_len]
        trail = text[len(text) - trail_len :] if trail_len else ""
        return lead + norm_hit + trail
    if r"\text{" not in text:
        return text
    return _LATEX_TEXT_CMD.sub(
        lambda m: m.group(1) + tr.translate_plain(m.group(2)) + m.group(3),
        text,
    )


def _wrap_latex(orig: Callable[..., Any]) -> Callable[..., Any]:
    @functools.wraps(orig)
    def wrapper(*args: Any, **kwargs: Any) -> Any:
        tr = _current_translator()
        if tr is None:
            return orig(*args, **kwargs)
        args_l = list(args)
        idx = 1 if (args_l and isinstance(args_l[0], DeltaGenerator)) else 0
        if len(args_l) > idx and isinstance(args_l[idx], str):
            args_l[idx] = _translate_latex(args_l[idx], tr)
        elif "body" in kwargs and isinstance(kwargs["body"], str):
            kwargs = {**kwargs, "body": _translate_latex(kwargs["body"], tr)}
        if "help" in kwargs and isinstance(kwargs["help"], str):
            kwargs = {**kwargs, "help": tr.translate(kwargs["help"])}
        return orig(*args_l, **kwargs)

    return wrapper


def _wrap_status(orig: Callable[..., Any]) -> Callable[..., Any]:
    @functools.wraps(orig)
    def wrapper(*args: Any, **kwargs: Any) -> Any:
        tr = _current_translator()
        if tr is not None:
            args_l = list(args)
            idx = 1 if (args_l and isinstance(args_l[0], DeltaGenerator)) else 0
            if len(args_l) > idx and isinstance(args_l[idx], str):
                args_l[idx] = tr.translate(args_l[idx])
            elif "label" in kwargs and isinstance(kwargs["label"], str):
                kwargs = {**kwargs, "label": tr.translate(kwargs["label"])}
            container = orig(*args_l, **kwargs)
        else:
            container = orig(*args, **kwargs)
        orig_update = getattr(container, "update", None)
        if callable(orig_update) and not getattr(orig_update, "_i18n_wrapped", False):

            @functools.wraps(orig_update)
            def _wrapped_update(*u_args: Any, **u_kwargs: Any) -> Any:
                tr_u = _current_translator()
                if tr_u is not None:
                    u_args_l = list(u_args)
                    if u_args_l and isinstance(u_args_l[0], str):
                        u_args_l[0] = tr_u.translate(u_args_l[0])
                    elif "label" in u_kwargs and isinstance(u_kwargs["label"], str):
                        u_kwargs = {
                            **u_kwargs,
                            "label": tr_u.translate(u_kwargs["label"]),
                        }
                    return orig_update(*u_args_l, **u_kwargs)
                return orig_update(*u_args, **u_kwargs)

            _wrapped_update._i18n_wrapped = True  # type: ignore[attr-defined]
            try:
                container.update = _wrapped_update
            except (AttributeError, TypeError):
                pass
        return container

    return wrapper


def _translate_column_config(
    cfg: dict[Any, Any], tr: Translator
) -> dict[Any, Any]:
    """Translate ``column_config`` keys AND per-column ``label`` / ``help`` fields."""
    out: dict[Any, Any] = {}
    for k, v in cfg.items():
        tk = _tr_str(k, tr)
        if isinstance(v, str):
            out[tk] = tr.translate(v)
        elif isinstance(v, dict):
            tv = dict(v)
            if isinstance(tv.get("label"), str):
                tv["label"] = tr.translate(tv["label"])
            if isinstance(tv.get("help"), str):
                tv["help"] = tr.translate(tv["help"])
            out[tk] = tv
        else:
            out[tk] = v
    return out


def _wrap_dataframe(orig: Callable[..., Any]) -> Callable[..., Any]:
    @functools.wraps(orig)
    def wrapper(*args: Any, **kwargs: Any) -> Any:
        tr = _current_translator()
        if tr is None:
            return orig(*args, **kwargs)
        args_l = list(args)
        idx = 1 if (args_l and isinstance(args_l[0], DeltaGenerator)) else 0
        if len(args_l) > idx:
            args_l[idx] = translate_dataframe(args_l[idx], tr)
        elif "data" in kwargs:
            kwargs = {**kwargs, "data": translate_dataframe(kwargs["data"], tr)}
        if isinstance(kwargs.get("column_config"), dict):
            kwargs = {
                **kwargs,
                "column_config": _translate_column_config(kwargs["column_config"], tr),
            }
        return orig(*args_l, **kwargs)

    return wrapper


def _wrap_spinner(orig: Callable[..., Any]) -> Callable[..., Any]:
    @functools.wraps(orig)
    def wrapper(*args: Any, **kwargs: Any) -> Any:
        tr = _current_translator()
        if tr is None:
            return orig(*args, **kwargs)
        args_l = list(args)
        if args_l and isinstance(args_l[0], str):
            args_l[0] = tr.translate(args_l[0])
        elif isinstance(kwargs.get("text"), str):
            kwargs = {**kwargs, "text": tr.translate(kwargs["text"])}
        return orig(*args_l, **kwargs)

    return wrapper


def _wrap_enqueue(orig: Callable[..., Any]) -> Callable[..., Any]:
    @functools.wraps(orig)
    def wrapper(
        self: DeltaGenerator,
        delta_type: str,
        element_proto: Any,
        layout_config: Any = None,
        has_one_shot_effect: bool = False,
        agent_props: str | None = None,
    ) -> Any:
        ctx_info = _OPTIONS_CTX.get()
        if ctx_info is not None and delta_type in _SYNC_DELTA_TYPES:
            ctx = get_script_run_ctx()
            element_id = getattr(element_proto, "id", None)
            if ctx is not None and element_id:
                raw_ss = getattr(ctx.session_state, "_state", ctx.session_state)
                lock = getattr(ctx.session_state, "_lock", None)
                with lock if lock is not None else nullcontext():
                    new_ws = getattr(raw_ss, "_new_widget_state", None)
                    meta = (
                        new_ws.widget_metadata.get(element_id)
                        if new_ws is not None
                        else None
                    )
                    if meta is not None and meta.value_type in (
                        "string_value",
                        "string_array_value",
                    ):
                        # Part 1: Proactive frontend wire resync on language switch
                        if (
                            ctx_info["lang_switched"]
                            and delta_type != "button_group"
                            and not getattr(element_proto, "set_value", False)
                        ):
                            try:
                                val = raw_ss.get_widget_value(element_id)
                            except KeyError:
                                pass
                            else:
                                serialized = meta.serializer(val)
                                if meta.value_type == "string_value":
                                    if serialized is not None:
                                        element_proto.raw_value = serialized
                                    element_proto.set_value = True
                                    has_one_shot_effect = True
                                else:
                                    if hasattr(element_proto, "raw_values"):
                                        element_proto.raw_values[:] = serialized
                                    else:
                                        element_proto.raw_value[:] = serialized
                                    element_proto.set_value = True
                                    has_one_shot_effect = True

                        # Part 2: Defensive stale-wire alias guard on deserializer
                        aliases: dict[str, str] = ctx_info["aliases"]
                        if (
                            aliases
                            and new_ws is not None
                            and not getattr(meta.deserializer, "_i18n_aliased", False)
                        ):
                            orig_deser = meta.deserializer
                            if meta.value_type == "string_value":

                                def _aliased_deser(
                                    ui_value: Any,
                                    _orig: Callable[[Any], Any] = orig_deser,
                                    _aliases: dict[str, str] = aliases,
                                ) -> Any:
                                    if isinstance(ui_value, str):
                                        ui_value = _aliases.get(ui_value, ui_value)
                                    return _orig(ui_value)

                            else:

                                def _aliased_deser(
                                    ui_value: Any,
                                    _orig: Callable[[Any], Any] = orig_deser,
                                    _aliases: dict[str, str] = aliases,
                                ) -> Any:
                                    if ui_value is not None:
                                        ui_value = [
                                            _aliases.get(v, v)
                                            if isinstance(v, str)
                                            else v
                                            for v in ui_value
                                        ]
                                    return _orig(ui_value)

                            _aliased_deser._i18n_aliased = True  # type: ignore[attr-defined]
                            new_ws.set_widget_metadata(
                                dataclasses.replace(meta, deserializer=_aliased_deser)
                            )

        return orig(
            self,
            delta_type,
            element_proto,
            layout_config=layout_config,
            has_one_shot_effect=has_one_shot_effect,
            agent_props=agent_props,
        )

    return wrapper


def _install_once() -> None:
    global _INSTALLED
    if _INSTALLED:
        return
    mapping: list[tuple[tuple[str, ...], Callable[[Any], Any]]] = [
        (_TEXT_METHODS, _wrap_text),
        (("latex",), _wrap_latex),
        (("write",), _wrap_write),
        (_LABEL_FIRST_WIDGETS, _wrap_label_widget),
        (("status",), _wrap_status),
        (_OPTIONS_WIDGETS, _wrap_options_widget),
        (("tabs",), _wrap_tabs),
        (("plotly_chart",), _wrap_plotly_chart),
        (("dataframe", "table"), _wrap_dataframe),
    ]
    for names, factory in mapping:
        for name in names:
            if hasattr(DeltaGenerator, name):
                orig_dg = getattr(DeltaGenerator, name)
                _DG_ORIGINALS[name] = orig_dg
                setattr(DeltaGenerator, name, factory(orig_dg))
            if hasattr(st, name):
                orig_st = getattr(st, name)
                _ST_ORIGINALS[name] = orig_st
                setattr(st, name, factory(orig_st))
    if hasattr(DeltaGenerator, "_enqueue"):
        orig_enqueue = DeltaGenerator._enqueue
        _DG_ORIGINALS["_enqueue"] = orig_enqueue
        DeltaGenerator._enqueue = _wrap_enqueue(orig_enqueue)  # type: ignore[method-assign]
    if hasattr(st, "spinner"):
        _ST_ORIGINALS["spinner"] = st.spinner
        st.spinner = _wrap_spinner(st.spinner)
    _INSTALLED = True


def raw_sidebar_radio(*args: Any, **kwargs: Any) -> Any:
    """Call unwrapped ``st.sidebar.radio`` (used by the language selector itself)."""
    orig = _DG_ORIGINALS.get("radio", DeltaGenerator.radio)
    return orig(st.sidebar, *args, **kwargs)


def activate_translation(translator: Translator, *, source_lang: Lang) -> Lang:
    """Install the bridge (once) and bind ``translator`` for this app run."""
    global _ACTIVE_SOURCE, _ACTIVE_TRANSLATOR
    _install_once()
    _ACTIVE_SOURCE = source_lang
    _ACTIVE_TRANSLATOR = translator
    curr_lang = get_lang()
    if get_script_run_ctx() is not None:
        prev_lang = st.session_state.get("_i18n_prev_lang")
        _LANG_SWITCHED_CTX.set(prev_lang is not None and prev_lang != curr_lang)
        st.session_state["_i18n_prev_lang"] = curr_lang
    else:
        _LANG_SWITCHED_CTX.set(False)
    return curr_lang


def deactivate_translation() -> None:
    """Disable runtime translation (useful for clean test teardown)."""
    global _ACTIVE_TRANSLATOR
    _ACTIVE_TRANSLATOR = None
    _LANG_SWITCHED_CTX.set(False)


def uninstall_translation() -> None:
    """Restore original ``streamlit`` and ``DeltaGenerator`` attributes."""
    global _ACTIVE_TRANSLATOR, _INSTALLED
    for name, orig in list(_DG_ORIGINALS.items()):
        setattr(DeltaGenerator, name, orig)
    for name, orig in list(_ST_ORIGINALS.items()):
        setattr(st, name, orig)
    _DG_ORIGINALS.clear()
    _ST_ORIGINALS.clear()
    _ACTIVE_TRANSLATOR = None
    _INSTALLED = False
    _LANG_SWITCHED_CTX.set(False)

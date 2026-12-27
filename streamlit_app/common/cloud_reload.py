"""
Automatic stale-submodule reload guard for Streamlit Community Cloud
====================================================================

Streamlit Community Cloud deploys commits that do not alter ``requirements.txt``
by running ``git pull`` inside the already-running container without rebooting
Python or running ``LocalSourcesWatcher``. Streamlit re-executes the entrypoint
``app.py`` from disk, while every previously imported project submodule stays
frozen in ``sys.modules`` from the previous boot.

Calling :func:`ensure_fresh_modules` at the top of each ``app.py`` — right after
``sys.path`` setup and **before** importing any local module — detects a change
in the repository's Git ``HEAD`` commit in ~0.05 ms (pure file reads, no
subprocesses), cleanly unwraps monkeypatches (i18n and WebGL guards), evicts
stale pure-Python modules under ``streamlit_app/`` and ``backend/`` (never
compiled ``.so``/``.pyd`` Rust/C extensions), clears Streamlit caches, and
resets stale session state while preserving the active UI language.

It also self-heals a container that was booted before this guard existed: on
the first call outside ``pytest``, if project submodules are already present in
``sys.modules``, they are evicted once so the very first post-deploy rerun
loads the fresh tree without requiring a manual "Reboot app".

Author: Thomas Vaudescal
Created: 2026
"""

from __future__ import annotations

import importlib
import logging
import sys
import threading
from pathlib import Path
from types import ModuleType

__all__ = ["ensure_fresh_modules", "read_git_head"]

_LOGGER = logging.getLogger(__name__)
_LOCK = threading.Lock()
_LOADED_REV: str | None = None
_EVICTION_GEN: int = 0

_SESSION_REV_KEY = "_cloud_code_rev"
_LANG_KEY = "app_language"
_BINARY_SUFFIXES = frozenset({".so", ".pyd", ".dll", ".dylib"})

# Kept in sys.modules so _LOADED_REV / _EVICTION_GEN survive across reruns
# without breaking parent-package hierarchy or Streamlit's ``__main__`` script
# module.
_KEEP_MODULES = frozenset(
    {
        "__main__",
        "streamlit_app",
        "streamlit_app.common",
        "streamlit_app.common.cloud_reload",
    }
)
# Imported by streamlit_app/common/__init__.py when app.py imports cloud_reload.
_BOOTSTRAP_IGNORE = _KEEP_MODULES | frozenset(
    {
        "streamlit_app.common.plotly_fullscreen_fix",
    }
)


def _resolve_git_dirs(project_root: Path) -> tuple[Path, Path] | None:
    """Return ``(git_dir, common_dir)`` for a normal repo or linked worktree."""
    dot_git = project_root / ".git"
    if dot_git.is_dir():
        return dot_git, dot_git
    if dot_git.is_file():
        try:
            raw = dot_git.read_text(encoding="utf-8").strip()
        except OSError:
            return None
        if not raw.startswith("gitdir:"):
            return None
        git_dir = Path(raw[len("gitdir:") :].strip())
        if not git_dir.is_absolute():
            git_dir = (project_root / git_dir).resolve()
        common_file = git_dir / "commondir"
        if common_file.is_file():
            try:
                rel = common_file.read_text(encoding="utf-8").strip()
                common_dir = (git_dir / rel).resolve()
                return git_dir, common_dir
            except OSError:
                return git_dir, git_dir
        return git_dir, git_dir
    return None


def _lookup_packed_ref(common_dir: Path, ref_name: str) -> str | None:
    packed = common_dir / "packed-refs"
    if not packed.is_file():
        return None
    try:
        for line in packed.read_text(encoding="utf-8").splitlines():
            if not line or line.startswith(("#", "^")):
                continue
            parts = line.split(" ", 1)
            if len(parts) == 2 and parts[1].strip() == ref_name:
                return parts[0].strip()
    except OSError:
        return None
    return None


def read_git_head(project_root: Path) -> str | None:
    """Return the 40-char commit SHA at ``HEAD`` without spawning ``git``."""
    dirs = _resolve_git_dirs(project_root)
    if dirs is None:
        return None
    git_dir, common_dir = dirs
    head_file = git_dir / "HEAD"
    try:
        head = head_file.read_text(encoding="utf-8").strip()
    except OSError:
        return None
    if not head:
        return None
    if head.startswith("ref:"):
        ref_name = head[len("ref:") :].strip()
        for base in (git_dir, common_dir):
            ref_file = base / ref_name
            if ref_file.is_file():
                try:
                    sha = ref_file.read_text(encoding="utf-8").strip()
                    if sha:
                        return sha
                except OSError:
                    pass
        return _lookup_packed_ref(common_dir, ref_name)
    return head


def _is_reloadable_project_module(
    mod: ModuleType, roots: tuple[Path, ...]
) -> bool:
    """Return True for pure-Python modules living under ``roots``."""
    file_attr = getattr(mod, "__file__", None)
    if isinstance(file_attr, str) and file_attr:
        path = Path(file_attr)
        if path.suffix.lower() in _BINARY_SUFFIXES:
            return False
        try:
            resolved = path.resolve()
        except OSError:
            return False
        return any(resolved.is_relative_to(root) for root in roots)

    path_attr = getattr(mod, "__path__", None)
    if path_attr is not None:
        for entry in path_attr:
            try:
                resolved = Path(entry).resolve()
            except OSError:
                continue
            if any(resolved.is_relative_to(root) for root in roots):
                return True
    return False


def _has_preloaded_project_modules(roots: tuple[Path, ...]) -> bool:
    """Detect submodules already loaded in RAM before this guard ran."""
    for name, mod in list(sys.modules.items()):
        if name in _BOOTSTRAP_IGNORE or mod is None:
            continue
        if _is_reloadable_project_module(mod, roots):
            return True
    return False


def _unwrap_webgl_guard() -> None:
    """Restore ``st.plotly_chart`` / ``DeltaGenerator.plotly_chart`` if wrapped."""
    try:
        import streamlit as st
        from streamlit.delta_generator import DeltaGenerator
    except Exception:  # noqa: BLE001
        return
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


def _unwrap_i18n_runtime() -> None:
    """Cleanly restore ``streamlit`` and ``DeltaGenerator`` before eviction."""
    rt = sys.modules.get("streamlit_app.i18n.runtime")
    if rt is None:
        return
    uninstall = getattr(rt, "uninstall_translation", None)
    if callable(uninstall):
        uninstall()
        return
    # Backwards-compatibility for a live container booted before
    # uninstall_translation existed.
    try:
        import streamlit as st
        from streamlit.delta_generator import DeltaGenerator
    except Exception:  # noqa: BLE001
        return
    dg_orig = getattr(rt, "_DG_ORIGINALS", None)
    if isinstance(dg_orig, dict):
        for name, orig in list(dg_orig.items()):
            setattr(DeltaGenerator, name, orig)
        dg_orig.clear()
    st_orig = getattr(rt, "_ST_ORIGINALS", None)
    if isinstance(st_orig, dict):
        for name, orig in list(st_orig.items()):
            setattr(st, name, orig)
        st_orig.clear()
    if hasattr(rt, "_INSTALLED"):
        rt._INSTALLED = False
    if hasattr(rt, "_ACTIVE_TRANSLATOR"):
        rt._ACTIVE_TRANSLATOR = None


def _clear_streamlit_caches() -> None:
    try:
        import streamlit as st

        st.cache_data.clear()
        st.cache_resource.clear()
    except Exception:
        _LOGGER.debug("Skipping Streamlit cache clear outside runtime", exc_info=True)


def _evict_project_modules(roots: tuple[Path, ...]) -> list[str]:
    """Unwrap patches, evict pure-Python project modules, and clear caches."""
    _unwrap_webgl_guard()
    _unwrap_i18n_runtime()
    _unwrap_webgl_guard()

    evicted: list[str] = []
    for name, mod in list(sys.modules.items()):
        if name in _KEEP_MODULES or mod is None:
            continue
        if _is_reloadable_project_module(mod, roots):
            sys.modules.pop(name, None)
            evicted.append(name)

    # Clear cached child references on kept parent packages so re-imports bind
    # fresh module objects.
    for parent_name in ("streamlit_app", "streamlit_app.common"):
        parent = sys.modules.get(parent_name)
        if parent is None:
            continue
        prefix = f"{parent_name}."
        for name in evicted:
            if name.startswith(prefix):
                child = name[len(prefix) :].split(".", 1)[0]
                if child not in ("common", "cloud_reload") and hasattr(parent, child):
                    try:
                        delattr(parent, child)
                    except AttributeError:
                        pass
        if (
            parent_name == "streamlit_app.common"
            and "streamlit_app.common.plotly_fullscreen_fix" in evicted
            and hasattr(parent, "inject_plotly_fullscreen_fix")
        ):
            try:
                delattr(parent, "inject_plotly_fullscreen_fix")
            except AttributeError:
                pass

    importlib.invalidate_caches()
    _clear_streamlit_caches()
    return evicted


def _sync_session_state(current_rev: str, eviction_gen: int) -> None:
    """Reset stale session objects on revision change, keeping language."""
    try:
        import streamlit as st
        from streamlit.runtime.scriptrunner_utils.script_run_context import (
            get_script_run_ctx,
        )

        if get_script_run_ctx() is None:
            return
    except Exception:  # noqa: BLE001
        return

    session_rev = st.session_state.get(_SESSION_REV_KEY)
    if session_rev == current_rev:
        return

    had_prior_rev = _SESSION_REV_KEY in st.session_state
    if had_prior_rev or eviction_gen > 0:
        saved_lang = st.session_state.get(_LANG_KEY)
        for key in list(st.session_state.keys()):
            if key != _LANG_KEY:
                del st.session_state[key]
        if saved_lang is not None:
            st.session_state[_LANG_KEY] = saved_lang
    st.session_state[_SESSION_REV_KEY] = current_rev


def ensure_fresh_modules(project_root: Path | str) -> bool:
    """Evict stale project submodules when the repository Git ``HEAD`` changes.

    Returns ``True`` if stale modules were evicted on this call, else ``False``.
    """
    global _LOADED_REV, _EVICTION_GEN

    root = Path(project_root).resolve()
    current_rev = read_git_head(root)
    if current_rev is None:
        return False

    roots = tuple(
        (root / sub).resolve()
        for sub in ("streamlit_app", "backend")
        if (root / sub).exists()
    )
    if not roots:
        return False

    evicted_now = False
    with _LOCK:
        if _LOADED_REV is None:
            if "pytest" not in sys.modules and _has_preloaded_project_modules(roots):
                evicted = _evict_project_modules(roots)
                _EVICTION_GEN += 1
                evicted_now = True
                _LOGGER.info(
                    "Cloud reload bootstrap evicted %d stale module(s) for rev %s",
                    len(evicted),
                    current_rev[:7],
                )
            _LOADED_REV = current_rev
        elif current_rev != _LOADED_REV:
            prev_rev = _LOADED_REV
            evicted = _evict_project_modules(roots)
            _EVICTION_GEN += 1
            _LOADED_REV = current_rev
            evicted_now = True
            _LOGGER.info(
                "Cloud reload detected %s -> %s: evicted %d module(s)",
                prev_rev[:7],
                current_rev[:7],
                len(evicted),
            )
        gen = _EVICTION_GEN

    _sync_session_state(current_rev, gen)
    return evicted_now

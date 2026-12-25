"""Client-side fix for Plotly animation frames lost on Streamlit fullscreen toggle.

Root cause
----------
Streamlit >= 1.67 embeds the Fullscreen button inside Plotly's modebar
(``config.modeBarButtonsToAdd``) and flips its label/icon/callback between
``"Fullscreen"`` and ``"Close fullscreen"`` when the user expands or collapses
a chart. That changes ``config`` on ``Plotly.react(gd, {data, layout, config,
frames})``.

In ``plotly.js`` 4.2.0 (bundled with Streamlit 1.67), the config-change branch
of ``Plotly.react`` rebuilds the plot via ``Plotly.newPlot(gd, data, layout,
config)`` followed by ``Plotly.react(gd, data, layout, config)`` without
forwarding ``frames``. ``newPlot`` purges ``gd._transitionData``, leaving
``_frames = []``. Streamlit's React wrapper then fires ``onUpdate`` with that
empty frame list and persists ``frames: []`` in React state and element state,
permanently breaking Play/Pause buttons and animation sliders both inside
fullscreen and after closing it.

Additionally, for single Play/Pause toggle buttons (``args`` + ``args2``), the
``newPlot`` rebuild stops any active animation while leaving
``updatemenus[i].active`` at ``0``, so the next click triggers ``args2``
(Pause) instead of ``args`` (Play).

Fix
---
Wrap ``window.Plotly.react`` (installing a property interceptor before the
lazy ``PlotlyChart`` chunk loads, or patching immediately if already loaded)
so that whenever a rebuild drops existing/incoming frames, ``Plotly.addFrames``
restores them — and resets any stale ``animate`` toggle ``active`` index —
before the returned Promise resolves (and thus before Streamlit's ``onUpdate``
persists the figure state).
"""

from __future__ import annotations

import inspect

import streamlit as st

__all__ = [
    "PLOTLY_FULLSCREEN_PATCH_HTML",
    "PLOTLY_FULLSCREEN_PATCH_JS",
    "inject_plotly_fullscreen_fix",
]

PLOTLY_FULLSCREEN_PATCH_JS = r"""
(function () {
  var GUARD = "__derivativesPlotlyFramesFix";
  if (window[GUARD]) return;
  window[GUARD] = true;

  function resolveGraphDiv(gd) {
    return typeof gd === "string" ? document.getElementById(gd) : gd;
  }

  function resetTogglePlayButtons(gd) {
    var menus = gd && gd.layout && gd.layout.updatemenus;
    if (!Array.isArray(menus)) return null;
    var updates = null;
    for (var i = 0; i < menus.length; i++) {
      var menu = menus[i];
      if (!menu || typeof menu.active !== "number" || menu.active < 0) continue;
      var btn = Array.isArray(menu.buttons) ? menu.buttons[menu.active] : null;
      if (btn && btn.method === "animate" && btn.args2 !== undefined) {
        if (!updates) updates = {};
        updates["updatemenus[" + i + "].active"] = -1;
      }
    }
    return updates;
  }

  function extractFrames(gd, arg2) {
    if (arg2 && typeof arg2 === "object" && !Array.isArray(arg2)) {
      if (Array.isArray(arg2.frames)) {
        return arg2.frames.length > 0 ? arg2.frames.slice() : null;
      }
    }
    var el = resolveGraphDiv(gd);
    var existing =
      el && el._transitionData && Array.isArray(el._transitionData._frames)
        ? el._transitionData._frames
        : null;
    return existing && existing.length > 0 ? existing.slice() : null;
  }

  function patchPlotly(P) {
    if (
      !P ||
      typeof P.react !== "function" ||
      typeof P.addFrames !== "function"
    ) {
      return P;
    }
    if (P.react.__derivativesFramesPatched) return P;

    var origReact = P.react;
    var patchedReact = function (gd, arg2) {
      var savedFrames = extractFrames(gd, arg2);
      var result = origReact.apply(this, arguments);
      if (!savedFrames || !result || typeof result.then !== "function") {
        return result;
      }

      return result.then(function (el) {
        var target = el || resolveGraphDiv(gd);
        var cur =
          target &&
          target._transitionData &&
          target._transitionData._frames;
        if (!target || (Array.isArray(cur) && cur.length > 0)) {
          return target;
        }
        return Promise.resolve(P.addFrames(target, savedFrames)).then(
          function () {
            var toggleReset = resetTogglePlayButtons(target);
            if (toggleReset && typeof P.relayout === "function") {
              return Promise.resolve(P.relayout(target, toggleReset)).then(
                function () {
                  return target;
                }
              );
            }
            return target;
          }
        );
      });
    };
    patchedReact.__derivativesFramesPatched = true;
    P.react = patchedReact;
    return P;
  }

  if (window.Plotly) {
    patchPlotly(window.Plotly);
    return;
  }

  var currentPlotly;
  try {
    Object.defineProperty(window, "Plotly", {
      configurable: true,
      enumerable: true,
      get: function () {
        return currentPlotly;
      },
      set: function (val) {
        currentPlotly = patchPlotly(val);
      },
    });
  } catch (_err) {
    // Host environment made window.Plotly non-configurable: fail open.
  }
})();
""".strip()

PLOTLY_FULLSCREEN_PATCH_HTML = (
    "<style>"
    '[data-testid="stElementContainer"]:has(.derivatives-plotly-fs-fix)'
    "{display:none!important;}"
    "</style>"
    '<span class="derivatives-plotly-fs-fix" aria-hidden="true"></span>'
    f"<script>{PLOTLY_FULLSCREEN_PATCH_JS}</script>"
)

_SUPPORTS_UNSAFE_JS: bool | None = None


def _html_supports_unsafe_js() -> bool:
    global _SUPPORTS_UNSAFE_JS
    if _SUPPORTS_UNSAFE_JS is None:
        try:
            params = inspect.signature(st.html).parameters
            _SUPPORTS_UNSAFE_JS = "unsafe_allow_javascript" in params
        except (TypeError, ValueError):
            _SUPPORTS_UNSAFE_JS = False
    return _SUPPORTS_UNSAFE_JS


def inject_plotly_fullscreen_fix() -> None:
    """Inject the idempotent Plotly.react fullscreen animation patch once per run."""
    if not _html_supports_unsafe_js():
        return
    st.html(PLOTLY_FULLSCREEN_PATCH_HTML, unsafe_allow_javascript=True)

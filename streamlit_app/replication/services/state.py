"""
Shared state of the replication app
===================================

The five tabs form a chain ``structure → price → measure → hedge → backtest``.
Each stage stores one immutable result, the fingerprint of its own inputs
(``inputs_hash``) and a *chain digest*: ``fingerprint(inputs_hash, upstream
chain)``, or ``inputs_hash`` alone for the first stage. The chain digest thus
covers the inputs of every stage above, so callers never have to fold the
upstream state into their own ``inputs_hash``.

A stage is *stale* when its upstream stage is missing, stale itself, or carries
a chain digest other than the one recorded at ``put`` time. So a ``put``
upstream with new inputs marks every later stage stale, even if an
intermediate stage is then re-put with unchanged local inputs, while a ``put``
with the same inputs on the same chain (a plain Streamlit rerun) changes
nothing. A stale result is kept: the tab shows the
« à recalculer » banner instead of silently presenting a wrong number.

A stage is *invalid* when its current inputs fail validation (for example a
term sheet whose KI barrier exceeds the coupon barrier). ``mark_invalid``
records the reasons and keeps the last valid value, ``put`` clears the marker.
An invalid stage reports ``"invalid"`` and every later stage holding a result
reports ``"stale"``: those results belong to the last valid inputs, not to the
ones on screen.

``ReplicationState`` is Streamlit-free. ``get_state()`` binds it to
``st.session_state["replication"]``.

Author: Thomas Vaudescal
Created: 2026
"""

from __future__ import annotations

import dataclasses
import enum
import hashlib
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np

from backend.utils.logging import get_logger

logger = get_logger(__name__)

STAGES: tuple[str, ...] = ("structure", "price", "measure", "hedge", "backtest")
SESSION_KEY = "replication"

StageStatus = Literal["empty", "ready", "stale", "invalid"]

__all__ = [
    "SESSION_KEY",
    "STAGES",
    "ReplicationState",
    "StageStatus",
    "fingerprint",
    "get_state",
]


@dataclass(frozen=True)
class _Entry:
    value: Any
    inputs_hash: str
    chain: str
    upstream_chain: str | None


def _index(stage: str) -> int:
    try:
        return STAGES.index(stage)
    except ValueError:
        raise KeyError(f"unknown stage {stage!r}, expected one of {STAGES}") from None


class ReplicationState:
    """Results of the five stages, with upstream-driven staleness."""

    def __init__(self) -> None:
        self._entries: dict[str, _Entry] = {}
        self._invalid: dict[str, tuple[str, ...]] = {}

    def get(self, stage: str) -> Any | None:
        """Stored result of ``stage`` (possibly stale), or ``None``."""
        _index(stage)
        entry = self._entries.get(stage)
        return None if entry is None else entry.value

    def inputs_hash(self, stage: str) -> str | None:
        """Fingerprint of the inputs behind the stored result, or ``None``."""
        _index(stage)
        entry = self._entries.get(stage)
        return None if entry is None else entry.inputs_hash

    def put(self, stage: str, value: Any, inputs_hash: str) -> None:
        """Store ``value`` for ``stage``, computed from inputs ``inputs_hash``.

        Contract: ``inputs_hash`` fingerprints the stage's *own* inputs that a
        later stage consumes, and only those (for example the hedge mode and
        universe for ``hedge``). Display controls, such as the number of paths
        or the variance-reduction toggles of ``price``, stay out: otherwise
        every later stage would go stale on a display change. The
        upstream results are chained in here: the entry records the upstream
        chain digest and its own ``fingerprint(inputs_hash, upstream_chain)``.
        Call ``put`` only with a value computed from the current upstream
        value (``get`` of the previous stage).

        Every later stage becomes stale when the new chain digest differs from
        the stored one. Re-putting the same inputs on the same chain leaves
        them untouched.
        """
        i = _index(stage)
        if i == 0:
            upstream_chain, chain = None, inputs_hash
        else:
            upstream = self._entries.get(STAGES[i - 1])
            upstream_chain = None if upstream is None else upstream.chain
            chain = fingerprint(inputs_hash, upstream_chain)
        self._invalid.pop(stage, None)
        self._entries[stage] = _Entry(
            value=value,
            inputs_hash=inputs_hash,
            chain=chain,
            upstream_chain=upstream_chain,
        )

    def mark_invalid(self, stage: str, reasons: list[str]) -> None:
        """Flag the current inputs of ``stage`` as invalid, with French ``reasons``.

        The stored value (the last valid one) is kept. Every later stage turns
        stale until a ``put`` on ``stage`` clears the marker.
        """
        _index(stage)
        self._invalid[stage] = tuple(reasons)

    def invalid_reasons(self, stage: str) -> tuple[str, ...]:
        """Reasons given to ``mark_invalid``, empty when ``stage`` is valid."""
        _index(stage)
        return self._invalid.get(stage, ())

    def first_invalid_upstream(self, stage: str) -> str | None:
        """Closest stage above ``stage`` that is marked invalid, or ``None``."""
        for upstream in reversed(STAGES[: _index(stage)]):
            if upstream in self._invalid:
                return upstream
        return None

    def is_stale(self, stage: str) -> bool:
        """True when ``stage`` holds a result that its upstream no longer backs.

        That includes an upstream stage marked invalid (see ``stale_reason``).
        """
        return self.stale_reason(stage) is not None

    def stale_reason(self, stage: str) -> Literal["chain", "invalid"] | None:
        """Why ``stage`` is stale, or ``None`` when it is not.

        ``"chain"``: an upstream stage changed since this result was computed.
        ``"invalid"``: the chain still matches the last valid inputs, but an
        upstream stage is marked invalid, so the inputs on screen differ.
        ``"chain"`` wins when both hold.
        """
        if self.get(stage) is None:
            return None
        if self._chain_stale(stage):
            return "chain"
        return "invalid" if self.first_invalid_upstream(stage) else None

    def _chain_stale(self, stage: str) -> bool:
        i = _index(stage)
        entry = self._entries.get(stage)
        if entry is None or i == 0:
            return False
        upstream = self._entries.get(STAGES[i - 1])
        if upstream is None or upstream.chain != entry.upstream_chain:
            return True
        return self._chain_stale(STAGES[i - 1])

    def chain_ready(self, stage: str) -> bool:
        """True when ``stage`` holds a valid result aligned with its upstream chain.

        Unlike ``status(stage) == 'ready'``, this stays True when an earlier
        stage (e.g. ``structure``) is currently marked invalid while ``stage``
        already reflects the last valid upstream entry, preventing stale-banner
        deadlocks across downstream tabs.
        """
        _index(stage)
        return (
            self.get(stage) is not None
            and stage not in self._invalid
            and not self._chain_stale(stage)
        )

    def status(self, stage: str) -> StageStatus:
        """``"invalid"``, ``"empty"``, ``"stale"`` or ``"ready"``."""
        if stage in self._invalid:
            return "invalid"
        if self.get(stage) is None:
            return "empty"
        return "stale" if self.is_stale(stage) else "ready"


# --- fingerprint --------------------------------------------------------------


def _feed(h: Any, obj: Any) -> None:  # noqa: C901  (one branch per type family)
    """Feed a canonical, type-tagged serialisation of ``obj`` into ``h``."""
    if obj is None or isinstance(obj, (bool, int, str, bytes)):
        h.update(f"{type(obj).__name__}:{obj!r};".encode())
    elif isinstance(obj, float):
        val = 0.0 if obj == 0.0 else obj
        h.update(f"float:{val!r};".encode())
    elif isinstance(obj, (np.generic, np.ndarray)):
        arr = np.ascontiguousarray(obj)
        if arr.dtype.hasobject:
            raise TypeError("cannot fingerprint an object-dtype array")
        h.update(f"ndarray:{arr.dtype.str}:{arr.shape}:".encode())
        h.update(hashlib.sha256(arr.tobytes()).digest())
    elif isinstance(obj, enum.Enum):
        h.update(f"enum:{type(obj).__qualname__}.{obj.name};".encode())
    elif dataclasses.is_dataclass(obj) and not isinstance(obj, type):
        h.update(f"dc:{type(obj).__module__}.{type(obj).__qualname__}(".encode())
        for field in dataclasses.fields(obj):
            h.update(f"{field.name}=".encode())
            _feed(h, getattr(obj, field.name))
        h.update(b")")
    elif isinstance(obj, (tuple, list)):
        h.update(f"{type(obj).__name__}[{len(obj)}](".encode())
        for item in obj:
            _feed(h, item)
        h.update(b")")
    elif isinstance(obj, dict):
        h.update(f"dict[{len(obj)}](".encode())
        for key in sorted(obj, key=repr):
            _feed(h, key)
            _feed(h, obj[key])
        h.update(b")")
    elif isinstance(obj, (set, frozenset)):
        h.update(f"{type(obj).__name__}[{len(obj)}](".encode())
        for item in sorted(obj, key=repr):
            _feed(h, item)
        h.update(b")")
    else:
        # A default repr embeds a memory address: refuse rather than hash noise.
        raise TypeError(f"cannot fingerprint {type(obj).__qualname__}")


def fingerprint(*objs: Any) -> str:
    """SHA-256 hex digest of a stable serialisation of ``objs``.

    Dataclasses are walked field by field, NumPy arrays are hashed through
    their dtype, shape and raw bytes (``repr`` would truncate large arrays),
    floats through their exact ``repr``. Objects of any other type raise
    ``TypeError``.
    """
    h = hashlib.sha256()
    _feed(h, tuple(objs))
    return h.hexdigest()


# --- Streamlit binding --------------------------------------------------------


def get_state() -> ReplicationState:
    """The session's ``ReplicationState``, created on first access."""
    import streamlit as st

    state = st.session_state.get(SESSION_KEY)
    if not isinstance(state, ReplicationState):
        state = ReplicationState()
        st.session_state[SESSION_KEY] = state
    return state

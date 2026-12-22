"""
Colour tokens and entity map of the replication app
===================================================

The only module of ``charts/`` and ``tabs/`` that holds hex literals (a test
guards it). Values follow ``dataviz-spec.md`` and its Ruling R24:

- one hue never means two entities on one screen (``ENTITY_GROUPS`` lists what
  can share a screen, a test checks the hexes are distinct inside each group),
- the blue diverging pole is reserved for signed scales, so no entity is blue,
- colour follows the entity, never its rank. ``color_for`` raises on an
  unregistered name, so no hue is ever generated or cycled.

Author: Thomas Vaudescal
Created: 2026
"""

from __future__ import annotations

import dataclasses

__all__ = [
    "BASELINE",
    "CATEGORICAL",
    "DIVERGING_COOL",
    "DIVERGING_MID",
    "DIVERGING_WARM",
    "ENTITY_ALIASES",
    "ENTITY_COLORS",
    "ENTITY_DASH",
    "ENTITY_GROUPS",
    "ENTITY_MARKER",
    "FONT_FAMILY",
    "GRID",
    "INK",
    "INK_MUTED",
    "INK_SECONDARY",
    "MODEL_HUES",
    "MONO_FAMILY",
    "SEQUENTIAL",
    "SEQUENTIAL_PLUM",
    "STATUS",
    "SURFACE",
    "TOTAL_FILL",
    "WHITE",
    "StatusBadge",
    "color_for",
    "dash_for",
    "diverging_colorscale",
    "fill_color",
    "marker_for",
    "sequential_colorscale",
    "status_badge",
]

# --- chrome ------------------------------------------------------------------------

# Slate chrome of options_greeks (``config/chart_theme.py``), role for role:
# paper and plot background, title ink, axis-title ink, tick ink, grid, axis
# line. The three inks are neutral (OKLCH chroma under 0.05) and pass AA on
# white (14.6, 7.6 and 4.8 to 1), so the entities drawn in them stay legible.
SURFACE = "#ffffff"
INK = "#1e293b"
INK_SECONDARY = "#475569"
INK_MUTED = "#64748b"
GRID = "#e2e8f0"
BASELINE = "#cbd5e1"
WHITE = "#ffffff"
FONT_FAMILY = "Inter, -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif"
# Tick labels in monospace, as the axes of options_greeks.
MONO_FAMILY = "JetBrains Mono, monospace"

# --- categorical slots (validated order, light mode on white) ----------------------

TEAL, ORANGE, BLUE, MAGENTA, VIOLET = CATEGORICAL = (
    "#0d9488",
    "#eb6834",
    "#2a78d6",
    "#e87ba4",  # contrast 2.62: visible labels or table view required
    "#6250d6",
)
# The four other models of the app, Tailwind 700 tones that sit on the slate
# chrome: purple (Merton), fuchsia (Bates), ochre (Heston-Nandi), cyan
# (NGARCH-Q). With teal and orange the six model hues stay 22° apart or more in
# OKLCH, none is blue, and each passes 4.5 to 1 on white (6.98, 6.32, 4.92 and
# 5.36), so the Pricer can draw all six on one screen.
PURPLE, FUCHSIA, OCHRE, CYAN = MODEL_HUES = (
    "#7e22ce",
    "#a21caf",
    "#a16207",
    "#0e7490",
)

# --- entity map (Ruling R24) ----------------------------------------------------------

ENTITY_COLORS: dict[str, str] = {
    # models, any tab
    "GBM": TEAL,
    "Heston": ORANGE,
    "Merton": PURPLE,
    "Bates": FUCHSIA,
    "Heston-Nandi": OCHRE,
    "NGARCH-Q": CYAN,
    # books (Couvrir, Backtester): highlight the hedged book, gray the rest
    "couvert": VIOLET,
    "non couvert": INK_MUTED,
    # before / after (Couvrir buckets)
    "avant": INK_MUTED,
    "après": VIOLET,
    # methods (Mesurer). Blue is forbidden there: its heatmap is diverging.
    "AAD": VIOLET,
    "différences finies": INK_SECONDARY,
    "Vibrato": MAGENTA,
    "naïf": INK_MUTED,
    # spot Greeks profile (Mesurer)
    "Delta": TEAL,
    "Gamma": ORANGE,
    "Vega": VIOLET,
    # scenarios of one note (payoff branches): neutral inks
    "Sans touche": INK,
    "Touchée": INK_SECONDARY,
    "Remboursement à maturité": INK,
    # Pricer time split: cost components, not series identities (neutral inks).
    "moteur": INK_SECONDARY,
    "tirage Python": INK_MUTED,
    # Couvrir, DEK case study: two error measures of one strip (neutral inks).
    "erreur sur la barrière": INK,
    "erreur de prix": INK_SECONDARY,
    # Couvrir, rebalancing study (Ruling R29): violet is not extended, so the
    # three cost levels are neutral inks told apart by dash and marker, with
    # direct labels. Muted ink stays reserved for « avant » on this screen.
    "sans coût": INK,
    "coût 0,1\u202f%": INK_SECONDARY,
    "coût 0,5\u202f%": INK_SECONDARY,
    # Couvrir, spot profile (Note vendue vs Couverture construite)
    "Note vendue": INK,
    "Couverture construite": VIOLET,
    # Couvrir, book map (Buy vs Sell)
    "Achat": TEAL,
    "Vente": ORANGE,
    # Couvrir, stepwise portfolio build-up & frontier trajectory
    "Book cumulé": INK,
    "Position ajoutée": TEAL,
    "Trajectoire du book": TEAL,
    "Book actuel": ORANGE,
    # Backtester, instantaneous stress legs
    "−Δ note": ORANGE,
    "+Δ couverture": VIOLET,
    "Net desk": INK,
    # Mesurer, 3D Greeks scenario comparison (distinct hues, never blue)
    "scénario:ki_intact": TEAL,
    "scénario:ki_hit": ORANGE,
    "scénario:memory_loaded": VIOLET,
    "scénario:ki_hit_memory": OCHRE,
}
# Display names that are the same entity as a registered one.
ENTITY_ALIASES: dict[str, str] = {
    "AAD lissé": "AAD",
    "scénario:active": "scénario:ki_intact",
    "scénario:european": "scénario:ki_intact",
    "scénario:uncapped": "scénario:ki_hit",
}
# Line dash that carries meaning (a second identity channel). Default solid.
ENTITY_DASH: dict[str, str] = {
    "Touchée": "dash",
    "naïf": "dot",
    "erreur de prix": "dash",
    "coût 0,1\u202f%": "dash",
    "coût 0,5\u202f%": "dot",
    "Note vendue": "dash",
    "Book cumulé": "dash",
    "scénario:ki_hit": "dash",
    "scénario:ki_hit_memory": "dash",
}
# Marker symbol that carries meaning (a third identity channel). Default circle.
ENTITY_MARKER: dict[str, str] = {
    "erreur sur la barrière": "square",
    "coût 0,1\u202f%": "square",
    "coût 0,5\u202f%": "diamond",
    "Book actuel": "diamond",
    "scénario:ki_hit": "square",
    "scénario:memory_loaded": "diamond",
    "scénario:ki_hit_memory": "triangle-up",
}
# Entities that can appear together on one screen. Two chromatic entities of a
# group never share a hue family (OKLCH hue 15° apart or more), and two neutral
# ones never share colour, dash and marker all at once (Ruling R29).
_MODELS = ("GBM", "Heston", "Merton", "Bates", "Heston-Nandi", "NGARCH-Q")
ENTITY_GROUPS: dict[str, tuple[str, ...]] = {
    "structurer, note à barrière": (*_MODELS, "Sans touche", "Touchée"),
    "structurer, capital protégé": (*_MODELS, "Remboursement à maturité"),
    "pricer": (*_MODELS, "moteur", "tirage Python"),
    # Mesurer draws one series per model only under GBM (its forward-vol bars):
    # the four other hues never meet its plum vol-surface ramp (Ruling R37).
    "mesurer": ("GBM", "Heston", "AAD", "différences finies", "Vibrato", "naïf"),
    "mesurer, profil spot": ("Delta", "Gamma", "Vega"),
    "mesurer, scénarios 3D": (
        "scénario:ki_intact",
        "scénario:ki_hit",
        "scénario:memory_loaded",
        "scénario:ki_hit_memory",
    ),
    "mesurer, choc de barrière": ("avant", "après"),
    "couvrir": (
        *_MODELS,
        "avant",
        "après",
        "erreur sur la barrière",
        "erreur de prix",
        "sans coût",
        "coût 0,1\u202f%",
        "coût 0,5\u202f%",
    ),
    "couvrir, pas à pas": ("avant", "après", "Book cumulé", "Position ajoutée"),
    "couvrir, frontière": ("après", "Trajectoire du book", "Book actuel"),
    "couvrir, profil spot": ("Note vendue", "Couverture construite"),
    "couvrir, carte du book": ("Achat", "Vente"),
    "couvrir et backtester, books": (*_MODELS, "couvert", "non couvert"),
    "backtester, stress": ("−Δ note", "+Δ couverture", "Net desk"),
}

# --- diverging, sequential, status --------------------------------------------------

DIVERGING_COOL = BLUE
DIVERGING_MID = "#f1f5f9"  # slate 100, the neutral of the chrome
DIVERGING_WARM = "#e34948"
# Blue ramp, steps 100 to 700 by 50 (palette.md). Unsigned magnitude only.
SEQUENTIAL: tuple[str, ...] = (
    "#cde2fb",
    "#b7d3f6",
    "#9ec5f4",
    "#86b6ef",
    "#6da7ec",
    "#5598e7",
    "#3987e5",
    "#2a78d6",
    "#256abf",
    "#1c5cab",
    "#184f95",
    "#104281",
    "#0d366b",
)
# Ruling R37: a second one-hue ramp, plum (OKLCH hue 320), for the Mesurer
# implied-vol surface. Mesurer already uses blue (the negative pole of its vega
# heatmap), teal, orange, violet, magenta, red and the status hues, and plum is
# 37° or more from each of them. Same OKLCH lightness steps as SEQUENTIAL
# (0,904 to 0,339, monotonic), chroma reduced to the sRGB gamut where needed.
SEQUENTIAL_PLUM: tuple[str, ...] = (
    "#ecd7f1",
    "#e2c5e8",
    "#d9b2e2",
    "#ce9ed9",
    "#c48bd2",
    "#ba78c9",
    "#b062c2",
    "#a253b3",
    "#9049a0",
    "#7f3d8e",
    "#6e347b",
    "#5e2a6a",
    "#4e2258",
)
STATUS: dict[str, str] = {
    "good": "#0ca30c",
    "warning": "#fab219",
    "serious": "#ec835a",
    "critical": "#d03b3b",
}
_STATUS_TEXT: dict[str, tuple[str, str]] = {
    "good": ("✓", "Conforme"),
    "warning": ("⚠", "À surveiller"),
    "serious": ("✗", "Écart notable"),
    "critical": ("✗", "Rejeté"),
}


def _resolve(entity: str) -> str:
    name = ENTITY_ALIASES.get(entity, entity)
    if name not in ENTITY_COLORS:
        raise KeyError(
            f"No colour for entity {entity!r}. Register it in ENTITY_COLORS."
        )
    return name


def color_for(entity: str) -> str:
    """Fixed colour of a named entity (model, book, method, branch).

    Raises
    ------
    KeyError
        For a name outside ``ENTITY_COLORS`` and ``ENTITY_ALIASES``.
    """
    return ENTITY_COLORS[_resolve(entity)]


def dash_for(entity: str) -> str:
    """Line dash of an entity: ``"solid"`` unless the dash carries meaning."""
    return ENTITY_DASH.get(_resolve(entity), "solid")


def marker_for(entity: str) -> str:
    """Marker symbol of an entity: ``"circle"`` unless the symbol carries meaning."""
    return ENTITY_MARKER.get(_resolve(entity), "circle")


def fill_color(entity: str, alpha: float = 0.10) -> str:
    """``rgba`` fill of an entity, or of a token given as ``#rrggbb``.

    The default 10 % is the area-fill wash of the spec.
    """
    if not 0.0 <= alpha <= 1.0:
        raise ValueError(f"alpha must lie in [0, 1], got {alpha}.")
    hex_ = entity if entity.startswith("#") else color_for(entity)
    r, g, b = (int(hex_[i : i + 2], 16) for i in (1, 3, 5))
    return f"rgba({r}, {g}, {b}, {alpha:g})"


# Waterfall totals and closing brick: neutral secondary ink at reduced opacity.
TOTAL_FILL = fill_color(INK_SECONDARY, 0.55)


@dataclasses.dataclass(frozen=True)
class StatusBadge:
    """Status shown as icon + label + colour, never colour alone."""

    level: str
    icon: str
    label: str
    color: str

    @property
    def text(self) -> str:
        """Icon and label, e.g. ``"✓ Conforme"``."""
        return f"{self.icon} {self.label}"


def status_badge(level: str, label: str | None = None) -> StatusBadge:
    """Badge of a status level: good, warning, serious or critical.

    ``label`` replaces the default French label (the icon and colour stay).
    """
    if level not in STATUS:
        raise KeyError(f"Unknown status {level!r}. Use one of {sorted(STATUS)}.")
    icon, default = _STATUS_TEXT[level]
    return StatusBadge(level, icon, label or default, STATUS[level])


def diverging_colorscale() -> list[list[float | str]]:
    """Cool negative pole, neutral gray midpoint, warm positive pole."""
    return [[0.0, DIVERGING_COOL], [0.5, DIVERGING_MID], [1.0, DIVERGING_WARM]]


def sequential_colorscale(
    ramp: tuple[str, ...] = SEQUENTIAL,
) -> list[list[float | str]]:
    """One-hue ramp, light to dark, for unsigned magnitude only (blue by default).

    ``ramp`` is ``SEQUENTIAL`` or ``SEQUENTIAL_PLUM`` (Ruling R37).
    """
    n = len(ramp) - 1
    return [[i / n, hex_] for i, hex_ in enumerate(ramp)]

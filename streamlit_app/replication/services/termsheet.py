"""
Term sheet of a replicated note
===============================

``TermSheet`` is the single user-facing description of the note the app replicates.
It is a frozen, hashable value object (numbers, strings and booleans only) so that
later stages can fingerprint it and mark their results stale when it changes.

``validate`` returns French messages and never raises, ``build_note`` turns a valid
sheet into the matching ``StructuredProduct``. Fields that do not concern a note
kind keep neutral defaults and are never validated for that kind.

Observation schedule
--------------------
``ObservationSchedule.from_frequency`` produces no date when the maturity is shorter
than one observation period (for example 0.25 year with annual observations) and
the product raises. ``build_note`` therefore steps the frequency down to the
coarsest one whose period fits in the maturity (see ``effective_frequency``).

``validate`` keeps the schedule honest, with the product's own schedule as the
reference. The last observation date must fall on the maturity, otherwise the note
silently drops its last stub (1.5 year annual would stop at 1.0, 0.75 year annual
at 0.5). So the maturity must be a whole number of observation periods. A maturity
shorter than one period is accepted only when the stepped-down schedule is a single
date on the maturity: 0.25 year annual, 0.5 year annual and 0.25 year semi-annual
observe once at maturity, one sixth of a year quarterly would observe twice.
Rejections come as French messages that name the frequency and suggest a maturity.

Author: Thomas Vaudescal
Created: 2026
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import get_args

import numpy as np

from backend.accel.note_spec import NoteKind
from backend.core.structured_product import (
    EvaluationContext,
    ObservationSchedule,
    StructuredProduct,
)
from backend.instruments.structured.components import ConditionalCoupon, FixedCoupon
from backend.instruments.structured.products import (
    CapitalProtectedNote,
    PhoenixAutocallable,
    ReverseConvertible,
)
from backend.utils.constants.replication import (
    DECREMENT_MODE_IDS,
    TERMSHEET_MAX_MATURITY,
    TERMSHEET_MAX_PROTECTION,
    TERMSHEET_OBS_TOLERANCE,
)
from backend.utils.constants.time import OBSERVATION_PERIODS
from backend.utils.logging import get_logger

logger = get_logger(__name__)

NOTE_KINDS: tuple[str, ...] = get_args(NoteKind)
BARRIER_MONITORINGS: tuple[str, ...] = ("continuous", "discrete", "maturity")
DECREMENT_MODES: tuple[str, ...] = tuple(DECREMENT_MODE_IDS)

# Observation frequencies, coarsest period first.
_FREQUENCIES_COARSE_FIRST: tuple[str, ...] = tuple(
    sorted(OBSERVATION_PERIODS, key=OBSERVATION_PERIODS.__getitem__, reverse=True)
)
_MIN_MATURITY: float = min(OBSERVATION_PERIODS.values())


def effective_frequency(maturity: float, frequency: str) -> str:
    """Coarsest observation frequency, not coarser than requested, that fits in ``maturity``.

    Returns ``frequency`` itself whenever one period fits in the maturity. A shorter
    maturity steps down to the coarsest frequency that still yields a date, so that
    the note has an observation instead of an empty schedule.

    Raises
    ------
    ValueError
        If ``frequency`` is unknown or ``maturity`` is shorter than the finest period.
    """
    if frequency not in OBSERVATION_PERIODS:
        raise ValueError(
            f"Unknown observation frequency '{frequency}', "
            f"expected one of {list(OBSERVATION_PERIODS)}"
        )
    start = _FREQUENCIES_COARSE_FIRST.index(frequency)
    for name in _FREQUENCIES_COARSE_FIRST[start:]:
        if OBSERVATION_PERIODS[name] <= maturity + TERMSHEET_OBS_TOLERANCE:
            return name
    raise ValueError(
        f"Maturity {maturity} is shorter than the finest observation period "
        f"({_MIN_MATURITY:.4f} year)"
    )


def _pct(level: float) -> str:
    """Format a level relative to spot, French style: ``0.7`` becomes ``70 %``."""
    return f"{level * 100:g} %".replace(".", ",")


def _years(duration: float) -> str:
    """French duration in years, for example ``1 an``, ``1,5 an`` or ``2 ans``."""
    text = f"{duration:.4f}".rstrip("0").rstrip(".").replace(".", ",")
    return f"{text} {'an' if duration < 2 else 'ans'}"


def _schedule_problem(maturity: float, frequency: str) -> str | None:
    """French message when the observation dates do not end on the maturity.

    The reference is the schedule the product would build (after the step-down of
    ``effective_frequency``). Its last date must be the maturity, and a maturity
    shorter than the requested period must give exactly one date.
    """
    period = OBSERVATION_PERIODS[frequency]
    stepped = effective_frequency(maturity, frequency)
    times = ObservationSchedule.from_frequency(maturity, stepped).times
    on_maturity = abs(times[-1] - maturity) <= TERMSHEET_OBS_TOLERANCE
    shorter_than_period = period > maturity + TERMSHEET_OBS_TOLERANCE
    if on_maturity and (len(times) == 1 or not shorter_than_period):
        return None
    months = f"{round(period * 12)} mois"
    if shorter_than_period:
        return (
            f"La maturité ({_years(maturity)}) est plus courte qu’une période d’observation "
            f"« {frequency} » ({months}) et ne tombe sur aucune date de la fréquence "
            f"« {stepped} ». Choisir une maturité de {_years(period)} ou une fréquence "
            f"d’observation dont une date tombe sur la maturité."
        )
    below = max(1, math.floor(maturity / period + TERMSHEET_OBS_TOLERANCE)) * period
    above = below + period
    suggestion = _years(below)
    if above <= TERMSHEET_MAX_MATURITY + TERMSHEET_OBS_TOLERANCE:
        suggestion += f" ou {_years(above)}"
    return (
        f"La maturité ({_years(maturity)}) doit être un multiple de la période d’observation "
        f"« {frequency} » ({months}), sinon la dernière période n’est pas observée. "
        f"Maturités valides les plus proches : {suggestion}."
    )


@dataclass(frozen=True, kw_only=True)
class TermSheet:
    """Economic terms of a Phoenix, Reverse Convertible or Capital Protected Note.

    Levels (``autocall_trigger``, ``coupon_barrier``, ``ki_barrier``, ``cap``) are
    fractions of the initial spot, ``coupon_rate`` is annual. ``ki_barrier`` is the
    knock-in put barrier of the Phoenix and the barrier of the Reverse Convertible.
    Fields a kind does not use keep their neutral default.
    """

    kind: NoteKind
    notional: float = 100.0
    maturity: float
    observation_frequency: str
    coupon_rate: float = 0.0
    autocall_trigger: float = 1.0
    coupon_barrier: float = 0.0
    ki_barrier: float = 0.0
    memory_coupon: bool = False
    participation_rate: float = 0.0
    cap: float | None = None
    protection_level: float = 1.0
    barrier_monitoring: str = "continuous"
    first_call_time: float = 0.0
    decrement_mode: str = "none"
    decrement_rate: float = 0.0

    def validate(self) -> list[str]:
        """French error messages, empty when the term sheet is consistent."""
        errors = self._validate_common()
        if self.kind == "phoenix":
            errors += self._validate_phoenix()
        elif self.kind == "reverse_convertible":
            errors += self._validate_reverse_convertible()
        elif self.kind == "capital_protected":
            errors += self._validate_capital_protected()
        return errors

    def build_note(self) -> StructuredProduct:
        """Build the product class matching ``kind``.

        Raises
        ------
        ValueError
            If the term sheet is invalid (the message lists every problem).
        """
        errors = self.validate()
        if errors:
            raise ValueError("Term sheet invalide. " + " ".join(errors))
        frequency = effective_frequency(self.maturity, self.observation_frequency)
        if frequency != self.observation_frequency:
            logger.debug(
                "maturity %.4f is shorter than one '%s' period, observing '%s'",
                self.maturity,
                self.observation_frequency,
                frequency,
            )
        if self.kind == "phoenix":
            return PhoenixAutocallable(
                notional_=self.notional,
                maturity_=self.maturity,
                coupon_rate=self.coupon_rate,
                autocall_trigger=self.autocall_trigger,
                coupon_barrier=self.coupon_barrier,
                ki_barrier=self.ki_barrier,
                memory_coupon=self.memory_coupon,
                barrier_monitoring=self.barrier_monitoring,
                observation_frequency=frequency,
                first_call_time=self.first_call_time,
                decrement_mode=self.decrement_mode,
                decrement_rate=self.decrement_rate,
            )
        if self.kind == "reverse_convertible":
            return ReverseConvertible(
                notional_=self.notional,
                maturity_=self.maturity,
                coupon_rate=self.coupon_rate,
                barrier=self.ki_barrier,
                barrier_monitoring=self.barrier_monitoring,
                observation_frequency=frequency,
                decrement_mode=self.decrement_mode,
                decrement_rate=self.decrement_rate,
            )
        return CapitalProtectedNote(
            notional_=self.notional,
            maturity_=self.maturity,
            participation_rate=self.participation_rate,
            cap=self.cap,
            observation_frequency=frequency,
            protection_level=self.protection_level,
            decrement_mode=self.decrement_mode,
            decrement_rate=self.decrement_rate,
        )

    # --- validation, by concern ---------------------------------------------

    def _validate_common(self) -> list[str]:
        errors: list[str] = []
        if self.kind not in NOTE_KINDS:
            errors.append(f"Le type de note « {self.kind} » est inconnu.")
        if not (math.isfinite(self.notional) and self.notional > 0):
            errors.append("Le nominal doit être strictement positif.")
        if self.decrement_mode not in DECREMENT_MODES:
            errors.append(
                f"Le mode de décrément « {self.decrement_mode} » est inconnu "
                f"(valeurs admises : {', '.join(DECREMENT_MODES)})."
            )
        if not (math.isfinite(self.decrement_rate) and 0.0 <= self.decrement_rate <= 0.25):
            errors.append(
                "Le taux de décrément annuel doit être compris entre 0 % et 25 %."
            )
        errors += self._validate_schedule()
        return errors

    def _validate_schedule(self) -> list[str]:
        """Maturity, observation frequency and their compatibility."""
        errors: list[str] = []
        maturity_in_range = (
            math.isfinite(self.maturity) and 0 < self.maturity <= TERMSHEET_MAX_MATURITY
        )
        long_enough = (
            maturity_in_range
            and self.maturity + TERMSHEET_OBS_TOLERANCE >= _MIN_MATURITY
        )
        if not maturity_in_range:
            errors.append(
                f"La maturité doit être comprise entre 0 (exclu) et "
                f"{TERMSHEET_MAX_MATURITY:g} ans."
            )
        elif not long_enough:
            errors.append(
                "La maturité doit durer au moins un mois pour comporter une date d’observation."
            )
        frequency_known = self.observation_frequency in OBSERVATION_PERIODS
        if not frequency_known:
            errors.append(
                f"La fréquence d’observation « {self.observation_frequency} » est inconnue "
                f"(valeurs admises : {', '.join(OBSERVATION_PERIODS)})."
            )
        if long_enough and frequency_known:
            problem = _schedule_problem(self.maturity, self.observation_frequency)
            if problem is not None:
                errors.append(problem)
        return errors

    def _validate_knock_in(self) -> list[str]:
        errors: list[str] = []
        if not (math.isfinite(self.ki_barrier) and 0 < self.ki_barrier <= 1):
            errors.append(
                "La barrière KI doit être comprise entre 0 % (exclu) et 100 %."
            )
        if self.barrier_monitoring not in BARRIER_MONITORINGS:
            errors.append(
                f"Le suivi de la barrière « {self.barrier_monitoring} » est inconnu "
                f"(valeurs admises : {', '.join(BARRIER_MONITORINGS)})."
            )
        return errors

    def _validate_coupon_rate(self) -> list[str]:
        if math.isfinite(self.coupon_rate) and self.coupon_rate >= 0:
            return []
        return ["Le taux de coupon doit être un nombre positif ou nul."]

    def _validate_phoenix(self) -> list[str]:
        errors = self._validate_coupon_rate()
        cb_ok = math.isfinite(self.coupon_barrier) and self.coupon_barrier >= 0.0
        ac_ok = math.isfinite(self.autocall_trigger) and self.autocall_trigger > 0.0
        if not cb_ok:
            errors.append("La barrière de coupon doit être un nombre positif ou nul.")
        if not ac_ok:
            errors.append("Le seuil de rappel doit être un nombre strictement positif.")
        if cb_ok and ac_ok and not self.coupon_barrier <= self.autocall_trigger:
            errors.append(
                f"La barrière de coupon ({_pct(self.coupon_barrier)}) ne doit pas dépasser "
                f"le seuil de rappel ({_pct(self.autocall_trigger)})."
            )
        errors += self._validate_knock_in()
        if (
            cb_ok
            and math.isfinite(self.ki_barrier)
            and 0 < self.ki_barrier <= 1
            and not self.ki_barrier <= self.coupon_barrier
        ):
            errors.append(
                f"La barrière KI ({_pct(self.ki_barrier)}) ne doit pas dépasser "
                f"la barrière de coupon ({_pct(self.coupon_barrier)})."
            )
        if not (math.isfinite(self.first_call_time) and self.first_call_time >= 0.0):
            errors.append(
                "La première date de rappel doit être un nombre positif ou nul."
            )
        elif (
            self.maturity > 0.0
            and self.first_call_time > self.maturity + TERMSHEET_OBS_TOLERANCE
        ):
            errors.append(
                "La première date de rappel doit être comprise entre 0 et "
                f"{_years(self.maturity)}."
            )
        return errors

    def _validate_reverse_convertible(self) -> list[str]:
        return self._validate_coupon_rate() + self._validate_knock_in()

    def _validate_capital_protected(self) -> list[str]:
        errors: list[str] = []
        if not (math.isfinite(self.participation_rate) and self.participation_rate >= 0):
            errors.append("Le taux de participation ne peut pas être négatif.")
        if self.cap is not None and not (math.isfinite(self.cap) and self.cap > 1):
            errors.append(
                "Le plafond doit dépasser 100 % du niveau initial, sinon la participation "
                "n’a aucun effet."
            )
        if not (
            math.isfinite(self.protection_level)
            and 0 < self.protection_level <= TERMSHEET_MAX_PROTECTION
        ):
            errors.append(
                f"Le niveau de protection doit être compris entre 0 % (exclu) et "
                f"{_pct(TERMSHEET_MAX_PROTECTION)}."
            )
        return errors


# --- redemption profile -------------------------------------------------------

PROFILE_INTACT = "Barrière KI non touchée"
PROFILE_HIT = "Barrière KI touchée"
PROFILE_PLAIN = "Remboursement à maturité"
# Level of the dip that knocks the barrier in, as a fraction of the barrier.
_KI_DIP = 0.5


def redemption_profile(ts: TermSheet, levels: np.ndarray) -> dict[str, np.ndarray]:
    """Capital repaid at maturity, in % of the notional, against ``S_T / S_0``.

    The note's own components (coupon legs excluded) are evaluated on
    constructed paths with no discounting, so the product classes define the
    profile. The note is assumed alive at maturity (no earlier autocall).

    For a path-dependent knock-in note (continuous or discrete monitoring) two
    branches come back: ``PROFILE_INTACT`` (the path stays above the barrier,
    ``NaN`` where finishing below it makes that impossible) and ``PROFILE_HIT``
    (the path dips to half the barrier on an observation date halfway, so both
    monitorings see it). A European maturity barrier (``barrier_monitoring ==
    "maturity"``) or a capital protected note depends only on ``S_T``, so it
    returns the single branch ``PROFILE_PLAIN``.
    """
    note = ts.build_note()
    capital = [
        c
        for c in note.components
        if not isinstance(c, (FixedCoupon, ConditionalCoupon))
    ]
    levels = np.asarray(levels, dtype=np.float64)
    ones = np.ones_like(levels)
    T = ts.maturity

    def run(paths: np.ndarray, times: np.ndarray) -> np.ndarray:
        obs = np.arange(1, paths.shape[1])
        ctx = EvaluationContext.create(
            paths, times, obs, np.ones(obs.size), np.diff(times), 1.0, 1.0
        )
        pv = sum((c.evaluate_in_context(ctx) for c in capital), np.zeros_like(levels))
        return 100.0 * pv / ts.notional

    direct = run(np.column_stack([ones, levels]), np.array([0.0, T]))
    if ts.kind == "capital_protected" or ts.barrier_monitoring == "maturity":
        return {PROFILE_PLAIN: direct}
    dip = np.full_like(levels, _KI_DIP * ts.ki_barrier)
    hit = run(np.column_stack([ones, dip, levels]), np.array([0.0, T / 2, T]))
    intact = np.where(levels > ts.ki_barrier, direct, np.nan)
    return {PROFILE_INTACT: intact, PROFILE_HIT: hit}


PRESETS: dict[str, TermSheet] = {
    # Coupon set for an issuer margin of 2 to 3 % at the default funding spread
    # (ISSUER_FUNDING_SPREAD_DEFAULT): about 2.3 % under GBM, 2.9 % under Heston
    # on the Structurer preview. At 8 % the note was worth more than its price.
    "Phénix 3 ans": TermSheet(
        kind="phoenix",
        maturity=3.0,
        observation_frequency="quarterly",
        coupon_rate=0.0475,
        autocall_trigger=1.0,
        coupon_barrier=0.70,
        ki_barrier=0.60,
        memory_coupon=True,
    ),
    "Reverse Convertible 1 an, barrière 70 %": TermSheet(
        kind="reverse_convertible",
        maturity=1.0,
        observation_frequency="quarterly",
        coupon_rate=0.10,
        ki_barrier=0.70,
    ),
    "Capital Protégé 5 ans, participation 80 %": TermSheet(
        kind="capital_protected",
        maturity=5.0,
        observation_frequency="annual",
        participation_rate=0.80,
        cap=1.50,
        protection_level=1.0,
    ),
}


# --- real notes ---------------------------------------------------------------


@dataclass(frozen=True)
class RealNote:
    """Terms of a note sold by National Bank of Canada, replayed on the app's market.

    The economic terms (coupon, thresholds, barrier, maturity, frequency) come
    from the public catalogue NBC Structured Solutions (``nbcstructuredsolutions.ca``),
    checked on 2026-12-12. The underlying is replaced by the synthetic market of
    the app, so the price shown is not the price of the real note. ``gaps``
    names, in French, what the ``TermSheet`` cannot represent.
    """

    term_sheet: TermSheet
    code: str
    underlying: str
    gaps: str


REAL_NOTES: dict[str, RealNote] = {
    "BNC · Phénix à mémoire 5 ans (NBC34410)": RealNote(
        term_sheet=TermSheet(
            kind="phoenix",
            maturity=5.0,
            observation_frequency="semi_annual",
            coupon_rate=0.077,
            autocall_trigger=1.05,
            coupon_barrier=0.80,
            ki_barrier=0.70,
            memory_coupon=True,
            barrier_monitoring="maturity",
            first_call_time=0.5,
            decrement_mode="percent",
            decrement_rate=0.0325,
        ),
        code="NBC34410",
        underlying="Solactive US Big Banks Hedged CAD 3,25 % AR",
        gaps="Aucun écart de structure : barrière européenne, rappel dès 6 mois "
        "et décrément AR 3,25 % modélisés.",
    ),
    "BNC · Phénix 5 ans, coupon mensuel (NBC34831)": RealNote(
        term_sheet=TermSheet(
            kind="phoenix",
            maturity=5.0,
            observation_frequency="monthly",
            coupon_rate=0.0702,
            autocall_trigger=1.10,
            coupon_barrier=0.70,
            ki_barrier=0.70,
            memory_coupon=False,
            barrier_monitoring="maturity",
            first_call_time=0.5,
        ),
        code="NBC34831",
        underlying="S&P 500 couvert en CAD (XSP)",
        gaps="Aucun écart de structure : barrière européenne à l’échéance et "
        "période non rappelable de 6 mois modélisées.",
    ),
    "BNC · Phénix 5 ans, haut coupon 14,70 % (NBC34924)": RealNote(
        term_sheet=TermSheet(
            kind="phoenix",
            maturity=5.0,
            observation_frequency="monthly",
            coupon_rate=0.147,
            autocall_trigger=1.10,
            coupon_barrier=0.70,
            ki_barrier=0.70,
            memory_coupon=False,
            barrier_monitoring="maturity",
            first_call_time=0.5,
            decrement_mode="percent",
            decrement_rate=0.03,
        ),
        code="NBC34924",
        underlying="Solactive Gold Miners Hedged CAD 3 % Décrément",
        gaps="Aucun écart de structure : barrière européenne, non-rappel 6 mois "
        "et décrément 3 % modélisés (volatilité synthétique différente des minières).",
    ),
    "BNC · Coupon fixe 5 ans, barrière 70 % (NBC25544)": RealNote(
        term_sheet=TermSheet(
            kind="reverse_convertible",
            maturity=5.0,
            observation_frequency="semi_annual",
            coupon_rate=0.06,
            ki_barrier=0.70,
            barrier_monitoring="maturity",
        ),
        code="NBC25544",
        underlying="S&P/TSX 60 ETF (XIU)",
        gaps="Aucun écart de structure : coupon fixe semestriel, non "
        "rappelable, et barrière européenne à l’échéance.",
    ),
    "BNC · Coupon fixe 5 ans, mensuel, barrière 60 % (NBC25545)": RealNote(
        term_sheet=TermSheet(
            kind="reverse_convertible",
            maturity=5.0,
            observation_frequency="monthly",
            coupon_rate=0.069,
            ki_barrier=0.60,
            barrier_monitoring="maturity",
            decrement_mode="points",
            decrement_rate=round(40.0 / 669.24, 6),
        ),
        code="NBC25545",
        underlying="Solactive Canada Bank 40 AR Index",
        gaps="Aucun écart de structure : barrière européenne et décrément fixe "
        "de 40 pts/an (5,98 % du niveau initial 669,24) modélisés.",
    ),
    "BNC · Capital protégé 4 ans, plafond 40 % (NBC32373)": RealNote(
        term_sheet=TermSheet(
            kind="capital_protected",
            maturity=4.0,
            observation_frequency="annual",
            participation_rate=0.70,
            cap=1.40,
            protection_level=1.0,
        ),
        code="NBC32373",
        underlying="S&P 500 couvert en CAD (XSP)",
        gaps="Aucun écart de structure : participation de 70 %, plafond à "
        "140 % du niveau initial, soit 28 % de gain au plus.",
    ),
    "BNC · Capital protégé 5 ans, sans plafond (NBC32485)": RealNote(
        term_sheet=TermSheet(
            kind="capital_protected",
            maturity=5.0,
            observation_frequency="annual",
            participation_rate=1.125,
            cap=None,
            protection_level=1.0,
            decrement_mode="percent",
            decrement_rate=0.03,
        ),
        code="NBC32485",
        underlying="Solactive Canada Large Cap (XIU) 3 % AR",
        gaps="Aucun écart de structure : participation de 112,5 % sans plafond, "
        "capital protégé à 100 % et décrément AR 3 % modélisés.",
    ),
}

# Every preset the Structurer offers: the three teaching notes, then the real ones.
ALL_PRESETS: dict[str, TermSheet] = {
    **PRESETS,
    **{name: note.term_sheet for name, note in REAL_NOTES.items()},
}

"""
« Comprendre le produit »: how the active note works
====================================================

``render_product_guide(ts)`` draws a collapsed box at the top of the page, under
the point-of-view explanation. It reads the last valid term sheet of
« Structurer » and explains the note to a reader who has never seen one:

- the note in one sentence, then its levels (trigger, coupon barrier, KI),
- what happens on each observation date and at maturity, worded after the
  sheet's barrier monitoring, memory, non-call period and decrement,
- a table of typical scenarios with the sheet's own numbers (for 100),
- the decomposition into bricks, what funds the coupon, best and worst cases.

The rules follow the engines (``backend/accel/numba_kernels.py``): coupon then
autocall on each date, the coupon is ``coupon_rate * period`` of the notional
(``backend/accel/note_spec.py``), and a knocked-in note redeems
``N * min(S_T / S_0, 1)``. The texts are bilingual through ``t(en, fr)``
(``guide_text``). ``product_guide_markdown`` is pure and tested on its own.

Author: Thomas Vaudescal
Created: 2026
"""

from __future__ import annotations

import math

import streamlit as st

from backend.utils.constants.time import OBSERVATION_PERIODS
from backend.utils.logging import get_logger
from streamlit_app.i18n import t
from streamlit_app.replication.components.format import NNBSP
from streamlit_app.replication.components.guide_text import (
    colon,
    lvl,
    num,
    quote,
    years,
)
from streamlit_app.replication.services.termsheet import TermSheet, effective_frequency

logger = get_logger(__name__)

__all__ = ["product_guide_label", "product_guide_markdown", "render_product_guide"]

_FREQ_FR = {
    "monthly": "mensuelle",
    "quarterly": "trimestrielle",
    "semi_annual": "semestrielle",
    "annual": "annuelle",
}
_FREQ_EN = {
    "monthly": "monthly",
    "quarterly": "quarterly",
    "semi_annual": "semi-annual",
    "annual": "annual",
}
# Scenario levels, as fractions of the initial level.
_RALLY_ABOVE_TRIGGER = 0.05
_CRASH_BELOW_KI = 0.15
_RECOVERY_LEVEL = 1.02


def _schedule(ts: TermSheet) -> tuple[str, float, int]:
    """Effective frequency, period in years and number of observation dates."""
    freq = effective_frequency(ts.maturity, ts.observation_frequency)
    period = OBSERVATION_PERIODS[freq]
    return freq, period, max(1, round(ts.maturity / period))


def _crash_level(ts: TermSheet) -> float:
    return max(ts.ki_barrier - _CRASH_BELOW_KI, 0.05)


def product_guide_label(ts: TermSheet) -> str:
    """Expander title, naming the kind of the active note."""
    if ts.kind == "phoenix":
        name = t(
            "memory Phoenix autocallable"
            if ts.memory_coupon
            else "Phoenix autocallable",
            "Phénix autocallable à mémoire"
            if ts.memory_coupon
            else "Phénix autocallable",
        )
    elif ts.kind == "reverse_convertible":
        name = t("barrier reverse convertible", "reverse convertible à barrière")
    else:
        name = t("capital protected note", "note à capital protégé")
    return t(
        f"📘 Understanding the product: {name}",
        f"📘 Comprendre le produit{NNBSP}: {name}",
    )


# --- shared pieces ------------------------------------------------------------------


def _ki_event(ts: TermSheet) -> str:
    """When the KI barrier counts, in the words of ``barrier_monitoring``."""
    ki = lvl(ts.ki_barrier)
    if ts.barrier_monitoring == "maturity":
        return t(
            f"the index ends below {ki} on the maturity date (European barrier: only "
            "the final level counts, a dip during the life does not)",
            f"l’indice finit sous {ki} le jour de l’échéance (barrière "
            f"européenne{NNBSP}: seul le niveau final compte, une baisse en cours de "
            "vie ne compte pas)",
        )
    if ts.barrier_monitoring == "discrete":
        return t(
            f"the index closes below {ki} on one of the observation dates",
            f"l’indice clôture sous {ki} à l’une des dates d’observation",
        )
    return t(
        f"the index trades below {ki} on any day of the note's life",
        f"l’indice passe sous {ki} un jour quelconque de la vie de la note",
    )


def _redemption_rule(ts: TermSheet) -> str:
    """What an uncalled note pays at maturity (kernel: ``N * min(S_T/S_0, 1)``)."""
    n = num(ts.notional, 0)
    lines = [
        t(
            f"- **Barrier never triggered**: you get back {n}.",
            f"- **Barrière jamais déclenchée**{NNBSP}: vous récupérez {n}.",
        ),
        t(
            f"- **Barrier triggered**, that is when {_ki_event(ts)}: you get back "
            f"{n} × final level / initial level, at most {n}. An index at 45% of its "
            "initial level returns 45.",
            f"- **Barrière déclenchée**, c’est-à-dire si {_ki_event(ts)}{NNBSP}: vous "
            f"récupérez {n} × niveau final / niveau initial, au plus {n}. Un indice à "
            f"45{NNBSP}% de son niveau initial rend 45.",
        ),
    ]
    if ts.barrier_monitoring != "maturity":
        lines.append(
            t(
                "- A triggered barrier is not a loss yet: if the index is back above "
                f"its initial level at maturity, you still get back {n}.",
                f"- Une barrière déclenchée n’est pas encore une perte{NNBSP}: si "
                "l’indice est revenu au-dessus de son niveau initial à l’échéance, "
                f"vous récupérez quand même {n}.",
            )
        )
    return "\n".join(lines)


def _decrement_note(ts: TermSheet) -> str | None:
    """Adjusted-return (AR) index: dividends reinvested, minus a yearly decrement."""
    if ts.decrement_mode == "none" or ts.decrement_rate <= 0.0:
        return None
    rate = lvl(ts.decrement_rate, 2)
    if ts.decrement_mode == "percent":
        what = t(f"{rate} of its level each year", f"{rate} de son niveau chaque année")
    else:
        what = t(
            f"a fixed number of points each year ({rate} of the initial level)",
            f"un nombre fixe de points chaque année ({rate} du niveau initial)",
        )
    if ts.kind == "capital_protected":
        return t(
            "**Decrement index (AR).** The index reinvests its dividends, then removes "
            f"{what}. It drifts down compared to a total-return index, so the upside "
            "call costs less and funds a higher participation rate.",
            "**Indice à décrément (AR).** L’indice réinvestit ses dividendes, puis "
            f"retranche {what}. Il dérive vers le bas par rapport à un indice "
            "dividendes réinvestis, si bien que le call haussier coûte moins cher et "
            "finance une participation plus élevée.",
        )
    return t(
        "**Decrement index (AR).** The index reinvests its dividends, then removes "
        f"{what}. It drifts down, so the barrier is more likely to be hit. The put you "
        "sell is worth more, and it funds a higher coupon.",
        "**Indice à décrément (AR).** L’indice réinvestit ses dividendes, puis "
        f"retranche {what}. Il dérive vers le bas, et la barrière est donc plus "
        "probable. Le put que vous vendez vaut plus, et il finance un coupon plus élevé.",
    )


def _table(rows: list[tuple[str, str, str]]) -> str:
    head = t(
        "| Scenario | What happens | You receive (for 100) |",
        "| Scénario | Ce qui se passe | Vous recevez (pour 100) |",
    )
    body = "\n".join(f"| {a} | {b} | {c} |" for a, b, c in rows)
    return f"{head}\n|---|---|---|\n{body}"


def _win_lose(lines: list[str]) -> str:
    credit = t(
        "- **Credit risk**: the note is a debt of the bank. If the bank defaults, you "
        "can lose everything, whatever the index does (the app does not model "
        "default).",
        f"- **Risque de crédit**{NNBSP}: la note est une dette de la banque. Si la "
        "banque fait défaut, vous pouvez tout perdre, quel que soit l’indice (l’app "
        "ne modélise pas le défaut).",
    )
    title = t(
        "**What you can win, what you can lose**",
        "**Ce que vous gagnez, ce que vous risquez**",
    )
    return title + "\n\n" + "\n".join([*lines, credit])


# --- Phoenix ------------------------------------------------------------------------


def _phoenix_rules(ts: TermSheet, cpn: float, n_dates: int, freq: str) -> list[str]:
    trig, cb, ki = lvl(ts.autocall_trigger), lvl(ts.coupon_barrier), lvl(ts.ki_barrier)
    n, c = num(ts.notional, 0), colon()
    freq_name = t(_FREQ_EN[freq], _FREQ_FR[freq])
    levels = "\n".join(
        [
            t(
                f"- **Autocall trigger {trig}**{c} at or above it on a date, the note "
                "stops and you get your money back.",
                f"- **Seuil de rappel {trig}**{c} au-dessus à une date, la note "
                "s’arrête et vous récupérez votre argent.",
            ),
            t(
                f"- **Coupon barrier {cb}**{c} at or above it on a date, you get the "
                "coupon of that date.",
                f"- **Barrière de coupon {cb}**{c} au-dessus à une date, vous touchez le "
                "coupon de cette date.",
            ),
            t(
                f"- **Protection barrier (KI) {ki}**{c} below it, your capital is no "
                "longer protected at maturity.",
                f"- **Barrière de protection (KI) {ki}**{c} en dessous, votre capital "
                "n’est plus protégé à l’échéance.",
            ),
        ]
    )
    steps = "\n".join(
        [
            t(
                f"1. Index at or above {cb}: you get the coupon of {num(cpn, 2)}.",
                f"1. Indice au-dessus de {cb}{c} vous touchez le coupon de {num(cpn, 2)}.",
            ),
            t(
                f"2. Index at or above {trig}: the note is called. You get back {n} "
                "and the note stops.",
                f"2. Indice au-dessus de {trig}{c} la note est rappelée. Vous "
                f"récupérez {n} et la note s’arrête.",
            ),
            t(
                "3. Otherwise, nothing more is paid on that date and the note goes on.",
                "3. Sinon, rien de plus n’est versé à cette date et la note continue.",
            ),
        ]
    )
    if ts.memory_coupon:
        memory = t(
            f"**Memory coupon.** A missed coupon (index below {cb}) is not lost. It is "
            f"paid later, on the first date where the index is back above {cb}.",
            f"**Coupon à mémoire.** Un coupon manqué (indice sous {cb}) n’est pas "
            "perdu. Il est payé plus tard, à la première date où l’indice repasse "
            f"au-dessus de {cb}.",
        )
    else:
        memory = t(
            f"**No memory.** A coupon missed because the index is below {cb} is lost "
            "for good.",
            f"**Sans mémoire.** Un coupon manqué parce que l’indice est sous {cb} est "
            "perdu pour de bon.",
        )
    return [
        t(
            "**Three levels to remember** (as a share of the index level on the "
            "start date)",
            f"**Trois niveaux à retenir** (en{NNBSP}% du niveau de l’indice au départ)",
        ),
        levels,
        t(
            f"**On each of the {n_dates} {freq_name} dates** (coupon of "
            f"{lvl(ts.coupon_rate, 2)} a year, so {num(cpn, 2)} per date)",
            f"**À chacune des {n_dates} dates d’observation** (fréquence {freq_name}, "
            f"coupon de {lvl(ts.coupon_rate, 2)} par an, soit {num(cpn, 2)} par date)",
        ),
        steps,
        memory,
    ]


def _phoenix_scenarios(
    ts: TermSheet, cpn: float, n_dates: int, k1: int, t1: float
) -> str:
    n = ts.notional
    trig, cb, ki = lvl(ts.autocall_trigger), lvl(ts.coupon_barrier), lvl(ts.ki_barrier)
    crash = _crash_level(ts)
    rows = [
        (
            t("Rally", "Hausse"),
            t(
                f"The index is at {lvl(ts.autocall_trigger + _RALLY_ABOVE_TRIGGER)} "
                f"on the first call date ({years(t1)}). The note is called.",
                "L’indice est à "
                f"{lvl(ts.autocall_trigger + _RALLY_ABOVE_TRIGGER)} à la première date "
                f"de rappel ({years(t1)}). La note est rappelée.",
            ),
            f"{num(n, 0)} + {k1} × {num(cpn, 2)} = **{num(n + k1 * cpn, 2)}**",
        )
    ]
    if ts.coupon_barrier < ts.autocall_trigger - 1e-9:
        rows.append(
            (
                t("Calm market", "Marché calme"),
                t(
                    f"The index stays between {cb} and {trig} until maturity: a coupon "
                    "on every date, no call, barrier intact.",
                    f"L’indice reste entre {cb} et {trig} jusqu’à l’échéance{NNBSP}: un "
                    "coupon à chaque date, pas de rappel, barrière intacte.",
                ),
                (
                    f"{num(n, 0)} + {n_dates} × {num(cpn, 2)} = "
                    f"**{num(n + n_dates * cpn, 2)}**"
                ),
            )
        )
    if ts.barrier_monitoring != "maturity":
        rows.append(
            (
                t("Scare", "Frayeur"),
                t(
                    f"The index falls below {ki}, then ends at {lvl(_RECOVERY_LEVEL)}: "
                    "the barrier is triggered, but the final level is above the start.",
                    f"L’indice passe sous {ki}, puis finit à {lvl(_RECOVERY_LEVEL)}"
                    f"{NNBSP}: la barrière est déclenchée, mais le niveau final dépasse "
                    "le départ.",
                ),
                t(
                    f"**{num(n, 0)}** + the coupons earned",
                    f"**{num(n, 0)}** + les coupons gagnés",
                ),
            )
        )
    rows.append(
        (
            t("Crash", "Krach"),
            t(
                f"The index ends at {lvl(crash)}, below the {ki} barrier. The put you "
                "sold is exercised: you take the fall.",
                f"L’indice finit à {lvl(crash)}, sous la barrière de {ki}. Le put que "
                f"vous avez vendu est exercé{NNBSP}: vous subissez la baisse.",
            ),
            t(
                f"**{num(n * crash, 0)}** + the coupons paid before the fall",
                f"**{num(n * crash, 0)}** + les coupons versés avant la chute",
            ),
        )
    )
    return _table(rows)


def _phoenix_markdown(ts: TermSheet) -> str:
    freq, period, n_dates = _schedule(ts)
    n = ts.notional
    cpn = ts.coupon_rate * period * n
    k1 = max(1, math.ceil(ts.first_call_time / period - 1e-9))
    t1 = k1 * period
    ki = lvl(ts.ki_barrier)

    parts = [
        t(
            f"**In one sentence.** You lend {num(n, 0)} to the bank for at most "
            f"{years(ts.maturity)}. The bank pays you a high coupon as long as the index "
            "does not fall too far, and it repays you early as soon as the index rises. "
            "In exchange, you share the loss if the index crashes.",
            f"**En une phrase.** Vous prêtez {num(n, 0)} à la banque pour "
            f"{years(ts.maturity)} au plus. Elle vous verse un coupon élevé tant que "
            "l’indice ne baisse pas trop, et elle vous rembourse en avance dès que "
            "l’indice monte. En échange, vous partagez la perte si l’indice s’effondre.",
        ),
        *_phoenix_rules(ts, cpn, n_dates, freq),
    ]
    if k1 > 1:
        parts.append(
            t(
                f"**Non-call period.** No early call before {years(t1)}: the first "
                f"{k1 - 1} date(s) can pay a coupon but never call the note.",
                f"**Période sans rappel.** Aucun rappel avant {years(t1)}{NNBSP}: les "
                f"{k1 - 1} première(s) date(s) peuvent payer un coupon, jamais "
                "rappeler la note.",
            )
        )
    parts += [
        t(
            "**At maturity, if the note was never called**",
            "**À l’échéance, si la note n’a jamais été rappelée**",
        ),
        _redemption_rule(ts),
        t("**Typical scenarios**", "**Scénarios types**"),
        _phoenix_scenarios(ts, cpn, n_dates, k1, t1),
        t(
            "**Who pays such a high coupon?** The note splits into simple components:",
            f"**Qui paie un coupon aussi élevé{NNBSP}?** La note se décompose en éléments "
            f"simples{NNBSP}:",
        ),
        "\n".join(
            [
                t(
                    f"- a zero-coupon bond, which returns {num(n, 0)} at maturity,",
                    f"- une obligation zéro-coupon, qui rend {num(n, 0)} à l’échéance,",
                ),
                t(
                    "- a strip of conditional coupons (digital options),",
                    "- une série de coupons conditionnels (des options digitales),",
                ),
                (
                    t(
                        "- a European barrier put activated at maturity, **sold by you** "
                        f"to the bank, strike {lvl(1.0)} and barrier {ki} (only the "
                        "final level counts),",
                        "- un put à barrière européenne activé à l’échéance, **vendu par "
                        f"vous** à la banque, de strike {lvl(1.0)} et de barrière {ki} "
                        "(seul le niveau final compte),",
                    )
                    if ts.barrier_monitoring == "maturity"
                    else t(
                        f"- a down-and-in put, **sold by you** to the bank, strike {lvl(1.0)} "
                        f"and barrier {ki},",
                        "- un put down-and-in, **vendu par vous** à la banque, de strike "
                        f"{lvl(1.0)} et de barrière {ki},",
                    )
                ),
                t(
                    "- a call clause that works for the bank: it stops the note as soon "
                    "as the index rises, so you never keep a good scenario for long.",
                    f"- une clause de rappel qui joue pour la banque{NNBSP}: elle arrête "
                    "la note dès que l’indice monte, et vous ne gardez jamais longtemps "
                    "un bon scénario.",
                ),
            ]
        ),
        t(
            "The put you sell is insurance you give the bank against a crash of the "
            "index. Its premium, plus the funding benefit of the issuer, minus its "
            "margin, **funds** the coupon. That is why a lower barrier funds a lower "
            "coupon: the insurance covers a rarer crash, so it is worth less (see the "
            f"box under the {quote('Structuring trade-off')} 3D view, tab "
            f"{quote('1 · Structure')}).",
            "Le put vendu est une assurance que vous offrez à la banque contre un krach "
            "de l’indice. Sa prime, plus l’avantage de financement de l’émetteur, moins "
            "sa marge, **finance** le coupon. C’est pourquoi une barrière plus basse "
            f"finance un coupon plus faible{NNBSP}: l’assurance couvre un krach plus "
            "rare, et elle vaut donc moins (voir l’encadré sous la vue "
            f"{quote('Compromis de structuration')} de la surface 3D, onglet "
            f"{quote('1 · Structurer')}).",
        ),
        _win_lose(
            [
                t(
                    f"- **Best case**: the coupons, {lvl(ts.coupon_rate, 2)} a year. You "
                    "never get the rise of the index itself.",
                    f"- **Au mieux**{NNBSP}: les coupons, {lvl(ts.coupon_rate, 2)} par "
                    "an. Vous ne touchez jamais la hausse de l’indice elle-même.",
                ),
                t(
                    "- **Worst case**: once the barrier is triggered, you lose like the "
                    "index, down to the whole capital.",
                    f"- **Au pire**{NNBSP}: une fois la barrière déclenchée, vous perdez "
                    "comme l’indice, jusqu’à tout le capital.",
                ),
            ]
        ),
    ]
    decrement = _decrement_note(ts)
    if decrement:
        parts.append(decrement)
    return "\n\n".join(parts)


# --- Reverse Convertible --------------------------------------------------------------


def _reverse_convertible_markdown(ts: TermSheet) -> str:
    freq, period, n_dates = _schedule(ts)
    n = ts.notional
    cpn = ts.coupon_rate * period * n
    total = n_dates * cpn
    ki = lvl(ts.ki_barrier)
    crash = _crash_level(ts)
    freq_name = t(_FREQ_EN[freq], _FREQ_FR[freq])

    rows = [
        (
            t("Calm market", "Marché calme"),
            t(
                f"The index never triggers the {ki} barrier.",
                f"L’indice ne déclenche jamais la barrière de {ki}.",
            ),
            f"{num(n, 0)} + {n_dates} × {num(cpn, 2)} = **{num(n + total, 2)}**",
        )
    ]
    if ts.barrier_monitoring != "maturity":
        rows.append(
            (
                t("Scare", "Frayeur"),
                t(
                    f"The index falls below {ki}, then ends at {lvl(_RECOVERY_LEVEL)}.",
                    f"L’indice passe sous {ki}, puis finit à {lvl(_RECOVERY_LEVEL)}.",
                ),
                f"{num(n, 0)} + {num(total, 2)} = **{num(n + total, 2)}**",
            )
        )
    rows.append(
        (
            t("Crash", "Krach"),
            t(
                f"The index ends at {lvl(crash)}, below the {ki} barrier.",
                f"L’indice finit à {lvl(crash)}, sous la barrière de {ki}.",
            ),
            f"{num(n * crash, 0)} + {num(total, 2)} = **{num(n * crash + total, 2)}**",
        )
    )
    parts = [
        t(
            f"**In one sentence.** You lend {num(n, 0)} to the bank for "
            f"{years(ts.maturity)}. You get a fixed coupon whatever happens. In "
            "exchange, you lose like the index if it triggers the barrier.",
            f"**En une phrase.** Vous prêtez {num(n, 0)} à la banque pour "
            f"{years(ts.maturity)}. Vous touchez un coupon fixe quoi qu’il arrive. En "
            "échange, vous perdez comme l’indice s’il déclenche la barrière.",
        ),
        t(
            f"**Coupons.** On each of the {n_dates} {freq_name} dates, you get "
            f"{num(cpn, 2)} ({lvl(ts.coupon_rate, 2)} a year). No condition, no early "
            "call: the coupons are paid even if the index falls.",
            f"**Coupons.** À chacune des {n_dates} dates (fréquence {freq_name}), vous "
            f"touchez {num(cpn, 2)} ({lvl(ts.coupon_rate, 2)} par an). Aucune "
            f"condition, aucun rappel{NNBSP}: les coupons sont versés même si l’indice "
            "baisse.",
        ),
        t("**At maturity**", "**À l’échéance**"),
        _redemption_rule(ts),
        t("**Typical scenarios**", "**Scénarios types**"),
        _table(rows),
        (
            t(
                "**Who pays the coupon?** The note is a zero-coupon bond, plus fixed "
                "coupons, minus a European barrier put activated at maturity **sold by "
                f"you** (strike {lvl(1.0)}, barrier {ki}). The put premium, plus the "
                "funding benefit of the issuer, minus its margin, funds the coupon. A "
                "lower barrier makes the crash you insure rarer, the put is worth less, "
                "and the coupon falls.",
                f"**Qui paie le coupon{NNBSP}?** La note est une obligation zéro-coupon, "
                "plus des coupons fixes, moins un put à barrière européenne activé à "
                f"l’échéance **vendu par vous** (strike {lvl(1.0)}, barrière {ki}). La "
                "prime du put, plus l’avantage de financement de l’émetteur, moins sa "
                "marge, finance le coupon. Une barrière plus basse rend le krach assuré "
                "plus rare, le put vaut moins, et le coupon baisse.",
            )
            if ts.barrier_monitoring == "maturity"
            else t(
                "**Who pays the coupon?** The note is a zero-coupon bond, plus fixed "
                f"coupons, minus a down-and-in put **sold by you** (strike {lvl(1.0)}, "
                f"barrier {ki}). The put premium, plus the funding benefit of the issuer, "
                "minus its margin, funds the coupon. A lower barrier makes the crash you "
                "insure rarer, the put is worth less, and the coupon falls.",
                f"**Qui paie le coupon{NNBSP}?** La note est une obligation zéro-coupon, "
                "plus des coupons fixes, moins un put down-and-in **vendu par vous** "
                f"(strike {lvl(1.0)}, barrière {ki}). La prime du put, plus l’avantage de "
                "financement de l’émetteur, moins sa marge, finance le coupon. Une barrière "
                "plus basse rend le krach assuré plus rare, le put vaut moins, et le coupon "
                "baisse.",
            )
        ),
        _win_lose(
            [
                t(
                    f"- **Best case**: {num(n + total, 2)}, the capital and all the "
                    "coupons. The rise of the index is never paid.",
                    f"- **Au mieux**{NNBSP}: {num(n + total, 2)}, le capital et tous les "
                    "coupons. La hausse de l’indice n’est jamais payée.",
                ),
                t(
                    "- **Worst case**: the capital follows the index down, only the "
                    "coupons soften the loss.",
                    f"- **Au pire**{NNBSP}: le capital suit l’indice à la baisse, seuls "
                    "les coupons amortissent la perte.",
                ),
            ]
        ),
    ]
    decrement = _decrement_note(ts)
    if decrement:
        parts.append(decrement)
    return "\n\n".join(parts)


# --- Capital Protected ----------------------------------------------------------------


def _capital_protected_markdown(ts: TermSheet) -> str:
    n = ts.notional
    prot, part, cap = ts.protection_level, ts.participation_rate, ts.cap
    has_cap = cap is not None and math.isfinite(cap)
    max_gain = (cap - 1.0) if has_cap else math.inf
    up_small = 0.20
    up_big = max_gain + 0.20 if has_cap else 0.60

    def pays(gain: float) -> float:
        return n * (prot + part * min(max(gain, 0.0), max_gain))

    cap_txt = (
        t(
            f"capped at {lvl(cap)} of the initial level, so at most "
            f"{lvl(part * max_gain, 1)} of gain",
            f"plafonnée à {lvl(cap)} du niveau initial, soit {lvl(part * max_gain, 1)} "
            "de gain au plus",
        )
        if has_cap
        else t("with no cap", "sans plafond")
    )
    rows = [
        (
            t("Fall", "Baisse"),
            t(
                f"The index ends at {lvl(0.70)} of its initial level.",
                f"L’indice finit à {lvl(0.70)} de son niveau initial.",
            ),
            f"**{num(pays(-0.30), 2)}**",
        ),
        (
            t("Moderate rise", "Hausse modérée"),
            t(
                f"The index ends at {lvl(1.0 + up_small)}.",
                f"L’indice finit à {lvl(1.0 + up_small)}.",
            ),
            (
                f"{num(n * prot, 0)} + {lvl(part)} × {num(n * up_small, 0)} = "
                f"**{num(pays(up_small), 2)}**"
            ),
        ),
        (
            t("Strong rise", "Forte hausse"),
            t(
                f"The index ends at {lvl(1.0 + up_big)}"
                + (", above the cap." if has_cap else "."),
                f"L’indice finit à {lvl(1.0 + up_big)}"
                + (", au-dessus du plafond." if has_cap else "."),
            ),
            f"**{num(pays(up_big), 2)}**",
        ),
    ]
    spread_txt = t(
        " (a call spread, because of the cap)." if has_cap else ".",
        " (un call spread, à cause du plafond)." if has_cap else ".",
    )
    parts = [
        t(
            f"**In one sentence.** You get back at least {lvl(prot)} of your "
            f"capital in {years(ts.maturity)}, plus {lvl(part)} of the rise of the "
            f"index, {cap_txt}.",
            f"**En une phrase.** Vous récupérez au moins {lvl(prot)} de votre "
            f"capital dans {years(ts.maturity)}, plus {lvl(part)} de la hausse de "
            f"l’indice, {cap_txt}.",
        ),
        t(
            "**At maturity** (no coupon, no early call)",
            "**À l’échéance** (pas de coupon, pas de rappel anticipé)",
        ),
        t(
            f"You receive {num(n, 0)} × ({lvl(prot)} + {lvl(part)} × rise of the "
            "index). The rise counts as zero if the index fell"
            + (", and it stops at the cap." if has_cap else "."),
            f"Vous recevez {num(n, 0)} × ({lvl(prot)} + {lvl(part)} × hausse de "
            "l’indice). La hausse vaut zéro si l’indice a baissé"
            + (", et elle s’arrête au plafond." if has_cap else "."),
        ),
        t("**Typical scenarios**", "**Scénarios types**"),
        _table(rows),
        t(
            "**Who pays the upside?** The note is a zero-coupon bond that returns "
            f"the protected {num(n * prot, 0)}, plus calls on the index{spread_txt} "
            "The bond costs less than 100 today, because money earns interest until "
            "maturity: that gap, minus the margin of the issuer, buys the calls. "
            "With low rates or a high volatility, the gap buys fewer calls, and the "
            "participation falls.",
            f"**Qui paie la hausse{NNBSP}?** La note est une obligation zéro-coupon, "
            f"qui rend les {num(n * prot, 0)} protégés, plus des calls sur "
            f"l’indice{spread_txt} L’obligation coûte moins de 100 aujourd’hui, car "
            "l’argent rapporte des intérêts jusqu’à l’échéance"
            f"{NNBSP}: cet écart, moins la marge de l’émetteur, achète les calls. "
            "Avec des taux bas ou une volatilité élevée, l’écart achète moins de "
            "calls, et la participation baisse.",
        ),
        _win_lose(
            [
                t(
                    f"- **Worst case on the index**: {num(n * prot, 0)} back. You "
                    "lose the interest you would have earned elsewhere.",
                    f"- **Au pire sur l’indice**{NNBSP}: {num(n * prot, 0)} rendus. "
                    "Vous perdez les intérêts que vous auriez gagnés ailleurs.",
                ),
            ]
        ),
    ]
    decrement = _decrement_note(ts)
    if decrement:
        parts.append(decrement)
    return "\n\n".join(parts)


# --- entry points -------------------------------------------------------------------


def product_guide_markdown(ts: TermSheet) -> str:
    """How the note of ``ts`` works, with its own numbers, in the active language."""
    if ts.kind == "phoenix":
        return _phoenix_markdown(ts)
    if ts.kind == "reverse_convertible":
        return _reverse_convertible_markdown(ts)
    return _capital_protected_markdown(ts)


def render_product_guide(ts: TermSheet | None) -> None:
    """Collapsed « Comprendre le produit » expander, on the last valid sheet.

    Draws nothing before the first valid sheet of « Structurer ».
    """
    if not isinstance(ts, TermSheet):
        return
    with st.expander(product_guide_label(ts), expanded=False):
        st.markdown(product_guide_markdown(ts))
        st.caption(
            t(
                "Figures for a notional of 100, computed from the term sheet of the "
                f"{quote('1 · Structure')} tab. Levels are percentages of the index "
                "level on the start date. Coupons are shown undiscounted.",
                "Chiffres pour un nominal de 100, tirés du term sheet de l’onglet "
                f"{quote('1 · Structurer')}. Les niveaux sont en{NNBSP}% du niveau de "
                "l’indice au départ. Les coupons sont affichés sans actualisation.",
            )
        )
    logger.debug("product guide drawn for %s", ts.kind)

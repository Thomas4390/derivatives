"""
What each outcome of a note means, and why it happens
=====================================================

Pure service (no Streamlit). For each outcome of ``journeys.OUTCOMES``,
``explain`` returns three short sentences:

- ``when``: the condition on the path that produces the outcome,
- ``why``: the mechanism of the note behind it, with frequencies computed
  from the pool (never typed in),
- ``gets``: what the investor receives, with the pool's average.

Every number comes from ``JourneyPool`` (undiscounted flows, % of the nominal
and of the fixing).

Author: Thomas Vaudescal
Created: 2026
"""

from __future__ import annotations

import dataclasses

import numpy as np

from streamlit_app.replication.components.format import (
    NNBSP,
    fr_num,
    fr_pct,
    fr_pct_trim,
    fr_years,
)
from streamlit_app.replication.services.journeys import (
    OUTCOMES,
    JourneyPool,
    possible_outcomes,
)
from streamlit_app.replication.services.termsheet import TermSheet

__all__ = ["Explanation", "explain"]


@dataclasses.dataclass(frozen=True)
class Explanation:
    """Three sentences on one outcome, and its share of the pool."""

    key: str
    label: str
    share: float
    when: str
    why: str
    gets: str


def _pct(value: float, decimals: int = 1) -> str:
    return f"{fr_num(value, decimals)}{NNBSP}%"


def _mean(values: np.ndarray) -> float:
    return float(np.mean(values)) if values.size else float("nan")


def _first_call_date(ts: TermSheet, pool: JourneyPool) -> float:
    """First observation date eligible for early call (respects non-call period)."""
    obs = pool.obs_times
    if not obs.size:
        return pool.maturity
    if ts.kind == "phoenix" and ts.first_call_time > 1e-6:
        eligible = obs[obs >= ts.first_call_time - 1e-6]
        if eligible.size:
            return float(eligible[0])
    return float(obs[0])


def _facts(ts: TermSheet, pool: JourneyPool) -> dict[str, str]:
    """Numbers quoted by the texts, read from the pool."""
    first = _first_call_date(ts, pool)
    called = pool.stop_time < pool.maturity - 1e-9
    touched = np.isfinite(pool.ki_time)
    at_first = np.abs(pool.stop_time - first) < 1e-9
    keys = [key for key, _ in OUTCOMES[ts.kind]]
    loss = (
        pool.outcome == keys.index("loss")
        if "loss" in keys
        else np.zeros(pool.size, dtype=bool)
    )
    return {
        "trig": fr_pct(ts.autocall_trigger, 0),
        "ki": fr_pct(ts.ki_barrier, 0),
        "drop": fr_pct(1.0 - ts.ki_barrier, 0),
        "cb": fr_pct(ts.coupon_barrier, 0),
        "prot": fr_pct(ts.protection_level, 0),
        "part": fr_pct_trim(ts.participation_rate),
        "cap": fr_pct(ts.cap, 0) if ts.cap is not None else "",
        "t1": fr_years(round(first, 2)),
        "p_first": fr_pct(float(np.mean(at_first & called))),
        "p_called": fr_pct(float(np.mean(called))),
        "life_called": fr_years(round(_mean(pool.stop_time[called]), 2)),
        "p_touch": fr_pct(float(np.mean(touched))),
        "loss_level": (
            _pct(_mean(pool.final_level[loss]))
            if np.any(loss)
            else f"sous {fr_pct(ts.ki_barrier, 0)}"
        ),
        "loss_total": (
            _pct(_mean(pool.total[loss])) if np.any(loss) else f"moins de 100{NNBSP}%"
        ),
        "mem": ", et les coupons manqués grâce à la mémoire"
        if ts.memory_coupon
        else "",
        "coupons_all": _pct(100.0 * ts.coupon_rate * ts.maturity, 2),
        "n": fr_num(pool.size, 0),
        "model": pool.model,
    }


_TEXTS: dict[str, dict[str, tuple[str, str, str]]] = {
    "phoenix": {
        "called": (
            "Une date d’observation au-dessus de {trig} du fixing.",
            (
                "Clause de rappel{nnbsp}: la note s’arrête dès que le marché a monté. "
                "{p_first} des notes s’arrêtent dès la première date ({t1})."
            ),
            "Le nominal et le coupon de la date{mem}.",
        ),
        "intact": (
            "Jamais au-dessus de {trig} aux dates, jamais sous {ki}.",
            "Le marché reste entre la barrière et le seuil de rappel.",
            "Le nominal à l’échéance, et un coupon par date au-dessus de {cb}.",
        ),
        "touched_par": (
            "Passe sous {ki}, puis finit au-dessus du fixing.",
            "Le put activé ne paie que sous le fixing{nnbsp}: il expire sans valeur.",
            "Le nominal et les coupons gagnés.",
        ),
        "loss": (
            "Passe sous {ki} et finit sous le fixing.",
            "Le put down-and-in vendu, qui finance le coupon, est exercé.",
            (
                "Le niveau final ({loss_level} en moyenne) et les coupons{nnbsp}: "
                "{loss_total} au total."
            ),
        ),
    },
    "reverse_convertible": {
        "intact": (
            "Jamais sous {ki}.",
            "Il faut une baisse de plus de {drop}. {p_touch} des notes y arrivent.",
            "Le nominal et tous les coupons ({coupons_all}).",
        ),
        "touched_par": (
            "Passe sous {ki}, puis finit au-dessus du fixing.",
            "Le put activé expire sans valeur.",
            "Le nominal et tous les coupons.",
        ),
        "loss_covered": (
            "Passe sous {ki} et finit un peu sous le fixing.",
            "Les coupons, versés quoi qu’il arrive, dépassent la perte.",
            "Moins de 100{nnbsp}% en capital, plus de 100{nnbsp}% avec les coupons.",
        ),
        "loss": (
            "Passe sous {ki} et finit loin sous le fixing.",
            "La baisse dépasse ce que les coupons rapportent.",
            (
                "Le niveau final ({loss_level} en moyenne) et les coupons{nnbsp}: "
                "{loss_total} au total."
            ),
        ),
    },
    "capital_protected": {
        "protected": (
            "Finit sous le fixing.",
            "L’obligation rend {prot}, le call acheté expire sans valeur.",
            "{prot} du nominal.",
        ),
        "participation": (
            "Finit entre le fixing et le plafond.",
            "Le call acheté paie {part} de la hausse.",
            "Le nominal et {part} de la hausse.",
        ),
        "capped": (
            "Finit au-dessus du plafond ({cap}).",
            "Un call vendu au plafond finance la participation.",
            "Le nominal et {part} de la hausse, jusqu’au plafond.",
        ),
    },
}


_TEXTS_BY_MONITORING: dict[str, dict[str, dict[str, tuple[str, str, str]]]] = {
    "maturity": {
        "phoenix": {
            "intact": (
                "Jamais rappelée aux dates, et finit au-dessus de {ki} à l’échéance.",
                (
                    "Barrière KI européenne{nnbsp}: les passages sous {ki} en cours de vie "
                    "n’activent pas de perte tant que le niveau final dépasse {ki}."
                ),
                "Le nominal à l’échéance, et un coupon par date au-dessus de {cb}.",
            ),
            "loss": (
                "Jamais rappelée aux dates, et finit à ou sous {ki} à l’échéance.",
                (
                    "Barrière KI européenne franchie à l’échéance{nnbsp}: le put vendu, "
                    "qui finance le coupon, est exercé."
                ),
                (
                    "Le niveau final ({loss_level} en moyenne) et les coupons{nnbsp}: "
                    "{loss_total} au total."
                ),
            ),
        },
        "reverse_convertible": {
            "intact": (
                "Finit au-dessus de {ki} à l’échéance.",
                (
                    "Barrière KI européenne{nnbsp}: seule la clôture finale compte, il faut "
                    "une baisse de plus de {drop} à l’échéance ({p_touch} des notes)."
                ),
                "Le nominal et tous les coupons ({coupons_all}).",
            ),
            "loss_covered": (
                "Finit à ou sous {ki} à l’échéance, mais les coupons couvrent la perte.",
                (
                    "Les coupons, versés quoi qu’il arrive, dépassent la baisse constatée "
                    "à l’échéance."
                ),
                "Moins de 100{nnbsp}% en capital, plus de 100{nnbsp}% avec les coupons.",
            ),
            "loss": (
                "Finit à ou sous {ki} à l’échéance, sous le seuil couvert par les coupons.",
                (
                    "Barrière KI européenne franchie à l’échéance{nnbsp}: la baisse dépasse "
                    "ce que les coupons rapportent."
                ),
                (
                    "Le niveau final ({loss_level} en moyenne) et les coupons{nnbsp}: "
                    "{loss_total} au total."
                ),
            ),
        },
    },
    "discrete": {
        "phoenix": {
            "intact": (
                "Jamais au-dessus de {trig} ni sous {ki} aux dates d’observation.",
                (
                    "Aux dates d’observation, le marché reste entre la barrière et le seuil "
                    "de rappel."
                ),
                "Le nominal à l’échéance, et un coupon par date au-dessus de {cb}.",
            ),
            "touched_par": (
                "Passe sous {ki} à une date d’observation, puis finit au-dessus du fixing.",
                "Le put activé ne paie que sous le fixing{nnbsp}: il expire sans valeur.",
                "Le nominal et les coupons gagnés.",
            ),
            "loss": (
                "Passe sous {ki} à une date d’observation et finit sous le fixing.",
                "Le put down-and-in vendu, qui finance le coupon, est exercé.",
                (
                    "Le niveau final ({loss_level} en moyenne) et les coupons{nnbsp}: "
                    "{loss_total} au total."
                ),
            ),
        },
        "reverse_convertible": {
            "intact": (
                "Jamais sous {ki} aux dates d’observation.",
                (
                    "Barrière observée aux dates de coupon{nnbsp}: il faut une baisse de "
                    "plus de {drop} à une date ({p_touch} des notes)."
                ),
                "Le nominal et tous les coupons ({coupons_all}).",
            ),
            "touched_par": (
                "Passe sous {ki} à une date d’observation, puis finit au-dessus du fixing.",
                "Le put activé expire sans valeur.",
                "Le nominal et tous les coupons.",
            ),
            "loss_covered": (
                "Passe sous {ki} à une date d’observation et finit un peu sous le fixing.",
                "Les coupons, versés quoi qu’il arrive, dépassent la perte.",
                "Moins de 100{nnbsp}% en capital, plus de 100{nnbsp}% avec les coupons.",
            ),
            "loss": (
                "Passe sous {ki} à une date d’observation et finit loin sous le fixing.",
                "La baisse dépasse ce que les coupons rapportent.",
                (
                    "Le niveau final ({loss_level} en moyenne) et les coupons{nnbsp}: "
                    "{loss_total} au total."
                ),
            ),
        },
    },
}


def _templates(ts: TermSheet, key: str) -> tuple[str, str, str]:
    """Sentence templates for ``key``, adapted to monitoring, non-call and thresholds."""
    if ts.kind == "phoenix" and key == "called" and ts.first_call_time > 1e-6:
        return (
            "Une date rappelable au-dessus de {trig} du fixing.",
            (
                "Clause de rappel{nnbsp}: active après la période non rappelable. "
                "{p_first} des notes s’arrêtent dès la première date de rappel ({t1})."
            ),
            "Le nominal et le coupon de la date{mem}.",
        )
    if (
        ts.kind == "phoenix"
        and ts.barrier_monitoring != "maturity"
        and ts.autocall_trigger < 1.0 - 1e-9
        and ts.maturity >= ts.first_call_time - 1e-9
    ):
        obs_clause = (
            " à une date d’observation" if ts.barrier_monitoring == "discrete" else ""
        )
        if key == "touched_par":
            return (
                f"Passe sous {{ki}}{obs_clause}, puis finit au-dessus du seuil de rappel ({{trig}}).",
                (
                    "Le remboursement au seuil de rappel à l’échéance ({trig}) "
                    "rend le nominal et neutralise le put activé."
                ),
                "Le nominal et les coupons gagnés.",
            )
        if key == "loss":
            return (
                f"Passe sous {{ki}}{obs_clause} et finit sous le seuil de rappel ({{trig}}).",
                "Le put down-and-in vendu, qui finance le coupon, est exercé.",
                (
                    "Le niveau final ({loss_level} en moyenne) et les coupons{nnbsp}: "
                    "{loss_total} au total."
                ),
            )
    if ts.kind == "capital_protected":
        floor_txt = (
            "Le nominal"
            if abs(ts.protection_level - 1.0) <= 1e-9
            else "{prot} du nominal"
        )
        if key == "participation":
            when_txt = (
                "Finit au-dessus du fixing."
                if ts.cap is None
                else "Finit entre le fixing et le plafond."
            )
            return (
                when_txt,
                "Le call acheté paie {part} de la hausse.",
                f"{floor_txt} et {{part}} de la hausse.",
            )
        if key == "capped":
            return (
                "Finit au-dessus du plafond ({cap}).",
                "Un call vendu au plafond finance la participation.",
                f"{floor_txt} et {{part}} de la hausse, jusqu’au plafond.",
            )
    override = _TEXTS_BY_MONITORING.get(ts.barrier_monitoring, {}).get(ts.kind, {})
    if key in override:
        return override[key]
    return _TEXTS[ts.kind][key]


def explain(ts: TermSheet, pool: JourneyPool) -> tuple[Explanation, ...]:
    """The three sentences of every structurally possible outcome of ``ts``."""
    facts = {**_facts(ts, pool), "nnbsp": NNBSP}
    counts = np.bincount(pool.outcome, minlength=len(OUTCOMES[ts.kind]))
    out = []
    for i, key, label in possible_outcomes(ts):
        when, why, gets = (t.format(**facts) for t in _templates(ts, key))
        if counts[i] == 0:
            why += f" Aucune des {facts['n']} notes simulées ne finit ainsi."
        out.append(
            Explanation(key, label, float(counts[i]) / pool.size, when, why, gets)
        )
    return tuple(out)

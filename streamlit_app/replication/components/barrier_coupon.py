"""
Why a lower barrier funds a lower coupon
========================================

``render_barrier_coupon_box(surf)`` draws a collapsed box under the structuring
surface of « Structurer », for the two barrier notes (Phoenix, Reverse
Convertible). It explains, for a reader new to structured notes:

1. the paradox (more protection, less coupon),
2. the insurance picture: the investor sells the bank a down-and-in put, and
   the coupon is its premium,
3. the closed form the surface solves (``pricing.fair_coupon_from_view``):
   ``c* = (N (1 - m) - V0(B)) / A(B)``, with ``V0`` the coupon-free value and
   ``A`` the value of one point of coupon,
4. two cells read on the computed surface, on the row of the active sheet:
   the current barrier and a barrier about 10 points lower.

The Monte-Carlo grid can be flat or noisy over a short stretch: the example
then quotes the two cells and claims no drop.

Author: Thomas Vaudescal
Created: 2026
"""

from __future__ import annotations

import numpy as np
import streamlit as st

from backend.utils.logging import get_logger
from streamlit_app.i18n import t
from streamlit_app.replication.components.format import NNBSP
from streamlit_app.replication.components.guide_text import num, pct, quote
from streamlit_app.replication.services.surfaces import DesignSurface

logger = get_logger(__name__)

__all__ = [
    "barrier_coupon_label",
    "barrier_coupon_markdown",
    "render_barrier_coupon_box",
]

# Distance, in points of initial level, of the lower barrier read on the surface.
_EXAMPLE_STEP_PTS = 10.0


def barrier_coupon_label() -> str:
    """Expander title."""
    return t(
        "💡 Why does a lower barrier reduce the coupon?",
        f"💡 Pourquoi une barrière plus basse réduit-elle le coupon{NNBSP}?",
    )


def _row_name(surf: DesignSurface) -> str:
    """The fixed second parameter of the read row (trigger or margin)."""
    if surf.kind == "phoenix":
        return t(
            f"With the autocall trigger at {pct(surf.current_y or 0.0)}",
            f"Avec le seuil de rappel à {pct(surf.current_y or 0.0)}",
        )
    return t(
        f"With the issuer margin at {pct(surf.current_y or 0.0, 1)}",
        f"Avec une marge émetteur de {pct(surf.current_y or 0.0, 1)}",
    )


def surface_example(surf: DesignSurface) -> str | None:
    """Current barrier against a lower one, on the row of the active sheet.

    Returns ``None`` when the sheet is off the grid or no lower barrier of the
    row has a finite coupon.
    """
    if surf.current_y is None or surf.current_z is None:
        return None
    row = surf.values[int(np.argmin(np.abs(surf.y_values - surf.current_y)))]
    lower = [
        i
        for i in range(surf.x_values.size)
        if surf.x_values[i] < surf.current_x - 1e-9 and np.isfinite(row[i])
    ]
    if not lower:
        return None
    target = surf.current_x - _EXAMPLE_STEP_PTS
    j = min(lower, key=lambda i: abs(float(surf.x_values[i]) - target))
    x_lo, z_lo, z_cur = float(surf.x_values[j]), float(row[j]), float(surf.current_z)
    drop = z_cur - z_lo
    if drop <= 0.0:
        return t(
            f"**Read on the surface.** {_row_name(surf)}, the current "
            f"{pct(surf.current_x)} barrier funds {pct(z_cur, 2)} a year and a barrier "
            f"at {pct(x_lo)} funds {pct(z_lo, 2)}. On this stretch the gap stays "
            "within the Monte-Carlo noise.",
            f"**Lu sur la surface.** {_row_name(surf)}, la barrière actuelle de "
            f"{pct(surf.current_x)} finance {pct(z_cur, 2)} par an, et une barrière à "
            f"{pct(x_lo)} finance {pct(z_lo, 2)}. Sur ce tronçon, l’écart reste dans "
            "le bruit Monte-Carlo.",
        )
    gap = surf.current_x - x_lo
    plural_fr = "s" if drop >= 2.0 else ""
    return t(
        f"**Read on the surface.** {_row_name(surf)}, the current "
        f"{pct(surf.current_x)} barrier funds a coupon of {pct(z_cur, 2)} a year. A "
        f"barrier at {pct(x_lo)} only funds {pct(z_lo, 2)}. So {num(gap, 0)} more "
        f"points of protection cost {num(drop, 2)} points of coupon a year.",
        f"**Lu sur la surface.** {_row_name(surf)}, la barrière actuelle de "
        f"{pct(surf.current_x)} finance un coupon de {pct(z_cur, 2)} par an. Une "
        f"barrière à {pct(x_lo)} ne finance plus que {pct(z_lo, 2)}. Les {num(gap, 0)} "
        f"points de protection en plus coûtent donc {num(drop, 2)} point{plural_fr} de "
        "coupon par an.",
    )


def _paradox_and_insurance() -> list[str]:
    return [
        t(
            "**The paradox.** Lowering the KI barrier protects your capital better. "
            "Yet the surface shows a lower coupon. This is not a bug: the lower coupon "
            "is the price of that protection.",
            "**Le paradoxe.** Baisser la barrière KI protège mieux votre capital. "
            "Pourtant, la surface montre un coupon plus faible. Ce n’est pas une "
            f"erreur{NNBSP}: ce coupon plus faible est le prix de cette protection.",
        ),
        t(
            "**Think of insurance.** By buying the note, the investor acts as the "
            "insurer. They insure the bank against a strong fall of the index. The "
            "coupon is the premium the bank pays them for that service.",
            "**Pensez à une assurance.** En achetant la note, l’investisseur joue le "
            "rôle d’un assureur. Il assure la banque contre une forte baisse de "
            "l’indice. Le coupon est la prime que la banque lui verse pour ce service.",
        ),
        "\n".join(
            [
                t(
                    "- **Barrier at 70%**: a fall of more than 30% is enough to trigger "
                    "the loss. The risk is real, the insurance is expensive, and the "
                    "premium (the coupon) is high.",
                    f"- **Barrière à 70{NNBSP}%**{NNBSP}: une baisse de plus de "
                    f"30{NNBSP}% suffit à déclencher la perte. Le risque est réel, "
                    "l’assurance coûte cher, et la prime (le coupon) est élevée.",
                ),
                t(
                    "- **Barrier at 50%**: the index must lose more than half its "
                    "value. Such a crash is rare, the insurance is cheap, and the "
                    "premium falls.",
                    f"- **Barrière à 50{NNBSP}%**{NNBSP}: l’indice doit perdre plus de "
                    "la moitié de sa valeur. Ce krach est rare, l’assurance coûte peu, "
                    "et la prime baisse.",
                ),
            ]
        ),
        t(
            "Less risk for the investor means less premium for the investor. The "
            "structurer chooses between a high coupon with a high barrier, and a "
            "moderate coupon with a low barrier.",
            "Moins de risque pour l’investisseur, c’est moins de prime pour "
            "l’investisseur. Le structureur choisit entre un coupon élevé avec une "
            "barrière haute, et un coupon modéré avec une barrière basse.",
        ),
    ]


def _three_steps(margin: float) -> list[str]:
    target = 100.0 * (1.0 - margin)
    return [
        t(
            "**The calculation behind the surface, in three steps**",
            "**Le calcul derrière la surface, en trois étapes**",
        ),
        "\n".join(
            [
                t(
                    "1. The bank sets the value the note must have to keep its margin: "
                    f"100 minus the margin, so {num(target, 1)} for a margin of "
                    f"{pct(100.0 * margin, 1)}.",
                    "1. La banque fixe la valeur que la note doit avoir pour garder sa "
                    f"marge{NNBSP}: 100 moins la marge, soit {num(target, 1)} pour une "
                    f"marge de {pct(100.0 * margin, 1)}.",
                ),
                t(
                    "2. It values the note **without any coupon**: a bond that returns "
                    "100, minus the down-and-in put the investor sells it. The lower "
                    "the barrier, the less this put is worth, and the more the "
                    "coupon-free note is worth.",
                    f"2. Elle évalue la note **sans aucun coupon**{NNBSP}: une "
                    "obligation qui rend 100, moins le put down-and-in que "
                    "l’investisseur lui vend. Plus la barrière est basse, moins ce put "
                    "vaut, et plus la note sans coupon vaut cher.",
                ),
                t(
                    "3. The coupon fills the gap between the two amounts. A smaller gap "
                    "gives a smaller coupon.",
                    "3. Le coupon comble l’écart entre les deux montants. Un écart plus "
                    "petit donne un coupon plus petit.",
                ),
            ]
        ),
    ]


_LATEX_EN = (
    r"c^\star(B) = \frac{\overbrace{N\,(1-m)}^{\text{target value}}"
    r" - \overbrace{V_0(B)}^{\text{note without coupon}}}"
    r"{\underbrace{A(B)}_{\text{value of 1 point of coupon}}}"
)
_LATEX_FR = (
    r"c^\star(B) = \frac{\overbrace{N\,(1-m)}^{\text{valeur visée}}"
    r" - \overbrace{V_0(B)}^{\text{note sans coupon}}}"
    r"{\underbrace{A(B)}_{\text{valeur d’un point de coupon}}}"
)


def barrier_coupon_markdown(surf: DesignSurface) -> tuple[str, str, str]:
    """Text before the formula, the LaTeX formula, and the text after it."""
    if surf.kind == "phoenix":
        margin = surf.target_margin
    else:  # the margin is the y axis of the Reverse Convertible surface
        margin = (surf.current_y or 100.0 * surf.target_margin) / 100.0
    spread_bp = 1e4 * surf.funding_spread
    before = "\n\n".join(_paradox_and_insurance() + _three_steps(margin))
    after = [
        t(
            "Here B is the barrier, N the notional, m the target margin, and A(B) the "
            "value today of all the future coupons of 1 point a year. When B goes down, "
            "V₀(B) goes up and the numerator shrinks: c* goes down.",
            "Ici B est la barrière, N le nominal, m la marge visée, et A(B) la valeur "
            "aujourd’hui de tous les coupons futurs d’un point par an. Quand B baisse, "
            f"V₀(B) monte et le numérateur rétrécit{NNBSP}: c* baisse.",
        ),
        t(
            f"**Why {quote('funded')}?** The coupon is not a gift from the bank. It is "
            "paid by the premium of the put the investor sells, plus the funding "
            "benefit of the issuer (it discounts the note at its own borrowing rate, "
            f"the risk-free rate plus {num(spread_bp, 0)} bp), minus its margin.",
            f"**Pourquoi {quote('financé')}{NNBSP}?** Le coupon n’est pas un cadeau de "
            "la banque. Il est payé par la prime du put que l’investisseur vend, plus "
            "l’avantage de financement de l’émetteur (il actualise la note à son "
            f"propre taux d’emprunt, le taux sans risque plus {num(spread_bp, 0)} pb), "
            "moins sa marge.",
        ),
    ]
    example = surface_example(surf)
    if example:
        after.append(example)
    return before, t(_LATEX_EN, _LATEX_FR), "\n\n".join(after)


def render_barrier_coupon_box(surf: DesignSurface) -> None:
    """Collapsed explanation under the structuring surface (barrier notes only)."""
    if surf.kind not in ("phoenix", "reverse_convertible"):
        return
    before, latex, after = barrier_coupon_markdown(surf)
    with st.expander(barrier_coupon_label(), expanded=False):
        st.markdown(before)
        st.latex(latex)
        st.markdown(after)
    logger.debug("barrier coupon box drawn for %s", surf.kind)

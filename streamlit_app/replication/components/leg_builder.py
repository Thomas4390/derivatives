"""
Hand-built hedge: the vanilla leg builder of the « Couvrir » panel
==================================================================

The student adds calls and puts of the quote grid (« ➕ Call », « ➕ Put ») or
a whole strategy (« Ajouter une stratégie »), sets type, side (Achat or
Vente), strike, expiry and a positive quantity, and watches the residual
buckets of the « Couvrir » tab move. « Partir de l’optimiseur » loads the
optimiser's book as a starting point. The pattern follows the strategy builder
of the ``options_greeks`` app (strategy menu, Long/Short selector, one
collapsible position card per leg with its price, delta and vega, delete
button), cut to listed vanillas.

Strategies (``STRATEGIES``) keep the names and the leg logic of
``options_greeks/config/strategies.py`` where they exist. Risk reversal is not
there: here it sells the put and buys the call. The strikes sit on the quote
grid, by index rather than by strike factor (the grid steps 10 % of the spot):
the put at the KI barrier, the straddle at the money, the strangle, collar and
risk reversal one grid step on each side. The expiry is the last quoted one
within the note's life.

The legs live in ``st.session_state[LEGS_KEY]`` as small dicts with a unique
``uid``, a ``buy`` flag and a positive ``quantity``. Each widget is keyed by
that ``uid``, so deleting a leg never shifts the values of the others. The
legs leave the builder as ``ManualLeg`` with a signed quantity, the desk's
(> 0 = achat).

Author: Thomas Vaudescal
Created: 2026
"""

from __future__ import annotations

from collections.abc import Callable, Sequence

import numpy as np
import streamlit as st

from backend.hedging import HedgePortfolio
from backend.hedging.backtest import vanilla_deltas
from backend.market.synthetic import SyntheticMarket
from backend.utils.math import bs_price, bs_vega
from streamlit_app.replication.components.format import (
    NNBSP,
    fr_num,
    fr_signed,
    fr_trim,
)
from streamlit_app.replication.components.sidebar import panel_note
from streamlit_app.replication.services.backtest import ManualLeg, manual_hedge
from streamlit_app.replication.services.pricing import calibrate_models
from streamlit_app.replication.services.resources import get_market
from streamlit_app.replication.services.sensitivities import Sensitivities
from streamlit_app.replication.services.state import fingerprint
from streamlit_app.replication.services.termsheet import TermSheet

__all__ = [
    "LEGS_KEY",
    "MAX_LEGS",
    "SEED_KEY",
    "STRATEGIES",
    "LegQuote",
    "is_tradeable_quote",
    "leg_builder",
    "leg_quote",
    "legs_from_portfolio",
    "set_legs",
    "strategy_legs",
    "tradeable_strike_indices",
]

LEGS_KEY = "hedge_manual_legs"
SEED_KEY = "hedge_manual_seed"
_NEXT_KEY = "hedge_manual_next_uid"
_NEUTRAL_KEY = "hedge_manual_neutral"
_UNDERLYING_KEY = "hedge_manual_underlying"
MAX_LEGS = 12
DEFAULT_QUANTITY = 0.1
_TYPES = ("Call", "Put")
_SIDES = ("Achat", "Vente")
_WIDGETS = ("type", "side", "strike", "maturity", "quantity", "card")
_TOL = 1e-12
_PER_POINT = 0.01  # buckets per 1.00 of vol, shown per vol point

# Unit price (% of the nominal), delta and vega per vol point of a listed vanilla.
LegQuote = Callable[[ManualLeg], tuple[float, float, float]]

STRATEGIES: dict[str, str] = {
    "put": "Put",
    "bear_put_spread": "Put spread",
    "long_strangle": "Strangle",
    "long_straddle": "Straddle",
    "collar": "Collar",
    "risk_reversal": "Risk reversal",
}
_STRATEGY_HELP = (
    "Strikes de la grille cotée. Put\u202f: à la barrière KI. Put spread\u202f: achat à la "
    "monnaie, vente à la barrière. Straddle\u202f: à la monnaie. Strangle, collar et "
    "risk reversal\u202f: un pas de grille de part et d’autre de la monnaie. Échéance\u202f: "
    "la dernière cotée avant celle de la note. «\u00a0Vente\u00a0» inverse chaque jambe."
)


def is_tradeable_quote(
    market: SyntheticMarket,
    is_call: bool,
    strike_idx: int,
    maturity_idx: int,
) -> bool:
    """True when the quoted mid exceeds its half bid-ask spread (positive bid).

    Matches the tradeability filter of ``backend.hedging.optimizer.hedge_universe``
    so deep OTM quotes with negative bids are excluded in manual mode too.
    """
    price = float(
        bs_price(
            market.spot,
            float(market.strikes[strike_idx]),
            float(market.maturities[maturity_idx]),
            market.rate,
            float(market.ivs[maturity_idx, strike_idx]),
            bool(is_call),
            market.dividend_yield,
        )
    )
    return price > float(market.half_spread[maturity_idx, strike_idx])


def tradeable_strike_indices(
    market: SyntheticMarket,
    is_call: bool,
    maturity_idx: int,
) -> list[int]:
    """Strike indices of ``market`` with positive bid for ``(is_call, maturity_idx)``."""
    return [
        j
        for j in range(int(np.asarray(market.strikes).size))
        if is_tradeable_quote(market, is_call, j, maturity_idx)
    ]


def _nearest_tradeable(
    market: SyntheticMarket,
    is_call: bool,
    strike_idx: int,
    maturity_idx: int,
) -> int:
    """``strike_idx`` if tradeable, else the nearest tradeable strike at that expiry."""
    if is_tradeable_quote(market, is_call, strike_idx, maturity_idx):
        return int(strike_idx)
    opts = tradeable_strike_indices(market, is_call, maturity_idx)
    if not opts:
        return int(strike_idx)
    return min(opts, key=lambda j: abs(j - strike_idx))


def strategy_legs(
    name: str,
    buy: bool,
    quantity: float,
    market: SyntheticMarket,
    ki_barrier: float,
    maturity_idx: int,
) -> tuple[ManualLeg, ...]:
    """The legs of strategy ``name`` (``STRATEGIES``) on the quote grid.

    ``ki_barrier`` is a fraction of the spot, 0 without barrier (then the low
    strike is one grid step below the money). ``buy`` False sells every leg.
    Untradeable deep OTM strikes (negative bid) snap to the nearest tradeable
    strike at ``maturity_idx``.
    """
    strikes = np.asarray(market.strikes, dtype=np.float64)
    spot = float(market.spot)
    atm = int(np.argmin(np.abs(strikes - spot)))
    down, up = max(atm - 1, 0), min(atm + 1, strikes.size - 1)
    low = down
    if ki_barrier > 0.0:
        low = min(int(np.argmin(np.abs(strikes - ki_barrier * spot))), down)
    low_put = _nearest_tradeable(market, False, low, maturity_idx)
    down_put = _nearest_tradeable(market, False, down, maturity_idx)
    up_call = _nearest_tradeable(market, True, up, maturity_idx)
    # (is_call, strike index, sign) per leg, the long version of the strategy.
    templates: dict[str, tuple[tuple[bool, int, float], ...]] = {
        "put": ((False, low_put, 1.0),),
        "bear_put_spread": ((False, atm, 1.0), (False, low_put, -1.0)),
        "long_strangle": ((False, down_put, 1.0), (True, up_call, 1.0)),
        "long_straddle": ((True, atm, 1.0), (False, atm, 1.0)),
        "collar": ((False, down_put, 1.0), (True, up_call, -1.0)),
        "risk_reversal": ((False, down_put, -1.0), (True, up_call, 1.0)),
    }
    side = 1.0 if buy else -1.0
    return tuple(
        ManualLeg(is_call, j, maturity_idx, side * sign * float(quantity))
        for is_call, j, sign in templates[name]
    )


@st.cache_data(show_spinner=False, max_entries=256)
def _unit_quote(
    key: str,
    _ts: TermSheet,
    _sens: Sensitivities,
    model: str,
    is_call: bool,
    strike_idx: int,
    maturity_idx: int,
) -> tuple[float, float, float]:
    """Unit mid price (% of nominal), delta (% / pt) and vega (% / pt) of one quote.

    Under GBM, price, delta and vega are all evaluated at the quote's implied
    volatility ``market.ivs[maturity_idx, strike_idx]`` so the three figures on
    the leg card share one consistent volatility. Under the smile models, delta
    uses ``vanilla_deltas`` and vega is the sum of the model's bucket vegas.
    """
    del key
    market = get_market()
    leg = ManualLeg(is_call, strike_idx, maturity_idx, 1.0)
    hp = manual_hedge(_ts, market, model, (leg,), neutralize_delta=False, sens=_sens)
    inst = hp.instruments[0]
    m = calibrate_models(market, _ts.maturity)[model]
    delta_raw = float(vanilla_deltas((inst,), market, m)[0])
    if model == "GBM":
        iv_quoted = float(market.ivs[maturity_idx, strike_idx])
        vega_raw = float(
            bs_vega(
                market.spot,
                inst.strike,
                inst.maturity,
                market.rate,
                iv_quoted,
                market.dividend_yield,
            )
        )
    else:
        target = np.asarray(_sens.bucket_vega, dtype=np.float64).ravel()
        vega_raw = _PER_POINT * float(np.sum(target - np.ravel(hp.residual_buckets)))
    scale = 100.0 / float(_ts.notional)
    delta_pct = scale * (float(market.spot) / 100.0) * delta_raw
    return scale * float(inst.price), delta_pct, scale * vega_raw


def leg_quote(ts: TermSheet, model: str, sens: Sensitivities) -> LegQuote:
    """The quote of the leg cards, under the measured note and its model."""
    key = fingerprint(ts, model, sens.bucket_vega)

    def quote(leg: ManualLeg) -> tuple[float, float, float]:
        return _unit_quote(
            key, ts, sens, model, leg.is_call, leg.strike_idx, leg.maturity_idx
        )

    return quote


def _widget(uid: int, name: str) -> str:
    return f"hedge_leg_{uid}_{name}"


def _new_uid() -> int:
    uid = int(st.session_state.get(_NEXT_KEY, 0))
    st.session_state[_NEXT_KEY] = uid + 1
    return uid


def _leg_dict(leg: ManualLeg, is_open: bool = False) -> dict:
    return {
        "uid": _new_uid(),
        "is_call": bool(leg.is_call),
        "buy": leg.quantity >= 0.0,
        "strike_idx": int(leg.strike_idx),
        "maturity_idx": int(leg.maturity_idx),
        "quantity": round(abs(float(leg.quantity)), 4),
        "open": is_open,
    }


def _add(is_call: bool, strike_idx: int, maturity_idx: int) -> None:
    legs = st.session_state.setdefault(LEGS_KEY, [])
    if len(legs) < MAX_LEGS:
        leg = ManualLeg(is_call, strike_idx, maturity_idx, DEFAULT_QUANTITY)
        legs.append(_leg_dict(leg, is_open=True))


def _add_strategy(
    market: SyntheticMarket, ki_barrier: float, maturity_idx: int
) -> None:
    """« Ajouter la stratégie »: the legs of the strategy picked in the menu."""
    name = st.session_state.get("hedge_strategy", next(iter(STRATEGIES)))
    buy = st.session_state.get("hedge_strategy_side", _SIDES[0]) == _SIDES[0]
    new = strategy_legs(name, buy, DEFAULT_QUANTITY, market, ki_barrier, maturity_idx)
    legs = st.session_state.setdefault(LEGS_KEY, [])
    if len(legs) + len(new) <= MAX_LEGS:
        legs.extend(_leg_dict(leg) for leg in new)


def _delete(uid: int) -> None:
    st.session_state[LEGS_KEY] = [
        leg for leg in st.session_state.get(LEGS_KEY, []) if leg["uid"] != uid
    ]
    for name in _WIDGETS:
        st.session_state.pop(_widget(uid, name), None)


def _clear_legs() -> None:
    """Remove every leg from the hand-built basket."""
    set_legs(())


def set_legs(legs: Sequence[ManualLeg]) -> None:
    """Replace every leg (used by « Partir de l’optimiseur »)."""
    for leg in st.session_state.get(LEGS_KEY, []):
        for name in _WIDGETS:
            st.session_state.pop(_widget(leg["uid"], name), None)
    st.session_state[LEGS_KEY] = [_leg_dict(leg) for leg in legs[:MAX_LEGS]]


def legs_from_portfolio(
    hp: HedgePortfolio, market: SyntheticMarket
) -> tuple[ManualLeg, ...]:
    """The optimiser's options as hand-built legs (nearest grid cell)."""
    strikes, mats = np.asarray(market.strikes), np.asarray(market.maturities)
    return tuple(
        ManualLeg(
            is_call=inst.is_call,
            strike_idx=int(np.argmin(np.abs(strikes - inst.strike))),
            maturity_idx=int(np.argmin(np.abs(mats - inst.maturity))),
            quantity=float(q),
        )
        for inst, q in zip(hp.instruments, hp.quantities, strict=True)
    )


def _card_label(
    keys: dict[str, str],
    strike_labels: list[str],
    maturity_labels: dict[int, str],
    position_rank: int,
) -> str:
    """Header of a collapsed card: side, quantity, type, strike, expiry and rank."""
    ss = st.session_state
    years = maturity_labels[ss[keys["maturity"]]]
    unit = "an" if float(years.replace(",", ".")) < 2 else "ans"  # as fr_years
    return (
        f"{ss[keys['side']]} {fr_trim(float(ss[keys['quantity']]), 3)} "
        f"{ss[keys['type']]} · K {strike_labels[ss[keys['strike']]]}{NNBSP}% · "
        f"T {years} {unit} · #{position_rank}"
    )


def _quote_note(quote: LegQuote, leg: ManualLeg) -> None:
    """Price, delta and vega of the leg, for the desk that holds it."""
    price, delta, vega = quote(leg)
    q = leg.quantity
    panel_note(
        f"Prix {fr_num(price, 2)}{NNBSP}% · delta {fr_signed(q * delta, 3)} · "
        f"vega {fr_signed(q * vega, 3)}{NNBSP}%/pt"
    )


def _leg_card(
    leg: dict,
    market: SyntheticMarket,
    strike_labels: list[str],
    maturity_options: list[int],
    maturity_labels: dict[int, str],
    quote: LegQuote | None,
    position_rank: int,
) -> ManualLeg:
    uid = leg["uid"]
    keys = {name: _widget(uid, name) for name in _WIDGETS}
    # Seed the widgets once, pull an expiry inside a shorter note, and exclude
    # untradeable deep OTM strikes (half_spread >= mid).
    st.session_state.setdefault(
        keys["type"], _TYPES[0] if leg["is_call"] else _TYPES[1]
    )
    st.session_state.setdefault(
        keys["side"], _SIDES[0] if leg.get("buy", True) else _SIDES[1]
    )
    st.session_state.setdefault(keys["quantity"], float(leg["quantity"]))
    if (
        st.session_state.get(keys["maturity"], leg["maturity_idx"])
        not in maturity_options
    ):
        st.session_state[keys["maturity"]] = maturity_options[-1]
    st.session_state.setdefault(keys["maturity"], leg["maturity_idx"])

    cur_is_call = st.session_state[keys["type"]] == "Call"
    cur_mat = int(st.session_state[keys["maturity"]])
    strike_options = tradeable_strike_indices(market, cur_is_call, cur_mat) or list(
        range(len(strike_labels))
    )
    cur_strike = int(st.session_state.get(keys["strike"], leg["strike_idx"]))
    if cur_strike not in strike_options:
        st.session_state[keys["strike"]] = min(
            strike_options, key=lambda j: abs(j - cur_strike)
        )
    st.session_state.setdefault(keys["strike"], cur_strike)

    label = _card_label(keys, strike_labels, maturity_labels, position_rank)
    with st.expander(label, expanded=bool(leg.get("open")), key=keys["card"]):
        c_type, c_side = st.columns(2, vertical_alignment="bottom")
        kind = c_type.selectbox("Type", _TYPES, key=keys["type"])
        side = c_side.selectbox(
            "Sens",
            _SIDES,
            key=keys["side"],
            help="Achat ou vente par le desk, qui a vendu la note.",
        )
        c_strike, c_mat = st.columns(2, vertical_alignment="bottom")
        strike_idx = c_strike.selectbox(
            "K (% spot)",
            strike_options,
            format_func=strike_labels.__getitem__,
            key=keys["strike"],
            help="Seules les cotations négociables (demi-fourchette < prix mid) "
            "sont proposées.",
        )
        maturity_idx = c_mat.selectbox(
            "T (ans)",
            maturity_options,
            format_func=maturity_labels.__getitem__,
            key=keys["maturity"],
        )
        c_q, c_del = st.columns([3, 1], vertical_alignment="bottom")
        cur_qty = float(st.session_state.get(keys["quantity"], leg["quantity"]))
        qty_max = max(50.0, float(int(cur_qty) + 2))
        quantity = c_q.number_input(
            "Quantité",
            min_value=0.0,
            max_value=qty_max,
            step=0.05,
            format="%.3f",
            key=keys["quantity"],
            help="Nombre d’options par note de nominal 100. Le sens dit achat "
            "ou vente.",
        )
        c_del.button(
            "✕",
            key=_widget(uid, "delete"),
            on_click=_delete,
            args=(uid,),
            help="Retirer cette jambe.",
            width="stretch",
        )
        is_call_sel = kind == "Call"
        mat_sel = int(maturity_idx)
        strike_sel = _nearest_tradeable(market, is_call_sel, int(strike_idx), mat_sel)
        if strike_sel != int(strike_idx):
            panel_note(
                f"Cotation K = {strike_labels[int(strike_idx)]}{NNBSP}% non "
                "négociable (bid ≤ 0), ajustée sur "
                f"K = {strike_labels[strike_sel]}{NNBSP}%."
            )
        buy = side == _SIDES[0]
        out = ManualLeg(
            is_call_sel,
            strike_sel,
            mat_sel,
            (1.0 if buy else -1.0) * float(quantity),
        )
        if quote is not None:
            _quote_note(quote, out)
    leg.update(
        is_call=is_call_sel,
        buy=buy,
        strike_idx=strike_sel,
        maturity_idx=mat_sel,
        quantity=float(quantity),
    )
    return out


def _strategy_menu(
    market: SyntheticMarket, ki_barrier: float, maturity_idx: int, n_legs: int
) -> None:
    """« Ajouter une stratégie »: a strategy, a side, one primary CTA."""
    c_name, c_side = st.columns([3, 2], vertical_alignment="bottom")
    name = c_name.selectbox(
        "Ajouter une stratégie",
        list(STRATEGIES),
        format_func=STRATEGIES.__getitem__,
        key="hedge_strategy",
        help=_STRATEGY_HELP,
    )
    c_side.selectbox("Sens", _SIDES, key="hedge_strategy_side")
    size = len(strategy_legs(name, True, 1.0, market, ki_barrier, maturity_idx))
    st.button(
        "+ Ajouter la stratégie",
        key="hedge_add_strategy",
        type="primary",
        on_click=_add_strategy,
        args=(market, ki_barrier, maturity_idx),
        disabled=n_legs + size > MAX_LEGS,
        width="stretch",
    )


def leg_builder(
    market: SyntheticMarket,
    maturity: float | None,
    ki_barrier: float = 0.0,
    quote: LegQuote | None = None,
) -> tuple[tuple[ManualLeg, ...], bool, float]:
    """Draw the builder in the current container (the « Couvrir » panel).

    Returns the legs, whether the underlying neutralises the delta, and the
    underlying quantity entered by hand (used when it does not). Without a
    term sheet (``maturity`` None) only a hint is drawn. ``ki_barrier`` (a
    fraction of the spot, 0 without barrier) places the strategies' low strike.
    ``quote`` prices a leg for its card, per unit.
    """
    if maturity is None:
        panel_note("Les jambes se construisent une fois la note mesurée.")
        return (), True, 0.0
    legs = st.session_state.setdefault(LEGS_KEY, [])
    spot = float(market.spot)
    strike_labels = [fr_num(100.0 * k / spot, 0) for k in market.strikes]
    mats = np.asarray(market.maturities)
    maturity_options = [i for i, T in enumerate(mats) if T <= maturity + _TOL]
    if not maturity_options:
        with st.container(key="rep_hedge_cfg_builder"):
            panel_note(
                "Aucune option cotée n’expire avant la maturité de la note "
                f"({fr_trim(float(maturity), 2)} an). Couvrez uniquement avec "
                "le sous-jacent ci-dessous."
            )
        with st.container(key="rep_hedge_cfg_delta"):
            st.markdown(
                '<div class="rep-cfg-head">'
                '<span class="rep-cfg-title">Sous-jacent et delta</span>'
                "</div>",
                unsafe_allow_html=True,
            )
            neutral = st.toggle(
                "Sous-jacent neutralise le delta",
                value=True,
                key=_NEUTRAL_KEY,
                help="Le sous-jacent prend le delta de la note laissé par les options.",
            )
            underlying = 0.0
            if not neutral:
                underlying = st.number_input(
                    "Sous-jacent (unités)",
                    min_value=-5.0,
                    max_value=5.0,
                    step=0.05,
                    format="%.3f",
                    key=_UNDERLYING_KEY,
                )
        return (), bool(neutral), float(underlying)
    maturity_labels = {i: fr_trim(float(mats[i]), 2) for i in maturity_options}
    atm = int(np.argmin(np.abs(np.asarray(market.strikes) - spot)))
    n_legs = len(legs)
    full = n_legs >= MAX_LEGS

    with st.container(key="rep_hedge_cfg_builder"):
        st.markdown(
            '<div class="rep-cfg-head">'
            '<span class="rep-cfg-title">Jambes de la couverture</span>'
            f'<span class="rep-cfg-badge">{n_legs} / {MAX_LEGS}</span>'
            "</div>",
            unsafe_allow_html=True,
        )
        c_call, c_put = st.columns(2, vertical_alignment="bottom")
        c_call.button(
            "+ Call",
            key="hedge_add_call",
            on_click=_add,
            args=(True, atm, maturity_options[-1]),
            disabled=full,
            help="Ajoute un call à la monnaie à l’échéance maximale cotée.",
            width="stretch",
        )
        c_put.button(
            "+ Put",
            key="hedge_add_put",
            on_click=_add,
            args=(False, atm, maturity_options[-1]),
            disabled=full,
            help="Ajoute un put à la monnaie à l’échéance maximale cotée.",
            width="stretch",
        )
        st.markdown('<div class="rep-cfg-divider"></div>', unsafe_allow_html=True)
        _strategy_menu(market, ki_barrier, maturity_options[-1], n_legs)
        st.markdown('<div class="rep-cfg-divider"></div>', unsafe_allow_html=True)
        c_seed, c_clear = st.columns([2.2, 1], vertical_alignment="bottom")
        c_seed.button(
            "↺ Partir de l’optimiseur",
            key="hedge_seed_from_optimiser",
            on_click=lambda: st.session_state.__setitem__(SEED_KEY, True),
            help="Charge les options de l’appariement des buckets, aux réglages "
            "de l’optimiseur, pour les modifier ensuite.",
            width="stretch",
        )
        c_clear.button(
            "Vider",
            key="hedge_clear_legs",
            on_click=_clear_legs,
            disabled=n_legs == 0,
            help="Retire toutes les options du panier.",
            width="stretch",
        )
        out = tuple(
            _leg_card(
                leg,
                market,
                strike_labels,
                maturity_options,
                maturity_labels,
                quote,
                rank,
            )
            for rank, leg in enumerate(list(legs), start=1)
        )
        if out and quote is not None:
            panel_note(
                "Delta et vega de chaque jambe pour le desk (quantité signée × valeur "
                "unitaire). Prix unitaire au mid en\u202f% du nominal. Sous GBM, prix, "
                "delta et vega utilisent la même vol implicite cotée."
            )
        if not out:
            panel_note("Aucune jambe\u202f: ajoutez un call, un put ou une stratégie.")

    with st.container(key="rep_hedge_cfg_delta"):
        st.markdown(
            '<div class="rep-cfg-head">'
            '<span class="rep-cfg-title">Sous-jacent et delta</span>'
            "</div>",
            unsafe_allow_html=True,
        )
        neutral = st.toggle(
            "Sous-jacent neutralise le delta",
            value=True,
            key=_NEUTRAL_KEY,
            help="Le sous-jacent prend le delta de la note laissé par les options.",
        )
        underlying = 0.0
        if not neutral:
            underlying = st.number_input(
                "Sous-jacent (unités)",
                min_value=-5.0,
                max_value=5.0,
                step=0.05,
                format="%.3f",
                key=_UNDERLYING_KEY,
            )
    return out, bool(neutral), float(underlying)

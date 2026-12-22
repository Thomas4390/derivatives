"""
Structured Products Package
============================

Structured financial products: Autocallables, Capital Protected Notes,
Reverse Convertibles, Phoenix, Shark Notes, Twin Win, Snowball, Cliquet,
Asian, Lookback, and Range Accrual Notes.

Re-exports all 19 :class:`ProductComponent` building blocks and all 11
:class:`StructuredProduct` assemblies.

Author: Thomas Vaudescal
Created: 2026
"""

from __future__ import annotations

from backend.instruments.structured.components import (
    AutocallTrigger,
    AverageParticipation,
    BondFloor,
    BonusDigital,
    CMIConditionalCoupon,
    CliquetParticipation,
    ConditionalCoupon,
    FixedCoupon,
    GearedKnockInPut,
    KnockInPut,
    KnockOutParticipation,
    LookbackParticipation,
    MaturityBarrierKnockInPut,
    RangeAccrualCoupon,
    SnowballCoupon,
    TwinWinParticipation,
    TwoStepBonus,
    UpsideParticipation,
    VariableIncomeCoupon,
)
from backend.instruments.structured.products import (
    AsianNote,
    Autocallable,
    CapitalProtectedNote,
    CliquetNote,
    LookbackNote,
    PhoenixAutocallable,
    RangeAccrualNote,
    ReverseConvertible,
    SharkNote,
    SnowballAutocallable,
    TwinWin,
)

__all__ = [
    # Components (19)
    "AutocallTrigger",
    "AverageParticipation",
    "BondFloor",
    "BonusDigital",
    "CMIConditionalCoupon",
    "CliquetParticipation",
    "ConditionalCoupon",
    "FixedCoupon",
    "GearedKnockInPut",
    "KnockInPut",
    "KnockOutParticipation",
    "LookbackParticipation",
    "MaturityBarrierKnockInPut",
    "RangeAccrualCoupon",
    "SnowballCoupon",
    "TwinWinParticipation",
    "TwoStepBonus",
    "UpsideParticipation",
    "VariableIncomeCoupon",
    # Products (11)
    "AsianNote",
    "Autocallable",
    "CapitalProtectedNote",
    "CliquetNote",
    "LookbackNote",
    "PhoenixAutocallable",
    "RangeAccrualNote",
    "ReverseConvertible",
    "SharkNote",
    "SnowballAutocallable",
    "TwinWin",
]

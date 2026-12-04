"""Domain-grounded asymmetric risk configuration for concrete bridge inspection (MCDS 9-class taxonomy)."""

from __future__ import annotations

from phdsim.decision.risk import RiskConfig

BRIDGE_CLASSES: tuple[str, ...] = (
    "NoDefect",
    "Efflorescence",
    "Scaling",
    "General",
    "RustStaining",
    "Cracks",
    "Spalling",
    "Spalling_ExposedReinforcement",
    "Spalling_ExposedReinforcement_RustStaining",
)

TIER_NOMINAL: tuple[str, ...] = ("NoDefect",)
TIER_COSMETIC: tuple[str, ...] = ("Efflorescence", "Scaling", "General")
TIER_MODERATE: tuple[str, ...] = ("RustStaining", "Cracks")
TIER_CRITICAL: tuple[str, ...] = (
    "Spalling",
    "Spalling_ExposedReinforcement",
    "Spalling_ExposedReinforcement_RustStaining",
)
STRUCTURAL_CLASSES: frozenset[str] = frozenset(TIER_MODERATE) | frozenset(TIER_CRITICAL)


def bridge_risk_config(escalation_cost: float = 1.5) -> RiskConfig:
    """Build asymmetric bridge inspection RiskConfig grounded in structural safety & NDT cost.

    - Missed critical structural damage (Spalling / Exposed Rebar -> NoDefect/Cosmetic): 20.0 (critical miss)
    - Missed moderate structural damage (Cracks / RustStaining -> NoDefect/Cosmetic): 10.0 (critical miss)
    - Critical downgraded to moderate: 4.0
    - False structural alarm (NoDefect/Cosmetic -> unnecessary MOOG lift / NDT crew): 4.0
    - Missed cosmetic defect as NoDefect: 1.5
    - False cosmetic alarm on NoDefect: 1.5
    - Same-tier confusion: 1.0
    """
    penalties: list[tuple[str, str, float]] = []

    for t_cls in TIER_CRITICAL:
        for p_cls in (*TIER_NOMINAL, *TIER_COSMETIC):
            penalties.append((t_cls, p_cls, 20.0))
        for p_cls in TIER_MODERATE:
            penalties.append((t_cls, p_cls, 4.0))

    for t_cls in TIER_MODERATE:
        for p_cls in (*TIER_NOMINAL, *TIER_COSMETIC):
            penalties.append((t_cls, p_cls, 10.0))
        for p_cls in TIER_CRITICAL:
            penalties.append((t_cls, p_cls, 2.0))

    for t_cls in TIER_COSMETIC:
        penalties.append((t_cls, "NoDefect", 1.5))

    for t_cls in (*TIER_NOMINAL, *TIER_COSMETIC):
        for p_cls in (*TIER_MODERATE, *TIER_CRITICAL):
            penalties.append((t_cls, p_cls, 4.0))

    for p_cls in TIER_COSMETIC:
        penalties.append(("NoDefect", p_cls, 1.5))

    return RiskConfig.from_penalties(
        BRIDGE_CLASSES,
        default_error_cost=1.0,
        escalation_cost=escalation_cost,
        critical_loss_threshold=10.0,
        penalties=penalties,
    )

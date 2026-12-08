"""Domain-grounded asymmetric O&M risk configuration for Solar PV inspection (Raptor Maps 12-class taxonomy)."""

from __future__ import annotations

from phdsim.decision.risk import RiskConfig

PV_CLASSES: tuple[str, ...] = (
    "No-Anomaly",
    "Vegetation",
    "Shadowing",
    "Soiling",
    "Cell",
    "Diode",
    "Hot-Spot",
    "Cell-Multi",
    "Cracking",
    "Offline-Module",
    "Hot-Spot-Multi",
    "Diode-Multi",
)

TIER_NOMINAL: tuple[str, ...] = ("No-Anomaly",)
TIER_ENVIRONMENTAL: tuple[str, ...] = ("Vegetation", "Shadowing", "Soiling")
TIER_ELECTRICAL_MOD: tuple[str, ...] = ("Cell", "Diode", "Hot-Spot")
TIER_ELECTRICAL_CRIT: tuple[str, ...] = (
    "Cell-Multi",
    "Cracking",
    "Offline-Module",
    "Hot-Spot-Multi",
    "Diode-Multi",
)
ELECTRICAL_CLASSES: frozenset[str] = frozenset(TIER_ELECTRICAL_MOD) | frozenset(TIER_ELECTRICAL_CRIT)


def pv_risk_config(
    escalation_cost: float = 1.5,
    *,
    miss_severe_loss: float = 15.0,
    miss_moderate_loss: float = 10.0,
) -> RiskConfig:
    """Build an asymmetric PV O&M RiskConfig grounded in IEC TS 62446-3 fault severity.

    Cost units represent normalized O&M risk (1.0 ~ minor same-tier confusion):
    - Missed severe electrical/structural fault auto-closed as nominal/env: 15.0 (critical miss)
    - Missed moderate electrical fault auto-closed as nominal/env: 10.0 (critical miss)
    - Severe electrical fault downgraded to moderate electrical: 3.0
    - False electrical alarm (nominal/env -> electrician dispatch): 4.0
    - Missed environmental issue as nominal: 2.0
    - False environmental alarm on healthy panel: 1.5
    - Same-tier fine-grained confusion: 1.0
    """
    penalties: list[tuple[str, str, float]] = []

    for t_cls in TIER_ELECTRICAL_CRIT:
        for p_cls in (*TIER_NOMINAL, *TIER_ENVIRONMENTAL):
            penalties.append((t_cls, p_cls, float(miss_severe_loss)))
        for p_cls in TIER_ELECTRICAL_MOD:
            penalties.append((t_cls, p_cls, 3.0))

    for t_cls in TIER_ELECTRICAL_MOD:
        for p_cls in (*TIER_NOMINAL, *TIER_ENVIRONMENTAL):
            penalties.append((t_cls, p_cls, float(miss_moderate_loss)))
        for p_cls in TIER_ELECTRICAL_CRIT:
            penalties.append((t_cls, p_cls, 1.5))

    for t_cls in TIER_ENVIRONMENTAL:
        penalties.append((t_cls, "No-Anomaly", 2.0))

    for t_cls in (*TIER_NOMINAL, *TIER_ENVIRONMENTAL):
        for p_cls in (*TIER_ELECTRICAL_MOD, *TIER_ELECTRICAL_CRIT):
            penalties.append((t_cls, p_cls, 4.0))

    for p_cls in TIER_ENVIRONMENTAL:
        penalties.append(("No-Anomaly", p_cls, 1.5))

    return RiskConfig.from_penalties(
        PV_CLASSES,
        default_error_cost=1.0,
        escalation_cost=escalation_cost,
        critical_loss_threshold=min(10.0, float(miss_moderate_loss)),
        penalties=penalties,
    )

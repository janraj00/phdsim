"""Natural-language mission prompt -> structured SCOUT MissionSetup compiler.

Translates a short Polish or English operator prompt (mission objective, critical
targets, available sensors/agents, budget) into an explicit domain profile,
class severity tiers, and a ``phdsim.decision.risk.RiskConfig`` without requiring
external API keys.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Literal

from phdsim.decision.risk import RiskConfig
from phdsim.experiments.bridges.bridge_risk import (
    BRIDGE_CLASSES,
    TIER_COSMETIC as BRIDGE_COSMETIC,
    TIER_CRITICAL as BRIDGE_CRITICAL,
    TIER_MODERATE as BRIDGE_MODERATE,
    bridge_risk_config,
)
from phdsim.experiments.pv.pv_risk import (
    PV_CLASSES,
    TIER_ELECTRICAL_CRIT as PV_CRIT,
    TIER_ELECTRICAL_MOD as PV_MOD,
    TIER_ENVIRONMENTAL as PV_ENV,
    pv_risk_config,
)

DomainId = Literal["bridges", "pv", "terrain"]
TERRAIN_CLASSES: tuple[str, ...] = ("exposed_soil", "low_vegetation", "rock")


@dataclass(frozen=True)
class AgentSpec:
    id: str
    role: str
    modality: str
    cost_per_target: float
    speed_mps: float


@dataclass(frozen=True)
class MissionSetup:
    prompt: str
    domain: DomainId
    title: str
    classes: tuple[str, ...]
    critical_classes: tuple[str, ...]
    moderate_classes: tuple[str, ...]
    benign_classes: tuple[str, ...]
    agents: tuple[AgentSpec, ...]
    escalation_cost: float
    critical_miss_cost: float
    false_alarm_cost: float
    rescan_budget_pct: int
    calibration_enabled: bool
    temperature: float
    notes: tuple[str, ...]

    def to_risk_config(self) -> RiskConfig:
        if self.domain == "bridges":
            base = bridge_risk_config(escalation_cost=self.escalation_cost)
            return _scale_domain_risk(
                base,
                critical_classes=self.critical_classes,
                moderate_classes=self.moderate_classes,
                benign_classes=self.benign_classes,
                critical_miss_cost=self.critical_miss_cost,
                false_alarm_cost=self.false_alarm_cost,
                escalation_cost=self.escalation_cost,
            )
        if self.domain == "pv":
            base = pv_risk_config(escalation_cost=self.escalation_cost)
            return _scale_domain_risk(
                base,
                critical_classes=self.critical_classes,
                moderate_classes=self.moderate_classes,
                benign_classes=self.benign_classes,
                critical_miss_cost=self.critical_miss_cost,
                false_alarm_cost=self.false_alarm_cost,
                escalation_cost=self.escalation_cost,
            )
        # Terrain (2x UAV RGB + 2x UGV LiDAR)
        return RiskConfig.from_penalties(
            TERRAIN_CLASSES,
            default_error_cost=1.0,
            escalation_cost=self.escalation_cost,
            critical_loss_threshold=max(5.0, 0.5 * self.critical_miss_cost),
            penalties=[
                ("rock", "*", self.critical_miss_cost),
                ("*", "rock", self.false_alarm_cost),
            ],
        )

    def to_dict(self) -> dict[str, object]:
        return {
            "prompt": self.prompt,
            "domain": self.domain,
            "title": self.title,
            "classes": list(self.classes),
            "critical_classes": list(self.critical_classes),
            "moderate_classes": list(self.moderate_classes),
            "benign_classes": list(self.benign_classes),
            "agents": [
                {
                    "id": a.id,
                    "role": a.role,
                    "modality": a.modality,
                    "cost_per_target": a.cost_per_target,
                    "speed_mps": a.speed_mps,
                }
                for a in self.agents
            ],
            "escalation_cost": self.escalation_cost,
            "critical_miss_cost": self.critical_miss_cost,
            "false_alarm_cost": self.false_alarm_cost,
            "rescan_budget_pct": self.rescan_budget_pct,
            "calibration_enabled": self.calibration_enabled,
            "temperature": self.temperature,
            "notes": list(self.notes),
        }


def _scale_domain_risk(
    base: RiskConfig,
    *,
    critical_classes: tuple[str, ...],
    moderate_classes: tuple[str, ...],
    benign_classes: tuple[str, ...],
    critical_miss_cost: float,
    false_alarm_cost: float,
    escalation_cost: float,
) -> RiskConfig:
    penalties: list[tuple[str, str, float]] = []
    safe_targets = tuple(benign_classes)
    mod_miss = max(2.0, round(0.55 * critical_miss_cost, 2))
    for c in critical_classes:
        for b in safe_targets:
            penalties.append((c, b, critical_miss_cost))
        for m in moderate_classes:
            penalties.append((c, m, max(2.0, round(0.2 * critical_miss_cost, 2))))
    for m in moderate_classes:
        for b in safe_targets:
            penalties.append((m, b, mod_miss))
        for c in critical_classes:
            penalties.append((m, c, 1.5))
    for b in safe_targets:
        for h in (*moderate_classes, *critical_classes):
            penalties.append((b, h, false_alarm_cost))
    return RiskConfig.from_penalties(
        base.classes,
        default_error_cost=1.0,
        escalation_cost=escalation_cost,
        critical_loss_threshold=min(10.0, mod_miss),
        penalties=penalties,
    )


PRESET_PROMPTS: dict[DomainId, str] = {
    "bridges": (
        "Przeszukaj przęsło mostu żelbetowego pod kątem pęknięć, odspojeń betonu i odsłoniętego zbrojenia. "
        "Wykwity i łuszczenie są niegroźne. Masz 1 drona RGB (szybki przelot) i ekipę NDT / podnośnik; "
        "budżet dogrywki 20%, bardzo wysoki koszt przeoczenia wady konstrukcyjnej."
    ),
    "pv": (
        "Sprawdź farmę fotowoltaiczną pod kątem hotspotów, spalonych diod, pęknięć i martwych modułów. "
        "Cień, trawa i zabrudzenia to niski priorytet. Masz 1 drona DJI M30T (szybki przelot Overview + dogrywka z bliska) "
        "i elektryka w terenie; budżet dogrywki 25%."
    ),
    "terrain": (
        "Zbuduj mapę terenu (gleba, niska roślinność, skały) przed przejazdem konwoju. "
        "Skały są krytyczną przeszkodą dla łazika. Masz 2 drony RGB do szybkiego skanu i 2 łaziki z LiDAR-em do weryfikacji; "
        "budżet weryfikacji 25%."
    ),
}


def compile_prompt_to_setup(prompt: str, *, default_domain: DomainId = "bridges") -> MissionSetup:
    """Parse a free-form mission prompt into a concrete MissionSetup & RiskConfig."""
    text = (prompt or "").strip()
    low = text.lower()
    notes: list[str] = []

    # 1. Detect domain
    if any(k in low for k in ("most", "wiadukt", "beton", "zbrojen", "odspoj", "bridge", "concrete", "spall", "rebar")):
        domain: DomainId = "bridges"
    elif any(k in low for k in ("pv", "fotowolt", "panel", "solar", "hotspot", "diod", "farm")):
        domain = "pv"
    elif any(k in low for k in ("teren", "skał", "skal", "łazik", "lazik", "lidar", "gleb", "terrain", "rover", "rock")):
        domain = "terrain"
    else:
        domain = default_domain
        notes.append(f"Nie wskazano wprost obiektu — przyjęto profil domyślny: {domain}.")

    # 2. Extract optional percentage budget (e.g. "budżet 20%", "25%")
    pct_match = re.search(r"(\d{1,2})\s*%", low)
    rescan_budget_pct = int(pct_match.group(1)) if pct_match else (20 if domain == "bridges" else 25)
    rescan_budget_pct = max(5, min(60, rescan_budget_pct))

    # 3. Detect strictness / safety priority
    high_safety = any(k in low for k in ("krytycz", "bezpiecz", "zero przeocz", "bardzo wysok", "piln", "critical", "strict"))
    low_cost_mode = any(k in low for k in ("oszczęd", "tani", "szybk", "mały budżet", "budget", "fast"))

    if high_safety and not low_cost_mode:
        escalation_cost = 1.3 if domain != "terrain" else 0.75
        notes.append("Priorytet bezpieczeństwa: obniżono próg eskalacji, aby minimalizować krytyczne przeoczenia.")
    elif low_cost_mode and not high_safety:
        escalation_cost = 2.2 if domain != "terrain" else 1.2
        notes.append("Tryb oszczędnościowy: podniesiono koszt weryfikacji, eskalowane tylko najpewniejsze zagrożenia.")
    else:
        escalation_cost = 1.5 if domain != "terrain" else 0.8

    # 4. Detect agent / sensor hints
    has_ugv = any(k in low for k in ("łazik", "lazik", "ugv", "rover", "spot", "lidar"))
    has_human = any(k in low for k in ("człowiek", "czlowiek", "elektryk", "inspektor", "podnośnik", "podnosnik", "ndt", "alpinist"))
    uav_count_match = re.search(r"(\d+)\s*(?:×|x)?\s*(?:dron|uav)", low)
    uav_count = int(uav_count_match.group(1)) if uav_count_match else (2 if domain == "terrain" else 1)

    if domain == "bridges":
        agents = [
            AgentSpec(f"UAV-{i+1}", "Szybki przelot bazowy + dogrywka z bliska", "RGB + zoom", 1.0, 6.0)
            for i in range(max(1, min(uav_count, 4)))
        ]
        if has_ugv:
            agents.append(AgentSpec("UGV-1", "Weryfikacja spodnia / LiDAR", "LiDAR + IR", 1.8, 2.0))
        if has_human or not has_ugv:
            agents.append(AgentSpec("NDT-1", "Inspektor / podnośnik podmostowy", "NDT / kontakt", 4.5, 1.0))

        # Allow focusing specifically on cracks or rebar
        crit = list(BRIDGE_CRITICAL)
        mod = list(BRIDGE_MODERATE)
        if "pęknię" in low or "peknie" in low or "crack" in low:
            notes.append("Wyróżniono pęknięcia (Cracks) oraz odspojenia/zbrojenie (Spalling/Rebar) jako krytyczne wady konstrukcyjne.")
        return MissionSetup(
            prompt=text or PRESET_PROMPTS["bridges"],
            domain="bridges",
            title="Inspekcja mostu żelbetowego (MCDS · 9 klas)",
            classes=BRIDGE_CLASSES,
            critical_classes=tuple(crit),
            moderate_classes=tuple(mod),
            benign_classes=("NoDefect", *BRIDGE_COSMETIC),
            agents=tuple(agents),
            escalation_cost=escalation_cost,
            critical_miss_cost=20.0,
            false_alarm_cost=4.0,
            rescan_budget_pct=rescan_budget_pct,
            calibration_enabled=True,
            temperature=2.45,
            notes=tuple(notes) or ("Skonfigurowano profil mostowy z kalibracją T=2.45 (MCDS cal).",),
        )

    if domain == "pv":
        agents = [
            AgentSpec(f"UAV-{i+1}", "Przelot Overview IR/RGB + dogrywka niska", "IR 640×512 + RGB", 0.9, 8.0)
            for i in range(max(1, min(uav_count, 4)))
        ]
        if has_ugv:
            agents.append(AgentSpec("UGV-1", "Weryfikacja naziemna między rzędami", "RGB + EL/IR", 1.5, 2.5))
        if has_human or not has_ugv:
            agents.append(AgentSpec("O&M-1", "Elektryk / pomiar I–V w terenie", "Pomiar I–V / EL", 3.5, 1.5))
        return MissionSetup(
            prompt=text or PRESET_PROMPTS["pv"],
            domain="pv",
            title="Inspekcja farmy fotowoltaicznej (Raptor Maps · 12 klas)",
            classes=PV_CLASSES,
            critical_classes=PV_CRIT,
            moderate_classes=PV_MOD,
            benign_classes=("No-Anomaly", *PV_ENV),
            agents=tuple(agents),
            escalation_cost=escalation_cost,
            critical_miss_cost=15.0,
            false_alarm_cost=4.0,
            rescan_budget_pct=rescan_budget_pct,
            calibration_enabled=True,
            temperature=1.10,
            notes=tuple(notes) or ("Skonfigurowano profil PV (IEC TS 62446-3) z kalibracją T=1.10.",),
        )

    # Terrain (phdsim 2x UAV + 2x UGV)
    agents = [
        AgentSpec(f"UAV-{i+1}", "Szybkie pokrycie z powietrza", "RGB (X500)", 0.5, 5.0)
        for i in range(max(1, min(uav_count, 4)))
    ]
    agents.extend([
        AgentSpec("UGV-1", "Selektywna weryfikacja naziemna", "LiDAR (rover)", 1.0, 1.8),
        AgentSpec("UGV-2", "Selektywna weryfikacja naziemna", "LiDAR (rover)", 1.0, 1.8),
    ])
    return MissionSetup(
        prompt=text or PRESET_PROMPTS["terrain"],
        domain="terrain",
        title="Mapowanie terenu 2× UAV RGB + 2× UGV LiDAR (phdsim)",
        classes=TERRAIN_CLASSES,
        critical_classes=("rock",),
        moderate_classes=(),
        benign_classes=("exposed_soil", "low_vegetation"),
        agents=tuple(agents),
        escalation_cost=escalation_cost,
        critical_miss_cost=10.0,
        false_alarm_cost=3.0,
        rescan_budget_pct=rescan_budget_pct,
        calibration_enabled=True,
        temperature=1.45,
        notes=tuple(notes) or ("Skonfigurowano profil terenowy 2× UAV + 2× UGV (kalibracja fuzji T=1.45).",),
    )

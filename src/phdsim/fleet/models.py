"""Base multi-drone fleet models ("Bring Your Own Fleet").

Pure-stdlib domain models representing a client's existing multi-drone fleet,
optional sensor payloads, battery reserves, and flight capabilities. Designed
to stay decoupled from perception classifiers and UI rendering so any frontend
or simulator can consume the serialized JSON contract directly.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import isfinite
from typing import Any, Literal


SensorCapability = Literal["rgb_wide", "rgb_zoom", "thermal_ir", "lidar"]
FlightRole = Literal["overview", "closeup", "both"]


@dataclass(frozen=True)
class SensorPayload:
    """Sensor mounted on a drone (e.g. wide RGB, optical zoom, thermal IR, lightweight LiDAR)."""

    capability: SensorCapability
    name: str
    role: FlightRole = "both"
    capture_time_s: float = 3.0
    altitude_m: float = 20.0
    power_overhead_factor: float = 1.0  # >1.0 reduces effective flight time slightly for heavier payloads

    def __post_init__(self) -> None:
        if not self.name.strip():
            raise ValueError("SensorPayload.name must be non-empty")
        if not isfinite(self.capture_time_s) or self.capture_time_s < 0.0:
            raise ValueError("capture_time_s must be finite and non-negative")
        if not isfinite(self.altitude_m) or self.altitude_m <= 0.0:
            raise ValueError("altitude_m must be finite and positive")
        if not isfinite(self.power_overhead_factor) or self.power_overhead_factor <= 0.0:
            raise ValueError("power_overhead_factor must be finite and positive")

    def to_dict(self) -> dict[str, Any]:
        return {
            "capability": self.capability,
            "name": self.name,
            "role": self.role,
            "capture_time_s": self.capture_time_s,
            "altitude_m": self.altitude_m,
            "power_overhead_factor": self.power_overhead_factor,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> SensorPayload:
        return cls(
            capability=data["capability"],
            name=str(data["name"]),
            role=data.get("role", "both"),
            capture_time_s=float(data.get("capture_time_s", 3.0)),
            altitude_m=float(data.get("altitude_m", 20.0)),
            power_overhead_factor=float(data.get("power_overhead_factor", 1.0)),
        )


@dataclass(frozen=True)
class DroneSpec:
    """Single drone in a multi-drone inspection fleet."""

    drone_id: str
    model_name: str
    payloads: tuple[SensorPayload, ...]
    depot_xy: tuple[float, float] = (0.0, 0.0)
    cruise_speed_m_s: float = 7.0
    vertical_speed_m_s: float = 2.5
    max_flight_time_s: float = 1800.0  # 30 min nominal battery
    reserve_fraction: float = 0.20     # 20% mandatory RTH safety reserve
    available: bool = True

    def __post_init__(self) -> None:
        if not self.drone_id.strip():
            raise ValueError("drone_id must be non-empty")
        if not self.model_name.strip():
            raise ValueError("model_name must be non-empty")
        if not self.payloads:
            raise ValueError("drone must carry at least one SensorPayload")
        if len(self.depot_xy) != 2 or not all(isfinite(v) for v in self.depot_xy):
            raise ValueError("depot_xy must be a finite (x, y) pair")
        if not isfinite(self.cruise_speed_m_s) or self.cruise_speed_m_s <= 0.0:
            raise ValueError("cruise_speed_m_s must be finite and positive")
        if not isfinite(self.vertical_speed_m_s) or self.vertical_speed_m_s <= 0.0:
            raise ValueError("vertical_speed_m_s must be finite and positive")
        if not isfinite(self.max_flight_time_s) or self.max_flight_time_s <= 0.0:
            raise ValueError("max_flight_time_s must be finite and positive")
        if not isfinite(self.reserve_fraction) or not (0.0 <= self.reserve_fraction < 0.9):
            raise ValueError("reserve_fraction must be in [0.0, 0.9)")

    @property
    def capabilities(self) -> frozenset[SensorCapability]:
        return frozenset(p.capability for p in self.payloads)

    @property
    def power_factor(self) -> float:
        factor = 1.0
        for p in self.payloads:
            factor = max(factor, p.power_overhead_factor)
        return factor

    @property
    def usable_flight_time_s(self) -> float:
        """Usable mission endurance after payload power overhead and safety RTH reserve."""
        return (self.max_flight_time_s / self.power_factor) * (1.0 - self.reserve_fraction)

    def supports(self, capability: SensorCapability | None, *, role: FlightRole | None = None) -> bool:
        if not self.available:
            return False
        for p in self.payloads:
            cap_ok = capability is None or p.capability == capability
            role_ok = role is None or p.role == "both" or p.role == role
            if cap_ok and role_ok:
                return True
        return False

    def best_payload_for(
        self,
        capability: SensorCapability | None = None,
        *,
        role: FlightRole | None = None,
    ) -> SensorPayload | None:
        matches = [
            p
            for p in self.payloads
            if (capability is None or p.capability == capability)
            and (role is None or p.role == "both" or p.role == role)
        ]
        if not matches:
            return None
        return min(matches, key=lambda p: p.capture_time_s)

    def to_dict(self) -> dict[str, Any]:
        return {
            "drone_id": self.drone_id,
            "model_name": self.model_name,
            "payloads": [p.to_dict() for p in self.payloads],
            "capabilities": sorted(self.capabilities),
            "depot_xy": [self.depot_xy[0], self.depot_xy[1]],
            "cruise_speed_m_s": self.cruise_speed_m_s,
            "vertical_speed_m_s": self.vertical_speed_m_s,
            "max_flight_time_s": self.max_flight_time_s,
            "reserve_fraction": self.reserve_fraction,
            "usable_flight_time_s": round(self.usable_flight_time_s, 1),
            "available": self.available,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> DroneSpec:
        depot = data.get("depot_xy", [0.0, 0.0])
        return cls(
            drone_id=str(data["drone_id"]),
            model_name=str(data.get("model_name", "Generic UAV")),
            payloads=tuple(SensorPayload.from_dict(p) for p in data["payloads"]),
            depot_xy=(float(depot[0]), float(depot[1])),
            cruise_speed_m_s=float(data.get("cruise_speed_m_s", 7.0)),
            vertical_speed_m_s=float(data.get("vertical_speed_m_s", 2.5)),
            max_flight_time_s=float(data.get("max_flight_time_s", 1800.0)),
            reserve_fraction=float(data.get("reserve_fraction", 0.20)),
            available=bool(data.get("available", True)),
        )


@dataclass(frozen=True)
class DroneFleet:
    """A heterogeneous or homogeneous fleet of client-owned drones."""

    name: str
    drones: tuple[DroneSpec, ...]

    def __post_init__(self) -> None:
        if not self.name.strip():
            raise ValueError("DroneFleet.name must be non-empty")
        if not self.drones:
            raise ValueError("DroneFleet must contain at least one drone")
        ids = [d.drone_id for d in self.drones]
        if len(set(ids)) != len(ids):
            raise ValueError("DroneFleet contains duplicate drone_id values")

    @property
    def active_drones(self) -> tuple[DroneSpec, ...]:
        return tuple(d for d in self.drones if d.available)

    def capable_drones(
        self,
        capability: SensorCapability | None = None,
        *,
        role: FlightRole | None = None,
    ) -> tuple[DroneSpec, ...]:
        return tuple(d for d in self.drones if d.supports(capability, role=role))

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "total_drones": len(self.drones),
            "active_drones": len(self.active_drones),
            "drones": [d.to_dict() for d in self.drones],
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> DroneFleet:
        return cls(
            name=str(data.get("name", "Client Fleet")),
            drones=tuple(DroneSpec.from_dict(d) for d in data["drones"]),
        )


# ---------------------------------------------------------------------------
# Practical default fleet presets ("Bring Your Own Fleet")
# ---------------------------------------------------------------------------


def make_standard_drone_fleet(
    n_scouts: int = 2,
    n_inspectors: int = 1,
    *,
    inspector_sensor: SensorCapability = "rgb_zoom",
    name: str = "Base Multi-Drone Fleet",
    depot_xy: tuple[float, float] = (0.0, 0.0),
) -> DroneFleet:
    """Create a realistic mixed multi-drone fleet.

    - ``n_scouts`` fast overview drones (wide RGB, long endurance) for rapid Stage-1 sweeps.
    - ``n_inspectors`` detail drones (wide RGB + close-up zoom / thermal IR / lightweight LiDAR)
      that can assist Stage-1 and perform high-resolution Stage-2 follow-up passes.
    """
    if n_scouts < 0 or n_inspectors < 0 or (n_scouts + n_inspectors) < 1:
        raise ValueError("fleet must contain at least one drone")

    drones: list[DroneSpec] = []
    for i in range(1, n_scouts + 1):
        drones.append(
            DroneSpec(
                drone_id=f"uav-scout-{i}",
                model_name="DJI Mavic 3E (Scout)",
                payloads=(
                    SensorPayload(
                        capability="rgb_wide",
                        name="Wide RGB Camera",
                        role="overview",
                        capture_time_s=1.5,
                        altitude_m=25.0,
                        power_overhead_factor=1.0,
                    ),
                ),
                depot_xy=depot_xy,
                cruise_speed_m_s=9.0,
                max_flight_time_s=2100.0,  # 35 min
                reserve_fraction=0.20,
            )
        )

    sensor_meta: dict[SensorCapability, tuple[str, str, float, float, float]] = {
        "rgb_zoom": ("DJI M30 (Zoom)", "Optical Zoom Camera", 4.0, 8.0, 1.05),
        "thermal_ir": ("DJI M30T (Thermal+RGB)", "Radiometric Thermal IR", 3.5, 12.0, 1.08),
        "lidar": ("DJI M350 (LiDAR+RGB)", "Lightweight LiDAR", 5.0, 15.0, 1.18),
        "rgb_wide": ("DJI Mavic 3E (Close-up)", "Close-range RGB", 3.0, 10.0, 1.0),
    }
    model_name, sensor_name, cap_s, alt_m, p_factor = sensor_meta[inspector_sensor]

    for j in range(1, n_inspectors + 1):
        payloads: list[SensorPayload] = [
            SensorPayload(
                capability="rgb_wide",
                name="Wide RGB Camera",
                role="overview",
                capture_time_s=1.8,
                altitude_m=25.0,
                power_overhead_factor=1.0,
            )
        ]
        if inspector_sensor != "rgb_wide":
            payloads.append(
                SensorPayload(
                    capability=inspector_sensor,
                    name=sensor_name,
                    role="closeup",
                    capture_time_s=cap_s,
                    altitude_m=alt_m,
                    power_overhead_factor=p_factor,
                )
            )
        else:
            payloads[0] = SensorPayload(
                capability="rgb_wide",
                name=sensor_name,
                role="both",
                capture_time_s=cap_s,
                altitude_m=alt_m,
                power_overhead_factor=p_factor,
            )

        drones.append(
            DroneSpec(
                drone_id=f"uav-detail-{j}",
                model_name=model_name,
                payloads=tuple(payloads),
                depot_xy=depot_xy,
                cruise_speed_m_s=7.5,
                max_flight_time_s=1800.0,  # 30 min
                reserve_fraction=0.20,
            )
        )

    return DroneFleet(name=name, drones=tuple(drones))


def make_homogeneous_fleet(
    n_drones: int = 3,
    *,
    capability: SensorCapability = "thermal_ir",
    model_name: str = "DJI M30T",
    name: str = "Homogeneous Multi-Drone Fleet",
    depot_xy: tuple[float, float] = (0.0, 0.0),
) -> DroneFleet:
    """Create a fleet where all drones share the same platform (zero extra hardware required).

    Every drone can fly both high-altitude overview sweeps and low-altitude close-up follow-ups.
    """
    if n_drones < 1:
        raise ValueError("n_drones must be >= 1")
    drones = []
    for i in range(1, n_drones + 1):
        payloads = [
            SensorPayload("rgb_wide", "Wide RGB", role="both", capture_time_s=2.0, altitude_m=25.0),
        ]
        if capability != "rgb_wide":
            payloads.append(
                SensorPayload(capability, f"{capability} sensor", role="both", capture_time_s=3.5, altitude_m=12.0, power_overhead_factor=1.06)
            )
        drones.append(
            DroneSpec(
                drone_id=f"uav-{i}",
                model_name=model_name,
                payloads=tuple(payloads),
                depot_xy=depot_xy,
                cruise_speed_m_s=8.0,
                max_flight_time_s=1800.0,
                reserve_fraction=0.20,
            )
        )
    return DroneFleet(name=name, drones=tuple(drones))

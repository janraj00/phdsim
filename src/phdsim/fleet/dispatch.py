"""Multi-drone fleet task allocation, battery-aware routing, and explainable dispatch.

Handles both:
1. Stage-1 overview partitioning across N drones (balanced coverage sweep), and
2. Stage-2 targeted follow-up dispatch (heterogeneous sensor matching, priority-ordered
   makespan-balanced assignment, hard battery/RTH reserve limits, and 2-opt route polish).

Every assignment and every skipped/unassigned target emits structured explanation codes
so downstream visualizers or audit logs can explain *why* drone X flew to point Y.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import hypot
from typing import Any, Literal

from phdsim.fleet.models import DroneFleet, DroneSpec, FlightRole, SensorCapability


AssignmentReasonCode = Literal[
    "only_capable_drone",
    "balanced_makespan_and_proximity",
    "overview_sector_partition",
]
UnassignedReasonCode = Literal[
    "missing_sensor_capability",
    "battery_limit_exceeded",
    "no_available_drones",
]


@dataclass(frozen=True)
class InspectionTarget:
    """Spatial waypoint requiring an inspection capture."""

    target_id: int
    x_m: float
    y_m: float
    priority: float = 1.0
    required_capability: SensorCapability | None = None
    role: FlightRole = "closeup"
    zone_label: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "target_id": self.target_id,
            "x_m": round(self.x_m, 2),
            "y_m": round(self.y_m, 2),
            "priority": round(self.priority, 4),
            "required_capability": self.required_capability,
            "role": self.role,
            "zone_label": self.zone_label or f"#{self.target_id}",
        }


@dataclass(frozen=True)
class AssignedStop:
    """Single stop on a drone's planned route with arrival/capture timing and rationale."""

    sequence: int
    target: InspectionTarget
    payload_used: str
    altitude_m: float
    leg_distance_m: float
    arrival_time_s: float
    departure_time_s: float
    assignment_reason: AssignmentReasonCode
    assignment_note: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "sequence": self.sequence,
            "target_id": self.target.target_id,
            "zone_label": self.target.zone_label or f"#{self.target.target_id}",
            "x_m": round(self.target.x_m, 2),
            "y_m": round(self.target.y_m, 2),
            "priority": round(self.target.priority, 4),
            "payload_used": self.payload_used,
            "altitude_m": round(self.altitude_m, 1),
            "leg_distance_m": round(self.leg_distance_m, 2),
            "arrival_time_s": round(self.arrival_time_s, 1),
            "departure_time_s": round(self.departure_time_s, 1),
            "assignment_reason": self.assignment_reason,
            "assignment_note": self.assignment_note,
        }


@dataclass(frozen=True)
class UnassignedTarget:
    """Target that could not be served within current fleet capabilities / battery reserves."""

    target: InspectionTarget
    reason_code: UnassignedReasonCode
    explanation: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "target_id": self.target.target_id,
            "zone_label": self.target.zone_label or f"#{self.target.target_id}",
            "priority": round(self.target.priority, 4),
            "required_capability": self.target.required_capability,
            "reason_code": self.reason_code,
            "explanation": self.explanation,
        }


@dataclass(frozen=True)
class DroneMissionPlan:
    """Complete closed-loop route plan for one drone."""

    drone_id: str
    model_name: str
    depot_xy: tuple[float, float]
    stops: tuple[AssignedStop, ...]
    total_distance_m: float
    total_flight_time_s: float
    usable_flight_time_s: float
    battery_used_pct: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "drone_id": self.drone_id,
            "model_name": self.model_name,
            "depot_xy": [round(self.depot_xy[0], 2), round(self.depot_xy[1], 2)],
            "num_stops": len(self.stops),
            "total_distance_m": round(self.total_distance_m, 2),
            "total_flight_time_s": round(self.total_flight_time_s, 1),
            "usable_flight_time_s": round(self.usable_flight_time_s, 1),
            "battery_used_pct": round(self.battery_used_pct, 1),
            "stops": [s.to_dict() for s in self.stops],
        }


@dataclass(frozen=True)
class FleetDispatchPlan:
    """Joint dispatch plan across all drones in the fleet."""

    fleet_name: str
    phase: Literal["overview", "followup"]
    drone_plans: tuple[DroneMissionPlan, ...]
    unassigned: tuple[UnassignedTarget, ...]
    makespan_s: float
    total_distance_m: float
    total_assigned: int
    total_requested: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "fleet_name": self.fleet_name,
            "phase": self.phase,
            "total_requested": self.total_requested,
            "total_assigned": self.total_assigned,
            "unassigned_count": len(self.unassigned),
            "makespan_s": round(self.makespan_s, 1),
            "makespan_min": round(self.makespan_s / 60.0, 2),
            "total_distance_m": round(self.total_distance_m, 2),
            "active_drones_used": sum(1 for p in self.drone_plans if p.stops),
            "drone_plans": [p.to_dict() for p in self.drone_plans],
            "unassigned": [u.to_dict() for u in self.unassigned],
        }


# ---------------------------------------------------------------------------
# Kinematics & route helpers
# ---------------------------------------------------------------------------


def _dist(a: tuple[float, float], b: tuple[float, float]) -> float:
    return hypot(a[0] - b[0], a[1] - b[1])


def _route_distance_and_time(
    drone: DroneSpec,
    targets: list[InspectionTarget],
    *,
    role: FlightRole,
) -> tuple[float, float]:
    """Compute closed-loop distance and flight duration (including climb/descent + captures)."""
    if not targets:
        return 0.0, 0.0

    depot = drone.depot_xy
    total_dist = 0.0
    total_time = 0.0
    prev_xy = depot
    prev_alt = 0.0

    for t in targets:
        payload = drone.best_payload_for(t.required_capability, role=role)
        if payload is None:
            payload = drone.payloads[0]
        xy = (t.x_m, t.y_m)
        leg = _dist(prev_xy, xy)
        total_dist += leg
        vert_t = abs(payload.altitude_m - prev_alt) / drone.vertical_speed_m_s
        horiz_t = leg / drone.cruise_speed_m_s
        total_time += max(horiz_t, vert_t) + payload.capture_time_s
        prev_xy = xy
        prev_alt = payload.altitude_m

    # Return to depot and land
    rth_dist = _dist(prev_xy, depot)
    total_dist += rth_dist
    total_time += max(rth_dist / drone.cruise_speed_m_s, prev_alt / drone.vertical_speed_m_s)
    return total_dist, total_time


def _optimize_order_2opt(depot: tuple[float, float], targets: list[InspectionTarget]) -> list[InspectionTarget]:
    """Nearest-neighbor ordering followed by deterministic 2-opt tour refinement."""
    if len(targets) <= 2:
        return list(targets)

    remaining = list(targets)
    ordered: list[InspectionTarget] = []
    cur = depot
    while remaining:
        best_i = min(range(len(remaining)), key=lambda i: _dist(cur, (remaining[i].x_m, remaining[i].y_m)))
        nxt = remaining.pop(best_i)
        ordered.append(nxt)
        cur = (nxt.x_m, nxt.y_m)

    n = len(ordered)
    if n < 4:
        return ordered

    def xy(idx: int) -> tuple[float, float]:
        return (ordered[idx].x_m, ordered[idx].y_m)

    for _ in range(25):
        improved = False
        for i in range(n - 2):
            prev_pt = depot if i == 0 else xy(i - 1)
            for j in range(i + 2, n):
                next_pt = depot if j == n - 1 else xy(j + 1)
                before = _dist(prev_pt, xy(i)) + _dist(xy(j), next_pt)
                after = _dist(prev_pt, xy(j)) + _dist(xy(i), next_pt)
                if after + 1e-6 < before:
                    ordered[i : j + 1] = reversed(ordered[i : j + 1])
                    improved = True
        if not improved:
            break
    return ordered


def _build_drone_plan(
    drone: DroneSpec,
    ordered_targets: list[InspectionTarget],
    reasons: dict[int, tuple[AssignmentReasonCode, str]],
    *,
    role: FlightRole,
) -> DroneMissionPlan:
    depot = drone.depot_xy
    prev_xy = depot
    prev_alt = 0.0
    t_now = 0.0
    total_dist = 0.0
    stops: list[AssignedStop] = []

    for seq, target in enumerate(ordered_targets, start=1):
        payload = drone.best_payload_for(target.required_capability, role=role) or drone.payloads[0]
        xy = (target.x_m, target.y_m)
        leg = _dist(prev_xy, xy)
        total_dist += leg
        travel_t = max(leg / drone.cruise_speed_m_s, abs(payload.altitude_m - prev_alt) / drone.vertical_speed_m_s)
        arrival = t_now + travel_t
        departure = arrival + payload.capture_time_s
        r_code, r_note = reasons[target.target_id]
        stops.append(
            AssignedStop(
                sequence=seq,
                target=target,
                payload_used=payload.name,
                altitude_m=payload.altitude_m,
                leg_distance_m=leg,
                arrival_time_s=arrival,
                departure_time_s=departure,
                assignment_reason=r_code,
                assignment_note=r_note,
            )
        )
        t_now = departure
        prev_xy = xy
        prev_alt = payload.altitude_m

    if stops:
        rth_dist = _dist(prev_xy, depot)
        total_dist += rth_dist
        t_now += max(rth_dist / drone.cruise_speed_m_s, prev_alt / drone.vertical_speed_m_s)

    usable = drone.usable_flight_time_s
    # Express battery consumption relative to nominal endurance (so 80% = full usable reserve)
    nominal_endurance = drone.max_flight_time_s / drone.power_factor
    battery_pct = min(100.0, 100.0 * t_now / max(nominal_endurance, 1e-6))

    return DroneMissionPlan(
        drone_id=drone.drone_id,
        model_name=drone.model_name,
        depot_xy=depot,
        stops=tuple(stops),
        total_distance_m=total_dist,
        total_flight_time_s=t_now,
        usable_flight_time_s=usable,
        battery_used_pct=battery_pct,
    )


# ---------------------------------------------------------------------------
# Public dispatch algorithms
# ---------------------------------------------------------------------------


def dispatch_followup_fleet(
    fleet: DroneFleet,
    targets: list[InspectionTarget],
    *,
    makespan_weight: float = 0.65,
) -> FleetDispatchPlan:
    """Assign high-priority Stage-2 follow-up targets across a heterogeneous multi-drone fleet.

    Targets are assigned in descending priority order (highest risk / VoI first).
    For each target, eligible drones (available + possessing required sensor) are scored by
    a weighted combination of:
    - projected drone flight time (minimizes fleet makespan), and
    - marginal extra flight time added by inserting the target (minimizes total energy/distance),
    subject to the hard battery reserve constraint ``projected_time <= usable_flight_time_s``.
    """
    active = fleet.active_drones
    if not active:
        return FleetDispatchPlan(
            fleet_name=fleet.name,
            phase="followup",
            drone_plans=tuple(
                DroneMissionPlan(d.drone_id, d.model_name, d.depot_xy, (), 0.0, 0.0, d.usable_flight_time_s, 0.0)
                for d in fleet.drones
            ),
            unassigned=tuple(
                UnassignedTarget(t, "no_available_drones", "No drones in fleet are currently available.")
                for t in targets
            ),
            makespan_s=0.0,
            total_distance_m=0.0,
            total_assigned=0,
            total_requested=len(targets),
        )

    per_drone: dict[str, list[InspectionTarget]] = {d.drone_id: [] for d in fleet.drones}
    per_drone_time: dict[str, float] = {d.drone_id: 0.0 for d in fleet.drones}
    reasons: dict[int, tuple[AssignmentReasonCode, str]] = {}
    unassigned: list[UnassignedTarget] = []

    sorted_targets = sorted(targets, key=lambda t: (-t.priority, t.target_id))

    for target in sorted_targets:
        capable = [d for d in active if d.supports(target.required_capability, role=target.role)]
        if not capable:
            cap_label = target.required_capability or "any"
            unassigned.append(
                UnassignedTarget(
                    target=target,
                    reason_code="missing_sensor_capability",
                    explanation=f"No active drone supports required sensor '{cap_label}' for role '{target.role}'.",
                )
            )
            continue

        best_drone: DroneSpec | None = None
        best_score = float("inf")
        best_new_order: list[InspectionTarget] = []
        best_new_time = 0.0

        for drone in capable:
            candidate = _optimize_order_2opt(drone.depot_xy, per_drone[drone.drone_id] + [target])
            _, proj_time = _route_distance_and_time(drone, candidate, role=target.role)
            if proj_time > drone.usable_flight_time_s + 1e-6:
                continue
            marginal_time = proj_time - per_drone_time[drone.drone_id]
            score = makespan_weight * proj_time + (1.0 - makespan_weight) * marginal_time
            if score < best_score - 1e-9 or (
                abs(score - best_score) <= 1e-9 and best_drone is not None and drone.drone_id < best_drone.drone_id
            ):
                best_score = score
                best_drone = drone
                best_new_order = candidate
                best_new_time = proj_time

        if best_drone is None:
            unassigned.append(
                UnassignedTarget(
                    target=target,
                    reason_code="battery_limit_exceeded",
                    explanation=(
                        f"Adding {target.zone_label or f'#{target.target_id}'} exceeds usable battery reserve "
                        f"on all {len(capable)} capable drone(s); requires battery swap or crew dispatch."
                    ),
                )
            )
            continue

        per_drone[best_drone.drone_id] = best_new_order
        per_drone_time[best_drone.drone_id] = best_new_time

        if len(capable) == 1:
            reasons[target.target_id] = (
                "only_capable_drone",
                f"Assigned to {best_drone.drone_id} (only active drone equipped for '{target.required_capability or target.role}').",
            )
        else:
            reasons[target.target_id] = (
                "balanced_makespan_and_proximity",
                f"Assigned to {best_drone.drone_id} among {len(capable)} capable drones to minimize fleet completion time and flight leg.",
            )

    plans = tuple(
        _build_drone_plan(d, per_drone[d.drone_id], reasons, role="closeup")
        for d in fleet.drones
    )
    makespan = max((p.total_flight_time_s for p in plans), default=0.0)
    total_dist = sum(p.total_distance_m for p in plans)
    total_assigned = sum(len(p.stops) for p in plans)

    return FleetDispatchPlan(
        fleet_name=fleet.name,
        phase="followup",
        drone_plans=plans,
        unassigned=tuple(unassigned),
        makespan_s=makespan,
        total_distance_m=total_dist,
        total_assigned=total_assigned,
        total_requested=len(targets),
    )


def partition_overview_sweep(
    fleet: DroneFleet,
    waypoints: list[InspectionTarget],
) -> FleetDispatchPlan:
    """Partition Stage-1 overview coverage waypoints across all overview-capable drones.

    Splits waypoints spatially along the dominant axis (X or Y) into contiguous sectors
    proportional to each drone's speed × usable endurance, then orders each sector into
    a serpentine sweep and enforces battery reserves.
    """
    capable = [d for d in fleet.active_drones if d.supports("rgb_wide", role="overview")]
    if not capable:
        capable = list(fleet.active_drones)
    if not capable:
        return FleetDispatchPlan(
            fleet_name=fleet.name,
            phase="overview",
            drone_plans=tuple(
                DroneMissionPlan(d.drone_id, d.model_name, d.depot_xy, (), 0.0, 0.0, d.usable_flight_time_s, 0.0)
                for d in fleet.drones
            ),
            unassigned=tuple(
                UnassignedTarget(w, "no_available_drones", "No drones available for overview sweep.")
                for w in waypoints
            ),
            makespan_s=0.0,
            total_distance_m=0.0,
            total_assigned=0,
            total_requested=len(waypoints),
        )

    if not waypoints:
        plans = tuple(
            DroneMissionPlan(d.drone_id, d.model_name, d.depot_xy, (), 0.0, 0.0, d.usable_flight_time_s, 0.0)
            for d in fleet.drones
        )
        return FleetDispatchPlan(fleet.name, "overview", plans, (), 0.0, 0.0, 0, 0)

    xs = [w.x_m for w in waypoints]
    ys = [w.y_m for w in waypoints]
    split_x = (max(xs) - min(xs)) >= (max(ys) - min(ys))
    ordered_all = sorted(waypoints, key=lambda w: (w.x_m, w.y_m) if split_x else (w.y_m, w.x_m))

    # Allocate contiguous sector sizes proportional to drone range capacity
    capacities = [d.cruise_speed_m_s * d.usable_flight_time_s for d in capable]
    total_cap = sum(capacities)
    n_pts = len(ordered_all)

    sector_map: dict[str, list[InspectionTarget]] = {d.drone_id: [] for d in fleet.drones}
    reasons: dict[int, tuple[AssignmentReasonCode, str]] = {}
    unassigned: list[UnassignedTarget] = []

    cursor = 0
    for idx, drone in enumerate(capable):
        if idx == len(capable) - 1:
            chunk = ordered_all[cursor:]
        else:
            count = round(n_pts * (capacities[idx] / total_cap))
            chunk = ordered_all[cursor : cursor + count]
            cursor += count

        # Optimize sector path and enforce battery limit
        ordered_chunk = _optimize_order_2opt(drone.depot_xy, chunk)
        kept: list[InspectionTarget] = []
        for wp in ordered_chunk:
            trial = kept + [wp]
            _, proj_t = _route_distance_and_time(drone, trial, role="overview")
            if proj_t <= drone.usable_flight_time_s + 1e-6:
                kept.append(wp)
                reasons[wp.target_id] = (
                    "overview_sector_partition",
                    f"Sector {idx + 1}/{len(capable)} assigned to {drone.drone_id} proportional to endurance.",
                )
            else:
                unassigned.append(
                    UnassignedTarget(
                        target=wp,
                        reason_code="battery_limit_exceeded",
                        explanation=f"Overview sector exceeded usable battery reserve on {drone.drone_id}.",
                    )
                )
        sector_map[drone.drone_id] = kept

    plans = tuple(
        _build_drone_plan(d, sector_map[d.drone_id], reasons, role="overview")
        for d in fleet.drones
    )
    makespan = max((p.total_flight_time_s for p in plans), default=0.0)
    total_dist = sum(p.total_distance_m for p in plans)
    total_assigned = sum(len(p.stops) for p in plans)

    return FleetDispatchPlan(
        fleet_name=fleet.name,
        phase="overview",
        drone_plans=plans,
        unassigned=tuple(unassigned),
        makespan_s=makespan,
        total_distance_m=total_dist,
        total_assigned=total_assigned,
        total_requested=len(waypoints),
    )


def export_fleet_plan_kml(
    plan: FleetDispatchPlan,
    *,
    origin_lat: float = 50.0647,
    origin_lon: float = 19.9450,
) -> str:
    """Export a multi-drone dispatch plan to KML with one folder & track per drone."""
    import math

    lat_per_m = 1.0 / 111_320.0
    lon_per_m = 1.0 / (111_320.0 * math.cos(math.radians(origin_lat)))

    def to_coord(x_m: float, y_m: float, alt_m: float) -> str:
        lat = origin_lat + y_m * lat_per_m
        lon = origin_lon + x_m * lon_per_m
        return f"{lon:.7f},{lat:.7f},{alt_m:.1f}"

    folders: list[str] = []
    for dp in plan.drone_plans:
        if not dp.stops:
            continue
        dx, dy = dp.depot_xy
        coords = [to_coord(dx, dy, dp.stops[0].altitude_m)]
        marks: list[str] = []
        for s in dp.stops:
            c_str = to_coord(s.target.x_m, s.target.y_m, s.altitude_m)
            coords.append(c_str)
            marks.append(
                f"      <Placemark><name>{dp.drone_id} WP{s.sequence} ({s.target.zone_label or s.target.target_id})</name>"
                f"<description>{s.assignment_note}</description>"
                f"<Point><altitudeMode>relativeToGround</altitudeMode><coordinates>{c_str}</coordinates></Point></Placemark>"
            )
        coords.append(to_coord(dx, dy, dp.stops[-1].altitude_m))
        folder = (
            f"    <Folder>\n"
            f"      <name>{dp.drone_id} ({dp.model_name}) · {len(dp.stops)} stops · {dp.total_distance_m:.0f}m</name>\n"
            f"      <Placemark><name>{dp.drone_id} route</name>"
            f"<LineString><altitudeMode>relativeToGround</altitudeMode>"
            f"<coordinates>{' '.join(coords)}</coordinates></LineString></Placemark>\n"
            + "\n".join(marks)
            + "\n    </Folder>"
        )
        folders.append(folder)

    return (
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        '<kml xmlns="http://www.opengis.net/kml/2.2">\n'
        "  <Document>\n"
        f"    <name>SCOUT Fleet Plan — {plan.fleet_name} ({plan.phase})</name>\n"
        + "\n".join(folders)
        + "\n  </Document>\n"
        "</kml>\n"
    )

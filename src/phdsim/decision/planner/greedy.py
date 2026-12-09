"""Myopic 1-step greedy planner maximizing gain per tick for UGV or UAV agents."""

from __future__ import annotations

from math import isclose, isfinite

from phdsim.decision.types import (
    AgentMapState,
    PlannedAssignment,
    RoverState,
    ScoredCandidate,
    transition_cost,
)


class GreedyRoverPlanner:
    """Choose the single feasible candidate maximizing score / (finish - tick)."""

    def __init__(self, *, min_site_gain: float = 0.0):
        if not isfinite(min_site_gain) or min_site_gain < 0.0:
            raise ValueError("greedy.min_site_gain must be finite and nonnegative")
        self.min_site_gain = float(min_site_gain)

    def select(
        self,
        tick: int,
        rover: RoverState,
        scored: tuple[ScoredCandidate, ...],
        state: AgentMapState,
    ) -> PlannedAssignment | None:
        best: PlannedAssignment | None = None
        best_score = (0.0, 0.0)
        origin = rover.position
        origin_alt = rover.altitude_m
        robot = rover.robot
        for item in scored:
            gain = item.score
            if gain <= 0.0 or gain < self.min_site_gain:
                continue
            cand = item.candidate
            site = cand.site
            metres, travel_ticks, move_energy, transit = transition_cost(
                rover, origin, origin_alt, site.xy, cand.standoff_m, state.plot.cell_size_m,
            )
            charge = move_energy + robot.capture_energy
            arrival = tick + travel_ticks
            finish = arrival + robot.capture_ticks
            committed = rover.energy_reserved + charge
            if finish > rover.deadline:
                continue
            if committed > robot.energy_budget and not isclose(committed, robot.energy_budget, rel_tol=1e-12):
                continue
            score = (gain / (finish - tick), -charge)
            if score > best_score:
                best_score = score
                best = PlannedAssignment(
                    agent_id=robot.agent_id,
                    role=rover.role,
                    origin_xy=origin,
                    origin_altitude_m=origin_alt,
                    site=site,
                    standoff_m=cand.standoff_m,
                    nominal_footprint_wh=cand.nominal_footprint_wh,
                    start_tick=tick,
                    arrival_tick=arrival,
                    finish_tick=finish,
                    travel_m=metres,
                    move_energy=move_energy,
                    capture_energy=robot.capture_energy,
                    transit=transit,
                )
        return best

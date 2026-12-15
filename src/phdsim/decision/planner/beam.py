"""Receding-horizon beam-search planner for multi-step UGV or UAV routing under budget."""

from __future__ import annotations

from dataclasses import dataclass
from math import isclose, isfinite

from phdsim.core.grid import Cell
from phdsim.decision.types import (
    AgentMapState,
    PlannedAssignment,
    RoverState,
    ScoredCandidate,
    transition_cost,
)


_OBJECTIVES = ("rate", "total")


@dataclass(frozen=True)
class _BeamNode:
    position: Cell
    altitude_m: float
    tick: int
    energy_reserved: float
    energy_spent: float
    residual: dict[int, float]
    total_gain: float
    used: frozenset[int]
    first_assignment: PlannedAssignment | None
    score: tuple[float, float]


class RecedingHorizonBeamPlanner:
    """Plan up to H steps ahead via beam search and execute only the first step."""

    def __init__(
        self,
        *,
        horizon: int = 3,
        beam_width: int = 5,
        min_site_gain: float = 0.0,
        discount: float = 1.0,
        objective: str = "rate",
    ):
        if type(horizon) is not int or horizon < 1:
            raise ValueError("receding_horizon_beam.horizon must be a positive integer")
        if type(beam_width) is not int or beam_width < 1:
            raise ValueError("receding_horizon_beam.beam_width must be a positive integer")
        if not isfinite(min_site_gain) or min_site_gain < 0.0:
            raise ValueError("receding_horizon_beam.min_site_gain must be finite and nonnegative")
        if not isfinite(discount) or not (0.0 < discount <= 1.0):
            raise ValueError("receding_horizon_beam.discount must be in (0, 1]")
        if objective not in _OBJECTIVES:
            raise ValueError(f"receding_horizon_beam.objective must be one of {_OBJECTIVES}")
        self.horizon = horizon
        self.beam_width = beam_width
        self.min_site_gain = float(min_site_gain)
        self.discount = float(discount)
        self.objective = objective

    def _route_score(self, total_gain: float, elapsed_ticks: int, energy_spent: float) -> tuple[float, float]:
        if self.objective == "total":
            return (total_gain, -energy_spent)
        return (total_gain / elapsed_ticks, -energy_spent)

    def select(
        self,
        tick: int,
        rover: RoverState,
        scored: tuple[ScoredCandidate, ...],
        state: AgentMapState,
    ) -> PlannedAssignment | None:
        viable = tuple(item for item in scored if item.score > 0.0 and item.score >= self.min_site_gain)
        if not viable:
            return None

        robot = rover.robot
        cell_size_m = state.plot.cell_size_m
        root = _BeamNode(
            position=rover.position,
            altitude_m=rover.altitude_m,
            tick=tick,
            energy_reserved=rover.energy_reserved,
            energy_spent=0.0,
            residual={},
            total_gain=0.0,
            used=frozenset(),
            first_assignment=None,
            score=(0.0, 0.0),
        )
        beam: list[_BeamNode] = [root]
        best_node: _BeamNode | None = None

        for depth in range(1, self.horizon + 1):
            weight = self.discount ** (depth - 1)
            next_nodes: list[_BeamNode] = []
            for node in beam:
                for idx, item in enumerate(viable):
                    if idx in node.used:
                        continue
                    if node.residual:
                        marginal = sum(
                            node.residual.get(cell_idx, 1.0) * val
                            for cell_idx, val in item.cell_scores.items()
                        )
                    else:
                        marginal = item.score
                    if marginal <= 0.0 or marginal < self.min_site_gain:
                        continue

                    cand = item.candidate
                    site = cand.site
                    metres, travel_ticks, move_energy, transit = transition_cost(
                        rover, node.position, node.altitude_m, site.xy, cand.standoff_m, cell_size_m,
                    )
                    charge = move_energy + robot.capture_energy
                    arrival = node.tick + travel_ticks
                    finish = arrival + robot.capture_ticks
                    committed = node.energy_reserved + charge
                    if finish > rover.deadline:
                        continue
                    if committed > robot.energy_budget and not isclose(committed, robot.energy_budget, rel_tol=1e-12):
                        continue

                    total_gain = node.total_gain + weight * marginal
                    energy_spent = node.energy_spent + charge
                    route_score = self._route_score(total_gain, finish - tick, energy_spent)
                    if node.first_assignment is None:
                        first = PlannedAssignment(
                            agent_id=robot.agent_id,
                            role=rover.role,
                            origin_xy=rover.position,
                            origin_altitude_m=rover.altitude_m,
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
                    else:
                        first = node.first_assignment

                    if depth < self.horizon:
                        child_residual = dict(node.residual)
                        for cell_idx in cand.cell_indices:
                            child_residual[cell_idx] = 0.0
                        if item.cell_coverage is not None:
                            for cell_idx, alpha in item.cell_coverage.items():
                                if alpha >= 1.0:
                                    child_residual[cell_idx] = 0.0
                                elif alpha > 0.0:
                                    prev = child_residual.get(cell_idx, 1.0)
                                    if prev > 0.0:
                                        child_residual[cell_idx] = prev * (1.0 - alpha)
                    else:
                        child_residual = node.residual

                    child = _BeamNode(
                        position=site.xy,
                        altitude_m=cand.standoff_m,
                        tick=finish,
                        energy_reserved=committed,
                        energy_spent=energy_spent,
                        residual=child_residual,
                        total_gain=total_gain,
                        used=node.used | {idx},
                        first_assignment=first,
                        score=route_score,
                    )
                    next_nodes.append(child)
                    if best_node is None or child.score > best_node.score:
                        best_node = child

            if not next_nodes:
                break
            next_nodes.sort(key=lambda n: n.score, reverse=True)
            beam = next_nodes[: self.beam_width]

        return None if best_node is None else best_node.first_assignment

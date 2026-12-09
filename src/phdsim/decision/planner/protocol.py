"""Protocol for single-agent acquisition planners choosing the next sensing site."""

from __future__ import annotations

from typing import Protocol, runtime_checkable

from phdsim.decision.types import AgentMapState, PlannedAssignment, RoverState, ScoredCandidate


@runtime_checkable
class RoverPlanner(Protocol):
    """Select the next feasible capture assignment for one idle agent (UGV or UAV)."""

    def select(
        self,
        tick: int,
        rover: RoverState,
        scored: tuple[ScoredCandidate, ...],
        state: AgentMapState,
    ) -> PlannedAssignment | None:
        ...

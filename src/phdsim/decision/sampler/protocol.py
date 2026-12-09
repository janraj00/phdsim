"""Protocol for candidate site samplers that bound the search space."""

from __future__ import annotations

from collections.abc import Callable
from typing import Protocol, runtime_checkable

from phdsim.decision.types import AgentMapState, CandidateSite, RoverState, ScoredCandidate


@runtime_checkable
class CandidateSampler(Protocol):
    """Propose a bounded subset of feasible candidate sites for a rover."""

    def sample(
        self,
        rover: RoverState,
        state: AgentMapState,
        tick: int,
        *,
        evaluator: Callable[[CandidateSite], ScoredCandidate] | None = None,
    ) -> tuple[CandidateSite, ...]:
        ...

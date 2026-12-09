"""Protocol for candidate value estimators operating on an agent's local map."""

from __future__ import annotations

from typing import Protocol, runtime_checkable

from phdsim.decision.types import AgentMapState, CandidateSite, ScoredCandidate


@runtime_checkable
class CandidateEstimator(Protocol):
    """Score a single proposed candidate site without scanning the whole map."""

    def score_candidate(self, candidate: CandidateSite, state: AgentMapState) -> ScoredCandidate:
        ...

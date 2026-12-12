"""Domain-agnostic propagator-coupled candidate estimator.

Wraps any base ``CandidateEstimator`` (e.g. ``voi_table``, ``online_voi``, or
``entropy``) and adds discounted expected downstream value from the active
``CrossModalPropagator.expected_influence`` without encoding any RGB or spatial
heuristics inside the estimator itself.
"""

from __future__ import annotations

from collections.abc import Iterable
from math import isfinite

from phdsim.belief.semantic_terrain import Prediction
from phdsim.decision.estimator.protocol import CandidateEstimator
from phdsim.decision.propagation.protocol import CrossModalPropagator
from phdsim.decision.types import AgentMapState, CandidateSite, ScoredCandidate


class PropagatedValueEstimator:
    """Couple any base CandidateEstimator with the active propagator's expected_influence."""

    def __init__(
        self,
        base_estimator: CandidateEstimator,
        propagator: CrossModalPropagator,
        *,
        influence_weight: float = 0.5,
    ):
        if isinstance(influence_weight, bool) or not isfinite(influence_weight) or influence_weight < 0.0:
            raise ValueError("propagated.influence_weight must be finite and nonnegative")
        self.base_estimator = base_estimator
        self.propagator = propagator
        self.influence_weight = float(influence_weight)

    @property
    def share_peer_feedback(self) -> bool:
        return bool(getattr(self.base_estimator, "share_peer_feedback", False))

    def observe_fusion(self, agent_id: str, pairs: Iterable[tuple[Prediction, Prediction]]) -> int:
        if hasattr(self.base_estimator, "observe_fusion"):
            return int(self.base_estimator.observe_fusion(agent_id, pairs))
        return 0

    def score_candidate(self, candidate: CandidateSite, state: AgentMapState) -> ScoredCandidate:
        direct = self.base_estimator.score_candidate(candidate, state)
        if self.influence_weight <= 0.0 or direct.score <= 0.0:
            return direct

        positive_seeds = tuple(idx for idx, val in direct.cell_scores.items() if val > 0.0)
        if not positive_seeds:
            return direct

        reach = self.propagator.expected_influence(positive_seeds, state)
        if not reach:
            return direct

        halo_candidate = CandidateSite(
            site=candidate.site,
            cell_indices=tuple(reach.keys()),
            standoff_m=candidate.standoff_m,
            nominal_footprint_wh=candidate.nominal_footprint_wh,
        )
        halo_scored = self.base_estimator.score_candidate(halo_candidate, state)
        if not halo_scored.cell_scores:
            return direct

        merged = dict(direct.cell_scores)
        total = direct.score
        lam = self.influence_weight
        for idx, base_val in halo_scored.cell_scores.items():
            if base_val <= 0.0 or idx in merged:
                continue
            contrib = lam * reach[idx] * base_val
            if contrib > 0.0:
                merged[idx] = contrib
                total += contrib

        return ScoredCandidate(candidate=candidate, score=total, cell_scores=merged)

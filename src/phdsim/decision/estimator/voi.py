"""Cross-modal VoI candidate estimator wrapping a calibrated lookup table."""

from __future__ import annotations

from phdsim.decision.acquisition.semantic_voi import CrossModalGainEstimator
from phdsim.decision.types import AgentMapState, CandidateSite, ScoredCandidate


class VoITableEstimator:
    """Predict expected net classification gain from fusing LiDAR over a candidate site."""

    def __init__(self, gain_estimator: CrossModalGainEstimator):
        self.gain_estimator = gain_estimator

    def score_candidate(self, candidate: CandidateSite, state: AgentMapState) -> ScoredCandidate:
        cell_scores: dict[int, float] = {}
        total = 0.0
        own_ground = state.own_ground_preds()
        for idx in candidate.cell_indices:
            if idx in state.blocked_cells or idx in state.propagated_cells:
                continue
            photo = state.rgb[idx]
            if photo is None or own_ground[idx] is not None:
                continue
            gain = self.gain_estimator.expected_gain(photo)
            cell_scores[idx] = gain
            total += gain
        return ScoredCandidate(candidate=candidate, score=total, cell_scores=cell_scores)

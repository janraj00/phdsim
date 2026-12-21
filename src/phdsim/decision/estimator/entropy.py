"""Entropy-based candidate value estimator operating on local RGB predictions."""

from __future__ import annotations

from math import isfinite

from phdsim.decision.acquisition.semantic import cell_uncertainty
from phdsim.decision.acquisition.semantic_rover import MIN_RGB_ENTROPY
from phdsim.decision.types import AgentMapState, CandidateSite, ScoredCandidate


class EntropyEstimator:
    """Sum normalized RGB entropy across unvisited, unblocked cells above a threshold."""

    def __init__(self, *, min_rgb_entropy: float = MIN_RGB_ENTROPY):
        if not isfinite(min_rgb_entropy) or not (0.0 <= min_rgb_entropy <= 1.0):
            raise ValueError("min_rgb_entropy must be finite and in [0, 1]")
        self.min_rgb_entropy = float(min_rgb_entropy)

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
            entropy = cell_uncertainty(photo)
            if entropy >= self.min_rgb_entropy:
                cell_scores[idx] = entropy
                total += entropy
        return ScoredCandidate(candidate=candidate, score=total, cell_scores=cell_scores)

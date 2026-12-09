"""Aerial candidate value estimator accounting for standoff detail and rover coverage."""

from __future__ import annotations

from math import isfinite

from phdsim.decision.acquisition.semantic import cell_uncertainty
from phdsim.decision.types import AgentMapState, CandidateSite, ScoredCandidate


class AerialUncertaintyEstimator:
    """Score an aerial view by expected detail gain weighted by fused map uncertainty.

    Unobserved cells carry uncertainty 1.0 (driving rapid high-altitude sweeps),
    while already-seen cells only attract low-altitude closeups if their fused
    entropy remains above ``min_fused_entropy`` and no rover has already covered
    them (when ``skip_rover_covered`` is enabled).
    """

    def __init__(
        self,
        *,
        min_fused_entropy: float = 0.45,
        min_altitude_m: float = 2.0,
        skip_rover_covered: bool = True,
    ):
        if not isfinite(min_fused_entropy) or not (0.0 <= min_fused_entropy <= 1.0):
            raise ValueError("aerial_uncertainty.min_fused_entropy must be finite and in [0, 1]")
        if not isfinite(min_altitude_m) or min_altitude_m <= 0.0:
            raise ValueError("aerial_uncertainty.min_altitude_m must be finite and positive")
        if not isinstance(skip_rover_covered, bool):
            raise ValueError("aerial_uncertainty.skip_rover_covered must be a boolean")
        self.min_fused_entropy = float(min_fused_entropy)
        self.min_altitude_m = float(min_altitude_m)
        self.skip_rover_covered = skip_rover_covered

    def score_candidate(self, candidate: CandidateSite, state: AgentMapState) -> ScoredCandidate:
        detail = min(1.0, self.min_altitude_m / candidate.standoff_m)
        aerial_detail = state.aerial_detail
        has_detail = len(aerial_detail) == len(state.fused)
        cell_scores: dict[int, float] = {}
        total = 0.0
        for idx in candidate.cell_indices:
            cur_detail = aerial_detail[idx] if has_detail else (detail if state.rgb[idx] is not None else 0.0)
            detail_gap = detail - cur_detail
            if detail_gap <= 1e-9:
                continue
            pred = state.fused[idx]
            if pred is not None:
                if self.skip_rover_covered and (state.lidar[idx] is not None or idx in state.rover_covered_cells):
                    continue
                uncertainty = cell_uncertainty(pred)
                if uncertainty < self.min_fused_entropy:
                    continue
            else:
                uncertainty = 1.0
            gain = uncertainty * detail_gap
            cell_scores[idx] = gain
            total += gain
        return ScoredCandidate(candidate=candidate, score=total, cell_scores=cell_scores)

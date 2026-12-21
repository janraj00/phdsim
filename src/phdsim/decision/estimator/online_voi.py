"""Zero-ground-truth online-adaptive cross-modal VoI estimator.

Learns expected per-cell cross-modal value online during a mission strictly from
each rover's own black-box RGB and fused probability distributions (no ground
truth, no RGB/spatial heuristics). Supports both:
  - Cold-start mode (``use_offline_prior=False``): zero calibration split needed,
    starting from a Bayes-risk prior ``prior_scale * (1 - max(P_rgb))``.
  - Warm-start mode (``use_offline_prior=True``): starts from an offline
    ``CrossModalGainEstimator`` prior and adapts online under domain shift.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable
from math import isfinite, log2, sqrt

from phdsim.belief.semantic_terrain import Prediction
from phdsim.decision.acquisition.semantic import cell_uncertainty
from phdsim.decision.acquisition.semantic_voi import CrossModalGainEstimator
from phdsim.decision.types import AgentMapState, CandidateSite, ScoredCandidate


ONLINE_VOI_SIGNALS: tuple[str, ...] = ("expected_acc_gain", "entropy_drop", "kl_shift")


def cross_modal_signal(rgb_pred: Prediction, fused_pred: Prediction, signal: str) -> float:
    """Compute a bounded [0, 1] self-supervised cross-modal reward without ground truth."""
    rgb_p = rgb_pred.probabilities
    fus_p = fused_pred.probabilities
    n = len(rgb_p)
    if n == 0 or len(fus_p) != n:
        raise ValueError("rgb_pred and fused_pred must have matching nonempty probability vectors")

    if signal == "expected_acc_gain":
        # Exact Bayesian expected net accuracy gain under posterior P_fused:
        # E_{Y ~ P_fused}[1[Y = y_fused] - 1[Y = y_rgb]] = max(P_fused) - P_fused(y_rgb).
        rgb_top = max(range(n), key=lambda i: (rgb_p[i], -i))
        return max(0.0, max(fus_p) - fus_p[rgb_top])

    if signal == "entropy_drop":
        return max(0.0, cell_uncertainty(rgb_pred) - cell_uncertainty(fused_pred))

    if signal == "kl_shift":
        if n <= 1:
            return 0.0
        eps = 1e-12
        kl = 0.0
        for p, q in zip(fus_p, rgb_p, strict=True):
            if p > 0.0:
                kl += p * log2(max(p, eps) / max(q, eps))
        return min(1.0, max(0.0, kl / log2(n)))

    raise ValueError(f"unknown online_voi signal {signal!r}; available: {list(ONLINE_VOI_SIGNALS)}")


def _pair_and_bin_keys(rgb_pred: Prediction, confidence_bins: int) -> tuple[tuple[int, int], tuple[int, int, int]]:
    """Map an arbitrary probability vector to unordered top-2 pair and class-count-invariant risk bin."""
    probs = rgb_pred.probabilities
    n = len(probs)
    if n == 0:
        raise ValueError("probabilities must be nonempty")
    if n == 1:
        pair = (0, 0)
    else:
        ranked = sorted(range(n), key=lambda i: (probs[i], -i), reverse=True)
        c1, c2 = ranked[0], ranked[1]
        pair = (c1, c2) if c1 <= c2 else (c2, c1)
    # Bayes risk (1 - max(P_rgb)) is invariant to the number of classes C (a 50/50 tie is always 0.50).
    risk = 1.0 - max(probs)
    rb = min(confidence_bins - 1, max(0, int(risk * confidence_bins)))
    return pair, (pair[0], pair[1], rb)


class OnlineVoIEstimator:
    """Decentralized per-agent Empirical-Bayes VoI estimator updated online from fusion shifts."""

    def __init__(
        self,
        *,
        offline_prior: CrossModalGainEstimator | None = None,
        signal: str = "expected_acc_gain",
        confidence_bins: int = 4,
        prior_strength: float = 8.0,
        prior_scale: float = 0.65,
        noise_floor: float = 0.05,
        max_rgb_confidence: float = 0.75,
        use_offline_prior: bool = False,
        exploration_bonus: float = 0.0,
        forgetting_factor: float = 1.0,
        share_peer_feedback: bool = False,
    ):
        if signal not in ONLINE_VOI_SIGNALS:
            raise ValueError(f"online_voi.signal must be one of {list(ONLINE_VOI_SIGNALS)}, got {signal!r}")
        if type(confidence_bins) is not int or confidence_bins < 1:
            raise ValueError("online_voi.confidence_bins must be an integer >= 1")
        if not isfinite(prior_strength) or prior_strength < 0.0:
            raise ValueError("online_voi.prior_strength must be finite and nonnegative")
        if not isfinite(prior_scale) or not (0.0 <= prior_scale <= 2.0):
            raise ValueError("online_voi.prior_scale must be in [0, 2]")
        if not isfinite(noise_floor) or not (0.0 <= noise_floor <= 1.0):
            raise ValueError("online_voi.noise_floor must be in [0, 1]")
        if not isfinite(max_rgb_confidence) or not (0.0 <= max_rgb_confidence <= 1.0):
            raise ValueError("online_voi.max_rgb_confidence must be in [0, 1]")
        if not isinstance(use_offline_prior, bool):
            raise ValueError("online_voi.use_offline_prior must be a boolean")
        if not isfinite(exploration_bonus) or exploration_bonus < 0.0:
            raise ValueError("online_voi.exploration_bonus must be finite and nonnegative")
        if not isfinite(forgetting_factor) or not (0.0 < forgetting_factor <= 1.0):
            raise ValueError("online_voi.forgetting_factor must be in (0, 1]")
        if not isinstance(share_peer_feedback, bool):
            raise ValueError("online_voi.share_peer_feedback must be a boolean")

        self.offline_prior = offline_prior
        self.signal = signal
        self.confidence_bins = confidence_bins
        self.prior_strength = float(prior_strength)
        self.prior_scale = float(prior_scale)
        self.noise_floor = float(noise_floor)
        self.max_rgb_confidence = float(max_rgb_confidence)
        self.use_offline_prior = use_offline_prior
        self.exploration_bonus = float(exploration_bonus)
        self.forgetting_factor = float(forgetting_factor)
        self.share_peer_feedback = share_peer_feedback

        # Strictly per-agent online sufficient statistics (no global sharing across rovers).
        self._pair_sum: dict[str, dict[tuple[int, int], float]] = defaultdict(lambda: defaultdict(float))
        self._pair_cnt: dict[str, dict[tuple[int, int], float]] = defaultdict(lambda: defaultdict(float))
        self._bin_sum: dict[str, dict[tuple[int, int, int], float]] = defaultdict(lambda: defaultdict(float))
        self._bin_cnt: dict[str, dict[tuple[int, int, int], float]] = defaultdict(lambda: defaultdict(float))
        self._updates_count: dict[str, int] = defaultdict(int)

    def update_count(self, agent_id: str) -> int:
        return self._updates_count[agent_id]

    def observe_fusion(self, agent_id: str, pairs: Iterable[tuple[Prediction, Prediction]]) -> int:
        """Update agent_id's online VoI statistics from newly fused (rgb, fused) cell pairs."""
        p_sum = self._pair_sum[agent_id]
        p_cnt = self._pair_cnt[agent_id]
        b_sum = self._bin_sum[agent_id]
        b_cnt = self._bin_cnt[agent_id]
        gamma = self.forgetting_factor
        applied = 0

        for rgb_pred, fused_pred in pairs:
            if len(rgb_pred.probabilities) != len(fused_pred.probabilities):
                continue
            pair_k, bin_k = _pair_and_bin_keys(rgb_pred, self.confidence_bins)
            r_raw = cross_modal_signal(rgb_pred, fused_pred, self.signal)
            r_net = r_raw - self.noise_floor
            if gamma < 1.0:
                p_sum[pair_k] = p_sum[pair_k] * gamma + r_net
                p_cnt[pair_k] = p_cnt[pair_k] * gamma + 1.0
                b_sum[bin_k] = b_sum[bin_k] * gamma + r_net
                b_cnt[bin_k] = b_cnt[bin_k] * gamma + 1.0
            else:
                p_sum[pair_k] += r_net
                p_cnt[pair_k] += 1.0
                b_sum[bin_k] += r_net
                b_cnt[bin_k] += 1.0
            applied += 1

        self._updates_count[agent_id] += applied
        return applied

    def expected_gain(self, agent_id: str, rgb_pred: Prediction | None) -> float:
        """Estimate expected net cross-modal gain for one cell on agent_id's local model."""
        if rgb_pred is None:
            return 0.0
        top_conf = max(rgb_pred.probabilities)
        if top_conf > self.max_rgb_confidence:
            return 0.0

        if self.use_offline_prior and self.offline_prior is not None:
            mu0 = self.offline_prior.expected_gain(rgb_pred)
        else:
            bayes_risk = 1.0 - top_conf
            mu0 = max(0.0, self.prior_scale * bayes_risk - self.noise_floor)

        pair_k, bin_k = _pair_and_bin_keys(rgb_pred, self.confidence_bins)
        s = self.prior_strength
        p_cnt = self._pair_cnt[agent_id].get(pair_k, 0.0)
        p_sum = self._pair_sum[agent_id].get(pair_k, 0.0)
        pair_mean = (p_sum + s * mu0) / (p_cnt + s) if (p_cnt + s) > 0.0 else mu0

        b_cnt = self._bin_cnt[agent_id].get(bin_k, 0.0)
        b_sum = self._bin_sum[agent_id].get(bin_k, 0.0)
        bin_mean = (b_sum + s * pair_mean) / (b_cnt + s) if (b_cnt + s) > 0.0 else pair_mean

        if self.exploration_bonus > 0.0:
            bin_mean += self.exploration_bonus / sqrt(b_cnt + 1.0)
        return bin_mean

    def cell_reliability(self, agent_id: str, rgb_pred: Prediction | None) -> float:
        """Empirical-Bayes posterior data weight n / (n + s) in [0, 1] for this confusion pair."""
        if rgb_pred is None:
            return 0.0
        if self.use_offline_prior and self.offline_prior is not None:
            return 1.0
        if self.prior_strength <= 0.0:
            return 1.0
        pair_k, _ = _pair_and_bin_keys(rgb_pred, self.confidence_bins)
        p_cnt = self._pair_cnt[agent_id].get(pair_k, 0.0)
        return p_cnt / (p_cnt + self.prior_strength) if p_cnt > 0.0 else 0.0

    def score_candidate(self, candidate: CandidateSite, state: AgentMapState) -> ScoredCandidate:
        cell_scores: dict[int, float] = {}
        total = 0.0
        agent_id = state.agent_id
        own_ground = state.own_ground_preds()
        for idx in candidate.cell_indices:
            if idx in state.blocked_cells or idx in state.propagated_cells:
                continue
            photo = state.rgb[idx]
            if photo is None or own_ground[idx] is not None:
                continue
            gain = self.expected_gain(agent_id, photo)
            cell_scores[idx] = gain
            total += gain
        return ScoredCandidate(candidate=candidate, score=total, cell_scores=cell_scores)

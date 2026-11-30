"""Risk-aware cross-modal Value-of-Information (VoI) and expected-risk rover dispatch.

Extends selective acquisition from symmetric accuracy to asymmetric decision loss
and manual-verification escalation (abstention):

- ``CrossModalRiskVoIEstimator`` learns expected per-cell decision-loss reduction
  ``E[l_dec(p_rgb, y) - l_dec(p_fused, y) | p_rgb]`` on a held-out calibration
  split using only black-box ``SemanticEstimator`` outputs and a ``RiskConfig``.
- ``SelectiveRoverRiskVoIPlanner`` dispatches ground rovers to maximize expected
  net decision-risk reduction per tick (optionally accounting for rover energy
  cost in the same decision-loss units).
- ``SelectiveRoverExpectedRiskPlanner`` is the single-modality risk-aware
  baseline that dispatches to cells with high current RGB expected Bayes loss
  without estimating whether the second modality can actually resolve them.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable
from dataclasses import dataclass
from math import dist, isclose, isfinite

from phdsim.belief.semantic_terrain import Prediction
from phdsim.decision.acquisition.semantic import footprint_indices
from phdsim.decision.acquisition.semantic_rover import ROVER_FOOTPRINT, RoverAssignment
from phdsim.decision.risk import RiskConfig, bayes_decision
from phdsim.planning.coverage_sweep import Capture, CaptureSite, Plot, SweepRobot, regular_sites


DEFAULT_RISK_PROB_BINS = 8
DEFAULT_RISK_PRIOR_STRENGTH = 5.0
DEFAULT_MIN_RISK_GAIN = 1.0
DEFAULT_ROVER_ENERGY_COST = 0.0


def _risk_state_key(
    prediction: Prediction,
    risk: RiskConfig,
    bins: int,
) -> tuple[int, int, int, int, int]:
    """Map a prediction to (top1, top2, escalated_flag, p1_bin, p2_bin)."""
    probs = prediction.probabilities
    n = len(probs)
    if n == 0:
        raise ValueError("probabilities must be nonempty")
    decision = bayes_decision(prediction, risk)
    esc = int(decision.action == "escalate")
    if n == 1:
        b1 = min(bins - 1, max(0, int(probs[0] * bins)))
        return (0, 0, esc, b1, 0)
    ranked = sorted(range(n), key=lambda i: (probs[i], -i), reverse=True)
    c1, c2 = ranked[0], ranked[1]
    b1 = min(bins - 1, max(0, int(probs[c1] * bins)))
    b2 = min(bins - 1, max(0, int(probs[c2] * bins)))
    return (c1, c2, esc, b1, b2)


@dataclass(frozen=True)
class CrossModalRiskVoIEstimator:
    """Hierarchical Empirical-Bayes estimator of expected decision-risk reduction.

    Fitted purely from calibration pairs ``(rgb_prediction, delta_risk)`` where
    ``delta_risk = l_dec(rgb, truth) - l_dec(fused, truth)`` is the realized
    reduction in asymmetric decision loss (including saved manual escalations
    and prevented critical misses).
    """

    risk: RiskConfig
    bins: int
    prior_strength: float
    global_mean: float
    pair_means: dict[tuple[int, int], float]
    state_means: dict[tuple[int, int, int], float]
    mid_means: dict[tuple[int, int, int, int], float]
    fine_means: dict[tuple[int, int, int, int, int], float]
    calibration_samples: int

    @classmethod
    def fit(
        cls,
        risk: RiskConfig,
        examples: Iterable[tuple[Prediction, float]],
        *,
        bins: int = DEFAULT_RISK_PROB_BINS,
        prior_strength: float = DEFAULT_RISK_PRIOR_STRENGTH,
    ) -> CrossModalRiskVoIEstimator:
        if type(bins) is not int or bins < 2:
            raise ValueError("bins must be an integer >= 2")
        if not isfinite(prior_strength) or prior_strength < 0.0:
            raise ValueError("prior_strength must be finite and nonnegative")

        pair_sum: dict[tuple[int, int], float] = defaultdict(float)
        pair_cnt: dict[tuple[int, int], int] = defaultdict(int)
        state_sum: dict[tuple[int, int, int], float] = defaultdict(float)
        state_cnt: dict[tuple[int, int, int], int] = defaultdict(int)
        mid_sum: dict[tuple[int, int, int, int], float] = defaultdict(float)
        mid_cnt: dict[tuple[int, int, int, int], int] = defaultdict(int)
        fine_sum: dict[tuple[int, int, int, int, int], float] = defaultdict(float)
        fine_cnt: dict[tuple[int, int, int, int, int], int] = defaultdict(int)

        total_sum = 0.0
        total_cnt = 0
        for pred, delta in examples:
            if not isfinite(delta):
                raise ValueError("calibration delta_risk must be finite")
            c1, c2, esc, b1, b2 = _risk_state_key(pred, risk, bins)
            pair_k = (c1, c2)
            state_k = (c1, c2, esc)
            mid_k = (c1, c2, esc, b1)
            fine_k = (c1, c2, esc, b1, b2)
            pair_sum[pair_k] += delta
            pair_cnt[pair_k] += 1
            state_sum[state_k] += delta
            state_cnt[state_k] += 1
            mid_sum[mid_k] += delta
            mid_cnt[mid_k] += 1
            fine_sum[fine_k] += delta
            fine_cnt[fine_k] += 1
            total_sum += delta
            total_cnt += 1

        if total_cnt == 0:
            raise ValueError("calibration set produced zero RGB/LiDAR examples")

        # Conservative shrinkage toward 0.0 (no assumed risk reduction without evidence).
        s = float(prior_strength)
        global_mean = total_sum / (total_cnt + s)
        pair_means = {
            k: (pair_sum[k] + s * global_mean) / (pair_cnt[k] + s)
            for k in pair_cnt
        }
        state_means = {
            k: (state_sum[k] + s * pair_means[(k[0], k[1])]) / (state_cnt[k] + s)
            for k in state_cnt
        }
        mid_means = {
            k: (mid_sum[k] + s * state_means[(k[0], k[1], k[2])]) / (mid_cnt[k] + s)
            for k in mid_cnt
        }
        fine_means = {
            k: (fine_sum[k] + s * mid_means[(k[0], k[1], k[2], k[3])]) / (fine_cnt[k] + s)
            for k in fine_cnt
        }
        return cls(
            risk=risk,
            bins=bins,
            prior_strength=s,
            global_mean=global_mean,
            pair_means=pair_means,
            state_means=state_means,
            mid_means=mid_means,
            fine_means=fine_means,
            calibration_samples=total_cnt,
        )

    def expected_gain(self, rgb_prediction: Prediction | None) -> float:
        """Predict expected decision-risk reduction from fusing LiDAR on this cell."""
        if rgb_prediction is None:
            return 0.0
        c1, c2, esc, b1, b2 = _risk_state_key(rgb_prediction, self.risk, self.bins)
        fine_k = (c1, c2, esc, b1, b2)
        if fine_k in self.fine_means:
            return self.fine_means[fine_k]
        mid_k = (c1, c2, esc, b1)
        if mid_k in self.mid_means:
            return self.mid_means[mid_k]
        state_k = (c1, c2, esc)
        if state_k in self.state_means:
            return self.state_means[state_k]
        pair_k = (c1, c2)
        if pair_k in self.pair_means:
            return self.pair_means[pair_k]
        return self.global_mean


class SelectiveRoverRiskVoIPlanner:
    """Dispatch idle rovers to maximize expected net decision-risk reduction per tick."""

    def __init__(
        self,
        plot: Plot,
        rovers: tuple[SweepRobot, ...],
        deadline: int,
        gain_estimator: CrossModalRiskVoIEstimator,
        *,
        min_site_gain: float = DEFAULT_MIN_RISK_GAIN,
        rover_energy_cost: float = DEFAULT_ROVER_ENERGY_COST,
        rover_footprint: tuple[int, int] = ROVER_FOOTPRINT,
    ):
        if not isfinite(min_site_gain) or min_site_gain < 0.0:
            raise ValueError("min_site_gain must be finite and nonnegative")
        if not isfinite(rover_energy_cost) or rover_energy_cost < 0.0:
            raise ValueError("rover_energy_cost must be finite and nonnegative")
        self.plot = plot
        self.rovers = {rover.agent_id: rover for rover in rovers}
        self.deadline = deadline
        self.gain_estimator = gain_estimator
        self.min_site_gain = min_site_gain
        self.rover_energy_cost = rover_energy_cost
        self.positions = {rover.agent_id: rover.start_xy for rover in rovers}
        self.energy_reserved = dict.fromkeys(self.rovers, 0.0)
        self.remaining = {
            site: footprint_indices(site.footprint, plot.width)
            for site in regular_sites(plot, rover_footprint)
        }

    def dispatch(
        self,
        tick: int,
        rgb: tuple[Prediction | None, ...],
        lidar: tuple[Prediction | None, ...],
        pending: tuple[tuple[str, tuple[int, int, int, int]], ...],
    ) -> list[RoverAssignment]:
        cell_gains = [
            self.gain_estimator.expected_gain(photo) if photo is not None and ground is None else 0.0
            for photo, ground in zip(rgb, lidar, strict=True)
        ]
        busy = {agent for agent, _ in pending}
        for _, footprint in pending:
            for index in footprint_indices(footprint, self.plot.width):
                cell_gains[index] = 0.0

        free = [rover for rover in self.rovers.values() if rover.agent_id not in busy]
        assignments: list[RoverAssignment] = []
        while free and self.remaining:
            gains = {
                site: sum(cell_gains[i] for i in cells)
                for site, cells in self.remaining.items()
            }
            assignment = self._best_assignment(tick, free, gains)
            if assignment is None:
                break

            capture = assignment.capture
            rover_id = assignment.agent_id
            assignments.append(assignment)
            self.positions[rover_id] = capture.site.xy
            self.energy_reserved[rover_id] += capture.move_energy + capture.capture_energy
            for index in self.remaining.pop(capture.site):
                cell_gains[index] = 0.0
            free.remove(self.rovers[rover_id])
        return assignments

    def _best_assignment(
        self,
        tick: int,
        free: list[SweepRobot],
        gains: dict[CaptureSite, float],
    ) -> RoverAssignment | None:
        best: RoverAssignment | None = None
        best_score = (0.0, 0.0)
        for rover in free:
            origin = self.positions[rover.agent_id]
            for site, gain in gains.items():
                if gain <= 0.0:
                    continue
                metres = dist(origin, site.xy) * self.plot.cell_size_m
                move_energy = metres * rover.move_energy_per_m
                charge = move_energy + rover.capture_energy
                net_utility = gain - self.rover_energy_cost * charge
                if net_utility <= 0.0 or net_utility < self.min_site_gain:
                    continue
                arrival = tick + rover.travel_ticks(metres)
                finish = arrival + rover.capture_ticks
                committed = self.energy_reserved[rover.agent_id] + charge
                if finish > self.deadline:
                    continue
                if committed > rover.energy_budget and not isclose(committed, rover.energy_budget, rel_tol=1e-12):
                    continue
                score = (net_utility / (finish - tick), -charge)
                if score > best_score:
                    best_score = score
                    capture = Capture(site, tick, arrival, finish, metres, move_energy, rover.capture_energy)
                    best = RoverAssignment(rover.agent_id, origin, capture)
        return best


class SelectiveRoverExpectedRiskPlanner:
    """Single-modality risk-aware baseline: dispatch to highest RGB expected decision loss.

    Uses the asymmetric ``RiskConfig`` and current RGB predictions only (no
    cross-modal calibration), providing a fair comparator for ``SelectiveRoverRiskVoIPlanner``.
    """

    def __init__(
        self,
        plot: Plot,
        rovers: tuple[SweepRobot, ...],
        deadline: int,
        risk: RiskConfig,
        *,
        min_cell_risk: float | None = None,
        min_site_risk: float = 0.0,
        only_escalated: bool = False,
        rover_footprint: tuple[int, int] = ROVER_FOOTPRINT,
    ):
        if min_cell_risk is not None and (not isfinite(min_cell_risk) or min_cell_risk < 0.0):
            raise ValueError("min_cell_risk must be None or a finite nonnegative float")
        if not isfinite(min_site_risk) or min_site_risk < 0.0:
            raise ValueError("min_site_risk must be finite and nonnegative")
        self.plot = plot
        self.rovers = {rover.agent_id: rover for rover in rovers}
        self.deadline = deadline
        self.risk = risk
        self.min_cell_risk = 0.0 if min_cell_risk is None else min_cell_risk
        self.min_site_risk = min_site_risk
        self.only_escalated = only_escalated
        self.positions = {rover.agent_id: rover.start_xy for rover in rovers}
        self.energy_reserved = dict.fromkeys(self.rovers, 0.0)
        self.remaining = {
            site: footprint_indices(site.footprint, plot.width)
            for site in regular_sites(plot, rover_footprint)
        }

    def _cell_risk(self, photo: Prediction | None, ground: Prediction | None) -> float:
        if photo is None or ground is not None:
            return 0.0
        decision = bayes_decision(photo, self.risk)
        if self.only_escalated and decision.action != "escalate":
            return 0.0
        value = decision.expected_decision_loss
        return value if value >= self.min_cell_risk else 0.0

    def dispatch(
        self,
        tick: int,
        rgb: tuple[Prediction | None, ...],
        lidar: tuple[Prediction | None, ...],
        pending: tuple[tuple[str, tuple[int, int, int, int]], ...],
    ) -> list[RoverAssignment]:
        cell_risks = [
            self._cell_risk(photo, ground)
            for photo, ground in zip(rgb, lidar, strict=True)
        ]
        busy = {agent for agent, _ in pending}
        for _, footprint in pending:
            for index in footprint_indices(footprint, self.plot.width):
                cell_risks[index] = 0.0

        free = [rover for rover in self.rovers.values() if rover.agent_id not in busy]
        assignments: list[RoverAssignment] = []
        while free and self.remaining:
            site_risks = {
                site: sum(cell_risks[i] for i in cells)
                for site, cells in self.remaining.items()
            }
            assignment = self._best_assignment(tick, free, site_risks)
            if assignment is None:
                break

            capture = assignment.capture
            rover_id = assignment.agent_id
            assignments.append(assignment)
            self.positions[rover_id] = capture.site.xy
            self.energy_reserved[rover_id] += capture.move_energy + capture.capture_energy
            for index in self.remaining.pop(capture.site):
                cell_risks[index] = 0.0
            free.remove(self.rovers[rover_id])
        return assignments

    def _best_assignment(
        self,
        tick: int,
        free: list[SweepRobot],
        site_risks: dict[CaptureSite, float],
    ) -> RoverAssignment | None:
        best: RoverAssignment | None = None
        best_score = (0.0, 0.0)
        for rover in free:
            origin = self.positions[rover.agent_id]
            for site, risk_sum in site_risks.items():
                if risk_sum <= 0.0 or risk_sum < self.min_site_risk:
                    continue
                metres = dist(origin, site.xy) * self.plot.cell_size_m
                move_energy = metres * rover.move_energy_per_m
                charge = move_energy + rover.capture_energy
                arrival = tick + rover.travel_ticks(metres)
                finish = arrival + rover.capture_ticks
                committed = self.energy_reserved[rover.agent_id] + charge
                if finish > self.deadline:
                    continue
                if committed > rover.energy_budget and not isclose(committed, rover.energy_budget, rel_tol=1e-12):
                    continue
                score = (risk_sum / (finish - tick), -charge)
                if score > best_score:
                    best_score = score
                    capture = Capture(site, tick, arrival, finish, metres, move_energy, rover.capture_energy)
                    best = RoverAssignment(rover.agent_id, origin, capture)
        return best

"""Asymmetric decision risk and Bayes-optimal selective escalation (abstention).

Provides a class-name-agnostic, modality-agnostic decision layer on top of any
black-box ``SemanticEstimator`` prediction:

- A cell with posterior probabilities ``p`` incurs expected loss
  ``R(y_hat | p) = sum_y p_y * L(y, y_hat)`` if auto-closed with label ``y_hat``.
- Under Chow's generalized selective decision rule, the cell is auto-closed with
  ``argmin_y_hat R(y_hat | p)`` iff ``min_y_hat R(y_hat | p) <= threshold``
  (default ``escalation_cost``); otherwise it is escalated (abstained) for
  expensive / manual verification at cost ``escalation_cost``.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, replace
from math import exp, inf, isfinite, log
from typing import Literal

from phdsim.belief.semantic_terrain import Mode, Prediction


DecisionAction = Literal["auto", "escalate"]
_PROB_EPS = 1e-12


def scale_probabilities(probabilities: tuple[float, ...], temperature: float) -> tuple[float, ...]:
    """Apply post-hoc temperature scaling ``softmax(log(p) / T)`` to a probability vector."""
    if not isfinite(temperature) or temperature <= 0.0:
        raise ValueError("temperature must be finite and positive")
    if temperature == 1.0:
        return probabilities
    logits = [log(max(p, _PROB_EPS)) / temperature for p in probabilities]
    peak = max(logits)
    exps = [exp(v - peak) for v in logits]
    denom = sum(exps)
    return tuple(v / denom for v in exps)


def fit_temperature(
    examples: Iterable[tuple[int, tuple[float, ...]]],
    *,
    min_temp: float = 0.25,
    max_temp: float = 6.0,
    steps: int = 116,
) -> float:
    """Fit a scalar temperature minimizing negative log-likelihood on calibration data."""
    cached = list(examples)
    if not cached:
        return 1.0
    if steps < 2 or not (0.0 < min_temp < max_temp):
        raise ValueError("invalid temperature grid bounds")
    step_size = (max_temp - min_temp) / (steps - 1)
    best_t = 1.0
    best_nll = inf
    for idx in range(steps):
        t = min_temp + idx * step_size
        nll = 0.0
        for y_idx, probs in cached:
            scaled = scale_probabilities(probs, t)
            nll -= log(max(scaled[y_idx], _PROB_EPS))
        if nll < best_nll:
            best_nll = nll
            best_t = t
    return round(best_t, 4)


@dataclass(frozen=True)
class TemperatureCalibrator:
    """Per-evidence-regime temperature scaling fitted strictly on held-out calibration scenes."""

    rgb_temp: float = 1.0
    lidar_temp: float = 1.0
    fused_temp: float = 1.0

    def __post_init__(self):
        for name, t in (("rgb_temp", self.rgb_temp), ("lidar_temp", self.lidar_temp), ("fused_temp", self.fused_temp)):
            if not isfinite(t) or t <= 0.0:
                raise ValueError(f"{name} must be finite and positive")

    def temperature_for(self, mode: Mode) -> float:
        if mode == "rgb":
            return self.rgb_temp
        if mode == "lidar":
            return self.lidar_temp
        return self.fused_temp

    def calibrate_prediction(self, prediction: Prediction | None, mode: Mode) -> Prediction | None:
        if prediction is None:
            return None
        t = self.temperature_for(mode)
        if t == 1.0:
            return prediction
        return replace(prediction, probabilities=scale_probabilities(prediction.probabilities, t))

    def calibrate_map(
        self,
        predictions: dict[Mode, tuple[Prediction | None, ...]],
        mode: Mode,
    ) -> tuple[Prediction | None, ...]:
        """Calibrate every cell using its true available evidence regime (rgb / lidar / fused)."""
        if mode != "fused":
            return tuple(self.calibrate_prediction(p, mode) for p in predictions[mode])
        out: list[Prediction | None] = []
        for p_rgb, p_lidar, p_fused in zip(
            predictions["rgb"], predictions["lidar"], predictions["fused"], strict=True,
        ):
            if p_fused is None:
                out.append(None)
            elif p_rgb is not None and p_lidar is not None:
                out.append(self.calibrate_prediction(p_fused, "fused"))
            elif p_rgb is not None:
                out.append(self.calibrate_prediction(p_fused, "rgb"))
            else:
                out.append(self.calibrate_prediction(p_fused, "lidar"))
        return tuple(out)


@dataclass(frozen=True)
class RiskConfig:
    """Asymmetric loss matrix and manual-verification escalation cost."""

    classes: tuple[str, ...]
    loss_matrix: tuple[tuple[float, ...], ...]
    escalation_cost: float = 2.0
    critical_loss_threshold: float = 5.0
    max_auto_risk: float | None = None

    def __post_init__(self):
        k = len(self.classes)
        if k == 0:
            raise ValueError("RiskConfig.classes must be nonempty")
        if len(set(self.classes)) != k:
            raise ValueError("RiskConfig.classes must contain unique names")
        if len(self.loss_matrix) != k or any(len(row) != k for row in self.loss_matrix):
            raise ValueError(f"loss_matrix must be {k}x{k}")
        for i, row in enumerate(self.loss_matrix):
            for j, val in enumerate(row):
                if not isfinite(val) or val < 0.0:
                    raise ValueError(f"loss_matrix[{i}][{j}] must be finite and nonnegative")
            if row[i] != 0.0:
                raise ValueError(f"loss_matrix diagonal [{i}][{i}] must be 0.0")
        if not isfinite(self.escalation_cost) or self.escalation_cost <= 0.0:
            raise ValueError("escalation_cost must be finite and positive")
        if not isfinite(self.critical_loss_threshold) or self.critical_loss_threshold <= 0.0:
            raise ValueError("critical_loss_threshold must be finite and positive")
        if self.max_auto_risk is not None and (not isfinite(self.max_auto_risk) or self.max_auto_risk < 0.0):
            raise ValueError("max_auto_risk must be None or a finite nonnegative float")

    @property
    def effective_threshold(self) -> float:
        """Auto-close threshold (defaults to Bayes-optimal ``escalation_cost``)."""
        return self.escalation_cost if self.max_auto_risk is None else self.max_auto_risk

    def class_index(self, label: str) -> int:
        try:
            return self.classes.index(label)
        except ValueError as exc:
            raise ValueError(f"unknown class label {label!r}; expected one of {self.classes}") from exc

    def loss(self, true_label: str, predicted_label: str) -> float:
        return self.loss_matrix[self.class_index(true_label)][self.class_index(predicted_label)]

    @classmethod
    def from_penalties(
        cls,
        classes: tuple[str, ...],
        *,
        default_error_cost: float = 1.0,
        escalation_cost: float = 2.0,
        critical_loss_threshold: float = 5.0,
        penalties: Iterable[tuple[str, str, float]] = (),
        max_auto_risk: float | None = None,
    ) -> RiskConfig:
        """Build a RiskConfig from a default off-diagonal error cost plus sparse overrides.

        Each penalty entry is ``(true_class, predicted_class, cost)``. Using
        ``"*"`` as ``predicted_class`` applies ``cost`` to all wrong predictions
        of ``true_class``.
        """
        if not isfinite(default_error_cost) or default_error_cost < 0.0:
            raise ValueError("default_error_cost must be finite and nonnegative")
        k = len(classes)
        index = {name: i for i, name in enumerate(classes)}
        matrix = [
            [0.0 if i == j else float(default_error_cost) for j in range(k)]
            for i in range(k)
        ]
        for true_cls, pred_cls, cost in penalties:
            if not isfinite(cost) or cost < 0.0:
                raise ValueError(f"penalty cost for ({true_cls!r}, {pred_cls!r}) must be finite and nonnegative")
            if true_cls == "*" and pred_cls == "*":
                for i in range(k):
                    for j in range(k):
                        if i != j:
                            matrix[i][j] = float(cost)
            elif true_cls == "*":
                if pred_cls not in index:
                    raise ValueError(f"penalty predicted class {pred_cls!r} not in {classes}")
                j = index[pred_cls]
                for i in range(k):
                    if i != j:
                        matrix[i][j] = float(cost)
            elif pred_cls == "*":
                if true_cls not in index:
                    raise ValueError(f"penalty true class {true_cls!r} not in {classes}")
                i = index[true_cls]
                for j in range(k):
                    if j != i:
                        matrix[i][j] = float(cost)
            else:
                if true_cls not in index:
                    raise ValueError(f"penalty true class {true_cls!r} not in {classes}")
                if pred_cls not in index:
                    raise ValueError(f"penalty predicted class {pred_cls!r} not in {classes}")
                i = index[true_cls]
                j = index[pred_cls]
                if i == j and cost != 0.0:
                    raise ValueError(f"diagonal penalty for ({true_cls!r}, {pred_cls!r}) must be 0.0")
                matrix[i][j] = float(cost)
        return cls(
            classes=classes,
            loss_matrix=tuple(tuple(row) for row in matrix),
            escalation_cost=float(escalation_cost),
            critical_loss_threshold=float(critical_loss_threshold),
            max_auto_risk=None if max_auto_risk is None else float(max_auto_risk),
        )


@dataclass(frozen=True)
class CellDecision:
    """Selective decision for a single cell under a RiskConfig."""

    action: DecisionAction
    label: str | None
    best_auto_label: str | None
    best_auto_risk: float
    expected_decision_loss: float


def bayes_decision(
    prediction: Prediction | None,
    risk: RiskConfig,
    *,
    max_auto_risk: float | None = None,
) -> CellDecision:
    """Return the Bayes-optimal auto-close or escalate decision for one cell."""
    threshold = risk.effective_threshold if max_auto_risk is None else float(max_auto_risk)
    if prediction is None:
        return CellDecision(
            action="escalate",
            label=None,
            best_auto_label=None,
            best_auto_risk=inf,
            expected_decision_loss=risk.escalation_cost,
        )

    probs = prediction.probabilities
    k = len(risk.classes)
    if len(probs) != k:
        raise ValueError(f"prediction has {len(probs)} probabilities, expected {k}")

    best_j = 0
    best_risk = inf
    for j in range(k):
        exp_loss = 0.0
        for i in range(k):
            exp_loss += probs[i] * risk.loss_matrix[i][j]
        if exp_loss < best_risk:
            best_risk = exp_loss
            best_j = j

    best_label = risk.classes[best_j]
    if best_risk <= threshold:
        return CellDecision(
            action="auto",
            label=best_label,
            best_auto_label=best_label,
            best_auto_risk=best_risk,
            expected_decision_loss=best_risk,
        )
    return CellDecision(
        action="escalate",
        label=None,
        best_auto_label=best_label,
        best_auto_risk=best_risk,
        expected_decision_loss=risk.escalation_cost,
    )


def realized_decision_loss(decision: CellDecision, true_label: str, risk: RiskConfig) -> float:
    """Offline realized loss of a selective decision given ground truth."""
    if decision.action == "escalate":
        return risk.escalation_cost
    assert decision.label is not None
    return risk.loss(true_label, decision.label)


def is_critical_miss(decision: CellDecision, true_label: str, risk: RiskConfig) -> bool:
    """True when an auto-closed cell incurs a loss at or above ``critical_loss_threshold``."""
    if decision.action != "auto" or decision.label is None or decision.label == true_label:
        return False
    return risk.loss(true_label, decision.label) >= risk.critical_loss_threshold

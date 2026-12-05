"""Mathematically faithful, auditable explainability for SCOUT decisions and fleet dispatch.

Provides exact (non-heuristic) decision explanations on top of ``phdsim.decision.risk``:
1. Exact risk attribution: decomposes ``R(y_hat | p_cal) = sum_y p_cal(y) * L(y, y_hat)``
   into per-class risk shares so engineers see *which* defect probability drove an escalation.
2. Calibration delta: compares raw uncalibrated detector vs temperature-calibrated decision,
   explicitly flagging points rescued by calibration (``flipped_by_calibration``).
3. Exact counterfactual thresholds: computes the cost-flip threshold ``c_esc*``, safety margin,
   and exact probability shift required to flip ``auto <-> escalate``.
4. Stage-2 & multi-drone fleet audit trail: records whether a follow-up drone pass resolved
   the risk and *which* drone was assigned (and why).

Pure Python standard library; serializes cleanly to JSON for external visualizers/UIs.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from typing import Any, Sequence

from phdsim.belief.semantic_terrain import Prediction
from phdsim.decision.risk import (
    CellDecision,
    DecisionAction,
    RiskConfig,
    bayes_decision,
    scale_probabilities,
)
from phdsim.fleet.dispatch import FleetDispatchPlan


@dataclass(frozen=True)
class RiskFactor:
    """Exact risk contribution of one true class ``y`` toward auto-closing with ``y_hat``."""

    true_class: str
    probability: float
    loss_if_true: float
    risk_contribution: float
    share_of_total_risk: float
    is_critical_loss: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "true_class": self.true_class,
            "probability": round(self.probability, 5),
            "loss_if_true": round(self.loss_if_true, 3),
            "risk_contribution": round(self.risk_contribution, 4),
            "share_of_total_risk": round(self.share_of_total_risk, 4),
            "is_critical_loss": self.is_critical_loss,
        }


@dataclass(frozen=True)
class CalibrationEffect:
    """Impact of post-hoc temperature calibration on a single point's decision."""

    temperature: float
    raw_action: DecisionAction
    raw_best_auto_label: str
    raw_best_auto_risk: float
    calibrated_action: DecisionAction
    calibrated_best_auto_label: str
    calibrated_best_auto_risk: float
    risk_delta: float
    flipped_decision: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "temperature": round(self.temperature, 4),
            "raw_action": self.raw_action,
            "raw_best_auto_label": self.raw_best_auto_label,
            "raw_best_auto_risk": round(self.raw_best_auto_risk, 4),
            "calibrated_action": self.calibrated_action,
            "calibrated_best_auto_label": self.calibrated_best_auto_label,
            "calibrated_best_auto_risk": round(self.calibrated_best_auto_risk, 4),
            "risk_delta": round(self.risk_delta, 4),
            "flipped_decision": self.flipped_decision,
        }


@dataclass(frozen=True)
class CounterfactualThresholds:
    """Exact analytical thresholds showing how close a point is to flipping its decision."""

    escalation_cost_flip: float
    risk_margin: float  # >0: safety cushion for auto-close; <0: excess risk causing escalation
    top_threat_class: str | None
    top_threat_prob_current: float | None
    top_threat_prob_to_escalate: float | None  # populated when action == "auto"
    confidence_to_autoclose: float | None      # populated when action == "escalate"

    def to_dict(self) -> dict[str, Any]:
        return {
            "escalation_cost_flip": round(self.escalation_cost_flip, 4),
            "risk_margin": round(self.risk_margin, 4),
            "top_threat_class": self.top_threat_class,
            "top_threat_prob_current": (
                None if self.top_threat_prob_current is None else round(self.top_threat_prob_current, 4)
            ),
            "top_threat_prob_to_escalate": (
                None if self.top_threat_prob_to_escalate is None else round(self.top_threat_prob_to_escalate, 4)
            ),
            "confidence_to_autoclose": (
                None if self.confidence_to_autoclose is None else round(self.confidence_to_autoclose, 4)
            ),
        }


@dataclass(frozen=True)
class Stage2Effect:
    """Effect of a Stage-2 close-up / secondary-sensor pass on decision risk."""

    stage1_action: DecisionAction
    stage1_risk: float
    stage2_action: DecisionAction
    stage2_risk: float
    risk_reduction: float
    resolved_escalation: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "stage1_action": self.stage1_action,
            "stage1_risk": round(self.stage1_risk, 4),
            "stage2_action": self.stage2_action,
            "stage2_risk": round(self.stage2_risk, 4),
            "risk_reduction": round(self.risk_reduction, 4),
            "resolved_escalation": self.resolved_escalation,
        }


@dataclass(frozen=True)
class DecisionExplanation:
    """Complete auditable explanation for a single inspected point."""

    point_id: int
    zone_label: str
    action: DecisionAction
    assigned_label: str | None
    best_auto_label: str
    best_auto_risk: float
    threshold: float
    reason_codes: tuple[str, ...]
    risk_breakdown: tuple[RiskFactor, ...]
    calibration: CalibrationEffect
    counterfactuals: CounterfactualThresholds
    stage2: Stage2Effect | None
    fleet_dispatch: dict[str, Any] | None
    summary_en: str
    summary_pl: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "point_id": self.point_id,
            "zone_label": self.zone_label,
            "action": self.action,
            "assigned_label": self.assigned_label,
            "best_auto_label": self.best_auto_label,
            "best_auto_risk": round(self.best_auto_risk, 4),
            "threshold": round(self.threshold, 4),
            "reason_codes": list(self.reason_codes),
            "risk_breakdown": [f.to_dict() for f in self.risk_breakdown],
            "calibration": self.calibration.to_dict(),
            "counterfactuals": self.counterfactuals.to_dict(),
            "stage2": None if self.stage2 is None else self.stage2.to_dict(),
            "fleet_dispatch": self.fleet_dispatch,
            "summary_en": self.summary_en,
            "summary_pl": self.summary_pl,
        }


@dataclass(frozen=True)
class MissionAuditSummary:
    """Mission-level explainability and fleet audit report."""

    total_points: int
    auto_closed_count: int
    escalated_count: int
    flipped_by_calibration_count: int
    stage2_rescanned_count: int
    stage2_resolved_count: int
    fleet_assigned_count: int
    fleet_unassigned_count: int
    top_escalation_drivers: tuple[dict[str, Any], ...]
    reason_code_counts: dict[str, int]

    def to_dict(self) -> dict[str, Any]:
        return {
            "total_points": self.total_points,
            "auto_closed_count": self.auto_closed_count,
            "escalated_count": self.escalated_count,
            "flipped_by_calibration_count": self.flipped_by_calibration_count,
            "stage2_rescanned_count": self.stage2_rescanned_count,
            "stage2_resolved_count": self.stage2_resolved_count,
            "fleet_assigned_count": self.fleet_assigned_count,
            "fleet_unassigned_count": self.fleet_unassigned_count,
            "top_escalation_drivers": list(self.top_escalation_drivers),
            "reason_code_counts": dict(self.reason_code_counts),
        }


# ---------------------------------------------------------------------------
# Exact counterfactual math helpers
# ---------------------------------------------------------------------------


def _decide(probs: tuple[float, ...], config: RiskConfig) -> CellDecision:
    top_i = max(range(len(probs)), key=probs.__getitem__)
    pred = Prediction(label=config.classes[top_i], probabilities=probs, observation_ids=())
    return bayes_decision(pred, config)


def _expected_risks(probs: tuple[float, ...], config: RiskConfig) -> tuple[float, ...]:
    k = len(config.classes)
    return tuple(
        sum(probs[i] * config.loss_matrix[i][j] for i in range(k))
        for j in range(k)
    )


def _min_auto_risk(probs: tuple[float, ...], config: RiskConfig) -> float:
    return min(_expected_risks(probs, config))


def _mix_toward(probs: tuple[float, ...], target_idx: int, alpha: float) -> tuple[float, ...]:
    one_minus = 1.0 - alpha
    return tuple(one_minus * p + (alpha if i == target_idx else 0.0) for i, p in enumerate(probs))


def _solve_threat_prob_to_escalate(
    cal_probs: tuple[float, ...],
    threat_idx: int,
    config: RiskConfig,
) -> float | None:
    """Exact probability of ``threat_idx`` along the mixture toward ``e_threat`` that triggers escalation."""
    threshold = config.effective_threshold
    if _min_auto_risk(cal_probs, config) > threshold:
        return cal_probs[threat_idx]
    best_a = 0.0
    best_r = _min_auto_risk(cal_probs, config)
    for k in range(1, 51):
        a = k / 50.0
        r = _min_auto_risk(_mix_toward(cal_probs, threat_idx, a), config)
        if r > best_r:
            best_r = r
            best_a = a
    if best_r <= threshold:
        return None

    lo, hi = 0.0, best_a
    for _ in range(28):
        mid = 0.5 * (lo + hi)
        if _min_auto_risk(_mix_toward(cal_probs, threat_idx, mid), config) > threshold:
            hi = mid
        else:
            lo = mid
    p_flip = _mix_toward(cal_probs, threat_idx, hi)
    return p_flip[threat_idx]


def _solve_confidence_to_autoclose(
    cal_probs: tuple[float, ...],
    best_idx: int,
    config: RiskConfig,
) -> float | None:
    """Exact probability on ``best_idx`` along the mixture toward ``e_best`` needed to auto-close safely."""
    threshold = config.effective_threshold
    if _min_auto_risk(cal_probs, config) <= threshold:
        return cal_probs[best_idx]
    lo, hi = 0.0, 1.0
    for _ in range(28):
        mid = 0.5 * (lo + hi)
        if _min_auto_risk(_mix_toward(cal_probs, best_idx, mid), config) <= threshold:
            hi = mid
        else:
            lo = mid
    p_flip = _mix_toward(cal_probs, best_idx, hi)
    return p_flip[best_idx]


# ---------------------------------------------------------------------------
# Public explainability API
# ---------------------------------------------------------------------------


def explain_point_decision(
    point_id: int,
    raw_probs: Sequence[float],
    config: RiskConfig,
    *,
    temperature: float = 1.0,
    stage2_raw_probs: Sequence[float] | None = None,
    stage2_temperature: float | None = None,
    zone_label: str = "",
    fleet_dispatch_info: dict[str, Any] | None = None,
    top_k_factors: int = 4,
) -> DecisionExplanation:
    """Produce an exact, auditable explanation for one point's SCOUT decision."""
    raw_t = tuple(float(v) for v in raw_probs)
    if len(raw_t) != len(config.classes):
        raise ValueError(f"expected {len(config.classes)} probabilities, got {len(raw_t)}")

    cal_stage1 = scale_probabilities(raw_t, temperature)
    dec_raw_s1 = _decide(raw_t, config)
    dec_cal_s1 = _decide(cal_stage1, config)

    # Apply Stage-2 reading if provided
    stage2_effect: Stage2Effect | None = None
    if stage2_raw_probs is not None:
        s2_raw = tuple(float(v) for v in stage2_raw_probs)
        if len(s2_raw) != len(config.classes):
            raise ValueError(f"expected {len(config.classes)} stage2 probabilities, got {len(s2_raw)}")
        s2_temp = temperature if stage2_temperature is None else stage2_temperature
        eff_raw = s2_raw
        eff_cal = scale_probabilities(s2_raw, s2_temp)
        eff_temp = s2_temp
        dec_raw = _decide(eff_raw, config)
        dec_final = _decide(eff_cal, config)
        stage2_effect = Stage2Effect(
            stage1_action=dec_cal_s1.action,
            stage1_risk=dec_cal_s1.best_auto_risk,
            stage2_action=dec_final.action,
            stage2_risk=dec_final.best_auto_risk,
            risk_reduction=dec_cal_s1.best_auto_risk - dec_final.best_auto_risk,
            resolved_escalation=(dec_cal_s1.action == "escalate" and dec_final.action == "auto"),
        )
    else:
        eff_raw = raw_t
        eff_cal = cal_stage1
        eff_temp = temperature
        dec_raw = dec_raw_s1
        dec_final = dec_cal_s1

    assert dec_final.best_auto_label is not None
    assert dec_raw.best_auto_label is not None
    best_idx = config.class_index(dec_final.best_auto_label)
    total_risk = dec_final.best_auto_risk
    threshold = config.effective_threshold

    # 1. Exact per-class risk decomposition
    factors_all: list[RiskFactor] = []
    for i, cls_name in enumerate(config.classes):
        loss_ij = config.loss_matrix[i][best_idx]
        contrib = eff_cal[i] * loss_ij
        if contrib <= 0.0:
            continue
        share = contrib / total_risk if total_risk > 1e-12 else 0.0
        factors_all.append(
            RiskFactor(
                true_class=cls_name,
                probability=eff_cal[i],
                loss_if_true=loss_ij,
                risk_contribution=contrib,
                share_of_total_risk=share,
                is_critical_loss=(loss_ij >= config.critical_loss_threshold),
            )
        )
    factors_all.sort(key=lambda f: (-f.risk_contribution, f.true_class))
    top_factors = tuple(factors_all[:top_k_factors])

    # 2. Calibration effect
    cal_effect = CalibrationEffect(
        temperature=eff_temp,
        raw_action=dec_raw.action,
        raw_best_auto_label=dec_raw.best_auto_label,
        raw_best_auto_risk=dec_raw.best_auto_risk,
        calibrated_action=dec_final.action,
        calibrated_best_auto_label=dec_final.best_auto_label,
        calibrated_best_auto_risk=dec_final.best_auto_risk,
        risk_delta=dec_final.best_auto_risk - dec_raw.best_auto_risk,
        flipped_decision=(dec_raw.action != dec_final.action),
    )

    # 3. Exact counterfactual thresholds
    threat_candidates = [
        (i, config.loss_matrix[i][best_idx], eff_cal[i] * config.loss_matrix[i][best_idx])
        for i in range(len(config.classes))
        if i != best_idx and config.loss_matrix[i][best_idx] > 0.0
    ]
    threat_idx: int | None = None
    if threat_candidates:
        # Pick highest actual risk driver among critical-loss classes, else highest overall driver
        crit_cands = [c for c in threat_candidates if c[1] >= config.critical_loss_threshold]
        chosen = max(crit_cands, key=lambda c: (c[2], c[1])) if crit_cands else max(threat_candidates, key=lambda c: (c[2], c[1]))
        threat_idx = chosen[0]

    prob_to_esc = (
        _solve_threat_prob_to_escalate(eff_cal, threat_idx, config)
        if (dec_final.action == "auto" and threat_idx is not None)
        else None
    )
    conf_to_close = (
        _solve_confidence_to_autoclose(eff_cal, best_idx, config)
        if dec_final.action == "escalate"
        else None
    )

    counterfactuals = CounterfactualThresholds(
        escalation_cost_flip=total_risk,
        risk_margin=threshold - total_risk,
        top_threat_class=None if threat_idx is None else config.classes[threat_idx],
        top_threat_prob_current=None if threat_idx is None else eff_cal[threat_idx],
        top_threat_prob_to_escalate=prob_to_esc,
        confidence_to_autoclose=conf_to_close,
    )

    # 4. Machine-readable reason codes + deterministic EN/PL summaries
    codes: list[str] = []
    if dec_final.action == "escalate":
        if top_factors and top_factors[0].is_critical_loss:
            codes.append("escalated_critical_tail_risk")
        else:
            codes.append("escalated_high_expected_risk")
    else:
        max_non_best_prob = max((eff_cal[i] for i in range(len(eff_cal)) if i != best_idx), default=0.0)
        if max_non_best_prob >= 0.20 and not any(f.is_critical_loss and f.risk_contribution > 0.5 * threshold for f in top_factors):
            codes.append("auto_closed_benign_ambiguity_only")
        else:
            codes.append("auto_closed_safe_margin")

    if cal_effect.flipped_decision:
        codes.append("flipped_by_calibration")
    if stage2_effect is not None:
        if stage2_effect.resolved_escalation:
            codes.append("resolved_by_stage2_followup")
        else:
            codes.append("persisted_after_stage2_followup")
    if fleet_dispatch_info is not None:
        if "drone_id" in fleet_dispatch_info:
            codes.append("assigned_to_drone")
        elif "reason_code" in fleet_dispatch_info:
            codes.append(f"fleet_{fleet_dispatch_info['reason_code']}")

    label_z = zone_label or f"#{point_id}"
    if dec_final.action == "escalate":
        if top_factors:
            tf = top_factors[0]
            summary_en = (
                f"Escalated {label_z}: best auto-close '{dec_final.best_auto_label}' carries risk "
                f"{total_risk:.2f} > threshold {threshold:.2f}. Main driver: {tf.probability * 100:.1f}% "
                f"chance of '{tf.true_class}' (loss {tf.loss_if_true:.1f}, {tf.share_of_total_risk * 100:.0f}% of risk)."
            )
            summary_pl = (
                f"Eskalacja {label_z}: zamknięcie jako '{dec_final.best_auto_label}' ma ryzyko "
                f"{total_risk:.2f} > próg {threshold:.2f}. Główny czynnik: {tf.probability * 100:.1f}% "
                f"szans na '{tf.true_class}' (kara {tf.loss_if_true:.1f}, {tf.share_of_total_risk * 100:.0f}% ryzyka)."
            )
        else:
            summary_en = f"Escalated {label_z}: expected risk {total_risk:.2f} exceeds threshold {threshold:.2f}."
            summary_pl = f"Eskalacja {label_z}: oczekiwane ryzyko {total_risk:.2f} przekracza próg {threshold:.2f}."
        if cal_effect.flipped_decision:
            summary_en += f" Calibration (T={eff_temp:.2f}) prevented an overconfident blind closure."
            summary_pl += f" Kalibracja (T={eff_temp:.2f}) zatrzymała zbyt pewne siebie zamknięcie."
    else:
        margin = threshold - total_risk
        summary_en = (
            f"Auto-closed {label_z} as '{dec_final.label}' "
            f"(risk {total_risk:.2f} <= {threshold:.2f}, safety margin +{margin:.2f})."
        )
        summary_pl = (
            f"Zamknięto automatycznie {label_z} jako '{dec_final.label}' "
            f"(ryzyko {total_risk:.2f} <= {threshold:.2f}, zapas bezpieczeństwa +{margin:.2f})."
        )
        if stage2_effect is not None and stage2_effect.resolved_escalation:
            summary_en += f" Resolved by Stage-2 follow-up (risk dropped {stage2_effect.stage1_risk:.2f} -> {total_risk:.2f})."
            summary_pl += f" Rozwiązano po dogrywce Etapu 2 (spadek ryzyka {stage2_effect.stage1_risk:.2f} -> {total_risk:.2f})."
        elif counterfactuals.top_threat_class and counterfactuals.top_threat_prob_to_escalate is not None:
            summary_en += (
                f" Would escalate only if P({counterfactuals.top_threat_class}) reached "
                f"{counterfactuals.top_threat_prob_to_escalate * 100:.1f}%."
            )
            summary_pl += (
                f" Eskalacja nastąpiłaby dopiero przy P({counterfactuals.top_threat_class}) >= "
                f"{counterfactuals.top_threat_prob_to_escalate * 100:.1f}%."
            )

    return DecisionExplanation(
        point_id=point_id,
        zone_label=label_z,
        action=dec_final.action,
        assigned_label=dec_final.label,
        best_auto_label=dec_final.best_auto_label,
        best_auto_risk=total_risk,
        threshold=threshold,
        reason_codes=tuple(codes),
        risk_breakdown=top_factors,
        calibration=cal_effect,
        counterfactuals=counterfactuals,
        stage2=stage2_effect,
        fleet_dispatch=fleet_dispatch_info,
        summary_en=summary_en,
        summary_pl=summary_pl,
    )


def explain_mission(
    points: Sequence[dict[str, Any]],
    config: RiskConfig,
    *,
    temperature: float = 1.0,
    stage2_temperature: float | None = None,
    fleet_plan: FleetDispatchPlan | None = None,
) -> tuple[tuple[DecisionExplanation, ...], MissionAuditSummary]:
    """Generate per-point decision explanations and a mission-wide audit summary.

    Each item in ``points`` should provide:
    - ``id`` (int, optional — defaults to index)
    - ``probs`` (Sequence[float])
    - optional ``stage2_probs`` (Sequence[float] | None)
    - optional ``zone_label`` (str)
    """
    dispatch_lookup: dict[int, dict[str, Any]] = {}
    if fleet_plan is not None:
        for dp in fleet_plan.drone_plans:
            for stop in dp.stops:
                dispatch_lookup[stop.target.target_id] = {
                    "status": "assigned",
                    "drone_id": dp.drone_id,
                    "model_name": dp.model_name,
                    "sequence": stop.sequence,
                    "payload_used": stop.payload_used,
                    "altitude_m": round(stop.altitude_m, 1),
                    "arrival_time_s": round(stop.arrival_time_s, 1),
                    "assignment_reason": stop.assignment_reason,
                    "assignment_note": stop.assignment_note,
                }
        for u in fleet_plan.unassigned:
            dispatch_lookup[u.target.target_id] = {
                "status": "unassigned",
                "reason_code": u.reason_code,
                "explanation": u.explanation,
            }

    explanations: list[DecisionExplanation] = []
    driver_risk_totals: dict[str, float] = {}
    reason_counts: Counter[str] = Counter()

    for idx, pt in enumerate(points):
        pid = int(pt.get("id", idx))
        expl = explain_point_decision(
            point_id=pid,
            raw_probs=pt["probs"],
            config=config,
            temperature=temperature,
            stage2_raw_probs=pt.get("stage2_probs"),
            stage2_temperature=stage2_temperature,
            zone_label=str(pt.get("zone_label", f"#{pid}")),
            fleet_dispatch_info=dispatch_lookup.get(pid),
        )
        explanations.append(expl)
        reason_counts.update(expl.reason_codes)
        if expl.action == "escalate":
            for factor in expl.risk_breakdown:
                driver_risk_totals[factor.true_class] = (
                    driver_risk_totals.get(factor.true_class, 0.0) + factor.risk_contribution
                )

    total_esc_risk = sum(driver_risk_totals.values())
    top_drivers = tuple(
        {
            "true_class": cls_name,
            "total_risk_contribution": round(val, 3),
            "share_of_escalation_risk": round(val / total_esc_risk, 4) if total_esc_risk > 1e-12 else 0.0,
        }
        for cls_name, val in sorted(driver_risk_totals.items(), key=lambda kv: (-kv[1], kv[0]))[:5]
    )

    summary = MissionAuditSummary(
        total_points=len(explanations),
        auto_closed_count=sum(1 for e in explanations if e.action == "auto"),
        escalated_count=sum(1 for e in explanations if e.action == "escalate"),
        flipped_by_calibration_count=sum(1 for e in explanations if e.calibration.flipped_decision),
        stage2_rescanned_count=sum(1 for e in explanations if e.stage2 is not None),
        stage2_resolved_count=sum(1 for e in explanations if e.stage2 is not None and e.stage2.resolved_escalation),
        fleet_assigned_count=0 if fleet_plan is None else fleet_plan.total_assigned,
        fleet_unassigned_count=0 if fleet_plan is None else len(fleet_plan.unassigned),
        top_escalation_drivers=top_drivers,
        reason_code_counts=dict(sorted(reason_counts.items())),
    )
    return tuple(explanations), summary

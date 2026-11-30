"""Offline semantic scoring. Missing predictions remain in whole-area denominators."""

from collections import Counter
from typing import Iterable

from phdsim.belief.semantic_terrain import Prediction
from phdsim.decision.risk import RiskConfig, bayes_decision, is_critical_miss, realized_decision_loss


def semantic_metrics(classes: tuple[str, ...], reference: Iterable[str],
                     estimates: Iterable[Prediction | None],
                     mask: Iterable[bool] | None = None) -> dict:
    pairs = zip(reference, estimates, strict=True)
    if mask is not None:
        pairs = (pair for pair, selected in zip(pairs, mask, strict=True) if selected)
    counts = Counter((truth, p.label if p is not None else None) for truth, p in pairs)
    if any(t not in classes or (p is not None and p not in classes) for t, p in counts):
        raise ValueError("label outside the configured class set")

    total = counts.total()
    correct = sum(counts[c, c] for c in classes)
    resolved = total - sum(counts[c, None] for c in classes)
    per_class = {}
    for c in classes:
        support = sum(n for (t, _), n in counts.items() if t == c)
        predicted = sum(n for (_, p), n in counts.items() if p == c)
        hits = counts[c, c]
        union = support + predicted - hits
        per_class[c] = {
            "support": support, "correct": hits, "unresolved": counts[c, None],
            "recall": hits / support if support else None,
            "iou": hits / union if union else None,
        }
    return {
        "cells": total, "resolved": resolved, "correct": correct,
        "coverage": resolved / total if total else None,
        "accuracy_whole_area": correct / total if total else None,
        "accuracy_resolved": correct / resolved if resolved else None,
        "per_class": per_class,
    }


def risk_decision_metrics(
    risk: RiskConfig,
    reference: Iterable[str],
    estimates: Iterable[Prediction | None],
    *,
    max_auto_risk: float | None = None,
) -> dict:
    """Offline evaluation under asymmetric error costs and selective manual escalation."""
    total = 0
    auto_closed = 0
    escalated = 0
    auto_errors = 0
    critical_misses = 0
    total_auto_error_loss = 0.0
    total_escalation_cost = 0.0

    for truth, prediction in zip(reference, estimates, strict=True):
        # Validate truth label against RiskConfig classes.
        risk.class_index(truth)
        total += 1
        decision = bayes_decision(prediction, risk, max_auto_risk=max_auto_risk)
        loss = realized_decision_loss(decision, truth, risk)
        if decision.action == "escalate":
            escalated += 1
            total_escalation_cost += loss
        else:
            auto_closed += 1
            total_auto_error_loss += loss
            if decision.label != truth:
                auto_errors += 1
            if is_critical_miss(decision, truth, risk):
                critical_misses += 1

    total_loss = total_auto_error_loss + total_escalation_cost
    return {
        "cells": total,
        "auto_closed": auto_closed,
        "escalated": escalated,
        "auto_closed_rate": auto_closed / total if total else None,
        "escalation_rate": escalated / total if total else None,
        "auto_errors": auto_errors,
        "auto_accuracy": (auto_closed - auto_errors) / auto_closed if auto_closed else None,
        "false_complete_rate": auto_errors / auto_closed if auto_closed else 0.0,
        "false_complete_whole_area": auto_errors / total if total else None,
        "critical_misses": critical_misses,
        "critical_miss_rate": critical_misses / total if total else None,
        "critical_miss_rate_auto": critical_misses / auto_closed if auto_closed else 0.0,
        "total_auto_error_loss": total_auto_error_loss,
        "total_escalation_cost": total_escalation_cost,
        "total_decision_loss": total_loss,
        "mean_decision_loss": total_loss / total if total else None,
    }


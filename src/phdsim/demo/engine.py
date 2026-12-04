"""Core SCOUT demo decision engine, baseline comparator, follow-up route planner, and KML exporter.

Wraps ``phdsim.decision.risk`` directly so every demo metric uses the exact same
Bayes-optimal selective escalation and calibration math verified in the unit tests
and real-data benchmarks.
"""

from __future__ import annotations

import math
from typing import Any

from phdsim.belief.semantic_terrain import Prediction
from phdsim.decision.risk import (
    RiskConfig,
    bayes_decision,
    is_critical_miss,
    realized_decision_loss,
    scale_probabilities,
)
from phdsim.demo.prompt_setup import MissionSetup


def _entropy(probs: tuple[float, ...]) -> float:
    return -sum(p * math.log(max(p, 1e-12)) for p in probs if p > 0.0)


def plan_followup_route(
    points: list[tuple[int, float, float]],
    *,
    depot: tuple[float, float] = (0.0, 0.0),
) -> dict[str, Any]:
    """Compute a clean nearest-neighbor + 2-opt follow-up route over selected hotspot cells.

    Each entry in ``points`` is ``(cell_index, x_m, y_m)``.
    """
    if not points:
        return {"ordered_indices": [], "waypoints": [], "distance_m": 0.0}

    remaining = list(points)
    route: list[tuple[int, float, float]] = []
    cx, cy = depot
    while remaining:
        best_i = min(
            range(len(remaining)),
            key=lambda i: (remaining[i][1] - cx) ** 2 + (remaining[i][2] - cy) ** 2,
        )
        nxt = remaining.pop(best_i)
        route.append(nxt)
        cx, cy = nxt[1], nxt[2]

    def dist(a: tuple[float, float], b: tuple[float, float]) -> float:
        return math.hypot(a[0] - b[0], a[1] - b[1])

    # Lightweight 2-opt improvement pass
    n = len(route)
    if n >= 4:
        improved = True
        iters = 0
        while improved and iters < 25:
            improved = False
            iters += 1
            for i in range(n - 2):
                p_prev = depot if i == 0 else (route[i - 1][1], route[i - 1][2])
                p_i = (route[i][1], route[i][2])
                for j in range(i + 2, n):
                    p_j = (route[j][1], route[j][2])
                    p_next = depot if j == n - 1 else (route[j + 1][1], route[j + 1][2])
                    old_d = dist(p_prev, p_i) + dist(p_j, p_next)
                    new_d = dist(p_prev, p_j) + dist(p_i, p_next)
                    if new_d + 1e-6 < old_d:
                        route[i : j + 1] = reversed(route[i : j + 1])
                        improved = True
                        break
                if improved:
                    break

    total_d = 0.0
    prev = depot
    waypoints = [{"x_m": depot[0], "y_m": depot[1], "cell_index": None, "kind": "depot"}]
    for cell_idx, x_m, y_m in route:
        total_d += dist(prev, (x_m, y_m))
        waypoints.append({"x_m": round(x_m, 2), "y_m": round(y_m, 2), "cell_index": cell_idx, "kind": "hotspot"})
        prev = (x_m, y_m)
    total_d += dist(prev, depot)
    waypoints.append({"x_m": depot[0], "y_m": depot[1], "cell_index": None, "kind": "depot"})

    return {
        "ordered_indices": [p[0] for p in route],
        "waypoints": waypoints,
        "distance_m": round(total_d, 1),
    }


def evaluate_mission_scenario(
    scenario: dict[str, Any],
    setup: MissionSetup,
    *,
    use_stage2: bool = True,
) -> dict[str, Any]:
    """Run SCOUT decision engine + matched Confidence & Argmax baselines on a mission scenario.

    Returns per-cell decisions, route geometry, comparative KPIs, and concrete examples
    where SCOUT saves critical misses or avoids wasted inspections.
    """
    risk: RiskConfig = setup.to_risk_config()
    classes = risk.classes
    cells = scenario["cells"]
    n = len(cells)
    temp = setup.temperature if setup.calibration_enabled else 1.0
    crit_set = set(setup.critical_classes) | set(setup.moderate_classes)

    # 1. Stage-1 calibrated Bayes risk per cell
    stage1_risks: list[float] = []
    stage1_labels: list[str] = []
    raw_confs: list[float] = []
    raw_argmax: list[str] = []
    cal_probs_list: list[tuple[float, ...]] = []

    for i, cell in enumerate(cells):
        raw_p = tuple(float(v) for v in cell["probs"])
        cal_p = scale_probabilities(raw_p, temp)
        cal_probs_list.append(cal_p)
        top_idx = max(range(len(raw_p)), key=raw_p.__getitem__)
        raw_confs.append(raw_p[top_idx])
        raw_argmax.append(classes[top_idx])

        dec1 = bayes_decision(Prediction(classes[top_idx], cal_p, (f"c{i}",)), risk)
        stage1_risks.append(dec1.best_auto_risk)
        stage1_labels.append(dec1.best_auto_label or classes[top_idx])

    # 2. Select targeted Stage-2 follow-up / close-up re-scan targets (top-B% expected risk)
    has_stage2_data = use_stage2 and any(cell.get("stage2_probs") is not None for cell in cells)
    k_rescan = int(round(n * setup.rescan_budget_pct / 100.0))
    order_risk = sorted(range(n), key=lambda i: (-stage1_risks[i], i))
    rescan_set = set(order_risk[:k_rescan]) if k_rescan > 0 else set()

    # 3. Compute final per-cell SCOUT decisions (after optional Stage-2 close-up / UGV observation)
    scout_cells: list[dict[str, Any]] = []
    scout_escalated_indices: list[int] = []
    scout_total_loss = 0.0
    scout_crit_misses = 0
    scout_false_alarms = 0

    for i, cell in enumerate(cells):
        rescanned = i in rescan_set
        if rescanned and has_stage2_data and cell.get("stage2_probs") is not None:
            raw_p2 = tuple(float(v) for v in cell["stage2_probs"])
            t2 = temp if setup.domain != "terrain" else (1.45 if setup.calibration_enabled else 1.0)
            eff_p = scale_probabilities(raw_p2, t2)
        else:
            eff_p = cal_probs_list[i]

        top_j = max(range(len(eff_p)), key=eff_p.__getitem__)
        dec = bayes_decision(Prediction(classes[top_j], eff_p, (f"c{i}",)), risk)

        if dec.action == "escalate":
            scout_escalated_indices.append(i)
            bucket = "escalate"
        elif rescanned:
            bucket = "rescan_resolved"
        elif dec.label in crit_set:
            bucket = "auto_fault"
        else:
            bucket = "auto_ok"

        gt = cell.get("ground_truth")
        loss_val = realized_decision_loss(dec, gt, risk) if gt else None
        crit_miss = is_critical_miss(dec, gt, risk) if gt else False
        false_alarm = bool(gt and dec.action == "auto" and gt not in crit_set and dec.label in crit_set)
        if loss_val is not None:
            scout_total_loss += loss_val
        if crit_miss:
            scout_crit_misses += 1
        if false_alarm:
            scout_false_alarms += 1

        scout_cells.append({
            "index": i,
            "row": cell["row"],
            "col": cell["col"],
            "x_m": cell["x_m"],
            "y_m": cell["y_m"],
            "bucket": bucket,
            "rescanned": rescanned,
            "action": dec.action,
            "label": dec.label,
            "best_auto_label": dec.best_auto_label,
            "best_auto_risk": round(dec.best_auto_risk, 3),
            "stage1_risk": round(stage1_risks[i], 3),
            "raw_argmax": raw_argmax[i],
            "raw_confidence": round(raw_confs[i], 3),
            "entropy": round(_entropy(eff_p), 3),
            "ground_truth": gt,
            "critical_miss": crit_miss,
            "false_alarm": false_alarm,
            "realized_loss": round(loss_val, 3) if loss_val is not None else None,
        })

    # 4. Matched-budget Market Baseline: Confidence threshold (same escalation count as SCOUT!)
    k_esc = len(scout_escalated_indices)
    conf_order = sorted(range(n), key=lambda i: (raw_confs[i], i))
    conf_esc_set = set(conf_order[:k_esc])

    conf_loss = 0.0
    conf_crit_misses = 0
    conf_false_alarms = 0
    argmax_loss = 0.0
    argmax_crit_misses = 0

    rescued_examples: list[int] = []
    saved_effort_examples: list[int] = []

    for i, cell in enumerate(cells):
        gt = cell.get("ground_truth")
        if not gt:
            continue
        pred_raw = raw_argmax[i]
        # Argmax baseline
        l_arg = risk.loss(gt, pred_raw)
        argmax_loss += l_arg
        if l_arg >= risk.critical_loss_threshold:
            argmax_crit_misses += 1

        # Confidence threshold baseline
        if i in conf_esc_set:
            conf_loss += risk.escalation_cost
        else:
            l_c = risk.loss(gt, pred_raw)
            conf_loss += l_c
            if l_c >= risk.critical_loss_threshold:
                conf_crit_misses += 1
                if not scout_cells[i]["critical_miss"]:
                    rescued_examples.append(i)
            if gt not in crit_set and pred_raw in crit_set:
                conf_false_alarms += 1

        # Cases where confidence needlessly escalated benign ambiguity, while SCOUT cleanly auto-closed
        if i in conf_esc_set and scout_cells[i]["action"] == "auto" and gt not in crit_set and not scout_cells[i]["false_alarm"]:
            saved_effort_examples.append(i)

    # 5. Follow-up route over targeted hotspots (rescanned cells, or escalated cells if budget=0)
    route_indices = sorted(rescan_set) if rescan_set else scout_escalated_indices
    route_points = [(i, float(cells[i]["x_m"]), float(cells[i]["y_m"])) for i in route_indices]
    route = plan_followup_route(route_points, depot=(0.0, 0.0))

    primary_speed = setup.agents[0].speed_mps if setup.agents else 6.0
    est_route_time_min = round((route["distance_m"] / max(primary_speed, 0.5) + len(route_indices) * 4.0) / 60.0, 1)

    has_gt = all(cell.get("ground_truth") is not None for cell in cells)
    return {
        "setup": setup.to_dict(),
        "counts": {
            "total": n,
            "rescanned": len(rescan_set),
            "escalated": k_esc,
            "auto_closed": n - k_esc,
            "auto_fault": sum(1 for c in scout_cells if c["bucket"] == "auto_fault"),
            "auto_ok": sum(1 for c in scout_cells if c["bucket"] == "auto_ok"),
        },
        "route": {
            **route,
            "estimated_time_min": est_route_time_min,
            "target_count": len(route_indices),
        },
        "comparison": {
            "has_ground_truth": has_gt,
            "scout": {
                "escalation_pct": round(100.0 * k_esc / max(n, 1), 1),
                "mean_loss": round(scout_total_loss / max(n, 1), 3) if has_gt else None,
                "critical_misses": scout_crit_misses if has_gt else None,
                "false_alarms": scout_false_alarms if has_gt else None,
            },
            "confidence_baseline": {
                "escalation_pct": round(100.0 * k_esc / max(n, 1), 1),
                "mean_loss": round(conf_loss / max(n, 1), 3) if has_gt else None,
                "critical_misses": conf_crit_misses if has_gt else None,
                "false_alarms": conf_false_alarms if has_gt else None,
            },
            "argmax_baseline": {
                "escalation_pct": 0.0,
                "mean_loss": round(argmax_loss / max(n, 1), 3) if has_gt else None,
                "critical_misses": argmax_crit_misses if has_gt else None,
            },
            "rescued_critical_indices": rescued_examples[:8],
            "saved_effort_indices": saved_effort_examples[:8],
        },
        "cells": scout_cells,
    }


def export_route_kml(
    result: dict[str, Any],
    *,
    origin_lat: float = 50.0647,
    origin_lon: float = 19.9450,
    altitude_m: float = 15.0,
) -> str:
    """Export the planned follow-up route as a standard KML mission file (DJI Pilot 2 compatible)."""
    waypoints = result["route"]["waypoints"]
    title = result["setup"]["title"]
    coords_xml: list[str] = []
    placemarks: list[str] = []

    lat_deg_per_m = 1.0 / 111320.0
    lon_deg_per_m = 1.0 / (111320.0 * math.cos(math.radians(origin_lat)))

    for idx, wp in enumerate(waypoints):
        lat = origin_lat + wp["y_m"] * lat_deg_per_m
        lon = origin_lon + wp["x_m"] * lon_deg_per_m
        coords_xml.append(f"{lon:.7f},{lat:.7f},{altitude_m:.1f}")
        if wp["kind"] == "hotspot":
            placemarks.append(
                f"    <Placemark><name>WP {idx} (cell #{wp['cell_index']})</name>"
                f"<Point><coordinates>{lon:.7f},{lat:.7f},{altitude_m:.1f}</coordinates></Point></Placemark>"
            )

    coords_str = " ".join(coords_xml)
    pms_str = "\n".join(placemarks)
    return (
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        '<kml xmlns="http://www.opengis.net/kml/2.2">\n'
        "  <Document>\n"
        f"    <name>SCOUT Follow-up Mission — {title}</name>\n"
        "    <Placemark>\n"
        "      <name>Optimized Hotspot Follow-up Path</name>\n"
        "      <LineString><altitudeMode>relativeToGround</altitudeMode>\n"
        f"        <coordinates>{coords_str}</coordinates>\n"
        "      </LineString>\n"
        "    </Placemark>\n"
        f"{pms_str}\n"
        "  </Document>\n"
        "</kml>\n"
    )

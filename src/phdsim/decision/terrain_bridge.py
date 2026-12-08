"""Thin, auditable bridge between SCOUT Terrain Forge (``scout-terrain-v1``) and the real SCOUT core.

Replaces the heuristic hotspots in ``apps/scout-terrain/terrain.mjs`` with real SCOUT outputs:
- Perception (plug-in): ``JointGMMClassifier`` fitted on disjoint ``phdsim`` seeds (terrain presets)
  or calibrated PV Overview -> Comprehensive probabilities (``pv_farm`` preset).
- Decision layer: post-hoc temperature calibration + asymmetric ``bayes_decision`` (``risk.py``).
- Explainability: exact risk attribution, calibration flips, counterfactuals, and audit report
  (``explain.py``).
- Multi-drone dispatch: ``dispatch_followup_fleet`` (``phdsim.fleet``) using the fleet size from
  the exported world.

CLI usage:
    PYTHONPATH=src python3 -m phdsim.decision.terrain_bridge world.json --out decisions.json
"""

from __future__ import annotations

import argparse
import json
import random
from math import hypot, sqrt
from pathlib import Path
from statistics import fmean
from typing import Any

from phdsim.belief.semantic_terrain import CellFeatures, Feature, Prediction
from phdsim.decision.explain import explain_mission
from phdsim.decision.risk import (
    RiskConfig,
    bayes_decision,
    is_critical_miss,
    realized_decision_loss,
    scale_probabilities,
)
from phdsim.demo.data_generator import _get_terrain_gmm, _make_overconfident_probs
from phdsim.environments.semantic_terrain import _DEFAULT_CLASSES
from phdsim.experiments.pv.pv_risk import ELECTRICAL_CLASSES, PV_CLASSES, pv_risk_config
from phdsim.fleet import (
    InspectionTarget,
    dispatch_followup_fleet,
    make_homogeneous_fleet,
    make_standard_drone_fleet,
)


_TERRAIN_PROFILES = {tc.name: tc.profiles for tc in _DEFAULT_CLASSES}


def _terrain_risk_config(escalation_cost: float = 0.85, rock_miss_loss: float = 10.0) -> RiskConfig:
    return RiskConfig.from_penalties(
        classes=("exposed_soil", "low_vegetation", "rock"),
        default_error_cost=1.0,
        escalation_cost=escalation_cost,
        critical_loss_threshold=rock_miss_loss,
        penalties=(
            ("rock", "exposed_soil", rock_miss_loss),
            ("rock", "low_vegetation", rock_miss_loss),
            ("exposed_soil", "rock", 3.0),
            ("low_vegetation", "rock", 3.0),
        ),
    )


def _cell_to_world(n: int, size_m: float, i: int, j: int) -> tuple[float, float]:
    half = size_m / 2.0
    step = size_m / (n - 1)
    return (-half + i * step, -half + j * step)


def _sample_terrain_candidates(world: dict[str, Any]) -> tuple[list[dict[str, Any]], RiskConfig, float, float]:
    """Sample candidate inspection patches from a 3D terrain grid and run frozen JointGMMClassifier."""
    grid = world["grid"]
    n = int(grid["n"])
    size_m = float(grid["size_m"])
    cell_m = float(grid["cell_size_m"])
    elev = world["elevation_m"]
    classes = world["classes"]
    class_names = world["class_names"]
    seed = int(world.get("seed", 1))
    rng = random.Random(seed ^ 0x5C007)

    water_idx = class_names.index("water") if "water" in class_names else -1
    step = max(2, n // 16)

    gmm = _get_terrain_gmm()
    raw_cands: list[dict[str, Any]] = []
    features: list[CellFeatures] = []

    for j in range(3, n - 3, step):
        for i in range(3, n - 3, step):
            k = j * n + i
            c_idx = int(classes[k])
            if c_idx == water_idx:
                continue
            cname = class_names[c_idx]
            mapped_gt = cname if cname in _TERRAIN_PROFILES else "exposed_soil"

            # Local 3D slope/roughness directly from terrain elevation_m
            center_h = float(elev[k])
            nbr_hs = [float(elev[k - 1]), float(elev[k + 1]), float(elev[k - n]), float(elev[k + n])]
            terrain_slope = sqrt(fmean((h - center_h) ** 2 for h in nbr_hs)) / max(cell_m, 1e-3)

            # Sample physical material state (includes dark-rock / dry-soil RGB ambiguity)
            profile = rng.choice(_TERRAIN_PROFILES[mapped_gt])
            rgb_noisy = tuple(
                min(1.0, max(0.0, ch + rng.gauss(0.0, 0.025)))
                for ch in profile.rgb
            )
            # Combine physical surface micro-roughness with real 3D terrain slope
            lidar_rms = max(0.005, profile.roughness_m * 1.8 + 0.15 * terrain_slope + rng.gauss(0.0, 0.015))

            x, z = _cell_to_world(n, size_m, i, j)
            raw_cands.append({
                "id": len(raw_cands),
                "x": x,
                "y": center_h,
                "z": z,
                "zone_label": f"Grid({i},{j})",
                "ground_truth": mapped_gt,
                "kind": "rock" if mapped_gt == "rock" else "terrain",
            })
            features.append(
                CellFeatures(
                    rgb=Feature(rgb_noisy, ("uav_rgb",)),
                    lidar=Feature((lidar_rms,), ("ugv_lidar",)),
                )
            )

    preds_rgb = gmm.predict(features, "rgb")
    preds_fused = gmm.predict(features, "fused")

    for cand, p1, p2 in zip(raw_cands, preds_rgb, preds_fused, strict=True):
        cand["probs"] = tuple(p1.probabilities) if p1 is not None else (1 / 3, 1 / 3, 1 / 3)
        cand["stage2_probs"] = tuple(p2.probabilities) if p2 is not None else cand["probs"]

    return raw_cands, _terrain_risk_config(), 1.25, 1.45


def _sample_pv_candidates(world: dict[str, Any]) -> tuple[list[dict[str, Any]], RiskConfig, float, float]:
    """Sample Stage-1 (Overview IR) and Stage-2 (Close-up IR) predictions for each PV table."""
    rng = random.Random(int(world.get("seed", 1)) ^ 0x9F11)
    pv_objs = [o for o in world.get("objects", []) if o.get("type") == "pv"]
    elec_list = tuple(ELECTRICAL_CLASSES)
    env_list = ("Vegetation", "Shadowing", "Soiling")

    cands: list[dict[str, Any]] = []
    for idx, obj in enumerate(pv_objs):
        roll = rng.random()
        if roll < 0.22:
            gt = rng.choice(elec_list)
            ambiguous = rng.random() < 0.45
            confuser = rng.choice(env_list + ("No-Anomaly",))
        elif roll < 0.42:
            gt = rng.choice(env_list)
            ambiguous = rng.random() < 0.35
            confuser = "No-Anomaly"
        else:
            gt = "No-Anomaly"
            ambiguous = rng.random() < 0.10
            confuser = rng.choice(env_list)

        p1 = tuple(_make_overconfident_probs(rng, PV_CLASSES, gt, confuser=confuser, ambiguous=ambiguous, sharpness=1.35))
        p2 = tuple(_make_overconfident_probs(rng, PV_CLASSES, gt, confuser=confuser, ambiguous=(ambiguous and rng.random() < 0.15), sharpness=2.25))
        cands.append({
            "id": idx,
            "x": float(obj["x"]),
            "y": float(obj.get("y", 0.0)),
            "z": float(obj["z"]),
            "zone_label": f"PV-Table-{idx + 1}",
            "ground_truth": gt,
            "kind": "pv_hotspot",
            "probs": p1,
            "stage2_probs": p2,
        })

    return cands, pv_risk_config(escalation_cost=1.5), 1.15, 1.10


def _matched_baseline_comparison(
    cands: list[dict[str, Any]],
    selected_ids: set[int],
    config: RiskConfig,
    temp1: float,
    temp2: float,
) -> dict[str, Any]:
    """Fair matched-budget comparison on the exact same candidates: SCOUT vs Confidence vs Argmax."""
    n = len(cands)
    if n == 0:
        return {"n_candidates": 0}

    scout_loss = scout_crit = 0.0
    scout_esc_count = 0
    raw_confs: list[tuple[float, int]] = []

    for idx, c in enumerate(cands):
        rescanned = c["id"] in selected_ids
        eff_p = scale_probabilities(c["stage2_probs"], temp2) if rescanned else scale_probabilities(c["probs"], temp1)
        top_i = max(range(len(eff_p)), key=eff_p.__getitem__)
        dec = bayes_decision(Prediction(config.classes[top_i], eff_p, ()), config)
        if dec.action == "escalate":
            scout_esc_count += 1
        gt = c["ground_truth"]
        scout_loss += realized_decision_loss(dec, gt, config)
        if is_critical_miss(dec, gt, config):
            scout_crit += 1

        p_raw = c["probs"]
        raw_confs.append((max(p_raw), idx))

    # Confidence baseline gets the exact same number of escalations as SCOUT
    raw_confs.sort(key=lambda t: (t[0], t[1]))
    conf_esc_set = {idx for _, idx in raw_confs[:scout_esc_count]}

    conf_loss = conf_crit = arg_loss = arg_crit = 0.0
    for idx, c in enumerate(cands):
        gt = c["ground_truth"]
        p_raw = c["probs"]
        top_i = max(range(len(p_raw)), key=p_raw.__getitem__)
        pred_label = config.classes[top_i]
        loss_auto = config.loss(gt, pred_label)
        crit_auto = loss_auto >= config.critical_loss_threshold
        arg_loss += loss_auto
        if crit_auto:
            arg_crit += 1

        if idx in conf_esc_set:
            conf_loss += config.escalation_cost
        else:
            conf_loss += loss_auto
            if crit_auto:
                conf_crit += 1

    return {
        "n_candidates": n,
        "rescanned_hotspots": len(selected_ids),
        "escalated_count": scout_esc_count,
        "scout": {"mean_loss": round(scout_loss / n, 4), "critical_misses": int(scout_crit)},
        "confidence_baseline": {"mean_loss": round(conf_loss / n, 4), "critical_misses": int(conf_crit)},
        "raw_argmax": {"mean_loss": round(arg_loss / n, 4), "critical_misses": int(arg_crit)},
    }


def evaluate_terrain_world(
    world: dict[str, Any],
    *,
    max_hotspots: int | None = None,
    calibration_enabled: bool = True,
    miss_cost: float | None = None,
    escalation_cost: float | None = None,
) -> dict[str, Any]:
    """Run real SCOUT decision, explainability, and multi-drone dispatch on a ``scout-terrain-v1`` world."""
    if world.get("format") != "scout-terrain-v1":
        raise ValueError(f"unsupported world format {world.get('format')!r}; expected 'scout-terrain-v1'")

    preset = str(world.get("preset", "hills"))
    fleet_cfg = world.get("fleet", {})
    target_count = int(fleet_cfg.get("hotspots", 10)) if max_hotspots is None else int(max_hotspots)
    n_uavs = max(1, int(fleet_cfg.get("uavs", 2)))
    size_m = float(world["grid"]["size_m"])
    min_sep = size_m / max(4.0, sqrt(max(1, target_count)) * 2.2)

    if preset == "pv_farm":
        cands, risk_cfg, t1, t2 = _sample_pv_candidates(world)
        if miss_cost is not None or escalation_cost is not None:
            mc = 15.0 if miss_cost is None else float(miss_cost)
            ec = 1.5 if escalation_cost is None else float(escalation_cost)
            risk_cfg = pv_risk_config(
                escalation_cost=ec,
                miss_severe_loss=mc,
                miss_moderate_loss=max(3.0, round(0.65 * mc, 2)),
            )
        req_cap = "thermal_ir"
        fleet = make_homogeneous_fleet(n_uavs, capability="thermal_ir", name=f"PV Fleet ({n_uavs}x UAV)")
    else:
        cands, risk_cfg, t1, t2 = _sample_terrain_candidates(world)
        if miss_cost is not None or escalation_cost is not None:
            risk_cfg = _terrain_risk_config(
                escalation_cost=0.85 if escalation_cost is None else float(escalation_cost),
                rock_miss_loss=10.0 if miss_cost is None else float(miss_cost),
            )
        req_cap = "lidar"
        n_detail = max(1, n_uavs // 2)
        n_scouts = max(0, n_uavs - n_detail)
        fleet = make_standard_drone_fleet(
            n_scouts=n_scouts,
            n_inspectors=n_detail,
            inspector_sensor="lidar",
            name=f"Terrain Fleet ({n_uavs}x UAV)",
        )

    eff_t1 = t1 if calibration_enabled else 1.0
    eff_t2 = t2 if calibration_enabled else 1.0

    # Score every candidate by real calibrated Stage-1 Bayes risk
    scored: list[tuple[float, dict[str, Any]]] = []
    for c in cands:
        cal_p = scale_probabilities(c["probs"], eff_t1)
        top_i = max(range(len(cal_p)), key=cal_p.__getitem__)
        dec = bayes_decision(Prediction(risk_cfg.classes[top_i], cal_p, ()), risk_cfg)
        c["stage1_risk"] = dec.best_auto_risk
        c["stage1_best_label"] = dec.best_auto_label
        scored.append((dec.best_auto_risk, c))

    scored.sort(key=lambda pair: (-pair[0], pair[1]["id"]))

    # Select spatially separated highest-risk hotspots (matching scout-terrain geometry)
    selected: list[dict[str, Any]] = []
    for _, cand in scored:
        if len(selected) >= target_count:
            break
        if any(hypot(o["x"] - cand["x"], o["z"] - cand["z"]) < min_sep for o in selected):
            continue
        selected.append(cand)

    selected_ids = {c["id"] for c in selected}

    # Multi-drone follow-up dispatch for selected hotspots
    base = world.get("base", {"x": 0.0, "z": 0.0})
    targets = [
        InspectionTarget(
            target_id=c["id"],
            x_m=c["x"] - float(base.get("x", 0.0)),
            y_m=c["z"] - float(base.get("z", 0.0)),
            priority=float(c["stage1_risk"]),
            required_capability=req_cap,
            zone_label=c["zone_label"],
        )
        for c in selected
    ]
    fleet_plan = dispatch_followup_fleet(fleet, targets)

    # Exact auditable explanations for selected hotspots (including Stage-2 resolution & drone assignment)
    mission_pts = [
        {
            "id": c["id"],
            "zone_label": c["zone_label"],
            "probs": c["probs"],
            "stage2_probs": c["stage2_probs"],
        }
        for c in selected
    ]
    explanations, audit = explain_mission(
        mission_pts,
        risk_cfg,
        temperature=eff_t1,
        stage2_temperature=eff_t2,
        fleet_plan=fleet_plan,
    )
    expl_by_id = {e.point_id: e for e in explanations}

    # Normalize risk to [0.35, 1.0] for drop-in visual compatibility with terrain.mjs
    max_r = max((c["stage1_risk"] for c in selected), default=1.0)
    min_r = min((c["stage1_risk"] for c in selected), default=0.0)
    span_r = max(max_r - min_r, 1e-6)

    hotspots_out: list[dict[str, Any]] = []
    for hid, c in enumerate(selected):
        expl = expl_by_id[c["id"]]
        norm_risk = 0.35 + 0.65 * (c["stage1_risk"] - min_r) / span_r
        hotspots_out.append({
            "id": hid,
            "source_candidate_id": c["id"],
            "x": round(c["x"], 2),
            "y": round(c["y"], 2),
            "z": round(c["z"], 2),
            "risk": round(norm_risk, 3),
            "stage1_bayes_risk": round(c["stage1_risk"], 4),
            "kind": c["kind"],
            "label": expl.risk_breakdown[0].true_class if expl.risk_breakdown else expl.best_auto_label,
            "action_after_stage2": expl.action,
            "flipped_by_calibration": expl.calibration.flipped_decision,
            "explanation": expl.to_dict(),
        })

    comparison = _matched_baseline_comparison(cands, selected_ids, risk_cfg, eff_t1, eff_t2)

    return {
        "format": "scout-terrain-decisions-v1",
        "source_preset": preset,
        "source_seed": world.get("seed"),
        "calibration_enabled": calibration_enabled,
        "temperatures": {"stage1": eff_t1, "stage2": eff_t2},
        "hotspots": hotspots_out,
        "fleet_plan": fleet_plan.to_dict(),
        "audit": audit.to_dict(),
        "comparison": comparison,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run real SCOUT decisions & explainability on a scout-terrain-v1 JSON.")
    parser.add_argument("world_json", type=Path, help="Path to exported scout-terrain-v1 JSON file")
    parser.add_argument("--out", type=Path, default=None, help="Optional output path for scout-terrain-decisions-v1 JSON")
    parser.add_argument("--hotspots", type=int, default=None, help="Override maximum number of hotspots")
    args = parser.parse_args()

    world = json.loads(args.world_json.read_text(encoding="utf-8"))
    result = evaluate_terrain_world(world, max_hotspots=args.hotspots)

    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"Saved {len(result['hotspots'])} SCOUT decisions -> {args.out}")
    else:
        print(json.dumps(result["comparison"], ensure_ascii=False, indent=2))
        for h in result["hotspots"][:3]:
            print(f"  [#{h['id']}] {h['explanation']['summary_pl']}")


if __name__ == "__main__":
    main()

"""Minimal, plug-in benchmark runner for SCOUT semantic missions (immediate shared map)."""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable
import csv
from dataclasses import asdict
import json
from pathlib import Path
from statistics import fmean
from typing import Any

from phdsim.belief.semantic_gmm import JointGMMClassifier
from phdsim.belief.semantic_mlp import MultimodalMLPClassifier
from phdsim.belief.semantic_terrain import (
    ALL_MODES,
    MODES,
    Capture,
    CellFeatures,
    Grid,
    Mode,
    Prediction,
    SemanticEstimator,
    TerrainClassifier,
    extract_features,
)
from phdsim.decision.acquisition.semantic import AerialPlanner, AerialSettings
from phdsim.decision.acquisition.semantic_rover import MIN_RGB_ENTROPY, SelectiveRoverPlanner
from phdsim.decision.acquisition.semantic_voi import (
    DEFAULT_MIN_SITE_GAIN,
    DEFAULT_PRIOR_STRENGTH,
    DEFAULT_PROB_BINS,
    CrossModalGainEstimator,
    SelectiveRoverVoIPlanner,
)
from phdsim.decision.comm import COMM_TYPES, FUSION_MODES, build_comm, validate_comm_params
from phdsim.decision.estimator import ESTIMATOR_TYPES, build_estimator, validate_estimator_params
from phdsim.decision.planner import PLANNER_TYPES, build_planner, validate_planner_params
from phdsim.decision.propagation import PROPAGATION_TYPES, build_propagator, validate_propagation_params
from phdsim.decision.sampler import SAMPLER_TYPES, build_sampler, validate_sampler_params
from phdsim.environments.semantic_terrain import SemanticTerrain, TerrainConfig, generate_terrain
from phdsim.evaluation.semantic_terrain import semantic_metrics
from phdsim.experiments.scout.bench_config import BenchConfig, ClassifierSpec, ComponentSpec, FleetSpec, VariantSpec
from phdsim.experiments.scout.decentralized_mission import fleet_start_positions, run_decentralized_mission
from phdsim.experiments.scout.provenance import source_identity
from phdsim.experiments.scout.semantic_mission import (
    AERIAL_SENSORS,
    LABELS,
    LAYER_LABELS,
    ROVER_SENSOR_HEIGHT_M,
    GroundTransit,
    Task,
    as_capture,
    class_labels,
    display_xy,
    fixed_drone_tasks,
    fixed_tasks,
    observe,
    replay_tasks,
)
from phdsim.planning.coverage_sweep import Plot, SweepRobot, plan_multi_robot_sweep, regular_sites
from phdsim.planning.x500_trajectory import MODEL_ID, SECONDS_PER_TICK, x500_level_travel_ticks
from phdsim.sensors.semantic_terrain import CaptureConditions


ClassifierFactory = Callable[[tuple[str, ...], list[tuple[str, CellFeatures]], dict[str, Any]], SemanticEstimator]


def _fit_gaussian(classes: tuple[str, ...], examples: list[tuple[str, CellFeatures]], params: dict[str, Any]):
    if params:
        raise ValueError(f"gaussian classifier does not accept parameters: {sorted(params)}")
    return TerrainClassifier.fit(classes, examples)


def _fit_gmm(classes: tuple[str, ...], examples: list[tuple[str, CellFeatures]], params: dict[str, Any]):
    allowed = {"n_components", "n_iters", "seed"}
    unknown = set(params) - allowed
    if unknown:
        raise ValueError(f"unknown gmm parameters: {sorted(unknown)}")
    return JointGMMClassifier.fit(
        classes,
        examples,
        n_components=params.get("n_components", 3),
        n_iters=params.get("n_iters", 25),
        seed=params.get("seed", 0),
    )


def _fit_mlp(classes: tuple[str, ...], examples: list[tuple[str, CellFeatures]], params: dict[str, Any]):
    allowed = {"hidden_dim", "epochs", "batch_size", "lr", "l2", "max_train_samples", "seed"}
    unknown = set(params) - allowed
    if unknown:
        raise ValueError(f"unknown mlp parameters: {sorted(unknown)}")
    return MultimodalMLPClassifier.fit(
        classes,
        examples,
        hidden_dim=params.get("hidden_dim", 16),
        epochs=params.get("epochs", 25),
        batch_size=params.get("batch_size", 64),
        lr=params.get("lr", 0.03),
        l2=params.get("l2", 1e-3),
        max_train_samples=params.get("max_train_samples", 3000),
        seed=params.get("seed", 0),
    )


CLASSIFIER_REGISTRY: dict[str, ClassifierFactory] = {
    "gaussian": _fit_gaussian,
    "gmm": _fit_gmm,
    "mlp": _fit_mlp,
}


def collect_training_examples(
    config: TerrainConfig,
    fit_seeds: tuple[int, ...],
    *,
    include_thermal: bool = False,
) -> list[tuple[str, CellFeatures]]:
    grid = Grid(config.width, config.height, config.cell_size_m)
    plot = Plot(config.width, config.height, config.cell_size_m)
    sites = regular_sites(plot, (7, 7))
    sensors = ("rgb", "lidar", "thermal") if include_thermal else ("rgb", "lidar")
    examples: list[tuple[str, CellFeatures]] = []
    for seed in fit_seeds:
        terrain = generate_terrain(seed, config)
        captures: list[Capture] = []
        for tick, site in enumerate(sites, start=1):
            task = Task("training-pair", site.xy, site.footprint, tick - 1, tick, sensors, 3.0)
            captures.extend(as_capture(o) for o in observe(terrain.fields, task, seed, CaptureConditions()))
        examples.extend(zip(class_labels(terrain), extract_features(grid, captures), strict=True))
    return examples


def fit_registered_classifier(
    spec: ClassifierSpec,
    config: TerrainConfig,
    examples: list[tuple[str, CellFeatures]],
) -> SemanticEstimator:
    if spec.type not in CLASSIFIER_REGISTRY:
        raise ValueError(f"unknown classifier {spec.type!r}; available: {sorted(CLASSIFIER_REGISTRY)}")
    classes = tuple(cls.name for cls in config.classes)
    return CLASSIFIER_REGISTRY[spec.type](classes, examples, spec.params)


def _make_drones(plot: Plot, fleet: FleetSpec) -> tuple[SweepRobot, ...]:
    starts = fleet_start_positions(plot, fleet.num_drones)
    return tuple(
        SweepRobot(
            f"drone-{i}",
            xy,
            None,
            2,
            0.8,
            2,
            fleet.drone_energy_budget,
            x500_level_travel_ticks,
        )
        for i, xy in enumerate(starts, start=1)
    )


def _make_rovers(plot: Plot, fleet: FleetSpec) -> tuple[SweepRobot, ...]:
    starts = fleet_start_positions(plot, fleet.num_rovers)
    return tuple(
        SweepRobot(
            f"rover-{i}",
            xy,
            fleet.rover_speed_m_per_tick,
            2,
            0.4,
            1,
            fleet.rover_energy_budget,
        )
        for i, xy in enumerate(starts, start=1)
    )


PolicyHandler = Callable[
    [Grid, Plot, SemanticEstimator, FleetSpec, dict[str, Any], Callable[[Task], tuple[Capture, ...]]],
    tuple[list[dict], list[dict], list[Capture], dict[Mode, tuple[Prediction | None, ...]], dict[str, Any]],
]


def _policy_rgb_only(grid, plot, model, fleet, params, capture_task):
    drones = _make_drones(plot, fleet)
    tasks, summary = fixed_drone_tasks(
        plot, drones, {d.agent_id: ("rgb",) for d in drones}, fleet.initial_altitude_m, fleet.drone_fov_deg,
    )
    agents = [
        {"id": d.agent_id, "label": "Dron RGB", "start_xy": display_xy(d.start_xy),
         "start_altitude_m": fleet.initial_altitude_m, "flight_model": MODEL_ID}
        for d in drones
    ]
    frames, captures, predictions = replay_tasks(grid, model, agents, tasks, capture_task)
    summary["rover_visits"] = 0
    return agents, frames, captures, predictions, summary


def _policy_selective_rovers_entropy(grid, plot, model, fleet, params, capture_task):
    drones = _make_drones(plot, fleet)
    rovers = _make_rovers(plot, fleet)
    tasks, summary = fixed_drone_tasks(
        plot, drones, {d.agent_id: ("rgb",) for d in drones}, fleet.initial_altitude_m, fleet.drone_fov_deg,
    )
    agents = [
        {"id": d.agent_id, "label": "Dron RGB", "start_xy": display_xy(d.start_xy),
         "start_altitude_m": fleet.initial_altitude_m, "flight_model": MODEL_ID}
        for d in drones
    ]
    agents.extend({"id": r.agent_id, "label": "Łazik LiDAR", "start_xy": display_xy(r.start_xy)} for r in rovers)

    ground_makespan = (
        plan_multi_robot_sweep(plot, regular_sites(plot, fleet.rover_footprint), rovers).makespan_ticks
        if rovers
        else 0
    )
    last_drone_tick = max((t.finish_tick for t in tasks), default=0)
    deadline = int(params.get("deadline_tick", max(last_drone_tick, ground_makespan)))
    min_entropy = float(params.get("min_rgb_entropy", MIN_RGB_ENTROPY))
    planner = SelectiveRoverPlanner(
        plot, rovers, deadline, min_rgb_entropy=min_entropy, rover_footprint=fleet.rover_footprint,
    )
    rover_visits = 0

    def choose_tasks(tick: int, estimates: dict[Mode, tuple[Prediction | None, ...]], pending: list[Task]) -> list[Task]:
        nonlocal rover_visits
        commitments = tuple((t.agent_id, t.footprint) for t in pending if t.sensors == ("lidar",))
        assignments = planner.dispatch(tick, estimates["rgb"], estimates["lidar"], commitments)
        selected: list[Task] = []
        for assignment in assignments:
            cap = assignment.capture
            rover_visits += 1
            selected.append(
                Task(
                    assignment.agent_id,
                    cap.site.xy,
                    cap.site.footprint,
                    cap.start_tick,
                    cap.finish_tick,
                    ("lidar",),
                    ROVER_SENSOR_HEIGHT_M,
                    nominal_footprint_wh=fleet.rover_footprint,
                    ground_transit=GroundTransit(assignment.origin_xy, cap.arrival_tick),
                )
            )
        return selected

    frames, captures, predictions = replay_tasks(grid, model, agents, tasks, capture_task, choose_tasks=choose_tasks)
    summary["energy_reserved"].update(planner.energy_reserved)
    summary["rover_visits"] = rover_visits
    summary["rover_min_rgb_entropy"] = min_entropy
    return agents, frames, captures, predictions, summary


def _policy_full_ground_sweep(grid, plot, model, fleet, params, capture_task):
    drones = _make_drones(plot, fleet)
    rovers = _make_rovers(plot, fleet)
    tasks, summary = fixed_drone_tasks(
        plot, drones, {d.agent_id: ("rgb",) for d in drones}, fleet.initial_altitude_m, fleet.drone_fov_deg,
    )
    agents = [
        {"id": d.agent_id, "label": "Dron RGB", "start_xy": display_xy(d.start_xy),
         "start_altitude_m": fleet.initial_altitude_m, "flight_model": MODEL_ID}
        for d in drones
    ]
    agents.extend({"id": r.agent_id, "label": "Łazik LiDAR", "start_xy": display_xy(r.start_xy)} for r in rovers)

    ground_plan = (
        plan_multi_robot_sweep(plot, regular_sites(plot, fleet.rover_footprint), rovers)
        if rovers
        else None
    )
    rover_visits = 0
    for route in (ground_plan.routes if ground_plan is not None else ()):
        origin = next(r.start_xy for r in rovers if r.agent_id == route.agent_id)
        for cap in route.captures:
            rover_visits += 1
            tasks.append(
                Task(
                    route.agent_id,
                    cap.site.xy,
                    cap.site.footprint,
                    cap.start_tick,
                    cap.finish_tick,
                    ("lidar",),
                    ROVER_SENSOR_HEIGHT_M,
                    nominal_footprint_wh=fleet.rover_footprint,
                    ground_transit=GroundTransit(origin, cap.arrival_tick),
                )
            )
            origin = cap.site.xy
        summary["energy_reserved"][route.agent_id] = route.energy

    frames, captures, predictions = replay_tasks(grid, model, agents, tasks, capture_task)
    summary["rover_visits"] = rover_visits
    return agents, frames, captures, predictions, summary


def _policy_fixed_sweep(grid, plot, model, fleet, params, capture_task):
    agents, tasks, summary = fixed_tasks(
        plot, include_drones=True, initial_altitude_m=fleet.initial_altitude_m, drone_fov_deg=fleet.drone_fov_deg,
    )
    frames, captures, predictions = replay_tasks(grid, model, agents, tasks, capture_task)
    summary["rover_visits"] = sum(1 for t in tasks if t.agent_id.startswith("rover"))
    return agents, frames, captures, predictions, summary


def _policy_adaptive_aerial(grid, plot, model, fleet, params, capture_task):
    altitudes = tuple(float(v) for v in params.get("altitudes_m", AerialSettings.altitudes_m))
    time_budget = int(params.get("time_budget", AerialSettings.time_budget))
    settings = AerialSettings(
        altitudes_m=altitudes,
        fov_deg=fleet.drone_fov_deg,
        initial_altitude_m=fleet.initial_altitude_m,
        time_budget=time_budget,
    )
    agents, tasks, summary = fixed_tasks(
        plot, include_drones=False, initial_altitude_m=settings.initial_altitude_m, drone_fov_deg=settings.fov_deg,
    )
    drones = _make_drones(plot, fleet)
    planner = AerialPlanner(plot, drones, settings)

    def capture_and_record(task: Task) -> tuple[Capture, ...]:
        observed = capture_task(task)
        if task.agent_id in AERIAL_SENSORS:
            planner.record_samples(task.standoff_m, (s.xy for c in observed for s in c.samples))
        return observed

    def choose_tasks(tick: int, estimates: dict[Mode, tuple[Prediction | None, ...]], pending: list[Task]) -> list[Task]:
        commitments = tuple((t.agent_id, t.footprint) for t in pending)
        return [
            Task(
                choice.agent_id, choice.view.site.xy, choice.view.site.footprint, tick,
                choice.finish_tick, AERIAL_SENSORS[choice.agent_id], choice.view.standoff_m,
                choice.view.nominal_footprint_wh, choice.transit,
            )
            for choice in planner.dispatch(tick, estimates["fused"], commitments)
        ]

    frames, captures, predictions = replay_tasks(
        grid, model, agents, tasks, capture_and_record, choose_tasks=choose_tasks,
    )
    summary["energy_reserved"].update(planner.energy_reserved)
    summary["rover_visits"] = sum(1 for t in tasks if t.agent_id.startswith("rover"))
    summary["aerial_measurements_by_altitude_m"] = dict(Counter(
        t["standoff_m"] for f in frames for t in f["completed"] if "standoff_m" in t
    ))
    return agents, frames, captures, predictions, summary


def fit_cross_modal_gain_estimator(
    terrain_cfg: TerrainConfig,
    cal_seeds: tuple[int, ...],
    model: SemanticEstimator,
    fleet: FleetSpec,
    conditions: CaptureConditions,
    *,
    bins: int = DEFAULT_PROB_BINS,
    prior_strength: float = DEFAULT_PRIOR_STRENGTH,
) -> CrossModalGainEstimator:
    """Calibrate expected LiDAR accuracy gain on held-out cal_seeds using only model outputs."""
    if not cal_seeds:
        raise ValueError("selective_rovers_voi requires nonempty seeds.cal (disjoint from fit and test)")
    grid = Grid(terrain_cfg.width, terrain_cfg.height, terrain_cfg.cell_size_m)
    plot = Plot(grid.width, grid.height, grid.cell_size_m)
    drones = _make_drones(plot, fleet)
    rovers = _make_rovers(plot, fleet)
    drone_tasks, _ = fixed_drone_tasks(
        plot, drones, {d.agent_id: ("rgb",) for d in drones}, fleet.initial_altitude_m, fleet.drone_fov_deg,
    )
    ground_plan = (
        plan_multi_robot_sweep(plot, regular_sites(plot, fleet.rover_footprint), rovers)
        if rovers
        else None
    )
    rover_tasks = [
        Task(
            route.agent_id,
            cap.site.xy,
            cap.site.footprint,
            cap.start_tick,
            cap.finish_tick,
            ("lidar",),
            ROVER_SENSOR_HEIGHT_M,
            nominal_footprint_wh=fleet.rover_footprint,
        )
        for route in (ground_plan.routes if ground_plan is not None else ())
        for cap in route.captures
    ]

    cal_examples: list[tuple[Prediction, int]] = []
    for seed in cal_seeds:
        terrain = generate_terrain(seed, terrain_cfg)
        reference = class_labels(terrain)
        rgb_caps = [as_capture(o) for t in drone_tasks for o in observe(terrain.fields, t, seed, conditions)]
        lidar_caps = [as_capture(o) for t in rover_tasks for o in observe(terrain.fields, t, seed, conditions)]
        rgb_preds = model.predict(extract_features(grid, rgb_caps), "rgb")
        fused_preds = model.predict(extract_features(grid, rgb_caps + lidar_caps), "fused")
        for truth, p_rgb, p_fused in zip(reference, rgb_preds, fused_preds, strict=True):
            if p_rgb is None:
                continue
            rgb_ok = int(p_rgb.label == truth)
            fused_ok = int(p_fused is not None and p_fused.label == truth)
            cal_examples.append((p_rgb, fused_ok - rgb_ok))

    return CrossModalGainEstimator.fit(cal_examples, bins=bins, prior_strength=prior_strength)


def _policy_selective_rovers_voi(grid, plot, model, fleet, params, capture_task):
    gain_estimator = params.get("_gain_estimator")
    if not isinstance(gain_estimator, CrossModalGainEstimator):
        raise ValueError("selective_rovers_voi requires a calibrated CrossModalGainEstimator")

    drones = _make_drones(plot, fleet)
    rovers = _make_rovers(plot, fleet)
    tasks, summary = fixed_drone_tasks(
        plot, drones, {d.agent_id: ("rgb",) for d in drones}, fleet.initial_altitude_m, fleet.drone_fov_deg,
    )
    agents = [
        {"id": d.agent_id, "label": "Dron RGB", "start_xy": display_xy(d.start_xy),
         "start_altitude_m": fleet.initial_altitude_m, "flight_model": MODEL_ID}
        for d in drones
    ]
    agents.extend({"id": r.agent_id, "label": "Łazik LiDAR", "start_xy": display_xy(r.start_xy)} for r in rovers)

    ground_makespan = (
        plan_multi_robot_sweep(plot, regular_sites(plot, fleet.rover_footprint), rovers).makespan_ticks
        if rovers
        else 0
    )
    last_drone_tick = max((t.finish_tick for t in tasks), default=0)
    deadline = int(params.get("deadline_tick", max(last_drone_tick, ground_makespan)))
    min_site_gain = float(params.get("min_site_gain", DEFAULT_MIN_SITE_GAIN))
    planner = SelectiveRoverVoIPlanner(
        plot,
        rovers,
        deadline,
        gain_estimator,
        min_site_gain=min_site_gain,
        rover_footprint=fleet.rover_footprint,
    )
    rover_visits = 0

    def choose_tasks(tick: int, estimates: dict[Mode, tuple[Prediction | None, ...]], pending: list[Task]) -> list[Task]:
        nonlocal rover_visits
        commitments = tuple((t.agent_id, t.footprint) for t in pending if t.sensors == ("lidar",))
        assignments = planner.dispatch(tick, estimates["rgb"], estimates["lidar"], commitments)
        selected: list[Task] = []
        for assignment in assignments:
            cap = assignment.capture
            rover_visits += 1
            selected.append(
                Task(
                    assignment.agent_id,
                    cap.site.xy,
                    cap.site.footprint,
                    cap.start_tick,
                    cap.finish_tick,
                    ("lidar",),
                    ROVER_SENSOR_HEIGHT_M,
                    nominal_footprint_wh=fleet.rover_footprint,
                    ground_transit=GroundTransit(assignment.origin_xy, cap.arrival_tick),
                )
            )
        return selected

    frames, captures, predictions = replay_tasks(grid, model, agents, tasks, capture_task, choose_tasks=choose_tasks)
    summary["energy_reserved"].update(planner.energy_reserved)
    summary["rover_visits"] = rover_visits
    summary["voi_min_site_gain"] = min_site_gain
    return agents, frames, captures, predictions, summary


DEFAULT_SAMPLER_SPEC = ComponentSpec("regular_grid")
DEFAULT_ESTIMATOR_SPEC = ComponentSpec("entropy")
DEFAULT_PLANNER_SPEC = ComponentSpec("greedy")
DEFAULT_COMM_SPEC = ComponentSpec("broadcast_all")
DEFAULT_UAV_PLANNER_SPEC = ComponentSpec("fixed_sweep")
DEFAULT_UAV_SAMPLER_SPEC = ComponentSpec("regular_grid", {"altitudes_m": [6.0, 2.0]})
DEFAULT_UAV_ESTIMATOR_SPEC = ComponentSpec("aerial_uncertainty", {"min_fused_entropy": 0.45})
DEFAULT_PROPAGATION_SPEC = ComponentSpec("none")


def _resolve_decentralized_components(
    variant: VariantSpec,
    config: BenchConfig | None = None,
) -> dict[str, ComponentSpec]:
    sampler = variant.sampler or (config.sampler if config is not None else None) or DEFAULT_SAMPLER_SPEC
    estimator = variant.estimator or (config.estimator if config is not None else None) or DEFAULT_ESTIMATOR_SPEC
    planner = variant.planner or (config.planner if config is not None else None) or DEFAULT_PLANNER_SPEC
    comm = variant.comm or (config.comm if config is not None else None) or DEFAULT_COMM_SPEC
    uav_planner = (
        variant.uav_planner or (config.uav_planner if config is not None else None) or DEFAULT_UAV_PLANNER_SPEC
    )
    uav_sampler = (
        variant.uav_sampler or (config.uav_sampler if config is not None else None) or DEFAULT_UAV_SAMPLER_SPEC
    )
    uav_estimator = (
        variant.uav_estimator or (config.uav_estimator if config is not None else None) or DEFAULT_UAV_ESTIMATOR_SPEC
    )
    propagation = (
        variant.propagation or (config.propagation if config is not None else None) or DEFAULT_PROPAGATION_SPEC
    )
    return {
        "sampler": sampler,
        "estimator": estimator,
        "planner": planner,
        "comm": comm,
        "uav_sampler": uav_sampler,
        "uav_estimator": uav_estimator,
        "uav_planner": uav_planner,
        "propagation": propagation,
    }


def _policy_decentralized(grid, plot, model, fleet, params, capture_task):
    sampler_spec = params.get("_sampler_spec", DEFAULT_SAMPLER_SPEC)
    estimator_spec = params.get("_estimator_spec", DEFAULT_ESTIMATOR_SPEC)
    planner_spec = params.get("_planner_spec", DEFAULT_PLANNER_SPEC)
    comm_spec = params.get("_comm_spec", DEFAULT_COMM_SPEC)
    uav_planner_spec = params.get("_uav_planner_spec", DEFAULT_UAV_PLANNER_SPEC)
    uav_sampler_spec = params.get("_uav_sampler_spec", DEFAULT_UAV_SAMPLER_SPEC)
    uav_estimator_spec = params.get("_uav_estimator_spec", DEFAULT_UAV_ESTIMATOR_SPEC)
    propagation_spec = params.get("_propagation_spec", DEFAULT_PROPAGATION_SPEC)

    sampler = build_sampler(sampler_spec.type, sampler_spec.params, footprint_wh=fleet.rover_footprint)
    propagator = build_propagator(propagation_spec.type, propagation_spec.params)
    estimator = build_estimator(
        estimator_spec.type,
        estimator_spec.params,
        gain_estimator=params.get("_gain_estimator"),
        propagator=propagator,
    )
    planner = build_planner(planner_spec.type, planner_spec.params)
    comm = build_comm(comm_spec.type, comm_spec.params)

    uav_sampler = None
    uav_estimator = None
    uav_planner = None
    uav_min_alt = 2.0
    if uav_planner_spec.type != "fixed_sweep":
        uav_sampler = build_sampler(uav_sampler_spec.type, uav_sampler_spec.params, footprint_wh=fleet.rover_footprint)
        uav_alts = getattr(uav_sampler, "altitudes_m", None)
        if uav_alts:
            uav_min_alt = min(uav_alts)
        uav_est_params = dict(uav_estimator_spec.params)
        if uav_estimator_spec.type == "aerial_uncertainty" and "min_altitude_m" not in uav_est_params:
            uav_est_params["min_altitude_m"] = uav_min_alt
        uav_estimator = build_estimator(
            uav_estimator_spec.type,
            uav_est_params,
            gain_estimator=params.get("_uav_gain_estimator"),
        )
        uav_planner = build_planner(uav_planner_spec.type, uav_planner_spec.params)

    deadline = params.get("deadline_tick")
    if deadline is not None:
        deadline = int(deadline)

    agents, frames, base_predictions, summary = run_decentralized_mission(
        grid,
        plot,
        model,
        fleet,
        sampler=sampler,
        estimator=estimator,
        planner=planner,
        comm=comm,
        capture_task=capture_task,
        deadline_tick=deadline,
        uav_sampler=uav_sampler,
        uav_estimator=uav_estimator,
        uav_planner=uav_planner,
        uav_min_altitude_m=uav_min_alt,
        propagator=propagator,
        record_replay=bool(params.get("_record_replay", True)),
    )
    return agents, frames, [], base_predictions, summary


POLICY_REGISTRY: dict[str, PolicyHandler] = {
    "rgb_only": _policy_rgb_only,
    "selective_rovers_entropy": _policy_selective_rovers_entropy,
    "selective_rovers_voi": _policy_selective_rovers_voi,
    "full_ground_sweep": _policy_full_ground_sweep,
    "fixed_sweep": _policy_fixed_sweep,
    "adaptive_aerial": _policy_adaptive_aerial,
    "decentralized": _policy_decentralized,
}


def run_variant_seed(
    seed: int,
    terrain: SemanticTerrain,
    model: SemanticEstimator,
    variant: VariantSpec,
    fleet: FleetSpec,
    conditions: CaptureConditions,
    *,
    record_replay: bool = False,
    policy_context: dict[str, Any] | None = None,
) -> tuple[dict | None, dict]:
    if variant.policy not in POLICY_REGISTRY:
        raise ValueError(f"unknown policy {variant.policy!r}; available: {sorted(POLICY_REGISTRY)}")
    grid = Grid(terrain.fields.width, terrain.fields.height, terrain.fields.cell_size_m)
    plot = Plot(grid.width, grid.height, grid.cell_size_m)

    def capture_task(task: Task) -> tuple[Capture, ...]:
        return tuple(as_capture(obs) for obs in observe(terrain.fields, task, seed, conditions))

    extra_context = dict(policy_context or {})
    if variant.policy == "decentralized":
        resolved = _resolve_decentralized_components(variant)
        for key, spec in resolved.items():
            extra_context.setdefault(f"_{key}_spec", spec)
        extra_context["_record_replay"] = record_replay

    params = {**variant.policy_params, **extra_context}
    agents, frames, _, predictions, summary = POLICY_REGISTRY[variant.policy](
        grid, plot, model, fleet, params, capture_task,
    )

    reference = class_labels(terrain)
    has_thermal = "thermal" in fleet.resolved_rover_modalities()
    eval_modes = ALL_MODES if has_thermal else MODES
    whole_metrics = {
        mode: semantic_metrics(model.classes, reference, predictions[mode], None)
        for mode in eval_modes
        if mode in predictions
    }
    energy_map = summary.get("energy_reserved", {})
    drone_energy = sum(v for k, v in energy_map.items() if k.startswith("drone"))
    rover_energy = sum(v for k, v in energy_map.items() if k.startswith("rover"))

    run_summary = {
        "seed": seed,
        "variant": variant.name,
        "policy": variant.policy,
        "elapsed_ticks": frames[-1]["tick"],
        "accuracy_whole_area": whole_metrics["fused"]["accuracy_whole_area"],
        "coverage": whole_metrics["fused"]["coverage"],
        "rgb_accuracy_whole_area": whole_metrics["rgb"]["accuracy_whole_area"],
        "rover_visits": summary.get("rover_visits", 0),
        "drone_visits": summary.get("drone_visits", 0),
        "drone_energy": drone_energy,
        "rover_energy": rover_energy,
        "sent_messages": summary.get("sent_messages", 0),
        "sent_cells": summary.get("sent_cells", 0),
        "sent_base_cells": summary.get("sent_base_cells", 0),
        "sent_peer_cells": summary.get("sent_peer_cells", 0),
        "sent_anchors": summary.get("sent_anchors", 0),
        "propagated_cells": summary.get("propagated_cells", 0),
        "blocked_consistency": summary.get("blocked_consistency", 0),
        "estimator_calls": summary.get("estimator_calls", 0),
        "plan_ms": round(float(summary.get("plan_ms", 0.0)), 4),
        "metrics": whole_metrics,
    }
    if "per_agent_visits" in summary:
        run_summary["per_agent_visits"] = summary["per_agent_visits"]

    replay = None
    if record_replay:
        replay_modes = tuple(mode for mode in eval_modes if mode in predictions)
        categories = [{"id": name, "label": LABELS.get(name, name.replace("_", " "))} for name in model.classes]
        replay = {
            "schema": "scout-replay-v1",
            "title": f"SCOUT · {variant.label} · seed {seed}",
            "seconds_per_tick": SECONDS_PER_TICK,
            "grid": asdict(grid),
            "agents": agents,
            "frames": frames,
            "layers": [
                {"id": mode, "label": LAYER_LABELS[mode], "kind": "categorical", "categories": categories}
                for mode in replay_modes
            ] + [{"id": "confidence", "label": "Pewność fuzji (szacunek modelu)", "kind": "scalar", "domain": [0, 1]}],
            "reference_layers": {mode: reference for mode in replay_modes},
        }
    return replay, run_summary


def _format_fleet_tag(fleet: FleetSpec) -> str:
    if fleet.rover_modalities:
        parts = [f"{fleet.num_drones}U"]
        n_lidar = sum(1 for m in fleet.rover_modalities if m == "lidar")
        n_thermal = sum(1 for m in fleet.rover_modalities if m == "thermal")
        if n_lidar:
            parts.append(f"{n_lidar}L")
        if n_thermal:
            parts.append(f"{n_thermal}T")
        if not n_lidar and not n_thermal:
            parts.append("0G")
        return "+".join(parts)
    return f"{fleet.num_drones}U+{fleet.num_rovers}G"


def _unwrap_propagated_spec(spec: ComponentSpec) -> ComponentSpec:
    if spec.type != "propagated":
        return spec
    base_raw = spec.params.get("base", {"type": "voi_table", "params": {}})
    if isinstance(base_raw, dict):
        return ComponentSpec(str(base_raw.get("type", "voi_table")), dict(base_raw.get("params", {})))
    return spec


def _needs_offline_voi(spec: ComponentSpec) -> bool:
    inner = _unwrap_propagated_spec(spec)
    return inner.type == "voi_table" or (
        inner.type == "online_voi" and bool(inner.params.get("use_offline_prior", False))
    )


def _voi_params(spec: ComponentSpec) -> dict[str, Any]:
    return _unwrap_propagated_spec(spec).params


def _estimator_display_name(spec: ComponentSpec) -> str:
    if spec.type != "propagated":
        return spec.type
    inner = _unwrap_propagated_spec(spec)
    return f"prop({inner.type})"


def run_benchmark(config: BenchConfig, output_dir: Path) -> dict:
    """Run all configured variants on paired test seeds and write reports + replays."""
    terrain_cfg = config.terrain.to_terrain_config()
    cal_conditions = CaptureConditions(occluded_cells=config.terrain.occluded_cells())
    test_conditions = CaptureConditions(
        illumination=config.terrain.test_illumination,
        occluded_cells=config.terrain.occluded_cells(),
    )

    for variant in config.variants:
        if variant.policy not in POLICY_REGISTRY:
            raise ValueError(f"unknown policy {variant.policy!r}; available: {sorted(POLICY_REGISTRY)}")
        clf_spec = variant.classifier or config.classifier
        if clf_spec.type not in CLASSIFIER_REGISTRY:
            raise ValueError(f"unknown classifier {clf_spec.type!r}; available: {sorted(CLASSIFIER_REGISTRY)}")
        if variant.policy == "selective_rovers_voi" and not config.seeds.cal:
            raise ValueError("selective_rovers_voi requires nonempty seeds.cal (disjoint from fit and test)")
        variant_fleet = variant.fleet or config.fleet
        if variant.policy == "decentralized":
            unknown_pp = set(variant.policy_params) - {"deadline_tick"}
            if unknown_pp:
                raise ValueError(f"variant {variant.name!r}: unknown decentralized policy_params: {sorted(unknown_pp)}")
            comp = _resolve_decentralized_components(variant, config)
            validate_sampler_params(
                comp["sampler"].type, comp["sampler"].params, footprint_wh=variant_fleet.rover_footprint,
            )
            validate_estimator_params(comp["estimator"].type, comp["estimator"].params)
            validate_planner_params(comp["planner"].type, comp["planner"].params)
            validate_comm_params(comp["comm"].type, comp["comm"].params)
            validate_propagation_params(comp["propagation"].type, comp["propagation"].params)
            if _needs_offline_voi(comp["estimator"]) and not config.seeds.cal:
                raise ValueError(f"decentralized {comp['estimator'].type} estimator requires nonempty seeds.cal (disjoint from fit and test)")
            uav_planner_spec = comp["uav_planner"]
            if uav_planner_spec.type != "fixed_sweep":
                validate_planner_params(uav_planner_spec.type, uav_planner_spec.params)
                validate_sampler_params(
                    comp["uav_sampler"].type, comp["uav_sampler"].params, footprint_wh=variant_fleet.rover_footprint,
                )
                validate_estimator_params(comp["uav_estimator"].type, comp["uav_estimator"].params)
                if _needs_offline_voi(comp["uav_estimator"]) and not config.seeds.cal:
                    raise ValueError(f"decentralized uav {comp['uav_estimator'].type} estimator requires nonempty seeds.cal")
            elif uav_planner_spec.params:
                raise ValueError(f"fixed_sweep uav_planner does not accept parameters: {sorted(uav_planner_spec.params)}")

    include_thermal = any(
        "thermal" in (v.fleet or config.fleet).rover_modalities for v in config.variants
    )
    examples = collect_training_examples(terrain_cfg, config.seeds.fit, include_thermal=include_thermal)
    model_cache: dict[tuple[str, str], SemanticEstimator] = {}
    voi_cache: dict[tuple[str, str, int, float, float, float, tuple[int, int]], CrossModalGainEstimator] = {}

    def get_model(spec: ClassifierSpec) -> SemanticEstimator:
        key = (spec.type, json.dumps(spec.params, sort_keys=True))
        if key not in model_cache:
            model_cache[key] = fit_registered_classifier(spec, terrain_cfg, examples)
        return model_cache[key]

    def get_voi(
        spec: ClassifierSpec, model: SemanticEstimator, params: dict[str, Any], cal_fleet: FleetSpec,
    ) -> CrossModalGainEstimator:
        bins = int(params.get("prob_bins", DEFAULT_PROB_BINS))
        prior = float(params.get("offline_prior_strength", params.get("prior_strength", DEFAULT_PRIOR_STRENGTH)))
        key = (
            spec.type,
            json.dumps(spec.params, sort_keys=True),
            bins,
            prior,
            cal_fleet.initial_altitude_m,
            cal_fleet.drone_fov_deg,
            cal_fleet.rover_footprint,
        )
        if key not in voi_cache:
            voi_cache[key] = fit_cross_modal_gain_estimator(
                terrain_cfg, config.seeds.cal, model, cal_fleet, cal_conditions, bins=bins, prior_strength=prior,
            )
        return voi_cache[key]

    terrains = {seed: generate_terrain(seed, terrain_cfg) for seed in config.seeds.test}
    replay_seeds = set(config.save_replays_for_seeds)

    output_dir.mkdir(parents=True, exist_ok=False)
    variant_reports: list[dict] = []
    saved_replays: list[dict] = []

    for variant in config.variants:
        clf_spec = variant.classifier or config.classifier
        variant_fleet = variant.fleet or config.fleet
        fleet_tag = _format_fleet_tag(variant_fleet)
        model = get_model(clf_spec)
        policy_context: dict[str, Any] = {}
        resolved_components: dict[str, str] = {}
        if variant.policy == "selective_rovers_voi":
            policy_context["_gain_estimator"] = get_voi(clf_spec, model, variant.policy_params, config.fleet)
        elif variant.policy == "decentralized":
            comp = _resolve_decentralized_components(variant, config)
            for key, spec in comp.items():
                policy_context[f"_{key}_spec"] = spec
            resolved_components = {
                "sampler": comp["sampler"].type,
                "estimator": _estimator_display_name(comp["estimator"]),
                "planner": comp["planner"].type,
                "comm": comp["comm"].type,
                "fusion_mode": comp["comm"].params.get("fusion_mode", "features_at_base"),
                "uav_planner": comp["uav_planner"].type,
                "propagation": comp["propagation"].type,
            }
            if _needs_offline_voi(comp["estimator"]) or (
                comp["uav_planner"].type != "fixed_sweep" and _needs_offline_voi(comp["uav_estimator"])
            ):
                cal_fleet = FleetSpec(
                    drone_fov_deg=variant_fleet.drone_fov_deg,
                    initial_altitude_m=variant_fleet.initial_altitude_m,
                    drone_energy_budget=config.fleet.drone_energy_budget,
                    rover_speed_m_per_tick=config.fleet.rover_speed_m_per_tick,
                    rover_energy_budget=config.fleet.rover_energy_budget,
                    rover_footprint=variant_fleet.rover_footprint,
                    num_drones=config.fleet.num_drones,
                    num_rovers=config.fleet.num_rovers,
                )
                if _needs_offline_voi(comp["estimator"]):
                    policy_context["_gain_estimator"] = get_voi(clf_spec, model, _voi_params(comp["estimator"]), cal_fleet)
                if comp["uav_planner"].type != "fixed_sweep" and _needs_offline_voi(comp["uav_estimator"]):
                    policy_context["_uav_gain_estimator"] = get_voi(clf_spec, model, _voi_params(comp["uav_estimator"]), cal_fleet)

        per_seed: list[dict] = []
        variant_dir = output_dir / variant.name
        replay_index = 0

        for seed in config.seeds.test:
            want_replay = seed in replay_seeds
            replay, run_summary = run_variant_seed(
                seed,
                terrains[seed],
                model,
                variant,
                variant_fleet,
                test_conditions,
                record_replay=want_replay,
                policy_context=policy_context,
            )
            per_seed.append(run_summary)
            if replay is not None:
                variant_dir.mkdir(parents=True, exist_ok=True)
                filename = "mission.json" if replay_index == 0 else f"mission-{seed}.json"
                replay_path = variant_dir / filename
                replay_path.write_text(json.dumps(replay, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
                saved_replays.append({
                    "variant": variant.name,
                    "label": variant.label,
                    "seed": seed,
                    "path": str(replay_path.relative_to(output_dir).as_posix()),
                })
                replay_index += 1

        variant_reports.append({
            "name": variant.name,
            "label": variant.label,
            "policy": variant.policy,
            "classifier": clf_spec.type,
            "fleet": fleet_tag,
            **resolved_components,
            "mean_accuracy": round(fmean(r["accuracy_whole_area"] for r in per_seed), 6),
            "mean_rgb_accuracy": round(fmean(r["rgb_accuracy_whole_area"] for r in per_seed), 6),
            "mean_coverage": round(fmean(r["coverage"] for r in per_seed), 6),
            "mean_rover_visits": round(fmean(r["rover_visits"] for r in per_seed), 3),
            "mean_drone_visits": round(fmean(r["drone_visits"] for r in per_seed), 3),
            "mean_drone_energy": round(fmean(r["drone_energy"] for r in per_seed), 3),
            "mean_rover_energy": round(fmean(r["rover_energy"] for r in per_seed), 3),
            "mean_elapsed_ticks": round(fmean(r["elapsed_ticks"] for r in per_seed), 3),
            "mean_sent_messages": round(fmean(r["sent_messages"] for r in per_seed), 3),
            "mean_sent_cells": round(fmean(r["sent_cells"] for r in per_seed), 3),
            "mean_sent_base_cells": round(fmean(r["sent_base_cells"] for r in per_seed), 3),
            "mean_sent_peer_cells": round(fmean(r["sent_peer_cells"] for r in per_seed), 3),
            "mean_sent_anchors": round(fmean(r["sent_anchors"] for r in per_seed), 3),
            "mean_propagated_cells": round(fmean(r["propagated_cells"] for r in per_seed), 3),
            "mean_blocked_consistency": round(fmean(r["blocked_consistency"] for r in per_seed), 3),
            "mean_estimator_calls": round(fmean(r["estimator_calls"] for r in per_seed), 3),
            "mean_plan_ms": round(fmean(r["plan_ms"] for r in per_seed), 3),
            "runs": per_seed,
        })

    rgb_ref = next((v["mean_accuracy"] for v in variant_reports if v["policy"] == "rgb_only"), None)
    for report in variant_reports:
        baseline = rgb_ref if rgb_ref is not None else report["mean_rgb_accuracy"]
        report["delta_vs_rgb_pp"] = round((report["mean_accuracy"] - baseline) * 100.0, 3)

    provenance = source_identity(("cli/scout_bench.py", "evaluation/semantic_terrain.py"))
    comparison = {
        "schema": "scout-bench-v1",
        "name": config.name,
        "description": config.description,
        "git_head": provenance["git_head"],
        "scout_source_sha256": provenance["scout_source_sha256"],
        "terrain": asdict(config.terrain),
        "seeds": {
            "fit": list(config.seeds.fit),
            "cal": list(config.seeds.cal),
            "test": list(config.seeds.test),
        },
        "variants": variant_reports,
        "replays": saved_replays,
    }

    (output_dir / "resolved_config.json").write_text(
        json.dumps(config.to_dict(), indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8",
    )
    (output_dir / "comparison.json").write_text(
        json.dumps(comparison, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8",
    )

    csv_fields = [
        "name", "label", "policy", "classifier", "fleet",
        "uav_planner", "sampler", "estimator", "planner", "comm", "fusion_mode", "propagation",
        "mean_accuracy", "delta_vs_rgb_pp", "mean_coverage",
        "mean_drone_visits", "mean_rover_visits", "mean_rover_energy", "mean_drone_energy",
        "mean_elapsed_ticks", "mean_sent_messages", "mean_sent_cells",
        "mean_sent_anchors", "mean_propagated_cells", "mean_blocked_consistency",
        "mean_estimator_calls", "mean_plan_ms",
    ]
    with (output_dir / "summary.csv").open("w", newline="", encoding="utf-8") as fp:
        writer = csv.DictWriter(fp, fieldnames=csv_fields)
        writer.writeheader()
        for v in variant_reports:
            writer.writerow({k: v.get(k, "") for k in csv_fields})
    return comparison


def format_comparison_table(comparison: dict) -> str:
    show_dec = any(
        v.get("policy") == "decentralized"
        or v.get("mean_sent_cells", 0) > 0
        or v.get("mean_estimator_calls", 0) > 0
        for v in comparison["variants"]
    )
    fleets = {v.get("fleet") for v in comparison["variants"] if v.get("fleet")}
    show_fleet = len(fleets) > 1 or any(f != "2U+2G" for f in fleets)
    show_uav = any(
        v.get("uav_planner") not in (None, "", "fixed_sweep")
        for v in comparison["variants"]
    )
    show_fusion = any(
        v.get("fusion_mode") not in (None, "", "features_at_base")
        for v in comparison["variants"]
    )
    show_prop = any(
        v.get("propagation") not in (None, "", "none")
        for v in comparison["variants"]
    )
    if show_dec:
        lead = ["Variant"]
        if show_fleet:
            lead.append("Fleet")
        if show_uav:
            lead.append("UAV")
        lead.extend(["Sampler", "Estimator", "Planner", "Comm"])
        if show_fusion:
            lead.append("Fusion")
        if show_prop:
            lead.append("Prop")
        left_cols = set(range(len(lead)))
        metrics_hdr = ["Acc %", "Δ RGB"]
        if show_uav:
            metrics_hdr.append("UAV E")
        metrics_hdr.extend(["Visits", "Rov E", "Ticks", "Cells"])
        if show_prop:
            metrics_hdr.extend(["PropC", "BlkC"])
        metrics_hdr.extend(["Eval", "ms"])
        headers = tuple(lead + metrics_hdr)
    else:
        headers = ("Variant", "Acc %", "Δ RGB", "Cov %", "Visits", "Rov E", "Ticks")
        left_cols = {0}

    rows = []
    for v in comparison["variants"]:
        if show_dec:
            row = [v["name"]]
            if show_fleet:
                row.append(v.get("fleet", "-"))
            if show_uav:
                row.append(v.get("uav_planner", "-"))
            row.extend([
                v.get("sampler", "-"),
                v.get("estimator", "-"),
                v.get("planner", "-"),
                v.get("comm", "-"),
            ])
            if show_fusion:
                row.append(v.get("fusion_mode", "-"))
            if show_prop:
                row.append(v.get("propagation", "-"))
            row.extend([
                f"{v['mean_accuracy'] * 100:5.2f}",
                f"{v['delta_vs_rgb_pp']:+5.2f}",
            ])
            if show_uav:
                row.append(f"{v['mean_drone_energy']:5.2f}")
            row.extend([
                f"{v['mean_rover_visits']:5.2f}",
                f"{v['mean_rover_energy']:5.2f}",
                f"{v['mean_elapsed_ticks']:5.1f}",
                f"{v.get('mean_sent_cells', 0.0):6.1f}",
            ])
            if show_prop:
                row.extend([
                    f"{v.get('mean_propagated_cells', 0.0):5.1f}",
                    f"{v.get('mean_blocked_consistency', 0.0):4.1f}",
                ])
            row.extend([
                f"{v.get('mean_estimator_calls', 0.0):5.1f}",
                f"{v.get('mean_plan_ms', 0.0):5.2f}",
            ])
            rows.append(tuple(row))
        else:
            rows.append((
                v["name"],
                f"{v['mean_accuracy'] * 100:5.2f}",
                f"{v['delta_vs_rgb_pp']:+5.2f}",
                f"{v['mean_coverage'] * 100:5.1f}",
                f"{v['mean_rover_visits']:5.2f}",
                f"{v['mean_rover_energy']:5.2f}",
                f"{v['mean_elapsed_ticks']:5.1f}",
            ))
    widths = [max(len(h), *(len(r[i]) for r in rows)) for i, h in enumerate(headers)]
    sep = "  "
    lines = [
        sep.join(h.ljust(widths[i]) if i in left_cols else h.rjust(widths[i]) for i, h in enumerate(headers)),
        sep.join("-" * w for w in widths),
    ]
    for r in rows:
        lines.append(sep.join(r[i].ljust(widths[i]) if i in left_cols else r[i].rjust(widths[i]) for i, _ in enumerate(headers)))
    return "\n".join(lines)


def plugin_catalog() -> dict[str, list[str]]:
    return {
        "classifiers": sorted(CLASSIFIER_REGISTRY),
        "policies": sorted(POLICY_REGISTRY),
        "samplers": sorted(SAMPLER_TYPES),
        "estimators": sorted(ESTIMATOR_TYPES),
        "planners": sorted(PLANNER_TYPES),
        "uav_planners": sorted(("fixed_sweep", *PLANNER_TYPES)),
        "comms": sorted(COMM_TYPES),
        "fusion_modes": list(FUSION_MODES),
        "propagations": sorted(PROPAGATION_TYPES),
    }

"""Decentralized 5-step multi-agent semantic mission loop for UAV + UGV + passive base.

Each robot (drone or rover) maintains only its own local map updated from local
captures and explicitly delivered peer messages. Both UAVs (when given an active
uav_planner) and UGVs share the exact same 5-step loop:
    capture -> local predict/fuse -> plan (from local map) -> select outgoing -> deliver.
End-of-mission accuracy is evaluated strictly on the map assembled at ``base``.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Callable
from time import perf_counter
from typing import Any

from phdsim.belief.semantic_terrain import (
    ALL_MODES,
    MODES,
    Capture,
    Grid,
    Mode,
    Prediction,
    SemanticEstimator,
    extract_features,
)
from phdsim.decision.acquisition.semantic import footprint_indices
from phdsim.decision.comm import BASE_ID, AgentRole, CommPolicy, route_anchors
from phdsim.decision.estimator import CandidateEstimator
from phdsim.decision.planner import RoverPlanner
from phdsim.decision.propagation import CrossModalPropagator, NonePropagator
from phdsim.decision.sampler import CandidateSampler
from phdsim.decision.types import (
    ROVER_SENSOR_HEIGHT_M,
    AgentMapState,
    CandidateSite,
    CellPredictionUpdate,
    Message,
    PeerIntent,
    ReferenceAnchor,
    RoverState,
    ScoredCandidate,
)
from phdsim.experiments.scout.bench_config import FleetSpec
from phdsim.experiments.scout.semantic_mission import (
    GroundTransit,
    Task,
    display_xy,
    fixed_drone_tasks,
)
from phdsim.core.grid import Cell
from phdsim.planning.coverage_sweep import CaptureSite, Plot, SweepRobot, plan_multi_robot_sweep, regular_sites
from phdsim.planning.x500_trajectory import MODEL_ID, x500_level_travel_ticks


def _bayes_fuse(classes: tuple[str, ...], rgb_pred: Prediction, lidar_pred: Prediction) -> Prediction:
    """Combine marginal RGB and LiDAR class distributions under a uniform class prior."""
    products = [p * q for p, q in zip(rgb_pred.probabilities, lidar_pred.probabilities, strict=True)]
    total = sum(products)
    if total > 0.0:
        probs = tuple(v / total for v in products)
    else:
        probs = tuple(
            0.5 * (p + q) for p, q in zip(rgb_pred.probabilities, lidar_pred.probabilities, strict=True)
        )
    best_idx = max(range(len(classes)), key=lambda i: (probs[i], -i))
    ids = tuple(sorted(set(rgb_pred.observation_ids) | set(lidar_pred.observation_ids)))
    return Prediction(classes[best_idx], probs, ids)


def _bayes_fuse_many(classes: tuple[str, ...], preds: list[Prediction]) -> Prediction:
    """Combine two or more marginal modality distributions under a uniform class prior."""
    if len(preds) == 1:
        return preds[0]
    n_classes = len(classes)
    products = [1.0] * n_classes
    ids: set[str] = set()
    for p in preds:
        ids.update(p.observation_ids)
        for i, v in enumerate(p.probabilities):
            products[i] *= v
    total = sum(products)
    if total > 0.0:
        probs = tuple(v / total for v in products)
    else:
        probs = tuple(1.0 / n_classes for _ in range(n_classes))
    best_idx = max(range(n_classes), key=lambda i: (probs[i], -i))
    return Prediction(classes[best_idx], probs, tuple(sorted(ids)))


class _LocalBelief:
    """Per-agent or base local semantic map rebuilt lazily from captures, predictions, and anchors."""

    def __init__(self, grid: Grid, model: SemanticEstimator, propagator: CrossModalPropagator):
        self.grid = grid
        self.model = model
        self.propagator = propagator
        self._captures: list[Capture] = []
        self._seen_ids: set[str] = set()
        self._has_thermal_capture = False
        self._pred_rgb: dict[int, tuple[int, Prediction, tuple[float, float, float] | None]] = {}
        self._pred_lidar: dict[int, Prediction] = {}
        self._pred_thermal: dict[int, Prediction] = {}
        self._pred_fused: dict[int, Prediction] = {}
        self._anchors: list[ReferenceAnchor] = []
        n = grid.width * grid.height
        empty = (None,) * n
        self._predictions: dict[Mode, tuple[Prediction | None, ...]] = {
            "rgb": empty,
            "lidar": empty,
            "thermal": empty,
            "fused": empty,
        }
        self._rgb_features: tuple[tuple[float, float, float] | None, ...] = empty
        self._propagated_cells: frozenset[int] = frozenset()
        self._prop_stats: dict[str, int] = {"propagated_cells": 0, "blocked_consistency": 0}
        self._dirty = False

    def ingest(self, captures: tuple[Capture, ...]) -> bool:
        changed = False
        for capture in captures:
            if capture.observation_id in self._seen_ids:
                continue
            self._seen_ids.add(capture.observation_id)
            self._captures.append(capture)
            if capture.modality == "thermal":
                self._has_thermal_capture = True
            changed = True
        if changed:
            self._dirty = True
        return changed

    def ingest_predictions(self, updates: tuple[CellPredictionUpdate, ...]) -> bool:
        changed = False
        for upd in updates:
            idx = self.grid.index(upd.xy)
            if upd.mode == "rgb":
                prev = self._pred_rgb.get(idx)
                if prev is None or upd.resolution_cells <= prev[0]:
                    self._pred_rgb[idx] = (upd.resolution_cells, upd.prediction, upd.rgb)
                    changed = True
            elif upd.mode == "lidar":
                self._pred_lidar[idx] = upd.prediction
                changed = True
            elif upd.mode == "thermal":
                self._pred_thermal[idx] = upd.prediction
                changed = True
            elif upd.mode == "fused":
                prev = self._pred_fused.get(idx)
                if prev is None or max(upd.prediction.probabilities) >= max(prev.probabilities):
                    self._pred_fused[idx] = upd.prediction
                    changed = True
        if changed:
            self._dirty = True
        return changed

    def ingest_anchors(self, anchors: tuple[ReferenceAnchor, ...]) -> bool:
        if not anchors:
            return False
        self._anchors.extend(anchors)
        self._dirty = True
        return True

    def _rebuild_if_dirty(self) -> None:
        if not self._dirty:
            return

        n = self.grid.width * self.grid.height
        if self._captures:
            features = extract_features(self.grid, tuple(self._captures))
            rgb = list(self.model.predict(features, "rgb"))
            lidar = list(self.model.predict(features, "lidar"))
            thermal = list(self.model.predict(features, "thermal")) if self._has_thermal_capture else [None] * n
            fused = list(self.model.predict(features, "fused"))
            rgb_feats: list[tuple[float, float, float] | None] = [
                (f.rgb.values[0], f.rgb.values[1], f.rgb.values[2]) if f.rgb is not None else None
                for f in features
            ]
        else:
            rgb = [None] * n
            lidar = [None] * n
            thermal = [None] * n
            fused = [None] * n
            rgb_feats = [None] * n

        if self._pred_rgb or self._pred_lidar or self._pred_thermal or self._pred_fused:
            for idx, (_, pred, rgb_cue) in self._pred_rgb.items():
                if rgb[idx] is None:
                    rgb[idx] = pred
                if rgb_feats[idx] is None and rgb_cue is not None:
                    rgb_feats[idx] = rgb_cue
            for idx, pred in self._pred_lidar.items():
                if lidar[idx] is None:
                    lidar[idx] = pred
            for idx, pred in self._pred_thermal.items():
                if thermal[idx] is None:
                    thermal[idx] = pred
            for idx in range(n):
                if idx in self._pred_fused:
                    fused[idx] = self._pred_fused[idx]
                elif fused[idx] is None or not self._captures:
                    avail = [p for p in (rgb[idx], lidar[idx], thermal[idx]) if p is not None]
                    if len(avail) >= 2:
                        fused[idx] = _bayes_fuse_many(self.model.classes, avail)
                    elif len(avail) == 1:
                        fused[idx] = avail[0]

        rgb_t = tuple(rgb)
        lidar_t = tuple(lidar)
        thermal_t = tuple(thermal)
        fused_t = tuple(fused)
        rgb_feats_t = tuple(rgb_feats)

        if self._anchors:
            direct_ground_t = tuple(
                lidar[i]
                if lidar[i] is not None
                else (thermal[i] if thermal[i] is not None else self._pred_fused.get(i))
                for i in range(n)
            )
            fused_t, propagated_cells, prop_stats = self.propagator.propagate(
                self.model.classes,
                self.grid,
                rgb_feats_t,
                rgb_t,
                direct_ground_t,
                fused_t,
                tuple(self._anchors),
            )
        else:
            propagated_cells = frozenset()
            prop_stats = {"propagated_cells": 0, "blocked_consistency": 0}

        self._rgb_features = rgb_feats_t
        self._propagated_cells = propagated_cells
        self._prop_stats = prop_stats
        self._predictions = {
            "rgb": rgb_t,
            "lidar": lidar_t,
            "thermal": thermal_t,
            "fused": fused_t,
        }
        self._dirty = False

    def estimates(self) -> dict[Mode, tuple[Prediction | None, ...]]:
        self._rebuild_if_dirty()
        return self._predictions

    def rgb_features(self) -> tuple[tuple[float, float, float] | None, ...]:
        self._rebuild_if_dirty()
        return self._rgb_features

    def propagated_cells(self) -> frozenset[int]:
        self._rebuild_if_dirty()
        return self._propagated_cells

    def prop_stats(self) -> dict[str, int]:
        self._rebuild_if_dirty()
        return self._prop_stats


def fleet_start_positions(plot: Plot, count: int) -> tuple[Cell, ...]:
    """Return deterministic perimeter start positions for any count >= 0 robots.

    For count == 2, returns the canonical opposite corners ((0, 0), (w-1, h-1))
    matching all legacy 2xUAV + 2xUGV benchmarks identically.
    """
    if count <= 0:
        return ()
    w, h = plot.width - 1, plot.height - 1
    anchors: list[Cell] = [
        (0, 0),
        (w, h),
        (w, 0),
        (0, h),
        (w // 2, 0),
        (w // 2, h),
        (0, h // 2),
        (w, h // 2),
    ]
    if count <= len(anchors):
        return tuple(anchors[:count])
    perimeter: list[Cell] = (
        [(x, 0) for x in range(plot.width)]
        + [(w, y) for y in range(1, plot.height)]
        + [(x, h) for x in range(w - 1, -1, -1)]
        + [(0, y) for y in range(h - 1, 0, -1)]
    )
    extra = count - len(anchors)
    step = max(1, len(perimeter) // extra)
    for i in range(extra):
        anchors.append(perimeter[(i * step) % len(perimeter)])
    return tuple(anchors)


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


def run_decentralized_mission(
    grid: Grid,
    plot: Plot,
    model: SemanticEstimator,
    fleet: FleetSpec,
    *,
    sampler: CandidateSampler,
    estimator: CandidateEstimator,
    planner: RoverPlanner,
    comm: CommPolicy,
    capture_task: Callable[[Task], tuple[Capture, ...]],
    deadline_tick: int | None = None,
    uav_sampler: CandidateSampler | None = None,
    uav_estimator: CandidateEstimator | None = None,
    uav_planner: RoverPlanner | None = None,
    uav_min_altitude_m: float = 2.0,
    propagator: CrossModalPropagator | None = None,
    record_replay: bool = True,
) -> tuple[list[dict], list[dict], dict[Mode, tuple[Prediction | None, ...]], dict[str, Any]]:
    """Run the unified 5-step event-driven agent loop and return base-assembled predictions."""
    active_propagator: CrossModalPropagator = propagator if propagator is not None else NonePropagator()
    drones = _make_drones(plot, fleet)
    rovers = _make_rovers(plot, fleet)
    rover_modalities = fleet.resolved_rover_modalities()
    agent_modality: dict[str, str] = {
        r.agent_id: mod for r, mod in zip(rovers, rover_modalities, strict=True)
    }
    replay_modes = ALL_MODES if "thermal" in rover_modalities else MODES
    active_uav = uav_planner is not None
    if active_uav and (uav_sampler is None or uav_estimator is None):
        raise ValueError("active UAV mode requires uav_sampler, uav_estimator, and uav_planner")

    fixed_tasks, fixed_summary = fixed_drone_tasks(
        plot,
        drones,
        {d.agent_id: ("rgb",) for d in drones},
        fleet.initial_altitude_m,
        fleet.drone_fov_deg,
    )
    if active_uav:
        tasks: list[Task] = []
        summary: dict[str, Any] = {"energy_reserved": {d.agent_id: 0.0 for d in drones}}
    else:
        tasks = list(fixed_tasks)
        summary = dict(fixed_summary)

    agents = [
        {
            "id": d.agent_id,
            "label": "Dron RGB",
            "start_xy": display_xy(d.start_xy),
            "start_altitude_m": fleet.initial_altitude_m,
            "flight_model": MODEL_ID,
        }
        for d in drones
    ]
    agents.extend(
        {
            "id": r.agent_id,
            "label": "Łazik Termowizyjny" if agent_modality[r.agent_id] == "thermal" else "Łazik LiDAR",
            "start_xy": display_xy(r.start_xy),
        }
        for r in rovers
    )

    ground_makespan = (
        plan_multi_robot_sweep(plot, regular_sites(plot, fleet.rover_footprint), rovers).makespan_ticks
        if rovers
        else 0
    )
    last_fixed_drone_tick = max((t.finish_tick for t in fixed_tasks), default=0)
    deadline = int(deadline_tick if deadline_tick is not None else max(last_fixed_drone_tick, ground_makespan))

    peer_roles: dict[str, AgentRole] = {
        **{d.agent_id: "uav" for d in drones},
        **{r.agent_id: "ugv" for r in rovers},
    }
    all_peers = tuple(peer_roles.keys())
    n_cells = grid.width * grid.height

    beliefs: dict[str, _LocalBelief] = {
        agent_id: _LocalBelief(grid, model, active_propagator) for agent_id in (*all_peers, BASE_ID)
    }

    agent_positions = {
        **{d.agent_id: d.start_xy for d in drones},
        **{r.agent_id: r.start_xy for r in rovers},
    }
    agent_altitudes = {
        **{d.agent_id: fleet.initial_altitude_m for d in drones},
        **{r.agent_id: ROVER_SENSOR_HEIGHT_M for r in rovers},
    }
    agent_energy_reserved = {
        **{d.agent_id: 0.0 for d in drones},
        **{r.agent_id: 0.0 for r in rovers},
    }
    agent_visited_sites: dict[str, set[CaptureSite]] = {aid: set() for aid in all_peers}
    agent_blocked_cells: dict[str, set[int]] = {aid: set() for aid in all_peers}
    agent_peer_intents: dict[str, dict[str, PeerIntent]] = {aid: {} for aid in all_peers}
    uav_aerial_detail: dict[str, list[float]] = {d.agent_id: [0.0] * n_cells for d in drones}
    uav_rover_covered: dict[str, set[int]] = {d.agent_id: set() for d in drones}

    positions = {
        agent["id"]: {
            "id": agent["id"],
            "xy": agent["start_xy"],
            **({"altitude_m": agent["start_altitude_m"]} if "start_altitude_m" in agent else {}),
        }
        for agent in agents
    }

    def agent_reports(current_tick: int, active: list[Task]) -> list[dict]:
        by_agent = {task.agent_id: task for task in active}
        reports = []
        for agent in agents:
            task = by_agent.get(agent["id"])
            if task is not None and task.transit is not None:
                reports.append(task.aerial_pose(current_tick))
            elif task is not None and task.ground_transit is not None:
                reports.append(task.ground_pose(current_tick))
            else:
                reports.append(positions[agent["id"]])
        return reports

    def update_uav_detail(drone_id: str, footprint: tuple[int, int, int, int], standoff_m: float) -> None:
        detail = min(1.0, uav_min_altitude_m / standoff_m)
        arr = uav_aerial_detail[drone_id]
        for idx in footprint_indices(footprint, plot.width):
            if detail > arr[idx]:
                arr[idx] = detail

    def build_map_state(agent_id: str, current_tick: int) -> AgentMapState:
        belief = beliefs[agent_id]
        est = belief.estimates()
        active_intents = tuple(
            intent for intent in agent_peer_intents[agent_id].values() if intent.finish_tick > current_tick
        )
        detail = tuple(uav_aerial_detail[agent_id]) if agent_id in uav_aerial_detail else ()
        rover_cov = frozenset(uav_rover_covered[agent_id]) if agent_id in uav_rover_covered else frozenset()
        return AgentMapState(
            grid=grid,
            plot=plot,
            rgb=est["rgb"],
            lidar=est["lidar"],
            fused=est["fused"],
            peer_intents=active_intents,
            visited_sites=frozenset(agent_visited_sites[agent_id]),
            blocked_cells=frozenset(agent_blocked_cells[agent_id]),
            aerial_detail=detail,
            rover_covered_cells=rover_cov,
            propagated_cells=belief.propagated_cells(),
            agent_id=agent_id,
            rgb_features=belief.rgb_features(),
            thermal=est["thermal"],
            agent_modality=agent_modality.get(agent_id, "lidar"),
        )

    sent_messages = 0
    sent_cells = 0
    sent_base_cells = 0
    sent_peer_cells = 0
    sent_anchors = 0
    estimator_calls = 0
    plan_ms = 0.0
    rover_visits = 0
    drone_visits = 0
    per_agent_visits: Counter[str] = Counter()
    uav_altitude_counts: Counter[float] = Counter()

    def deliver(messages: list[Message], tick_log: list[dict]) -> None:
        nonlocal sent_messages, sent_cells, sent_base_cells, sent_peer_cells, sent_anchors
        for msg in messages:
            sent_messages += 1
            cells = msg.cell_count
            sent_cells += cells
            sent_anchors += len(msg.anchors)
            if msg.recipient_id == BASE_ID:
                sent_base_cells += cells
            else:
                sent_peer_cells += cells
            if msg.captures:
                beliefs[msg.recipient_id].ingest(msg.captures)
            if msg.predictions:
                beliefs[msg.recipient_id].ingest_predictions(msg.predictions)
            if msg.anchors:
                if (
                    msg.recipient_id != BASE_ID
                    and peer_roles.get(msg.recipient_id) == "ugv"
                    and agent_modality.get(msg.sender_id) == agent_modality.get(msg.recipient_id)
                    and getattr(estimator, "share_peer_feedback", False)
                    and hasattr(estimator, "observe_fusion")
                ):
                    rec_rgb = beliefs[msg.recipient_id].estimates()["rgb"]
                    peer_pairs = []
                    for anchor in msg.anchors:
                        a_idx = grid.index(anchor.xy)
                        rp = rec_rgb[a_idx]
                        if rp is not None:
                            peer_pairs.append(
                                (rp, Prediction(anchor.label, anchor.probabilities, anchor.observation_ids))
                            )
                    if peer_pairs:
                        estimator.observe_fusion(msg.recipient_id, peer_pairs)
                beliefs[msg.recipient_id].ingest_anchors(msg.anchors)
            if msg.intents and msg.recipient_id in agent_peer_intents:
                recipient = msg.recipient_id
                rec_role = peer_roles[recipient]
                for intent in msg.intents:
                    agent_peer_intents[recipient][intent.agent_id] = intent
                    if intent.role == "ugv":
                        if rec_role == "ugv":
                            if agent_modality.get(intent.agent_id) == agent_modality.get(recipient):
                                agent_visited_sites[recipient].add(intent.site)
                                agent_blocked_cells[recipient].update(
                                    footprint_indices(intent.site.footprint, plot.width)
                                )
                        elif rec_role == "uav":
                            uav_rover_covered[recipient].update(
                                footprint_indices(intent.site.footprint, plot.width)
                            )
                    elif intent.role == "uav" and rec_role == "uav":
                        update_uav_detail(recipient, intent.site.footprint, intent.standoff_m)
            if record_replay:
                tick_log.append(msg.replay_record())

    completions: dict[int, list[Task]] = defaultdict(list)
    issued = list(tasks)
    for task in issued:
        completions[task.finish_tick].append(task)

    planning_agents: tuple[SweepRobot, ...] = (*drones, *rovers) if active_uav else rovers

    frames: list[dict] = []
    last_tick = 0
    ticks = {0, *completions, *(task.start_tick for task in issued)}

    while ticks:
        tick = min(ticks)
        ticks.remove(tick)
        last_tick = tick
        completed = completions[tick]
        tick_msg_records: list[dict] = []

        # Steps 1-2 (capture + local predict/fuse) and 4-5 (select outgoing + deliver)
        for task in completed:
            pose = {"id": task.agent_id, "xy": display_xy(task.xy)}
            if task.transit is not None:
                pose["altitude_m"] = task.standoff_m
            positions[task.agent_id] = pose

            new_captures = capture_task(task)
            sender_belief = beliefs[task.agent_id]
            sender_belief.ingest(new_captures)
            if task.agent_id in uav_aerial_detail:
                drone_visits += 1
                uav_altitude_counts[round(task.standoff_m, 3)] += 1
                update_uav_detail(task.agent_id, task.footprint, task.standoff_m)
            local_state = build_map_state(task.agent_id, tick)
            outgoing = comm.select_after_capture(
                task.agent_id,
                peer_roles[task.agent_id],
                tick,
                new_captures,
                local_state,
                all_peers,
                peer_roles,
            )

            # Extract confirmed reference anchors strictly from this rover's newly scanned ground cells.
            if peer_roles[task.agent_id] == "ugv":
                sender_mod = agent_modality.get(task.agent_id, "lidar")
                new_ground_indices = tuple(
                    dict.fromkeys(
                        grid.index(sample.xy)
                        for cap in new_captures
                        if cap.modality != "rgb"
                        for sample in cap.samples
                    )
                )
                if new_ground_indices:
                    est = sender_belief.estimates()
                    if hasattr(estimator, "observe_fusion"):
                        fusion_pairs = [
                            (est["rgb"][idx], est["fused"][idx])
                            for idx in new_ground_indices
                            if est["rgb"][idx] is not None and est["fused"][idx] is not None
                        ]
                        if fusion_pairs:
                            estimator.observe_fusion(task.agent_id, fusion_pairs)
                    anchors = active_propagator.extract_anchors(
                        task.agent_id,
                        new_ground_indices,
                        sender_belief.rgb_features(),
                        est["rgb"],
                        est[sender_mod],
                        est["fused"],
                        grid,
                    )
                    if anchors:
                        anchor_tuple = tuple(anchors)
                        if active_propagator.propagate_to_peers:
                            sender_belief.ingest_anchors(anchor_tuple)
                        outgoing.extend(
                            route_anchors(
                                task.agent_id,
                                tick,
                                anchor_tuple,
                                all_peers,
                                peer_roles,
                                to_peers=active_propagator.propagate_to_peers,
                            )
                        )

            deliver(outgoing, tick_msg_records)

        # Step 3 (plan acquisition strictly on each idle agent's local map) + Steps 4-5 (intent comm)
        pending = [task for task in issued if task.start_tick <= tick < task.finish_tick]
        busy_agents = {task.agent_id for task in pending}

        for robot in planning_agents:
            if robot.agent_id in busy_agents:
                continue
            role = peer_roles[robot.agent_id]
            active_sampler = uav_sampler if role == "uav" else sampler
            active_estimator = uav_estimator if role == "uav" else estimator
            active_planner = uav_planner if role == "uav" else planner
            assert active_sampler is not None and active_estimator is not None and active_planner is not None

            local_state = build_map_state(robot.agent_id, tick)
            agent_state = RoverState(
                robot=robot,
                position=agent_positions[robot.agent_id],
                energy_reserved=agent_energy_reserved[robot.agent_id],
                deadline=deadline,
                role=role,
                altitude_m=agent_altitudes[robot.agent_id],
                fov_deg=fleet.drone_fov_deg,
            )

            eval_cache: dict[tuple[CaptureSite, float], ScoredCandidate] = {}

            def evaluate(cand: CandidateSite) -> ScoredCandidate:
                key = (cand.site, cand.standoff_m)
                cached = eval_cache.get(key)
                if cached is None:
                    cached = active_estimator.score_candidate(cand, local_state)
                    eval_cache[key] = cached
                return cached

            t0 = perf_counter()
            proposed = active_sampler.sample(agent_state, local_state, tick, evaluator=evaluate)
            scored = tuple(evaluate(cand) for cand in proposed)
            assignment = active_planner.select(tick, agent_state, scored, local_state)
            plan_ms += (perf_counter() - t0) * 1000.0
            estimator_calls += len(eval_cache)

            if assignment is None:
                continue

            agent_positions[robot.agent_id] = assignment.site.xy
            agent_altitudes[robot.agent_id] = assignment.standoff_m
            agent_energy_reserved[robot.agent_id] += assignment.total_energy

            if role == "ugv":
                rover_visits += 1
                per_agent_visits[robot.agent_id] += 1
                rover_mod = agent_modality[robot.agent_id]
                agent_visited_sites[robot.agent_id].add(assignment.site)
                agent_blocked_cells[robot.agent_id].update(
                    footprint_indices(assignment.site.footprint, plot.width)
                )
                new_task = Task(
                    robot.agent_id,
                    assignment.site.xy,
                    assignment.site.footprint,
                    assignment.start_tick,
                    assignment.finish_tick,
                    (rover_mod,),
                    ROVER_SENSOR_HEIGHT_M,
                    nominal_footprint_wh=fleet.rover_footprint,
                    ground_transit=GroundTransit(assignment.origin_xy, assignment.arrival_tick),
                )
            else:
                update_uav_detail(robot.agent_id, assignment.site.footprint, assignment.standoff_m)
                new_task = Task(
                    robot.agent_id,
                    assignment.site.xy,
                    assignment.site.footprint,
                    assignment.start_tick,
                    assignment.finish_tick,
                    ("rgb",),
                    assignment.standoff_m,
                    nominal_footprint_wh=assignment.nominal_footprint_wh,
                    transit=assignment.transit,
                )

            completions[new_task.finish_tick].append(new_task)
            ticks.add(new_task.finish_tick)
            issued.append(new_task)
            pending.append(new_task)
            busy_agents.add(robot.agent_id)

            intent = PeerIntent(
                robot.agent_id,
                assignment.site,
                assignment.finish_tick,
                role=role,
                standoff_m=assignment.standoff_m,
            )
            intent_msgs = comm.select_intent(robot.agent_id, tick, intent, all_peers, peer_roles)
            deliver(intent_msgs, tick_msg_records)

        if record_replay:
            base_predictions = beliefs[BASE_ID].estimates()
            layers = {mode: [p.label if p else None for p in base_predictions[mode]] for mode in replay_modes}
            layers["confidence"] = [
                round(max(p.probabilities), 4) if p else None for p in base_predictions["fused"]
            ]
            frame = {
                "tick": tick,
                "layers": layers,
                "agents": agent_reports(tick, pending),
                "completed": [task.replay_record() for task in completed],
                "scheduled": [task.replay_record() for task in pending],
                "messages": tick_msg_records,
            }
            frames.append(frame)

            next_event = min(ticks, default=tick + 1)
            for interim_tick in range(tick + 1, next_event):
                frames.append({
                    **frame,
                    "tick": interim_tick,
                    "agents": agent_reports(interim_tick, pending),
                    "completed": [],
                    "messages": [],
                })

    if not frames:
        frames.append({"tick": last_tick})

    final_base_preds = beliefs[BASE_ID].estimates()
    base_prop_stats = beliefs[BASE_ID].prop_stats()

    if active_uav:
        summary["energy_reserved"].update({d.agent_id: agent_energy_reserved[d.agent_id] for d in drones})
    summary["energy_reserved"].update({r.agent_id: agent_energy_reserved[r.agent_id] for r in rovers})
    summary["rover_visits"] = rover_visits
    summary["per_agent_visits"] = dict(per_agent_visits)
    summary["rover_modalities"] = dict(agent_modality)
    summary["drone_visits"] = drone_visits
    summary["uav_altitudes_m"] = dict(sorted(uav_altitude_counts.items()))
    summary["sent_messages"] = sent_messages
    summary["sent_cells"] = sent_cells
    summary["sent_base_cells"] = sent_base_cells
    summary["sent_peer_cells"] = sent_peer_cells
    summary["sent_anchors"] = sent_anchors
    summary["propagated_cells"] = base_prop_stats["propagated_cells"]
    summary["blocked_consistency"] = base_prop_stats["blocked_consistency"]
    summary["estimator_calls"] = estimator_calls
    summary["plan_ms"] = plan_ms
    return agents, frames, final_base_preds, summary

# PHDSIM Codebase Map (Branch `master`)

Agent-oriented map of what lives where on branch `master` (Python 3.11+ stdlib only, zero external Python dependencies). Read `AGENTS.md` for project rules and `docs/CONTEXT.md` for current research state and verified pilot results.

---

## 1. Repository Layout

| Path | Purpose |
|---|---|
| `AGENTS.md` | Non-negotiable project rules and handoff pointers. |
| `README.md` | Quick-start commands, architecture summary, and test commands. |
| `docs/CONTEXT.md` | Latest verified pilot results, architectural decisions, and next research work. |
| `docs/CODEBASE_MAP.md` | This file — module, plug-in, config, and test directory map. |
| `docs/SCOUT_SEMANTIC_ENVIRONMENT.md` | Semantic terrain, visual alias, and sensor model specification. |
| `docs/SCOUT_SEMANTIC_WORKSTREAMS.md` | Earlier SCOUT workstream notes. |
| `configs/scout/` | Benchmark JSON configs and terrain profiles (`profiles/agri.json`). |
| `src/phdsim/` | Python package (simulation, plug-in perception, modular decentralized decision loop, CLI). |
| `tests/` | Python `unittest` suite (59 tests). |
| `apps/scout-studio/` | Frozen offline WebGL2 replay visualizer (`scout-replay-v1`, `serve.py --host/--port`) + 4 Node.js tests. |
| `Dockerfile`, `docker-compose.yml` | Zero-dependency container setup serving SCOUT Studio (`8768`, auto-seeds a demo replay if `runs/` is empty) and a `scout-bench` CLI profile. |
| `runs/` | Git-ignored output directory for benchmark results and replays. |

---

## 2. Source Code Map (`src/phdsim/`)

### Core, Environment, Sensors, Evaluation
- `src/phdsim/core/grid.py` — 2D grid coordinates (`Cell`), row-major indexing.
- `src/phdsim/core/randomness.py` — Deterministic keyed RNG streams (`keyed_rng`).
- `src/phdsim/environments/semantic_terrain.py` — Seeded synthetic semantic terrain generator (`TerrainConfig`, `TerrainClass`, `SurfaceProfile`, `generate_terrain`), including intentional cross-class visual aliases (dark soil vs rough rock resolved by LiDAR; flat dry brown soil vs cool low vegetation resolved by Thermal) and an independent `temperature_c` physical field.
- `src/phdsim/sensors/semantic_terrain.py` — Nadir RGB, LiDAR, and Thermal observation models (`CaptureConditions`, `RGBConfig`, `LidarConfig`, `ThermalConfig`, `ThermalSample`, `capture_thermal`, `TerrainObservation`, `footprint_bounds`, `rgb_resolution_cells`: `1` at ≤3 m, `2` at 6 m).
- `src/phdsim/evaluation/semantic_terrain.py` — Offline ground-truth evaluation metrics (`semantic_metrics`, whole-area accuracy, coverage).

### Perception & Belief (Black-Box Plug-In Boundary)
- `src/phdsim/belief/semantic_terrain.py` — `SemanticEstimator` protocol, `Capture`, `CellFeatures` (`rgb`, `lidar`, optional `thermal`), `Prediction`, `extract_features` (finest-resolution RGB pooling, 4-neighbor LiDAR roughness, thermal mean), and factorized Gaussian baseline `TerrainClassifier`.
- `src/phdsim/belief/semantic_gmm.py` — Plug-in `JointGMMClassifier` (generative diagonal EM GMM over 4D RGB+LiDAR or 5D RGB+LiDAR+Thermal with exact marginalization over any observed subset).
- `src/phdsim/belief/semantic_mlp.py` — Plug-in `MultimodalMLPClassifier` (`mlp`, discriminative 1-hidden-layer tanh/softmax neural network trained with mini-batch Adam in pure Python stdlib; 3 heads in 2-modal mode, 6 heads with optional thermal heads in 3-modal mode).

### Flight Timing & Fixed Sweep Planning
- `src/phdsim/planning/coverage_sweep.py` — Regular site tiling (`regular_sites`, `Plot`, `CaptureSite`, `SweepRobot`), optimal 2-robot sweep (`plan_coverage_sweep`), and arbitrary $N \ge 1$ multi-robot sweep (`plan_multi_robot_sweep`).
- `src/phdsim/planning/x500_trajectory.py` — X500 quadcopter 3D kinematics (`SECONDS_PER_TICK`, `x500_level_travel_ticks`, jerk/accel/speed limits).

### Modular Decentralized Decision Stack (`src/phdsim/decision/`)
All active decentralized components plug into the unified 5-step event loop via `{"type": ..., "params": {...}}` in JSON:

- `src/phdsim/decision/types.py` — Shared immutable contracts: `CandidateSite`, `ScoredCandidate` (with `cell_coverage`), `PeerIntent`, `RoverState` (supports both `uav` and `ugv`), `PlannedAssignment`, `transition_cost` (2D ground / 3D X500 flight), `ReferenceAnchor`, `AgentMapState` (with `rgb_features`, `thermal`, `agent_modality`, and `own_ground_preds()`), `CellPredictionUpdate`, `Message`.
- `src/phdsim/decision/sampler/`
  - `protocol.py` — `CandidateSampler` protocol.
  - `samplers.py` — `RegularGridSampler` (`regular_grid`), `LocalPlusRandomSampler` (`local_plus_random`), `CoarseToFineSampler` (`coarse_to_fine`). Supports UGV and multi-altitude UAV (`altitudes_m`), radius/scan limits, and skips `propagated_cells` for UGVs.
  - `__init__.py` — `SAMPLER_TYPES`, `validate_sampler_params`, `build_sampler`.
- `src/phdsim/decision/estimator/`
  - `protocol.py` — `CandidateEstimator` protocol (scores only proposed candidates; never scans the whole map).
  - `entropy.py` — `EntropyEstimator` (`entropy`, normalized Shannon entropy baseline).
  - `voi.py` — `VoITableEstimator` (`voi_table`, wraps offline `CrossModalGainEstimator` calibrated on `seeds.cal`).
  - `online_voi.py` — `OnlineVoIEstimator` (`online_voi`, zero-ground-truth per-agent Empirical-Bayes online VoI updated from black-box fusion shifts `expected_acc_gain` / `entropy_drop` / `kl_shift`; class-count invariant via `max_rgb_confidence` + `confidence_bins` + `cell_reliability`; enables emergent role specialization on heterogeneous rover fleets).
  - `propagated.py` — `PropagatedValueEstimator` (`propagated`, domain-agnostic wrapper coupling any base estimator with `CrossModalPropagator.expected_influence`, Empirical-Bayes `reliability_gate`, and probabilistic `cell_coverage` for submodular beam planning).
  - `aerial.py` — `AerialUncertaintyEstimator` (`aerial_uncertainty`, multi-altitude UAV detail-gain estimator).
  - `__init__.py` — `ESTIMATOR_TYPES`, `validate_estimator_params`, `build_estimator`.
- `src/phdsim/decision/planner/`
  - `protocol.py` — `RoverPlanner` protocol.
  - `greedy.py` — `GreedyRoverPlanner` (`greedy`, maximizes `score / delta_ticks`).
  - `beam.py` — `RecedingHorizonBeamPlanner` (`receding_horizon_beam`, multi-step lookahead with `horizon`, `beam_width`, `discount`, exact probabilistic submodular coverage `1 - prod(1 - alpha)`, executes step 1).
  - `__init__.py` — `PLANNER_TYPES`, `validate_planner_params`, `build_planner`.
- `src/phdsim/decision/comm/`
  - `protocol.py` — `CommPolicy` protocol, `BASE_ID`, `AgentRole`.
  - `payload.py` — Shared payload encoding (`encode_base_predictions`, `subset_capture`, `lidar_with_neighbors`), `SentCellLedger` deduplication/resolution tracker (for RGB, LiDAR, and Thermal), and `route_anchors`.
  - `policies/` — Concrete policy plug-ins (add new policies here):
    - `broadcast.py` — `BroadcastAllComm` (`broadcast_all` baseline).
    - `selective.py` — `SelectiveComm` (`selective`) + validated `SelectiveCommConfig` (bidirectional UAV↔UAV / UAV→UGV / UGV→UAV / UGV↔UGV rules and 3-way `fusion_mode`).
  - `__init__.py` — `COMM_TYPES`, `FUSION_MODES`, `build_comm`, `validate_comm_params`, re-exports.
- `src/phdsim/decision/propagation/`
  - `protocol.py` — `CrossModalPropagator` protocol (`extract_anchors`, `propagate`, `expected_influence`).
  - `propagators.py` — `NonePropagator` (`none`), `NaivePropagator` (`naive`, ungated global RGB ablation), `GatedPropagator` (`gated`, 3-gate source/target/consistency + anchor-seeded 4-connected BFS with zero single-linkage chaining + prototype-clustered `expected_influence`).
  - `__init__.py` — `PROPAGATION_TYPES`, `validate_propagation_params`, `build_propagator`.
- `src/phdsim/decision/acquisition/` *(legacy shared-map policies kept intact for comparison)*
  - `semantic.py` — `AerialPlanner`, `cell_uncertainty`, `footprint_indices`.
  - `semantic_rover.py` — Legacy `SelectiveRoverPlanner`, `MIN_RGB_ENTROPY`, `ROVER_FOOTPRINT`.
  - `semantic_voi.py` — `CrossModalGainEstimator` (Empirical-Bayes offline VoI table) and legacy `SelectiveRoverVoIPlanner`.

### Experiment Runners & CLI (`src/phdsim/experiments/scout/`, `src/phdsim/cli/`)
- `src/phdsim/experiments/scout/decentralized_mission.py` — Main event-driven 5-step agent loop (`run_decentralized_mission`, `fleet_start_positions`) supporting arbitrary `num_drones` / `num_rovers` and heterogeneous `rover_modalities` (`lidar` / `thermal`), per-agent `_LocalBelief`, strictly passive `base`, explicit `deliver()`, modality-scoped peer feedback & intent blocking, and propagation anchors.
- `src/phdsim/experiments/scout/semantic_mission.py` — Legacy shared-map mission runners (`Task`, `GroundTransit`, `observe`, `as_capture`, `fixed_drone_tasks`, `class_labels`).
- `src/phdsim/experiments/scout/semantic_fusion.py` — Standalone semantic fusion runner/helper.
- `src/phdsim/experiments/scout/bench_config.py` — JSON schema & validation (`BenchConfig`, `TerrainSpec` including `test_illumination`, `SeedsSpec` enforcing disjoint `fit`/`cal`/`test`, `FleetSpec` with `num_drones`/`num_rovers`/`rover_modalities`, `VariantSpec` with per-variant `fleet` override, `load_bench_config`, `parse_bench_config`).
- `src/phdsim/experiments/scout/bench_runner.py` — Paired multi-seed benchmark orchestrator (`run_benchmark`, `run_variant_seed`, `collect_training_examples`, `fit_registered_classifier`, `fit_cross_modal_gain_estimator`, `plugin_catalog`, CSV/JSON/table export, replay export).
- `src/phdsim/experiments/scout/provenance.py` — Git commit / environment provenance metadata for benchmark runs.
- `src/phdsim/cli/scout_bench.py` & `src/phdsim/cli/__main__.py` — CLI entry point (`python3 -m phdsim.cli scout-bench`).

---

## 3. Core Runtime Invariants (Do Not Violate)

1. **No shared global map in `decentralized` policy:** Each robot (`drone-1..N`, `rover-1..M`) and `base` has its own `_LocalBelief`. Information moves exclusively through `Message` objects in `deliver()`.
2. **Strictly passive `base`:** `base` never sends intents, feedback, or termination signals. End-of-mission accuracy is evaluated strictly on `beliefs["base"].estimates()`.
3. **Zero online ground truth:** Ground truth is used only offline for `seeds.fit` classifier training, `seeds.cal` VoI calibration (when offline prior is enabled), and offline final evaluation.
4. **Edge-fusion protection:** Propagation never overwrites cells with direct ground-sensor or direct edge-fused rover predictions (`direct_ground_t` in `_LocalBelief._rebuild_if_dirty`).
5. **Disjoint splits:** `seeds.fit`, `seeds.cal`, and `seeds.test` are strictly pairwise disjoint (enforced by `SeedsSpec`).

---

## 4. Benchmark Configs (`configs/scout/`)

| Config | Purpose |
|---|---|
| `bench_2uav_2ugv.json` | Legacy shared-map 2×UAV + 2×UGV VoI benchmark. |
| `bench_decentralized.json` | 24×18 (30 seeds) sampler / estimator / planner / comm ablation. |
| `bench_decentralized_large.json` | 48×36 tight-budget (10 seeds, rover budget 25.0) scalability ablation. |
| `bench_decentralized_fleet.json` | 24×18 (30 seeds) active multi-altitude UAV (`6 m / 2 m`) + UGV benchmark. |
| `bench_fusion_modes.json` | 24×18 (30 seeds) `features_at_base` vs `predictions_at_base` vs `edge_fusion`. |
| `bench_propagation.json` | 24×18 (30 seeds) `none` vs `naive` vs `gated` (global / anchor-BFS / +P2P). |
| `bench_propagation_large.json` | 48×36 tight-budget (10 seeds) propagation ablation. |
| `bench_online_voi.json` | 24×18 (30 seeds, `default`) cold/warm `online_voi` vs `voi_table` & `entropy`. |
| `bench_online_voi_agri.json` | 24×18 (30 seeds, `agri` profile) zero-cal `online_voi` vs calibrated `voi_table`. |
| `bench_online_voi_illum.json` | 48×36 tight-budget (10 seeds) illumination domain shift (`1.0 -> 0.70`). |
| `bench_equal_budget_24x18.json` | 24×18 strict equal-fuel (`rover_energy_budget=8.0`, 30 seeds) estimator comparison. |
| `bench_propagated_est_24x18.json` | 24×18 tight-budget (30 seeds) `PropagatedValueEstimator` comparison. |
| `bench_propagated_est_large.json` | 48×36 slow-UAV (`3 m`, 10 seeds) `PropagatedValueEstimator` greedy & beam ablation. |
| `bench_propagated_est_overview.json` | 48×36 fast-UAV overview (`6 m`, 10 seeds) `PropagatedValueEstimator` greedy & beam ablation. |
| `bench_mlp_propagation_48x36.json` | 48×36 tight-budget (`3 m`, 10 seeds) `MultimodalMLPClassifier` model-agnosticism test. |
| `bench_mlp_overview_48x36.json` | 48×36 fast-UAV overview (`6 m`, 10 seeds) `MultimodalMLPClassifier` model-agnosticism test. |
| `bench_scalability_48x36.json` | 48×36 (`6 m`, 10 seeds) fleet scalability (`1U+1G` → `4U+4G`), equal-energy parallelism, and `selective` vs `broadcast_all` traffic scaling. |
| `bench_3modal_48x36.json` | 48×36 (`6 m`, 10 seeds) 3-modal heterogeneous fleet (`2U+1L+1T` vs `2U+2L` vs `2U+2T`, `entropy` vs zero-`cal` `online_voi` and `prop(online_voi)`). |
| `profiles/agri.json` | Alternative 3-class agricultural terrain profile (`exposed_soil`, `gravel`, `low_vegetation`). |

---

## 5. Tests & Common Commands

| Test file | Coverage |
|---|---|
| `tests/test_scout_decentralized.py` | Unified UAV+UGV 5-step loop, passive `base`, samplers, beam planner, altitude resolution, selective comm, 3 fusion modes, CLI smoke. |
| `tests/test_scout_propagation.py` | 3-gate propagation, visual-alias blocking, anchor-BFS anti-chaining, edge-fusion protection, end-to-end P2P anchors. |
| `tests/test_scout_online_voi.py` | Zero-GT signals, decentralized per-agent state isolation, warm-start shift adaptation, zero-`cal` end-to-end run, 3-vs-20 class-count invariance. |
| `tests/test_scout_propagated_estimator.py` | `GatedPropagator.expected_influence`, patch-size leverage, visual barriers & masked cells, `OnlineVoIEstimator` reliability gate, exact probabilistic submodular beam, CLI smoke. |
| `tests/test_scout_semantic_mlp.py` | `MultimodalMLPClassifier` protocol, determinism, visual-alias disambiguation, validation, end-to-end decentralized smoke. |
| `tests/test_scout_scalability.py` | `plan_multi_robot_sweep` (`N = 1, 2, 4, 6`), `FleetSpec` validation, `1U+1G` / `2U+0G` / `4U+4G` end-to-end smoke, and `selective` vs `broadcast_all` traffic savings. |
| `tests/test_scout_thermal_multimodal.py` | Thermal terrain field & sensor, complementary alias resolution across GMM/MLP/Gaussian, `rover_modalities` validation, end-to-end 3-modal `2U+1L+1T` mission. |
| `tests/test_scout_bench.py` | Legacy benchmark runner, validation rules, replay/CSV export. |
| `tests/test_scout_semantic_gmm.py` | `JointGMMClassifier` protocol and marginalization. |
| `tests/test_scout_semantic_mission.py` | Legacy semantic mission timing and X500 trajectory constraints. |
| `tests/test_scout_semantic_voi.py` | Offline `CrossModalGainEstimator` calibration and disjoint split checks. |
| `tests/test_scout_coverage_sweep.py` | Coverage sweep geometry and budget prefixes. |
| `apps/scout-studio/tests/replay.test.mjs` | SCOUT Studio replay schema and trajectory interpolation (Node.js). |

```bash
# List all registered plug-ins and terrain profiles
PYTHONPATH=src python3 -m phdsim.cli scout-bench --list-plugins

# Run all Python + JS tests
PYTHONPATH=src python3 -m unittest discover -s tests -p "test_*.py" -v
node --test apps/scout-studio/tests/replay.test.mjs

# Run a benchmark into git-ignored runs/
PYTHONPATH=src python3 -m phdsim.cli scout-bench \
  --config configs/scout/bench_propagation_large.json \
  --output runs/my-run
```

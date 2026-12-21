# PHDSIM — SCOUT Semantic Terrain Mapping Benchmark

Minimal, zero-dependency Python 3.11+ benchmark for multi-agent semantic terrain mapping and selective cross-modal information acquisition (**2× UAV RGB + 2× UGV LiDAR**).

> Earlier October PST900/UrbanIng code and November corridors/elevation prototypes were removed from `master` to keep the main branch focused and lean; full history remains intact in Git at commit `2f3dc96`.

## Quick start

Run the paired 2×UAV + 2×UGV benchmark (uses Python standard library only):

```bash
PYTHONPATH=src python3 -m phdsim.cli scout-bench \
  --config configs/scout/bench_2uav_2ugv.json \
  --output runs/scout-voi-30seeds
```

Quick 2-seed showcase with replays exported for SCOUT Studio:

```bash
PYTHONPATH=src python3 -m phdsim.cli scout-bench \
  --config configs/scout/bench_2uav_2ugv.json \
  --test-seeds 2004 2021 \
  --replay-seeds 2004 2021 \
  --output runs/scout-demo-showcase
```

List registered classifiers, policies, samplers, estimators, planners, comms, propagations and terrain profiles:

```bash
PYTHONPATH=src python3 -m phdsim.cli scout-bench --list-plugins
```

Run the decentralized 5-step agent-loop benchmark (`sampler -> estimator -> planner` + `comm` + `propagation` to passive `base`):

```bash
PYTHONPATH=src python3 -m phdsim.cli scout-bench \
  --config configs/scout/bench_decentralized.json \
  --output runs/scout-decentralized-30seeds
```

### Docker & SCOUT Studio (replay viewer)

Start SCOUT Mission Studio on port `8768` (if `runs/` has no replays yet, it automatically generates a quick 1-seed showcase from `configs/scout/bench_propagation.json`):

```bash
docker compose up --build
```

Run any benchmark or unit tests inside Docker (outputs land in local `./runs/`):

```bash
docker compose run --rm scout-bench \
  --config configs/scout/bench_propagation_large.json \
  --test-seeds 2001 --replay-seeds 2001 \
  --output runs/demo-large-2001
```

## Architecture

| Module | Responsibility |
|---|---|
| `src/phdsim/environments/semantic_terrain.py` | Seeded synthetic terrain generator and class profiles (`configs/scout/profiles/`). |
| `src/phdsim/sensors/semantic_terrain.py` | Aerial RGB (altitude-dependent resolution), ground LiDAR, and ground Thermal observation models. |
| `src/phdsim/belief/semantic_terrain.py` | `SemanticEstimator` black-box protocol, multimodal cell belief (`rgb`, `lidar`, `thermal`, `fused`) and factorized baseline. |
| `src/phdsim/belief/semantic_gmm.py` | Plug-in `JointGMMClassifier` (generative diagonal EM GMM with exact marginalization over any observed subset of RGB/LiDAR/Thermal). |
| `src/phdsim/belief/semantic_mlp.py` | Plug-in `MultimodalMLPClassifier` (discriminative multi-head neural network trained with mini-batch Adam in pure Python). |
| `src/phdsim/planning/` | Fixed aerial sweep (`coverage_sweep.py`) and X500 trajectory timing (`x500_trajectory.py`). |
| `src/phdsim/decision/sampler/` | Bounded candidate site samplers (`regular_grid`, `local_plus_random`, `coarse_to_fine`). |
| `src/phdsim/decision/estimator/` | Candidate value estimators (`entropy`, `voi_table`, `online_voi`, `propagated`, `aerial_uncertainty`) operating only on proposed sites. |
| `src/phdsim/decision/planner/` | Acquisition planners (`greedy`, `receding_horizon_beam`) for 2D UGV and 3D UAV. |
| `src/phdsim/decision/comm/` | Outgoing message policies (`broadcast_all`, `selective`) with `fusion_mode` switch (`features_at_base`, `predictions_at_base`, `edge_fusion`). |
| `src/phdsim/decision/propagation/` | Cross-modal propagation plug-ins (`none`, `naive`, `gated` 3-gate anchor-BFS + `expected_influence`). |
| `src/phdsim/decision/acquisition/` | Legacy shared-map dispatchers (`semantic.py`, `semantic_rover.py`, `semantic_voi.py`). |
| `src/phdsim/evaluation/semantic_terrain.py` | Offline ground-truth evaluation metrics. |
| `src/phdsim/experiments/scout/` | Mission simulators (`semantic_mission.py`, `decentralized_mission.py`), config/runner (`bench_config.py`, `bench_runner.py`), provenance (`provenance.py`). |
| `apps/scout-studio/` | Offline 2D/3D WebGL2 replay visualizer for `scout-replay-v1` JSON files. |

## Tests

```bash
PYTHONPATH=src python3 -m unittest discover -s tests -p "test_*.py" -v
node --test apps/scout-studio/tests/replay.test.mjs
```

Generated runs belong under the git-ignored `runs/` directory. See [docs/CONTEXT.md](docs/CONTEXT.md) for current pilot findings and next research directions.

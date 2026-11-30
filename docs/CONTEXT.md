# PHDSIM research handoff — SCOUT semantic branch

Updated: **2026-11-30** (branch `scout`).

> Earlier October PST900/UrbanIng work and November corridors/elevation prototypes were removed from branch `scout` after commit `2f3dc96` to keep the active research branch lean (Python 3.11+ stdlib only). Full history remains available in Git at `2f3dc96`.

## Frozen project anchors

1. **Task & fleet:** Multi-agent semantic terrain mapping (24 × 18 grid, 0.5 m cells, seeded Earth-analogue profiles) with 2 RGB quadcopters (X500) and 2 LiDAR ground rovers.
2. **Plug-in perception:** `SemanticEstimator` black-box protocol in `src/phdsim/belief/semantic_terrain.py`, with `JointGMMClassifier(K=3)` in `src/phdsim/belief/semantic_gmm.py` (exact RGB/LiDAR/fused marginalization, fitted strictly on `seeds.fit`).
3. **Asymmetric decision risk & selective escalation:** `src/phdsim/decision/risk.py` (`RiskConfig`, Bayes-optimal Chow escalation rule `bayes_decision`, and modality-aware post-hoc `TemperatureCalibrator`), `src/phdsim/decision/acquisition/semantic_risk_voi.py` (`CrossModalRiskVoIEstimator`, `SelectiveRoverRiskVoIPlanner`, and single-modality `SelectiveRoverExpectedRiskPlanner`), and `risk_decision_metrics` in `src/phdsim/evaluation/semantic_terrain.py`.
4. **Minimal benchmark CLI:** `phdsim scout-bench` (`configs/scout/bench_2uav_2ugv.json` for symmetric accuracy, `configs/scout/bench_2uav_2ugv_risk.json` for asymmetric risk + manual escalation) with disjoint `fit` / `cal` / `test` splits and no network/queue simulation by design.
5. **Frozen visualizer:** `apps/scout-studio/` for `scout-replay-v1` replays.

## Latest verified pilot results (30 held-out seeds `2001–2030`)

Fitted on `seeds.fit` (`11–30`), calibrated on `seeds.cal` (`101–120`), evaluated on `seeds.test` (`2001–2030`) with `JointGMMClassifier(K=3)`. These are synthetic pilot results, not confirmed research novelty.

### A. Symmetric accuracy pilot (`configs/scout/bench_2uav_2ugv.json`)

| Variant | Policy | Mean accuracy | Delta vs RGB | Mean rover visits | Mean rover energy | Mean ticks |
|---|---|---:|---:|---:|---:|---:|
| `rgb_only` | `rgb_only` | 73.01% | — | 0.00 | 0.00 | 33.0 |
| `selective_voi_10` | `selective_rovers_voi` (gain ≥ 1.0) | 79.65% | +6.64 pp | 5.63 | 16.67 | 41.5 |
| `selective_voi_05` | `selective_rovers_voi` (gain ≥ 0.5) | 80.21% | +7.20 pp | 6.40 | 18.47 | 42.7 |
| `selective_entropy` | `selective_rovers_entropy` (H ≥ 0.6) | 82.31% | +9.30 pp | 12.47 | 30.86 | 55.3 |
| `full_ground` | `full_ground_sweep` | 81.84% | +8.83 pp | 20.00 | 38.44 | 57.0 |

### B. Asymmetric risk & manual escalation pilot (`configs/scout/bench_2uav_2ugv_risk.json`)

Risk profile: missed `rock` hazard = `10.0`, false `rock` alarm = `3.0`, benign `exposed_soil`/`low_vegetation` error = `1.0`, manual escalation = `0.8`, critical miss threshold = `5.0`, with per-modality post-hoc temperature scaling fitted on `seeds.cal` (`T_rgb = 0.95`, `T_lidar = 1.50`, `T_fused = 1.45`).

| Variant | Policy | Decision loss | Escalated % | False-complete % | Critical misses/map | Acc % | Visits | Rov E | Ticks |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `rgb_only` | `rgb_only` | 0.346 | 23.5% | 18.4% | 0.67 | 73.01% | 0.00 | 0.00 | 33.0 |
| `selective_entropy` | `selective_rovers_entropy` (H ≥ 0.6) | 0.273 | 16.4% | 14.9% | 0.30 | 82.31% | 12.47 | 30.86 | 55.3 |
| `expected_risk_esc` | `selective_rovers_expected_risk` (escalated) | 0.286 | 16.3% | 16.1% | 0.30 | 81.31% | 8.40 | 23.54 | 47.6 |
| `voi_accuracy_05` | `selective_rovers_voi` (gain ≥ 0.5) | 0.300 | 17.0% | 17.1% | 0.47 | 80.21% | 6.40 | 18.47 | 42.7 |
| `risk_voi_05` | `selective_rovers_risk_voi` (gain ≥ 0.5) | 0.304 | 17.1% | 17.4% | 0.50 | 79.65% | 6.00 | 17.76 | 42.4 |
| `risk_voi_e005` | `selective_rovers_risk_voi` (E cost 0.05) | 0.299 | 16.8% | 17.2% | 0.43 | 80.05% | 7.43 | 20.59 | 44.6 |
| `full_ground` | `full_ground_sweep` | 0.280 | 16.5% | 15.8% | 0.20 | 81.84% | 20.00 | 38.44 | 57.0 |

### Key diagnostic takeaways
- **Uncalibrated fusion hazard:** Without modality-aware temperature scaling (`T_fused = 1.0`), multiplying RGB and LiDAR likelihoods in `JointGMMClassifier` makes fused posteriors overconfident, cutting `full_ground` escalations artificially (`23.8% -> 10.4%`) while nearly **doubling** critical misses (`0.57 -> 1.07` per map). Post-hoc calibration on `seeds.cal` (`T_fused = 1.45`) reverses this, reducing `full_ground` critical misses from `1.07 -> 0.20` per map while still cutting manual escalations by ~30% relative to `rgb_only`.
- **Risk-aware escalation dispatch:** `expected_risk_esc` matches the `full_ground` manual escalation floor (`16.3%` vs `16.5%`) and `selective_entropy` critical miss rate (`0.30`) while cutting rover visits by **58%** vs `full_ground` (`8.40` vs `20.00`) and **33%** vs `selective_entropy` (`8.40` vs `12.47`).
- **Static offline VoI bottleneck:** Static offline-only VoI lookup tables (`selective_rovers_voi` and `selective_rovers_risk_voi`) suffer from cross-scene averaging and sparse-bin variance on rare high-cost (`10.0`) misses, causing them to under-dispatch relative to `expected_risk_esc` when budget allows ~8+ visits.

## Candidate next directions
1. **Real aerial RGB + LiDAR/DSM data benchmark (#1) + Online VoI adaptation (without ground truth):** Evaluate the asymmetric risk / selective escalation pipeline on real georeferenced RGB + LiDAR/nDSM tiles (e.g. ISPRS Potsdam/Vaihingen or IEEE GRSS DFC) and add online VoI adaptation under terrain/illumination domain shift.
2. **Cross-modal adaptation from rovers to aerial map:** Propagate confirmed LiDAR+RGB rover observations to visually similar unvisited RGB cells on the same plot.
3. **Adaptive drone altitude (6 m / 2 m) + 2 rovers:** Extend active acquisition beyond ground dispatch to aerial standoff selection.

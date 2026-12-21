# PHDSIM research handoff — SCOUT semantic branch

Updated: **2026-12-19** (branch `master`).

> Earlier October PST900/UrbanIng work and November corridors/elevation pilots were removed from `master` after commit `2f3dc96` to keep the active research branch lean (Python 3.11+ stdlib only). Full history remains available in Git at `2f3dc96`.

## Frozen project anchors

1. **Task & fleet:** Multi-agent semantic terrain mapping (24 × 18 grid, 0.5 m cells, seeded Earth-analogue profiles) with 2 RGB quadcopters (X500) and 2 LiDAR ground rovers.
2. **Plug-in perception:** `SemanticEstimator` black-box protocol in `src/phdsim/belief/semantic_terrain.py`, with `JointGMMClassifier(K=3)` in `src/phdsim/belief/semantic_gmm.py` (exact RGB/LiDAR/fused marginalization, fitted strictly on `seeds.fit`).
3. **Minimal benchmark CLI:** `phdsim scout-bench` (`src/phdsim/cli/scout_bench.py`, `bench_config.py`, `bench_runner.py`) with disjoint `fit` / `cal` / `test` splits and no radio/queue physics simulation by design.
4. **Unified decentralized 5-step agent loop for UAV + UGV + passive `base` (implemented 2026-12-04–2026-12-07):**
   - Per-agent local maps + strictly passive `base` receiver (`src/phdsim/experiments/scout/decentralized_mission.py`); end-of-mission accuracy is evaluated strictly on the map assembled at `base`.
   - Unified event-driven loop for both UGVs and active multi-altitude UAVs (`fixed_sweep` remains the UAV baseline), with altitude-dependent RGB resolution (`rgb_resolution_cells`: `1` at ≤3 m, `2` at 6 m) and finest-resolution pooling/comm upgrades.
   - 4 composable plug-ins (`{"type", "params"}` in JSON with top-level defaults and per-variant overrides; legacy shared-map policies remain intact):
     - `src/phdsim/decision/sampler/`: `regular_grid`, `local_plus_random`, `coarse_to_fine` (all support optional `altitudes_m` for UAVs)
      - `src/phdsim/decision/estimator/`: `entropy`, `voi_table`, `online_voi` (zero-ground-truth per-agent Empirical-Bayes online VoI from black-box fusion shifts, class-count-invariant `max_rgb_confidence` + `confidence_bins`), `propagated` (domain-agnostic wrapper coupling any base estimator with `CrossModalPropagator.expected_influence`), `aerial_uncertainty`
      - `src/phdsim/decision/planner/`: `greedy`, `receding_horizon_beam` (plus `fixed_sweep` for UAVs; unified 3D X500 / 2D ground `transition_cost`)
      - `src/phdsim/decision/comm/`: `broadcast_all`, `selective` with 3-way `fusion_mode` switch (`features_at_base`, `predictions_at_base`, `edge_fusion`)
      - `src/phdsim/decision/propagation/`: `none`, `naive` (ungated ablation), `gated` (3-gate source/target/consistency + anchor-seeded 4-connected BFS + `expected_influence` lookahead, zero single-linkage chaining)
   - Verified with 49 Python unit tests + 4 SCOUT Studio JS tests (`scout-replay-v1` frames include `messages`).
5. **Frozen visualizer:** `apps/scout-studio/` for `scout-replay-v1` replays.

## Latest verified pilot results

All runs use `JointGMMClassifier(K=3)` with disjoint `fit` / `cal` / `test` splits. These are synthetic pilot results, not confirmed research novelty.

### Decentralized base-evaluated pilot — `24×18`, 30 seeds (`2001–2030`, `configs/scout/bench_decentralized.json`)

| Variant | Sampler | Estimator | Planner | Comm | Acc % | Δ RGB | Visits | Rov E | Ticks | Cells | Eval | ms |
|---|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `rgb_only` | — | — | — | — | 73.01 | +0.00 | 0.00 | 0.00 | 33.0 | 0.0 | 0.0 | 0.00 |
| `v1_bcast` | `regular_grid` | `voi_table` | `greedy` | `broadcast_all` | 80.29 | +7.28 | 6.10 | 18.24 | 41.4 | 2824.1 | 171.5 | 15.27 |
| `v2_selcomm` | `regular_grid` | `voi_table` | `greedy` | `selective` | 80.12 | +7.11 | 6.17 | 18.66 | 42.7 | 1029.7 | 136.1 | 8.11 |
| `v3_localrnd` | `local_plus_random` | `voi_table` | `greedy` | `selective` | 80.58 | +7.57 | 8.03 | 20.17 | 45.0 | 1054.8 | 137.2 | 9.75 |
| `v4_c2f` | `coarse_to_fine` | `voi_table` | `greedy` | `selective` | 79.88 | +6.87 | 6.90 | 17.68 | 42.1 | 1025.2 | 199.1 | 11.94 |
| `v5_c2f_beam` | `coarse_to_fine` | `voi_table` | `receding_horizon_beam` | `selective` | 80.46 | +7.45 | 7.33 | 18.09 | 42.8 | 1032.7 | 203.9 | 14.97 |
| `v6_ent_beam` | `regular_grid` | `entropy` | `receding_horizon_beam` | `selective` | 81.98 | +8.97 | 12.93 | 31.01 | 55.3 | 986.4 | 104.2 | 11.19 |

### Fusion/payload placement pilot — `24×18`, 30 seeds (`configs/scout/bench_fusion_modes.json`)
- Under `broadcast_all`: `features_at_base` **80.29%**, `predictions_at_base` **80.15%**, `edge_fusion` **80.10%** (`base` sends zero raw features and never runs `SemanticEstimator` in the latter two).
- Under `selective`: `features_at_base` **80.12%**, `predictions_at_base` **79.87%**, `edge_fusion` **79.84%** (`~1024–1030` cells vs `2824`).

### Cross-modal propagation ablation — `24×18`, 30 seeds (`configs/scout/bench_propagation.json`, `selective` + `edge_fusion`)

| Variant | Estimator | Prop | Acc % | Δ RGB | Visits | Rov E | PropC | BlkC |
|---|---|---|---:|---:|---:|---:|---:|---:|
| `rgb_only` | — | — | 73.01 | +0.00 | 0.00 | 0.00 | 0.0 | 0.0 |
| `p0_none_voi` | `voi_table` | `none` | 79.84 | +6.83 | 6.17 | 18.66 | 0.0 | 0.0 |
| `p1_naive_voi` | `voi_table` | `naive` (global, base-only) | 72.34 | -0.67 | 6.17 | 18.66 | 190.2 | 0.0 |
| `p2_gated_glob` | `voi_table` | `gated` (global, base-only) | 79.22 | +6.21 | 6.17 | 18.66 | 70.4 | 42.5 |
| `p3_gated_conn` | `voi_table` | `gated` (anchor-BFS `4 m`, base-only) | **80.90** | **+7.89** | 6.17 | 18.66 | 32.1 | 7.9 |
| `p4_gated_p2p` | `voi_table` | `gated` (anchor-BFS `4 m`, + P2P) | **80.78** | **+7.77** | **4.50** | **15.08** | 43.0 | 6.5 |
| `p5_ent_none` | `entropy` | `none` | 81.54 | +8.53 | 12.37 | 31.23 | 0.0 | 0.0 |
| `p6_ent_gated` | `entropy` | `gated` (anchor-BFS `4 m`, + P2P) | **83.19** | **+10.19** | **10.67** | **29.41** | 71.0 | 7.9 |

### Larger map tight-budget pilot — `48×36` (1728 cells, 80 tiles, rover budget 25.0), 10 seeds
- Baseline (`configs/scout/bench_decentralized_large.json`): `rgb_only` **74.13%** (`122.0` ticks); `v1_bcast` **78.80%** (`9071` cells) vs `v2_selcomm` **78.79%** (`-60.4%` cells -> `3588`). All non-propagating variants saturate near ~78.5–79.0% because rovers physically reach only ~18% of tiles.
- Cross-modal propagation ablation (`configs/scout/bench_propagation_large.json`, `selective` + `edge_fusion`):

| Variant | Estimator | Prop | Acc % | Δ RGB | Visits | Rov E | PropC | BlkC |
|---|---|---|---:|---:|---:|---:|---:|---:|
| `rgb_only` | — | — | 74.13 | +0.00 | 0.00 | 0.00 | 0.0 | 0.0 |
| `p0_none_voi` | `voi_table` | `none` | 78.70 | +4.57 | 13.00 | 48.36 | 0.0 | 0.0 |
| `p1_naive_voi` | `voi_table` | `naive` (global, base-only) | 69.92 | -4.20 | 13.00 | 48.36 | 933.2 | 0.0 |
| `p2_gated_conn` | `voi_table` | `gated` (anchor-BFS `4 m`, base-only) | **81.99** | **+7.87** | 13.00 | 48.36 | 186.1 | 47.4 |
| `p3_gated_p2p` | `voi_table` | `gated` (anchor-BFS `4 m`, + P2P) | **83.22** | **+9.09** | **9.80** | **46.91** | 216.2 | 37.2 |
| `p4_ent_none` | `entropy` | `none` | 78.80 | +4.68 | 14.30 | 48.30 | 0.0 | 0.0 |
| `p5_ent_gated` | `entropy` | `gated` (anchor-BFS `4 m`, + P2P) | **82.55** | **+8.42** | **11.40** | 48.41 | 273.7 | 48.5 |

### Zero-ground-truth `online_voi` pilot (all with `selective` + `edge_fusion` + `gated` anchor-BFS `4 m` + P2P)
- **`agri` profile (`24×18`, 30 seeds, `configs/scout/bench_online_voi_agri.json`):** `rgb_only` **80.34%**; `entropy` **92.15%** (`9.77` visits, `27.84` E); offline `voi_table` (20 `cal` seeds) **91.33%** (`8.27` visits, `24.30` E); cold-start `online_voi` (**0 `cal` seeds**) **91.98%** (`8.10` visits, `23.77` E — beats `voi_table` on accuracy, visits, and energy simultaneously).
- **`default` profile (`24×18`, 30 seeds, `configs/scout/bench_online_voi.json`):** `rgb_only` **73.01%**; offline `voi_table` **80.78%** (`4.50` visits, `15.08` E); cold-start `online_voi` (`expected_acc_gain` + P2P) **82.31%** (`9.80` visits, `27.01` E); cold-start `online_voi` (`entropy_drop` + P2P) **82.98%** (`9.80` visits, `28.20` E); `entropy` **83.19%** (`10.67` visits, `29.41` E).
- **Illumination domain shift (`48×36` tight budget, `fit`/`cal` at `1.0` → `test` at `0.70`, 10 seeds, `configs/scout/bench_online_voi_illum.json`):** `rgb_only` **53.28%**; `entropy` **55.39%** (`+2.11 pp`); stale offline `voi_table` **56.48%** (`+3.20 pp`); cold-start `online_voi` (**0 `cal` seeds**) **56.77%** (`+3.49 pp`, #1 across all variants).

### Propagator-coupled acquisition (`PropagatedValueEstimator`) pilot — `selective` + `edge_fusion` + `gated` anchor-BFS `4 m` + P2P
- **Exact probabilistic submodular beam + Empirical-Bayes `reliability_gate` (`ρ = n/(n+s)` on cold-start `online_voi`):**
  - **Fast aerial overview (`48×36`, UAV `6 m` / 36-tick sweep, rover budget `18.0`, 10 seeds, `configs/scout/bench_propagated_est_overview.json`):**
    - `voi_table` + `beam(H=2)`: `76.67%` → **`prop(voi_table, λ=0.50)` + exact probabilistic submodular `beam(H=2)`**: **`77.35%`** (`+0.68 pp`, up from `77.12%` binary beam with fewer visits `10.10` vs `10.20`).
    - Zero-`cal` `online_voi` + `greedy`: `76.68%` → ungated `prop(online_voi)` **dropped to `75.66%`** (`-1.02 pp`) → **Empirical-Bayes `reliability_gate=True` `prop(online_voi)` jumped to `77.50%`** (`+1.84 pp` over ungated, `+0.82 pp` over `λ=0`, **#1 overall with 0 `cal` seeds**).
  - **Slow low-altitude UAV frontier (`48×36`, UAV `3 m` / 122-tick sweep, rover budget `25.0`, 10 seeds, `configs/scout/bench_propagated_est_large.json`):**
    - `prop(voi_table, λ=0.50)` + exact submodular `beam(H=2)`: **`82.44%`** vs `voi_table + beam` `82.03%` (`+0.41 pp`).
    - Zero-`cal` `online_voi` + `greedy`: `82.54%` → ungated `prop(online_voi)` `82.31%` → **`reliability_gate=True` `prop(online_voi)` `82.62%`** (`+0.31 pp` over ungated, beats `λ=0` and `entropy` `82.55%`).
  - **Tight-budget `24×18` (`rover_energy_budget=8.0`, 30 seeds, `configs/scout/bench_propagated_est_24x18.json`):** `prop(voi_table, λ=0.25)` improves modestly (`80.17%` → `80.39%`, `3W/26T/1L`); tiny 20-tile map leaves few simultaneous candidates for `online_voi` (`80.25%` vs `79.41%`).
  - **Key finding — resolvability coupling:** Coupling propagation with `entropy` (`-0.55` to `-0.90 pp`) or ungated cold-start `online_voi` (`-1.02 pp`) degrades accuracy because large unresolvable/aliased patches act as false attractors; gating halo amplification by Empirical-Bayes confusion-pair reliability `ρ = n / (n + s)` eliminates the cold-start trap without needing offline `cal` seeds.

### Model-agnosticism stress test — discriminative `MultimodalMLPClassifier` (`mlp`, 16 hidden units, pure Python Adam)
- **Tight-budget `48×36` (`3 m`, rover budget `25.0`, 10 seeds, `configs/scout/bench_mlp_propagation_48x36.json`, paired with `JointGMM`):**
  - `rgb_only` **73.72%**; `voi_table` (`none`) **78.88%** (`+5.16 pp`, `13.1` visits); `voi_table` (`naive`) **68.81%** (**`-4.91 pp` collapse**); `voi_table` (`gated` + P2P) **82.12%** (**`+8.40 pp`**, `10.6` visits, `-19%` visits); `online_voi` (0 `cal`) + `gated` P2P **80.58%** (`12.0` visits); **`prop(online_voi, reliability_gate=True)` (0 `cal`) `81.40%`** (**`+0.82 pp`** over `online_voi`, beats `entropy + gated` `81.16%` with fewer visits `11.7` vs `12.6`).
- **Fast overview `48×36` (`6 m`, rover budget `18.0`, 10 seeds, `configs/scout/bench_mlp_overview_48x36.json`):**
  - `rgb_only` **69.76%**; `voi_table` (`none`) **72.14%** (`+2.38 pp`, `9.6` visits); `voi_table` (`naive`) **61.12%** (**`-8.63 pp` collapse**); `voi_table` (`gated` + P2P) **75.74%** (`+5.98 pp`, `7.9` visits); `prop(voi_table) + beam` **76.02%** (`+6.26 pp`, `8.5` visits); zero-`cal` `online_voi + gated` **76.18%** (`+6.42 pp`).
- **Key finding:** All core effects (visual-aliasing collapse under `naive`, `gated` + P2P accuracy jump with fewer visits, zero-`cal` `online_voi`, and `propagated` lookahead) replicate across both generative (`JointGMM`) and discriminative (`MultimodalMLP`) black-box classifiers.

### Fleet scalability pilot — `48×36` (`6 m`, 10 seeds, zero-`cal` `prop(online_voi)` + `selective` + `edge_fusion` + `gated` P2P, `configs/scout/bench_scalability_48x36.json`)
- **Scaling team size (`1U+1G` → `4U+4G`, `18 E`/rover):** `rgb_only (2U+0G)` **70.62%** → `1U+1G` **73.29%** (`72.1` ticks) → `2U+2G` **77.50%** (`62.5` ticks, `3797` cells) → `2U+4G` **78.50%** (`5955` cells) → `4U+4G` **79.18%** (`+8.56 pp`, `6453` cells).
- **Propagation efficiency vs brute-force fleet doubling:** `2U+2G` **with** `gated` P2P + `prop(online_voi)` (**77.50%**, `11.3` visits, `34.45` E) beats a **2× larger `4U+4G` team without propagation** (**77.36%**, `23.0` visits, `67.64` E) using half the rover energy.
- **Communication traffic scaling (`selective` vs `broadcast_all`):** traffic savings grow with team size — `-57.4%` at `2U+2G` (`3797` vs `8912` cells) → **`-67.0%` at `4U+4G`** (`6453` vs `19529` cells) with `< 0.4 pp` accuracy difference.
- **Equal-total-energy parallelism (`36 E` total):** `4U+4G` (`9 E`/rover) reaches **76.90%** in **34.3 ticks** vs `2U+2G` (`18 E`/rover) **77.50%** in **62.5 ticks** (**`-45%` makespan**).

### 3-modal heterogeneous fleet & emergent role specialization pilot — `UAV RGB + UGV LiDAR + UGV Thermal` (`48×36`, `6 m`, 10 seeds, `configs/scout/bench_3modal_48x36.json`)
- **Physical sensor complementarity (independent `temperature_c` RNG stream, zero change to 2-modal benchmarks):**
  - `exposed_soil` vs `rock` (dark visual alias): **LiDAR resolves** (flat vs rough), Thermal cannot (both warm `~33–34 °C`).
  - `exposed_soil` vs `low_vegetation` (flat dry brown alias): **Thermal resolves** (warm `34 °C` vs cool `21 °C`), LiDAR cannot (both flat `0.012 m`).
  - Zero hardcoded sensor-to-class rules, zero ground truth online, zero `cal` seeds; modality-scoped P2P feedback & intent blocking prevent cross-modality VoI poisoning while allowing complementary rovers to rescue unresolved sites.
- **Paired `2U+2G` apples-to-apples comparison (`rover_energy_budget=28.0`, `selective` + `edge_fusion` + `gated` P2P, `JointGMM(K=3)`):**

| Variant | Fleet | Estimator | Prop | Acc % | Δ RGB | Visits | Rov E | PropC |
|---|---|---|---|---:|---:|---:|---:|---:|
| `rgb_only` | `2U+0G` | — | — | 70.47 | +0.00 | 0.00 | 0.00 | 0.0 |
| `m1_2L_prop` | `2U+2L` | `prop(online_voi)` | `gated` | 78.42 | +7.95 | 16.70 | 53.56 | 183.8 |
| `m2_2T_prop` | `2U+2T` | `prop(online_voi)` | `gated` | 78.52 | +8.06 | 16.30 | 52.78 | 147.0 |
| `m3_1L1T_ent` | `2U+1L+1T` | `entropy` | `gated` | 78.79 | +8.32 | 21.00 | 54.59 | 160.9 |
| `m4_1L1T_onl` | `2U+1L+1T` | `online_voi` | `gated` | 80.35 | +9.88 | 16.60 | 52.94 | 207.4 |
| `m5_1L1T_prop` | `2U+1L+1T` | `prop(online_voi)` | `gated` | **82.01** | **+11.54** | **16.10** | **52.65** | 258.4 |
| `m6_1L1T_noprop` | `2U+1L+1T` | `online_voi` | `none` | 78.11 | +7.64 | 18.80 | 52.92 | 0.0 |

- **Emergent role specialization (10 seeds, `2U+1L+1T`, `E=28`):**
  - Blind `entropy`: LiDAR rover wastes **27.3%** of visits on `low_vegetation` (`45.5%` rock); Thermal rover wastes **36.0%** of visits on `rock` (`30.6%` vegetation).
  - Zero-`cal` `online_voi`: LiDAR cuts wasted `low_vegetation` visits to **17.3%**; Thermal jumps to **63.7%** `low_vegetation` and cuts wasted `rock` visits to **11.0%**.
  - Zero-`cal` `prop(online_voi)`: LiDAR reaches **60.0%** `rock` / **9.3%** `low_vegetation` (`-66%` waste); Thermal reaches **55.8%** `low_vegetation` / **15.1%** `rock` (`-58%` waste), while cutting team visits by **-23%** (`16.1` vs `21.0`) and beating both single-sensor teams by **+3.5 pp**.
- **Scaling & model-agnosticism checks (`2U+2L+2T`, `E=18`):**
  - `JointGMM` (10 seeds): `2U+4L` **78.45%**, `2U+4T` **79.18%**, `2U+2L+2T (entropy)` **79.42%** (`22.0` visits) → `2U+2L+2T (online_voi)` **80.77%** (`16.9` visits).
  - `MultimodalMLP` (5 seeds): `2U+4L` **77.67%**, `2U+4T` **77.30%**, `2U+2L+2T (entropy)` **77.27%** → **`2U+2L+2T (prop(online_voi))` 81.01%** (`+3.74 pp` over blind `entropy`).
- Verified with **59 Python unit tests + 4 SCOUT Studio JS tests**; 2-modal benchmarks remain bit-for-bit identical (`include_thermal=False` when no thermal rovers are configured).

### Full-fleet active UAV (`6m/2m`, `resolution_cells=2` at `6m`) + UGV pilot — `24×18`, 30 seeds (`configs/scout/bench_decentralized_fleet.json`)
- `v1_uav_fixed` (`fixed_sweep` 3 m, `res=1`): **80.12%**, UAV E `49.98`, Rov E `18.66`, `1029.7` cells.
- `v2_uav_greedy` (active 6 m `res=2` / 2 m `res=1`): **79.47%**, UAV E `100.40`, Rov E `18.30`, `1726.8` cells.
- `v3_uav_beam` (active beam UAV + beam UGV): **79.32%**, UAV E `100.94`, Rov E `17.33`.

## Next research stage (designed, not yet implemented)

1. **Formal mathematical specification (`docs/FORMULATION.md`):**
   - Document the unified multi-fidelity decentralized active perception formulation (submodular probabilistic coverage $F(S)$, Empirical-Bayes `online_voi` reliability gating, emergent heterogeneous role specialization, and consistency-gated cross-modal kernel propagation).
2. **Stronger SOTA planner baseline (`MCTS`):**
   - Add an MCTS planner plug-in alongside `greedy` and `receding_horizon_beam` for SOTA comparison tables.



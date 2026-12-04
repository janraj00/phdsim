# SCOUT Mission Control Demo

Interactive multi-domain demo of the **SCOUT decision & follow-up planning layer**.

SCOUT does **not** replace standard drones or vision classifiers. Instead, it sits between a lightweight edge vision model and the field crew/fleet: it calibrates overconfident model outputs, applies asymmetric mission risk, automatically closes safe areas, and plans a short follow-up route only for uncertain high-risk points.

---

## How the demo works (4 steps)

1. **Prompt → Mission configuration ([`prompt_setup.py`](../../src/phdsim/demo/prompt_setup.py))**
   - You choose a domain preset (**Concrete Bridge**, **Solar PV**, **Terrain 2×UAV + 2×UGV**) or edit the natural-language prompt.
   - The prompt compiler extracts:
     - **Target classes & severity tiers** (critical faults vs moderate vs benign),
     - **Available fleet/crew** (e.g. RGB drone + NDT lift, DJI M30T + electrician, or 2× UAV RGB + 2× UGV LiDAR),
     - **Follow-up budget (%)** and **asymmetric risk weights**.

2. **Fast Stage-1 scan ([`data_generator.py`](../../src/phdsim/demo/data_generator.py))**
   - Each tile on the map represents one inspected zone/panel/span with predicted class probabilities from a lightweight Stage-1 classifier.
   - In **real-data mode** (standalone HTML bundle or when local datasets exist under `runs/datasets/`), tiles use held-out test photos and real model probabilities from:
     - **Concrete Bridges (`MCDS`)** — 9 damage classes, pretrained `ResNet18 + MLP`.
     - **Solar PV (`Raptor Maps`)** — 12 IR anomaly classes, `PV-CNN` Overview → Comprehensive.
     - **Multi-Agent Terrain (`phdsim`)** — live procedural terrain with `JointGMMClassifier`.
   - In **zero-dependency Docker/local mode** without local datasets, Bridges and PV automatically use pure-stdlib synthetic generators that reproduce the same overconfidence failure modes, while Terrain always runs live `phdsim`.

3. **SCOUT decision engine ([`engine.py`](../../src/phdsim/demo/engine.py) → `phdsim.decision.risk`)**
   - **Temperature calibration** corrects overconfident neural networks (e.g. `T = 2.45` on ResNet18 bridges) so tail probability mass on critical defects is preserved.
   - **Asymmetric Bayes risk** computes the expected cost of auto-closing each tile with class $j$:
     $$\text{Risk}(j) = \sum_i p_{\text{cal}}(i)\, L(i, j)$$
     where missing a critical fault (`L = 15..20`) costs far more than a false alarm (`L = 3..4`) or verifying the tile (`c_esc = 0.8..1.5`).
   - If the lowest auto-close risk still exceeds the escalation cost (`min_j Risk(j) > c_esc`), SCOUT escalates the point instead of closing it blindly.
   - **Stage-2 selective re-scan (PV & Terrain):** SCOUT spends the follow-up budget (`Budget %`) on the highest-risk tiles, substituting a closer/secondary sensor reading (`Comprehensive IR` or `UGV LiDAR`) before making the final decision.

4. **Follow-up route & fair baseline comparison**
   - Selected targets are ordered into a short loop using **nearest-neighbor + 2-opt TSP** and exported as a DJI Pilot 2 compatible **`.KML`** waypoint file.
   - On the exact same tiles and **exact same number of verified points**, SCOUT is compared against:
     - **Raw model (`argmax`)** — trusts the detector everywhere (0% verification).
     - **Standard (`Confidence threshold`)** — sends the lowest-confidence points to review, ignoring which errors are catastrophic vs cosmetic.

---

## What every parameter means

All parameters live inside the collapsed **Advanced settings** drawer so the main screen stays clean for live demos:

| Parameter | What it controls | Effect when increased |
|---|---|---|
| **Budżet dogrywki (%)** | Share of tiles checked by the Stage-2 drone/rover pass | Longer follow-up route, fewer remaining uncertainties |
| **Koszt przeoczenia wady krytycznej** | Penalty for labeling a critical defect as safe/cosmetic | SCOUT becomes more conservative around critical tail risk |
| **Koszt weryfikacji / eskalacji** | Cost of checking one tile (inspector, lift, or extra flight) | Fewer escalations, more automatic closures |
| **Kalibracja temperatury (`T`)** | Post-hoc logit scaling fitted on a disjoint calibration split | Turning OFF shows how overconfident classifiers fool risk decisions |
| **Weryfikacja Etapu 2** | Applies Stage-2 close-up IR (PV) or UGV LiDAR (Terrain) on routed tiles | Turning OFF isolates Stage-1 triage without secondary sensing |
| **Odsetek wad (generator)** | Fault density when clicking **Losuj inną scenę** | Generates harder/more damaged assets for stress-testing |

---

## How to run

### Option 1 — Docker (no local Python 3.11+ required)
```sh
docker compose up --build
# Open http://127.0.0.1:8770/
```

### Option 2 — Local Python 3.11+ (zero external packages)
```sh
PYTHONPATH=src python3 apps/scout-demo/serve.py --port 8770
# Open http://127.0.0.1:8770/
```

### Option 3 — Single-file offline HTML bundle (for live pitches without a server)
```sh
PYTHONPATH=src python3 apps/scout-demo/build_demo.py --output runs/scout-demo/scout_demo_standalone.html
```

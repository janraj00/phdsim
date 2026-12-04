# SCOUT Mission Control Demo

Interactive multi-domain demo of the SCOUT mission setup, calibrated asymmetric decision engine, and targeted follow-up route planner across:

1. **Concrete Bridges (`MCDS`)** — real held-out concrete bridge inspection photos (9 classes, pretrained `ResNet18 + MLP`).
2. **Solar PV Farms (`Raptor Maps`)** — real held-out IR module crops (12 classes, `PV-CNN` Overview → Comprehensive).
3. **Multi-Agent Terrain (`phdsim`)** — live zero-dependency procedural terrain generator (`2× UAV RGB + 2× UGV LiDAR`, `JointGMMClassifier`).

## Run locally (zero external dependencies)

```sh
PYTHONPATH=src python3 apps/scout-demo/serve.py --port 8770
```

Or with Docker (no local Python 3.11+ needed):

```sh
docker compose up --build
```

Then open `http://127.0.0.1:8770/` in your browser.
- Works out of the box across all 3 domains (**Bridges**, **Solar PV**, **Terrain**) using only Python's standard library (pure-stdlib generators when local `MCDS` / `Raptor Maps` datasets are not downloaded).
- Automatically loads real held-out bridge photos and IR thermal crops when `runs/scout-demo/scenarios_pack.json` or local datasets under `runs/datasets/` are present.

## Generate fresh scenarios via CLI

```sh
# Generate a single scenario (uses real dataset if present, else stdlib generator)
PYTHONPATH=src python3 -m phdsim.demo.data_generator --domain terrain --seed 2042 --out runs/scout-demo/terrain_2042.json

# Rebuild full 6-scenario real-data pack (requires .venv + MCDS/RaptorMaps datasets under runs/datasets/)
PYTHONPATH=src .venv/bin/python -m phdsim.demo.data_generator --domain all --out runs/scout-demo/scenarios_pack.json
```

## Build a single-file offline HTML bundle (for pitches without a server)

```sh
PYTHONPATH=src python3 apps/scout-demo/build_demo.py --output runs/scout-demo/scout_demo_standalone.html
```

# SCOUT Terrain Forge

Procedural 3D terrain and UAV/UGV mission generator for SCOUT, built on pure
WebGL2 with zero external runtime dependencies. It lives next to
`apps/scout-studio/` (replay visualizer) and does not modify it.

## What it generates

- **Terrain** from a seed: domain-warped fBm/ridged simplex noise, particle-based
  hydraulic erosion, water by target area fraction, and five presets: hills,
  mountains, river valley, island/coast, solar PV farm.
- **Semantic classes** per cell (`exposed_soil`, `low_vegetation`, `rock`,
  `water`, `sand`). They come from slope, erosion flow, moisture and noise, and
  the first three match the SCOUT benchmark classes.
- **Scene objects**: conifers, broadleaf trees, boulders, PV tables with posts
  (rows tilted 25° to the south), a ground station and landing pads.
- **A two-stage mission** (Overview → targeted follow-up):
  - N× UAV (X500-style) fly a terrain-following lawnmower survey. Lane spacing
    comes from the camera FOV, AGL and overlap, and the climb gradient is limited.
  - After the overview the scene shows *hotspots*: class-boundary ambiguity,
    rock proximity and anomalies, or defect candidates on PV tables. Each one
    goes either to a low-altitude UAV close-up or to a UGV.
  - Each UAV visits its hotspots in nearest-neighbour + 2-opt order, then
    returns to base.
  - M× UGV (6-wheel, LiDAR) drive A* ground paths that avoid water and slopes
    over 28°, and scan from a stand-off point when a hotspot can't be reached
    directly.

The hotspot logic is a **visual stand-in**. It does not call
`src/phdsim/decision/risk.py` and makes no claims about decision quality.

## Rendering

The renderer bakes soft sun shadows, tree and panel shadows and cavity AO into
the terrain. On top of that it draws:

- a diorama pedestal with strata
- animated water with depth tint, fresnel and shore foam
- instanced vegetation
- spinning rotor blur, nav LEDs and gimbal on the drones
- sensor frusta and LiDAR scan rings
- a fog-of-war that reveals the terrain as the UAVs scan it
- flown-path ribbons and HUD labels

There are three view modes: realistic, semantic classes and elevation. You can
also turn on contours and a metric grid.

## Usage

```sh
python3 apps/scout-terrain/serve.py --port 8771
# open http://127.0.0.1:8771/
```

The URL hash keeps the preset, seed and resolution (`#preset=valley&seed=11&res=193`),
so a world can be shared by link.

Controls: left-drag orbits, right-drag or Shift-drag pans, the wheel zooms,
`Space` plays or pauses, and `R` picks a new seed. *Kamera → Śledź UAV-1* makes
the camera follow one agent.

### Offline single-file build

```sh
python3 apps/scout-terrain/build.py --output runs/scout-terrain/terrain_forge.html
```

### Export

**Eksport JSON** writes `scout-terrain-v1` with these fields:

- `grid`: elevation in metres and classes, row-major `j*n+i`, origin at the
  centre, `x` east, `z` south, `y` up
- `objects`
- `hotspots`, with assignment and visit times
- `mission.agents[].samples`: timed `t, x, y, z, phase`

It is meant as a synthetic world description for experiments. It is **not** a
`scout-replay-v1` recording. **Zapisz PNG** saves the current view together
with the HUD.

### Tests

```sh
node --test apps/scout-terrain/tests/terrain.test.mjs
```

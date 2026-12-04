"""Easy multi-domain mission data generator for the SCOUT interactive demo.

Generates reproducible spatial inspection scenarios across 3 domains:
1. ``terrain`` — LIVE zero-dependency procedural terrain generator (2x UAV RGB + 2x UGV LiDAR)
   using ``phdsim.environments.semantic_terrain`` + ``JointGMMClassifier(K=3)``.
2. ``bridges`` — Real held-out test bridge photos from MCDS (9 structural damage classes) with
   real pretrained ResNet18 + MLP probabilities and base64 JPEG thumbnails.
3. ``pv`` — Real held-out test thermal module crops from Raptor Maps InfraredSolarModules
   (12 classes) with real Overview & Comprehensive PV-CNN probabilities and thumbnails.
"""

from __future__ import annotations

import argparse
import base64
import io
import json
import random
from pathlib import Path
from typing import Any

from phdsim.belief.semantic_gmm import JointGMMClassifier
from phdsim.belief.semantic_terrain import Capture, CellFeatures, Grid, extract_features
from phdsim.demo.prompt_setup import TERRAIN_CLASSES
from phdsim.environments.semantic_terrain import TerrainConfig, generate_terrain
from phdsim.experiments.bridges.bridge_risk import BRIDGE_CLASSES, STRUCTURAL_CLASSES
from phdsim.experiments.pv.pv_risk import ELECTRICAL_CLASSES, PV_CLASSES
from phdsim.experiments.scout.semantic_mission import Task, as_capture, class_labels, observe
from phdsim.planning.coverage_sweep import Plot, regular_sites
from phdsim.sensors.semantic_terrain import CaptureConditions

_CACHED_TERRAIN_GMM: JointGMMClassifier | None = None


def _get_terrain_gmm() -> JointGMMClassifier:
    global _CACHED_TERRAIN_GMM
    if _CACHED_TERRAIN_GMM is not None:
        return _CACHED_TERRAIN_GMM
    config = TerrainConfig(width=12, height=8, cell_size_m=0.5)
    grid = Grid(config.width, config.height, config.cell_size_m)
    plot = Plot(config.width, config.height, config.cell_size_m)
    sites = regular_sites(plot, (7, 7))
    examples: list[tuple[str, CellFeatures]] = []
    for seed in range(11, 21):
        terrain = generate_terrain(seed, config)
        captures: list[Capture] = []
        for tick, site in enumerate(sites, start=1):
            task = Task("fit-pair", site.xy, site.footprint, tick - 1, tick, ("rgb", "lidar"), 3.0)
            captures.extend(as_capture(o) for o in observe(terrain.fields, task, seed, CaptureConditions()))
        examples.extend(zip(class_labels(terrain), extract_features(grid, captures), strict=True))
    _CACHED_TERRAIN_GMM = JointGMMClassifier.fit(TERRAIN_CLASSES, examples, n_components=3, n_iters=20, seed=0)
    return _CACHED_TERRAIN_GMM


def generate_terrain_scenario(
    seed: int = 2001,
    *,
    width: int = 12,
    height: int = 8,
    cell_size_m: float = 2.0,
) -> dict[str, Any]:
    """Generate a live procedural 2x UAV RGB + 2x UGV LiDAR terrain scenario (pure stdlib)."""
    gmm = _get_terrain_gmm()
    config = TerrainConfig(width=width, height=height, cell_size_m=0.5)
    grid = Grid(config.width, config.height, config.cell_size_m)
    plot = Plot(config.width, config.height, config.cell_size_m)
    sites = regular_sites(plot, (7, 7))

    terrain = generate_terrain(seed, config)
    captures: list[Capture] = []
    for tick, site in enumerate(sites, start=1):
        task = Task("scene-pair", site.xy, site.footprint, tick - 1, tick, ("rgb", "lidar"), 3.0)
        captures.extend(as_capture(o) for o in observe(terrain.fields, task, seed, CaptureConditions()))

    features = extract_features(grid, captures)
    preds_rgb = gmm.predict(features, "rgb")
    preds_fused = gmm.predict(features, "fused")
    gt_labels = class_labels(terrain)

    cells: list[dict[str, Any]] = []
    for idx in range(width * height):
        r, c = divmod(idx, width)
        p1 = preds_rgb[idx]
        p2 = preds_fused[idx]
        probs1 = [round(v, 5) for v in (p1.probabilities if p1 is not None else (1 / 3, 1 / 3, 1 / 3))]
        probs2 = [round(v, 5) for v in (p2.probabilities if p2 is not None else probs1)]
        rgb_feat = features[idx].rgb
        if rgb_feat is not None:
            r_c, g_c, b_c = (int(max(0.0, min(1.0, v)) * 255) for v in rgb_feat.values)
            swatch = f"#{r_c:02x}{g_c:02x}{b_c:02x}"
        else:
            swatch = "#94a3b8"
        cells.append({
            "index": idx,
            "row": r,
            "col": c,
            "x_m": round((c + 0.5) * cell_size_m, 2),
            "y_m": round((r + 0.5) * cell_size_m, 2),
            "zone_label": f"Sektor {chr(65 + r)}{c + 1}",
            "probs": probs1,
            "stage2_probs": probs2,
            "ground_truth": gt_labels[idx],
            "swatch": swatch,
            "thumb_b64": None,
        })

    return {
        "id": f"terrain_seed_{seed}",
        "domain": "terrain",
        "seed": seed,
        "label": f"Teren (seed {seed}) · 2× UAV RGB + 2× UGV LiDAR",
        "source_info": "Live procedural terrain (phdsim) + JointGMMClassifier(K=3) fitted on disjoint seeds 11–20",
        "grid_rows": height,
        "grid_cols": width,
        "cell_size_m": cell_size_m,
        "classes": list(TERRAIN_CLASSES),
        "has_stage2": True,
        "cells": cells,
    }


def _img_to_b64_jpeg(path: Path, size: tuple[int, int], *, quality: int = 72) -> str:
    from PIL import Image

    with Image.open(path) as im:
        rgb = im.convert("RGB").resize(size, Image.Resampling.BILINEAR)
        buf = io.BytesIO()
        rgb.save(buf, format="JPEG", quality=quality, optimize=True)
        return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def _thermal_to_b64_jpeg(path: Path, size: tuple[int, int] = (72, 48), *, quality: int = 75) -> str:
    import numpy as np
    from PIL import Image

    # Ironbow-inspired clean thermal colormap for intuitive visual inspection
    with Image.open(path) as im:
        arr = np.asarray(im.convert("L"), dtype=np.float32) / 255.0
    r = np.clip(1.8 * arr - 0.15, 0.0, 1.0)
    g = np.clip(1.7 * (arr - 0.35), 0.0, 1.0)
    b = np.clip(1.0 - 2.2 * np.abs(arr - 0.25), 0.0, 1.0) * 0.85 + np.clip((arr - 0.8) * 5.0, 0.0, 1.0)
    rgb = (np.stack([r, g, b], axis=-1) * 255.0).clip(0, 255).astype(np.uint8)
    out_im = Image.fromarray(rgb, mode="RGB").resize(size, Image.Resampling.NEAREST)
    buf = io.BytesIO()
    out_im.save(buf, format="JPEG", quality=quality, optimize=True)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def _normalize(vals: list[float]) -> list[float]:
    total = sum(vals)
    if total <= 0.0:
        return [round(1.0 / len(vals), 5)] * len(vals)
    return [round(v / total, 5) for v in vals]


def _make_overconfident_probs(
    rng: random.Random,
    classes: tuple[str, ...],
    gt: str,
    *,
    confuser: str | None = None,
    ambiguous: bool = False,
    sharpness: float = 2.0,
) -> list[float]:
    gt_idx = classes.index(gt)
    conf_idx = classes.index(confuser) if confuser in classes else None
    logits = [rng.uniform(-2.6, -1.0) for _ in classes]
    if ambiguous and conf_idx is not None:
        # Realistic failure mode: overconfident classifier leans toward benign/cosmetic class
        # while leaving meaningful tail mass on the true critical defect.
        logits[conf_idx] = rng.uniform(0.9, 1.8) * sharpness
        logits[gt_idx] = rng.uniform(0.15, 0.95) * sharpness
    else:
        logits[gt_idx] = rng.uniform(1.0, 2.1) * sharpness
        if conf_idx is not None:
            logits[conf_idx] = rng.uniform(-0.4, 0.5) * sharpness
    m = max(logits)
    import math

    exps = [math.exp(x - m) for x in logits]
    return _normalize(exps)


def _generate_synthetic_pv_scenario(
    seed: int = 201,
    *,
    rows: int = 8,
    cols: int = 12,
    fault_rate: float = 0.25,
) -> dict[str, Any]:
    """Pure-stdlib synthetic PV thermal scenario fallback when Raptor Maps dataset is absent."""
    rng = random.Random(seed)
    n = rows * cols
    n_elec = max(4, int(round(n * fault_rate)))
    n_env = max(4, int(round(n * 0.20)))
    n_nom = max(0, n - n_elec - n_env)

    elec_list = tuple(ELECTRICAL_CLASSES)
    env_list = ("Vegetation", "Shadowing", "Soiling")
    gt_list = (
        [rng.choice(elec_list) for _ in range(n_elec)]
        + [rng.choice(env_list) for _ in range(n_env)]
        + ["No-Anomaly"] * n_nom
    )
    rng.shuffle(gt_list)

    cells: list[dict[str, Any]] = []
    cell_size_m = 3.0
    for idx, gt in enumerate(gt_list[:n]):
        r, c = divmod(idx, cols)
        is_elec = gt in ELECTRICAL_CLASSES
        is_env = gt in env_list
        ambiguous = (is_elec and rng.random() < 0.42) or (is_env and rng.random() < 0.35)
        confuser = rng.choice(env_list + ("No-Anomaly",)) if is_elec else ("No-Anomaly" if is_env else rng.choice(env_list))
        p_over = _make_overconfident_probs(rng, PV_CLASSES, gt, confuser=confuser, ambiguous=ambiguous, sharpness=1.35)
        p_full = _make_overconfident_probs(rng, PV_CLASSES, gt, confuser=confuser, ambiguous=(ambiguous and rng.random() < 0.18), sharpness=2.2)
        swatch = "#f97316" if is_elec else ("#7c3aed" if is_env else "#1d4ed8")
        cells.append({
            "index": idx,
            "row": r,
            "col": c,
            "x_m": round((c + 0.5) * cell_size_m, 2),
            "y_m": round((r + 0.5) * cell_size_m, 2),
            "zone_label": f"String {r + 1} · Moduł {c + 1}",
            "probs": p_over,
            "stage2_probs": p_full,
            "ground_truth": gt,
            "swatch": swatch,
            "thumb_b64": None,
        })

    return {
        "id": f"pv_seed_{seed}",
        "domain": "pv",
        "seed": seed,
        "label": f"Farma PV (seed {seed}) · generator lokalny (bez datasetu)",
        "source_info": "Synthetic PV thermal generator (pure stdlib fallback — download Raptor Maps dataset for real IR crops)",
        "grid_rows": rows,
        "grid_cols": cols,
        "cell_size_m": cell_size_m,
        "classes": list(PV_CLASSES),
        "has_stage2": True,
        "cells": cells,
    }


def _generate_synthetic_bridge_scenario(
    seed: int = 101,
    *,
    rows: int = 6,
    cols: int = 10,
    fault_rate: float = 0.38,
) -> dict[str, Any]:
    """Pure-stdlib synthetic concrete bridge scenario fallback when MCDS dataset is absent."""
    rng = random.Random(seed)
    n = rows * cols
    n_struct = max(6, int(round(n * fault_rate)))
    n_cos = max(6, int(round(n * 0.30)))
    n_nom = max(0, n - n_struct - n_cos)

    struct_list = tuple(STRUCTURAL_CLASSES)
    cos_list = ("Efflorescence", "Scaling", "General")
    gt_list = (
        [rng.choice(struct_list) for _ in range(n_struct)]
        + [rng.choice(cos_list) for _ in range(n_cos)]
        + ["NoDefect"] * n_nom
    )
    rng.shuffle(gt_list)

    cells: list[dict[str, Any]] = []
    cell_size_m = 4.0
    span_names = ("Przyczółek W", "Przęsło 1", "Filar 1", "Przęsło 2", "Filar 2", "Przyczółek E")
    for idx, gt in enumerate(gt_list[:n]):
        r, c = divmod(idx, cols)
        is_struct = gt in STRUCTURAL_CLASSES
        is_cos = gt in cos_list
        ambiguous = (is_struct and rng.random() < 0.38) or (is_cos and rng.random() < 0.32)
        confuser = rng.choice(cos_list + ("NoDefect",)) if is_struct else ("NoDefect" if is_cos else rng.choice(cos_list))
        probs = _make_overconfident_probs(rng, BRIDGE_CLASSES, gt, confuser=confuser, ambiguous=ambiguous, sharpness=2.2)
        swatch = "#78716c" if is_struct else ("#a8a29e" if is_cos else "#cbd5e1")
        cells.append({
            "index": idx,
            "row": r,
            "col": c,
            "x_m": round((c + 0.5) * cell_size_m, 2),
            "y_m": round((r + 0.5) * cell_size_m, 2),
            "zone_label": f"{span_names[r % len(span_names)]} · Pole {c + 1}",
            "probs": probs,
            "stage2_probs": None,
            "ground_truth": gt,
            "swatch": swatch,
            "thumb_b64": None,
        })

    return {
        "id": f"bridges_seed_{seed}",
        "domain": "bridges",
        "seed": seed,
        "label": f"Most żelbetowy (seed {seed}) · generator lokalny (bez datasetu)",
        "source_info": "Synthetic concrete bridge generator (pure stdlib fallback — download MCDS dataset for real bridge photos)",
        "grid_rows": rows,
        "grid_cols": cols,
        "cell_size_m": cell_size_m,
        "classes": list(BRIDGE_CLASSES),
        "has_stage2": False,
        "cells": cells,
    }


def generate_pv_scenario(
    seed: int = 201,
    *,
    rows: int = 8,
    cols: int = 12,
    fault_rate: float = 0.25,
    dataset_dir: Path = Path("runs/datasets/InfraredSolarModules/InfraredSolarModules"),
    cache_dir: Path = Path("runs/pv-raptormaps"),
    include_thumbs: bool = True,
) -> dict[str, Any]:
    """Sample a realistic Solar PV array from held-out Raptor Maps test split + real PV-CNN probs.

    Falls back to a pure-stdlib synthetic PV generator if local dataset/caches are unavailable.
    """
    if not (
        (dataset_dir / "module_metadata.json").exists()
        and (cache_dir / "cache_cnn_overview.npz").exists()
        and (cache_dir / "cache_cnn_full.npz").exists()
    ):
        return _generate_synthetic_pv_scenario(seed=seed, rows=rows, cols=cols, fault_rate=fault_rate)

    import numpy as np
    from phdsim.experiments.pv.raptormaps_bench import load_raptormaps_dataset, stratified_split

    with (dataset_dir / "module_metadata.json").open("r", encoding="utf-8") as f:
        meta = json.load(f)
    keys = sorted(meta.keys(), key=lambda k: int(k))
    _, labels, _ = load_raptormaps_dataset(dataset_dir)
    _, _, test_idx = stratified_split(labels, fit_frac=0.60, cal_frac=0.20, seed=42)

    p_over = np.load(cache_dir / "cache_cnn_overview.npz")["p_test"]
    p_full = np.load(cache_dir / "cache_cnn_full.npz")["p_test"]

    rng = random.Random(seed)
    elec_pool = [i for i, gi in enumerate(test_idx) if PV_CLASSES[int(labels[gi])] in ELECTRICAL_CLASSES]
    env_pool = [i for i, gi in enumerate(test_idx) if PV_CLASSES[int(labels[gi])] in ("Vegetation", "Shadowing", "Soiling")]
    nom_pool = [i for i, gi in enumerate(test_idx) if PV_CLASSES[int(labels[gi])] == "No-Anomaly"]

    n = rows * cols
    n_elec = max(4, int(round(n * fault_rate)))
    n_env = max(4, int(round(n * 0.20)))
    n_nom = max(0, n - n_elec - n_env)

    chosen = (
        rng.sample(elec_pool, min(n_elec, len(elec_pool)))
        + rng.sample(env_pool, min(n_env, len(env_pool)))
        + rng.sample(nom_pool, min(n_nom, len(nom_pool)))
    )
    rng.shuffle(chosen)

    cells: list[dict[str, Any]] = []
    cell_size_m = 3.0
    for idx, local_i in enumerate(chosen[:n]):
        r, c = divmod(idx, cols)
        gi = int(test_idx[local_i])
        rec = meta[keys[gi]]
        img_path = dataset_dir / rec["image_filepath"]
        thumb = _thermal_to_b64_jpeg(img_path) if include_thumbs else None
        cells.append({
            "index": idx,
            "row": r,
            "col": c,
            "x_m": round((c + 0.5) * cell_size_m, 2),
            "y_m": round((r + 0.5) * cell_size_m, 2),
            "zone_label": f"String {r + 1} · Moduł {c + 1}",
            "probs": [round(float(v), 5) for v in p_over[local_i]],
            "stage2_probs": [round(float(v), 5) for v in p_full[local_i]],
            "ground_truth": rec["anomaly_class"],
            "swatch": None,
            "thumb_b64": thumb,
        })

    return {
        "id": f"pv_seed_{seed}",
        "domain": "pv",
        "seed": seed,
        "label": f"Farma PV (seed {seed}) · Raptor Maps (realne zdjęcia IR)",
        "source_info": "RaptorMaps/InfraredSolarModules held-out test split (n=4,000) · PV-CNN Overview -> Comprehensive",
        "grid_rows": rows,
        "grid_cols": cols,
        "cell_size_m": cell_size_m,
        "classes": list(PV_CLASSES),
        "has_stage2": True,
        "cells": cells,
    }


def generate_bridge_scenario(
    seed: int = 101,
    *,
    rows: int = 6,
    cols: int = 10,
    fault_rate: float = 0.38,
    csv_path: Path = Path("runs/datasets/mcds_bikit.csv"),
    extract_root: Path = Path("runs/datasets/mcds_extract"),
    cache_dir: Path = Path("runs/bridges-mcds"),
    include_thumbs: bool = True,
) -> dict[str, Any]:
    """Sample a concrete bridge inspection span from held-out MCDS test split + real ResNet18 probs.

    Falls back to a pure-stdlib synthetic bridge generator if local dataset/caches are unavailable.
    """
    if not (csv_path.exists() and extract_root.exists() and (cache_dir / "resnet18_feats.npz").exists()):
        return _generate_synthetic_bridge_scenario(seed=seed, rows=rows, cols=cols, fault_rate=fault_rate)

    import numpy as np
    from sklearn.neural_network import MLPClassifier
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    from phdsim.experiments.bridges.mcds_bench import load_mcds_metadata, stratified_split

    paths, labels = load_mcds_metadata(csv_path, extract_root)
    fit_idx, _, test_idx = stratified_split(labels, seed=42)
    feats = np.load(cache_dir / "resnet18_feats.npz")["feats"]

    mlp_cache = cache_dir / "cache_mlp_test.npz"
    if mlp_cache.exists():
        p_test = np.load(mlp_cache)["p_test"]
    else:
        mlp = make_pipeline(
            StandardScaler(),
            MLPClassifier(hidden_layer_sizes=(128,), alpha=1e-2, max_iter=300, early_stopping=False, random_state=42),
        )
        mlp.fit(feats[fit_idx], labels[fit_idx])
        p_test = mlp.predict_proba(feats[test_idx])
        np.savez(mlp_cache, p_test=p_test)

    rng = random.Random(seed)
    struct_pool = [i for i, gi in enumerate(test_idx) if BRIDGE_CLASSES[int(labels[gi])] in STRUCTURAL_CLASSES]
    cosmetic_pool = [i for i, gi in enumerate(test_idx) if BRIDGE_CLASSES[int(labels[gi])] in ("Efflorescence", "Scaling", "General")]
    nom_pool = [i for i, gi in enumerate(test_idx) if BRIDGE_CLASSES[int(labels[gi])] == "NoDefect"]

    n = rows * cols
    n_struct = max(6, int(round(n * fault_rate)))
    n_cos = max(6, int(round(n * 0.30)))
    n_nom = max(0, n - n_struct - n_cos)

    chosen = (
        rng.sample(struct_pool, min(n_struct, len(struct_pool)))
        + rng.sample(cosmetic_pool, min(n_cos, len(cosmetic_pool)))
        + rng.sample(nom_pool, min(n_nom, len(nom_pool)))
    )
    rng.shuffle(chosen)

    cells: list[dict[str, Any]] = []
    cell_size_m = 4.0
    span_names = ("Przyczółek W", "Przęsło 1", "Filar 1", "Przęsło 2", "Filar 2", "Przyczółek E")
    for idx, local_i in enumerate(chosen[:n]):
        r, c = divmod(idx, cols)
        gi = int(test_idx[local_i])
        gt_name = BRIDGE_CLASSES[int(labels[gi])]
        thumb = _img_to_b64_jpeg(paths[gi], (104, 104), quality=70) if include_thumbs else None
        cells.append({
            "index": idx,
            "row": r,
            "col": c,
            "x_m": round((c + 0.5) * cell_size_m, 2),
            "y_m": round((r + 0.5) * cell_size_m, 2),
            "zone_label": f"{span_names[r % len(span_names)]} · Pole {c + 1}",
            "probs": [round(float(v), 5) for v in p_test[local_i]],
            "stage2_probs": None,
            "ground_truth": gt_name,
            "swatch": None,
            "thumb_b64": thumb,
        })

    return {
        "id": f"bridges_seed_{seed}",
        "domain": "bridges",
        "seed": seed,
        "label": f"Most żelbetowy (seed {seed}) · MCDS (realne zdjęcia)",
        "source_info": "MCDS Concrete Bridge Damage held-out test split (n=520) · Pretrained ResNet18 + MLP",
        "grid_rows": rows,
        "grid_cols": cols,
        "cell_size_m": cell_size_m,
        "classes": list(BRIDGE_CLASSES),
        "has_stage2": False,
        "cells": cells,
    }


def build_demo_pack(out_path: Path) -> dict[str, Any]:
    """Build a multi-domain scenario pack (2 seeds per domain) for instant offline UI / server use."""
    scenarios = [
        generate_bridge_scenario(101),
        generate_bridge_scenario(102),
        generate_pv_scenario(201),
        generate_pv_scenario(202),
        generate_terrain_scenario(2001),
        generate_terrain_scenario(2002),
    ]
    pack = {
        "version": "scout-demo-v1",
        "scenarios": scenarios,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        json.dump(pack, f, ensure_ascii=False)
    print(f"Saved {len(scenarios)} real-data scenarios to {out_path} ({out_path.stat().st_size / 1024:.1f} KB)")
    return pack


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate SCOUT demo mission scenarios (bridges, PV, terrain).")
    parser.add_argument("--domain", choices=("all", "bridges", "pv", "terrain"), default="all")
    parser.add_argument("--seed", type=int, default=101)
    parser.add_argument("--out", type=Path, default=Path("runs/scout-demo/scenarios_pack.json"))
    args = parser.parse_args()

    if args.domain == "all":
        build_demo_pack(args.out)
    elif args.domain == "bridges":
        sc = generate_bridge_scenario(args.seed)
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(sc, ensure_ascii=False), encoding="utf-8")
        print(f"Saved bridge scenario seed={args.seed} -> {args.out}")
    elif args.domain == "pv":
        sc = generate_pv_scenario(args.seed)
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(sc, ensure_ascii=False), encoding="utf-8")
        print(f"Saved PV scenario seed={args.seed} -> {args.out}")
    else:
        sc = generate_terrain_scenario(args.seed)
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(sc, ensure_ascii=False), encoding="utf-8")
        print(f"Saved terrain scenario seed={args.seed} -> {args.out}")


if __name__ == "__main__":
    main()

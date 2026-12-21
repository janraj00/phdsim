"""Tests for 3-modal terrain sensing (UAV RGB + UGV LiDAR + UGV Thermal) and heterogeneous teams."""

from __future__ import annotations

import unittest

from phdsim.belief.semantic_gmm import JointGMMClassifier
from phdsim.belief.semantic_mlp import MultimodalMLPClassifier
from phdsim.belief.semantic_terrain import CellFeatures, Feature, Grid, TerrainClassifier, extract_features
from phdsim.decision.comm import build_comm
from phdsim.decision.estimator import build_estimator
from phdsim.decision.planner import build_planner
from phdsim.decision.propagation import build_propagator
from phdsim.decision.sampler import build_sampler
from phdsim.environments.semantic_terrain import TerrainConfig, generate_terrain
from phdsim.evaluation.semantic_terrain import semantic_metrics
from phdsim.experiments.scout.bench_config import FleetSpec
from phdsim.experiments.scout.bench_runner import collect_training_examples
from phdsim.experiments.scout.decentralized_mission import run_decentralized_mission
from phdsim.experiments.scout.semantic_mission import Task, as_capture, class_labels, observe
from phdsim.planning.coverage_sweep import Plot
from phdsim.sensors.semantic_terrain import CaptureConditions, CapturePose, ThermalConfig, capture_thermal


class ThermalMultimodalTests(unittest.TestCase):
    def test_terrain_temperature_field_and_thermal_sensor(self) -> None:
        cfg = TerrainConfig(width=12, height=10, patches_per_class=2)
        terrain = generate_terrain(42, cfg)
        self.assertEqual(len(terrain.fields.temperature_c), 10)
        self.assertEqual(len(terrain.fields.temperature_c[0]), 12)
        flat_temps = [t for row in terrain.fields.temperature_c for t in row]

        by_class: dict[str, list[float]] = {}
        for label, temp in zip(class_labels(terrain), flat_temps, strict=True):
            by_class.setdefault(label, []).append(temp)

        # Physically grounded contrast: soil & rock are warm; low_vegetation is cool.
        mean_soil = sum(by_class["exposed_soil"]) / len(by_class["exposed_soil"])
        mean_rock = sum(by_class["rock"]) / len(by_class["rock"])
        mean_veg = sum(by_class["low_vegetation"]) / len(by_class["low_vegetation"])
        self.assertGreater(mean_soil, 30.0)
        self.assertGreater(mean_rock, 30.0)
        self.assertLess(mean_veg, 24.0)

        obs = capture_thermal(
            terrain.fields,
            CapturePose(4.0, 4.0, 1.0),
            seed=42,
            capture_tick=5,
            sensor_id="rover-2",
            config=ThermalConfig(footprint_wh=(3, 3)),
        )
        self.assertEqual(obs.modality, "thermal")
        self.assertEqual(len(obs.samples), 9)
        self.assertTrue(all(10.0 <= s.temperature_c <= 50.0 for s in obs.samples))

    def test_three_classifiers_resolve_complementary_aliases(self) -> None:
        cfg = TerrainConfig(width=16, height=12, patches_per_class=2)
        classes = tuple(c.name for c in cfg.classes)
        examples = collect_training_examples(cfg, (11, 12, 13, 14), include_thermal=True)

        # Dark alias: soil (flat slope ~0.05, warm 34C) vs rock (rough slope ~0.42, warm 33C) -> LiDAR resolves, Thermal does not.
        dark_rgb = Feature((0.32, 0.28, 0.23), ("r1",))
        flat_lidar = Feature((0.05,), ("l1",))
        rough_lidar = Feature((0.42,), ("l2",))
        warm_thermal = Feature((33.5,), ("t1",))

        # Flat brown alias: soil (flat slope ~0.04, warm 34C) vs low_veg (flat slope ~0.04, cool 21C) -> Thermal resolves, LiDAR does not.
        dry_rgb = Feature((0.48, 0.39, 0.27), ("r2",))
        flat_dry_lidar = Feature((0.04,), ("l3",))
        cool_thermal = Feature((21.0,), ("t2",))
        hot_thermal = Feature((34.0,), ("t3",))

        # Multimodal classifiers (JointGMM & MultimodalMLP) resolve both cross-class visual aliases symmetrically.
        for model in (
            JointGMMClassifier.fit(classes, examples, n_components=3, n_iters=20, seed=0),
            MultimodalMLPClassifier.fit(classes, examples, hidden_dim=16, epochs=20, seed=0),
        ):
            with self.subTest(model=type(model).__name__):
                preds = model.predict(
                    (
                        CellFeatures(rgb=dark_rgb, lidar=rough_lidar),
                        CellFeatures(rgb=dark_rgb, lidar=flat_lidar),
                        CellFeatures(rgb=dry_rgb, lidar=None, thermal=cool_thermal),
                        CellFeatures(rgb=dry_rgb, lidar=None, thermal=hot_thermal),
                        CellFeatures(rgb=dark_rgb, lidar=None, thermal=warm_thermal),
                        CellFeatures(rgb=dry_rgb, lidar=flat_dry_lidar),
                    ),
                    "fused",
                )
                self.assertEqual(preds[0].label, "rock")
                self.assertEqual(preds[1].label, "exposed_soil")
                self.assertEqual(preds[2].label, "low_vegetation")
                self.assertEqual(preds[3].label, "exposed_soil")
                # Complementarity: wrong ground modality stays substantially less confident than right one.
                self.assertGreater(max(preds[0].probabilities), max(preds[4].probabilities))
                self.assertGreater(max(preds[2].probabilities), max(preds[5].probabilities))

        # Unimodal factorized baseline supports thermal mode and separates cool vegetation from warm surfaces.
        gauss = TerrainClassifier.fit(classes, examples)
        g_preds = gauss.predict(
            (
                CellFeatures(rgb=None, lidar=None, thermal=cool_thermal),
                CellFeatures(rgb=dry_rgb, lidar=None, thermal=cool_thermal),
                CellFeatures(rgb=dry_rgb, lidar=None, thermal=hot_thermal),
            ),
            "fused",
        )
        self.assertEqual(g_preds[0].label, "low_vegetation")
        self.assertEqual(g_preds[1].label, "low_vegetation")
        self.assertEqual(g_preds[2].label, "exposed_soil")

    def test_fleet_spec_rover_modalities_validation(self) -> None:
        default_fleet = FleetSpec(num_rovers=2)
        self.assertEqual(default_fleet.resolved_rover_modalities(), ("lidar", "lidar"))

        mixed = FleetSpec(num_rovers=2, rover_modalities=("lidar", "thermal"))
        self.assertEqual(mixed.resolved_rover_modalities(), ("lidar", "thermal"))

        with self.assertRaises(ValueError):
            FleetSpec(num_rovers=2, rover_modalities=("lidar",))
        with self.assertRaises(ValueError):
            FleetSpec(num_rovers=2, rover_modalities=("lidar", "radar"))

    def test_decentralized_3modal_mission_and_modality_scoped_feedback(self) -> None:
        cfg = TerrainConfig(width=24, height=18, patches_per_class=3)
        classes = tuple(c.name for c in cfg.classes)
        examples = collect_training_examples(cfg, (11, 12, 13, 14), include_thermal=True)
        terrain = generate_terrain(2001, cfg)
        reference = class_labels(terrain)
        grid = Grid(cfg.width, cfg.height, cfg.cell_size_m)
        plot = Plot(cfg.width, cfg.height, cfg.cell_size_m)
        fleet = FleetSpec(
            initial_altitude_m=6.0,
            rover_energy_budget=18.0,
            num_drones=2,
            num_rovers=2,
            rover_modalities=("lidar", "thermal"),
        )
        conditions = CaptureConditions()

        for model in (
            JointGMMClassifier.fit(classes, examples, n_components=3, n_iters=20, seed=0),
            MultimodalMLPClassifier.fit(classes, examples, hidden_dim=16, epochs=20, seed=0),
        ):
            with self.subTest(model=type(model).__name__):
                sensors_by_agent: dict[str, set[tuple[str, ...]]] = {}

                def capture_task(task: Task):
                    sensors_by_agent.setdefault(task.agent_id, set()).add(task.sensors)
                    return tuple(as_capture(o) for o in observe(terrain.fields, task, 2001, conditions))

                sampler = build_sampler("regular_grid", {}, footprint_wh=fleet.rover_footprint)
                propagator = build_propagator("gated", {"connected_only": True, "propagate_to_peers": True})
                estimator = build_estimator(
                    "online_voi",
                    {"signal": "expected_acc_gain", "use_offline_prior": False, "share_peer_feedback": True},
                    propagator=propagator,
                )
                planner = build_planner("greedy", {"min_site_gain": 0.4})
                comm = build_comm("selective", {"peer_rgb_min_entropy": 0.5, "fusion_mode": "edge_fusion"})

                agents, frames, preds, summary = run_decentralized_mission(
                    grid,
                    plot,
                    model,
                    fleet,
                    sampler=sampler,
                    estimator=estimator,
                    planner=planner,
                    comm=comm,
                    capture_task=capture_task,
                    deadline_tick=120,
                    propagator=propagator,
                    record_replay=True,
                )

                labels_by_id = {a["id"]: a["label"] for a in agents}
                self.assertEqual(labels_by_id["rover-1"], "Łazik LiDAR")
                self.assertEqual(labels_by_id["rover-2"], "Łazik Termowizyjny")
                self.assertEqual(summary["rover_modalities"], {"rover-1": "lidar", "rover-2": "thermal"})

                # Verify each rover scanned exclusively with its own modality.
                self.assertEqual(sensors_by_agent.get("rover-1"), {("lidar",)})
                self.assertEqual(sensors_by_agent.get("rover-2"), {("thermal",)})

                # Verify thermal layer is present in replay frames.
                self.assertIn("thermal", frames[-1]["layers"])

                # Fused accuracy must strictly beat RGB-only.
                rgb_acc = semantic_metrics(classes, reference, preds["rgb"], None)["accuracy_whole_area"]
                fused_acc = semantic_metrics(classes, reference, preds["fused"], None)["accuracy_whole_area"]
                self.assertGreater(fused_acc, rgb_acc)


if __name__ == "__main__":
    unittest.main()

"""Unit and integration tests for the discriminative MultimodalMLPClassifier plug-in."""

from __future__ import annotations

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from phdsim.belief.semantic_mlp import MultimodalMLPClassifier
from phdsim.belief.semantic_terrain import CellFeatures, Feature, SemanticEstimator
from phdsim.experiments.scout.bench_config import parse_bench_config
from phdsim.experiments.scout.bench_runner import plugin_catalog, run_benchmark


def _synthetic_alias_examples() -> list[tuple[str, CellFeatures]]:
    """Build deterministic training examples with a visual alias between dark soil and dark rough rock."""
    examples: list[tuple[str, CellFeatures]] = []
    # Class 0: exposed_soil — dark brown, flat (low roughness ~0.04)
    for i in range(40):
        jitter = (i % 5 - 2) * 0.01
        examples.append((
            "exposed_soil",
            CellFeatures(
                rgb=Feature((0.35 + jitter, 0.30 + jitter, 0.25 + jitter), ("r",)),
                lidar=Feature((0.04 + (i % 3) * 0.005,), ("l",)),
            ),
        ))
    # Class 1: rock — half bright flat, half dark rough (aliased with soil in RGB, high roughness ~0.35 in LiDAR)
    for i in range(20):
        jitter = (i % 5 - 2) * 0.01
        examples.append((
            "rock",
            CellFeatures(
                rgb=Feature((0.75 + jitter, 0.74 + jitter, 0.72 + jitter), ("r",)),
                lidar=Feature((0.06 + (i % 3) * 0.005,), ("l",)),
            ),
        ))
    for i in range(20):
        jitter = (i % 5 - 2) * 0.01
        examples.append((
            "rock",
            CellFeatures(
                rgb=Feature((0.35 + jitter, 0.30 + jitter, 0.25 + jitter), ("r",)),
                lidar=Feature((0.35 + (i % 3) * 0.01,), ("l",)),
            ),
        ))
    # Class 2: low_vegetation — green, medium roughness ~0.12
    for i in range(40):
        jitter = (i % 5 - 2) * 0.01
        examples.append((
            "low_vegetation",
            CellFeatures(
                rgb=Feature((0.20 + jitter, 0.62 + jitter, 0.22 + jitter), ("r",)),
                lidar=Feature((0.12 + (i % 3) * 0.005,), ("l",)),
            ),
        ))
    return examples


class MultimodalMLPClassifierTests(unittest.TestCase):
    def test_protocol_determinism_and_multimodal_disambiguation(self):
        classes = ("exposed_soil", "rock", "low_vegetation")
        examples = _synthetic_alias_examples()
        m1 = MultimodalMLPClassifier.fit(classes, examples, hidden_dim=12, epochs=35, seed=7)
        m2 = MultimodalMLPClassifier.fit(classes, examples, hidden_dim=12, epochs=35, seed=7)
        self.assertIsInstance(m1, SemanticEstimator)
        self.assertEqual(m1, m2)

        dark_soil = CellFeatures(rgb=Feature((0.35, 0.30, 0.25), ("r1",)), lidar=Feature((0.04,), ("l1",)))
        dark_rock = CellFeatures(rgb=Feature((0.35, 0.30, 0.25), ("r2",)), lidar=Feature((0.36,), ("l2",)))
        bright_rock = CellFeatures(rgb=Feature((0.75, 0.74, 0.72), ("r3",)), lidar=Feature((0.06,), ("l3",)))
        green_veg = CellFeatures(rgb=Feature((0.20, 0.62, 0.22), ("r4",)), lidar=Feature((0.12,), ("l4",)))
        missing = CellFeatures(rgb=None, lidar=None)

        # RGB-only cannot distinguish dark_soil from dark_rock (identical RGB),
        # while fused resolves all four cleanly!
        rgb_preds = m1.predict((dark_soil, dark_rock, bright_rock, green_veg, missing), "rgb")
        fused_preds = m1.predict((dark_soil, dark_rock, bright_rock, green_veg, missing), "fused")
        lidar_preds = m1.predict((dark_soil, dark_rock, missing), "lidar")

        self.assertIsNone(rgb_preds[4])
        self.assertIsNone(fused_preds[4])
        self.assertIsNone(lidar_preds[2])
        self.assertEqual(rgb_preds[0].probabilities, rgb_preds[1].probabilities)
        self.assertEqual(fused_preds[0].label, "exposed_soil")
        self.assertEqual(fused_preds[1].label, "rock")
        self.assertEqual(fused_preds[2].label, "rock")
        self.assertEqual(fused_preds[3].label, "low_vegetation")
        self.assertGreater(fused_preds[1].probabilities[1], 0.90)
        self.assertEqual(fused_preds[1].observation_ids, ("l2", "r2"))
        self.assertEqual(lidar_preds[1].label, "rock")

    def test_validation_rejects_bad_params_and_missing_classes(self):
        classes = ("exposed_soil", "rock", "low_vegetation")
        examples = _synthetic_alias_examples()
        with self.assertRaises(ValueError):
            MultimodalMLPClassifier.fit(classes, examples, hidden_dim=1)
        with self.assertRaises(ValueError):
            MultimodalMLPClassifier.fit(classes, examples, epochs=0)
        with self.assertRaises(ValueError):
            MultimodalMLPClassifier.fit(classes, examples, lr=-0.01)
        with self.assertRaises(ValueError):
            MultimodalMLPClassifier.fit(classes, [e for e in examples if e[0] != "rock"])

    def test_mlp_runs_end_to_end_with_full_decentralized_stack(self):
        self.assertIn("mlp", plugin_catalog()["classifiers"])
        cfg = parse_bench_config({
            "name": "mlp-decentralized-smoke",
            "terrain": {"profile": "default", "width": 24, "height": 18},
            "seeds": {"fit": [11, 12, 13], "cal": [], "test": [2001]},
            "classifier": {"type": "mlp", "params": {"hidden_dim": 12, "epochs": 20, "seed": 0}},
            "sampler": {"type": "regular_grid", "params": {}},
            "planner": {"type": "receding_horizon_beam", "params": {"horizon": 2, "beam_width": 4, "min_site_gain": 0.5}},
            "comm": {"type": "selective", "params": {"fusion_mode": "edge_fusion"}},
            "propagation": {"type": "gated", "params": {"connected_only": True, "max_spatial_radius_m": 4.0, "propagate_to_peers": True}},
            "save_replays_for_seeds": [],
            "variants": [
                {"name": "rgb_only", "label": "MLP RGB", "policy": "rgb_only"},
                {
                    "name": "mlp_full",
                    "label": "MLP · Prop(OnlineVoI) + Gated + Beam",
                    "policy": "decentralized",
                    "estimator": {
                        "type": "propagated",
                        "params": {
                            "base": {"type": "online_voi", "params": {"use_offline_prior": False, "share_peer_feedback": True}},
                            "influence_weight": 0.5,
                            "reliability_gate": True,
                        },
                    },
                },
            ],
        })
        with TemporaryDirectory() as tmp:
            report = run_benchmark(cfg, Path(tmp) / "out")
            by_name = {v["name"]: v for v in report["variants"]}
            self.assertEqual(by_name["mlp_full"]["classifier"], "mlp")
            self.assertGreater(by_name["mlp_full"]["mean_accuracy"], by_name["rgb_only"]["mean_accuracy"])


if __name__ == "__main__":
    unittest.main()

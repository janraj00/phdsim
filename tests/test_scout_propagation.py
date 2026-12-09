"""Unit and integration tests for selective 3-gate cross-modal propagation."""

from __future__ import annotations

import unittest

from phdsim.belief.semantic_terrain import Grid, Prediction
from phdsim.decision.comm import SelectiveComm
from phdsim.decision.estimator import EntropyEstimator
from phdsim.decision.planner import GreedyRoverPlanner
from phdsim.decision.propagation import GatedPropagator, NaivePropagator, NonePropagator
from phdsim.decision.sampler import RegularGridSampler
from phdsim.decision.types import ReferenceAnchor
from phdsim.environments.semantic_terrain import TerrainConfig, generate_terrain
from phdsim.experiments.scout.bench_config import FleetSpec
from phdsim.experiments.scout.bench_runner import plugin_catalog
from phdsim.experiments.scout.decentralized_mission import run_decentralized_mission
from phdsim.experiments.scout.semantic_mission import as_capture, fit_classifier, observe
from phdsim.planning.coverage_sweep import Plot
from phdsim.sensors.semantic_terrain import CaptureConditions


CLASSES = ("exposed_soil", "rock", "low_vegetation")


class CrossModalPropagationTests(unittest.TestCase):
    def test_gated_propagator_isolates_connected_patch_and_blocks_visual_alias(self):
        # 5x1 strip:
        #   x=0,1: dark patch A (0.32, 0.28, 0.23) -> rover anchors say "rock"
        #   x=2:   green barrier (0.25, 0.45, 0.21) -> confident "low_vegetation"
        #   x=3,4: dark patch B (0.32, 0.28, 0.23) -> same RGB, visually disconnected!
        grid = Grid(5, 1, 0.5)
        dark = (0.32, 0.28, 0.23)
        green = (0.25, 0.45, 0.21)
        rgb_feats = (dark, dark, green, dark, dark)
        uncertain_dark = Prediction("exposed_soil", (0.50, 0.48, 0.02), ("rgb-1",))
        confident_green = Prediction("low_vegetation", (0.01, 0.01, 0.98), ("rgb-1",))
        rgb_preds = (uncertain_dark, uncertain_dark, confident_green, uncertain_dark, uncertain_dark)
        lidar_preds = (Prediction("rock", (0.02, 0.96, 0.02), ("lid-1",)), None, None, None, None)
        fused_preds = (lidar_preds[0], uncertain_dark, confident_green, uncertain_dark, uncertain_dark)

        anchors = (
            ReferenceAnchor((0, 0), dark, (0.02, 0.96, 0.02), "rock", 0.17),
            ReferenceAnchor((0, 0), dark, (0.03, 0.95, 0.02), "rock", 0.20),
        )

        # Naive global propagation corrupts the disconnected patch B (x=3,4) as well as x=1.
        naive = NaivePropagator(rgb_radius=0.12)
        naive_out, naive_cells, _ = naive.propagate(CLASSES, grid, rgb_feats, rgb_preds, lidar_preds, fused_preds, anchors)
        self.assertEqual(naive_cells, frozenset({1, 3, 4}))
        self.assertEqual(naive_out[3].label, "rock")

        # Connected gated propagation updates x=1 (same patch A), leaves green barrier (x=2) and patch B (x=3,4) untouched!
        gated = GatedPropagator(connected_only=True, min_anchors=2, min_target_entropy=0.40, min_consistency=0.80)
        gated_out, gated_cells, stats = gated.propagate(CLASSES, grid, rgb_feats, rgb_preds, lidar_preds, fused_preds, anchors)
        self.assertEqual(gated_cells, frozenset({1}))
        self.assertEqual(gated_out[1].label, "rock")
        self.assertEqual(gated_out[3].label, "exposed_soil")
        self.assertEqual(stats["blocked_consistency"], 0)

        # Gate 3 (consistency anti-alias): add a conflicting soil anchor in the same connected patch A -> blocked!
        conflicting = anchors + (ReferenceAnchor((0, 0), dark, (0.95, 0.03, 0.02), "exposed_soil", 0.20),)
        blk_out, blk_cells, blk_stats = gated.propagate(
            CLASSES, grid, rgb_feats, rgb_preds, lidar_preds, fused_preds, conflicting,
        )
        self.assertEqual(blk_cells, frozenset())
        self.assertEqual(blk_out[1].label, "exposed_soil")
        self.assertEqual(blk_stats["blocked_consistency"], 1)

    def test_gated_propagation_respects_source_and_target_confidence_gates(self):
        grid = Grid(3, 1, 0.5)
        rgb_feats = ((0.4, 0.4, 0.4),) * 3
        confident_rgb = Prediction("exposed_soil", (0.97, 0.02, 0.01), ("rgb-1",))
        uncertain_rgb = Prediction("exposed_soil", (0.50, 0.48, 0.02), ("rgb-1",))
        rgb_preds = (uncertain_rgb, confident_rgb, uncertain_rgb)
        lidar_preds = (Prediction("rock", (0.01, 0.98, 0.01), ("l-1",)), None, None)
        fused_preds = (lidar_preds[0], confident_rgb, uncertain_rgb)

        gated = GatedPropagator(max_anchor_entropy=0.35, min_target_entropy=0.40, min_anchors=1, connected_only=True)

        # Noisy anchor (entropy 0.9 > 0.35) must be ignored.
        noisy_anchor = (ReferenceAnchor((0, 0), (0.4, 0.4, 0.4), (0.35, 0.40, 0.25), "rock", 0.95),)
        _, cells_noisy, _ = gated.propagate(CLASSES, grid, rgb_feats, rgb_preds, lidar_preds, fused_preds, noisy_anchor)
        self.assertEqual(cells_noisy, frozenset())

        # Confident anchor updates uncertain cell (idx=2) but does NOT touch confident RGB cell (idx=1).
        good_anchor = (ReferenceAnchor((0, 0), (0.4, 0.4, 0.4), (0.01, 0.98, 0.01), "rock", 0.10),)
        out, cells_good, _ = gated.propagate(CLASSES, grid, rgb_feats, rgb_preds, lidar_preds, fused_preds, good_anchor)
        self.assertEqual(cells_good, frozenset({2}))
        self.assertEqual(out[1].label, "exposed_soil")
        self.assertEqual(out[2].label, "rock")

    def test_gated_propagation_end_to_end_with_edge_fusion_and_catalog(self):
        self.assertEqual(set(plugin_catalog()["propagations"]), {"none", "naive", "gated"})

        cfg = TerrainConfig()
        model = fit_classifier(cfg, (11, 12, 13), classifier="gmm")
        terrain = generate_terrain(2021, cfg)
        grid = Grid(cfg.width, cfg.height, cfg.cell_size_m)
        plot = Plot(cfg.width, cfg.height, cfg.cell_size_m)
        fleet = FleetSpec()
        conditions = CaptureConditions()

        def capture_task(task):
            return tuple(as_capture(o) for o in observe(terrain.fields, task, 2021, conditions))

        _, _, _, sum_none = run_decentralized_mission(
            grid, plot, model, fleet,
            sampler=RegularGridSampler(fleet.rover_footprint),
            estimator=EntropyEstimator(min_rgb_entropy=0.6),
            planner=GreedyRoverPlanner(),
            comm=SelectiveComm(peer_rgb_min_entropy=0.5, fusion_mode="edge_fusion"),
            propagator=NonePropagator(),
            capture_task=capture_task,
        )
        _, frames_prop, _, sum_prop = run_decentralized_mission(
            grid, plot, model, fleet,
            sampler=RegularGridSampler(fleet.rover_footprint),
            estimator=EntropyEstimator(min_rgb_entropy=0.6),
            planner=GreedyRoverPlanner(),
            comm=SelectiveComm(peer_rgb_min_entropy=0.5, fusion_mode="edge_fusion"),
            propagator=GatedPropagator(connected_only=True, propagate_to_peers=True),
            capture_task=capture_task,
        )
        self.assertEqual(sum_none["sent_anchors"], 0)
        self.assertEqual(sum_none["propagated_cells"], 0)
        self.assertGreater(sum_prop["sent_anchors"], 0)
        self.assertGreater(sum_prop["propagated_cells"], 0)
        # Peer propagation reduces redundant rover visits or energy on the same scene.
        self.assertLessEqual(sum_prop["rover_visits"], sum_none["rover_visits"])
        self.assertTrue(any(m.get("anchors", 0) > 0 for f in frames_prop for m in f["messages"]))

    def test_anchor_bfs_prevents_single_linkage_chaining(self):
        # Smooth RGB ramp where adjacent cells differ by ~0.07 (< edge_rgb_radius=0.10),
        # but the far cell (x=3) differs from anchor (x=0) by ~0.21 (> 0.10).
        # Single-linkage BFS would chain all the way to x=3; anchor-seeded BFS stops cleanly at x=1.
        grid = Grid(4, 1, 0.5)
        rgb_feats = (
            (0.30, 0.30, 0.30),
            (0.34, 0.34, 0.34),  # d from x=0 is 0.069 <= 0.10
            (0.38, 0.38, 0.38),  # d from x=0 is 0.139 > 0.10
            (0.42, 0.42, 0.42),  # d from x=0 is 0.208 > 0.10
        )
        uncertain = Prediction("exposed_soil", (0.50, 0.48, 0.02), ("rgb-1",))
        rgb_preds = (uncertain,) * 4
        lidar_preds = (Prediction("rock", (0.01, 0.98, 0.01), ("l-1",)), None, None, None)
        fused_preds = (lidar_preds[0], uncertain, uncertain, uncertain)
        anchors = (ReferenceAnchor((0, 0), rgb_feats[0], (0.01, 0.98, 0.01), "rock", 0.10),)

        gated = GatedPropagator(connected_only=True, edge_rgb_radius=0.10, rgb_radius=0.25, min_anchors=1)
        out, prop_cells, _ = gated.propagate(CLASSES, grid, rgb_feats, rgb_preds, lidar_preds, fused_preds, anchors)
        self.assertEqual(prop_cells, frozenset({1}))
        self.assertEqual(out[1].label, "rock")
        self.assertEqual(out[2].label, "exposed_soil")
        self.assertEqual(out[3].label, "exposed_soil")

    def test_edge_fusion_direct_cells_are_never_overwritten_by_propagation(self):
        from phdsim.decision.types import CellPredictionUpdate
        from phdsim.experiments.scout.decentralized_mission import _LocalBelief

        cfg = TerrainConfig()
        model = fit_classifier(cfg, (11, 12), classifier="gmm")
        grid = Grid(3, 1, 0.5)
        belief = _LocalBelief(grid, model, GatedPropagator(connected_only=True, min_anchors=1))

        dark = (0.32, 0.28, 0.23)
        uncertain_rgb = Prediction("exposed_soil", (0.50, 0.48, 0.02), ("rgb-1",))
        direct_edge_fused = Prediction("exposed_soil", (0.96, 0.02, 0.02), ("lid-1",))
        belief.ingest_predictions((
            CellPredictionUpdate((0, 0), "rgb", uncertain_rgb, rgb=dark),
            CellPredictionUpdate((1, 0), "rgb", uncertain_rgb, rgb=dark),
            CellPredictionUpdate((2, 0), "rgb", uncertain_rgb, rgb=dark),
            # Cell (1, 0) was directly scanned and fused by a rover (edge_fusion -> no separate lidar pred at base)
            CellPredictionUpdate((1, 0), "fused", direct_edge_fused),
        ))
        belief.ingest_anchors((
            ReferenceAnchor((0, 0), dark, (0.01, 0.98, 0.01), "rock", 0.10),
        ))

        est = belief.estimates()
        # Direct edge-fused cell (1, 0) MUST keep its own rover-fused label and must NOT be marked propagated.
        self.assertEqual(est["fused"][1], direct_edge_fused)
        self.assertNotIn(1, belief.propagated_cells())
        # Unvisited neighbor (2, 0) in the same connected dark patch IS propagated.
        self.assertIn(2, belief.propagated_cells())
        self.assertEqual(est["fused"][2].label, "rock")


if __name__ == "__main__":
    unittest.main()


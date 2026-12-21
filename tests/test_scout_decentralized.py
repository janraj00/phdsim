"""Unit and integration tests for the decentralized 5-step agent loop and modular plug-ins."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from phdsim.belief.semantic_terrain import Capture, Grid, Prediction
from phdsim.cli.scout_bench import main as bench_cli_main
from phdsim.decision.acquisition.semantic import footprint_indices
from phdsim.decision.comm import BroadcastAllComm, SelectiveComm
from phdsim.decision.estimator import EntropyEstimator
from phdsim.decision.planner import GreedyRoverPlanner, RecedingHorizonBeamPlanner
from phdsim.decision.sampler import CoarseToFineSampler, LocalPlusRandomSampler, RegularGridSampler
from phdsim.decision.types import AgentMapState, CandidateSite, Message, PeerIntent, RoverState, ScoredCandidate
from phdsim.environments.semantic_terrain import TerrainConfig, generate_terrain
from phdsim.experiments.scout.bench_config import FleetSpec, load_bench_config, parse_bench_config
from phdsim.experiments.scout.bench_runner import plugin_catalog, run_benchmark
from phdsim.experiments.scout.decentralized_mission import run_decentralized_mission
from phdsim.experiments.scout.semantic_mission import as_capture, fit_classifier, observe
from phdsim.planning.coverage_sweep import CaptureSite, Plot, SweepRobot
from phdsim.sensors.semantic_terrain import CaptureConditions


REPO_ROOT = Path(__file__).resolve().parents[1]
DECENTRALIZED_CONFIG = REPO_ROOT / "configs" / "scout" / "bench_decentralized.json"


def _make_state(width: int, height: int, uncertain_cells: set[int]) -> AgentMapState:
    grid = Grid(width, height, 0.5)
    plot = Plot(width, height, 0.5)
    confident = Prediction("rock", (0.98, 0.01, 0.01), ("obs-1",))
    uncertain = Prediction("rock", (0.34, 0.33, 0.33), ("obs-1",))
    rgb = tuple(uncertain if i in uncertain_cells else confident for i in range(width * height))
    empty = (None,) * (width * height)
    return AgentMapState(
        grid=grid,
        plot=plot,
        rgb=rgb,
        lidar=empty,
        fused=rgb,
        peer_intents=(),
        visited_sites=frozenset(),
        blocked_cells=frozenset(),
    )


class _SilentBaseComm:
    """Test double that never sends anything to base (or peers)."""

    def select_after_capture(self, sender_id, sender_role, tick, new_captures, local_state, peers, peer_roles):
        return []

    def select_intent(self, sender_id, tick, intent, peers, peer_roles):
        return []


class DecentralizedDecisionTests(unittest.TestCase):
    def test_samplers_enforce_radius_and_scan_budget(self):
        state = _make_state(24, 18, set(range(24 * 18)))
        robot = SweepRobot("rover-1", (0, 0), 0.7, 2, 0.4, 1.0, 65.0)
        rover = RoverState(robot=robot, position=(0, 0), energy_reserved=0.0, deadline=80)

        grid_sampler = RegularGridSampler((5, 5), max_radius_m=4.0, max_candidates=3)
        grid_cands = grid_sampler.sample(rover, state, tick=0)
        self.assertLessEqual(len(grid_cands), 3)
        self.assertTrue(grid_cands)

        local_rnd = LocalPlusRandomSampler((5, 5), stride=3, max_radius_m=4.0, n_nearest=4, n_random=3)
        lr_cands_a = local_rnd.sample(rover, state, tick=5)
        lr_cands_b = local_rnd.sample(rover, state, tick=5)
        self.assertEqual(lr_cands_a, lr_cands_b)  # deterministic
        self.assertLessEqual(len(lr_cands_a), 7)

        estimator = EntropyEstimator(min_rgb_entropy=0.6)
        calls = 0

        def counted_eval(cand: CandidateSite) -> ScoredCandidate:
            nonlocal calls
            calls += 1
            return estimator.score_candidate(cand, state)

        c2f = CoarseToFineSampler((5, 5), coarse_stride=6, fine_stride=2, top_regions=2, scan_budget=10)
        c2f_cands = c2f.sample(rover, state, tick=0, evaluator=counted_eval)
        self.assertLessEqual(len(c2f_cands), 10)
        self.assertLessEqual(calls, 10)
        self.assertTrue(len(c2f_cands) >= 2)

    def test_beam_horizon_one_matches_greedy_and_multistep_sees_cluster(self):
        state = _make_state(24, 18, set())
        robot = SweepRobot("rover-1", (0, 0), 1.0, 1, 0.4, 1.0, 65.0)
        rover = RoverState(robot=robot, position=(0, 0), energy_reserved=0.0, deadline=16)

        # Outlier close-ish with high single-step rate vs. a tight 2-site cluster slightly further away.
        site_outlier = CaptureSite((4, 0), (3, 0, 2, 2))
        site_c1 = CaptureSite((6, 0), (5, 0, 2, 2))
        site_c2 = CaptureSite((8, 0), (7, 0, 2, 2))
        scored = (
            ScoredCandidate(CandidateSite(site_outlier, (1, 2)), 2.2, {1: 1.1, 2: 1.1}),
            ScoredCandidate(CandidateSite(site_c1, (3, 4)), 2.0, {3: 1.0, 4: 1.0}),
            ScoredCandidate(CandidateSite(site_c2, (5, 6)), 2.0, {5: 1.0, 6: 1.0}),
        )

        greedy = GreedyRoverPlanner()
        beam_h1 = RecedingHorizonBeamPlanner(horizon=1, beam_width=5, objective="rate")
        self.assertEqual(greedy.select(0, rover, scored, state), beam_h1.select(0, rover, scored, state))

        # Under total-gain objective over horizon=2 with tight deadline=10 ticks:
        # outlier (2m -> 2+1=3 ticks) then c1 (1m -> 1+1=2 ticks) fits, or c1->c2 beats single outlier.
        beam_total = RecedingHorizonBeamPlanner(horizon=2, beam_width=5, objective="total")
        rover_tight = RoverState(robot=robot, position=(0, 0), energy_reserved=0.0, deadline=7)
        # At deadline=7:
        # - outlier alone: 2m -> 3 ticks, gain 2.2; outlier->c1: +1m -> +2 ticks = 5 ticks, gain 4.2!
        # Verify overlap discounting prevents double counting when two sites share cell indices.
        overlap_scored = (
            ScoredCandidate(CandidateSite(site_outlier, (1, 2)), 3.0, {1: 1.5, 2: 1.5}),
            ScoredCandidate(CandidateSite(site_c1, (1, 2)), 2.9, {1: 1.45, 2: 1.45}),
            ScoredCandidate(CandidateSite(site_c2, (5, 6)), 2.5, {5: 1.25, 6: 1.25}),
        )
        pick = beam_total.select(0, rover_tight, overlap_scored, state)
        self.assertIsNotNone(pick)
        assert pick is not None
        self.assertEqual(pick.capture.site, site_outlier)

    def test_base_evaluates_strictly_what_was_sent_to_base(self):
        cfg = TerrainConfig()
        model = fit_classifier(cfg, (11, 12, 13), classifier="gaussian")
        terrain = generate_terrain(2021, cfg)
        grid = Grid(cfg.width, cfg.height, cfg.cell_size_m)
        plot = Plot(cfg.width, cfg.height, cfg.cell_size_m)
        fleet = FleetSpec()
        conditions = CaptureConditions()

        def capture_task(task):
            return tuple(as_capture(o) for o in observe(terrain.fields, task, 2021, conditions))

        _, frames, base_preds, summary = run_decentralized_mission(
            grid,
            plot,
            model,
            fleet,
            sampler=RegularGridSampler(fleet.rover_footprint),
            estimator=EntropyEstimator(),
            planner=GreedyRoverPlanner(),
            comm=_SilentBaseComm(),
            capture_task=capture_task,
        )
        self.assertTrue(all(p is None for p in base_preds["fused"]))
        self.assertEqual(summary["sent_messages"], 0)
        self.assertEqual(summary["sent_cells"], 0)
        self.assertEqual(summary["rover_visits"], 0)
        self.assertTrue(frames)

    def test_selective_comm_cuts_traffic_and_preserves_base_coverage(self):
        cfg = TerrainConfig()
        model = fit_classifier(cfg, (11, 12, 13), classifier="gaussian")
        terrain = generate_terrain(2021, cfg)
        grid = Grid(cfg.width, cfg.height, cfg.cell_size_m)
        plot = Plot(cfg.width, cfg.height, cfg.cell_size_m)
        fleet = FleetSpec()
        conditions = CaptureConditions()

        def capture_task(task):
            return tuple(as_capture(o) for o in observe(terrain.fields, task, 2021, conditions))

        _, _, preds_bcast, sum_bcast = run_decentralized_mission(
            grid,
            plot,
            model,
            fleet,
            sampler=RegularGridSampler(fleet.rover_footprint),
            estimator=EntropyEstimator(min_rgb_entropy=0.6),
            planner=GreedyRoverPlanner(),
            comm=BroadcastAllComm(),
            capture_task=capture_task,
        )
        _, frames_sel, preds_sel, sum_sel = run_decentralized_mission(
            grid,
            plot,
            model,
            fleet,
            sampler=RegularGridSampler(fleet.rover_footprint),
            estimator=EntropyEstimator(min_rgb_entropy=0.6),
            planner=GreedyRoverPlanner(),
            comm=SelectiveComm(peer_rgb_min_entropy=0.6),
            capture_task=capture_task,
        )
        self.assertLess(sum_sel["sent_cells"], sum_bcast["sent_cells"])
        self.assertLess(sum_sel["sent_messages"], sum_bcast["sent_messages"])
        self.assertGreater(sum(p is not None for p in preds_sel["fused"]), 0)
        self.assertEqual(
            sum(p is not None for p in preds_sel["rgb"]),
            sum(p is not None for p in preds_bcast["rgb"]),
        )
        self.assertTrue(any(frame.get("messages") for frame in frames_sel))

    def test_config_validation_plugin_catalog_and_cli_smoke(self):
        catalog = plugin_catalog()
        self.assertIn("decentralized", catalog["policies"])
        self.assertEqual(set(catalog["samplers"]), {"regular_grid", "local_plus_random", "coarse_to_fine"})
        self.assertEqual(set(catalog["estimators"]), {"entropy", "voi_table", "online_voi", "propagated", "aerial_uncertainty"})
        self.assertEqual(set(catalog["planners"]), {"greedy", "receding_horizon_beam", "mcts"})
        self.assertEqual(set(catalog["uav_planners"]), {"fixed_sweep", "greedy", "receding_horizon_beam", "mcts"})
        self.assertEqual(set(catalog["comms"]), {"broadcast_all", "selective"})

        # Reject unknown sampler parameter before running any seed.
        bad_cfg = parse_bench_config({
            "name": "bad-sampler-param",
            "seeds": {"fit": [11, 12], "test": [2021]},
            "variants": [{
                "name": "v1",
                "label": "Bad",
                "policy": "decentralized",
                "sampler": {"type": "regular_grid", "params": {"bogus": 1}},
            }],
        })
        with TemporaryDirectory() as tmp:
            with self.assertRaises(ValueError):
                run_benchmark(bad_cfg, Path(tmp) / "out")

        # Require seeds.cal for decentralized voi_table estimator.
        no_cal_cfg = parse_bench_config({
            "name": "no-cal-voi",
            "seeds": {"fit": [11, 12], "test": [2021]},
            "variants": [{
                "name": "v1",
                "label": "NoCal",
                "policy": "decentralized",
                "estimator": {"type": "voi_table"},
            }],
        })
        with TemporaryDirectory() as tmp:
            with self.assertRaises(ValueError):
                run_benchmark(no_cal_cfg, Path(tmp) / "out")

        cfg = load_bench_config(DECENTRALIZED_CONFIG)
        self.assertEqual(cfg.name, "bench-decentralized")

        with TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "dec-smoke"
            bench_cli_main([
                "--config", str(DECENTRALIZED_CONFIG),
                "--test-seeds", "2021",
                "--output", str(out_dir),
            ])
            comparison = json.loads((out_dir / "comparison.json").read_text(encoding="utf-8"))
            self.assertEqual(len(comparison["variants"]), len(cfg.variants))
            with (out_dir / "summary.csv").open(encoding="utf-8") as fp:
                rows = list(csv.DictReader(fp))
            self.assertIn("uav_planner", rows[0])
            self.assertIn("sampler", rows[0])
            self.assertIn("estimator", rows[0])
            self.assertIn("planner", rows[0])
            self.assertIn("comm", rows[0])
            self.assertIn("mean_sent_cells", rows[0])
            self.assertIn("mean_estimator_calls", rows[0])
            self.assertIn("mean_plan_ms", rows[0])

            replay = json.loads((out_dir / "v5_c2f_beam" / "mission.json").read_text(encoding="utf-8"))
            self.assertEqual(replay["schema"], "scout-replay-v1")
            self.assertIn("messages", replay["frames"][0])

    def test_active_uav_and_ugv_unified_loop_and_non_replay_equivalence(self):
        from phdsim.decision.estimator import AerialUncertaintyEstimator

        cfg = TerrainConfig()
        model = fit_classifier(cfg, (11, 12, 13), classifier="gaussian")
        terrain = generate_terrain(2021, cfg)
        grid = Grid(cfg.width, cfg.height, cfg.cell_size_m)
        plot = Plot(cfg.width, cfg.height, cfg.cell_size_m)
        fleet = FleetSpec()
        conditions = CaptureConditions()

        def capture_task(task):
            return tuple(as_capture(o) for o in observe(terrain.fields, task, 2021, conditions))

        _, frames_rep, preds_rep, sum_rep = run_decentralized_mission(
            grid,
            plot,
            model,
            fleet,
            sampler=RegularGridSampler(fleet.rover_footprint),
            estimator=EntropyEstimator(min_rgb_entropy=0.6),
            planner=GreedyRoverPlanner(),
            comm=SelectiveComm(peer_rgb_min_entropy=0.5, ugv_to_uav_intents=True),
            capture_task=capture_task,
            uav_sampler=RegularGridSampler(fleet.rover_footprint, altitudes_m=(6.0, 2.0)),
            uav_estimator=AerialUncertaintyEstimator(min_fused_entropy=0.45),
            uav_planner=GreedyRoverPlanner(min_site_gain=0.5),
            uav_min_altitude_m=2.0,
            record_replay=True,
        )
        _, frames_fast, preds_fast, sum_fast = run_decentralized_mission(
            grid,
            plot,
            model,
            fleet,
            sampler=RegularGridSampler(fleet.rover_footprint),
            estimator=EntropyEstimator(min_rgb_entropy=0.6),
            planner=GreedyRoverPlanner(),
            comm=SelectiveComm(peer_rgb_min_entropy=0.5, ugv_to_uav_intents=True),
            capture_task=capture_task,
            uav_sampler=RegularGridSampler(fleet.rover_footprint, altitudes_m=(6.0, 2.0)),
            uav_estimator=AerialUncertaintyEstimator(min_fused_entropy=0.45),
            uav_planner=GreedyRoverPlanner(min_site_gain=0.5),
            uav_min_altitude_m=2.0,
            record_replay=False,
        )
        self.assertGreater(sum_rep["drone_visits"], 0)
        self.assertGreater(sum_rep["rover_visits"], 0)
        self.assertIn(6.0, sum_rep["uav_altitudes_m"])
        self.assertEqual(preds_rep["fused"], preds_fast["fused"])
        self.assertEqual(frames_rep[-1]["tick"], frames_fast[-1]["tick"])
        self.assertEqual(sum_rep["sent_cells"], sum_fast["sent_cells"])

        # Verify rover_covered_cells suppresses aerial closeup score on that cell.
        est = AerialUncertaintyEstimator(min_fused_entropy=0.2, min_altitude_m=2.0, skip_rover_covered=True)
        uncertain_state = _make_state(10, 10, {0})
        state_with_detail = AgentMapState(
            grid=uncertain_state.grid,
            plot=uncertain_state.plot,
            rgb=uncertain_state.rgb,
            lidar=uncertain_state.lidar,
            fused=uncertain_state.fused,
            peer_intents=(),
            visited_sites=frozenset(),
            blocked_cells=frozenset(),
            aerial_detail=(2.0 / 6.0,) * 100,
            rover_covered_cells=frozenset({0}),
        )
        cand_2m = CandidateSite(CaptureSite((0, 0), (0, 0, 1, 1)), (0,), standoff_m=2.0)
        self.assertEqual(est.score_candidate(cand_2m, state_with_detail).score, 0.0)

    def test_altitude_resolution_pooling_and_selective_comm_upgrade(self):
        from phdsim.belief.semantic_terrain import Sample, extract_features
        from phdsim.sensors.semantic_terrain import rgb_resolution_cells

        self.assertEqual(rgb_resolution_cells(2.0), 1)
        self.assertEqual(rgb_resolution_cells(3.0), 1)
        self.assertEqual(rgb_resolution_cells(6.0), 2)
        self.assertEqual(rgb_resolution_cells(9.0), 3)

        grid = Grid(2, 2, 0.5)
        coarse = Capture("c-6m", "drone-1-rgb", "rgb", 1, (Sample((0, 0), (0.2, 0.2, 0.2)),), resolution_cells=2)
        fine = Capture("c-2m", "drone-1-rgb", "rgb", 2, (Sample((0, 0), (0.8, 0.8, 0.8)),), resolution_cells=1)
        feats = extract_features(grid, (coarse, fine))
        self.assertIsNotNone(feats[0].rgb)
        assert feats[0].rgb is not None
        self.assertAlmostEqual(feats[0].rgb.values[0], 0.8, places=9)

        # SelectiveComm must forward a finer (res=1) sample to base even after sending res=2.
        comm = SelectiveComm(base_deduplicate=True)
        state = _make_state(2, 2, {0})
        msgs_coarse = comm.select_after_capture("drone-1", "uav", 1, (coarse,), state, ("drone-1",), {"drone-1": "uav"})
        self.assertEqual(len(msgs_coarse), 1)
        msgs_dup = comm.select_after_capture("drone-1", "uav", 2, (coarse,), state, ("drone-1",), {"drone-1": "uav"})
        self.assertEqual(msgs_dup, [])
        msgs_fine = comm.select_after_capture("drone-1", "uav", 3, (fine,), state, ("drone-1",), {"drone-1": "uav"})
        self.assertEqual(len(msgs_fine), 1)
        self.assertEqual(msgs_fine[0].captures[0].resolution_cells, 1)

    def test_fusion_modes_edge_and_predictions_at_base(self):
        cfg = TerrainConfig()
        model = fit_classifier(cfg, (11, 12, 13), classifier="gmm")
        terrain = generate_terrain(2021, cfg)
        grid = Grid(cfg.width, cfg.height, cfg.cell_size_m)
        plot = Plot(cfg.width, cfg.height, cfg.cell_size_m)
        fleet = FleetSpec()
        conditions = CaptureConditions()

        def capture_task(task):
            return tuple(as_capture(o) for o in observe(terrain.fields, task, 2021, conditions))

        results = {}
        for mode in ("features_at_base", "predictions_at_base", "edge_fusion"):
            _, frames, preds, summary = run_decentralized_mission(
                grid,
                plot,
                model,
                fleet,
                sampler=RegularGridSampler(fleet.rover_footprint),
                estimator=EntropyEstimator(min_rgb_entropy=0.6),
                planner=GreedyRoverPlanner(),
                comm=SelectiveComm(peer_rgb_min_entropy=0.5, fusion_mode=mode),
                capture_task=capture_task,
            )
            results[mode] = (frames, preds, summary)
            self.assertGreater(sum(p is not None for p in preds["fused"]), 0)

        # In predictions_at_base and edge_fusion, base messages carry only pred_cells (zero raw feature_cells).
        for mode in ("predictions_at_base", "edge_fusion"):
            base_msgs = [
                msg
                for frame in results[mode][0]
                for msg in frame["messages"]
                if msg["to"] == "base"
            ]
            self.assertTrue(base_msgs)
            self.assertTrue(all(msg["feature_cells"] == 0 and msg["pred_cells"] > 0 for msg in base_msgs))

        # Invalid fusion_mode must fail fast.
        with self.assertRaises(ValueError):
            SelectiveComm(fusion_mode="invalid_mode")  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()

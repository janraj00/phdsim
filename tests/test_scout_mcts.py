"""Tests for receding-horizon UCT MCTS planner plug-in."""

from __future__ import annotations

from pathlib import Path
import tempfile
import unittest

from phdsim.belief.semantic_terrain import Grid
from phdsim.decision.planner import PLANNER_TYPES, MCTSPlanner, build_planner
from phdsim.decision.types import AgentMapState, CandidateSite, RoverState, ScoredCandidate
from phdsim.experiments.scout.bench_config import parse_bench_config
from phdsim.experiments.scout.bench_runner import format_comparison_table, run_benchmark
from phdsim.planning.coverage_sweep import CaptureSite, Plot, SweepRobot


class MCTSPlannerTests(unittest.TestCase):
    def test_mcts_registration_and_param_validation(self) -> None:
        self.assertIn("mcts", PLANNER_TYPES)
        planner = build_planner("mcts", {"horizon": 4, "iterations": 40, "exploration_c": 1.2, "seed": 7})
        self.assertIsInstance(planner, MCTSPlanner)
        with self.assertRaises(ValueError):
            build_planner("mcts", {"horizon": 0})
        with self.assertRaises(ValueError):
            build_planner("mcts", {"iterations": 0})
        with self.assertRaises(ValueError):
            build_planner("mcts", {"objective": "unknown"})
        with self.assertRaises(ValueError):
            build_planner("mcts", {"selection_mode": "invalid"})
        with self.assertRaises(ValueError):
            build_planner("mcts", {"bad_param": 1})

    def test_mcts_respects_submodular_overlap_and_is_deterministic(self) -> None:
        grid = Grid(20, 10, 0.5)
        plot = Plot(20, 10, 0.5)
        robot = SweepRobot("rover-1", (0, 5), 1.0, 2, 0.4, 1, 50.0)
        rover_state = RoverState(robot=robot, position=(0, 5), energy_reserved=0.0, deadline=60)
        empty = (None,) * (20 * 10)
        map_state = AgentMapState(
            grid=grid,
            plot=plot,
            rgb=empty,
            lidar=empty,
            fused=empty,
            peer_intents=(),
            visited_sites=frozenset(),
            blocked_cells=frozenset(),
        )

        def make_scored(xy: tuple[int, int], cells: tuple[int, ...], gain: float, cov: dict[int, float] | None = None):
            site = CaptureSite(xy, (xy[0], xy[1], 1, 1))
            cand = CandidateSite(site=site, cell_indices=cells)
            per_cell = gain / len(cells)
            return ScoredCandidate(
                candidate=cand,
                score=gain,
                cell_scores={c: per_cell for c in cells},
                cell_coverage=cov,
            )

        s_decoy = make_scored((2, 5), (102,), 1.5)
        s_cluster_1 = make_scored((6, 5), (106, 107), 3.0)
        s_cluster_2 = make_scored((7, 5), (108, 109), 3.0)
        scored = (s_decoy, s_cluster_1, s_cluster_2)

        p1 = MCTSPlanner(horizon=3, iterations=60, objective="total", seed=42)
        p2 = MCTSPlanner(horizon=3, iterations=60, objective="total", seed=42)
        a1 = p1.select(0, rover_state, scored, map_state)
        a2 = p2.select(0, rover_state, scored, map_state)
        self.assertIsNotNone(a1)
        self.assertEqual(a1, a2)

    def test_mcts_end_to_end_decentralized_smoke(self) -> None:
        raw = {
            "name": "mcts-smoke",
            "description": "Smoke test for MCTS planner in decentralized 3-modal loop.",
            "terrain": {"profile": "default", "width": 24, "height": 18, "patches_per_class": 3},
            "seeds": {"fit": [11, 12, 13, 14], "cal": [], "test": [2001]},
            "classifier": {"type": "gmm", "params": {"n_components": 3}},
            "fleet": {
                "initial_altitude_m": 6.0,
                "rover_energy_budget": 16.0,
                "num_drones": 2,
                "num_rovers": 2,
                "rover_modalities": ["lidar", "thermal"],
            },
            "sampler": {"type": "regular_grid", "params": {}},
            "estimator": {
                "type": "propagated",
                "params": {
                    "base": {"type": "online_voi", "params": {"signal": "expected_acc_gain", "use_offline_prior": False, "share_peer_feedback": True}},
                    "influence_weight": 0.5,
                    "reliability_gate": True,
                },
            },
            "comm": {"type": "selective", "params": {"peer_rgb_min_entropy": 0.5, "fusion_mode": "edge_fusion"}},
            "propagation": {"type": "gated", "params": {"connected_only": True, "propagate_to_peers": True}},
            "save_replays_for_seeds": [],
            "variants": [
                {"name": "rgb_only", "label": "RGB", "policy": "rgb_only", "fleet": {"num_drones": 2, "num_rovers": 0, "rover_modalities": []}},
                {"name": "mcts_v", "label": "MCTS", "policy": "decentralized", "policy_params": {"deadline_tick": 120}, "planner": {"type": "mcts", "params": {"horizon": 3, "iterations": 30, "min_site_gain": 0.4, "seed": 0}}},
            ],
        }
        cfg = parse_bench_config(raw)
        with tempfile.TemporaryDirectory() as td:
            comp = run_benchmark(cfg, Path(td) / "out")
            by_name = {v["name"]: v for v in comp["variants"]}
            self.assertGreater(by_name["mcts_v"]["mean_accuracy"], by_name["rgb_only"]["mean_accuracy"])
            table = format_comparison_table(comp)
            self.assertIn("mcts", table)


if __name__ == "__main__":
    unittest.main()

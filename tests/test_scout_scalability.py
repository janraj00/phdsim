"""Unit and integration tests for arbitrary fleet sizing and multi-robot scalability."""

from __future__ import annotations

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from phdsim.experiments.scout.bench_config import FleetSpec, parse_bench_config
from phdsim.experiments.scout.bench_runner import format_comparison_table, run_benchmark
from phdsim.experiments.scout.decentralized_mission import fleet_start_positions
from phdsim.planning.coverage_sweep import (
    Plot,
    SweepRobot,
    plan_coverage_sweep,
    plan_multi_robot_sweep,
    regular_sites,
)


def _robot(agent_id: str, start_xy: tuple[int, int], budget: float = 200.0) -> SweepRobot:
    return SweepRobot(
        agent_id=agent_id,
        start_xy=start_xy,
        speed_m_per_tick=1.0,
        capture_ticks=1,
        move_energy_per_m=0.5,
        capture_energy=1.0,
        energy_budget=budget,
    )


class FleetScalabilityTests(unittest.TestCase):
    def test_plan_multi_robot_sweep_handles_1_2_4_and_more_robots(self):
        plot = Plot(12, 8, 1.0)
        sites = regular_sites(plot, (2, 2))
        total_cells = plot.width * plot.height

        # N = 1
        p1 = plan_multi_robot_sweep(plot, sites, (_robot("d1", (0, 0)),))
        self.assertEqual(p1.covered_cells, total_cells)
        self.assertEqual(len(p1.routes), 1)

        # N = 2 matches plan_coverage_sweep identically
        r2 = (_robot("d1", (0, 0)), _robot("d2", (11, 7)))
        p2 = plan_multi_robot_sweep(plot, sites, r2)
        self.assertEqual(p2, plan_coverage_sweep(plot, sites, r2))

        # N = 4 reduces makespan substantially vs N = 1
        starts4 = fleet_start_positions(plot, 4)
        r4 = tuple(_robot(f"d{i}", xy) for i, xy in enumerate(starts4, start=1))
        p4 = plan_multi_robot_sweep(plot, sites, r4)
        self.assertEqual(p4.covered_cells, total_cells)
        self.assertEqual(len(p4.routes), 4)
        self.assertLess(p4.makespan_ticks, p1.makespan_ticks)

        # Fewer strips than robots (e.g., 6 robots on 2x2 strips of a 12x4 plot)
        small_plot = Plot(12, 4, 1.0)
        small_sites = regular_sites(small_plot, (2, 2))
        r6 = tuple(_robot(f"d{i}", xy) for i, xy in enumerate(fleet_start_positions(small_plot, 6), start=1))
        p6 = plan_multi_robot_sweep(small_plot, small_sites, r6)
        self.assertEqual(p6.covered_cells, small_plot.width * small_plot.height)
        self.assertEqual(len(p6.routes), 6)

        with self.assertRaises(ValueError):
            plan_multi_robot_sweep(plot, sites, ())
        with self.assertRaises(ValueError):
            plan_multi_robot_sweep(plot, sites, (_robot("dup", (0, 0)), _robot("dup", (1, 1)), _robot("d3", (2, 2))))

    def test_fleet_spec_validation_and_perimeter_starts(self):
        plot = Plot(24, 18, 0.5)
        self.assertEqual(fleet_start_positions(plot, 0), ())
        self.assertEqual(fleet_start_positions(plot, 2), ((0, 0), (23, 17)))
        self.assertEqual(len(fleet_start_positions(plot, 10)), 10)

        with self.assertRaises(ValueError):
            FleetSpec(num_drones=0)
        with self.assertRaises(ValueError):
            FleetSpec(num_rovers=-1)
        with self.assertRaises(ValueError):
            parse_bench_config({
                "name": "bad-fleet",
                "fleet": {"num_drones": 2, "unknown_key": 1},
                "variants": [{"name": "r", "label": "R", "policy": "rgb_only"}],
            })

    def test_end_to_end_scalability_1x1_2x0_4x4_and_selective_comm_savings(self):
        cfg = parse_bench_config({
            "name": "scalability-smoke",
            "terrain": {"profile": "default", "width": 24, "height": 18},
            "seeds": {"fit": [11, 12, 13], "cal": [], "test": [2001]},
            "classifier": {"type": "gmm", "params": {"n_components": 3}},
            "fleet": {
                "initial_altitude_m": 6.0,
                "drone_energy_budget": 100.0,
                "rover_energy_budget": 10.0,
                "num_drones": 2,
                "num_rovers": 2,
            },
            "sampler": {"type": "regular_grid", "params": {}},
            "estimator": {
                "type": "propagated",
                "params": {
                    "base": {"type": "online_voi", "params": {"use_offline_prior": False, "share_peer_feedback": True}},
                    "influence_weight": 0.5,
                    "reliability_gate": True,
                },
            },
            "planner": {"type": "greedy", "params": {"min_site_gain": 0.5}},
            "comm": {"type": "selective", "params": {"fusion_mode": "edge_fusion"}},
            "propagation": {"type": "gated", "params": {"connected_only": True, "max_spatial_radius_m": 4.0, "propagate_to_peers": True}},
            "save_replays_for_seeds": [2001],
            "variants": [
                {"name": "f_1u1g", "label": "1U+1G", "policy": "decentralized", "fleet": {"num_drones": 1, "num_rovers": 1}},
                {"name": "f_2u0g", "label": "2U+0G", "policy": "decentralized", "fleet": {"num_drones": 2, "num_rovers": 0}},
                {"name": "f_4u4g_sel", "label": "4U+4G selective", "policy": "decentralized", "fleet": {"num_drones": 4, "num_rovers": 4}},
                {
                    "name": "f_4u4g_bcast",
                    "label": "4U+4G broadcast",
                    "policy": "decentralized",
                    "fleet": {"num_drones": 4, "num_rovers": 4},
                    "comm": {"type": "broadcast_all", "params": {"fusion_mode": "edge_fusion"}},
                },
            ],
        })
        with TemporaryDirectory() as tmp:
            report = run_benchmark(cfg, Path(tmp) / "out")
            by_name = {v["name"]: v for v in report["variants"]}
            self.assertEqual(by_name["f_1u1g"]["fleet"], "1U+1G")
            self.assertEqual(by_name["f_2u0g"]["fleet"], "2U+0G")
            self.assertEqual(by_name["f_2u0g"]["mean_rover_visits"], 0.0)
            self.assertEqual(by_name["f_4u4g_sel"]["fleet"], "4U+4G")
            # At 8 agents (4U+4G), selective comm must drastically reduce sent cells vs broadcast_all.
            self.assertLess(
                by_name["f_4u4g_sel"]["mean_sent_cells"],
                by_name["f_4u4g_bcast"]["mean_sent_cells"] * 0.4,
            )
            table = format_comparison_table(report)
            self.assertIn("Fleet", table)
            self.assertIn("4U+4G", table)


if __name__ == "__main__":
    unittest.main()

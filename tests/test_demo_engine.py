import unittest
from pathlib import Path

from phdsim.demo.data_generator import (
    generate_bridge_scenario,
    generate_pv_scenario,
    generate_terrain_scenario,
)
from phdsim.demo.engine import evaluate_mission_scenario, export_route_kml, plan_followup_route
from phdsim.demo.prompt_setup import PRESET_PROMPTS, compile_prompt_to_setup


class TestScoutDemoEngine(unittest.TestCase):
    def test_prompt_compiler_detects_domains_budget_and_agents(self) -> None:
        b = compile_prompt_to_setup(PRESET_PROMPTS["bridges"])
        self.assertEqual(b.domain, "bridges")
        self.assertEqual(b.rescan_budget_pct, 20)
        self.assertEqual(len(b.classes), 9)

        p = compile_prompt_to_setup(PRESET_PROMPTS["pv"])
        self.assertEqual(p.domain, "pv")
        self.assertEqual(p.rescan_budget_pct, 25)
        self.assertEqual(len(p.classes), 12)

        t = compile_prompt_to_setup("Zbuduj mapę terenu, skały są krytyczne, 2 drony + 2 łaziki LiDAR, budżet 30%")
        self.assertEqual(t.domain, "terrain")
        self.assertEqual(t.rescan_budget_pct, 30)
        self.assertEqual(len(t.classes), 3)

    def test_live_terrain_generator_and_decision_engine_and_kml(self) -> None:
        scenario = generate_terrain_scenario(seed=2001, width=8, height=6)
        self.assertEqual(len(scenario["cells"]), 48)
        setup = compile_prompt_to_setup(PRESET_PROMPTS["terrain"])
        res = evaluate_mission_scenario(scenario, setup, use_stage2=True)

        self.assertEqual(res["counts"]["total"], 48)
        self.assertGreater(res["counts"]["rescanned"], 0)
        self.assertTrue(res["comparison"]["has_ground_truth"])
        self.assertGreater(res["route"]["distance_m"], 0.0)

        kml = export_route_kml(res)
        self.assertIn("<kml", kml)
        self.assertIn("<LineString>", kml)

    def test_offline_fallback_generators_for_bridges_and_pv(self) -> None:
        missing = Path("/nonexistent-dataset-dir")
        b_sc = generate_bridge_scenario(seed=101, csv_path=missing / "mcds.csv", extract_root=missing, cache_dir=missing)
        self.assertEqual(b_sc["domain"], "bridges")
        self.assertEqual(len(b_sc["cells"]), 60)
        b_res = evaluate_mission_scenario(b_sc, compile_prompt_to_setup(PRESET_PROMPTS["bridges"]))
        self.assertGreater(b_res["counts"]["rescanned"], 0)

        p_sc = generate_pv_scenario(seed=201, dataset_dir=missing, cache_dir=missing)
        self.assertEqual(p_sc["domain"], "pv")
        self.assertEqual(len(p_sc["cells"]), 96)
        p_res = evaluate_mission_scenario(p_sc, compile_prompt_to_setup(PRESET_PROMPTS["pv"]), use_stage2=True)
        self.assertGreater(p_res["counts"]["rescanned"], 0)

    def test_route_planner_handles_empty_and_multiple_points(self) -> None:
        empty = plan_followup_route([])
        self.assertEqual(empty["distance_m"], 0.0)
        route = plan_followup_route([(0, 10.0, 0.0), (1, 10.0, 10.0), (2, 0.0, 10.0), (3, 5.0, 5.0)])
        self.assertEqual(len(route["ordered_indices"]), 4)
        self.assertGreater(route["distance_m"], 20.0)


if __name__ == "__main__":
    unittest.main()

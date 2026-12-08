import json
import shutil
import subprocess
import unittest
from pathlib import Path

from phdsim.decision.terrain_bridge import evaluate_terrain_world

REPO_ROOT = Path(__file__).resolve().parents[1]
TERRAIN_MJS = REPO_ROOT / "apps" / "scout-terrain" / "terrain.mjs"


def _export_from_terrain_forge(preset: str, seed: int) -> dict:
    script = (
        f"import {{generateWorld, worldToJSON}} from {json.dumps(str(TERRAIN_MJS))};"
        f"const w = generateWorld({{preset: {json.dumps(preset)}, seed: {seed}, res: 65}});"
        f"process.stdout.write(JSON.stringify(worldToJSON(w)));"
    )
    out = subprocess.check_output(["node", "--input-type=module", "-e", script], text=True)
    return json.loads(out)


class TestTerrainBridge(unittest.TestCase):
    @unittest.skipUnless(shutil.which("node") and TERRAIN_MJS.exists(), "requires node + apps/scout-terrain/terrain.mjs")
    def test_real_terrain_forge_valley_end_to_end(self) -> None:
        world = _export_from_terrain_forge("valley", seed=11)
        result = evaluate_terrain_world(world)

        self.assertEqual(result["format"], "scout-terrain-decisions-v1")
        self.assertEqual(result["source_preset"], "valley")
        self.assertGreater(len(result["hotspots"]), 0)
        self.assertLessEqual(len(result["hotspots"]), world["fleet"]["hotspots"])

        first = result["hotspots"][0]
        self.assertIn("explanation", first)
        self.assertIn("summary_pl", first["explanation"])
        self.assertIn("risk_breakdown", first["explanation"])
        self.assertIn("counterfactuals", first["explanation"])
        self.assertEqual(result["audit"]["total_points"], len(result["hotspots"]))
        self.assertGreater(result["fleet_plan"]["total_assigned"], 0)

    @unittest.skipUnless(shutil.which("node") and TERRAIN_MJS.exists(), "requires node + apps/scout-terrain/terrain.mjs")
    def test_real_terrain_forge_pv_farm_end_to_end(self) -> None:
        world = _export_from_terrain_forge("pv_farm", seed=7)
        result = evaluate_terrain_world(world, miss_cost=15.0, calibration_enabled=True)

        self.assertEqual(result["format"], "scout-terrain-decisions-v1")
        self.assertEqual(result["source_preset"], "pv_farm")
        self.assertGreater(len(result["hotspots"]), 0)
        self.assertGreater(result["comparison"]["n_candidates"], 10)
        self.assertLessEqual(
            result["comparison"]["scout"]["critical_misses"],
            result["comparison"]["raw_argmax"]["critical_misses"],
        )

    def test_rejects_wrong_format(self) -> None:
        with self.assertRaises(ValueError):
            evaluate_terrain_world({"format": "wrong-v0"})


if __name__ == "__main__":
    unittest.main()

"""Unit and integration tests for zero-ground-truth OnlineVoIEstimator."""

from __future__ import annotations

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from phdsim.belief.semantic_terrain import Grid, Prediction
from phdsim.decision.acquisition.semantic_voi import CrossModalGainEstimator
from phdsim.decision.estimator import ONLINE_VOI_SIGNALS, OnlineVoIEstimator, build_estimator
from phdsim.decision.estimator.online_voi import cross_modal_signal
from phdsim.experiments.scout.bench_config import parse_bench_config
from phdsim.experiments.scout.bench_runner import plugin_catalog, run_benchmark


class OnlineVoIEstimatorTests(unittest.TestCase):
    def test_signals_separate_resolvable_from_unresolvable_confusion(self):
        uncertain_rgb = Prediction("exposed_soil", (0.52, 0.46, 0.02), ("rgb-1",))
        resolved_flip = Prediction("rock", (0.02, 0.96, 0.02), ("rgb-1", "lid-1"))
        unresolved_same = Prediction("exposed_soil", (0.51, 0.47, 0.02), ("rgb-1", "lid-1"))

        for sig in ONLINE_VOI_SIGNALS:
            r_good = cross_modal_signal(uncertain_rgb, resolved_flip, sig)
            r_bad = cross_modal_signal(uncertain_rgb, unresolved_same, sig)
            self.assertGreater(r_good, 0.5, f"signal={sig}")
            self.assertLess(r_bad, 0.05, f"signal={sig}")

    def test_decentralized_per_agent_updates_adapt_without_leaking_to_peers(self):
        est = OnlineVoIEstimator(
            signal="expected_acc_gain",
            prior_strength=5.0,
            prior_scale=0.65,
            noise_floor=0.05,
        )
        # Pair (0, 2): soil vs low_veg (unresolvable)
        unres_rgb = Prediction("exposed_soil", (0.52, 0.02, 0.46), ("r",))
        unres_fused = Prediction("exposed_soil", (0.51, 0.02, 0.47), ("r", "l"))
        # Pair (0, 1): soil vs rock (resolvable)
        res_rgb = Prediction("exposed_soil", (0.52, 0.46, 0.02), ("r",))
        res_fused = Prediction("rock", (0.02, 0.96, 0.02), ("r", "l"))

        before_r1 = est.expected_gain("rover-1", unres_rgb)
        before_r2 = est.expected_gain("rover-2", unres_rgb)
        self.assertGreater(before_r1, 0.2)
        self.assertEqual(before_r1, before_r2)

        # Feed rover-1 one 5x5 tile (15 cells) of unresolvable feedback and 15 cells of resolvable feedback.
        est.observe_fusion("rover-1", [(unres_rgb, unres_fused)] * 15)
        est.observe_fusion("rover-1", [(res_rgb, res_fused)] * 15)

        # rover-1 drops unresolvable pair below 0 while keeping resolvable pair high.
        self.assertLess(est.expected_gain("rover-1", unres_rgb), 0.05)
        self.assertGreater(est.expected_gain("rover-1", res_rgb), 0.5)
        # rover-2 was NOT updated (strictly decentralized per-agent state).
        self.assertEqual(est.expected_gain("rover-2", unres_rgb), before_r2)
        self.assertEqual(est.update_count("rover-1"), 30)
        self.assertEqual(est.update_count("rover-2"), 0)

    def test_warm_start_adapts_away_from_stale_offline_prior(self):
        # Stale offline prior says pair (0, 2) has negative gain (-0.2),
        # but online deployment shows LiDAR resolves it cleanly.
        rgb_02 = Prediction("exposed_soil", (0.52, 0.02, 0.46), ("r",))
        fused_02 = Prediction("low_vegetation", (0.02, 0.02, 0.96), ("r", "l"))
        stale_prior = CrossModalGainEstimator.fit([(rgb_02, -1)] * 20, bins=4, prior_strength=5.0)
        self.assertLess(stale_prior.expected_gain(rgb_02), 0.0)

        est = OnlineVoIEstimator(
            offline_prior=stale_prior,
            use_offline_prior=True,
            prior_strength=5.0,
            noise_floor=0.05,
        )
        self.assertLess(est.expected_gain("rover-1", rgb_02), 0.0)
        est.observe_fusion("rover-1", [(rgb_02, fused_02)] * 15)
        self.assertGreater(est.expected_gain("rover-1", rgb_02), 0.4)

    def test_cold_start_online_voi_runs_end_to_end_with_empty_cal_split(self):
        self.assertIn("online_voi", plugin_catalog()["estimators"])
        cfg = parse_bench_config({
            "name": "online-voi-zero-cal-smoke",
            "terrain": {"profile": "agri", "width": 24, "height": 18, "test_illumination": 0.75},
            "seeds": {"fit": [11, 12, 13], "cal": [], "test": [2021]},
            "classifier": {"type": "gmm", "params": {"n_components": 3}},
            "sampler": {"type": "regular_grid", "params": {}},
            "planner": {"type": "greedy", "params": {"min_site_gain": 0.5}},
            "comm": {"type": "selective", "params": {"fusion_mode": "edge_fusion"}},
            "propagation": {"type": "gated", "params": {"connected_only": True, "max_spatial_radius_m": 4.0, "propagate_to_peers": True}},
            "save_replays_for_seeds": [],
            "variants": [
                {"name": "rgb_only", "label": "RGB", "policy": "rgb_only"},
                {
                    "name": "online_cold",
                    "label": "Online VoI (zero cal)",
                    "policy": "decentralized",
                    "estimator": {"type": "online_voi", "params": {"use_offline_prior": False, "share_peer_feedback": True}},
                },
            ],
        })
        with TemporaryDirectory() as tmp:
            report = run_benchmark(cfg, Path(tmp) / "out")
            by_name = {v["name"]: v for v in report["variants"]}
            self.assertEqual(by_name["online_cold"]["estimator"], "online_voi")
            self.assertGreater(by_name["online_cold"]["mean_rover_visits"], 0.0)

        with self.assertRaises(ValueError):
            build_estimator("online_voi", {"use_offline_prior": True}, gain_estimator=None)

    def test_class_count_invariance_between_3_and_20_classes(self):
        # A 55/45 two-class tie should receive the exact same online_voi score
        # whether there are 3 classes or 20 classes (unlike normalized entropy).
        est3 = OnlineVoIEstimator(max_rgb_confidence=0.75)
        est20 = OnlineVoIEstimator(max_rgb_confidence=0.75)

        rgb3 = Prediction("c0", (0.55, 0.45, 0.0), ("r",))
        fus3 = Prediction("c1", (0.04, 0.96, 0.0), ("r", "l"))
        rgb20 = Prediction("c0", (0.55, 0.45) + (0.0,) * 18, ("r",))
        fus20 = Prediction("c1", (0.04, 0.96) + (0.0,) * 18, ("r", "l"))

        self.assertAlmostEqual(est3.expected_gain("rover-1", rgb3), est20.expected_gain("rover-1", rgb20), places=9)
        est3.observe_fusion("rover-1", [(rgb3, fus3)] * 5)
        est20.observe_fusion("rover-1", [(rgb20, fus20)] * 5)
        self.assertAlmostEqual(est3.expected_gain("rover-1", rgb3), est20.expected_gain("rover-1", rgb20), places=9)

        # Confident 90% cell is skipped regardless of class count.
        conf20 = Prediction("c0", (0.90, 0.10) + (0.0,) * 18, ("r",))
        self.assertEqual(est20.expected_gain("rover-1", conf20), 0.0)


if __name__ == "__main__":
    unittest.main()

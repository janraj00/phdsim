"""Unit and integration tests for propagator-coupled acquisition (PropagatedValueEstimator)."""

from __future__ import annotations

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from phdsim.belief.semantic_terrain import Grid, Prediction
from phdsim.decision.estimator import (
    EntropyEstimator,
    OnlineVoIEstimator,
    PropagatedValueEstimator,
    build_estimator,
    validate_estimator_params,
)
from phdsim.decision.planner.beam import RecedingHorizonBeamPlanner
from phdsim.decision.propagation import GatedPropagator, NonePropagator
from phdsim.decision.types import AgentMapState, CandidateSite, RoverState
from phdsim.experiments.scout.bench_config import parse_bench_config
from phdsim.experiments.scout.bench_runner import plugin_catalog, run_benchmark
from phdsim.planning.coverage_sweep import CaptureSite, Plot, SweepRobot


def _make_two_patch_state() -> tuple[Grid, Plot, AgentMapState, CandidateSite, CandidateSite]:
    """Build a 12x6 grid with two visually identical uncertain patches separated by a barrier.

    Left patch (cols 0..2, rows 0..2): 3x3 = 9 cells (small).
    Barrier (col 3): completely different RGB color (stops connected_only BFS).
    Right patch (cols 4..11, rows 0..5): 8x6 = 48 cells (large).
    Candidate A covers a 2x2 seed inside the small patch; Candidate B covers a 2x2 seed inside the large patch.
    """
    grid = Grid(width=12, height=6, cell_size_m=0.5)
    plot = Plot(width=grid.width, height=grid.height, cell_size_m=grid.cell_size_m)
    n = grid.width * grid.height
    uncertain_pred = Prediction("exposed_soil", (0.52, 0.46, 0.02), ("rgb-1",))
    confident_pred = Prediction("low_vegetation", (0.01, 0.01, 0.98), ("rgb-1",))

    patch_rgb = (0.48, 0.42, 0.35)
    barrier_rgb = (0.10, 0.80, 0.15)

    rgb_preds: list[Prediction | None] = [None] * n
    rgb_feats: list[tuple[float, float, float] | None] = [None] * n
    for y in range(grid.height):
        for x in range(grid.width):
            idx = y * grid.width + x
            if x <= 2 and y <= 2:
                rgb_preds[idx] = uncertain_pred
                rgb_feats[idx] = patch_rgb
            elif x >= 4:
                rgb_preds[idx] = uncertain_pred
                rgb_feats[idx] = patch_rgb
            else:
                rgb_preds[idx] = confident_pred
                rgb_feats[idx] = barrier_rgb

    state = AgentMapState(
        grid=grid,
        plot=plot,
        rgb=tuple(rgb_preds),
        lidar=(None,) * n,
        fused=tuple(rgb_preds),
        peer_intents=(),
        visited_sites=frozenset(),
        blocked_cells=frozenset(),
        agent_id="rover-1",
        rgb_features=tuple(rgb_feats),
    )

    cells_a = tuple((x, y) for y in (0, 1) for x in (0, 1))
    cells_b = tuple((x, y) for y in (0, 1) for x in (4, 5))
    cand_a = CandidateSite(
        site=CaptureSite(xy=(1, 1), footprint=(0, 0, 2, 2)),
        cell_indices=tuple(y * grid.width + x for x, y in cells_a),
        standoff_m=0.8,
        nominal_footprint_wh=(2, 2),
    )
    cand_b = CandidateSite(
        site=CaptureSite(xy=(5, 1), footprint=(4, 0, 2, 2)),
        cell_indices=tuple(y * grid.width + x for x, y in cells_b),
        standoff_m=0.8,
        nominal_footprint_wh=(2, 2),
    )
    return grid, plot, state, cand_a, cand_b


class PropagatedEstimatorTests(unittest.TestCase):
    def test_expected_influence_prefers_large_connected_patch_and_respects_gates(self):
        _, _, state, cand_a, cand_b = _make_two_patch_state()
        prop = GatedPropagator(
            min_target_entropy=0.40,
            rgb_radius=0.11,
            edge_rgb_radius=0.10,
            connected_only=True,
            min_anchors=2,
            blend_alpha=0.85,
        )
        base = EntropyEstimator(min_rgb_entropy=0.40)
        est = PropagatedValueEstimator(base, prop, influence_weight=0.5)

        direct_a = base.score_candidate(cand_a, state)
        direct_b = base.score_candidate(cand_b, state)
        self.assertAlmostEqual(direct_a.score, direct_b.score, places=9)

        reach_a = prop.expected_influence(cand_a.cell_indices, state)
        reach_b = prop.expected_influence(cand_b.cell_indices, state)
        # Small 3x3 patch minus 2x2 seed = 5 halo cells; large 8x6 patch minus 2x2 seed = 44 halo cells.
        self.assertEqual(len(reach_a), 5)
        self.assertEqual(len(reach_b), 44)
        # Disjoint across the visual barrier.
        self.assertTrue(set(reach_a).isdisjoint(set(reach_b)))

        scored_a = est.score_candidate(cand_a, state)
        scored_b = est.score_candidate(cand_b, state)
        self.assertGreater(scored_a.score, direct_a.score)
        self.assertGreater(scored_b.score, scored_a.score)

        # Blocked and already-propagated cells must be excluded from expected influence.
        blocked = frozenset(list(reach_b.keys())[:10])
        propagated = frozenset(list(reach_b.keys())[10:20])
        masked_state = AgentMapState(
            grid=state.grid,
            plot=state.plot,
            rgb=state.rgb,
            lidar=state.lidar,
            fused=state.fused,
            peer_intents=state.peer_intents,
            visited_sites=state.visited_sites,
            blocked_cells=blocked,
            propagated_cells=propagated,
            agent_id=state.agent_id,
            rgb_features=state.rgb_features,
        )
        reach_b_masked = prop.expected_influence(cand_b.cell_indices, masked_state)
        self.assertEqual(len(reach_b_masked), 24)
        self.assertTrue(set(reach_b_masked).isdisjoint(blocked | propagated))

    def test_zero_weight_or_none_propagator_matches_base_estimator_exactly(self):
        _, _, state, cand_a, cand_b = _make_two_patch_state()
        base = EntropyEstimator(min_rgb_entropy=0.40)
        prop = GatedPropagator(connected_only=True, min_anchors=2)

        est_zero = PropagatedValueEstimator(base, prop, influence_weight=0.0)
        est_none = PropagatedValueEstimator(base, NonePropagator(), influence_weight=0.5)

        for cand in (cand_a, cand_b):
            direct = base.score_candidate(cand, state)
            s_zero = est_zero.score_candidate(cand, state)
            s_none = est_none.score_candidate(cand, state)
            self.assertEqual(s_zero.score, direct.score)
            self.assertEqual(s_zero.cell_scores, direct.cell_scores)
            self.assertEqual(s_none.score, direct.score)
            self.assertEqual(s_none.cell_scores, direct.cell_scores)

    def test_wraps_online_voi_and_forwards_feedback_interface(self):
        _, _, state, cand_a, cand_b = _make_two_patch_state()
        online = OnlineVoIEstimator(share_peer_feedback=True, prior_strength=8.0)
        prop = GatedPropagator(connected_only=True, min_anchors=2, blend_alpha=0.85)
        est_gated = PropagatedValueEstimator(online, prop, influence_weight=0.5, reliability_gate=True)
        est_ungated = PropagatedValueEstimator(online, prop, influence_weight=0.5, reliability_gate=False)
        self.assertTrue(est_gated.share_peer_feedback)

        # Before any fusion observations, cold-start reliability for (exposed_soil, rock) is 0.0:
        # reliability_gate=True must NOT amplify halo, while reliability_gate=False does.
        direct_b = online.score_candidate(cand_b, state)
        cold_gated = est_gated.score_candidate(cand_b, state)
        cold_ungated = est_ungated.score_candidate(cand_b, state)
        self.assertAlmostEqual(cold_gated.score, direct_b.score, places=9)
        self.assertGreater(cold_ungated.score, direct_b.score)

        # After observing 8 resolvable fusion cells for (exposed_soil, rock), reliability = 8 / (8 + 8) = 0.5.
        rgb = Prediction("exposed_soil", (0.52, 0.46, 0.02), ("r",))
        fused = Prediction("rock", (0.02, 0.96, 0.02), ("r", "l"))
        updated = est_gated.observe_fusion("rover-1", [(rgb, fused)] * 8)
        self.assertEqual(updated, 8)
        self.assertEqual(online.update_count("rover-1"), 8)
        self.assertAlmostEqual(online.cell_reliability("rover-1", rgb), 0.5, places=9)

        # Untested pair (exposed_soil, low_vegetation) still has reliability 0.0.
        untested_rgb = Prediction("exposed_soil", (0.52, 0.02, 0.46), ("r",))
        self.assertEqual(online.cell_reliability("rover-1", untested_rgb), 0.0)

        warm_gated = est_gated.score_candidate(cand_b, state)
        warm_direct = online.score_candidate(cand_b, state)
        self.assertGreater(warm_gated.score, warm_direct.score)

    def test_beam_planner_uses_exact_probabilistic_submodular_coverage(self):
        grid, _, state, cand_a, cand_b = _make_two_patch_state()
        # Add a second candidate inside the SAME large right patch (cand_b2).
        cells_b2 = tuple((x, y) for y in (3, 4) for x in (8, 9))
        cand_b2 = CandidateSite(
            site=CaptureSite(xy=(8, 3), footprint=(8, 3, 2, 2)),
            cell_indices=tuple(y * grid.width + x for x, y in cells_b2),
            standoff_m=0.8,
            nominal_footprint_wh=(2, 2),
        )
        prop = GatedPropagator(connected_only=True, min_anchors=2, blend_alpha=0.85)
        est = PropagatedValueEstimator(EntropyEstimator(min_rgb_entropy=0.40), prop, influence_weight=0.5)
        scored = tuple(est.score_candidate(c, state) for c in (cand_a, cand_b, cand_b2))

        # Individually, cand_b and cand_b2 both outscore cand_a because both sit in the 48-cell patch.
        self.assertGreater(scored[1].score, scored[0].score)
        self.assertGreater(scored[2].score, scored[0].score)
        self.assertIsNotNone(scored[1].cell_coverage)

        # Verify exact probabilistic coverage: direct cells have alpha=1.0, halo cells have alpha = lambda * w < 1.0.
        for idx in cand_b.cell_indices:
            self.assertEqual(scored[1].cell_coverage[idx], 1.0)
        halo_idx = next(idx for idx in scored[1].cell_coverage if idx not in cand_b.cell_indices)
        alpha_1 = scored[1].cell_coverage[halo_idx]
        self.assertAlmostEqual(alpha_1, 0.5 * 0.85, places=6)

        # After step 1 visits cand_b, exact residual on halo cell is (1 - alpha_1), so step 2 visiting cand_b2
        # gets strictly discounted marginal gain < cand_b2.score (diminishing returns), while cand_a is untouched.
        residual = {idx: 1.0 - a for idx, a in scored[1].cell_coverage.items()}
        marginal_b2 = sum(residual.get(k, 1.0) * v for k, v in scored[2].cell_scores.items())
        marginal_a = sum(residual.get(k, 1.0) * v for k, v in scored[0].cell_scores.items())
        self.assertLess(marginal_b2, scored[2].score)
        self.assertAlmostEqual(marginal_a, scored[0].score, places=9)

        # Verify RecedingHorizonBeamPlanner runs cleanly with probabilistic residual.
        planner = RecedingHorizonBeamPlanner(horizon=2, beam_width=4, min_site_gain=0.1, objective="total")
        robot = SweepRobot(
            agent_id="rover-1",
            start_xy=(4, 1),
            speed_m_per_tick=1.0,
            capture_ticks=1,
            move_energy_per_m=0.5,
            capture_energy=1.0,
            energy_budget=100.0,
        )
        rover = RoverState(robot=robot, position=(4, 1), energy_reserved=0.0, deadline=50)
        picked = planner.select(tick=0, rover=rover, scored=scored, state=state)
        self.assertIsNotNone(picked)
        self.assertEqual(picked.site.xy, cand_b.site.xy)

    def test_validation_and_end_to_end_benchmark_smoke(self):
        self.assertIn("propagated", plugin_catalog()["estimators"])
        with self.assertRaises(ValueError):
            validate_estimator_params("propagated", {"base": {"type": "propagated"}})
        with self.assertRaises(ValueError):
            validate_estimator_params("propagated", {"base": {"type": "aerial_uncertainty"}})
        with self.assertRaises(ValueError):
            validate_estimator_params("propagated", {"influence_weight": -0.1})
        with self.assertRaises(ValueError):
            build_estimator("propagated", {"base": {"type": "voi_table"}}, gain_estimator=None)

        # Zero-cal smoke with prop(online_voi)
        cfg_zero_cal = parse_bench_config({
            "name": "prop-online-voi-smoke",
            "terrain": {"profile": "agri", "width": 24, "height": 18},
            "seeds": {"fit": [11, 12, 13], "cal": [], "test": [2021]},
            "classifier": {"type": "gmm", "params": {"n_components": 3}},
            "sampler": {"type": "regular_grid", "params": {}},
            "planner": {"type": "receding_horizon_beam", "params": {"horizon": 2, "beam_width": 4, "min_site_gain": 0.5}},
            "comm": {"type": "selective", "params": {"fusion_mode": "edge_fusion"}},
            "propagation": {"type": "gated", "params": {"connected_only": True, "max_spatial_radius_m": 4.0, "propagate_to_peers": True}},
            "save_replays_for_seeds": [],
            "variants": [
                {
                    "name": "prop_online",
                    "label": "Prop(OnlineVoI)",
                    "policy": "decentralized",
                    "estimator": {
                        "type": "propagated",
                        "params": {
                            "base": {"type": "online_voi", "params": {"use_offline_prior": False, "share_peer_feedback": True}},
                            "influence_weight": 0.4,
                        },
                    },
                },
            ],
        })
        with TemporaryDirectory() as tmp:
            report = run_benchmark(cfg_zero_cal, Path(tmp) / "out")
            v = report["variants"][0]
            self.assertEqual(v["estimator"], "prop(online_voi)")
            self.assertGreater(v["mean_rover_visits"], 0.0)

        # Offline VoI check: prop(voi_table) must fail when seeds.cal is empty, and pass when nonempty.
        cfg_bad = parse_bench_config({
            "name": "prop-voi-no-cal",
            "terrain": {"profile": "agri", "width": 24, "height": 18},
            "seeds": {"fit": [11, 12], "cal": [], "test": [2021]},
            "variants": [
                {
                    "name": "prop_voi",
                    "label": "Prop(VoI)",
                    "policy": "decentralized",
                    "estimator": {"type": "propagated", "params": {"base": {"type": "voi_table"}, "influence_weight": 0.4}},
                    "propagation": {"type": "gated", "params": {}},
                },
            ],
        })
        with TemporaryDirectory() as tmp:
            with self.assertRaises(ValueError):
                run_benchmark(cfg_bad, Path(tmp) / "bad")

        cfg_ok = parse_bench_config({
            "name": "prop-voi-ok",
            "terrain": {"profile": "agri", "width": 24, "height": 18},
            "seeds": {"fit": [11, 12], "cal": [101, 102], "test": [2021]},
            "save_replays_for_seeds": [],
            "variants": [
                {
                    "name": "prop_voi",
                    "label": "Prop(VoI)",
                    "policy": "decentralized",
                    "estimator": {"type": "propagated", "params": {"base": {"type": "voi_table"}, "influence_weight": 0.4}},
                    "propagation": {"type": "gated", "params": {"connected_only": True, "max_spatial_radius_m": 4.0}},
                },
            ],
        })
        with TemporaryDirectory() as tmp:
            report = run_benchmark(cfg_ok, Path(tmp) / "ok")
            self.assertEqual(report["variants"][0]["estimator"], "prop(voi_table)")


if __name__ == "__main__":
    unittest.main()

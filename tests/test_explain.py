import json
import unittest

from phdsim.decision.explain import _expected_risks, explain_mission, explain_point_decision
from phdsim.decision.risk import RiskConfig
from phdsim.experiments.bridges.bridge_risk import bridge_risk_config
from phdsim.fleet import InspectionTarget, dispatch_followup_fleet, make_standard_drone_fleet


class TestDecisionExplainability(unittest.TestCase):
    def setUp(self) -> None:
        self.cfg = RiskConfig.from_penalties(
            classes=("ok", "cosmetic", "critical"),
            default_error_cost=1.0,
            escalation_cost=1.5,
            critical_loss_threshold=10.0,
            penalties=(
                ("critical", "ok", 20.0),
                ("critical", "cosmetic", 20.0),
                ("ok", "critical", 4.0),
                ("cosmetic", "critical", 4.0),
            ),
        )

    def test_exact_risk_decomposition_and_critical_driver(self) -> None:
        # 75% ok, 10% cosmetic, 15% critical -> auto-close as "ok" has risk 0.10*1 + 0.15*20 = 3.10 > 1.50
        expl = explain_point_decision(7, (0.75, 0.10, 0.15), self.cfg, zone_label="Span-1")
        self.assertEqual(expl.action, "escalate")
        self.assertEqual(expl.best_auto_label, "ok")
        self.assertAlmostEqual(expl.best_auto_risk, 3.10, places=4)

        total_contrib = sum(f.risk_contribution for f in expl.risk_breakdown)
        self.assertAlmostEqual(total_contrib, expl.best_auto_risk, places=4)
        self.assertAlmostEqual(sum(f.share_of_total_risk for f in expl.risk_breakdown), 1.0, places=4)
        self.assertEqual(expl.risk_breakdown[0].true_class, "critical")
        self.assertTrue(expl.risk_breakdown[0].is_critical_loss)
        self.assertIn("escalated_critical_tail_risk", expl.reason_codes)

    def test_calibration_flip_is_detected(self) -> None:
        # Overconfident raw output: 94% ok, 1% cosmetic, 5% critical -> raw risk = 1.01 <= 1.50 (auto)
        # With T=2.5, critical probability rises well above 10% -> calibrated risk > 1.50 (escalate)
        expl = explain_point_decision(1, (0.94, 0.01, 0.05), self.cfg, temperature=2.5)
        self.assertEqual(expl.calibration.raw_action, "auto")
        self.assertEqual(expl.calibration.calibrated_action, "escalate")
        self.assertTrue(expl.calibration.flipped_decision)
        self.assertGreater(expl.calibration.risk_delta, 0.5)
        self.assertIn("flipped_by_calibration", expl.reason_codes)

    def test_counterfactual_thresholds_are_mathematically_exact(self) -> None:
        # Case A: Auto-closed point -> check top_threat_prob_to_escalate actually crosses threshold
        expl_auto = explain_point_decision(2, (0.96, 0.03, 0.01), self.cfg)
        self.assertEqual(expl_auto.action, "auto")
        self.assertAlmostEqual(expl_auto.counterfactuals.escalation_cost_flip, expl_auto.best_auto_risk, places=4)
        self.assertGreater(expl_auto.counterfactuals.risk_margin, 0.0)
        p_flip = expl_auto.counterfactuals.top_threat_prob_to_escalate
        self.assertIsNotNone(p_flip)
        assert p_flip is not None
        self.assertGreater(p_flip, 0.01)
        self.assertLess(p_flip, 0.20)

        # Case B: Escalated point -> at (0.72, 0.08, 0.20), Bayes-optimal auto label is "critical"
        # (risk 3.20 vs 4.08 for "ok"). To auto-close as "critical" (risk <= 1.5), P(critical) must reach 1 - 1.5/4 = 0.625!
        expl_esc = explain_point_decision(3, (0.72, 0.08, 0.20), self.cfg)
        self.assertEqual(expl_esc.action, "escalate")
        self.assertEqual(expl_esc.best_auto_label, "critical")
        self.assertLess(expl_esc.counterfactuals.risk_margin, 0.0)
        conf_needed = expl_esc.counterfactuals.confidence_to_autoclose
        self.assertIsNotNone(conf_needed)
        assert conf_needed is not None
        self.assertAlmostEqual(conf_needed, 0.625, places=3)

        # Verify mixing toward best_auto_label ("critical") to conf_needed yields risk <= threshold
        alpha = (conf_needed - 0.20) / (1.0 - 0.20)
        mixed = (0.72 * (1 - alpha), 0.08 * (1 - alpha), 0.20 * (1 - alpha) + alpha)
        self.assertLessEqual(min(_expected_risks(mixed, self.cfg)), self.cfg.effective_threshold + 1e-3)

    def test_mission_explain_integrates_stage2_and_multidrone_fleet_audit(self) -> None:
        b_cfg = bridge_risk_config(escalation_cost=1.5)
        k = len(b_cfg.classes)
        no_def = b_cfg.class_index("NoDefect")
        spall = b_cfg.class_index("Spalling_ExposedReinforcement")

        def make_vec(primary: int, p_prim: float, secondary: int | None = None, p_sec: float = 0.0) -> list[float]:
            rem = 1.0 - p_prim - p_sec
            other_cnt = k - 1 - (1 if secondary is not None else 0)
            v = [rem / other_cnt] * k
            v[primary] = p_prim
            if secondary is not None:
                v[secondary] = p_sec
            return v

        points = [
            {"id": 10, "zone_label": "Span-1A", "probs": make_vec(no_def, 0.98)},
            {
                "id": 11,
                "zone_label": "Pier-2B",
                "probs": make_vec(no_def, 0.78, spall, 0.16),
                "stage2_probs": make_vec(no_def, 0.99),  # resolved by close-up zoom pass!
            },
            {"id": 12, "zone_label": "Pier-2C", "probs": make_vec(no_def, 0.70, spall, 0.22)},
        ]

        fleet = make_standard_drone_fleet(n_scouts=2, n_inspectors=2, inspector_sensor="rgb_zoom")
        targets = [
            InspectionTarget(11, 20.0, 10.0, priority=4.0, required_capability="rgb_zoom", zone_label="Pier-2B"),
            InspectionTarget(12, 35.0, 15.0, priority=5.5, required_capability="rgb_zoom", zone_label="Pier-2C"),
        ]
        fleet_plan = dispatch_followup_fleet(fleet, targets)

        explanations, audit = explain_mission(points, b_cfg, temperature=1.0, fleet_plan=fleet_plan)
        self.assertEqual(audit.total_points, 3)
        self.assertEqual(audit.stage2_rescanned_count, 1)
        self.assertEqual(audit.stage2_resolved_count, 1)
        self.assertEqual(audit.fleet_assigned_count, 2)
        self.assertEqual(audit.escalated_count, 1)  # point 12 still escalated; point 11 resolved by stage 2!

        by_id = {e.point_id: e for e in explanations}
        self.assertIn("resolved_by_stage2_followup", by_id[11].reason_codes)
        self.assertEqual(by_id[11].fleet_dispatch["status"], "assigned")
        self.assertIn("uav-detail-", by_id[11].fleet_dispatch["drone_id"])

        # Entire payload must serialize cleanly to JSON for external visualizers
        serialized = json.dumps({
            "fleet_plan": fleet_plan.to_dict(),
            "audit": audit.to_dict(),
            "explanations": [e.to_dict() for e in explanations],
        })
        self.assertGreater(len(serialized), 500)


if __name__ == "__main__":
    unittest.main()

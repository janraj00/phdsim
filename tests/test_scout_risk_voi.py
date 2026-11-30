"""Unit and integration tests for asymmetric risk, selective escalation, and risk-aware VoI."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from phdsim.belief.semantic_terrain import Prediction
from phdsim.decision.acquisition.semantic_risk_voi import (
    CrossModalRiskVoIEstimator,
    SelectiveRoverExpectedRiskPlanner,
    SelectiveRoverRiskVoIPlanner,
)
from phdsim.decision.risk import (
    RiskConfig,
    TemperatureCalibrator,
    bayes_decision,
    fit_temperature,
    is_critical_miss,
    realized_decision_loss,
    scale_probabilities,
)
from phdsim.evaluation.semantic_terrain import risk_decision_metrics
from phdsim.experiments.scout.bench_config import parse_bench_config
from phdsim.experiments.scout.bench_runner import format_comparison_table, run_benchmark
from phdsim.planning.coverage_sweep import Plot, SweepRobot


CLASSES = ("exposed_soil", "rock", "low_vegetation")


def _hazard_risk() -> RiskConfig:
    return RiskConfig.from_penalties(
        CLASSES,
        default_error_cost=1.0,
        escalation_cost=0.8,
        critical_loss_threshold=5.0,
        penalties=(("rock", "*", 10.0), ("*", "rock", 3.0)),
    )


class AsymmetricRiskTests(unittest.TestCase):
    def test_risk_config_builds_asymmetric_matrix_and_validates(self):
        risk = _hazard_risk()
        self.assertEqual(risk.loss("rock", "rock"), 0.0)
        self.assertEqual(risk.loss("rock", "exposed_soil"), 10.0)
        self.assertEqual(risk.loss("rock", "low_vegetation"), 10.0)
        self.assertEqual(risk.loss("exposed_soil", "rock"), 3.0)
        self.assertEqual(risk.loss("low_vegetation", "rock"), 3.0)
        self.assertEqual(risk.loss("exposed_soil", "low_vegetation"), 1.0)

        with self.assertRaises(ValueError):
            RiskConfig.from_penalties(CLASSES, penalties=(("unknown", "*", 5.0),))
        with self.assertRaises(ValueError):
            RiskConfig.from_penalties(CLASSES, penalties=(("rock", "rock", 1.0),))
        with self.assertRaises(ValueError):
            RiskConfig.from_penalties(CLASSES, escalation_cost=0.0)

    def test_bayes_decision_applies_asymmetric_loss_and_chow_escalation(self):
        risk = _hazard_risk()

        # Benign soil vs vegetation ambiguity: R(soil)=0.45, R(veg)=0.55, R(rock)=3.0 -> auto-close soil (<= 0.8).
        benign = bayes_decision(Prediction("exposed_soil", (0.55, 0.0, 0.45), ("rgb",)), risk)
        self.assertEqual(benign.action, "auto")
        self.assertEqual(benign.label, "exposed_soil")
        self.assertAlmostEqual(benign.best_auto_risk, 0.45)

        # Uncertain rock hazard (p_rock=0.25, p_soil=0.75):
        # R(soil)=2.5, R(rock)=2.25 -> min R = 2.25 > 0.8 -> ESCALATE to manual verification!
        escalated = bayes_decision(Prediction("exposed_soil", (0.75, 0.25, 0.0), ("rgb",)), risk)
        self.assertEqual(escalated.action, "escalate")
        self.assertIsNone(escalated.label)
        self.assertEqual(escalated.best_auto_label, "rock")
        self.assertAlmostEqual(escalated.best_auto_risk, 2.25)
        self.assertAlmostEqual(realized_decision_loss(escalated, "rock", risk), 0.8)

        # Confident rock (p_rock=0.80, p_soil=0.20): R(rock) = 0.20 * 3.0 = 0.60 <= 0.8 -> auto-close rock.
        confident_rock = bayes_decision(Prediction("rock", (0.20, 0.80, 0.0), ("rgb",)), risk)
        self.assertEqual(confident_rock.action, "auto")
        self.assertEqual(confident_rock.label, "rock")
        self.assertAlmostEqual(confident_rock.best_auto_risk, 0.60)

        # Missing prediction always escalates.
        missing = bayes_decision(None, risk)
        self.assertEqual(missing.action, "escalate")
        self.assertFalse(is_critical_miss(missing, "rock", risk))

        # Auto-closed benign prediction when truth is rock counts as a critical miss.
        self.assertTrue(is_critical_miss(benign, "rock", risk))
        self.assertEqual(realized_decision_loss(benign, "rock", risk), 10.0)

    def test_risk_decision_metrics_reports_escalation_false_complete_and_critical_misses(self):
        risk = RiskConfig.from_penalties(
            CLASSES,
            default_error_cost=1.0,
            escalation_cost=0.6,
            critical_loss_threshold=5.0,
            penalties=(("rock", "*", 10.0),),
        )
        reference = ("exposed_soil", "rock", "rock", "low_vegetation")
        estimates = (
            Prediction("exposed_soil", (0.95, 0.01, 0.04), ("rgb",)),  # auto soil -> correct (loss 0)
            Prediction("exposed_soil", (0.95, 0.01, 0.04), ("rgb",)),  # auto soil -> CRITICAL MISS (loss 10)
            Prediction("exposed_soil", (0.75, 0.25, 0.00), ("rgb",)),  # R(rock)=0.75 > 0.6 -> escalate (loss 0.6)
            None,                                                      # missing -> escalate (loss 0.6)
        )
        metrics = risk_decision_metrics(risk, reference, estimates)
        self.assertEqual(metrics["cells"], 4)
        self.assertEqual(metrics["auto_closed"], 2)
        self.assertEqual(metrics["escalated"], 2)
        self.assertAlmostEqual(metrics["escalation_rate"], 0.5)
        self.assertAlmostEqual(metrics["false_complete_rate"], 0.5)
        self.assertEqual(metrics["critical_misses"], 1)
        self.assertAlmostEqual(metrics["total_decision_loss"], 11.2)
        self.assertAlmostEqual(metrics["mean_decision_loss"], 2.8)


class RiskVoIAcquisitionTests(unittest.TestCase):
    def test_risk_voi_estimator_and_planner_prioritize_high_risk_resolvable_sites(self):
        risk = RiskConfig.from_penalties(
            CLASSES,
            default_error_cost=1.0,
            escalation_cost=0.6,
            critical_loss_threshold=5.0,
            penalties=(("rock", "*", 10.0),),
        )
        # High-risk resolvable ambiguity (soil vs rock, escalated by RGB -> saved escalation + prevented miss: +2.5)
        # Low-risk or unresolvable ambiguity (soil vs veg, delta_risk = 0.0)
        examples = [
            *((Prediction("exposed_soil", (0.75, 0.25, 0.0), ("rgb",)), 2.5) for _ in range(25)),
            *((Prediction("exposed_soil", (0.55, 0.0, 0.45), ("rgb",)), 0.0) for _ in range(25)),
        ]
        estimator = CrossModalRiskVoIEstimator.fit(risk, examples, bins=8, prior_strength=2.0)

        g_hazard = estimator.expected_gain(Prediction("exposed_soil", (0.75, 0.25, 0.0), ("rgb",)))
        g_benign = estimator.expected_gain(Prediction("exposed_soil", (0.55, 0.0, 0.45), ("rgb",)))
        self.assertGreater(g_hazard, 2.0)
        self.assertLess(abs(g_benign), 0.2)

        plot = Plot(10, 5, 0.5)
        rover = SweepRobot("rover-1", (0, 0), 0.7, 2, 0.4, 1, 65)
        planner = SelectiveRoverRiskVoIPlanner(
            plot,
            (rover,),
            deadline=40,
            gain_estimator=estimator,
            min_site_gain=1.0,
            rover_energy_cost=0.5,
        )

        rgb = []
        for y in range(plot.height):
            for x in range(plot.width):
                if x < 5:
                    rgb.append(Prediction("exposed_soil", (0.55, 0.0, 0.45), ("rgb-1",)))
                else:
                    rgb.append(Prediction("exposed_soil", (0.75, 0.25, 0.0), ("rgb-2",)))
        lidar = (None,) * (plot.width * plot.height)

        assignments = planner.dispatch(0, tuple(rgb), lidar, ())
        self.assertEqual(len(assignments), 1)
        self.assertGreaterEqual(assignments[0].capture.site.xy[0], 5)

        # After visiting the hazard site, the benign site has ~0 gain -> rover stops.
        self.assertEqual(planner.dispatch(20, tuple(rgb), lidar, ()), [])

    def test_expected_risk_baseline_targets_escalated_site(self):
        risk = RiskConfig.from_penalties(
            CLASSES,
            default_error_cost=1.0,
            escalation_cost=0.6,
            critical_loss_threshold=5.0,
            penalties=(("rock", "*", 10.0),),
        )
        plot = Plot(10, 5, 0.5)
        rover = SweepRobot("rover-1", (0, 0), 0.7, 2, 0.4, 1, 65)
        planner = SelectiveRoverExpectedRiskPlanner(
            plot, (rover,), deadline=40, risk=risk, only_escalated=True, min_site_risk=1.0,
        )

        # Left site is auto-closed (R=0.05 <= 0.6); right site is escalated (R=0.75 > 0.6).
        rgb = [
            Prediction("exposed_soil", (0.95, 0.0, 0.05), ("rgb-1",))
            if x < 5
            else Prediction("exposed_soil", (0.75, 0.25, 0.0), ("rgb-2",))
            for _ in range(plot.height)
            for x in range(plot.width)
        ]
        lidar = (None,) * (plot.width * plot.height)
        assignments = planner.dispatch(0, tuple(rgb), lidar, ())
        self.assertEqual(len(assignments), 1)
        self.assertGreaterEqual(assignments[0].capture.site.xy[0], 5)

    def test_risk_policies_validate_required_config_and_run_end_to_end(self):
        # Missing risk block must fail clearly.
        cfg_no_risk = parse_bench_config({
            "name": "missing-risk",
            "seeds": {"fit": [11, 12], "cal": [101], "test": [2021]},
            "variants": [{"name": "rvoi", "label": "Risk VoI", "policy": "selective_rovers_risk_voi"}],
        })
        with TemporaryDirectory() as tmp:
            with self.assertRaises(ValueError):
                run_benchmark(cfg_no_risk, Path(tmp) / "out")

        # Full end-to-end risk benchmark exports risk columns in JSON, CSV, and formatted table.
        cfg = parse_bench_config({
            "name": "risk-e2e",
            "seeds": {"fit": [11, 12, 13], "cal": [101, 102, 103], "test": [2021]},
            "classifier": {"type": "gmm", "params": {"n_components": 3}},
            "risk": {
                "default_error_cost": 1.0,
                "escalation_cost": 2.0,
                "critical_loss_threshold": 5.0,
                "penalties": [{"true": "rock", "predicted": "*", "cost": 10.0}],
            },
            "variants": [
                {"name": "rgb", "label": "RGB", "policy": "rgb_only"},
                {"name": "exp_risk", "label": "ExpRisk", "policy": "selective_rovers_expected_risk", "policy_params": {"only_escalated": True}},
                {"name": "risk_voi", "label": "RiskVoI", "policy": "selective_rovers_risk_voi", "policy_params": {"min_site_gain": 1.0}},
            ],
        })
        with TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "risk-run"
            comparison = run_benchmark(cfg, out_dir)
            self.assertIn("risk", comparison)
            for v in comparison["variants"]:
                self.assertIn("mean_decision_loss", v)
                self.assertIn("mean_escalation_rate", v)
                self.assertIn("mean_false_complete_rate", v)
                self.assertIn("mean_critical_misses", v)
            table = format_comparison_table(comparison)
            self.assertIn("Esc %", table)
            self.assertIn("Crit", table)
            with (out_dir / "summary.csv").open(encoding="utf-8") as fp:
                rows = list(csv.DictReader(fp))
            self.assertEqual(len(rows), 3)
            self.assertIn("mean_escalation_rate", rows[0])
            comp_disk = json.loads((out_dir / "comparison.json").read_text(encoding="utf-8"))
            self.assertEqual(len(comp_disk["variants"]), 3)

    def test_temperature_calibrator_dampens_overconfidence_and_uses_cell_regime(self):
        # Overconfident predictions: model claims 0.99 for class 0, but true class is 0 only 70% of the time.
        overconf = [(0, (0.99, 0.005, 0.005))] * 70 + [(1, (0.99, 0.005, 0.005))] * 30
        fitted_t = fit_temperature(overconf)
        self.assertGreater(fitted_t, 1.5)
        softened = scale_probabilities((0.99, 0.005, 0.005), fitted_t)
        self.assertLess(softened[0], 0.95)
        self.assertAlmostEqual(sum(softened), 1.0, places=9)

        # In calibrate_map("fused"), RGB-only cells must receive rgb_temp while fused cells receive fused_temp.
        cal = TemperatureCalibrator(rgb_temp=1.0, lidar_temp=1.0, fused_temp=2.0)
        p_rgb_only = Prediction("exposed_soil", (0.90, 0.10, 0.00), ("rgb-1",))
        p_fused = Prediction("exposed_soil", (0.90, 0.10, 0.00), ("rgb-1", "lidar-1"))
        calibrated = cal.calibrate_map(
            {
                "rgb": (p_rgb_only, p_rgb_only),
                "lidar": (None, Prediction("exposed_soil", (0.8, 0.2, 0.0), ("lidar-1",))),
                "fused": (p_rgb_only, p_fused),
            },
            "fused",
        )
        self.assertEqual(calibrated[0].probabilities, p_rgb_only.probabilities)
        self.assertLess(calibrated[1].probabilities[0], p_fused.probabilities[0])

        # Benchmark with calibrate_temperature=True records risk_calibration and requires nonempty seeds.cal.
        cfg_cal = parse_bench_config({
            "name": "risk-cal-e2e",
            "seeds": {"fit": [11, 12, 13], "cal": [101, 102, 103], "test": [2021]},
            "classifier": {"type": "gmm", "params": {"n_components": 3}},
            "risk": {
                "default_error_cost": 1.0,
                "escalation_cost": 0.8,
                "critical_loss_threshold": 5.0,
                "calibrate_temperature": True,
                "penalties": [
                    {"true": "rock", "predicted": "*", "cost": 10.0},
                    {"true": "*", "predicted": "rock", "cost": 3.0},
                ],
            },
            "variants": [
                {"name": "rgb", "label": "RGB", "policy": "rgb_only"},
                {"name": "risk_voi", "label": "RiskVoI", "policy": "selective_rovers_risk_voi", "policy_params": {"min_site_gain": 0.5}},
            ],
        })
        with TemporaryDirectory() as tmp:
            comparison = run_benchmark(cfg_cal, Path(tmp) / "cal-run")
            self.assertIn("risk_calibration", comparison)


if __name__ == "__main__":
    unittest.main()

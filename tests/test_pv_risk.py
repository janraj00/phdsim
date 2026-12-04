import unittest

from phdsim.belief.semantic_terrain import Prediction
from phdsim.decision.risk import bayes_decision, is_critical_miss
from phdsim.experiments.pv.pv_risk import (
    ELECTRICAL_CLASSES,
    PV_CLASSES,
    TIER_ELECTRICAL_CRIT,
    TIER_ELECTRICAL_MOD,
    TIER_ENVIRONMENTAL,
    pv_risk_config,
)


class TestPVRiskConfig(unittest.TestCase):
    def test_pv_risk_matrix_asymmetry_and_critical_misses(self) -> None:
        risk = pv_risk_config(escalation_cost=1.5)
        self.assertEqual(len(risk.classes), 12)
        self.assertEqual(risk.classes, PV_CLASSES)

        # Diagonal is zero
        for c in PV_CLASSES:
            self.assertEqual(risk.loss(c, c), 0.0)

        # Missed electrical faults trigger critical miss threshold (>= 10.0)
        for c in TIER_ELECTRICAL_CRIT:
            self.assertEqual(risk.loss(c, "No-Anomaly"), 15.0)
            self.assertEqual(risk.loss(c, "Shadowing"), 15.0)
        for c in TIER_ELECTRICAL_MOD:
            self.assertEqual(risk.loss(c, "No-Anomaly"), 10.0)

        # False electrical alarm is costly (4.0) but below critical miss
        self.assertEqual(risk.loss("No-Anomaly", "Offline-Module"), 4.0)
        self.assertEqual(risk.loss("Shadowing", "Cell"), 4.0)

        # Environmental ambiguity is low stakes (1.0)
        self.assertEqual(risk.loss("Shadowing", "Vegetation"), 1.0)

    def test_selective_escalation_prioritizes_electrical_uncertainty_over_env_uncertainty(self) -> None:
        risk = pv_risk_config(escalation_cost=1.5)
        idx = {c: i for i, c in enumerate(PV_CLASSES)}

        # Case 1: 50/50 Vegetation vs Shadowing -> same environmental tier, expected risk = 0.5 <= 1.5 -> AUTO-CLOSE!
        p_env = [0.0] * 12
        p_env[idx["Vegetation"]] = 0.5
        p_env[idx["Shadowing"]] = 0.5
        dec_env = bayes_decision(Prediction(label="Vegetation", probabilities=tuple(p_env), observation_ids=("ir0",)), risk)
        self.assertEqual(dec_env.action, "auto")
        self.assertIn(dec_env.label, TIER_ENVIRONMENTAL)
        self.assertAlmostEqual(dec_env.best_auto_risk, 0.5)

        # Case 2: 80% No-Anomaly vs 20% Offline-Module -> high-confidence argmax (0.80!),
        # YET expected loss of auto-closing No-Anomaly is 0.20 * 15 = 3.0 > 1.5 -> ESCALATE!
        p_risky = [0.0] * 12
        p_risky[idx["No-Anomaly"]] = 0.80
        p_risky[idx["Offline-Module"]] = 0.20
        dec_risky = bayes_decision(Prediction(label="No-Anomaly", probabilities=tuple(p_risky), observation_ids=("ir1",)), risk)
        self.assertEqual(dec_risky.action, "escalate")
        self.assertFalse(is_critical_miss(dec_risky, "Offline-Module", risk))


if __name__ == "__main__":
    unittest.main()

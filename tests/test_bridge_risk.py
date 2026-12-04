import unittest

from phdsim.belief.semantic_terrain import Prediction
from phdsim.decision.risk import bayes_decision, is_critical_miss
from phdsim.experiments.bridges.bridge_risk import (
    BRIDGE_CLASSES,
    TIER_COSMETIC,
    TIER_CRITICAL,
    TIER_MODERATE,
    bridge_risk_config,
)


class TestBridgeRiskConfig(unittest.TestCase):
    def test_bridge_risk_asymmetry(self) -> None:
        risk = bridge_risk_config(escalation_cost=1.5)
        self.assertEqual(len(risk.classes), 9)
        for c in BRIDGE_CLASSES:
            self.assertEqual(risk.loss(c, c), 0.0)
        for c in TIER_CRITICAL:
            self.assertEqual(risk.loss(c, "NoDefect"), 20.0)
            self.assertEqual(risk.loss(c, "Efflorescence"), 20.0)
        for c in TIER_MODERATE:
            self.assertEqual(risk.loss(c, "NoDefect"), 10.0)
        self.assertEqual(risk.loss("Efflorescence", "Scaling"), 1.0)
        self.assertEqual(risk.loss("NoDefect", "Spalling"), 4.0)

    def test_escalates_exposed_rebar_risk_but_autocloses_cosmetic_ambiguity(self) -> None:
        risk = bridge_risk_config(escalation_cost=1.5)
        idx = {c: i for i, c in enumerate(BRIDGE_CLASSES)}

        # 50/50 cosmetic Efflorescence vs Scaling -> expected loss 0.5 <= 1.5 -> AUTO
        p_cos = [0.0] * 9
        p_cos[idx["Efflorescence"]] = 0.5
        p_cos[idx["Scaling"]] = 0.5
        dec_cos = bayes_decision(Prediction("Efflorescence", tuple(p_cos), ("b0",)), risk)
        self.assertEqual(dec_cos.action, "auto")
        self.assertIn(dec_cos.label, TIER_COSMETIC)

        # 85% NoDefect vs 15% Spalling_ExposedReinforcement -> expected loss 3.0 > 1.5 -> ESCALATE
        p_rebar = [0.0] * 9
        p_rebar[idx["NoDefect"]] = 0.85
        p_rebar[idx["Spalling_ExposedReinforcement"]] = 0.15
        dec_rebar = bayes_decision(Prediction("NoDefect", tuple(p_rebar), ("b1",)), risk)
        self.assertEqual(dec_rebar.action, "escalate")
        self.assertFalse(is_critical_miss(dec_rebar, "Spalling_ExposedReinforcement", risk))


if __name__ == "__main__":
    unittest.main()

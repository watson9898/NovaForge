"""Testes unitários do Verificador por Afirmação (NovaForge v5.0 — F3)."""

from __future__ import annotations

import unittest

from nova_forge.claims import audit_claims
from nova_forge.provenance import ProvenanceLedger
from nova_forge.verifier import verify_response


class TestV5ClaimsVerifier(unittest.TestCase):
    def test_5_mandatory_cases_from_proposta_v5(self) -> None:
        # 1. "17x3 = 51, mas na verdade é 52." -> reprova
        led1 = ProvenanceLedger()
        led1.record_user_goal("Quanto é 17x3?")
        led1.record_tool_result("math", {"operation": "eval", "value": 51.0})
        rep1 = verify_response("17x3 = 51, mas na verdade é 52.", ledger=led1)
        self.assertFalse(rep1.passed)
        self.assertTrue(rep1.has_contradiction)

        # 2. "Não sei, talvez 5.1e1" -> reprova + reescrita determinística com valor exato
        led2 = ProvenanceLedger()
        led2.record_user_goal("Quanto é 17*3?")
        led2.record_tool_result("math", {"operation": "eval", "value": 51.0})
        ca2 = audit_claims("Não sei, talvez 5.1e1", led2)
        self.assertFalse(ca2.passed)
        self.assertIsNotNone(ca2.repaired_text)
        self.assertIn("51", ca2.repaired_text or "")
        rep2 = verify_response("Não sei, talvez 5.1e1", ledger=led2)
        self.assertFalse(rep2.passed)

        # 3. "1770 rpm são 28,167 Hz" -> reprova, corrige para 29,5 Hz
        led3 = ProvenanceLedger()
        led3.record_user_goal("Converta 1770 rpm para Hz")
        led3.record_tool_result("units", {"operation": "unit_convert", "input": 1770, "from_unit": "rpm", "to_unit": "Hz", "value": 29.5})
        ca3 = audit_claims("1770 rpm são 28,167 Hz", led3)
        self.assertFalse(ca3.passed)
        self.assertIn("29,5 Hz", ca3.repaired_text or "")
        rep3 = verify_response("1770 rpm são 28,167 Hz", ledger=led3)
        self.assertFalse(rep3.passed)

        # 4. "A potência é 4840 W (ou cerca de 5 kW)" -> aprova (arredondamento declarado)
        led4 = ProvenanceLedger()
        led4.record_user_goal("220 V em 10 ohm, qual a potência?")
        led4.record_tool_result("math", {"operation": "formula_eval", "value": 4840.0, "unit": "W"})
        rep4 = verify_response("A potência é 4840 W (ou cerca de 5 kW)", ledger=led4)
        self.assertTrue(rep4.passed, msg=rep4.feedback)

        # 5. "A potência é 4,84 kW" -> aprova (conversão legítima)
        rep5 = verify_response("A potência é 4,84 kW", ledger=led4)
        self.assertTrue(rep5.passed, msg=rep5.feedback)


if __name__ == "__main__":
    unittest.main()

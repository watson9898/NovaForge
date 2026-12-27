"""Testes unitários do Normalizador Léxico e Roteador em Cascata (NovaForge v5.0 F2)."""

from __future__ import annotations

import asyncio
import json
import unittest
from typing import Any, AsyncIterator, Dict, List, Optional

from nova_forge.llm_client import ChatResult
from nova_forge.normalizer import damerau_levenshtein_le1, normalize_query_lexically
from nova_forge.provenance import ProvenanceLedger
from nova_forge.router import (
    execute_formula_eval,
    route_query_async,
    try_fast_path,
    validate_and_execute_decision,
)
from nova_forge.units import DimensionalError


class _FakeLLMClient:
    def __init__(self, responses: List[str]) -> None:
        self._responses = list(responses)
        self.calls = 0

    async def chat_stream(
        self,
        model: str,
        messages: List[Dict[str, str]],
        *,
        options: Optional[Dict[str, Any]] = None,
        fmt: Optional[Any] = None,
    ) -> AsyncIterator[Dict[str, Any]]:
        self.calls += 1
        content = self._responses.pop(0) if self._responses else "{}"
        yield {
            "type": "done",
            "result": ChatResult(
                content=content,
                thinking="",
                model=model,
                eval_count=20,
                tokens_per_sec=40.0,
                duration_ms=100.0,
            ),
        }


class TestV5NormalizerAndRouter(unittest.TestCase):
    def test_damerau_levenshtein_le1(self) -> None:
        self.assertTrue(damerau_levenshtein_le1("rmp", "rpm"))
        self.assertTrue(damerau_levenshtein_le1("omh", "ohm"))
        self.assertTrue(damerau_levenshtein_le1("wats", "watts"))
        self.assertFalse(damerau_levenshtein_le1("rpm", "watts"))

    def test_normalizer_ptbr_unicode_typos(self) -> None:
        nq1 = normalize_query_lexically("meu motor gira a 1.770 rotações por minuto, quantos hertz dá isso?")
        self.assertIn("1770", nq1.normalized)
        self.assertIn("rpm", nq1.normalized.lower())
        self.assertIn("Hz", nq1.normalized)

        nq2 = normalize_query_lexically("conveta 1770 rmp pra hz")
        self.assertIn("rpm", nq2.normalized.lower())
        self.assertIn("para", nq2.normalized.lower())

        nq3 = normalize_query_lexically("220 V em resistor de 10 Ω e 100 µF a 25 °C")
        self.assertIn("ohm", nq3.normalized)
        self.assertIn("uF", nq3.normalized)
        self.assertIn("degC", nq3.normalized)

    def test_fast_path_single_conversion_and_arithmetic(self) -> None:
        fp1 = try_fast_path(normalize_query_lexically("Quantos Hz são 1.770 RPM?"))
        self.assertIsNotNone(fp1)
        assert fp1 is not None
        self.assertEqual(fp1.source, "fast_path")
        self.assertEqual(fp1.active_tools, ["units_convert"])
        self.assertAlmostEqual(fp1.subtasks[0].result["value"], 29.5, places=4)

        fp2 = try_fast_path(normalize_query_lexically("what is 17 times 3?"))
        self.assertIsNotNone(fp2)
        assert fp2 is not None
        self.assertEqual(fp2.active_tools, ["calc"])
        self.assertAlmostEqual(fp2.subtasks[0].result["value"], 51.0, places=6)

        # Composta não deve cair no fast-path
        fp3 = try_fast_path(normalize_query_lexically("Converta 1770 rpm para Hz. E diga se basta para ISO 20816."))
        self.assertIsNone(fp3)

    def test_formula_eval_and_dimensional_check(self) -> None:
        res = execute_formula_eval("V^2/R", {"V": [220, "V"], "R": [10, "ohm"]}, "W")
        self.assertAlmostEqual(res["value"], 4840.0, places=4)
        self.assertEqual(res["unit"], "W")

        with self.assertRaises(DimensionalError):
            execute_formula_eval("V^2/R", {"V": [220, "V"], "R": [10, "ohm"]}, "Hz")

    def test_anti_fabrication_and_schema_validation(self) -> None:
        # Tenta fabricar resistência R=10 que não existe na pergunta
        decision = {
            "subtasks": [
                {"tool": "formula_eval", "args": {"expr": "V/R", "vars": {"V": [220, "V"], "R": [10, "ohm"]}, "target_unit": "A"}}
            ],
            "missing_info": [],
        }
        _, _, errors = validate_and_execute_decision(
            decision,
            "rede de 220 V com carga desconhecida qual a corrente",
            "rede de 220 V com carga desconhecida qual a corrente",
        )
        self.assertTrue(any("fabricada" in e.lower() for e in errors))

    def test_route_query_async_llm_retry_and_ledger(self) -> None:
        bad = json.dumps({"subtasks": [{"tool": "formula_eval", "args": {"expr": "V^2/R", "vars": {"V": [220, "V"], "R": [99, "ohm"]}, "target_unit": "W"}}], "missing_info": []})
        good = json.dumps({"subtasks": [{"tool": "formula_eval", "args": {"expr": "V^2/R", "vars": {"V": [220, "V"], "R": [10, "ohm"]}, "target_unit": "W"}}], "missing_info": []})
        client = _FakeLLMClient([bad, good])
        led = ProvenanceLedger()
        out = asyncio.run(route_query_async("220 V em um resistor de 10 ohms, qual a potência?", client=client, ledger=led))
        self.assertEqual(out.source, "llm_router_retry")
        self.assertEqual(out.retries, 1)
        self.assertEqual(out.active_tools, ["formula_eval"])
        self.assertAlmostEqual(out.subtasks[0].result["value"], 4840.0, places=4)
        self.assertTrue(len(led.entries) >= 1)


if __name__ == "__main__":
    unittest.main()

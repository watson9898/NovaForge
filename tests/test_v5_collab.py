"""Testes unitários do coordenador colaborativo multi-IA (handoff automático)."""

from __future__ import annotations

import unittest

from nova_forge.collab import choose_best_startup_model, select_specialist_model


class TestV5CollabHandoff(unittest.TestCase):
    def test_startup_and_specialist_handoff_chain(self) -> None:
        pool = ["qwen2.5:3b", "qwen3.5:4b", "phi4-mini", "qwen2.5-coder:3b", "gemma3:4b"]
        start = choose_best_startup_model(pool)
        self.assertEqual(start, "qwen2.5:3b")

        # Pedido de código -> Qwen 2.5 3B recomenda Qwen 2.5 Coder 3B (ambos >50 tok/s na GTX 1650)
        d_code = select_specialist_model("Escreva uma função Python para ler CSV", start, pool)
        self.assertIsNotNone(d_code)
        assert d_code is not None
        self.assertTrue(d_code.switched)
        self.assertEqual(d_code.to_model, "qwen2.5-coder:3b")

        # Pedido de lógica/engenharia a partir do Coder -> volta para Qwen 2.5 3B (100% GPU)
        d_logic = select_specialist_model("Calcule a potência de 220 V em 10 ohm", d_code.to_model, pool)
        assert d_logic is not None
        self.assertTrue(d_logic.switched)
        self.assertEqual(d_logic.to_model, "qwen2.5:3b")

        # Falso positivo de engenharia ("erro percentual" / "motor classe I") NÃO deve ir para Coder!
        d_no_fp = select_specialist_model("Qual o erro percentual da potência de um motor classe I na ISO 20816?", "qwen2.5:3b", pool)
        assert d_no_fp is not None
        self.assertNotEqual(d_no_fp.to_model, "qwen2.5-coder:3b")
        # Histerese de VRAM: qwen2.5:3b já quente não faz swap desnecessário para cálculo puro
        self.assertFalse(d_no_fp.switched)

        # Volta para pergunta geral a partir do Coder -> recomenda Qwen 2.5 3B
        d_gen = select_specialist_model("Como podemos organizar nossa rotina de manutenção?", "qwen2.5-coder:3b", pool)
        assert d_gen is not None
        self.assertTrue(d_gen.switched)
        self.assertEqual(d_gen.to_model, "qwen2.5:3b")


if __name__ == "__main__":
    unittest.main()

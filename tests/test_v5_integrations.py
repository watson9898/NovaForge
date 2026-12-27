"""Testes unitários das integrações offline + híbrida (memória grafo, filesystem/AST, OpenRouter)."""

from __future__ import annotations

import asyncio
from pathlib import Path
import tempfile
import unittest

from nova_forge.fs_code_tools import list_workspace_files, read_workspace_file, search_python_symbols
from nova_forge.memory_graph import LocalMemoryGraph
from nova_forge.openrouter_bridge import ask_openrouter_async


class TestV5OfflineIntegrations(unittest.TestCase):
    def test_memory_graph_remember_relate_search(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            mg = LocalMemoryGraph(Path(td) / "mem.db")
            mg.remember("Motor_Bomba_01", "Vibração baseline 1,4 mm/s RMS", "equipamento")
            mg.relate("Motor_Bomba_01", "segue_norma", "ISO 20816-3")
            hits = mg.search("Vibração")
            self.assertEqual(len(hits), 1)
            self.assertEqual(hits[0]["entity_name"], "Motor_Bomba_01")

    def test_filesystem_and_ast_symbol_search(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "sample.py").write_text("class MotorCalc:\n    pass\n\ndef calc_power(v, r):\n    return v*v/r\n", encoding="utf-8")
            files = list_workspace_files(root)
            self.assertIn("sample.py", files)
            content = read_workspace_file(root, "sample.py")
            self.assertIn("calc_power", content["content"])
            # Path traversal bloqueado
            with self.assertRaises(ValueError):
                read_workspace_file(root, "../outside.txt")
            syms = search_python_symbols(root, "power")
            self.assertEqual(len(syms), 1)
            self.assertEqual(syms[0]["name"], "calc_power")

    def test_openrouter_requires_key(self) -> None:
        with self.assertRaises(RuntimeError):
            asyncio.run(ask_openrouter_async("teste", api_key=""))


if __name__ == "__main__":
    unittest.main()

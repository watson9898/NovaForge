"""Suíte de testes da integração Lean 4 do NovaForge (política fail-closed, kernel real, IA <-> Lean, CLI e MCP)."""

from __future__ import annotations

import asyncio
import io
import json
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from nova_forge.blackboard import BlackboardDB
from nova_forge.cli import main as cli_main
from nova_forge.config import PROFILES, ForgeConfig
from nova_forge.doctor import run_doctor
from nova_forge.domain_router import classify_domain, is_lean
from nova_forge.knowledge import KnowledgeBase
from nova_forge.lean_verifier import (
    audit_lean_policy,
    detect_lean_toolchain,
    extract_theorem_names,
    find_lean_binary,
    parse_lean_diagnostics,
    strip_lean_comments,
    synthesize_engineering_proof,
    verify_lean_code,
    verify_lean_file,
)
from nova_forge.llm_client import ChatResult
from nova_forge.mcp_server import NovaForgeMCPServer
from nova_forge.tool_agent import execute_tool, parse_tool_action, run_tool_loop
from nova_forge.verifier import verify_response

HAS_LEAN = find_lean_binary() is not None


class _FakeLeanRepairClient:
    """Simula LLM que erra na 1ª tentativa (usa sorry / prova quebrada) e corrige após o erro do Lean."""

    def __init__(self, turns: list[str]) -> None:
        self._turns = list(turns)
        self.calls: list[list[dict]] = []

    async def chat_stream(self, model, messages, options=None, fmt=None):
        self.calls.append(list(messages))
        text = self._turns.pop(0) if self._turns else '{"action":"final","answer":"ok"}'
        yield {
            "type": "done",
            "result": ChatResult(
                content=text,
                thinking="",
                model=model,
                eval_count=64,
                tokens_per_sec=50.0,
                duration_ms=25.0,
                done_reason="stop",
                truncated=False,
            ),
        }


class TestLeanStaticPolicyAndParser(unittest.TestCase):
    def test_strip_comments_nested_and_strings(self) -> None:
        code = (
            "-- sorry no comentário de linha\n"
            "/- bloco /- aninhado com axiom e sorry -/ ainda comentário -/\n"
            'def msg := "não quebra -- nem /-" \n'
            "theorem ok : 1 + 1 = 2 := by rfl\n"
        )
        cleaned = strip_lean_comments(code)
        self.assertNotIn("sorry", cleaned)
        self.assertNotIn("axiom", cleaned)
        self.assertIn("theorem ok", cleaned)
        self.assertEqual(audit_lean_policy(code), [])
        self.assertEqual(extract_theorem_names(code), ["ok"])

    def test_policy_blocks_sorry_admit_axiom_unsafe_and_io(self) -> None:
        self.assertTrue(audit_lean_policy("theorem t : True := by sorry"))
        self.assertTrue(audit_lean_policy("theorem t : True := by admit"))
        self.assertTrue(audit_lean_policy("axiom boom : False\ntheorem t : False := boom"))
        self.assertEqual(audit_lean_policy("axiom ok_ax : True", allow_axioms=True), [])
        self.assertTrue(audit_lean_policy("unsafe def x : Nat := 1"))
        self.assertTrue(audit_lean_policy("theorem t : 1 = 1 := by native_decide", strict_kernel=True))
        self.assertEqual(audit_lean_policy("theorem t : 1 = 1 := by native_decide", strict_kernel=False), [])
        self.assertTrue(audit_lean_policy("#eval IO.Process.output { cmd := \"ls\" }"))
        self.assertTrue(audit_lean_policy("@[implemented_by foo] def bar : Nat := 0"))

    def test_parse_lean_diagnostics_multiline(self) -> None:
        raw = (
            "/tmp/Check.lean:3:2: error: unsolved goals\n"
            "⊢ 2 + 2 = 5\n"
            "/tmp/Check.lean:1:0: warning: unused variable `x`\n"
        )
        diags = parse_lean_diagnostics(raw, "")
        self.assertEqual(len(diags), 2)
        self.assertEqual(diags[0].severity, "error")
        self.assertEqual(diags[0].line, 3)
        self.assertIn("unsolved goals", diags[0].message)
        self.assertIn("2 + 2 = 5", diags[0].message)
        self.assertEqual(diags[1].severity, "warning")

    def test_degraded_mode_without_lean_binary_is_honest(self) -> None:
        with patch("nova_forge.lean_verifier.find_lean_binary", return_value=None):
            rep = verify_lean_code("theorem ok : 2 + 2 = 4 := by rfl")
            self.assertFalse(rep.available)
            self.assertFalse(rep.executed)
            self.assertFalse(rep.passed)
            self.assertEqual(rep.verification_level, "lean_unavailable")
            self.assertTrue(rep.install_hint)

            ver = verify_response("```lean\ntheorem ok : 2 + 2 = 4 := by rfl\n```", execute_lean=True)
            self.assertTrue(ver.passed)
            self.assertNotEqual(ver.verification_level, "formal_verified")
            self.assertTrue(any(c.severity == "warning" for c in ver.checks))

    def test_routing_and_profile(self) -> None:
        self.assertIn("formal", PROFILES)
        self.assertTrue(is_lean("Faça uma prova formal em Lean 4 de que a + b = b + a"))
        self.assertEqual(classify_domain("verificação formal em Lean 4 de fator de segurança"), "math")
        parsed = parse_tool_action('{"action":"tool","name":"lean","args":{"payload":{"op":"rpm_to_hz","rpm":1770,"hz":29.5}}}')
        self.assertIsNotNone(parsed)
        assert parsed is not None
        self.assertEqual(parsed["calls"][0]["name"], "lean")


@unittest.skipUnless(HAS_LEAN, "Compilador Lean 4 não instalado no ambiente")
class TestLeanKernelExecution(unittest.TestCase):
    def test_valid_and_invalid_proofs_in_real_kernel(self) -> None:
        ok_rep = verify_lean_code(
            "theorem add_comm_nat (a b : Nat) : a + b = b + a := by\n  omega\n"
        )
        self.assertTrue(ok_rep.available)
        self.assertTrue(ok_rep.executed)
        self.assertTrue(ok_rep.passed, ok_rep.feedback)
        self.assertEqual(ok_rep.verification_level, "formal_verified")
        self.assertEqual(ok_rep.theorems_checked, ["add_comm_nat"])

        bad_rep = verify_lean_code("theorem impossible : (2 : Nat) + 2 = 5 := by\n  rfl\n")
        self.assertTrue(bad_rep.executed)
        self.assertFalse(bad_rep.passed)
        self.assertEqual(bad_rep.verification_level, "formal_failed")
        self.assertTrue(any(d.severity == "error" for d in bad_rep.diagnostics))

    def test_engineering_proof_synthesizer(self) -> None:
        sf_ok = synthesize_engineering_proof({"op": "safety_factor", "allowable": 250, "actual": 100, "min_fs": 1.5})
        self.assertTrue(sf_ok["passed"], sf_ok["feedback"])
        self.assertTrue(sf_ok["meets_criterion"])
        self.assertEqual(sf_ok["verification_level"], "formal_verified")

        sf_fail = synthesize_engineering_proof({"op": "safety_factor", "allowable": 120, "actual": 100, "min_fs": 1.5})
        self.assertFalse(sf_fail["passed"])
        self.assertFalse(sf_fail["meets_criterion"])

        rpm_ok = synthesize_engineering_proof({"op": "rpm_to_hz", "rpm": 1770, "hz": 29.5})
        self.assertTrue(rpm_ok["passed"], rpm_ok["feedback"])

        rpm_wrong = synthesize_engineering_proof({"op": "rpm_to_hz", "rpm": 1770, "hz": 55.5})
        self.assertFalse(rpm_wrong["passed"])

        bounds_ok = synthesize_engineering_proof({"op": "bounds_check", "value": 2.1, "lower": 0, "upper": 2.8})
        self.assertTrue(bounds_ok["passed"], bounds_ok["feedback"])
        self.assertTrue(bounds_ok["within_bounds"])

    def test_embedded_novaforge_lean_library_and_imports(self) -> None:
        for mod in ("Units.lean", "Safety.lean", "Control.lean"):
            path = ROOT_DIR / "lean" / "NovaForge" / mod
            rep = verify_lean_file(path)
            self.assertTrue(rep.passed, f"{mod}: {rep.feedback}")

        use_lib = verify_lean_code(
            "import NovaForge\n"
            "theorem check_ohm : NovaForge.Units.dimMul NovaForge.Units.dimCurrent "
            "NovaForge.Units.dimResistance = NovaForge.Units.dimVoltage :=\n"
            "  NovaForge.Units.dim_ohm_law\n"
        )
        self.assertTrue(use_lib.passed, use_lib.feedback)
        self.assertTrue(use_lib.used_project)

    def test_verifier_response_formal_verified_and_sorry_rejection(self) -> None:
        ok = verify_response("Prova verificada:\n```lean\ntheorem t : 3 * 17 = 51 := by omega\n```")
        self.assertTrue(ok.passed)
        self.assertEqual(ok.verification_level, "formal_verified")
        self.assertEqual(ok.score, 1.0)

        sorry_rep = verify_response("```lean\ntheorem t : 3 * 17 = 51 := by sorry\n```")
        self.assertFalse(sorry_rep.passed)
        self.assertEqual(sorry_rep.verification_level, "failed")
        self.assertTrue(any(c.kind == "lean_policy" and not c.passed for c in sorry_rep.checks))

    def test_ai_lean_self_correction_loop(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            cfg = ForgeConfig(db_path=Path(td) / "nf.db")
            db = BlackboardDB(cfg.db_path)
            kb = KnowledgeBase(db, cfg)
            # 1ª resposta: tenta burlar com sorry; o loop detecta falha formal e devolve o erro -> 2ª resposta corrige
            client = _FakeLeanRepairClient([
                '{"action":"final","answer":"Aqui está a prova:\\n```lean\\ntheorem t : 17 * 3 = 51 := by sorry\\n```"}',
                '{"action":"final","answer":"Prova corrigida:\\n```lean\\ntheorem t : 17 * 3 = 51 := by omega\\n```"}',
            ])

            async def _run():
                events = []
                async for ev in run_tool_loop(client, "qwen2.5:3b", "Prove 17 * 3 = 51 em Lean 4", kb, ""):
                    events.append(ev)
                return events

            events = asyncio.run(_run())
            self.assertTrue(any(e.get("type") == "self_correction" for e in events))
            done = next(e for e in events if e.get("type") == "tool_done")
            final_ver = verify_response(done["result"].content)
            self.assertTrue(final_ver.passed, final_ver.feedback)
            self.assertEqual(final_ver.verification_level, "formal_verified")

    def test_mcp_cli_tool_and_doctor_integrations(self) -> None:
        # MCP
        srv = NovaForgeMCPServer()
        tools = srv.handle_message({"jsonrpc": "2.0", "id": 1, "method": "tools/list"})
        assert tools is not None
        names = [t["name"] for t in tools["result"]["tools"]]
        self.assertIn("novaforge_lean_verify", names)

        call = srv.handle_message({
            "jsonrpc": "2.0",
            "id": 2,
            "method": "tools/call",
            "params": {
                "name": "novaforge_lean_verify",
                "arguments": {"payload": {"op": "rpm_to_hz", "rpm": 1770, "hz": 29.5}},
            },
        })
        assert call is not None
        body = json.loads(call["result"]["content"][0]["text"])
        self.assertTrue(body["passed"])
        self.assertEqual(body["verification_level"], "formal_verified")

        # execute_tool
        with tempfile.TemporaryDirectory() as td:
            cfg = ForgeConfig(db_path=Path(td) / "nf.db")
            kb = KnowledgeBase(BlackboardDB(cfg.db_path), cfg)
            out = asyncio.run(execute_tool("lean", {"payload": {"op": "safety_factor", "allowable": 250, "actual": 100, "min_fs": 1.5}}, kb))
            self.assertTrue(out["ok"])
            self.assertEqual(out["canonical_name"], "lean")

            # doctor (sem expor caminhos pessoais)
            doc = run_doctor(cfg)
            self.assertIn("lean", doc)
            self.assertTrue(doc["lean"]["available"])
            self.assertTrue(doc["lean"]["engineering_library_found"])
            self.assertNotIn(str(Path.home()), json.dumps(doc["lean"]))

        # CLI
        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = cli_main(["lean", "--code", "theorem cli_ok : 2 + 2 = 4 := by rfl"])
        self.assertEqual(rc, 0)
        self.assertTrue(json.loads(buf.getvalue())["passed"])

        buf_fail = io.StringIO()
        with redirect_stdout(buf_fail):
            rc_fail = cli_main(["lean", "--code", "theorem cli_bad : 2 + 2 = 5 := by rfl"])
        self.assertEqual(rc_fail, 1)
        self.assertFalse(json.loads(buf_fail.getvalue())["passed"])

        tc = detect_lean_toolchain()
        self.assertTrue(tc["available"])
        self.assertTrue(tc["lake_available"])


if __name__ == "__main__":
    unittest.main()

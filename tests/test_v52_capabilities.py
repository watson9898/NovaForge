"""Suíte de testes das capacidades v5.2 (PoT+Pint, GBNF, Freeze-Hash Lean, ONNX router, Catálogo, Projeto Certificado e RLVR)."""

from __future__ import annotations

from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from nova_forge.certified_design import certify_structural_plate, render_certificate_markdown
from nova_forge.cli import main as cli_main
from nova_forge.engineering_db import dispatch_catalog_operation, lookup_bearing, lookup_material, lookup_thread
from nova_forge.gbnf import ROUTER_GBNF, TOOL_AGENT_GBNF, attach_gbnf_grammar
from nova_forge.lean_verifier import (
    compute_statement_hash,
    find_lean_binary,
    verify_lean_with_frozen_statement,
)
from nova_forge.mcp_server import NovaForgeMCPServer
from nova_forge.onnx_router import OptionalOnnxRouter, detect_onnx_router_status
from nova_forge.pot_engine import audit_pot_code, run_pot_engineering
from nova_forge.rlvr_distill import generate_verified_rlvr_dataset

HAS_LEAN = find_lean_binary() is not None


class TestV52Capabilities(unittest.TestCase):
    def test_pot_engine_with_pint_guard_and_security(self) -> None:
        ok = run_pot_engineering(
            'V = Q_(220, "volt")\n'
            'R = Q_(10, "ohm")\n'
            'RESULT = (V**2 / R).to("watt")\n'
        )
        self.assertTrue(ok.passed, ok.feedback)
        self.assertAlmostEqual(ok.value or 0.0, 4840.0, places=4)
        self.assertFalse(ok.dimensional_error)

        dim_bad = run_pot_engineering(
            'a = Q_(5, "meter")\n'
            'b = Q_(3, "second")\n'
            'RESULT = a + b\n'
        )
        self.assertFalse(dim_bad.passed)
        self.assertTrue(dim_bad.dimensional_error)

        self.assertTrue(audit_pot_code("import os\nRESULT = 1"))
        self.assertTrue(audit_pot_code("RESULT = eval('1+1')"))

    def test_gbnf_grammars_and_onnx_router_fallback(self) -> None:
        base = {"temperature": 0.0}
        with_r = attach_gbnf_grammar(base, "router")
        self.assertNotIn("grammar", base)
        self.assertIn("subtasks", with_r["grammar"])
        self.assertIn("lean", ROUTER_GBNF)
        self.assertIn("pot", TOOL_AGENT_GBNF)

        st = detect_onnx_router_status(Path("/nonexistent/onnx/path"))
        self.assertFalse(st["ready"])
        self.assertGreaterEqual(len(st["recommended_models"]), 2)
        router = OptionalOnnxRouter(Path("/nonexistent/onnx/path"))
        self.assertIsNone(router.score_needs_tools("converta 1770 rpm para hz"))

    def test_engineering_catalog_materials_threads_and_bearings(self) -> None:
        petg = lookup_material("PETG")
        self.assertFalse(petg["isotropic"])
        self.assertLess(petg["yield_z_mpa"], petg["yield_xy_mpa"])

        m6 = lookup_thread("M6")
        self.assertEqual(m6["tap_drill_mm"], 5.0)
        self.assertEqual(m6["fdm_clearance_mm"], 6.5)

        b6205 = lookup_bearing("6205", rpm=1770)
        self.assertAlmostEqual(b6205["shaft_freq_hz"], 29.5, places=4)
        self.assertGreater(b6205["fault_frequencies_hz"]["BPFI_inner_race"], b6205["fault_frequencies_hz"]["BPFO_outer_race"])

        listed = dispatch_catalog_operation({"op": "list"})
        self.assertIn("petg", listed["materials"])
        self.assertIn("M6", listed["threads"])
        self.assertIn("6205", listed["bearings"])

    @unittest.skipUnless(HAS_LEAN, "Compilador Lean 4 não instalado no ambiente")
    def test_lean_frozen_statement_hash_blocks_weakening(self) -> None:
        stmt = "theorem t_exact : (250 : Int) ≥ 150"
        good_code = f"{stmt} := by\n  omega\n"
        res_ok = verify_lean_with_frozen_statement(stmt, good_code)
        self.assertTrue(res_ok["statement_preserved"])
        self.assertTrue(res_ok["passed"], res_ok["feedback"])
        self.assertEqual(res_ok["statement_hash"], compute_statement_hash(stmt))

        cheated_code = "theorem t_exact : (250 : Int) ≥ 1 := by\n  omega\n"
        res_bad = verify_lean_with_frozen_statement(stmt, cheated_code)
        self.assertFalse(res_bad["statement_preserved"])
        self.assertFalse(res_bad["passed"])

    @unittest.skipUnless(HAS_LEAN, "Compilador Lean 4 não instalado no ambiente")
    def test_certified_structural_design_and_rlvr_distill(self) -> None:
        cert = certify_structural_plate({
            "material": "petg",
            "fastener": "M6",
            "load_n": 80.0,
            "length_mm": 70.0,
            "width_mm": 40.0,
            "min_safety_factor": 2.0,
            "print_axis": "xy",
        })
        self.assertTrue(cert["criteria_met"])
        self.assertTrue(cert["formal_proof"]["passed"], cert["formal_proof"]["feedback"])
        self.assertEqual(cert["formal_proof"]["verification_level"], "formal_verified")
        self.assertEqual(len(cert["certificate_sha256"]), 64)
        md = render_certificate_markdown(cert)
        self.assertIn("APROVADO (VERIFICAÇÃO FORMAL LEAN 4)", md)

        # Placa subdimensionada deve falhar nos critérios e no Lean 4
        bad_cert = certify_structural_plate({
            "material": "pla",
            "fastener": "M6",
            "load_n": 500.0,
            "length_mm": 120.0,
            "width_mm": 30.0,
            "thickness_mm": 2.0,
            "min_safety_factor": 2.0,
            "print_axis": "z",
        })
        self.assertFalse(bad_cert["criteria_met"])
        self.assertFalse(bad_cert["formal_proof"]["passed"])

        # RLVR distillation
        with tempfile.TemporaryDirectory() as td:
            out_file = Path(td) / "rlvr.jsonl"
            stats = generate_verified_rlvr_dataset(out_file, target_samples=30, seed=42, include_lean=True)
            self.assertGreaterEqual(stats["accepted_samples"], 20)
            self.assertEqual(stats["rejected_samples"], 0)
            rows = [json.loads(ln) for ln in out_file.read_text(encoding="utf-8").splitlines() if ln.strip()]
            self.assertEqual(len(rows), stats["accepted_samples"])
            self.assertTrue(any(r["metadata"]["category"] == "lean4_formal" for r in rows))

    def test_mcp_and_cli_v52_tools(self) -> None:
        srv = NovaForgeMCPServer()
        c_res = srv.handle_message({
            "jsonrpc": "2.0",
            "id": 10,
            "method": "tools/call",
            "params": {"name": "novaforge_engineering_catalog", "arguments": {"payload": {"op": "thread", "size": "M6"}}},
        })
        assert c_res is not None
        self.assertEqual(json.loads(c_res["result"]["content"][0]["text"])["tap_drill_mm"], 5.0)

        p_res = srv.handle_message({
            "jsonrpc": "2.0",
            "id": 11,
            "method": "tools/call",
            "params": {"name": "novaforge_pot_physics", "arguments": {"code": 'RESULT = Q_(10, "N") * Q_(2, "m")'}},
        })
        assert p_res is not None
        self.assertTrue(json.loads(p_res["result"]["content"][0]["text"])["passed"])

        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = cli_main(["catalog", "--material", "al_6061_t6"])
        self.assertEqual(rc, 0)
        self.assertEqual(json.loads(buf.getvalue())["young_gpa"], 68.9)

    def test_v53_peterson_kt_shear_and_hybrid_cascade(self) -> None:
        import asyncio
        from nova_forge.router import route_query_async

        cert = certify_structural_plate({
            "material": "petg",
            "fastener": "M6",
            "load_n": 80.0,
            "length_mm": 70.0,
            "width_mm": 40.0,
            "min_safety_factor": 2.0,
        })
        phy = cert["physics"]
        self.assertGreater(phy["stress_concentration_kt"], 2.0)
        self.assertGreater(phy["peak_hole_stress_mpa"], phy["max_bending_stress_mpa"])
        self.assertGreater(phy["shear_safety_factor"], 1.0)
        self.assertIn("Kt =", render_certificate_markdown(cert))

        class _BoomClient:
            async def chat_stream(self, *a, **kw):
                raise RuntimeError("offline")
                yield  # pragma: no cover

        out = asyncio.run(
            route_query_async(
                "220 V em um resistor de 10 ohm, qual a potencia?",
                client=_BoomClient(),
                prefer_deterministic_first=True,
            )
        )
        self.assertEqual(out.source, "deterministic_hybrid")
        self.assertAlmostEqual(out.subtasks[0].result["value"], 4840.0, places=3)

        out_err = asyncio.run(
            route_query_async(
                "Tenho uma carga desconhecida ligada em 220 V, qual a corrente?",
                client=_BoomClient(),
                prefer_deterministic_first=True,
            )
        )
        self.assertEqual(out_err.source, "deterministic_error_fallback")

    def test_v53_foundations_lean_compiles_cleanly(self) -> None:
        from nova_forge.lean_verifier import find_lean_binary, verify_lean_code

        if find_lean_binary() is None:
            self.skipTest("Compilador Lean 4 não instalado no ambiente")
        foundations = Path(__file__).resolve().parents[1] / "lean" / "NovaForge" / "Foundations.lean"
        self.assertTrue(foundations.is_file())
        rep = verify_lean_code(foundations.read_text(encoding="utf-8"), strict_kernel=True)
        self.assertTrue(rep.passed, rep.feedback)


if __name__ == "__main__":
    unittest.main()

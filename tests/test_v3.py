"""Testes das melhorias v3.0: BLOB float32, Bandit sem viés, lock cross-process, unidades SI, sandbox, MCP, laudo e ReAct."""

from __future__ import annotations

import asyncio
import json
import sqlite3
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock

from nova_forge.blackboard import BlackboardDB
from nova_forge.config import ForgeConfig, local_data
from nova_forge.council import CouncilOrchestrator
from nova_forge.evolution import EvolutionEngine
from nova_forge.knowledge import KnowledgeBase
from nova_forge.llm_client import ChatResult, LocalEngineClient
from nova_forge.mcp_server import NovaForgeMCPServer
from nova_forge.proc_lock import ResourceBusyError, process_lock
from nova_forge.report import build_report, render_report_markdown
from nova_forge.sandbox import run_python_sandbox
from nova_forge.units import DimensionalError, check_equation_dimensions, convert_value
from nova_forge.verifier import verify_response

ROOT = Path(__file__).resolve().parent.parent


class TestV3Core(unittest.TestCase):
    def test_local_data_outside_package_root(self) -> None:
        data_p = local_data()
        self.assertNotIn(str(ROOT.resolve()), str(data_p.resolve()))

    def test_process_lock_exclusive(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            with process_lock("gpu_runtime", base_dir=base):
                with self.assertRaises(ResourceBusyError):
                    with process_lock("gpu_runtime", timeout=0.05, base_dir=base):
                        pass

    def test_unbiased_bandit_reward_and_human_separation(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg = ForgeConfig(root_dir=root, db_path=root / "b.db", learned_skills_dir=root / "learned")
            db = BlackboardDB(cfg.db_path)
            evo = EvolutionEngine(db, cfg)

            # Sem crítico NÃO deve imputar 0.0: mesma mecânica e velocidade dão recompensa alta (~1.0)
            r_no_critic = evo.compute_reward(1.0, None, 0.0)
            r_with_critic = evo.compute_reward(1.0, 1.0, 0.0)
            self.assertAlmostEqual(r_no_critic, 1.0, places=3)
            self.assertAlmostEqual(r_with_critic, 1.0, places=3)

            evo.record_outcome_sync("math", "single_fast", r_no_critic)
            sid = db.create_session_sync("x", "math", "single_fast")
            db.finish_session_sync(sid, "completed", "ok", 1.0, 100.0)
            evo.apply_session_feedback_sync(sid, False)
            row = db.get_bandit_stats_sync("math")[0]
            self.assertEqual(row["auto_pulls"], 1)
            self.assertEqual(row["human_down"], 1)
            self.assertEqual(row["pulls"], 2)

    def test_kc_au_trigger_and_float32_blob_migration(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "skills").mkdir()
            (root / "skills" / "doc.md").write_text("# Doc\n\n## Intro\nconteudo_antigo", encoding="utf-8")
            cfg = ForgeConfig(
                root_dir=root,
                db_path=root / "k.db",
                skills_dir=root / "skills",
                learned_skills_dir=root / "learned",
                academic_dir=root / "acad",
            )
            db = BlackboardDB(cfg.db_path)
            kb = KnowledgeBase(db, cfg)
            kb.sync_index_sync()

            # Trigger kc_au mantém FTS5 sincronizado após UPDATE direto em content (tokens disjuntos)
            db._run_write(lambda conn: conn.execute(
                "UPDATE knowledge_chunks SET content='marcadorbeta'"
            ))
            self.assertTrue(db.search_knowledge_fts_sync("marcadorbeta"))
            self.assertFalse(db.search_knowledge_fts_sync("conteudo_antigo"))

            # Migração legado JSON -> BLOB float32
            legacy_json = json.dumps({"model": "m1", "vec": [1.0, 0.0, 0.0, 0.0]})
            db._run_write(lambda conn: conn.execute(
                "UPDATE knowledge_chunks SET embedding_json=?, embedding_blob=NULL, embedding_model='', embedding_dim=0",
                (legacy_json,),
            ))
            mig = kb.migrate_embeddings_to_blob_sync()
            self.assertEqual(mig["migrated"], 2)
            found = kb.retrieve_sync("termo_inexistente", "general", query_embedding=[1.0, 0.0, 0.0, 0.0], embed_model="m1")
            self.assertTrue(found.skills)

    def test_units_engine_exact_and_rejects_mismatch(self) -> None:
        self.assertAlmostEqual(convert_value(1800, "rpm", "Hz")["value"], 30.0, places=9)
        self.assertAlmostEqual(convert_value(25, "degC", "K")["value"], 298.15, places=6)
        self.assertTrue(check_equation_dimensions("V/ohm", "A")["compatible"])
        self.assertFalse(check_equation_dimensions("m/s", "W")["compatible"])
        with self.assertRaises(DimensionalError):
            convert_value(1.0, "m", "s")

    def test_sandbox_exec_and_policy_block(self) -> None:
        ok = run_python_sandbox("print(6 * 7)", timeout_sec=3.0)
        self.assertTrue(ok.allowed)
        self.assertTrue(ok.executed)
        self.assertTrue(ok.passed)
        self.assertEqual(ok.stdout.strip(), "42")

        blocked = run_python_sandbox("import socket\nprint(1)", timeout_sec=3.0)
        self.assertFalse(blocked.allowed)
        self.assertFalse(blocked.executed)
        self.assertFalse(blocked.passed)

        timeout = run_python_sandbox("while True:\n    pass", timeout_sec=0.3)
        self.assertTrue(timeout.executed)
        self.assertFalse(timeout.passed)

    def test_verifier_honest_prose_and_undefined_warning(self) -> None:
        prose = verify_response("Uma resposta em texto simples sem código nem cálculo.")
        self.assertEqual(prose.verification_level, "unverified_prose")
        self.assertLessEqual(prose.score, 0.50)

        undef = verify_response("```python\ndef f(x):\n    return x + ghost_var\n```")
        self.assertTrue(any(c.kind == "python_undefined_name" for c in undef.checks))

    def test_report_hashes_and_markdown(self) -> None:
        payload = {"op": "electrical_circuit", "voltage_v": 220, "r_ohm": 10, "freq_hz": 60, "phases": 1}
        rep = build_report("Circuito Teste", payload, {"current_a": 22.0, "verification_method": "power_triangle_and_i2r_crosscheck", "verified_error_pct": 0.0, "precision_ok": True})
        self.assertEqual(len(rep["input_sha256"]), 64)
        self.assertFalse(rep["normative_compliance_guaranteed"])
        md = render_report_markdown(rep)
        self.assertIn(rep["input_sha256"], md)
        self.assertIn("NÃO", md)

    def test_retain_text_stores_thinking_and_metadata(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            db = BlackboardDB(Path(tmp) / "t.db", retain_text=True)
            sid = db.create_session_sync("g", "code", "single_fast")
            db.add_turn_sync(sid, 1, "coder", "m", "resp", "pensamento", {"k": 1}, 12.0)
            detail = db.get_session_detail_sync(sid)
            assert detail is not None
            self.assertEqual(detail["turns"][0]["thinking"], "pensamento")
            self.assertEqual(json.loads(detail["turns"][0]["metadata_json"]), {"k": 1})

    def test_mcp_stdio_roundtrip(self) -> None:
        msgs = [
            {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}},
            {"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}},
            {
                "jsonrpc": "2.0",
                "id": 3,
                "method": "tools/call",
                "params": {"name": "novaforge_units", "arguments": {"payload": {"op": "convert", "value": 1770, "from_unit": "rpm", "to_unit": "Hz"}}},
            },
            {"jsonrpc": "2.0", "id": 4, "method": "resources/list", "params": {}},
            {"jsonrpc": "2.0", "id": 5, "method": "prompts/list", "params": {}},
            {
                "jsonrpc": "2.0",
                "id": 6,
                "method": "prompts/get",
                "params": {"name": "perfil_engenharia", "arguments": {"objetivo": "Testar circuito"}},
            },
        ]
        inp = "\n".join(json.dumps(m) for m in msgs) + "\n"
        with tempfile.TemporaryDirectory() as tmp_mcp:
            import os
            mcp_env = {**os.environ, "LOCALAPPDATA": tmp_mcp, "XDG_DATA_HOME": tmp_mcp}
            proc = subprocess.run(
                [sys.executable, "-B", "-m", "nova_forge", "mcp"],
                input=inp,
                capture_output=True,
                text=True,
                cwd=str(ROOT),
                env=mcp_env,
                timeout=20,
            )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        lines = [json.loads(ln) for ln in proc.stdout.strip().splitlines()]
        self.assertEqual(len(lines), 6)
        self.assertEqual(len(lines[1]["result"]["tools"]), 12)
        tool_names = {t["name"] for t in lines[1]["result"]["tools"]}
        self.assertIn("novaforge_lean_verify", tool_names)
        self.assertIn("novaforge_certify_design", tool_names)
        unit_out = json.loads(lines[2]["result"]["content"][0]["text"])
        self.assertAlmostEqual(unit_out["value"], 29.5, places=6)
        self.assertGreaterEqual(len(lines[3]["result"]["resources"]), 2)
        prompts = lines[4]["result"]["prompts"]
        self.assertEqual(len(prompts), 10)
        self.assertIn("perfil_cad", {p["name"] for p in prompts})
        self.assertIn("perfil_formal", {p["name"] for p in prompts})
        self.assertIn("CONTRATO NOVAFORGE", lines[5]["result"]["messages"][0]["content"]["text"])

    def test_v31_formula_units_gum_control_beam_and_doctor(self) -> None:
        from nova_forge.doctor import run_doctor
        from nova_forge.math_sandbox import dispatch_math_operation
        from nova_forge.units import check_formula_dimensions

        # 1. Propagação dimensional em fórmulas físicas
        ok_res = check_formula_dimensions("1 / (2 * pi * sqrt(L * C))", {"L": "H", "C": "uF"}, "Hz")
        self.assertTrue(ok_res["compatible"])
        with self.assertRaises(DimensionalError):
            check_formula_dimensions("R + L", {"R": "ohm", "L": "H"})
        with self.assertRaises(DimensionalError):
            check_formula_dimensions("sin(t)", {"t": "s"})

        # 2. Propagação de incerteza GUM + Monte Carlo
        gum = dispatch_math_operation({
            "op": "uncertainty",
            "expr": "V^2 / R",
            "vars": {"V": 100.0, "R": 10.0},
            "uncertainties": {"V": 1.0, "R": 0.2},
            "coverage_k": 2.0,
        })
        self.assertAlmostEqual(gum["nominal_value"], 1000.0, places=6)
        self.assertAlmostEqual(gum["combined_std_uncertainty"], 28.28427125, places=4)
        self.assertLess(gum["gum_vs_mc_diff_pct"], 3.0)

        # 3. Margens de controle + Teorema do Valor Final
        ctrl = dispatch_math_operation({"op": "control_margins", "num": [10], "den": [1, 3, 2]})
        self.assertTrue(ctrl["closed_loop_bibo_stable"])
        self.assertGreater(ctrl["phase_margin_deg"], 0.0)
        self.assertAlmostEqual(ctrl["unit_step_closed_loop"]["steady_state"], 10.0 / 12.0, places=3)

        # 4. Viga de Euler-Bernoulli com cross-check numérico
        beam = dispatch_math_operation({
            "op": "structural_beam",
            "support_type": "cantilever",
            "load_type": "point_end",
            "length_m": 1.0,
            "load_value": 300.0,
            "young_pa": 2.0e11,
            "inertia_m4": 1.0e-6,
            "c_outer_m": 0.02,
            "yield_pa": 2.5e8,
        })
        self.assertAlmostEqual(beam["max_deflection_mm"], 0.5, places=5)
        self.assertTrue(beam["precision_ok"])
        self.assertGreater(beam["yield_safety_factor"], 1.0)

        # 5. Verifier com grounding numérico e execução sandbox
        self.assertFalse(verify_response("O valor final é 99.", math_result={"value": 8.0}).passed)
        exec_rep = verify_response("```python\ndef dobro(x):\n    return 2 * x\nassert dobro(4) == 8\n```", execute_safe_python=True)
        self.assertEqual(exec_rep.verification_level, "executed")

        # 6. Doctor sem vazar paths de usuário
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg = ForgeConfig(root_dir=root, db_path=root / "d.db", skills_dir=root / "s", learned_skills_dir=root / "l", academic_dir=root / "a")
            doc = run_doctor(cfg)
            self.assertTrue(doc["healthy"])
            raw_doc = json.dumps(doc)
            self.assertNotIn("Users\\", raw_doc)
            self.assertNotIn("/home/", raw_doc)

    def test_package_denylist_blocks_custom_terms(self) -> None:
        sys.path.insert(0, str(ROOT / "tools"))
        import package as pkg

        with self.assertRaises(ValueError):
            pkg.scan_bytes("demo.md", b"Texto contendo TermoSegredo123.", ["termosegredo123"])
        pkg.scan_bytes("demo.md", b"Texto neutro e limpo.", ["termosegredo123"])


class TestV3ToolAgent(unittest.IsolatedAsyncioTestCase):
    async def test_single_warm_model_tool_loop_and_structural_learning(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg = ForgeConfig(
                root_dir=root,
                db_path=root / "ta.db",
                skills_dir=root / "skills",
                learned_skills_dir=root / "learned",
                academic_dir=root / "acad",
            )
            db = BlackboardDB(cfg.db_path, retain_text=False)
            kb = KnowledgeBase(db, cfg)
            evo = EvolutionEngine(db, cfg)
            client = MagicMock(spec=LocalEngineClient)
            client.list_models = AsyncMock(return_value=["qwen3:4b"])
            client.aclose = AsyncMock()

            step = 0

            async def fake_stream(model, messages, options=None, fmt=None, tools=None):
                nonlocal step
                step += 1
                if step == 1:
                    txt = json.dumps({"action": "tool", "name": "math", "args": {"payload": {"op": "eval", "expr": "17*3"}}})
                else:
                    self.assertIn("<tool_result", messages[-1]["content"])
                    self.assertIn("51", messages[-1]["content"])
                    txt = json.dumps({"action": "final", "answer": "O resultado verificado é 51."})
                yield {
                    "type": "done",
                    "result": ChatResult(content=txt, thinking="", model=model, eval_count=15, tokens_per_sec=30.0, duration_ms=100.0),
                }

            client.chat_stream = fake_stream
            orch = CouncilOrchestrator(cfg, db, kb, evo, client)
            events = [e async for e in orch.run_stream("calcule 17 vezes 3", strategy="tool_agent")]
            done = next(e for e in events if e["type"] == "done")
            self.assertEqual(done["strategy"], "tool_agent")
            self.assertEqual(done["used_tools"], ["math"])
            self.assertEqual(done["verification_level"], "static_verified")
            self.assertIn("value = 51", done["final_answer"])
            # Telemetria estrutural registrada mesmo com retain_text=False!
            metrics = db.get_structural_metrics_sync()
            self.assertTrue(any(m["event_kind"] == "tool_used" and m["code"] == "math" for m in metrics))
            # Nenhum texto pessoal gravado
            con = sqlite3.connect(cfg.db_path)
            dump = "\n".join(con.iterdump())
            con.close()
            self.assertNotIn("O resultado verificado", dump)

    async def test_tool_agent_blocks_fabricated_rag_measurements(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg = ForgeConfig(
                root_dir=root,
                db_path=root / "fab.db",
                skills_dir=root / "skills",
                learned_skills_dir=root / "learned",
                academic_dir=root / "acad",
            )
            db = BlackboardDB(cfg.db_path, retain_text=False)
            kb = KnowledgeBase(db, cfg)
            evo = EvolutionEngine(db, cfg)
            client = MagicMock(spec=LocalEngineClient)
            client.list_models = AsyncMock(return_value=["qwen2.5:3b"])
            client.aclose = AsyncMock()

            async def fake_stream(model, messages, options=None, fmt=None, tools=None):
                # Simula exatamente o bug real visto ao vivo: SLM inventa rms_mm_s=3.2, kw=75, support='rigid'!
                txt = json.dumps({
                    "action": "tool",
                    "name": "math",
                    "args": {"payload": {"op": "motor_vibration", "rpm": 1770, "rms_mm_s": 3.2, "motor_power_kw": 75, "support": "rigid"}},
                })
                yield {
                    "type": "done",
                    "result": ChatResult(content=txt, thinking="", model=model, eval_count=20, tokens_per_sec=30.0, duration_ms=100.0),
                }

            client.chat_stream = fake_stream
            orch = CouncilOrchestrator(cfg, db, kb, evo, client)
            events = [e async for e in orch.run_stream("Avalie ISO 20816-3 de um motor a 1770 rpm", strategy="tool_agent")]
            done = next(e for e in events if e["type"] == "done")
            self.assertIn("bloqueada por segurança metrológica", done["final_answer"])
            self.assertIn("rms_mm_s=3.2", done["final_answer"])
            self.assertNotIn("Zona C", done["final_answer"])
            metrics = db.get_structural_metrics_sync()
            self.assertTrue(any(m["event_kind"] == "tool_abstain" for m in metrics))

    async def test_tool_agent_redirects_unit_ops_inside_math(self) -> None:
        from nova_forge.tool_agent import execute_tool

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg = ForgeConfig(root_dir=root, db_path=root / "u.db", skills_dir=root / "s", learned_skills_dir=root / "l", academic_dir=root / "a")
            kb = KnowledgeBase(BlackboardDB(cfg.db_path), cfg)
            out = await execute_tool("math", {"payload": {"op": "convert", "value": 600, "from_unit": "rpm", "to_unit": "Hz"}}, kb)
            self.assertTrue(out["ok"])
            self.assertEqual(out["canonical_name"], "units")
            self.assertAlmostEqual(out["result"]["value"], 10.0, places=6)

            # Em pedido puro de código Python, tentativa errada de motor_vibration não aborta como ISO: orienta entregar código
            irr = await execute_tool(
                "math",
                {"payload": {"op": "motor_vibration", "rpm": 1770}},
                kb,
                goal="Escreva uma função Python media_rms(valores) em ```python",
            )
            self.assertFalse(irr["ok"])
            self.assertEqual(irr["blocked_reason"], "irrelevant_tool_for_code_task")

    async def test_ttft_watchdog_cpu_failover(self) -> None:
        import httpx

        calls = []

        async def handler(req: httpx.Request) -> httpx.Response:
            body = json.loads(req.content)
            calls.append(body.get("options", {}))
            if len(calls) == 1:
                await asyncio.sleep(0.25)
            return httpx.Response(200, text='{"message":{"content":"ok_cpu"},"done":true}\n')

        client = LocalEngineClient("http://127.0.0.1:11434", ttft_timeout_sec=0.05, auto_cpu_fallback=True)
        async with httpx.AsyncClient(base_url=client.base_url, transport=httpx.MockTransport(handler)) as mock:
            client._client = mock
            evs = [e async for e in client.chat_stream("qwen3:4b", [{"role": "user", "content": "oi"}])]
        self.assertTrue(any(e["type"] == "fallback" for e in evs))
        done = evs[-1]["result"]
        self.assertTrue(done.cpu_fallback_used)
        self.assertEqual(done.content, "ok_cpu")
        self.assertEqual(calls[1]["num_gpu"], 0)

    async def test_council_self_corrects_contradiction_and_blocks_reward_if_unresolved(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg = ForgeConfig(
                root_dir=root,
                db_path=root / "contra.db",
                skills_dir=root / "s",
                learned_skills_dir=root / "l",
                academic_dir=root / "a",
                max_repair_cycles=2,
            )
            db = BlackboardDB(cfg.db_path, retain_text=False)
            kb = KnowledgeBase(db, cfg)
            evo = EvolutionEngine(db, cfg)
            client = MagicMock(spec=LocalEngineClient)
            client.list_models = AsyncMock(return_value=["qwen3:4b"])
            client.aclose = AsyncMock()

            # Caso 1: Modelo mente sempre ("vale 999") contra math_op (17*3=51) -> reward DEVE ser 0.0 e has_contradiction=True!
            async def always_contradict(model, messages, options=None, fmt=None, tools=None):
                yield {
                    "type": "done",
                    "result": ChatResult(content="O valor final calculado é 999.", thinking="", model=model, eval_count=10, tokens_per_sec=20.0, duration_ms=50.0),
                }

            client.chat_stream = always_contradict
            orch = CouncilOrchestrator(cfg, db, kb, evo, client)
            evs = [e async for e in orch.run_stream("calcule 17*3", strategy="single_fast")]
            done_bad = next(e for e in evs if e["type"] == "done")
            self.assertTrue(done_bad["has_contradiction"])
            self.assertTrue(done_bad["needs_review"])
            self.assertEqual(done_bad["reward"], 0.0)
            # Proveniência associou resultado e unidade
            tracked = done_bad["provenance"]["tracked_quantities"]
            self.assertTrue(any(q["value"] == 51.0 and q["origin"] == "deterministic_tool" for q in tracked))
            # Próxima sessão já nasce com guardrail autocorretivo armado
            self.assertIn("AUTOCORREÇÃO ATIVA", evo.get_self_correction_guardrails_sync("math"))

    async def test_v4_planner_nonlinear_gum_exact_int_acceptance_and_own_intelligence(self) -> None:
        from nova_forge.intelligence import OwnIntelligenceCore
        from nova_forge.math_sandbox import dispatch_math_operation
        from nova_forge.planner import plan_and_precompute
        from nova_forge.provenance import ProvenanceLedger

        # 1. Falha matemática inédita descoberta pelo Codex: Y = X^2 com X ~ N(0, 1) -> u_c = sqrt(2) = 1.41421356
        gum_nl = dispatch_math_operation({
            "op": "uncertainty",
            "expr": "X^2",
            "vars": {"X": 0.0},
            "uncertainties": {"X": 1.0},
        })
        self.assertTrue(gum_nl["nonlinearity_warning"])
        self.assertEqual(gum_nl["method_used"], "gum_2nd_order")
        self.assertAlmostEqual(gum_nl["combined_std_uncertainty"], 2.0 ** 0.5, places=6)
        self.assertAlmostEqual(gum_nl["second_order_mean"], 1.0, places=6)
        self.assertTrue(gum_nl["precision_ok"])

        # 2. Tolerância aritmética exata: 17 * 3 = 51 -> 51 aprova, 52 e 53 REPROVAM!
        led_51 = ProvenanceLedger()
        led_51.record_tool_result("math", {"operation": "eval", "value": 51.0})
        self.assertTrue(verify_response("O resultado exato é 51.", ledger=led_51).passed)
        self.assertFalse(verify_response("O resultado exato é 52.", ledger=led_51).passed)
        self.assertFalse(verify_response("O resultado exato é 53.", ledger=led_51).passed)

        # 3. Planejador composto: "Converta 1770 rpm para Hz. Em uma frase diga se só a rotação permite classificar..."
        led_comp = ProvenanceLedger()
        comp_goal = "Converta 1770 rpm para Hz. Em uma frase diga se só a rotação permite classificar a vibração de um motor."
        led_comp.record_user_goal(comp_goal)
        plan = plan_and_precompute(comp_goal, ledger=led_comp)
        self.assertGreaterEqual(len(plan.subtasks), 2)
        self.assertGreaterEqual(len(plan.precomputed_records), 2)
        self.assertIn("29.5 Hz", plan.prompt_evidence_block)
        self.assertIn("classified = False", plan.prompt_evidence_block)

        # 4. Testes automáticos de aceitação: RMS com assert (AssertionError) reprova e aciona reparo para ValueError!
        rms_goal = "Escreva uma função Python que calcule o RMS e lance ValueError para uma lista vazia."
        bad_rms = "```python\nimport math\ndef rms(xs):\n    assert xs\n    return math.sqrt(sum(x*x for x in xs)/len(xs))\n```"
        good_rms = "```python\nimport math\ndef rms(xs):\n    if not xs:\n        raise ValueError('vazia')\n    return math.sqrt(sum(x*x for x in xs)/len(xs))\n```"
        rep_bad_rms = verify_response(bad_rms, execute_safe_python=True, goal=rms_goal)
        self.assertFalse(rep_bad_rms.passed)
        rep_good_rms = verify_response(good_rms, execute_safe_python=True, goal=rms_goal)
        self.assertTrue(rep_good_rms.passed)
        self.assertEqual(rep_good_rms.verification_level, "acceptance_verified")

        # 5. Proveniência de citação PDF: página não presente no contexto recuperado é bloqueada
        led_cite = ProvenanceLedger()
        led_cite.record_rag_skills([{"title": "metodo-experimental · p. 14", "source_id": "academic:me.pdf", "source_type": "academic_doc", "excerpt": "[PDF p. 14] Controle de variáveis."}])
        self.assertTrue(verify_response("Conforme metodo-experimental (p. 14), controla-se a variável.", ledger=led_cite).passed)
        self.assertFalse(verify_response("Conforme metodo-experimental (p. 99), controla-se a variável.", ledger=led_cite).passed)

        # 6. Micro-modelos locais da Inteligência Própria treinados do zero com acurácia OOD >= 95%
        with tempfile.TemporaryDirectory() as tmp:
            core = OwnIntelligenceCore(Path(tmp) / "core_test.npz")
            m = core.train_from_scratch(seed=777, per_class=45, save=True)
            self.assertTrue(m["trained"])
            self.assertGreaterEqual(m["holdout_ood"]["intent_accuracy_pct"], 95.0)
            self.assertGreaterEqual(m["holdout_ood"]["tool_multilabel_f1_pct"], 95.0)

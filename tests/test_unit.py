"""Suíte completa de testes unitários do NovaForge (stdlib unittest)."""

from __future__ import annotations

import json
import math
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any, AsyncIterator, Dict, List
from unittest.mock import AsyncMock, MagicMock

try:
    from starlette.testclient import TestClient
except ImportError:
    TestClient = None  # type: ignore[assignment]

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from nova_forge.blackboard import BlackboardDB  # noqa: E402
from nova_forge.config import ForgeConfig, ModelResolver  # noqa: E402
from nova_forge.council import CouncilOrchestrator, parse_critic_json  # noqa: E402
from nova_forge.evolution import EvolutionEngine  # noqa: E402
from nova_forge.knowledge import KnowledgeBase  # noqa: E402
from nova_forge.llm_client import ChatResult, NovaLLMClient  # noqa: E402
from nova_forge.math_sandbox import dispatch_math_operation, safe_eval_expr  # noqa: E402
from nova_forge.runtime.server import UI_HTML, create_app  # noqa: E402
from nova_forge.verifier import verify_response  # noqa: E402


class TestConfigModelResolver(unittest.TestCase):
    def test_resolve_full_roster_and_fallback(self) -> None:
        resolver = ModelResolver()

        # Padrão F0.5: Qwen2.5-3B-Instruct é preferido no caminho padrão em vez de Qwen3-4B com thinking
        full = resolver.resolve(["qwen2.5:3b", "qwen3:4b", "qwen2.5-coder:7b", "deepseek-r1:8b", "nomic-embed-text:latest"])
        self.assertEqual(full.architect, "qwen2.5:3b")
        self.assertEqual(full.coder, "qwen2.5-coder:7b")
        self.assertEqual(full.critic, "deepseek-r1:8b")
        self.assertEqual(full.embedder, "nomic-embed-text:latest")
        self.assertFalse(full.degraded)

        # Nome curto nomic-embed-text
        full_short = resolver.resolve(["qwen2.5:3b", "qwen2.5-coder:7b", "deepseek-r1:8b", "nomic-embed-text"])
        self.assertEqual(full_short.architect, "qwen2.5:3b")
        self.assertEqual(full_short.coder, "qwen2.5-coder:7b")
        self.assertEqual(full_short.critic, "deepseek-r1:8b")
        self.assertEqual(full_short.embedder, "nomic-embed-text")

        # Fallback apenas com qwen2.5:3b
        fb = resolver.resolve(["qwen2.5:3b"])
        self.assertEqual(fb.architect, "qwen2.5:3b")
        self.assertEqual(fb.coder, "qwen2.5:3b")
        self.assertEqual(fb.critic, "qwen2.5:3b")
        self.assertIsNone(fb.embedder)
        self.assertTrue(fb.degraded)


class TestVerifier(unittest.TestCase):
    def test_python_ast_valid_syntax_error_and_eval_warning(self) -> None:
        ok_rep = verify_response("```python\ndef soma(a: int, b: int) -> int:\n    return a + b\n```")
        self.assertTrue(ok_rep.passed)
        self.assertEqual(ok_rep.score, 1.0)

        err_rep = verify_response("```python\ndef quebrada(:\n    return 1\n```")
        self.assertFalse(err_rep.passed)
        self.assertLessEqual(err_rep.score, 0.45)
        self.assertTrue(any(c.kind == "python_ast" and not c.passed for c in err_rep.checks))

        warn_rep = verify_response("```python\nx = eval('1 + 1')\n```")
        self.assertTrue(warn_rep.passed)
        self.assertTrue(any(c.kind == "python_security" and c.severity == "warning" for c in warn_rep.checks))
        self.assertLess(warn_rep.score, 1.0)

    def test_json_and_html5_balance(self) -> None:
        self.assertTrue(verify_response('```json\n{"ok": true, "n": 42}\n```').passed)
        self.assertFalse(verify_response('```json\n{"ok": true,}\n```').passed)

        html_ok = verify_response(
            '```html\n<div class="box"><p>Linha 1<br>Linha 2</p><img src=x><input type="text"></div>\n```'
        )
        self.assertTrue(html_ok.passed)

        html_bad = verify_response("```html\n<div><span>Sem fechar</div>\n```")
        self.assertFalse(html_bad.passed)
        self.assertTrue(any(c.kind == "html_balance" and not c.passed for c in html_bad.checks))


class TestMathSandbox(unittest.TestCase):
    def test_security_rejects_injection_attributes_and_dos_exponent(self) -> None:
        with self.assertRaises(ValueError):
            safe_eval_expr("__import__('os').system('echo hi')")
        with self.assertRaises(ValueError):
            safe_eval_expr("x.__class__", {"x": 1.0})
        with self.assertRaises(ValueError):
            safe_eval_expr("2**500")
        with self.assertRaises(ValueError):
            dispatch_math_operation({"op": "eval", "expr": "__import__('os')"})

    def test_precision_calculus_laplace_transfer_fft_and_linear_algebra(self) -> None:
        # Derivada simbólica
        der = dispatch_math_operation({"op": "derivative", "expr": "sin(x^2)", "var": "x", "point": 1.0})
        self.assertAlmostEqual(der["value"], 2.0 * math.cos(1.0), places=6)
        self.assertIn("cos", der["symbolic"])

        # Integral definida
        integ = dispatch_math_operation({"op": "integral", "expr": "3*x^2", "var": "x", "lower": 0, "upper": 2})
        self.assertAlmostEqual(integ["value"], 8.0, places=6)

        # Laplace de exp(-2*t)*sin(3*t) -> 3 / ((s + 2)**2 + 9)
        lap = dispatch_math_operation({"op": "laplace", "expr": "exp(-2*t)*sin(3*t)"})
        self.assertIn("3", lap["result"])
        # Avalia numericamente em s=1 -> 3 / (9 + 9) = 1/6
        import sympy as sp

        s_sym = sp.Symbol("s")
        expr_val = float(sp.sympify(lap["result"]).subs(s_sym, 1).evalf())
        self.assertAlmostEqual(expr_val, 3.0 / 18.0, places=6)

        # Função de transferência Laplace estável: den=[1, 3, 2] -> polos -1 e -2
        tl_ok = dispatch_math_operation({"op": "transfer_laplace", "num": [1], "den": [1, 3, 2]})
        self.assertTrue(tl_ok["bibo_stable"])
        pole_reals = sorted(p["re"] for p in tl_ok["poles"])
        self.assertEqual(pole_reals, [-2.0, -1.0])

        # Função de transferência Laplace instável: den=[1, -1] -> polo +1
        tl_bad = dispatch_math_operation({"op": "transfer_laplace", "num": [1], "den": [1, -1]})
        self.assertFalse(tl_bad["bibo_stable"])

        # Transformada Z estável: den=[1, -0.8] -> polo 0.8 < 1
        tz_ok = dispatch_math_operation({"op": "transfer_z", "num": [1], "den": [1, -0.8]})
        self.assertTrue(tz_ok["bibo_stable"])
        self.assertAlmostEqual(tz_ok["poles"][0]["mag"], 0.8, places=6)

        # FFT detectando pico exato em 50 Hz (fs=1000 Hz, N=200 -> bin 10 = 50 Hz)
        fs = 1000.0
        samples = [math.sin(2.0 * math.pi * 50.0 * i / fs) for i in range(200)]
        fft_res = dispatch_math_operation({"op": "fft", "samples": samples, "sample_rate_hz": fs, "top_k": 3})
        self.assertAlmostEqual(fft_res["dominant_frequencies"][0]["freq_hz"], 50.0, places=4)
        self.assertAlmostEqual(fft_res["dominant_frequencies"][0]["amplitude"], 1.0, places=3)

        # Álgebra linear (det, autovalores e Ax=b)
        la = dispatch_math_operation({"op": "linear_algebra", "matrix": [[4, 1], [2, 3]], "rhs": [1, 2]})
        self.assertAlmostEqual(la["determinant"], 10.0, places=6)
        eigs = sorted(e["re"] for e in la["eigenvalues"])
        self.assertEqual([round(x, 4) for x in eigs], [2.0, 5.0])
        self.assertAlmostEqual(la["solution"][0], 0.1, places=6)
        self.assertAlmostEqual(la["solution"][1], 0.6, places=6)

        # Engenharia Elétrica: circuito trifásico RLC + correção de fator de potência (PRODIST 0.92)
        ec = dispatch_math_operation(
            {"op": "electrical_circuit", "voltage_v": 380, "r_ohm": 12, "l_henry": 0.04, "freq_hz": 60, "phases": 3, "target_pf": 0.92}
        )
        self.assertEqual(ec["phases"], 3)
        self.assertTrue(ec["precision_ok"])
        self.assertLess(ec["verified_error_pct"], 0.01)
        self.assertGreater(ec["pf_correction"]["qc_needed_var"], 0.0)
        self.assertEqual(ec["power"]["nature"], "indutivo")

        # Vibração de motor industrial ISO 20816-3 + rolamento (BPFO + BPFI == n_balls * f_r)
        mv = dispatch_math_operation(
            {
                "op": "motor_vibration",
                "rpm": 1770,
                "rms_mm_s": 3.1,
                "motor_power_kw": 45,
                "support": "rigid",
                "line_freq_hz": 60,
                "bearing": {"n_balls": 9, "ball_dia_mm": 12.7, "pitch_dia_mm": 72.0, "contact_angle_deg": 0},
            }
        )
        self.assertAlmostEqual(mv["shaft_freq_hz"], 29.5, places=4)
        self.assertTrue(mv["iso_20816_3"]["zone"].startswith("C"))
        self.assertTrue(mv["precision_ok"])
        self.assertLess(mv["verified_error_pct"], 0.01)
        self.assertAlmostEqual(mv["diagnostic_frequencies_hz"]["2x_line_electrical"], 120.0, places=4)

        # Honestidade metrológica: Laplace com parâmetro livre retorna None (não finge 0.0) e cancelamento é pego
        lap_param = dispatch_math_operation({"op": "laplace", "expr": "exp(-a*t)"})
        self.assertEqual(lap_param["verification_method"], "symbolic_only")
        self.assertIsNone(lap_param["verified_error_pct"])

        cancel = dispatch_math_operation({"op": "eval", "expr": "(10^16 + 1) - 10^16"})
        self.assertFalse(cancel["precision_ok"])
        self.assertGreater(cancel["verified_error_pct"], 50.0)


class TestBlackboardAndKnowledge(unittest.TestCase):
    def test_fts5_indexing_search_and_token_budgeter(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            skills_dir = root / "skills"
            learned_dir = skills_dir / "learned"
            user_skills = root / "user_skills"
            skills_dir.mkdir()
            learned_dir.mkdir()
            user_skills.mkdir()

            # Cria duas skills longas no domínio math/code
            (skills_dir / "laplace-control.md").write_text(
                "# Controle e Laplace\n\n## Estabilidade BIBO\n" + ("Polos no semiplano esquerdo garantem estabilidade BIBO em Laplace. " * 25),
                encoding="utf-8",
            )
            (skills_dir / "fourier-dsp.md").write_text(
                "# Fourier e FFT\n\n## Amostragem Nyquist\n" + ("Teorema de Nyquist exige frequencia de amostragem maior que 2x a banda do sinal Laplace. " * 25),
                encoding="utf-8",
            )

            cfg = ForgeConfig(
                root_dir=root,
                db_path=root / "data" / "test.db",
                skills_dir=skills_dir,
                learned_skills_dir=learned_dir,
                academic_dir=root / "academic",
                user_skills_dir=user_skills,
            )
            db = BlackboardDB(cfg.db_path)
            kb = KnowledgeBase(db, cfg)

            stats = kb.sync_index_sync()
            self.assertEqual(stats["indexed_files"], 2)
            self.assertGreaterEqual(stats["chunks_written"], 2)

            # Reindex incremental sem modificações pula arquivos
            stats2 = kb.sync_index_sync()
            self.assertEqual(stats2["indexed_files"], 0)
            self.assertEqual(stats2["skipped_files"], 2)

            # Insere lição relevante para testar orçamento composto (skills + lessons)
            db.insert_lesson_sync(
                domain="math",
                title="Verificar polos Laplace",
                pattern="estabilidade laplace",
                lesson="Sempre confira se a parte real de todos os polos da funcao de transferencia e estritamente negativa.",
                status="verified",
                confidence=0.85,
            )

            budget = 250
            bundle = kb.retrieve_sync("estabilidade laplace polos", domain="math", max_tokens=budget)
            self.assertGreaterEqual(len(bundle.skills), 1)
            self.assertGreaterEqual(len(bundle.lessons), 1)
            self.assertLessEqual(bundle.total_tokens_est, budget)


class TestEvolutionEngine(unittest.TestCase):
    def test_ucb1_lesson_gate_dedup_deprecation_and_skill_promotion(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg = ForgeConfig(
                root_dir=root,
                db_path=root / "data" / "evo.db",
                skills_dir=root / "skills",
                learned_skills_dir=root / "skills" / "learned",
                user_skills_dir=root / "user_skills",
            )
            db = BlackboardDB(cfg.db_path)
            evo = EvolutionEngine(db, cfg)

            # Priors cold start (F0.4: full_council desligado por padrão; math usa tool_agent)
            self.assertEqual(evo.select_arm_sync("code"), "coder_verified")
            self.assertEqual(evo.select_arm_sync("math"), "tool_agent")

            # Exploração de braço não testado entre DEFAULT_AUTO_ARMS (single_fast, coder_verified, tool_agent)
            evo.record_outcome_sync("code", "coder_verified", 0.9)
            self.assertEqual(evo.select_arm_sync("code"), "single_fast")
            evo.record_outcome_sync("code", "single_fast", 0.4)
            self.assertEqual(evo.select_arm_sync("code"), "tool_agent")
            evo.record_outcome_sync("code", "tool_agent", 0.6)
            # Todos testados -> escolhe o melhor UCB1 (coder_verified com reward 0.9)
            self.assertEqual(evo.select_arm_sync("code"), "coder_verified")

            # Promotion Gate bloqueia se verified_by_gate=False
            blocked = evo.propose_lesson_sync(
                domain="code",
                title="Não salvar falha",
                pattern="erro",
                lesson="Esta lição não foi verificada pelo gate e deve ser bloqueada.",
                source_session_id="s0",
                verified_by_gate=False,
            )
            self.assertIsNone(blocked)
            self.assertEqual(len(db.list_lessons_sync()), 0)

            # Gate aprovado insere lição
            l1 = evo.propose_lesson_sync(
                domain="code",
                title="Evitar eval em Python",
                pattern="parsing json python",
                lesson="Nunca use eval para interpretar entradas JSON; utilize json.loads ou ast.literal_eval.",
                source_session_id="s1",
                verified_by_gate=True,
            )
            self.assertIsNotNone(l1)
            assert l1 is not None
            lid = int(l1["lesson_id"])

            # Deduplicação Jaccard: texto muito similar reforça a mesma lição sem criar 2ª linha
            l_dup = evo.propose_lesson_sync(
                domain="code",
                title="Evitar eval Python",
                pattern="parsing json",
                lesson="Nunca use eval para interpretar entradas JSON; utilize json.loads ou ast.literal_eval sempre.",
                source_session_id="s2",
                verified_by_gate=True,
            )
            self.assertIsNotNone(l_dup)
            self.assertEqual(len(db.list_lessons_sync()), 1)
            self.assertEqual(l_dup["helpful_count"], 1)  # type: ignore[index]

            # Promoção para .md seguro dentro de skills/learned/
            promoted = evo.promote_lesson_to_skill_sync(lid)
            self.assertIsNotNone(promoted)
            assert promoted is not None
            self.assertEqual(promoted["status"], "promoted")
            skill_path = Path(promoted["promoted_skill_path"])
            self.assertTrue(skill_path.is_file())
            skill_path.relative_to(cfg.learned_skills_dir.resolve())

            # Auto-depreciação após feedbacks negativos em outra lição
            l2 = evo.propose_lesson_sync(
                domain="math",
                title="Regra experimental",
                pattern="matriz singular",
                lesson="Testar determinante antes de resolver sistema linear Ax=b para evitar matriz singular.",
                source_session_id="s3",
                verified_by_gate=True,
            )
            assert l2 is not None
            lid2 = int(l2["lesson_id"])
            after_1_bad = db.update_lesson_feedback_sync(lid2, helpful=False)
            assert after_1_bad is not None
            self.assertNotEqual(after_1_bad["status"], "deprecated")
            after_2_bad = db.update_lesson_feedback_sync(lid2, helpful=False)
            assert after_2_bad is not None
            self.assertEqual(after_2_bad["status"], "deprecated")
            self.assertLess(after_2_bad["confidence"], 0.4)


class TestCouncilOrchestrator(unittest.IsolatedAsyncioTestCase):
    def test_parse_critic_json(self) -> None:
        # JSON cercado
        r1 = parse_critic_json('```json\n{"verdict":"approve","score":0.95,"issues":[],"lesson_title":"T","lesson":"L"}\n```')
        self.assertEqual(r1["verdict"], "approve")
        self.assertAlmostEqual(r1["score"], 0.95)

        # JSON embutido com <think>
        r2 = parse_critic_json(
            '<think>Analisando código passo a passo {chave falsa}...</think>\n'
            'Parecer final: {"verdict": "revise", "score": 0.42, "issues": ["Faltou tratamento de erro"]}'
        )
        self.assertEqual(r2["verdict"], "revise")
        self.assertAlmostEqual(r2["score"], 0.42)
        self.assertEqual(r2["issues"], ["Faltou tratamento de erro"])

        # Malformado -> fallback seguro
        r3 = parse_critic_json("Texto solto indicando erro grave: revise a função.")
        self.assertEqual(r3["verdict"], "revise")
        r4 = parse_critic_json("Tudo excelente e conforme esperado.")
        self.assertEqual(r4["verdict"], "revise")

    async def test_hot_self_correction_rollback_and_lesson_persistence(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg = ForgeConfig(
                root_dir=root,
                db_path=root / "data" / "council.db",
                academic_dir=root / "academic",
                skills_dir=root / "skills",
                learned_skills_dir=root / "skills" / "learned",
                user_skills_dir=root / "user_skills",
                max_repair_cycles=2,
            )
            db = BlackboardDB(cfg.db_path, retain_text=True)
            kb = KnowledgeBase(db, cfg)
            evo = EvolutionEngine(db, cfg)

            client = MagicMock(spec=NovaLLMClient)
            client.list_models = AsyncMock(
                return_value=["qwen2.5:3b", "qwen2.5-coder:7b", "deepseek-r1:8b", "nomic-embed-text:latest"]
            )
            client.aclose = AsyncMock()

            coder_calls = 0

            async def fake_chat_stream(
                model: str,
                messages: List[Dict[str, str]],
                options: Dict[str, Any] | None = None,
                fmt: Any = None,
            ) -> AsyncIterator[Dict[str, Any]]:
                nonlocal coder_calls
                if model == "qwen2.5:3b":
                    txt = "1. Crie função tipada soma(a, b)."
                elif model == "qwen2.5-coder:7b":
                    coder_calls += 1
                    if coder_calls == 1:
                        # Ciclo 1: SyntaxError intencional
                        txt = "```python\ndef soma(a, b:\n    return a + b\n```"
                    else:
                        # Ciclo 2: verifica que recebeu feedback da falha mecânica e corrige
                        last_user = messages[-1]["content"]
                        self.assertIn("Corrija exatamente", last_user)
                        self.assertTrue(any(m.get("role") == "assistant" for m in messages))
                        self.assertIn("SyntaxError", last_user)
                        txt = "```python\ndef soma(a: int, b: int) -> int:\n    return a + b\n```"
                else:
                    # Crítico (deepseek-r1:8b)
                    txt = json.dumps(
                        {
                            "verdict": "approve",
                            "score": 0.94,
                            "issues": [],
                            "lesson_title": "Fechar parênteses em assinaturas Python",
                            "lesson": "Sempre valide a sintaxe e parênteses das definições de função Python antes de finalizar.",
                        }
                    )

                yield {"type": "token", "text": txt}
                yield {
                    "type": "done",
                    "result": ChatResult(
                        content=txt,
                        thinking="",
                        model=model,
                        eval_count=20,
                        tokens_per_sec=40.0,
                        duration_ms=250.0,
                    ),
                }

            client.chat_stream = fake_chat_stream

            orch = CouncilOrchestrator(cfg, db, kb, evo, client)
            events: List[Dict[str, Any]] = []
            async for ev in orch.run_stream("Escreva uma função Python soma(a, b)", strategy="full_council"):
                events.append(ev)

            verifs = [e for e in events if e["type"] == "verification"]
            self.assertEqual(len(verifs), 2)
            self.assertFalse(verifs[0]["passed"])
            self.assertTrue(verifs[1]["passed"])

            lesson_evs = [e for e in events if e["type"] == "lesson_proposed"]
            self.assertEqual(len(lesson_evs), 1)
            self.assertEqual(lesson_evs[0]["lesson"]["status"], "verified")

            done_ev = next(e for e in events if e["type"] == "done")
            self.assertEqual(done_ev["selected_cycle"], 2)
            self.assertTrue(done_ev["mechanical_passed"])
            self.assertIn("def soma(a: int, b: int) -> int:", done_ev["final_answer"])

            # Lição persistida no banco
            lessons = db.list_lessons_sync()
            self.assertEqual(len(lessons), 1)
            self.assertEqual(lessons[0]["status"], "verified")


class TestPluginsIsolationAndRuntimeServer(unittest.TestCase):
    def test_core_does_not_import_plugins_and_works_without_starlette(self) -> None:
        import subprocess
        code = (
            "import sys; sys.modules['starlette'] = None; "
            "import nova_forge, nova_forge.cli, nova_forge.council, nova_forge.local, nova_forge.mcp_server; "
            "assert not any(m == 'plugins' or m.startswith('plugins.') for m in sys.modules), list(sys.modules)"
        )
        r = subprocess.run([sys.executable, "-B", "-c", code], cwd=str(ROOT_DIR), capture_output=True, text=True, timeout=10)
        self.assertEqual(r.returncode, 0, r.stderr)

    @unittest.skipIf(TestClient is None, "extra opcional [web] (starlette) não instalado")
    def test_single_runtime_server_security_and_no_innerhtml(self) -> None:
        self.assertNotIn("innerhtml", UI_HTML.lower())
        app = create_app()
        with TestClient(app, base_url="http://127.0.0.1") as client:
            self.assertEqual(client.get("/").status_code, 200)
            self.assertEqual(client.get("/api/tags", headers={"Host": "evil.com"}).status_code, 403)
            self.assertEqual(client.get("/api/tags", headers={"Origin": "javascript://localhost"}).status_code, 403)
            opt_ok = client.options("/api/tags", headers={"Origin": "http://localhost:3000"})
            self.assertEqual(opt_ok.status_code, 204)
            opt_bad = client.options("/api/tags", headers={"Origin": "http://evil.com"})
            self.assertEqual(opt_bad.status_code, 403)


if __name__ == "__main__":
    unittest.main(verbosity=2)

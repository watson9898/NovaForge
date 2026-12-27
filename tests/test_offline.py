import json
import unittest

import httpx

from nova_forge.council import classify_domain, parse_critic_json
from nova_forge.domain_router import DomainRouter
from nova_forge.llm_client import LocalEngineClient
from nova_forge.verifier import CheckResult, verify_response


class RoutingTests(unittest.TestCase):
    def test_invalid_verdict_never_approves(self):
        for raw in (
            "",
            "{}",
            '{"verdict":"approve"}',
            '{"verdict":"approve","score":NaN,"issues":[]}',
            '{"verdict":"approve","score":1,"issues":42}',
            '{"verdict":"approve","score":1,"issues":[]} {}',
        ):
            with self.subTest(raw=raw):
                self.assertEqual(parse_critic_json(raw)["verdict"], "revise")

    def test_harmless_prose_tail_accepted(self):
        raw = '{"verdict":"approve","score":0.9,"issues":[]}\nEspero ter ajudado.'
        self.assertEqual(parse_critic_json(raw)["verdict"], "approve")

    def test_domains(self):
        for prompt, label in [
            ("Medo de viajar", "general"),
            ("capital da França", "general"),
            ("EDO de segunda ordem", "math"),
            ("C++ moderno", "code"),
            ("SISTEMA OPERACIONAL", "architecture"),
            ("página inicial", "web"),
            ("ler temperatura do ESP32", "architecture"),
            ("estimar média e desvio", "math"),
            ("menu responsivo", "web"),
            ("falha em testes unitários", "code"),
            ("temperatura", "general"),
            ("resistor tensão menu layout", "general"),
            ("dimensionar circuito elétrico RLC", "math"),
        ]:
            with self.subTest(prompt=prompt):
                self.assertEqual(classify_domain(prompt), label)

    def test_custom_training(self):
        router = DomainRouter({"a": ("uva verde",), "b": ("maçã vermelha",)})
        self.assertEqual(router.predict("uma maçã vermelha"), "b")
        self.assertEqual(router.predict("uva maçã"), "general")

    def test_external_check_cannot_validate_empty_answer(self):
        self.assertFalse(verify_response("", [CheckResult("math", True, "ok")]).passed)


class StreamTests(unittest.IsolatedAsyncioTestCase):
    async def test_cpu_profile_dynamic_selection(self):
        def respond(req):
            if req.url.path == "/api/tags":
                return httpx.Response(
                    200,
                    json={"models": [{"name": "nomic-embed-text:latest"}, {"name": "qwen3:4b"}, {"name": "llama3.2:3b"}]},
                )
            opts = json.loads(req.content)["options"]
            self.assertEqual((opts["num_gpu"], opts["num_ctx"], opts["num_thread"]), (0, 2048, 6))
            self.assertEqual(opts["num_predict"], 32)
            return httpx.Response(200, json={"message": {"content": "ok"}, "done": True})

        client = LocalEngineClient("http://127.0.0.1:11434", cpu_only=True)
        async with httpx.AsyncClient(base_url=client.base_url, transport=httpx.MockTransport(respond)) as mock:
            client._client = mock
            # Sem hardcode de qwen2.5:3b: exclui embed e ordena menor porte primeiro
            self.assertEqual(await client.list_models(), ["llama3.2:3b", "qwen3:4b"])
            events = [e async for e in client.chat_stream("llama3.2:3b", [], {"num_predict": 32})]
            self.assertEqual(events[-1]["type"], "done")
            self.assertFalse(events[-1]["result"].truncated)

    async def consume(self, data):
        client = LocalEngineClient()
        async with httpx.AsyncClient(
            base_url=client.base_url,
            transport=httpx.MockTransport(lambda req: httpx.Response(200, text=data)),
        ) as mock:
            client._client = mock
            return [e async for e in client.chat_stream("local", [])]

    async def test_valid_and_truncated(self):
        events = await self.consume('{"message":{"content":"oi"}}\n\n{"done":true}')
        self.assertEqual(events[-1]["result"].content, "oi")
        self.assertFalse(events[-1]["result"].truncated)

        # Truncamento por length retorna parcial explícito (truncated=True) em vez de crash opaco
        trunc = await self.consume('{"message":{"content":"parcial"}}\n{"done":true,"done_reason":"length"}')
        self.assertTrue(trunc[-1]["result"].truncated)
        self.assertEqual(trunc[-1]["result"].done_reason, "length")
        self.assertEqual(trunc[-1]["result"].content, "parcial")

    async def test_reject_bad_streams(self):
        for tail in ("", "{}", "null", '{"done":"true"}', '{"error":"falha"}', 'x\n{"done":true}'):
            with self.subTest(tail=tail), self.assertRaises(RuntimeError):
                await self.consume('{"message":{"content":"parcial"}}\n' + tail)
        with self.assertRaises(RuntimeError):
            await self.consume('{"done":true}')

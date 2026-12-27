"""Transporte direto em processo para o LlamaEngine (zero dependência de Starlette no núcleo)."""

from __future__ import annotations

from contextlib import AsyncExitStack, asynccontextmanager
import json
import time
from typing import Any, AsyncIterator, Dict

import httpx

from . import __version__
from .config import ForgeConfig
from .llm_client import LocalEngineClient
from .proc_lock import async_process_lock
from .runtime.engine import EngineConfig, LlamaEngine, get_system_memory_async
from .runtime.registry import ModelRegistry


def _to_oai_req(entry, body: Dict[str, Any]) -> Dict[str, Any]:
    opts = dict(entry.default_params or {})
    if isinstance(body.get("options"), dict):
        opts.update(body["options"])
    oai: Dict[str, Any] = {
        "model": entry.name,
        "messages": list(body.get("messages") or []),
        "stream": bool(body.get("stream", True)),
    }
    for k in ("temperature", "top_p", "top_k", "min_p", "seed", "stop", "repeat_penalty"):
        if opts.get(k) is not None:
            oai[k] = opts[k]
    if "num_predict" in opts:
        try:
            if int(opts["num_predict"]) > 0:
                oai["max_tokens"] = int(opts["num_predict"])
        except (TypeError, ValueError):
            pass
    if opts.get("think") is False or body.get("think") is False:
        oai["chat_template_kwargs"] = {"enable_thinking": False}
        oai["reasoning_budget"] = 0
    fmt = body.get("format")
    if fmt == "json":
        oai["response_format"] = {"type": "json_object"}
    elif isinstance(fmt, dict):
        oai["response_format"] = {"type": "json_schema", "json_schema": {"name": "response", "schema": fmt}}
    if isinstance(body.get("tools"), list):
        oai["tools"] = body["tools"]
    return oai


class _DirectLlamaStream(httpx.AsyncByteStream):
    def __init__(self, gen: AsyncIterator[bytes]) -> None:
        self._gen = gen

    async def __aiter__(self) -> AsyncIterator[bytes]:
        async for chunk in self._gen:
            yield chunk


class _DirectEngineTransport(httpx.AsyncBaseTransport):
    """Adapta o contrato LocalEngineClient diretamente sobre o processo llama-server local."""

    def __init__(self, registry: ModelRegistry, engine: LlamaEngine) -> None:
        self.reg = registry
        self.eng = engine
        self._http = httpx.AsyncClient(trust_env=False, timeout=httpx.Timeout(180.0, connect=5.0))

    async def aclose(self) -> None:
        await self.eng.unload(force=True)
        await self._http.aclose()

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        path = request.url.path
        if path == "/api/tags":
            self.reg.refresh_if_stale()
            return httpx.Response(200, json={"models": [m.to_ollama_tag() for m in self.reg.list_models()]})
        if path == "/v1/nova/health":
            return httpx.Response(200, json={"version": __version__, "engine": await self.eng.status_async()})
        if path == "/api/unload":
            force = request.url.params.get("force") == "1"
            unloaded = await (self.eng.unload(force=True) if force else self.eng.unload_if_idle())
            return httpx.Response(200, json={"unloaded": unloaded, "memory": await get_system_memory_async(0.0)})

        body = json.loads(request.content.decode("utf-8")) if request.content else {}
        entry = self.reg.resolve(str(body.get("model") or ""))
        if not entry:
            return httpx.Response(404, json={"error": "model not found"})
        req_opts = body.get("options") if isinstance(body.get("options"), dict) else {}
        req_ctx = req_opts.get("num_ctx") if isinstance(req_opts.get("num_ctx"), int) else None

        if path == "/api/embed":
            async with self.eng.acquire(entry, mode="embedding", requested_ctx=req_ctx) as (base, _):
                r = await self._http.post(f"{base}/v1/embeddings", json={"model": entry.name, "input": body.get("input", [])})
                if r.status_code != 200:
                    return httpx.Response(r.status_code, json={"error": r.text})
                items = sorted([x for x in r.json().get("data", []) if "embedding" in x], key=lambda x: int(x.get("index", 0)))
                return httpx.Response(200, json={"model": entry.name, "embeddings": [x["embedding"] for x in items]})

        if path == "/api/chat":
            oai_req = _to_oai_req(entry, body)

            async def _gen() -> AsyncIterator[bytes]:
                started = time.perf_counter_ns()
                eval_count = 0
                pred_ms = 0.0
                finish_reason = "stop"
                try:
                    async with self.eng.acquire(entry, mode="chat", requested_ctx=req_ctx) as (base, load_ns):
                        req_t0 = time.perf_counter()
                        ttft_ms = 0.0
                        async with self._http.stream("POST", f"{base}/v1/chat/completions", json=oai_req) as resp:
                            if resp.status_code != 200:
                                err = (await resp.aread()).decode("utf-8", errors="ignore")
                                yield (json.dumps({"error": err}) + "\n").encode("utf-8")
                                return
                            async for line in resp.aiter_lines():
                                if not line.startswith("data: "):
                                    continue
                                raw = line[6:].strip()
                                if raw == "[DONE]":
                                    break
                                chunk = json.loads(raw)
                                if isinstance(chunk.get("timings"), dict):
                                    pred_ms = float(chunk["timings"].get("predicted_ms") or pred_ms)
                                ch0 = (chunk.get("choices") or [{}])[0]
                                if ch0.get("finish_reason"):
                                    finish_reason = str(ch0["finish_reason"])
                                delta = ch0.get("delta") or {}
                                txt = delta.get("content") or ""
                                thk = delta.get("reasoning_content") or ""
                                if txt or thk:
                                    if eval_count == 0:
                                        ttft_ms = (time.perf_counter() - req_t0) * 1000.0
                                    eval_count += 1
                                    msg: Dict[str, Any] = {"role": "assistant", "content": txt}
                                    if thk:
                                        msg["thinking"] = thk
                                    yield (json.dumps({"model": entry.name, "message": msg, "done": False}) + "\n").encode("utf-8")
                        tps = (eval_count / (pred_ms / 1000.0)) if (eval_count > 0 and pred_ms > 0) else 0.0
                        self.eng.record_metrics(tokens=eval_count, tok_per_sec=tps, ttft_ms=ttft_ms)
                        final = {
                            "model": entry.name,
                            "done": True,
                            "done_reason": finish_reason,
                            "message": {"role": "assistant", "content": ""},
                            "total_duration": time.perf_counter_ns() - started,
                            "load_duration": load_ns,
                            "eval_count": eval_count,
                            "eval_duration": int(pred_ms * 1_000_000),
                        }
                        yield (json.dumps(final) + "\n").encode("utf-8")
                except Exception as exc:
                    yield (json.dumps({"error": str(exc)}) + "\n").encode("utf-8")

            return httpx.Response(200, stream=_DirectLlamaStream(_gen()))

        return httpx.Response(404, json={"error": f"unknown route {path}"})


@asynccontextmanager
async def local_engine(gpu: bool = True, ctx_size: int | None = None, *, use_lock: bool = True):
    target_ctx = ctx_size or ForgeConfig().ctx_size
    async with AsyncExitStack() as stack:
        if use_lock:
            await stack.enter_async_context(async_process_lock("gpu_runtime", timeout=0.0))
        registry = ModelRegistry()
        engine = LlamaEngine(EngineConfig(n_gpu_layers=99 if gpu else 0, ctx_size=target_ctx))
        transport = _DirectEngineTransport(registry, engine)
        client = LocalEngineClient(
            "http://127.0.0.1",
            ttft_timeout_sec=40.0 if gpu else None,
            auto_cpu_fallback=bool(gpu),
        )
        try:
            session = await stack.enter_async_context(
                httpx.AsyncClient(base_url=client.base_url, trust_env=False, transport=transport)
            )
            client._client = session
            yield client, registry, engine
        finally:
            await transport.aclose()

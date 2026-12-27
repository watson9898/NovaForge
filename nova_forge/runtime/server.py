"""Servidor HTTP opcional compatível com Ollama e OpenAI (requer extra `[web]`: starlette + uvicorn)."""

from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
import hmac
import json
import logging
import os
import re
import time
from typing import Any, AsyncIterator, Dict, List, Optional, Tuple
from urllib.parse import urlsplit

import httpx

from . import __version__
from .engine import EngineConfig, LlamaEngine, get_system_memory_async
from .registry import ModelEntry, ModelRegistry

logger = logging.getLogger("nova_forge.runtime.server")

MAX_BODY_BYTES = 4 * 1024 * 1024
LOCAL_HOST_RE = re.compile(r"^(127\.0\.0\.1|localhost|\[::1\])(:\d+)?$", re.IGNORECASE)
DURATION_RE = re.compile(r"^(-?\d+(?:\.\d+)?)(ns|us|ms|s|m|h)?$")
SAFE_HEADER_NAME_RE = re.compile(r"^[A-Za-z0-9_-]{1,64}$")

UI_HTML = (
    "<!doctype html><html lang='pt-BR'><head><meta charset='utf-8'>"
    "<title>NovaForge Runtime</title></head><body>"
    "<main><h1>NovaForge Runtime</h1><p>Servidor HTTP local ativo. Use o terminal NovaForge para chat.</p></main>"
    "</body></html>"
)


@dataclass
class ServerConfig:
    allow_remote: bool = False
    api_key: Optional[str] = None


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def parse_keep_alive(value: Any) -> Optional[float]:
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, str):
        m = DURATION_RE.match(value.strip().lower())
        if not m:
            return None
        num = float(m.group(1))
        if num < 0:
            return -1.0
        mult = {"ns": 1e-9, "us": 1e-6, "ms": 1e-3, "s": 1.0, "m": 60.0, "h": 3600.0}[m.group(2) or "s"]
        return num * mult
    return None


def _extract_num_ctx(options: Any) -> Optional[int]:
    if isinstance(options, dict) and isinstance(options.get("num_ctx"), int) and not isinstance(options["num_ctx"], bool):
        if options["num_ctx"] >= 256:
            return options["num_ctx"]
    return None


def _build_oai_options(options: Any, fmt: Any = None, default_params: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    merged: Dict[str, Any] = {}
    if isinstance(default_params, dict):
        merged.update(default_params)
    if isinstance(options, dict):
        merged.update(options)
    payload: Dict[str, Any] = {}
    for k in (
        "temperature", "top_p", "top_k", "min_p", "seed", "stop",
        "repeat_penalty", "repeat_last_n", "presence_penalty", "frequency_penalty",
        "mirostat", "mirostat_tau", "mirostat_eta",
    ):
        if merged.get(k) is not None:
            payload[k] = merged[k]
    if "num_predict" in merged:
        try:
            if int(merged["num_predict"]) > 0:
                payload["max_tokens"] = int(merged["num_predict"])
        except (TypeError, ValueError):
            pass
    if merged.get("think") is False:
        payload["chat_template_kwargs"] = {"enable_thinking": False}
        payload["reasoning_budget"] = 0
    if fmt == "json":
        payload["response_format"] = {"type": "json_object"}
    elif isinstance(fmt, dict):
        payload["response_format"] = {"type": "json_schema", "json_schema": {"name": "response", "schema": fmt}}
    return payload


def _ollama_messages_to_oai(messages: List[Any]) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    for m in messages:
        if not isinstance(m, dict):
            continue
        item = dict(m)
        if isinstance(item.get("tool_calls"), list):
            norm_tcs = []
            for idx, tc in enumerate(item["tool_calls"]):
                if not isinstance(tc, dict):
                    continue
                fn = tc.get("function") if isinstance(tc.get("function"), dict) else {}
                args = fn.get("arguments", {})
                if not isinstance(args, str):
                    args = json.dumps(args, ensure_ascii=False)
                norm_tcs.append({
                    "id": str(tc.get("id") or f"call_{idx}"),
                    "type": str(tc.get("type") or "function"),
                    "function": {"name": str(fn.get("name") or ""), "arguments": args},
                })
            item["tool_calls"] = norm_tcs
        out.append(item)
    return out


def _oai_tool_calls_to_ollama(tool_calls: List[Any]) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    for idx, tc in enumerate(tool_calls):
        if not isinstance(tc, dict):
            continue
        fn = tc.get("function") if isinstance(tc.get("function"), dict) else {}
        raw_args = fn.get("arguments", {})
        if isinstance(raw_args, dict):
            parsed_args = raw_args
        elif isinstance(raw_args, str):
            raw_s = raw_args.strip()
            if not raw_s:
                parsed_args = {}
            else:
                try:
                    loaded = json.loads(raw_s)
                    parsed_args = loaded if isinstance(loaded, dict) else {"value": loaded}
                except json.JSONDecodeError:
                    parsed_args = {"raw": raw_s}
        else:
            parsed_args = {}
        entry: Dict[str, Any] = {
            "function": {"index": int(tc.get("index", idx)), "name": str(fn.get("name") or ""), "arguments": parsed_args}
        }
        if tc.get("id"):
            entry["id"] = str(tc["id"])
        out.append(entry)
    return out


def _timings_to_ollama(timings: Dict[str, Any], total_ns: int, load_ns: int, usage: Dict[str, Any]) -> Dict[str, Any]:
    prompt_ms = float(timings.get("prompt_ms") or 0.0)
    pred_ms = float(timings.get("predicted_ms") or 0.0)
    eval_count = int(timings.get("predicted_n") or usage.get("completion_tokens") or 0)
    return {
        "total_duration": total_ns,
        "load_duration": load_ns,
        "prompt_eval_count": int(timings.get("prompt_n") or usage.get("prompt_tokens") or 0),
        "prompt_eval_duration": int(prompt_ms * 1_000_000),
        "eval_count": eval_count,
        "eval_duration": int(pred_ms * 1_000_000),
    }


def _is_local_origin(origin: str) -> bool:
    if not origin:
        return True
    try:
        parts = urlsplit(origin)
    except ValueError:
        return False
    if parts.scheme not in ("http", "https"):
        return False
    if parts.username or parts.password or parts.path not in ("", "/") or parts.query or parts.fragment:
        return False
    return bool(parts.netloc and LOCAL_HOST_RE.match(parts.netloc))


def _is_safe_request(request, allow_remote: bool) -> bool:
    if allow_remote:
        return True
    host = request.headers.get("host", "")
    if host and not LOCAL_HOST_RE.match(host):
        return False
    origin = request.headers.get("origin", "")
    return not (origin and not _is_local_origin(origin))


def _check_api_key(request, api_key: Optional[str]) -> bool:
    if not api_key:
        return True
    auth = request.headers.get("authorization", "")
    return auth.lower().startswith("bearer ") and hmac.compare_digest(auth[7:].strip(), api_key)


def _sanitize_allow_headers(requested: str) -> bytes:
    base = ["Content-Type", "Authorization"]
    if requested:
        for h in requested.split(","):
            name = h.strip()
            if SAFE_HEADER_NAME_RE.match(name) and name.lower() not in ("content-type", "authorization"):
                base.append(name)
                if len(base) >= 24:
                    break
    return ", ".join(base).encode("latin1")


class _LocalCORSMiddleware:
    def __init__(self, app, allow_remote: bool = False) -> None:
        self.app = app
        self.allow_remote = allow_remote

    async def __call__(self, scope, receive, send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        headers = dict(scope.get("headers") or [])
        origin = headers.get(b"origin", b"").decode("latin1")
        allowed = bool(origin) and (self.allow_remote or _is_local_origin(origin))
        if scope.get("method") == "OPTIONS":
            if origin and not allowed:
                await send({"type": "http.response.start", "status": 403, "headers": [(b"content-type", b"application/json")]})
                await send({"type": "http.response.body", "body": b'{"error":"forbidden origin"}'})
                return
            resp_headers: List[Tuple[bytes, bytes]] = []
            if allowed:
                req_hdrs = headers.get(b"access-control-request-headers", b"").decode("latin1")
                resp_headers = [
                    (b"access-control-allow-origin", origin.encode("latin1")),
                    (b"vary", b"Origin, Access-Control-Request-Headers"),
                    (b"access-control-allow-methods", b"GET, POST, OPTIONS, HEAD"),
                    (b"access-control-allow-headers", _sanitize_allow_headers(req_hdrs)),
                ]
            await send({"type": "http.response.start", "status": 204, "headers": resp_headers})
            await send({"type": "http.response.body", "body": b""})
            return
        if not allowed:
            await self.app(scope, receive, send)
            return
        cors_headers = [
            (b"access-control-allow-origin", origin.encode("latin1")),
            (b"vary", b"Origin"),
            (b"access-control-allow-methods", b"GET, POST, OPTIONS, HEAD"),
            (b"access-control-allow-headers", b"Content-Type, Authorization"),
        ]

        async def send_with_cors(message) -> None:
            if message["type"] == "http.response.start":
                message = {**message, "headers": list(message.get("headers") or []) + cors_headers}
            await send(message)

        await self.app(scope, receive, send_with_cors)


def create_app(
    registry: ModelRegistry | None = None,
    engine: LlamaEngine | None = None,
    server_config: ServerConfig | None = None,
):
    try:
        from starlette.applications import Starlette
        from starlette.requests import Request
        from starlette.responses import HTMLResponse, JSONResponse, PlainTextResponse, Response, StreamingResponse
        from starlette.routing import Route
    except ImportError as exc:
        raise RuntimeError("Servidor HTTP requer extra [web]: pip install -e '.[web]'") from exc

    reg = registry or ModelRegistry()
    eng = engine or LlamaEngine(EngineConfig())
    scfg = server_config or ServerConfig(
        allow_remote=os.environ.get("NOVA_ALLOW_REMOTE", "0") == "1",
        api_key=os.environ.get("NOVA_API_KEY") or None,
    )
    stop_event = asyncio.Event()
    holder: Dict[str, httpx.AsyncClient] = {}

    async def _read_json_dict(request: Request) -> Tuple[Optional[Dict[str, Any]], Optional[Any]]:
        cl = request.headers.get("content-length")
        if cl is not None:
            try:
                if int(cl) > MAX_BODY_BYTES:
                    return None, JSONResponse({"error": "payload too large"}, status_code=413)
            except ValueError:
                return None, JSONResponse({"error": "invalid content-length"}, status_code=400)
        chunks: List[bytes] = []
        total = 0
        async for chunk in request.stream():
            total += len(chunk)
            if total > MAX_BODY_BYTES:
                return None, JSONResponse({"error": "payload too large"}, status_code=413)
            chunks.append(chunk)
        raw = b"".join(chunks)
        if not raw:
            return {}, None
        try:
            data = json.loads(raw)
        except json.JSONDecodeError:
            return None, JSONResponse({"error": "invalid JSON body"}, status_code=400)
        if not isinstance(data, dict):
            return None, JSONResponse({"error": "JSON body must be an object"}, status_code=400)
        return data, None

    async def _watchdog() -> None:
        while not stop_event.is_set():
            try:
                await eng.check_idle_and_pressure()
            except Exception:
                pass
            try:
                await asyncio.wait_for(stop_event.wait(), timeout=10.0)
            except asyncio.TimeoutError:
                pass

    @asynccontextmanager
    async def lifespan(_app):
        holder["client"] = httpx.AsyncClient(trust_env=False, timeout=httpx.Timeout(180.0, connect=5.0))
        task = asyncio.create_task(_watchdog())
        try:
            yield
        finally:
            stop_event.set()
            task.cancel()
            try:
                await task
            except asyncio.CancelledError:
                pass
            await eng.unload(force=True)
            await holder["client"].aclose()

    def _guard(request: Request, require_auth: bool = True):
        if not _is_safe_request(request, scfg.allow_remote):
            return JSONResponse({"error": "forbidden host/origin"}, status_code=403)
        if require_auth and not _check_api_key(request, scfg.api_key):
            return JSONResponse({"error": "unauthorized"}, status_code=401)
        return None

    async def root(request: Request):
        return Response(status_code=200) if request.method == "HEAD" else PlainTextResponse(f"NovaLLM {__version__} is running (Ollama & OpenAI compatible)")

    async def ui_page(request: Request):
        return err if (err := _guard(request, require_auth=False)) else HTMLResponse(UI_HTML)

    async def api_version(request: Request):
        return err if (err := _guard(request)) else JSONResponse({"version": f"0.12.0-nova-{__version__}"})

    async def api_tags(request: Request):
        if err := _guard(request):
            return err
        reg.refresh_if_stale()
        return JSONResponse({"models": [m.to_ollama_tag() for m in reg.list_models()]})

    async def api_ps(request: Request):
        if err := _guard(request):
            return err
        m = eng.loaded_model
        if not m:
            return JSONResponse({"models": []})
        return JSONResponse({"models": [{
            "name": m.name, "model": m.name, "size": m.size_bytes, "digest": m.digest.replace("sha256:", ""),
            "details": {"format": "gguf", "family": m.family, "parameter_size": m.parameter_size, "quantization_level": m.quantization_level},
            "expires_at": eng.expires_at_iso(), "size_vram": eng.estimated_vram_bytes(), "context_length": eng.active_ctx,
        }]})

    async def api_show(request: Request):
        if err := _guard(request):
            return err
        body, err = await _read_json_dict(request)
        if err:
            return err
        name = str(body.get("model") or body.get("name") or "")
        entry = reg.resolve(name)
        if not entry:
            return JSONResponse({"error": f"model '{name}' not found"}, status_code=404)
        return JSONResponse({
            "modelfile": f"FROM {entry.name}\n",
            "parameters": "\n".join(f"{k} {v}" for k, v in entry.default_params.items()),
            "template": entry.template or "{{ .Prompt }}",
            "system": entry.system,
            "details": {"format": "gguf", "family": entry.family, "families": [entry.family], "parameter_size": entry.parameter_size, "quantization_level": entry.quantization_level},
            "model_info": entry.to_model_info(),
        })

    async def _empty_lifecycle(entry: ModelEntry, ka: Optional[float], req_ctx: Optional[int], is_chat: bool):
        started = time.perf_counter_ns()
        load_ns, reason = 0, "unload"
        try:
            if ka == 0:
                await eng.unload_if_idle()
            else:
                load_ns = await eng.preload(entry, mode="chat", keep_alive=ka, requested_ctx=req_ctx)
                reason = "load"
        except (RuntimeError, TimeoutError) as exc:
            return JSONResponse({"error": str(exc)}, status_code=503)
        out: Dict[str, Any] = {"model": entry.name, "created_at": _now_iso(), "done": True, "done_reason": reason, "total_duration": time.perf_counter_ns() - started, "load_duration": load_ns}
        out["message" if is_chat else "response"] = {"role": "assistant", "content": ""} if is_chat else ""
        return JSONResponse(out)

    async def _run_chat_or_gen(request: Request, is_chat: bool):
        if err := _guard(request):
            return err
        body, err = await _read_json_dict(request)
        if err:
            return err
        name = str(body.get("model") or "")
        entry = reg.resolve(name)
        if not entry:
            return JSONResponse({"error": f"model '{name}' not found"}, status_code=404)
        ka = parse_keep_alive(body.get("keep_alive"))
        stream = bool(body.get("stream", True))
        req_opts = body.get("options") or {}
        req_ctx = _extract_num_ctx(req_opts)
        oai_opts = _build_oai_options(req_opts, body.get("format"), entry.default_params)

        if is_chat:
            msgs_raw = body.get("messages")
            if msgs_raw is None or (isinstance(msgs_raw, list) and len(msgs_raw) == 0):
                return await _empty_lifecycle(entry, ka, req_ctx, True)
            if not isinstance(msgs_raw, list):
                return JSONResponse({"error": "messages must be a list"}, status_code=400)
            messages = _ollama_messages_to_oai(msgs_raw)
            if entry.system and not any(m.get("role") == "system" for m in messages):
                messages.insert(0, {"role": "system", "content": entry.system})
        else:
            prompt = str(body.get("prompt") or "")
            if not prompt:
                return await _empty_lifecycle(entry, ka, req_ctx, False)
            messages = ([{"role": "system", "content": str(body.get("system") or entry.system)}] if (body.get("system") or entry.system) else []) + [{"role": "user", "content": prompt}]

        oai_req: Dict[str, Any] = {"model": entry.name, "messages": messages, "stream": stream, **oai_opts}
        if body.get("think") is False:
            oai_req["chat_template_kwargs"] = {"enable_thinking": False}
            oai_req["reasoning_budget"] = 0
        if is_chat and isinstance(body.get("tools"), list):
            oai_req["tools"] = body["tools"]
        if is_chat and "tool_choice" in body:
            oai_req["tool_choice"] = body["tool_choice"]
        started = time.perf_counter_ns()

        if not stream:
            try:
                async with eng.acquire(entry, mode="chat", keep_alive=ka, requested_ctx=req_ctx) as (base, load_ns):
                    r = await holder["client"].post(f"{base}/v1/chat/completions", json=oai_req)
                    if r.status_code != 200:
                        return JSONResponse({"error": r.text}, status_code=r.status_code)
                    data = r.json()
            except (RuntimeError, TimeoutError) as exc:
                return JSONResponse({"error": str(exc)}, status_code=503)
            except (httpx.HTTPError, json.JSONDecodeError, KeyError, IndexError) as exc:
                return JSONResponse({"error": f"backend error: {exc}"}, status_code=502)
            if ka == 0:
                await eng.unload_if_idle()
            ch0 = (data.get("choices") or [{}])[0]
            msg = ch0.get("message") or {}
            timings = data.get("timings") or {}
            meta = _timings_to_ollama(timings, time.perf_counter_ns() - started, load_ns, data.get("usage") or {})
            eng.record_metrics(tokens=meta["eval_count"], tok_per_sec=float(timings.get("predicted_per_second") or 0.0))
            payload: Dict[str, Any] = {"model": entry.name, "created_at": _now_iso(), "done": True, "done_reason": ch0.get("finish_reason") or "stop", **meta}
            if is_chat:
                out_m: Dict[str, Any] = {"role": "assistant", "content": msg.get("content") or ""}
                if msg.get("reasoning_content"):
                    out_m["thinking"] = msg["reasoning_content"]
                if msg.get("tool_calls"):
                    out_m["tool_calls"] = _oai_tool_calls_to_ollama(msg["tool_calls"])
                payload["message"] = out_m
            else:
                payload["response"] = msg.get("content") or ""
            return JSONResponse(payload)

        async def _stream() -> AsyncIterator[bytes]:
            eval_count, last_timings, finish_reason, load_ns, ttft_ms = 0, {}, "stop", 0, 0.0
            tc_acc: Dict[int, Dict[str, Any]] = {}
            try:
                async with eng.acquire(entry, mode="chat", keep_alive=ka, requested_ctx=req_ctx) as (base, load_ns):
                    req_t0 = time.perf_counter()
                    async with holder["client"].stream("POST", f"{base}/v1/chat/completions", json=oai_req) as resp:
                        if resp.status_code != 200:
                            yield (json.dumps({"error": (await resp.aread()).decode("utf-8", errors="ignore")}) + "\n").encode("utf-8")
                            return
                        async for line in resp.aiter_lines():
                            if await request.is_disconnected() or not line.startswith("data: "):
                                continue
                            raw = line[6:].strip()
                            if raw == "[DONE]":
                                break
                            chunk = json.loads(raw)
                            if isinstance(chunk.get("timings"), dict):
                                last_timings = chunk["timings"]
                            ch0 = (chunk.get("choices") or [{}])[0]
                            if ch0.get("finish_reason"):
                                finish_reason = str(ch0["finish_reason"])
                            delta = ch0.get("delta") or {}
                            if is_chat and isinstance(delta.get("tool_calls"), list):
                                for tc_d in delta["tool_calls"]:
                                    idx = int(tc_d.get("index", 0))
                                    slot = tc_acc.setdefault(idx, {"index": idx, "id": "", "type": "function", "function": {"name": "", "arguments": ""}})
                                    if tc_d.get("id"):
                                        slot["id"] = str(tc_d["id"])
                                    fn_d = tc_d.get("function") or {}
                                    slot["function"]["name"] += str(fn_d.get("name") or "")
                                    slot["function"]["arguments"] += str(fn_d.get("arguments") or "")
                            text, thinking = delta.get("content") or "", delta.get("reasoning_content") or ""
                            if text or thinking:
                                if eval_count == 0:
                                    ttft_ms = (time.perf_counter() - req_t0) * 1000.0
                                eval_count += 1
                                out: Dict[str, Any] = {"model": entry.name, "created_at": _now_iso(), "done": False}
                                if is_chat:
                                    m_o: Dict[str, Any] = {"role": "assistant", "content": text}
                                    if thinking:
                                        m_o["thinking"] = thinking
                                    out["message"] = m_o
                                else:
                                    out["response"] = text
                                yield (json.dumps(out) + "\n").encode("utf-8")
            except (RuntimeError, TimeoutError, httpx.HTTPError, json.JSONDecodeError) as exc:
                yield (json.dumps({"error": str(exc)}) + "\n").encode("utf-8")
                return
            if ka == 0:
                await eng.unload_if_idle()
            if is_chat and tc_acc:
                ordered = [tc_acc[k] for k in sorted(tc_acc)]
                yield (json.dumps({"model": entry.name, "created_at": _now_iso(), "message": {"role": "assistant", "content": "", "tool_calls": _oai_tool_calls_to_ollama(ordered)}, "done": False}) + "\n").encode("utf-8")
            meta = _timings_to_ollama(last_timings, time.perf_counter_ns() - started, load_ns, {"completion_tokens": eval_count})
            tps = float(last_timings.get("predicted_per_second") or 0.0)
            eng.record_metrics(tokens=meta["eval_count"], tok_per_sec=tps, ttft_ms=ttft_ms)
            final: Dict[str, Any] = {"model": entry.name, "created_at": _now_iso(), "done": True, "done_reason": finish_reason, **meta}
            final["message" if is_chat else "response"] = {"role": "assistant", "content": ""} if is_chat else ""
            yield (json.dumps(final) + "\n").encode("utf-8")

        return StreamingResponse(_stream(), media_type="application/x-ndjson")

    async def api_chat(request: Request):
        return await _run_chat_or_gen(request, True)

    async def api_generate(request: Request):
        return await _run_chat_or_gen(request, False)

    async def _run_embeddings(request: Request, legacy: bool):
        if err := _guard(request):
            return err
        body, err = await _read_json_dict(request)
        if err:
            return err
        entry = reg.resolve(str(body.get("model") or ""))
        if not entry:
            return JSONResponse({"error": "model not found"}, status_code=404)
        inp = body.get("prompt") if legacy and "prompt" in body else body.get("input")
        if not isinstance(inp, (str, list)):
            return JSONResponse({"error": "input must be a string or list"}, status_code=400)
        ka = parse_keep_alive(body.get("keep_alive"))
        started = time.perf_counter_ns()
        try:
            async with eng.acquire(entry, mode="embedding", keep_alive=ka, requested_ctx=_extract_num_ctx(body.get("options"))) as (base, load_ns):
                r = await holder["client"].post(f"{base}/v1/embeddings", json={"model": entry.name, "input": inp})
                if r.status_code != 200:
                    return JSONResponse({"error": r.text}, status_code=r.status_code)
                data = r.json()
        except (RuntimeError, TimeoutError) as exc:
            return JSONResponse({"error": str(exc)}, status_code=503)
        except (httpx.HTTPError, json.JSONDecodeError) as exc:
            return JSONResponse({"error": str(exc)}, status_code=502)
        if ka == 0:
            await eng.unload_if_idle()
        items = sorted([x for x in data.get("data", []) if isinstance(x, dict) and "embedding" in x], key=lambda x: int(x.get("index", 0)))
        embs = [x["embedding"] for x in items]
        if legacy:
            return JSONResponse({"embedding": embs[0] if embs else []})
        return JSONResponse({"model": entry.name, "embeddings": embs, "total_duration": time.perf_counter_ns() - started, "load_duration": load_ns})

    async def api_embed(request: Request):
        return await _run_embeddings(request, False)

    async def api_embeddings_legacy(request: Request):
        return await _run_embeddings(request, True)

    async def oai_models(request: Request):
        if err := _guard(request):
            return err
        reg.refresh_if_stale()
        return JSONResponse({"object": "list", "data": [{"id": m.name, "object": "model", "created": int(time.time()), "owned_by": "novallm"} for m in reg.list_models()]})

    async def oai_model_detail(request: Request):
        if err := _guard(request):
            return err
        mid = request.path_params.get("model_id", "")
        entry = reg.resolve(mid)
        return JSONResponse({"id": entry.name, "object": "model", "created": int(time.time()), "owned_by": "novallm"}) if entry else JSONResponse({"error": "not found"}, status_code=404)

    async def _oai_proxy(request: Request, backend_path: str, mode: str = "chat"):
        if err := _guard(request):
            return err
        body, err = await _read_json_dict(request)
        if err:
            return err
        entry = reg.resolve(str(body.get("model") or ""))
        if not entry:
            return JSONResponse({"error": "model not found"}, status_code=404)
        try:
            async with eng.acquire(entry, mode=mode) as (base, _):
                r = await holder["client"].post(f"{base}{backend_path}", json=body)
                return JSONResponse(r.json(), status_code=r.status_code)
        except (RuntimeError, TimeoutError) as exc:
            return JSONResponse({"error": str(exc)}, status_code=503)
        except (httpx.HTTPError, json.JSONDecodeError) as exc:
            return JSONResponse({"error": str(exc)}, status_code=502)

    async def oai_chat(request: Request):
        return await _oai_proxy(request, "/v1/chat/completions", "chat")

    async def oai_embeddings(request: Request):
        return await _oai_proxy(request, "/v1/embeddings", "embedding")

    async def nova_health(request: Request):
        if err := _guard(request):
            return err
        reg.refresh_if_stale()
        return JSONResponse({"version": __version__, "models_count": len(reg.list_models()), "ollama_dir": str(reg.ollama_dir), "local_models_dir": str(reg.local_models_dir), "engine": await eng.status_async()})

    async def nova_unload(request: Request):
        if err := _guard(request):
            return err
        if request.query_params.get("force") != "1":
            was_active = eng.is_running or eng.is_busy
            unloaded = await eng.unload_if_idle()
            if was_active and not unloaded:
                return JSONResponse({"unloaded": False, "error": "engine busy"}, status_code=409)
        else:
            unloaded = await eng.unload(force=True)
        return JSONResponse({"unloaded": unloaded, "memory": await get_system_memory_async(cache_ttl=0.0)})

    app = Starlette(
        routes=[
            Route("/", root, methods=["GET", "HEAD"]),
            Route("/ui", ui_page, methods=["GET"]),
            Route("/api/version", api_version, methods=["GET"]),
            Route("/api/tags", api_tags, methods=["GET"]),
            Route("/api/ps", api_ps, methods=["GET"]),
            Route("/api/show", api_show, methods=["POST"]),
            Route("/api/generate", api_generate, methods=["POST"]),
            Route("/api/chat", api_chat, methods=["POST"]),
            Route("/api/embed", api_embed, methods=["POST"]),
            Route("/api/embeddings", api_embeddings_legacy, methods=["POST"]),
            Route("/api/unload", nova_unload, methods=["POST"]),
            Route("/v1/models", oai_models, methods=["GET"]),
            Route("/v1/models/{model_id:path}", oai_model_detail, methods=["GET"]),
            Route("/v1/chat/completions", oai_chat, methods=["POST"]),
            Route("/v1/embeddings", oai_embeddings, methods=["POST"]),
            Route("/v1/nova/health", nova_health, methods=["GET"]),
            Route("/v1/nova/unload", nova_unload, methods=["POST"]),
        ],
        lifespan=lifespan,
    )
    app.add_middleware(_LocalCORSMiddleware, allow_remote=scfg.allow_remote)
    return app

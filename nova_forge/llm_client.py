"""Cliente HTTP assíncrono leve para o motor local com TTFT watchdog e failover automático para CPU."""

from __future__ import annotations

import asyncio
import json
import os
import re
import time
from dataclasses import dataclass, field
from typing import Any, AsyncIterator, Dict, List, Optional

import httpx

_SIZE_HINT_RE = re.compile(r"(\d+(?:\.\d+)?)\s*b\b", re.IGNORECASE)
_EMBED_HINTS = ("embed", "bge-", "rerank")


def is_generative_model(name: str) -> bool:
    low = name.lower()
    return not any(h in low for h in _EMBED_HINTS)


def _model_size_hint(name: str) -> float:
    low = name.lower()
    if "fast" in low or "mini" in low or "tiny" in low:
        return 2.0
    m = _SIZE_HINT_RE.search(low)
    if m:
        try:
            return float(m.group(1))
        except ValueError:
            pass
    return 99.0


@dataclass
class ChatResult:
    content: str
    thinking: str
    model: str
    eval_count: int
    tokens_per_sec: float
    duration_ms: float
    done_reason: str = "stop"
    truncated: bool = False
    cpu_fallback_used: bool = False
    tool_calls: List[Dict[str, Any]] = field(default_factory=list)


class LocalEngineClient:
    """Conversa com o motor local (in-process ASGI ou HTTP loopback) com watchdog de primeiro token."""

    def __init__(
        self,
        base_url: str = "http://127.0.0.1:11435",
        api_key: str = "",
        *,
        cpu_only: bool = False,
        ttft_timeout_sec: Optional[float] = None,
        auto_cpu_fallback: bool = False,
    ) -> None:
        self.cpu_only = cpu_only
        self.ttft_timeout_sec = ttft_timeout_sec
        self.auto_cpu_fallback = auto_cpu_fallback
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key.strip()
        self._client: Optional[httpx.AsyncClient] = None

    def _headers(self) -> Dict[str, str]:
        return {"Authorization": f"Bearer {self.api_key}"} if self.api_key else {}

    def _get_client(self) -> httpx.AsyncClient:
        if self._client is None or self._client.is_closed:
            self._client = httpx.AsyncClient(
                base_url=self.base_url,
                trust_env=False,
                headers=self._headers(),
                timeout=httpx.Timeout(240.0, connect=4.0),
                limits=httpx.Limits(max_connections=8, max_keepalive_connections=4),
            )
        return self._client

    async def aclose(self) -> None:
        if self._client is not None and not self._client.is_closed:
            await self._client.aclose()
            self._client = None

    async def list_models(self) -> List[str]:
        r = await self._get_client().get("/api/tags", timeout=4.0)
        r.raise_for_status()
        raw_models = [
            str(m["name"])
            for m in (r.json().get("models") or [])
            if isinstance(m, dict) and m.get("name")
        ]
        if self.cpu_only:
            gen = [m for m in raw_models if is_generative_model(m)]
            gen.sort(key=lambda n: (_model_size_hint(n), n))
            return gen
        return raw_models

    async def health(self) -> Dict[str, Any]:
        r = await self._get_client().get("/v1/nova/health", timeout=4.0)
        r.raise_for_status()
        return r.json()

    async def unload(self, force: bool = False) -> Dict[str, Any]:
        suffix = "?force=1" if force else ""
        r = await self._get_client().post(f"/api/unload{suffix}", timeout=10.0)
        return {"status_code": r.status_code, "body": r.json() if r.content else {}}

    async def embed(self, model: str, texts: List[str]) -> List[List[float]]:
        r = await self._get_client().post(
            "/api/embed",
            json={"model": model, "input": texts, "options": {"num_gpu": 0, "num_thread": 4, "num_ctx": 2048}},
            timeout=60.0,
        )
        r.raise_for_status()
        data = r.json()
        return [list(v) for v in (data.get("embeddings") or []) if isinstance(v, list)]

    async def _stream_once(
        self,
        model: str,
        messages: List[Dict[str, Any]],
        options: Optional[Dict[str, Any]],
        fmt: Any,
        tools: Optional[List[Dict[str, Any]]],
        *,
        force_cpu: bool = False,
        ttft_timeout: Optional[float] = None,
    ) -> AsyncIterator[Dict[str, Any]]:
        payload: Dict[str, Any] = {
            "model": model,
            "messages": messages,
            "stream": True,
        }
        if options:
            payload["options"] = dict(options)
        if self.cpu_only or force_cpu:
            n_thr = max(2, min(8, (os.cpu_count() or 12) // 2))
            payload["options"] = {**(options or {}), "num_gpu": 0, "num_ctx": 2048, "num_thread": n_thr}
        if fmt is not None:
            payload["format"] = fmt
        if tools:
            payload["tools"] = tools

        t0 = time.perf_counter()
        content_parts: List[str] = []
        think_parts: List[str] = []
        tool_calls: List[Dict[str, Any]] = []
        eval_count = 0
        eval_duration_ns = 0
        done_reason = "stop"
        got_first_event = False

        stream_cm = self._get_client().stream("POST", "/api/chat", json=payload)
        if ttft_timeout and ttft_timeout > 0:
            resp = await asyncio.wait_for(stream_cm.__aenter__(), timeout=ttft_timeout)
        else:
            resp = await stream_cm.__aenter__()
        try:
            if resp.status_code != 200:
                err_txt = (await resp.aread()).decode("utf-8", errors="ignore")
                raise RuntimeError(f"Motor local HTTP {resp.status_code}: {err_txt[:300]}")
            aiter = resp.aiter_lines().__aiter__()
            while True:
                try:
                    if not got_first_event and ttft_timeout and ttft_timeout > 0:
                        rem = max(0.01, ttft_timeout - (time.perf_counter() - t0))
                        line = await asyncio.wait_for(aiter.__anext__(), timeout=rem)
                    else:
                        line = await aiter.__anext__()
                except StopAsyncIteration:
                    raise RuntimeError("Fluxo do motor local interrompido antes do evento final.")
                if not line.strip():
                    continue
                got_first_event = True
                try:
                    obj = json.loads(line)
                except json.JSONDecodeError as exc:
                    raise RuntimeError("Motor local enviou JSON inválido durante a geração.") from exc
                if not isinstance(obj, dict):
                    raise RuntimeError("Evento inválido no fluxo do motor local.")
                if obj.get("error"):
                    raise RuntimeError(str(obj["error"]))
                msg = obj.get("message", {})
                if not isinstance(msg, dict) or not isinstance(obj.get("done", False), bool):
                    raise RuntimeError("Formato de mensagem inválido.")
                think_chunk = msg.get("thinking") or ""
                if think_chunk:
                    think_parts.append(think_chunk)
                    yield {"type": "thinking", "text": think_chunk}
                text_chunk = msg.get("content") or ""
                if text_chunk:
                    content_parts.append(text_chunk)
                    yield {"type": "token", "text": text_chunk}
                if isinstance(msg.get("tool_calls"), list):
                    tool_calls.extend(tc for tc in msg["tool_calls"] if isinstance(tc, dict))
                if obj.get("done"):
                    eval_count = int(obj.get("eval_count") or len(content_parts))
                    eval_duration_ns = int(obj.get("eval_duration") or 0)
                    done_reason = str(obj.get("done_reason") or "stop")
                    break
        finally:
            await stream_cm.__aexit__(None, None, None)

        joined = "".join(content_parts).strip()
        joined_think = "".join(think_parts).strip()
        if not joined and not tool_calls:
            if joined_think and done_reason == "length":
                joined = "[Geração interrompida durante o raciocínio interno (limite de tokens atingido antes da resposta final).]"
            else:
                raise RuntimeError("Motor local terminou sem resposta textual.")
        if done_reason not in ("stop", "length", "tool_calls"):
            raise RuntimeError(f"Resposta encerrada com motivo inesperado ({done_reason}).")

        truncated = done_reason == "length"
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        tps = round(eval_count / (eval_duration_ns / 1e9), 2) if (eval_count > 0 and eval_duration_ns > 0) else 0.0
        yield {
            "type": "done",
            "result": ChatResult(
                content=joined,
                thinking="".join(think_parts).strip(),
                model=model,
                eval_count=eval_count,
                tokens_per_sec=tps,
                duration_ms=round(elapsed_ms, 1),
                done_reason=done_reason,
                truncated=truncated,
                cpu_fallback_used=force_cpu,
                tool_calls=tool_calls,
            ),
        }

    async def chat_stream(
        self,
        model: str,
        messages: List[Dict[str, Any]],
        options: Optional[Dict[str, Any]] = None,
        fmt: Any = None,
        tools: Optional[List[Dict[str, Any]]] = None,
    ) -> AsyncIterator[Dict[str, Any]]:
        """Transmite eventos de /api/chat com failover automático para CPU se a GPU travar no cold load."""
        can_fallback = self.auto_cpu_fallback and not self.cpu_only and bool(self.ttft_timeout_sec)
        try:
            async for ev in self._stream_once(
                model,
                messages,
                options,
                fmt,
                tools,
                force_cpu=False,
                ttft_timeout=self.ttft_timeout_sec,
            ):
                yield ev
            return
        except asyncio.TimeoutError:
            if not can_fallback:
                raise RuntimeError(
                    f"Timeout aguardando primeiro token ({self.ttft_timeout_sec}s) em '{model}'."
                ) from None
            yield {
                "type": "fallback",
                "model": model,
                "reason": "ttft_timeout_cpu_retry",
            }
        async for ev in self._stream_once(
            model,
            messages,
            options,
            fmt,
            tools,
            force_cpu=True,
            ttft_timeout=None,
        ):
            yield ev


NovaLLMClient = LocalEngineClient

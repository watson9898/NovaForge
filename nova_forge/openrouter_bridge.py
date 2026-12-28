"""Ponte híbrida opcional Local + OpenRouter (inspirado em locallama-mcp).

100% offline por padrão: só acessa o OpenRouter quando o usuário pede explicitamente
(`/nuvem <pergunta>`) e `OPENROUTER_API_KEY` está configurada no ambiente.
"""

from __future__ import annotations

import os
from typing import Any, Dict, Optional

import httpx

DEFAULT_OPENROUTER_MODEL = "qwen/qwen-2.5-72b-instruct:free"


async def ask_openrouter_async(
    prompt: str,
    *,
    model: Optional[str] = None,
    api_key: Optional[str] = None,
    system_prompt: str = "Responda em português de forma clara, técnica e objetiva.",
    timeout_sec: float = 45.0,
) -> Dict[str, Any]:
    key = (api_key or os.environ.get("OPENROUTER_API_KEY") or "").strip()
    if not key:
        raise RuntimeError(
            "OPENROUTER_API_KEY não configurada. Defina a variável de ambiente para usar o modo híbrido /nuvem."
        )
    chosen_model = (model or os.environ.get("NOVA_OPENROUTER_MODEL") or DEFAULT_OPENROUTER_MODEL).strip()
    payload = {
        "model": chosen_model,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": prompt},
        ],
        "temperature": 0.2,
    }
    headers = {
        "Authorization": f"Bearer {key}",
        "Content-Type": "application/json",
        "HTTP-Referer": "https://novaforge.local",
        "X-Title": "NovaForge 5.1",
    }
    async with httpx.AsyncClient(timeout=timeout_sec) as client:
        r = await client.post("https://openrouter.ai/api/v1/chat/completions", json=payload, headers=headers)
        r.raise_for_status()
        data = r.json()
    content = str(((data.get("choices") or [{}])[0].get("message") or {}).get("content") or "").strip()
    return {"model": chosen_model, "content": content, "usage": data.get("usage") or {}}

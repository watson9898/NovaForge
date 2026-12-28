"""Ponte Opcional para Micro-Roteadores Semânticos ONNX INT8 na CPU (0 MB de VRAM).

Permite plugar micro-modelos multilíngues (PT/EN) de ~60–70 MB encontrados no Hugging Face
(ex.: `scombat/s1d1-router-6src-tiny-onnx-int8` ou `jmrenouard/microllm-multilingual-minilm-int8`)
rodando em < 15 ms no Core i5 enquanto os 4 GB de VRAM ficam 100% livres para o modelo generativo.

Quando `onnxruntime` ou os pesos locais não estão instalados, degrada de forma 100% silenciosa e
transparente para o núcleo determinístico + `OwnIntelligenceCore`.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

from .config import local_data

RECOMMENDED_ONNX_ROUTERS: tuple[dict[str, Any], ...] = (
    {
        "repo_id": "scombat/s1d1-router-6src-tiny-onnx-int8",
        "license": "Apache-2.0",
        "size_mb": 61,
        "target_cpu_ms": 12,
        "role": "Roteamento multilíngue (complexidade + needs_tools) em CPU INT8",
    },
    {
        "repo_id": "jmrenouard/microllm-multilingual-minilm-int8",
        "license": "MIT/Apache-2.0",
        "size_mb": 68.5,
        "target_cpu_ms": 7.5,
        "role": "Triagem NLI zero-shot EN/PT/ES/FR em CPU INT8",
    },
)


def default_onnx_router_dir() -> Path:
    env_dir = os.environ.get("NOVA_ONNX_ROUTER_DIR", "").strip()
    if env_dir:
        return Path(env_dir).expanduser()
    return local_data() / "onnx_router"


def detect_onnx_router_status(router_dir: Path | None = None) -> dict[str, Any]:
    """Informa de forma sanitizada (sem expor caminhos pessoais) se o roteador ONNX CPU está pronto."""
    try:
        import onnxruntime  # noqa: F401
        ort_ok = True
    except ImportError:
        ort_ok = False

    try:
        import tokenizers  # noqa: F401
        tok_ok = True
    except ImportError:
        tok_ok = False

    base = router_dir or default_onnx_router_dir()
    model_files = list(base.glob("*.onnx")) if base.is_dir() else []
    tok_exists = (base / "tokenizer.json").is_file() if base.is_dir() else False

    ready = ort_ok and tok_ok and bool(model_files) and tok_exists
    return {
        "onnxruntime_installed": ort_ok,
        "tokenizers_installed": tok_ok,
        "model_present": bool(model_files),
        "ready": ready,
        "recommended_models": [m["repo_id"] for m in RECOMMENDED_ONNX_ROUTERS],
    }


class OptionalOnnxRouter:
    """Wrapper lazy para inferência CPU INT8 de triagem `needs_tools` quando o modelo local existir."""

    def __init__(self, router_dir: Path | None = None) -> None:
        self.router_dir = router_dir or default_onnx_router_dir()
        self._session: Any = None
        self._tokenizer: Any = None
        self._vocab_size: int | None = None
        self._unk_id: int = 0
        self._loaded = False

    def _try_load(self) -> bool:
        if self._loaded:
            return self._session is not None
        self._loaded = True
        status = detect_onnx_router_status(self.router_dir)
        if not status["ready"]:
            return False
        try:
            import json
            import onnxruntime as ort
            from tokenizers import Tokenizer

            model_path = sorted(self.router_dir.glob("*.onnx"))[0]
            opts = ort.SessionOptions()
            opts.intra_op_num_threads = max(1, min(4, os.cpu_count() or 2))
            self._session = ort.InferenceSession(str(model_path), sess_options=opts, providers=["CPUExecutionProvider"])
            tok = Tokenizer.from_file(str(self.router_dir / "tokenizer.json"))
            self._tokenizer = tok.compile() if hasattr(tok, "compile") and not hasattr(tok, "encode") else tok
            cfg_path = self.router_dir / "config.json"
            if cfg_path.is_file():
                cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
                vs = cfg.get("vocab_size")
                if isinstance(vs, int) and vs > 0:
                    self._vocab_size = vs
                unk = cfg.get("unk_token_id")
                pad = cfg.get("pad_token_id")
                self._unk_id = int(unk) if isinstance(unk, int) and unk >= 0 else (int(pad) if isinstance(pad, int) and pad >= 0 else 0)
            return True
        except Exception:
            self._session = None
            self._tokenizer = None
            return False

    def score_needs_tools(self, text: str) -> dict[str, Any] | None:
        """Retorna score [0..1] de `needs_tools` se o modelo ONNX estiver disponível, ou None em fallback."""
        if not self._try_load() or self._session is None or self._tokenizer is None:
            return None
        try:
            import math
            import numpy as np

            enc = self._tokenizer.encode(text[:1024])
            raw_ids = list(enc.ids[:256])
            if self._vocab_size is not None:
                vs = self._vocab_size
                unk = self._unk_id
                raw_ids = [i if 0 <= i < vs else unk for i in raw_ids]
            ids = np.asarray([raw_ids], dtype=np.int64)
            mask = np.asarray([enc.attention_mask[:256]], dtype=np.int64)
            inputs = {i.name for i in self._session.get_inputs()}
            feed: dict[str, Any] = {"input_ids": ids}
            if "attention_mask" in inputs:
                feed["attention_mask"] = mask
            if "token_type_ids" in inputs:
                feed["token_type_ids"] = np.zeros_like(ids)
            outputs = self._session.run(None, feed)
            logits = np.asarray(outputs[0], dtype=np.float32).reshape(-1)
            # Convenção s1d1-router: último logit = needs_tools; caso contrário 1º logit
            raw_logit = float(logits[-1]) if logits.size >= 2 else float(logits[0])
            prob = 1.0 / (1.0 + math.exp(-max(-18.0, min(18.0, raw_logit))))
            return {"available": True, "needs_tools_prob": round(prob, 4), "raw_outputs": int(logits.size)}
        except Exception:
            return None

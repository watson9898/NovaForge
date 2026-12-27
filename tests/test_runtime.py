"""Testes unitários e de integração mockada para o NovaLLM (stdlib unittest)."""

from __future__ import annotations

import asyncio
import ctypes
import json
import os
import struct
import sys
import tempfile
import unittest
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from unittest.mock import AsyncMock, MagicMock, patch

try:
    from starlette.testclient import TestClient
except ImportError:
    TestClient = None  # type: ignore[assignment]

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from nova_forge.runtime.engine import (  # noqa: E402
    _JOBOBJECT_EXTENDED_LIMIT_INFORMATION,
    EngineConfig,
    LlamaEngine,
    estimate_gpu_layers,
    estimate_kv_cache_mb_per_layer,
)
from nova_forge.runtime.gguf import GGUF_MAGIC, is_valid_gguf, parse_gguf_metadata  # noqa: E402
from nova_forge.runtime.registry import ModelEntry, ModelRegistry, _normalize_ollama_params  # noqa: E402
from nova_forge.runtime.server import (  # noqa: E402
    ServerConfig,
    _is_local_origin,
    _oai_tool_calls_to_ollama,
    _ollama_messages_to_oai,
    UI_HTML,
    create_app,
    parse_keep_alive,
)


def _pack_gguf_str(text: str) -> bytes:
    raw = text.encode("utf-8")
    return struct.pack("<Q", len(raw)) + raw


def _build_synthetic_gguf_v3(
    kv_entries: List[Tuple[str, int, bytes]],
    tensor_count: int = 0,
    version: int = 3,
) -> bytes:
    buf = bytearray()
    buf.extend(GGUF_MAGIC)
    buf.extend(struct.pack("<I", version))
    buf.extend(struct.pack("<Q", tensor_count))
    buf.extend(struct.pack("<Q", len(kv_entries)))
    for key, vtype, payload in kv_entries:
        buf.extend(_pack_gguf_str(key))
        buf.extend(struct.pack("<I", vtype))
        buf.extend(payload)
    return bytes(buf)


def _make_minimal_valid_gguf(arch: str = "qwen2", file_type: int = 15, layers: int = 36, ctx: int = 32768) -> bytes:
    return _build_synthetic_gguf_v3(
        [
            ("general.architecture", 8, _pack_gguf_str(arch)),
            ("general.file_type", 4, struct.pack("<I", file_type)),
            (f"{arch}.block_count", 4, struct.pack("<I", layers)),
            (f"{arch}.context_length", 4, struct.pack("<I", ctx)),
        ]
    )


class TestGGUFParser(unittest.TestCase):
    def test_parse_synthetic_gguf_v3_with_large_token_array_skip(self) -> None:
        token_count = 50_000
        # Constrói array grande de strings (elem_type=8, count=50000, ~10 MB) ANTES de context_length
        # para provar que o skip zero-alocação avança o cursor sem ler o conteúdo das strings.
        arr_header = struct.pack("<IQ", 8, token_count)
        token_item = _pack_gguf_str("t" * 200)
        tokens_payload = arr_header + (token_item * token_count)

        raw = _build_synthetic_gguf_v3(
            [
                ("general.architecture", 8, _pack_gguf_str("qwen2")),
                ("general.file_type", 4, struct.pack("<I", 15)),  # Q4_K_M
                ("qwen2.block_count", 4, struct.pack("<I", 36)),
                ("tokenizer.ggml.tokens", 9, tokens_payload),
                ("qwen2.context_length", 4, struct.pack("<I", 32768)),
            ]
        )

        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "synthetic.gguf"
            p.write_bytes(raw)

            self.assertTrue(is_valid_gguf(p))

            # Garante que f.read() leu apenas cabeçalhos e comprimentos u64 (8B), nunca o payload das strings
            real_open = Path.open
            read_sizes: List[int] = []

            class _SpyFile:
                def __init__(self, fh):
                    self._fh = fh

                def read(self, n: int = -1) -> bytes:
                    data = self._fh.read(n)
                    read_sizes.append(len(data))
                    return data

                def seek(self, offset: int, whence: int = 0) -> int:
                    return self._fh.seek(offset, whence)

                def tell(self) -> int:
                    return self._fh.tell()

                def __enter__(self):
                    return self

                def __exit__(self, *args):
                    return self._fh.__exit__(*args)

            def _spy_open(self_path: Path, mode: str = "r", *args, **kwargs):
                fh = real_open(self_path, mode, *args, **kwargs)
                if self_path == p and "b" in mode:
                    return _SpyFile(fh)
                return fh

            with patch.object(Path, "open", _spy_open):
                meta = parse_gguf_metadata(p)

            self.assertIsNotNone(meta)
            assert meta is not None
            self.assertEqual(meta.version, 3)
            self.assertEqual(meta.architecture, "qwen2")
            self.assertEqual(meta.quantization, "Q4_K_M")
            self.assertEqual(meta.layer_count, 36)
            self.assertEqual(meta.context_length, 32768)
            # Nenhuma leitura individual tem tamanho de token (200B); total lido << 10 MB do arquivo
            self.assertLess(max(read_sizes), 64)
            self.assertLess(sum(read_sizes), len(raw) // 10)

    def test_invalid_and_corrupted_gguf(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)

            bad_magic = base / "bad_magic.gguf"
            bad_magic.write_bytes(b"NOPE" + struct.pack("<I", 3) + b"\x00" * 16)
            self.assertFalse(is_valid_gguf(bad_magic))
            self.assertIsNone(parse_gguf_metadata(bad_magic))

            bad_ver = base / "bad_ver.gguf"
            bad_ver.write_bytes(GGUF_MAGIC + struct.pack("<I", 99) + b"\x00" * 16)
            self.assertFalse(is_valid_gguf(bad_ver))
            self.assertIsNone(parse_gguf_metadata(bad_ver))

            truncated = base / "truncated.gguf"
            truncated.write_bytes(GGUF_MAGIC + struct.pack("<I", 3) + struct.pack("<Q", 0) + struct.pack("<Q", 2))
            self.assertTrue(is_valid_gguf(truncated))
            self.assertIsNone(parse_gguf_metadata(truncated))

            missing = base / "missing.gguf"
            self.assertFalse(is_valid_gguf(missing))
            self.assertIsNone(parse_gguf_metadata(missing))

    def test_nested_arrays_over_8_levels_return_none_without_recursion_error(self) -> None:
        # 10 níveis de array aninhado (> MAX_ARRAY_DEPTH=8): cada nível tem elem_type=9 (ARRAY), count=1
        payload = struct.pack("<IQ", 4, 0)  # array interno vazio de UINT32
        for _ in range(10):
            payload = struct.pack("<IQ", 9, 1) + payload

        raw = _build_synthetic_gguf_v3(
            [
                ("general.architecture", 8, _pack_gguf_str("qwen2")),
                ("deep.nested.array", 9, payload),
            ]
        )
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "deep_nested.gguf"
            p.write_bytes(raw)
            self.assertTrue(is_valid_gguf(p))
            self.assertIsNone(parse_gguf_metadata(p))

    def test_extract_head_count_kv_and_head_dim_explicit_and_fallback(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)

            # Caso 1: key_length explícito (prevalece sobre embedding_length // head_count)
            explicit_raw = _build_synthetic_gguf_v3(
                [
                    ("general.architecture", 8, _pack_gguf_str("gemma2")),
                    ("gemma2.block_count", 4, struct.pack("<I", 26)),
                    ("gemma2.embedding_length", 4, struct.pack("<I", 2304)),
                    ("gemma2.attention.head_count", 4, struct.pack("<I", 8)),
                    ("gemma2.attention.head_count_kv", 4, struct.pack("<I", 4)),
                    ("gemma2.attention.key_length", 4, struct.pack("<I", 256)),
                ]
            )
            p_exp = base / "explicit_head_dim.gguf"
            p_exp.write_bytes(explicit_raw)
            meta_exp = parse_gguf_metadata(p_exp)
            self.assertIsNotNone(meta_exp)
            assert meta_exp is not None
            self.assertEqual(meta_exp.head_count, 8)
            self.assertEqual(meta_exp.head_count_kv, 4)
            self.assertEqual(meta_exp.head_dim, 256)

            # Caso 2: fallback embedding_length // head_count (sem key_length/value_length)
            fallback_raw = _build_synthetic_gguf_v3(
                [
                    ("general.architecture", 8, _pack_gguf_str("qwen2")),
                    ("qwen2.block_count", 4, struct.pack("<I", 36)),
                    ("qwen2.embedding_length", 4, struct.pack("<I", 2048)),
                    ("qwen2.attention.head_count", 4, struct.pack("<I", 16)),
                    ("qwen2.attention.head_count_kv", 4, struct.pack("<I", 2)),
                ]
            )
            p_fb = base / "fallback_head_dim.gguf"
            p_fb.write_bytes(fallback_raw)
            meta_fb = parse_gguf_metadata(p_fb)
            self.assertIsNotNone(meta_fb)
            assert meta_fb is not None
            self.assertEqual(meta_fb.head_count, 16)
            self.assertEqual(meta_fb.head_count_kv, 2)
            self.assertEqual(meta_fb.head_dim, 128)


class TestModelRegistry(unittest.TestCase):
    def _write_blob(self, blobs_dir: Path, raw: bytes) -> str:
        import hashlib

        h = hashlib.sha256(raw).hexdigest()
        digest = f"sha256:{h}"
        (blobs_dir / f"sha256-{h}").write_bytes(raw)
        return digest

    def test_ollama_v1_v2_local_symlinks_and_invalid_names(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ollama_dir = root / "ollama"
            blobs_dir = ollama_dir / "blobs"
            blobs_dir.mkdir(parents=True)
            local_dir = root / "local_models"
            local_dir.mkdir()
            outside_dir = root / "outside"
            outside_dir.mkdir()

            gguf_qwen = _make_minimal_valid_gguf("qwen2", 15, 36, 32768)
            gguf_llama = _make_minimal_valid_gguf("llama", 15, 22, 8192)
            gguf_local = _make_minimal_valid_gguf("gemma2", 15, 26, 8192)

            d_qwen = self._write_blob(blobs_dir, gguf_qwen)
            d_llama = self._write_blob(blobs_dir, gguf_llama)
            d_params = self._write_blob(
                blobs_dir,
                json.dumps({"num_ctx": 4096, "temperature": 0.4}).encode("utf-8"),
            )
            d_system = self._write_blob(blobs_dir, b"You are concise.")
            d_cfg = self._write_blob(
                blobs_dir,
                json.dumps({"model_family": "llama", "model_type": "1B", "file_type": "Q4_K_M"}).encode("utf-8"),
            )

            # Manifesto v1: manifests/registry.ollama.ai/library/qwen2.5/3b
            m_v1 = ollama_dir / "manifests" / "registry.ollama.ai" / "library" / "qwen2.5" / "3b"
            m_v1.parent.mkdir(parents=True)
            m_v1.write_text(
                json.dumps(
                    {
                        "layers": [
                            {"mediaType": "application/vnd.ollama.image.model", "digest": d_qwen},
                        ]
                    }
                ),
                encoding="utf-8",
            )

            # Manifesto v2: manifests-v2/ollama.com/library/llama3.2/1b com camada params
            m_v2 = ollama_dir / "manifests-v2" / "ollama.com" / "library" / "llama3.2" / "1b"
            m_v2.parent.mkdir(parents=True)
            m_v2.write_text(
                json.dumps(
                    {
                        "config": {"digest": d_cfg},
                        "layers": [
                            {"mediaType": "application/vnd.ollama.image.model", "digest": d_llama},
                            {"mediaType": "application/vnd.ollama.image.params", "digest": d_params},
                            {"mediaType": "application/vnd.ollama.image.system", "digest": d_system},
                        ],
                    }
                ),
                encoding="utf-8",
            )

            # Nome inválido em manifesto (começa com '.' ou caractere inválido)
            m_bad = ollama_dir / "manifests" / "registry.ollama.ai" / "library" / ".hidden" / "latest"
            m_bad.parent.mkdir(parents=True)
            m_bad.write_text(
                json.dumps({"layers": [{"mediaType": "application/vnd.ollama.image.model", "digest": d_qwen}]}),
                encoding="utf-8",
            )

            # GGUF local válido
            local_gguf = local_dir / "Local Model.gguf"
            local_gguf.write_bytes(gguf_local)

            # GGUF local com nome inválido
            bad_local = local_dir / ".bad-name.gguf"
            bad_local.write_bytes(gguf_local)

            # Symlink escape fora da pasta (local e manifest)
            ext_gguf = outside_dir / "secret.gguf"
            ext_gguf.write_bytes(gguf_local)
            esc_local_link = local_dir / "escaped.gguf"

            ext_manifest = outside_dir / "ext_manifest"
            ext_manifest.write_text(
                json.dumps({"layers": [{"mediaType": "application/vnd.ollama.image.model", "digest": d_qwen}]}),
                encoding="utf-8",
            )
            esc_manifest_link = ollama_dir / "manifests" / "registry.ollama.ai" / "library" / "escape" / "latest"
            esc_manifest_link.parent.mkdir(parents=True)

            symlink_tested = False
            try:
                os.symlink(ext_gguf, esc_local_link)
                os.symlink(ext_manifest, esc_manifest_link)
                symlink_tested = True
            except (OSError, NotImplementedError):
                pass

            reg = ModelRegistry(local_models_dir=local_dir, ollama_dir=ollama_dir)
            names = {m.name for m in reg.list_models()}

            self.assertIn("qwen2.5:3b", names)
            self.assertIn("llama3.2:1b", names)
            self.assertIn("local-model", names)
            self.assertNotIn(".hidden:latest", names)
            self.assertNotIn(".bad-name", names)
            if symlink_tested:
                self.assertNotIn("escaped", names)
                self.assertNotIn("escape:latest", names)

            llama_entry = reg.resolve("llama3.2:1b")
            self.assertIsNotNone(llama_entry)
            assert llama_entry is not None
            self.assertEqual(llama_entry.source, "ollama")
            self.assertEqual(llama_entry.default_params, {"num_ctx": 4096, "temperature": 0.4})
            self.assertEqual(llama_entry.system, "You are concise.")
            self.assertEqual(llama_entry.parameter_size, "1B")
            self.assertEqual(llama_entry.quantization_level, "Q4_K_M")

            qwen_entry = reg.resolve("qwen2.5:3b")
            self.assertIsNotNone(qwen_entry)
            assert qwen_entry is not None
            self.assertEqual(qwen_entry.layer_count, 36)
            self.assertEqual(qwen_entry.context_length, 32768)

            local_entry = reg.resolve("local-model")
            self.assertIsNotNone(local_entry)
            assert local_entry is not None
            self.assertEqual(local_entry.source, "local")
            self.assertEqual(local_entry.family, "gemma2")

            self.assertIsNone(reg.resolve("../outside/secret"))
            self.assertIsNone(reg.resolve("bad name with spaces"))
            self.assertIsNone(reg.resolve(""))

    def test_ollama_params_list_normalization_and_reverse_latest_fallback(self) -> None:
        # Normalização direta
        norm = _normalize_ollama_params({"temperature": [0.7], "num_ctx": [4096], "stop": ["<|end|>"]})
        self.assertEqual(norm["temperature"], 0.7)
        self.assertEqual(norm["num_ctx"], 4096)
        self.assertEqual(norm["stop"], ["<|end|>"])

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ollama_dir = root / "ollama"
            blobs_dir = ollama_dir / "blobs"
            blobs_dir.mkdir(parents=True)
            local_dir = root / "local_models"
            local_dir.mkdir()

            gguf_raw = _make_minimal_valid_gguf("qwen2", 15, 36, 32768)
            d_model = self._write_blob(blobs_dir, gguf_raw)
            d_params = self._write_blob(
                blobs_dir,
                json.dumps({"temperature": [0.7], "num_ctx": [4096], "stop": ["<|end|>"]}).encode("utf-8"),
            )

            m_v1 = ollama_dir / "manifests" / "registry.ollama.ai" / "library" / "qwen2.5" / "3b"
            m_v1.parent.mkdir(parents=True)
            m_v1.write_text(
                json.dumps(
                    {
                        "layers": [
                            {"mediaType": "application/vnd.ollama.image.model", "digest": d_model},
                            {"mediaType": "application/vnd.ollama.image.params", "digest": d_params},
                        ]
                    }
                ),
                encoding="utf-8",
            )

            (local_dir / "localmodel.gguf").write_bytes(gguf_raw)

            reg = ModelRegistry(local_models_dir=local_dir, ollama_dir=ollama_dir)

            # Parâmetros de lista normalizados via manifesto
            qwen = reg.resolve("qwen2.5:3b")
            self.assertIsNotNone(qwen)
            assert qwen is not None
            self.assertEqual(qwen.default_params, {"temperature": 0.7, "num_ctx": 4096, "stop": ["<|end|>"]})

            # Fallback reverso: resolve("localmodel:latest") encontra "localmodel"
            resolved_local = reg.resolve("localmodel:latest")
            self.assertIsNotNone(resolved_local)
            assert resolved_local is not None
            self.assertEqual(resolved_local.name, "localmodel")
            self.assertEqual(resolved_local.source, "local")


class TestLlamaEngine(unittest.IsolatedAsyncioTestCase):
    def test_windows_job_object_struct_size_win64(self) -> None:
        if sys.platform != "win32" or ctypes.sizeof(ctypes.c_void_p) != 8:
            self.skipTest("Validação específica de Win64")
        self.assertEqual(ctypes.sizeof(_JOBOBJECT_EXTENDED_LIMIT_INFORMATION), 144)

    def test_estimate_kv_cache_and_gpu_layers_with_head_metadata(self) -> None:
        # 2 * head_count_kv(2) * head_dim(128) * ctx(2048) * 1.0625 / 1024^2 = 1.0625 MiB/camada
        kv_q8 = estimate_kv_cache_mb_per_layer(ctx_size=2048, kv_cache_type="q8_0", head_count_kv=2, head_dim=128)
        self.assertAlmostEqual(kv_q8, 1.0625, places=6)

        # 2 * 8 * 128 * 4096 * 2.0 / 1024^2 = 16.0 MiB/camada
        kv_f16 = estimate_kv_cache_mb_per_layer(ctx_size=4096, kv_cache_type="f16", head_count_kv=8, head_dim=128)
        self.assertAlmostEqual(kv_f16, 16.0, places=6)

        mb = 1024 * 1024
        # Modelo 2048 MiB, 32 camadas => 64 MiB/camada; VRAM livre 1450 MiB => usable = 1000 MiB
        # Com GQA leve (head_count_kv=2, head_dim=128, ctx=4096, f16 -> 4 MiB/camada): 1000 // (64 + 4) = 14
        ngl_gqa = estimate_gpu_layers(
            model_size_bytes=2048 * mb,
            vram_free_mb=1450.0,
            requested_ngl=99,
            model_layer_count=32,
            ctx_size=4096,
            kv_cache_type="f16",
            head_count_kv=2,
            head_dim=128,
        )
        self.assertEqual(ngl_gqa, 14)

        # Com MHA pesado (head_count_kv=8, head_dim=128, ctx=4096, f16 -> 16 MiB/camada): 1000 // (64 + 16) = 12
        ngl_mha = estimate_gpu_layers(
            model_size_bytes=2048 * mb,
            vram_free_mb=1450.0,
            requested_ngl=99,
            model_layer_count=32,
            ctx_size=4096,
            kv_cache_type="f16",
            head_count_kv=8,
            head_dim=128,
        )
        self.assertEqual(ngl_mha, 12)
        self.assertLess(ngl_mha, ngl_gqa)

    def test_resolve_target_ctx_caps_at_max_and_avoids_thrashing(self) -> None:
        model = ModelEntry(
            name="qwen2.5:3b",
            path=Path("q.gguf"),
            size_bytes=2_000_000_000,
            digest="sha256:" + "a" * 64,
            source="ollama",
            modified_at="2026-01-01T00:00:00Z",
            context_length=32768,
        )
        eng = LlamaEngine(EngineConfig(ctx_size=2048, max_ctx_size=8192))
        self.assertEqual(eng.resolve_target_ctx(model, requested_ctx=32768), 8192)
        self.assertEqual(eng.resolve_target_ctx(model, requested_ctx=4096), 4096)
        self.assertEqual(eng.resolve_target_ctx(model, requested_ctx=None), 2048)

        # Simula modelo já carregado em 8192; nova requisição pedindo 32768 é capada para 8192 e reaproveita sem thrashing
        class _FakeProc:
            def poll(self) -> None:
                return None

        eng._proc = _FakeProc()  # type: ignore[assignment]
        eng._loaded_model = model
        eng._loaded_mode = "chat"
        eng._active_ctx = 8192
        target_for_32k = eng.resolve_target_ctx(model, requested_ctx=32768)
        self.assertTrue(eng._matches_loaded(model, "chat", target_for_32k))
        eng._proc = None
        eng._loaded_model = None

        # Quando ctx_size > max_ctx_size, effective_max = max(max_ctx_size, ctx_size)
        eng_high = LlamaEngine(EngineConfig(ctx_size=16384, max_ctx_size=8192))
        self.assertEqual(eng_high.resolve_target_ctx(model, requested_ctx=32768), 16384)
        self.assertEqual(eng_high.resolve_target_ctx(model, requested_ctx=None), 16384)

    def test_build_command_embedding_vs_chat(self) -> None:
        eng = LlamaEngine(EngineConfig(ubatch_size=256, kv_cache_type="q8_0", flash_attn=True))
        eng.binary = Path("C:/bin/llama-server.exe")
        model = ModelEntry(
            name="nomic-embed:latest",
            path=Path("C:/models/nomic.gguf"),
            size_bytes=500_000_000,
            digest="sha256:" + "e" * 64,
            source="local",
            modified_at="2026-01-01T00:00:00Z",
        )

        cmd_emb_512 = eng._build_command(model, port=12345, gpu_layers=0, mode="embedding", ctx_size=512)
        self.assertIn("--embedding", cmd_emb_512)
        self.assertEqual(cmd_emb_512[cmd_emb_512.index("--ubatch-size") + 1], "512")
        self.assertNotIn("-ctk", cmd_emb_512)
        self.assertNotIn("-ctv", cmd_emb_512)
        self.assertNotIn("-fa", cmd_emb_512)

        cmd_emb_4096 = eng._build_command(model, port=12345, gpu_layers=0, mode="embedding", ctx_size=4096)
        self.assertIn("--embedding", cmd_emb_4096)
        self.assertEqual(cmd_emb_4096[cmd_emb_4096.index("--ubatch-size") + 1], "2048")
        self.assertNotIn("-ctk", cmd_emb_4096)
        self.assertNotIn("-ctv", cmd_emb_4096)
        self.assertNotIn("-fa", cmd_emb_4096)

        cmd_chat = eng._build_command(model, port=12345, gpu_layers=10, mode="chat", ctx_size=2048)
        self.assertNotIn("--embedding", cmd_chat)
        self.assertIn("-ctk", cmd_chat)
        self.assertIn("-ctv", cmd_chat)
        self.assertIn("-fa", cmd_chat)

    def test_estimate_gpu_layers(self) -> None:
        mb = 1024 * 1024
        # GPU cheia (modelo cabe inteiro na VRAM utilizável)
        full = estimate_gpu_layers(
            model_size_bytes=1500 * mb,
            vram_free_mb=3800.0,
            requested_ngl=99,
            model_layer_count=36,
            ctx_size=2048,
            kv_cache_type="q8_0",
        )
        self.assertGreaterEqual(full, 36)
        self.assertLessEqual(full, 37)

        # Offload parcial com model_layer_count real
        partial = estimate_gpu_layers(
            model_size_bytes=3000 * mb,
            vram_free_mb=2000.0,
            requested_ngl=99,
            model_layer_count=36,
            ctx_size=2048,
            kv_cache_type="q8_0",
        )
        self.assertGreater(partial, 0)
        self.assertLess(partial, 36)

        # VRAM insuficiente -> 0
        self.assertEqual(
            estimate_gpu_layers(2000 * mb, vram_free_mb=500.0, requested_ngl=99, model_layer_count=36),
            0,
        )
        # VRAM acima de 640 mas usable_mb (200 MB) menor que custo de 1 camada (~230 MB) -> 0
        self.assertEqual(
            estimate_gpu_layers(8000 * mb, vram_free_mb=650.0, requested_ngl=99, model_layer_count=36, ctx_size=8192),
            0,
        )
        # requested_ngl = 0 -> 0
        self.assertEqual(
            estimate_gpu_layers(1000 * mb, vram_free_mb=4000.0, requested_ngl=0, model_layer_count=36),
            0,
        )

    async def test_acquire_waits_for_inflight_model_before_switching(self) -> None:
        eng = LlamaEngine(EngineConfig(model_switch_wait_seconds=5))
        model_a = ModelEntry(
            name="model-a:latest",
            path=Path("a.gguf"),
            size_bytes=1024,
            digest="sha256:" + "a" * 64,
            source="local",
            modified_at="2026-01-01T00:00:00Z",
        )
        model_b = ModelEntry(
            name="model-b:latest",
            path=Path("b.gguf"),
            size_bytes=1024,
            digest="sha256:" + "b" * 64,
            source="local",
            modified_at="2026-01-01T00:00:00Z",
        )

        events: List[str] = []

        class _DummyProc:
            pid = 99999

            def poll(self) -> None:
                return None

            def terminate(self) -> None:
                return None

            def wait(self, timeout: float = 0) -> int:
                return 0

            def kill(self) -> None:
                return None

        async def fake_load(model: ModelEntry, mode: str, ctx_size: int) -> Tuple[str, int]:
            if eng._proc is not None:
                await eng._unload_unlocked()
            events.append(f"load:{model.name}")
            eng._proc = _DummyProc()  # type: ignore[assignment]
            eng._port = 19999 if model.name == model_a.name else 20000
            eng._loaded_model = model
            eng._loaded_mode = mode
            eng._active_ctx = ctx_size
            return f"http://127.0.0.1:{eng._port}", 123456

        async def fake_unload() -> bool:
            if eng._proc is None:
                return False
            events.append(f"unload:{eng._loaded_model.name if eng._loaded_model else '?'}")
            eng._proc = None
            eng._port = None
            eng._loaded_model = None
            return True

        eng._load_unlocked = fake_load  # type: ignore[method-assign]
        eng._unload_unlocked = fake_unload  # type: ignore[method-assign]

        a_entered = asyncio.Event()
        release_a = asyncio.Event()
        b_entered = asyncio.Event()

        async def worker_a() -> None:
            async with eng.acquire(model_a, mode="chat") as (base, _):
                events.append(f"enter:{model_a.name}:{base}")
                a_entered.set()
                await release_a.wait()
            events.append(f"exit:{model_a.name}")

        async def worker_b() -> None:
            await a_entered.wait()
            async with eng.acquire(model_b, mode="chat") as (base, _):
                events.append(f"enter:{model_b.name}:{base}")
                b_entered.set()
            events.append(f"exit:{model_b.name}")

        task_a = asyncio.create_task(worker_a())
        task_b = asyncio.create_task(worker_b())

        await a_entered.wait()
        await asyncio.sleep(0.05)

        # Enquanto A está em voo, B NÃO pode ter carregado nem descarregado A!
        self.assertFalse(b_entered.is_set())
        self.assertEqual(eng.loaded_model, model_a)
        self.assertEqual(events, ["load:model-a:latest", "enter:model-a:latest:http://127.0.0.1:19999"])

        release_a.set()
        await asyncio.gather(task_a, task_b)

        self.assertTrue(b_entered.is_set())
        self.assertEqual(
            events,
            [
                "load:model-a:latest",
                "enter:model-a:latest:http://127.0.0.1:19999",
                "exit:model-a:latest",
                "unload:model-a:latest",
                "load:model-b:latest",
                "enter:model-b:latest:http://127.0.0.1:20000",
                "exit:model-b:latest",
            ],
        )
        await eng.unload()

    async def test_acquire_releases_cond_during_load_respects_timeout_and_unload_if_idle(self) -> None:
        eng = LlamaEngine(EngineConfig(model_switch_wait_seconds=0.05))  # type: ignore[arg-type]
        model_a = ModelEntry(
            name="slow-a:latest",
            path=Path("a.gguf"),
            size_bytes=1024,
            digest="sha256:" + "a" * 64,
            source="local",
            modified_at="2026-01-01T00:00:00Z",
        )
        model_b = ModelEntry(
            name="fast-b:latest",
            path=Path("b.gguf"),
            size_bytes=1024,
            digest="sha256:" + "b" * 64,
            source="local",
            modified_at="2026-01-01T00:00:00Z",
        )

        class _DummyProc:
            pid = 88888

            def poll(self) -> None:
                return None

            def terminate(self) -> None:
                return None

            def wait(self, timeout: float = 0) -> int:
                return 0

            def kill(self) -> None:
                return None

        load_started = asyncio.Event()
        allow_load_finish = asyncio.Event()
        cond_was_unlocked_during_load = False

        async def slow_load(model: ModelEntry, mode: str, ctx_size: int) -> Tuple[str, int]:
            nonlocal cond_was_unlocked_during_load
            cond_was_unlocked_during_load = not eng._cond.locked()
            load_started.set()
            await allow_load_finish.wait()
            eng._proc = _DummyProc()  # type: ignore[assignment]
            eng._port = 21111
            eng._loaded_model = model
            eng._loaded_mode = mode
            eng._active_ctx = ctx_size
            return "http://127.0.0.1:21111", 500

        async def fake_unload() -> bool:
            if eng._proc is None:
                return False
            eng._proc = None
            eng._port = None
            eng._loaded_model = None
            return True

        eng._load_unlocked = slow_load  # type: ignore[method-assign]
        eng._unload_unlocked = fake_unload  # type: ignore[method-assign]

        async def holder() -> None:
            async with eng.acquire(model_a, mode="chat"):
                # Enquanto em voo (in_flight == 1), unload_if_idle deve retornar False
                self.assertFalse(await eng.unload_if_idle())

        t_holder = asyncio.create_task(holder())
        await load_started.wait()

        # Enquanto _load_unlocked está suspenso, _cond deve estar livre e outro acquire() dá TimeoutError
        self.assertTrue(cond_was_unlocked_during_load)
        self.assertFalse(eng._cond.locked())
        with self.assertRaises(TimeoutError):
            async with eng.acquire(model_b, mode="chat"):
                pass

        allow_load_finish.set()
        await t_holder

        # Após sair do acquire (in_flight == 0), unload_if_idle consegue descarregar
        self.assertTrue(await eng.unload_if_idle())
        self.assertFalse(eng.is_running)


@unittest.skipIf(TestClient is None, "extra opcional [web] (starlette) não instalado")
class TestServer(unittest.TestCase):
    def _make_entry(self, name: str = "qwen2.5:3b") -> ModelEntry:
        return ModelEntry(
            name=name,
            path=Path("fake.gguf"),
            size_bytes=2_000_000_000,
            digest="sha256:" + "a" * 64,
            source="ollama",
            modified_at="2026-01-01T00:00:00Z",
            family="qwen2",
            parameter_size="3B",
            quantization_level="Q4_K_M",
            layer_count=36,
            context_length=32768,
        )

    def _make_mocks(self, entries: Optional[List[ModelEntry]] = None):
        items = entries if entries is not None else [self._make_entry(), self._make_entry("org/custom:q4")]
        by_name = {m.name: m for m in items}

        reg = MagicMock(spec=ModelRegistry)
        reg.ollama_dir = Path("C:/fake/.ollama/models")
        reg.local_models_dir = Path("C:/fake/models")
        reg.list_models.return_value = items
        reg.resolve.side_effect = lambda n: by_name.get(n)

        eng = MagicMock(spec=LlamaEngine)
        eng.is_running = False
        eng.is_busy = False
        eng.loaded_model = None
        eng.unload = AsyncMock(return_value=True)
        eng.unload_if_idle = AsyncMock(return_value=True)
        eng.preload = AsyncMock(return_value=12_345_678)
        eng.check_idle_and_pressure = AsyncMock(return_value=None)
        eng.status_async = AsyncMock(return_value={"running": False})
        return reg, eng

    def test_parse_keep_alive(self) -> None:
        self.assertEqual(parse_keep_alive(0), 0.0)
        self.assertEqual(parse_keep_alive(-1), -1.0)
        self.assertEqual(parse_keep_alive("5m"), 300.0)
        self.assertEqual(parse_keep_alive("30s"), 30.0)
        self.assertIsNone(parse_keep_alive(None))
        self.assertIsNone(parse_keep_alive("invalid"))
        self.assertIsNone(parse_keep_alive(""))
        self.assertIsNone(parse_keep_alive(True))

    def test_basic_routes(self) -> None:
        reg, eng = self._make_mocks()
        app = create_app(registry=reg, engine=eng, server_config=ServerConfig())
        with TestClient(app, base_url="http://127.0.0.1") as client:
            r = client.get("/")
            self.assertEqual(r.status_code, 200)
            self.assertIn("NovaLLM", r.text)

            r = client.head("/")
            self.assertEqual(r.status_code, 200)

            r = client.get("/ui")
            self.assertEqual(r.status_code, 200)
            self.assertIn("text/html", r.headers.get("content-type", ""))

            r = client.get("/api/version")
            self.assertEqual(r.status_code, 200)
            self.assertIn("version", r.json())

            r = client.get("/api/tags")
            self.assertEqual(r.status_code, 200)
            self.assertEqual(len(r.json()["models"]), 2)

            r = client.get("/v1/models")
            self.assertEqual(r.status_code, 200)
            ids = {m["id"] for m in r.json()["data"]}
            self.assertEqual(ids, {"qwen2.5:3b", "org/custom:q4"})

            r = client.get("/v1/models/qwen2.5:3b")
            self.assertEqual(r.status_code, 200)
            self.assertEqual(r.json()["id"], "qwen2.5:3b")

            r = client.get("/v1/models/org/custom:q4")
            self.assertEqual(r.status_code, 200)
            self.assertEqual(r.json()["id"], "org/custom:q4")

    def test_security_host_origin_cors_and_api_key(self) -> None:
        reg, eng = self._make_mocks()

        # allow_remote=False bloqueia Host: evil.com e Origin: http://evil.com
        app_local = create_app(registry=reg, engine=eng, server_config=ServerConfig(allow_remote=False))
        with TestClient(app_local, base_url="http://127.0.0.1") as client:
            self.assertEqual(client.get("/api/tags", headers={"Host": "evil.com"}).status_code, 403)
            self.assertEqual(client.get("/api/tags", headers={"Origin": "http://evil.com"}).status_code, 403)

            # Preflight CORS permitido para localhost:3000
            opt_ok = client.options("/api/tags", headers={"Origin": "http://localhost:3000"})
            self.assertEqual(opt_ok.status_code, 204)
            self.assertEqual(opt_ok.headers.get("access-control-allow-origin"), "http://localhost:3000")

            # Preflight CORS bloqueado para evil.com
            opt_bad = client.options("/api/tags", headers={"Origin": "http://evil.com"})
            self.assertEqual(opt_bad.status_code, 403)

        # allow_remote=True + api_key definida
        app_remote = create_app(
            registry=reg,
            engine=eng,
            server_config=ServerConfig(allow_remote=True, api_key="top-secret-key"),
        )
        with TestClient(app_remote) as client:
            # Sem token -> 401
            self.assertEqual(client.get("/api/tags", headers={"Host": "evil.com"}).status_code, 401)
            # Token errado -> 401
            self.assertEqual(
                client.get("/api/tags", headers={"Host": "evil.com", "Authorization": "Bearer wrong"}).status_code,
                401,
            )
            # Token correto -> 200 (liberação com allow_remote=True)
            r_ok = client.get(
                "/api/tags",
                headers={"Host": "evil.com", "Origin": "http://evil.com", "Authorization": "Bearer top-secret-key"},
            )
            self.assertEqual(r_ok.status_code, 200)
            self.assertEqual(r_ok.headers.get("access-control-allow-origin"), "http://evil.com")

    def test_empty_ollama_lifecycle(self) -> None:
        reg, eng = self._make_mocks()
        app = create_app(registry=reg, engine=eng, server_config=ServerConfig())
        with TestClient(app, base_url="http://127.0.0.1") as client:
            # prompt="" + keep_alive=0 -> unload_if_idle() sem carregar
            r1 = client.post("/api/generate", json={"model": "qwen2.5:3b", "prompt": "", "keep_alive": 0})
            self.assertEqual(r1.status_code, 200)
            body1 = r1.json()
            self.assertTrue(body1["done"])
            self.assertEqual(body1["done_reason"], "unload")
            eng.unload_if_idle.assert_awaited_once()
            eng.preload.assert_not_awaited()
            eng.acquire.assert_not_called()

            eng.unload_if_idle.reset_mock()
            eng.preload.reset_mock()

            # prompt="" + keep_alive="5m" -> preload()
            r2 = client.post("/api/generate", json={"model": "qwen2.5:3b", "prompt": "", "keep_alive": "5m"})
            self.assertEqual(r2.status_code, 200)
            body2 = r2.json()
            self.assertTrue(body2["done"])
            self.assertEqual(body2["done_reason"], "load")
            eng.preload.assert_awaited_once()
            _, kwargs = eng.preload.call_args
            self.assertEqual(kwargs.get("keep_alive"), 300.0)
            eng.unload_if_idle.assert_not_awaited()

    def test_error_validation_404_and_400(self) -> None:
        reg, eng = self._make_mocks()
        app = create_app(registry=reg, engine=eng, server_config=ServerConfig())
        with TestClient(app, base_url="http://127.0.0.1") as client:
            # 404 para modelo inexistente
            self.assertEqual(client.get("/v1/models/does-not-exist").status_code, 404)
            self.assertEqual(client.post("/api/show", json={"model": "does-not-exist"}).status_code, 404)
            self.assertEqual(
                client.post("/api/generate", json={"model": "does-not-exist", "prompt": "hi"}).status_code,
                404,
            )
            self.assertEqual(
                client.post("/v1/chat/completions", json={"model": "does-not-exist", "messages": []}).status_code,
                404,
            )

            # 400 para payload inválido
            r_bad_json = client.post(
                "/api/generate",
                content=b"{not-valid-json",
                headers={"Content-Type": "application/json"},
            )
            self.assertEqual(r_bad_json.status_code, 400)

            r_not_obj = client.post("/api/generate", json=["not", "an", "object"])
            self.assertEqual(r_not_obj.status_code, 400)

            r_bad_msgs = client.post("/api/chat", json={"model": "qwen2.5:3b", "messages": "not-a-list"})
            self.assertEqual(r_bad_msgs.status_code, 400)

    def test_is_local_origin_strict_validation(self) -> None:
        self.assertTrue(_is_local_origin("http://localhost:3000"))
        self.assertTrue(_is_local_origin("https://127.0.0.1:8443"))
        self.assertTrue(_is_local_origin("http://[::1]:5173"))
        self.assertFalse(_is_local_origin("javascript://localhost"))
        self.assertFalse(_is_local_origin("file://localhost"))
        self.assertFalse(_is_local_origin("http://user@localhost"))
        self.assertFalse(_is_local_origin("http://localhost/path"))
        self.assertFalse(_is_local_origin("http://evil.com"))

    def test_tool_call_argument_conversions(self) -> None:
        oai_msgs = _ollama_messages_to_oai(
            [
                {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        {"function": {"name": "search", "arguments": {"q": "novallm", "limit": 3}}},
                    ],
                }
            ]
        )
        self.assertEqual(len(oai_msgs), 1)
        tc_oai = oai_msgs[0]["tool_calls"][0]
        self.assertIsInstance(tc_oai["function"]["arguments"], str)
        self.assertEqual(json.loads(tc_oai["function"]["arguments"]), {"q": "novallm", "limit": 3})

        ollama_tcs = _oai_tool_calls_to_ollama(
            [
                {
                    "id": "call_abc",
                    "index": 0,
                    "type": "function",
                    "function": {"name": "search", "arguments": '{"q": "novallm", "limit": 3}'},
                }
            ]
        )
        self.assertEqual(len(ollama_tcs), 1)
        self.assertEqual(ollama_tcs[0]["id"], "call_abc")
        self.assertEqual(ollama_tcs[0]["function"]["name"], "search")
        self.assertEqual(ollama_tcs[0]["function"]["arguments"], {"q": "novallm", "limit": 3})

    def test_unload_409_when_busy_and_200_with_force(self) -> None:
        reg, eng = self._make_mocks()
        eng.is_running = True
        eng.unload_if_idle = AsyncMock(return_value=False)
        eng.unload = AsyncMock(return_value=True)

        app = create_app(registry=reg, engine=eng, server_config=ServerConfig())
        with TestClient(app, base_url="http://127.0.0.1") as client:
            r_busy = client.post("/api/unload")
            self.assertEqual(r_busy.status_code, 409)
            self.assertFalse(r_busy.json()["unloaded"])
            eng.unload_if_idle.assert_awaited_once()
            eng.unload.assert_not_awaited()

            r_force = client.post("/api/unload?force=1")
            self.assertEqual(r_force.status_code, 200)
            self.assertTrue(r_force.json()["unloaded"])
            eng.unload.assert_any_await(force=True)

    def test_cors_preflight_echoes_sanitized_requested_headers(self) -> None:
        reg, eng = self._make_mocks()
        app = create_app(registry=reg, engine=eng, server_config=ServerConfig())
        with TestClient(app, base_url="http://127.0.0.1") as client:
            resp = client.options(
                "/v1/chat/completions",
                headers={
                    "Origin": "http://localhost:3000",
                    "Access-Control-Request-Method": "POST",
                    "Access-Control-Request-Headers": "x-stainless-os, openai-organization, bad header!, X-Custom\r\nInject",
                },
            )
            self.assertEqual(resp.status_code, 204)
            allow_headers = resp.headers.get("access-control-allow-headers", "")
            self.assertIn("Content-Type", allow_headers)
            self.assertIn("Authorization", allow_headers)
            self.assertIn("x-stainless-os", allow_headers)
            self.assertIn("openai-organization", allow_headers)
            self.assertNotIn("bad header!", allow_headers)
            self.assertNotIn("Inject", allow_headers)

    def test_ui_html_has_no_innerhtml(self) -> None:
        self.assertNotIn("innerHTML", UI_HTML)
        self.assertNotIn("innerhtml", UI_HTML.lower())


if __name__ == "__main__":
    unittest.main(verbosity=2)

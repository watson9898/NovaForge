"""Autodiagnóstico determinístico do NovaForge (integridade SQLite/FTS5, BLOBs, pacotes, motor e memória, sem expor paths pessoais)."""

from __future__ import annotations

import importlib
import sys
from typing import Any, Dict, List, Optional

from . import __version__
from .blackboard import BlackboardDB
from .config import ForgeConfig
from .intelligence import get_intelligence_core
from .knowledge import KnowledgeBase
from .lean_verifier import detect_lean_toolchain
from .onnx_router import detect_onnx_router_status
from .runtime.engine import find_llama_server, get_system_memory
from .runtime.registry import ModelRegistry

_OPTIONAL_PKGS = ("numpy", "scipy", "sympy", "pymupdf", "uvicorn", "pint")


def run_doctor(config: Optional[ForgeConfig] = None) -> Dict[str, Any]:
    cfg = config or ForgeConfig()
    issues: List[str] = []

    pkgs: Dict[str, bool] = {}
    for mod in _OPTIONAL_PKGS:
        try:
            importlib.import_module(mod)
            pkgs[mod] = True
        except Exception:
            pkgs[mod] = False

    for core_math in ("numpy", "scipy", "sympy"):
        if not pkgs.get(core_math):
            issues.append(f"Biblioteca científica opcional ausente: {core_math}")

    llama_bin = find_llama_server()
    registry = ModelRegistry()
    models = registry.list_models()
    gen_models = [m.name for m in models if not any(k in m.name.lower() for k in ("embed", "bge-", "rerank"))]
    embed_models = [m.name for m in models if m.name not in gen_models]

    if not llama_bin:
        issues.append("llama-server não encontrado (instale Ollama ou coloque bin/llama-server).")
    if not gen_models:
        issues.append("Nenhum modelo generativo local detectado.")

    db = BlackboardDB(cfg.db_path)
    kb = KnowledgeBase(db, cfg)
    kb.sync_index_sync(force=False)

    def _check_db(conn) -> Dict[str, Any]:
        quick = conn.execute("PRAGMA quick_check").fetchone()[0]
        conn.execute("INSERT INTO knowledge_chunks_fts(knowledge_chunks_fts) VALUES('integrity-check')")
        conn.execute("INSERT INTO learned_lessons_fts(learned_lessons_fts) VALUES('integrity-check')")
        row = conn.execute(
            "SELECT COUNT(*) AS total, "
            "COALESCE(SUM(CASE WHEN embedding_blob IS NOT NULL AND length(embedding_blob) > 0 THEN 1 ELSE 0 END), 0) AS blobs, "
            "COALESCE(SUM(CASE WHEN embedding_json != '' THEN 1 ELSE 0 END), 0) AS legacy_json "
            "FROM knowledge_chunks"
        ).fetchone()
        return {
            "sqlite_quick_check": str(quick),
            "fts5_integrity": "ok",
            "total_chunks": int(row["total"]),
            "float32_blobs": int(row["blobs"]),
            "legacy_json_chunks": int(row["legacy_json"]),
        }

    try:
        db_health = db._run_write(_check_db)
    except Exception as exc:
        db_health = {"sqlite_quick_check": f"error: {exc}", "fts5_integrity": "failed", "total_chunks": 0, "float32_blobs": 0, "legacy_json_chunks": 0}
        issues.append(f"Falha de integridade no banco local: {exc}")

    if db_health.get("legacy_json_chunks", 0) > 0:
        issues.append("Há vetores legados em JSON; execute 'nova-forge index --migrate-blobs'.")

    mem = get_system_memory(cache_ttl=1.0)
    core = get_intelligence_core()
    core.ensure_ready()
    ram_avail = float(mem.get("ram_available_mb") or 4096.0)
    vram_free = float(mem.get("vram_free_mb") or 0.0)
    ranked_general = core.perf.rank_models(models, ram_avail, vram_free, task_intent="general")
    ranked_code = core.perf.rank_models(models, ram_avail, vram_free, task_intent="code_generation")
    hw_tier = (
        "gpu_high_vram" if vram_free >= 7500.0 else
        "gpu_entry_4gb" if vram_free >= 1500.0 else
        "cpu_only"
    )
    healthy = (
        db_health.get("sqlite_quick_check") == "ok"
        and db_health.get("fts5_integrity") == "ok"
        and all(pkgs.get(k) for k in ("numpy", "scipy", "sympy"))
    )

    return {
        "novaforge_version": __version__,
        "python_version": f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}",
        "healthy": healthy,
        "engine_binary_found": bool(llama_bin),
        "generative_models": gen_models,
        "embedding_models": embed_models,
        "packages": pkgs,
        "database": db_health,
        "memory": {
            "ram_total_mb": mem.get("ram_total_mb"),
            "ram_available_mb": mem.get("ram_available_mb"),
            "gpu_detected": bool(mem.get("gpu_name")),
            "vram_total_mb": mem.get("vram_total_mb"),
            "vram_free_mb": mem.get("vram_free_mb"),
        },
        "hardware_profile": {
            "tier": hw_tier,
            "recommended_fast_model": ranked_general[0]["name"] if ranked_general else None,
            "recommended_code_model": ranked_code[0]["name"] if ranked_code else None,
            "latency_ranking": ranked_general[:5],
        },
        "own_intelligence": {
            "ready": core.trained,
            "weights_exists": core.weights_path.is_file(),
            "metrics": core.train_metrics or core.evaluate_holdout(per_class=20),
        },
        "lean": detect_lean_toolchain(),
        "onnx_router": detect_onnx_router_status(),
        "issues": issues,
    }

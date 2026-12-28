"""CLI enxuta do NovaForge (chat, ask, math, units, verify-code, report, index, search, mcp, doctor, train-core, eval, serve)."""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import os
import subprocess
import sys
from pathlib import Path
from typing import List, Optional

from . import __version__
from .blackboard import BlackboardDB
from .config import PROFILES, ForgeConfig
from .council import CouncilOrchestrator
from .domain_router import classify_domain
from .evolution import EvolutionEngine
from .knowledge import KnowledgeBase
from .llm_client import LocalEngineClient
from .local import local_engine
from .math_sandbox import dispatch_math_operation
from .proc_lock import ResourceBusyError, process_lock
from .report import build_report, render_report_markdown
from .sandbox import run_python_sandbox
from .units import dispatch_unit_operation


def _build_cfg(args: argparse.Namespace) -> ForgeConfig:
    cfg = ForgeConfig()
    if getattr(args, "novallm_url", None):
        cfg.novallm_url = args.novallm_url
    if getattr(args, "allow_remote", False):
        cfg.allow_remote = True
    if getattr(args, "api_key", ""):
        cfg.api_key = args.api_key
    elif os.environ.get("NOVA_FORGE_API_KEY"):
        cfg.api_key = os.environ["NOVA_FORGE_API_KEY"]
    return cfg


async def _cmd_ask_async(args: argparse.Namespace) -> int:
    if not args.cpu and not args.novallm_url:
        async with local_engine(gpu=True) as (client, _, _):
            return await _ask(args, client)
    return await _ask(args)


async def _ask(args, client=None) -> int:
    cfg = _build_cfg(args)
    if args.cpu:
        if args.strategy not in ("auto", "single_fast") or args.novallm_url:
            print("--cpu exige single_fast e motor local sem --novallm-url.", file=sys.stderr)
            return 2
        args.strategy = "single_fast"
        cfg.novallm_url = "http://127.0.0.1:11434"
        cfg.novallm_api_key = ""
    db = BlackboardDB(cfg.db_path)
    kb = KnowledgeBase(db, cfg)
    kb.sync_index_sync(force=False)
    evo = EvolutionEngine(db, cfg)
    client = client or LocalEngineClient(
        cfg.novallm_url,
        cfg.novallm_api_key,
        cpu_only=args.cpu,
        ttft_timeout_sec=35.0 if not args.cpu else None,
        auto_cpu_fallback=not args.cpu,
    )
    council = CouncilOrchestrator(cfg, db, kb, evo, client)
    goal = " ".join(args.goal).strip()
    if not goal:
        print("Informe a pergunta.", file=sys.stderr)
        return 2
    math_op = json.loads(args.math_json) if args.math_json else None
    final_ok = True
    try:
        async for ev in council.run_stream(goal=goal, strategy=args.strategy, math_op=math_op, profile=args.profile, semantic=args.semantic):
            t = ev.get("type")
            if t == "token":
                print(ev["text"], end="", flush=True)
            elif t == "error":
                print(ev.get("message", "Erro"), file=sys.stderr)
                final_ok = False
            elif t == "done":
                if not ev.get("mechanical_passed") or ev.get("has_contradiction"):
                    final_ok = False
                print(f"\n[{ev['strategy']} · {ev.get('verification_level')} · {ev['total_ms']/1000:.1f}s]")
    finally:
        await client.aclose()
    return 0 if final_ok else 1


async def _cmd_index_async(args: argparse.Namespace) -> int:
    cfg = _build_cfg(args)
    db = BlackboardDB(cfg.db_path)
    kb = KnowledgeBase(db, cfg)
    if getattr(args, "migrate_blobs", False):
        print(json.dumps(kb.migrate_embeddings_to_blob_sync(vacuum=True), ensure_ascii=False, indent=2))
        return 0
    stats = kb.sync_index_sync(force=args.force)
    if args.embed:
        try:
            with process_lock("gpu_runtime", timeout=0.0):
                client = LocalEngineClient(cfg.novallm_url, cfg.novallm_api_key)
                try:
                    stats.update(await kb.index_embeddings_batch(client, args.embed_model))
                finally:
                    await client.aclose()
        except ResourceBusyError as exc:
            print(str(exc), file=sys.stderr)
            return 2
    print(json.dumps(stats, ensure_ascii=False, indent=2))
    return 0


def main(argv: Optional[List[str]] = None) -> int:
    argv = sys.argv[1:] if argv is None else list(argv)
    if not argv or argv[0] == "chat":
        from .terminal import start
        return start(argv[1:] if argv else [])

    parser = argparse.ArgumentParser(prog="nova-forge", description=f"NovaForge v{__version__}")
    parser.add_argument("--version", action="version", version=f"NovaForge {__version__}")
    sub = parser.add_subparsers(dest="cmd", required=True)
    cad = sub.add_parser("stl", help="Inspeciona STL ou cria a partir de JSON em mm")
    cad.add_argument("path", type=Path)
    cad.add_argument("--spec", help="Arquivo JSON ou - para entrada padrão")

    p_srv = sub.add_parser("serve", help="Inicia servidor HTTP opcional (requer extra [web])")
    p_srv.add_argument("--host", default="127.0.0.1")
    p_srv.add_argument("--port", type=int, default=11435)
    p_srv.add_argument("--allow-remote", action="store_true")
    p_srv.add_argument("--api-key", default="")

    p_ask = sub.add_parser("ask", help="Executa uma consulta verificável na linha de comando")
    p_ask.add_argument("goal", nargs="+")
    p_ask.add_argument("--strategy", default="auto", choices=["auto", "single_fast", "coder_verified", "tool_agent", "full_council"])
    p_ask.add_argument("--profile", default="geral", choices=list(PROFILES))
    p_ask.add_argument("--semantic", action="store_true")
    p_ask.add_argument("--cpu", action="store_true")
    p_ask.add_argument("--math-json", default="")
    p_ask.add_argument("--novallm-url", default="")

    p_search = sub.add_parser("search", help="Busca nas skills e fontes locais indexadas")
    p_search.add_argument("query", nargs="+")
    p_search.add_argument("--semantic", action="store_true")

    p_idx = sub.add_parser("index", help="Sincroniza índice FTS5 e vetores float32")
    p_idx.add_argument("--force", action="store_true")
    p_idx.add_argument("--embed", action="store_true")
    p_idx.add_argument("--embed-model", default="nomic-embed-text:latest")
    p_idx.add_argument("--migrate-blobs", action="store_true")
    p_idx.add_argument("--novallm-url", default="http://127.0.0.1:11434")

    sub.add_parser("mcp", help="Inicia servidor MCP stdio")
    sub.add_parser("doctor", help="Autodiagnóstico determinístico local")

    p_tr = sub.add_parser("train-core", help="Treina micro-modelos locais sintéticos")
    p_tr.add_argument("--seed", type=int, default=202604)
    p_tr.add_argument("--per-class", type=int, default=75)

    p_units = sub.add_parser("units", help="Conversão exata e checagem dimensional SI")
    p_units.add_argument("json_payload")

    p_vcode = sub.add_parser("verify-code", help="Auditoria AST + execução isolada opcional")
    p_vcode.add_argument("file")
    p_vcode.add_argument("--execute", action="store_true")
    p_vcode.add_argument("--timeout", type=float, default=4.0)

    p_lean = sub.add_parser("lean", help="Verificação formal de provas e invariantes em Lean 4")
    p_lean.add_argument("target", nargs="?", default="", help="Arquivo .lean ou payload JSON")
    p_lean.add_argument("--code", default="", help="Código Lean 4 inline para verificar")
    p_lean.add_argument("--timeout", type=float, default=15.0)
    p_lean.add_argument("--allow-axioms", action="store_true")
    p_lean.add_argument("--status", action="store_true", help="Mostra status do compilador Lean 4 local")

    p_cat = sub.add_parser("catalog", help="Catálogo determinístico de materiais, roscas ISO e rolamentos")
    p_cat.add_argument("json_payload", nargs="?", default="")
    p_cat.add_argument("--material", default="")
    p_cat.add_argument("--thread", default="")
    p_cat.add_argument("--bearing", default="")
    p_cat.add_argument("--rpm", type=float, default=None)

    p_cert = sub.add_parser("certify", help="Projeto certificado: Catálogo + Física + Prova Lean 4 + CAD + SHA-256")
    p_cert.add_argument("json_payload", help="Objeto JSON da placa/suporte (material, fastener, load_n, length_mm, width_mm)")
    p_cert.add_argument("--format", choices=["markdown", "json"], default="json")

    p_pot = sub.add_parser("pot", help="Program-of-Thought seguro com guarda dimensional SI (SymPy + Pint)")
    p_pot.add_argument("file", nargs="?", default="")
    p_pot.add_argument("--code", default="")
    p_pot.add_argument("--timeout", type=float, default=5.0)

    p_dist = sub.add_parser("distill", help="Gera dataset RLVR ChatML JSONL 100% verificado para fine-tuning LoRA 3B")
    p_dist.add_argument("--output", default="dist/novaforge_rlvr.jsonl")
    p_dist.add_argument("--samples", type=int, default=120)
    p_dist.add_argument("--seed", type=int, default=202612)
    p_dist.add_argument("--no-lean", action="store_true")

    p_rep = sub.add_parser("report", help="Gera laudo técnico reproduzível com SHA-256")
    p_rep.add_argument("json_payload")
    p_rep.add_argument("--title", default="Análise Técnica")
    p_rep.add_argument("--format", choices=["markdown", "json"], default="markdown")

    p_eval = sub.add_parser("eval", help="Executa benchmarks de regressão e OOD")
    p_eval.add_argument("--bench-vectors", action="store_true")
    p_eval.add_argument("--independent", action="store_true")
    p_eval.add_argument("--seeds", default="20261226,99991,314159")
    p_eval.add_argument("--live-model", default="")

    p_math = sub.add_parser("math", help="Executa cálculo determinístico na Sandbox Matemática")
    p_math.add_argument("json_payload", nargs="?", default="")
    p_math.add_argument("--op", default="")
    p_math.add_argument("--expr", default="")
    p_math.add_argument("--var", default="x")
    p_math.add_argument("--point", type=float, default=None)
    p_math.add_argument("--lower", type=float, default=None)
    p_math.add_argument("--upper", type=float, default=None)
    p_math.add_argument("--num", default="")
    p_math.add_argument("--den", default="")

    sub.add_parser("skills", help="Lista skills e documentos locais indexados")
    sub.add_parser("status", help="Resumo de fontes e métricas estruturais locais")

    args = parser.parse_args(argv)

    if args.cmd == "serve":
        if not (1 <= args.port <= 65535) or (args.host not in ("127.0.0.1", "localhost", "::1") and not args.allow_remote):
            print("Host/porta inválidos (bind externo exige --allow-remote).", file=sys.stderr)
            return 2
        try:
            import uvicorn
            from .runtime.server import ServerConfig, create_app
        except ImportError:
            print("Servidor HTTP opcional indisponível. Instale com: pip install -e '.[web]'", file=sys.stderr)
            return 2
        logging.basicConfig(level=logging.WARNING)
        app = create_app(server_config=ServerConfig(allow_remote=args.allow_remote, api_key=args.api_key or None))
        uvicorn.run(app, host=args.host, port=args.port, log_level="warning")
        return 0
    if args.cmd == "mcp":
        from .mcp_server import serve_stdio
        return serve_stdio(_build_cfg(args))
    if args.cmd == "doctor":
        from .doctor import run_doctor
        rep = run_doctor(_build_cfg(args))
        print(json.dumps(rep, ensure_ascii=False, indent=2))
        return 0 if rep["healthy"] else 1
    if args.cmd == "train-core":
        from .intelligence import get_intelligence_core
        m = get_intelligence_core().train_from_scratch(seed=args.seed, per_class=args.per_class, save=True)
        print(json.dumps(m, ensure_ascii=False, indent=2))
        return 0 if m.get("trained") else 1
    if args.cmd == "units":
        print(json.dumps(dispatch_unit_operation(json.loads(args.json_payload)), ensure_ascii=False, indent=2))
        return 0
    if args.cmd == "verify-code":
        code = Path(args.file).read_text(encoding="utf-8")
        if args.execute:
            rep = run_python_sandbox(code, timeout_sec=args.timeout, run_linters=True)
            print(json.dumps(rep.to_dict(), ensure_ascii=False, indent=2))
            return 0 if rep.passed else 1
        from .verifier import verify_python_code
        checks = [c.to_dict() for c in verify_python_code(code)]
        ok = all(c["passed"] for c in checks)
        print(json.dumps({"executed": False, "passed": ok, "checks": checks}, ensure_ascii=False, indent=2))
        return 0 if ok else 1
    if args.cmd == "lean":
        from .lean_verifier import detect_lean_toolchain, synthesize_engineering_proof, verify_lean_code, verify_lean_file
        if args.status or (not args.target and not args.code):
            info = detect_lean_toolchain()
            print(json.dumps(info, ensure_ascii=False, indent=2))
            return 0 if info["available"] else 1
        if args.code:
            rep = verify_lean_code(args.code, timeout_sec=args.timeout, allow_axioms=args.allow_axioms)
            print(json.dumps(rep.to_dict(), ensure_ascii=False, indent=2))
            return 0 if rep.passed else 1
        raw_target = args.target.strip()
        if raw_target.startswith("{"):
            payload = json.loads(raw_target)
            payload.setdefault("timeout_sec", args.timeout)
            payload.setdefault("allow_axioms", args.allow_axioms)
            res = synthesize_engineering_proof(payload)
            print(json.dumps(res, ensure_ascii=False, indent=2))
            return 0 if res.get("passed") else 1
        rep = verify_lean_file(Path(raw_target), timeout_sec=args.timeout, allow_axioms=args.allow_axioms)
        print(json.dumps(rep.to_dict(), ensure_ascii=False, indent=2))
        return 0 if rep.passed else 1
    if args.cmd == "catalog":
        from .engineering_db import dispatch_catalog_operation
        if args.json_payload:
            payload = json.loads(args.json_payload)
        elif args.material:
            payload = {"op": "material", "name": args.material}
        elif args.thread:
            payload = {"op": "thread", "size": args.thread}
        elif args.bearing:
            payload = {"op": "bearing", "code": args.bearing, **({"rpm": args.rpm} if args.rpm is not None else {})}
        else:
            payload = {"op": "list"}
        print(json.dumps(dispatch_catalog_operation(payload), ensure_ascii=False, indent=2))
        return 0
    if args.cmd == "certify":
        from .certified_design import certify_structural_plate, render_certificate_markdown
        cert = certify_structural_plate(json.loads(args.json_payload))
        print(json.dumps(cert, ensure_ascii=False, indent=2) if args.format == "json" else render_certificate_markdown(cert))
        return 0 if cert.get("criteria_met") else 1
    if args.cmd == "pot":
        from .pot_engine import run_pot_engineering
        code = args.code if args.code else Path(args.file).read_text(encoding="utf-8")
        rep = run_pot_engineering(code, timeout_sec=args.timeout)
        print(json.dumps(rep.to_dict(), ensure_ascii=False, indent=2))
        return 0 if rep.passed else 1
    if args.cmd == "distill":
        from .rlvr_distill import generate_verified_rlvr_dataset
        res = generate_verified_rlvr_dataset(
            Path(args.output),
            target_samples=args.samples,
            seed=args.seed,
            include_lean=not args.no_lean,
        )
        print(json.dumps(res, ensure_ascii=False, indent=2))
        return 0 if res.get("accepted_samples", 0) > 0 else 1
    if args.cmd == "report":
        payload = json.loads(args.json_payload)
        rep = build_report(args.title, payload, dispatch_math_operation(payload))
        print(json.dumps(rep, ensure_ascii=False, indent=2) if args.format == "json" else render_report_markdown(rep))
        return 0
    if args.cmd == "eval":
        evals_dir = Path(__file__).resolve().parent.parent / "evals"
        if args.independent:
            cmd = [sys.executable, "-B", str(evals_dir / "independent_eval.py"), "--seeds", args.seeds]
            if args.live_model:
                cmd.extend(["--live-model", args.live_model])
            return subprocess.call(cmd)
        cmd = [sys.executable, "-B", str(evals_dir / "run_eval.py")] + (["--bench-vectors"] if args.bench_vectors else [])
        return subprocess.call(cmd)
    if args.cmd == "math":
        if args.json_payload:
            payload = json.loads(args.json_payload)
        else:
            payload = {"op": args.op, "expr": args.expr, "var": args.var}
            for k, v in (("point", args.point), ("lower", args.lower), ("upper", args.upper)):
                if v is not None:
                    payload[k] = v
            if args.num:
                payload["num"] = [float(x) for x in args.num.split(",")]
            if args.den:
                payload["den"] = [float(x) for x in args.den.split(",")]
        print(json.dumps(dispatch_math_operation(payload), ensure_ascii=False, indent=2))
        return 0
    if args.cmd == "search":
        cfg = _build_cfg(args)
        kb = KnowledgeBase(BlackboardDB(cfg.db_path), cfg)
        kb.sync_index_sync()
        goal = " ".join(args.query)
        bundle, mode = asyncio.run(kb.search(goal, classify_domain(goal), args.semantic))
        print(json.dumps({"mode": mode, "sources": bundle.skills}, ensure_ascii=False, indent=2))
        return 0
    if args.cmd == "skills":
        cfg = _build_cfg(args)
        db = BlackboardDB(cfg.db_path)
        KnowledgeBase(db, cfg).sync_index_sync()
        print(json.dumps(db.list_knowledge_sources_sync(), ensure_ascii=False, indent=2))
        return 0
    if args.cmd == "status":
        cfg = _build_cfg(args)
        db = BlackboardDB(cfg.db_path)
        print(json.dumps({"sources": len(db.list_knowledge_sources_sync()), "bandit": db.get_bandit_stats_sync()}, ensure_ascii=False, indent=2))
        return 0
    if args.cmd == "stl":
        from .cad import run
        try:
            spec = None
            if args.spec:
                spec = sys.stdin.read() if args.spec == "-" else Path(args.spec).read_text(encoding="utf-8-sig")
            print(json.dumps(run(args.path, spec), ensure_ascii=False))
            return 0
        except (ValueError, OSError, ImportError, RuntimeError) as exc:
            print(f"STL: {exc}", file=sys.stderr)
            return 2
    if args.cmd == "ask":
        return asyncio.run(_cmd_ask_async(args))
    if args.cmd == "index":
        return asyncio.run(_cmd_index_async(args))
    return 0

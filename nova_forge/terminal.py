"""UI única de terminal do NovaForge (padrão: Qwen2.5-3B-Instruct, 1 geração + verificação + <=1 reparo)."""

from __future__ import annotations

import argparse
import asyncio
from contextlib import suppress
import ctypes
import json
import os
from pathlib import Path
import platform
import re
import shutil
import socket
import sys
import time

from . import __version__
from .blackboard import BlackboardDB
from .collab import choose_best_startup_model, filter_vram_safe_models, select_specialist_model
from .config import PROFILES, ForgeConfig
from .domain_router import classify_domain
from .intelligence import PerformancePredictor
from .local import local_engine
from .runtime.engine import get_system_memory_async

TTY = sys.stdin.isatty() and sys.stdout.isatty()
COLOR = TTY and "NO_COLOR" not in os.environ
# Tema futurista: Cinza fosco, Verde esmeralda, Branco puro e Preto obsidian
TEAL, BLUE, DIM, GOLD, CYAN_BOLD = "38;5;42", "38;5;250", "38;5;242", "1;97", "1;38;5;48"
GREEN = "38;5;48"
MATTE = "38;5;240"
WHITE = "1;97"
SPIN_FRAMES = ("⠋", "⠙", "⠹", "⠸", "⠼", "⠴", "⠦", "⠧", "⠇", "⠏")
MODES = {
    "rapido": "single_fast",
    "codigo": "coder_verified",
    "agente": "tool_agent",
    "conselho": "full_council",
    "auto": "auto",
}
HELP = {
    "/stl": "Inspecionar caminho.stl ou criar com caminho.stl | JSON em mm",
    "/modelos": "listar modelos e uso de memória",
    "/usar": "número ou nome do modelo de resposta",
    "/modo": "rapido, codigo, agente, auto ou conselho (sob demanda)",
    "/perfil": "ver os perfis ou escolher um pelo nome",
    "/buscar": "pesquisar fontes locais e páginas",
    "/vetores": "alternar busca semântica (requer NOVA_EMBED_URL)",
    "/calcular": "expressão matemática ou JSON do laboratório",
    "/analisar": "JSON do laboratório para calcular e pedir revisão à IA",
    "/unidades": "JSON SI: convert, check ou formula_check",
    "/testar": "executar trecho Python no sandbox isolado",
    "/provar": "verificar prova Lean 4 (status, arquivo.lean, código ou JSON de invariante)",
    "/catalogo": "materiais (metais/FDM), roscas ISO e rolamentos (JSON ou nome)",
    "/certificar": "JSON de placa -> Física + Prova Lean 4 + CAD + Certificado SHA-256",
    "/pot": "Program-of-Thought Python com guarda dimensional SI (SymPy + Pint)",
    "/laudo": "JSON do laboratório -> laudo Markdown reproduzível com SHA-256",
    "/exportar": "salvar última resposta/laudo em arquivo Markdown local",
    "/doctor": "autodiagnóstico SQLite/FTS5, BLOBs float32, hardware e núcleo local",
    "/treinar": "treinar micro-modelos locais em exercícios sintéticos",
    "/aprender": "domínio | título | regra (opt-in sem texto pessoal)",
    "/memoria": "salvar <entidade> | <fato>  ou  buscar <termo> (grafo SQLite local)",
    "/arquivos": "listar [pasta]  ou  ler <arquivo> (filesystem seguro no projeto)",
    "/simbolos": "buscar funções/classes Python via AST offline",
    "/nuvem": "consultar modelo grande via OpenRouter (requer OPENROUTER_API_KEY)",
    "/avaliar": "+ ou - para avaliar a última resposta",
    "/aprendizado": "estatísticas locais anonimizadas",
    "/indexar": "atualizar os guias e a biblioteca",
    "/liberar": "descarregar o modelo da memória",
    "/limpar": "esquecer a conversa atual e limpar a tela",
    "/ajuda": "mostrar os comandos",
    "/sair": "encerrar e liberar o motor",
}


def clean(text) -> str:
    return re.sub(r"[\x00-\x08\x0b-\x1f\x7f-\x9f]", "", str(text))


def ink(text, color) -> str:
    return f"\033[{color}m{text}\033[0m" if COLOR else str(text)


def emit(obj) -> None:
    print(clean(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False)))


def generative(model) -> bool:
    return not any(k in model.name.lower() for k in ("embed", "bge-", "rerank"))


def choose(models, available_mb, vram_free_mb=0.0):
    """Prioriza Qwen2.5-3B-Instruct / modelos não-thinking que caibam inteiros em 4 GB VRAM (F0.5)."""
    choices = [m for m in models if generative(m)]
    if not choices:
        return None
    budget_mb = max(available_mb, vram_free_mb)
    fits = [m for m in choices if (m.size_bytes / 2**20) * 1.15 + 1200 < budget_mb]
    if not fits:
        return min(choices, key=lambda m: m.size_bytes).name
    if vram_free_mb >= 1024:
        vram_fits = [m for m in fits if (m.size_bytes / 2**20) * 1.18 + 420 <= vram_free_mb]
        if vram_fits:
            fits = vram_fits
    for pref in ("qwen2.5:3b", "qwen2.5-3b-instruct", "qwen2.5-fast"):
        hit = next((m for m in fits if m.name.lower() == pref or m.name.lower().startswith(pref)), None)
        if hit is not None:
            return hit.name
    balanced = [m for m in fits if 1.3 * 2**30 <= m.size_bytes <= 3.6 * 2**30]
    pool = balanced or fits
    non_think = [m for m in pool if not PerformancePredictor.is_heavy_thinking_model(m.name)]
    if non_think:
        pool = non_think
    return max(pool, key=lambda m: m.size_bytes).name if balanced else min(pool, key=lambda m: m.size_bytes).name


def _bar(used: float, total: float, width: int = 12) -> str:
    if total <= 0:
        return "░" * width
    ratio = max(0.0, min(1.0, used / total))
    filled = int(round(ratio * width))
    return ink("█" * filled, TEAL) + ink("░" * (width - filled), DIM)


def _effort_profile(memory: dict) -> tuple[str, str]:
    vram = float(memory.get("vram_total_mb") or 0.0)
    ram_gb = float(memory.get("ram_total_mb") or 0.0) / 1024.0
    if vram >= 7500:
        return ("ALTA PERFORMANCE GPU", "Modelos até 7B–8B 100% em GPU")
    if vram >= 3500:
        return ("ÁGIL 100% GPU (4 GB VRAM)", "Modelos ≤ 2,0 GB a ~55–61 tok/s · handoff automático")
    if ram_gb >= 14:
        return ("CPU BALANCEADO", "Execução em RAM · modelos compactos 1.5B–3B")
    return ("LEVE / ECONOMIA", "Execução compacta · fast-path determinístico prioritário")


def banner(memory, engine, models, selected, kb, collab_pool=None) -> None:
    active = engine.loaded_model
    sources = kb.db.list_knowledge_sources_sync()
    pool = list(collab_pool or [])
    w = min(78, max(64, shutil.get_terminal_size((78, 24)).columns - 2))
    top = ink("╭" + "─" * (w - 2) + "╮", MATTE)
    mid = ink("├" + "─" * (w - 2) + "┤", MATTE)
    bot = ink("╰" + "─" * (w - 2) + "╯", MATTE)

    os_label = f"{platform.system()} {platform.release()} ({platform.version()[:18]}) · {platform.machine()}"
    py_label = f"Python {platform.python_version()}"
    host = socket.gethostname()
    cwd = os.getcwd()
    if len(cwd) > 40:
        cwd = "…" + cwd[-39:]

    ram_tot = float(memory.get("ram_total_mb") or 0.0) / 1024.0
    ram_free = float(memory.get("ram_available_mb") or 0.0) / 1024.0
    ram_used = max(0.0, ram_tot - ram_free)
    vram_tot = float(memory.get("vram_total_mb") or 0.0)
    vram_free = float(memory.get("vram_free_mb") or 0.0)
    vram_used = max(0.0, vram_tot - vram_free)
    tier_name, tier_desc = _effort_profile(memory)
    gpu_name = clean(memory.get("gpu_name") or "CPU integrada")

    # Barra superior estilo janela futurista (cinza fosco + verde + branco + preto)
    dots = f"{ink('●', GREEN)} {ink('●', DIM)} {ink('●', MATTE)}"
    print("\n" + top)
    print(f"  {dots}   {ink('NOVAFORGE ' + __version__, WHITE)}  {ink('·  LOCAL AI WORKBENCH', DIM)}")
    print(mid)
    # Emblema minimalista inspirado em Claude + Antigravity (estrela geométrica branca + núcleo orbital verde)
    print(f"  {ink('  ╲ │ ╱ ', WHITE)}  {ink('MODO AUTO COLABORATIVO', CYAN_BOLD)}  {ink('·', DIM)}  IA inicial: {ink(selected or 'local', WHITE)}")
    print(f"  {ink(' ─ ', WHITE)}{ink('◉', CYAN_BOLD)}{ink(' ─ ', WHITE)}  Equipe: {ink(str(len(pool)) + ' especialistas 100% GPU', GREEN)}  {ink('·', DIM)}  motor: {ink(active.name if active else 'pronto', BLUE)}")
    print(f"  {ink('  ╱ │ ╲ ', WHITE)}  {ink('Verificador de afirmações numéricas ativo', DIM)}")
    print(mid)
    print(f"  {ink('AMBIENTE', WHITE)}   {clean(os_label)}  ·  {py_label}")
    if not os.getenv("NOVAFORGE_HIDE_HOST"):
        print(f"  {ink('LOCAL', WHITE)}      {clean(host)}  ·  {clean(cwd)}")
    print(f"  {ink('CPU / RAM', WHITE)}  {os.cpu_count() or 1} threads  ·  {_bar(ram_used, ram_tot)} {ram_free:.1f}/{ram_tot:.1f} GiB livres")
    if vram_tot > 0:
        print(f"  {ink('GPU / VRAM', WHITE)} {gpu_name}  ·  {_bar(vram_used, vram_tot)} {vram_free:.0f}/{vram_tot:.0f} MiB livres")
    else:
        print(f"  {ink('GPU / VRAM', WHITE)} {gpu_name} (modo CPU)")
    print(f"  {ink('ESFORÇO', WHITE)}    {ink(tier_name, GREEN)} — {ink(tier_desc, BLUE)}")
    print(f"  {ink('BASE', WHITE)}       {len(sources)} fontes locais indexadas (FTS5)")
    print(mid)
    print(f"  {ink('SUGESTÕES:', GREEN)}  {ink('\"1770 rpm em Hz\"', BLUE)}  ·  {ink('\"220 V em 10 ohm, potência?\"', BLUE)}  ·  {ink('\"função Python\"', BLUE)}")
    print(f"  {ink('COMANDOS:', DIM)}   /ajuda  ·  /doctor  ·  /limpar  ·  /sair")
    print(bot + "\n")


async def progress() -> None:
    started = time.monotonic()
    idx = 0
    while True:
        frame = SPIN_FRAMES[idx % len(SPIN_FRAMES)]
        elapsed = time.monotonic() - started
        phase = "Roteando" if elapsed < 0.8 else ("Calculando" if elapsed < 2.5 else "Gerando")
        print(f"\r  {ink(frame, CYAN_BOLD)} {ink(phase, WHITE)} {ink(f'{elapsed:.1f}s', DIM)}   ", end="", flush=True)
        idx += 1
        await asyncio.sleep(0.09)


def _apply_windows_terminal_icon() -> None:
    """Aplica título e ícone HD do NovaForge na janela do terminal e na barra de tarefas do Windows."""
    if os.name != "nt":
        return
    try:
        kernel32 = ctypes.windll.kernel32
        user32 = ctypes.windll.user32
        kernel32.SetConsoleTitleW(f"NovaForge {__version__} — Local AI Workbench")
        hwnd = kernel32.GetConsoleWindow()
        if not hwnd:
            return
        ico = Path(__file__).resolve().parent.parent / "assets" / "novaforge_icon.ico"
        if not ico.is_file():
            return
        IMAGE_ICON = 1
        LR_LOADFROMFILE = 0x0010
        WM_SETICON = 0x0080
        h_small = user32.LoadImageW(None, str(ico), IMAGE_ICON, 16, 16, LR_LOADFROMFILE)
        h_big = user32.LoadImageW(None, str(ico), IMAGE_ICON, 32, 32, LR_LOADFROMFILE)
        if h_small:
            user32.SendMessageW(hwnd, WM_SETICON, 0, h_small)
        if h_big:
            user32.SendMessageW(hwnd, WM_SETICON, 1, h_big)
    except Exception:
        pass


async def interact(args) -> int:
    _apply_windows_terminal_icon()
    cfg = ForgeConfig()
    db = BlackboardDB(cfg.db_path)
    from .evolution import EvolutionEngine
    from .knowledge import KnowledgeBase

    kb = KnowledgeBase(db, cfg)
    evo = EvolutionEngine(db, cfg)
    editor = None
    if TTY:
        from prompt_toolkit import PromptSession
        from prompt_toolkit.completion import WordCompleter
        from prompt_toolkit.history import DummyHistory
        editor = PromptSession(history=DummyHistory(), completer=WordCompleter(list(HELP), sentence=True), complete_while_typing=False)

    # Dispara telemetria de memória e sincronização do índice em paralelo/background para abrir o HUD instantaneamente
    mem_task = asyncio.create_task(get_system_memory_async())
    sync_task = asyncio.create_task(asyncio.to_thread(kb.sync_index_sync))

    async with local_engine(args.gpu) as (client, registry, engine):
        memory = await mem_task
        models = registry.list_models()
        collab_pool = filter_vram_safe_models(models, memory["ram_available_mb"], memory.get("vram_free_mb", 0.0))
        selected = choose_best_startup_model(collab_pool) or choose(models, memory["ram_available_mb"], memory.get("vram_free_mb", 0.0))
        pinned_model = None
        mode, profile, semantic = "rapido", "geral", False
        history_turns, last, last_output_md = [], None, ""
        banner(memory, engine, models, selected, kb, collab_pool)

        # Importa CouncilOrchestrator (SymPy/NumPy) somente depois que o HUD já está visível na tela
        from .council import CouncilOrchestrator
        council = CouncilOrchestrator(cfg, db, kb, evo, client)
        while True:
            try:
                label = f"  {profile} · {mode} · {selected or 'local'}"
                if TTY and editor is not None:
                    from prompt_toolkit.formatted_text import ANSI
                    raw = await editor.prompt_async(ANSI(ink(label, DIM) + "\n" + ink("  ❯ ", TEAL)))
                else:
                    raw = input()
                raw = raw.strip()
                if not raw:
                    continue
                op = None
                if raw.startswith("/"):
                    cmd, _, arg = raw.partition(" ")
                    arg = arg.strip()
                    if cmd in ("/sair", "/exit", "/quit"):
                        break
                    if cmd == "/ajuda":
                        for k, desc in HELP.items():
                            print(ink(f"  {k:<16}", TEAL), desc)
                    elif cmd in ("/modelos", "/sistema", "/limpar"):
                        if cmd == "/limpar":
                            history_turns.clear()
                            last, last_output_md = None, ""
                        registry.refresh()
                        models = registry.list_models()
                        mem_now = await get_system_memory_async()
                        collab_pool = filter_vram_safe_models(models, mem_now["ram_available_mb"], mem_now.get("vram_free_mb", 0.0))
                        if not any(m.name == selected for m in models):
                            selected = choose_best_startup_model(collab_pool) or choose(models, mem_now["ram_available_mb"], mem_now.get("vram_free_mb", 0.0))
                        banner(mem_now, engine, models, selected, kb, collab_pool)
                    elif cmd == "/usar":
                        if arg.lower() in ("auto", "equipe", ""):
                            pinned_model = None
                            print("  Modo colaborativo automático reativado.")
                        else:
                            match = next((m for i, m in enumerate(models, 1) if arg in (str(i), m.name)), None)
                            if not match or not generative(match):
                                raise ValueError("Use '/usar auto' ou o nome de um modelo de texto instalado.")
                            pinned_model = match.name
                            selected = match.name
                            print("  Modelo fixado manualmente:", selected)
                    elif cmd == "/modo":
                        if arg not in MODES:
                            raise ValueError("Modos: " + ", ".join(MODES))
                        mode = arg
                    elif cmd == "/perfil":
                        if arg in PROFILES:
                            profile = arg
                            print(" ", PROFILES[arg])
                        else:
                            for k, v in PROFILES.items():
                                print(ink("  " + k, TEAL), v)
                    elif cmd == "/vetores":
                        semantic = not semantic
                        print("  Busca semântica", "ativada" if semantic else "desativada")
                    elif cmd == "/buscar":
                        bundle, route = await kb.search(arg, classify_domain(arg), semantic)
                        print(" ", route)
                        for s in bundle.skills:
                            print(ink("  " + clean(s["title"]), TEAL), "\n", clean(s["excerpt"]))
                    elif cmd in ("/calcular", "/analisar"):
                        from .math_sandbox import dispatch_math_operation
                        op = json.loads(arg) if arg.startswith("{") else {"op": "eval", "expr": arg}
                        if cmd == "/calcular":
                            emit(await asyncio.to_thread(dispatch_math_operation, op))
                        else:
                            raw = "Interprete o cálculo fornecido. Explique unidades, limitações e verificações."
                    elif cmd == "/unidades":
                        from .units import dispatch_unit_operation
                        emit(await asyncio.to_thread(dispatch_unit_operation, json.loads(arg)))
                    elif cmd == "/testar":
                        from .sandbox import run_python_sandbox
                        emit((await asyncio.to_thread(run_python_sandbox, arg, run_linters=True)).to_dict())
                    elif cmd == "/provar":
                        from .lean_verifier import (
                            detect_lean_toolchain,
                            synthesize_engineering_proof,
                            verify_lean_code,
                            verify_lean_file,
                        )
                        if not arg or arg.lower() == "status":
                            emit(await asyncio.to_thread(detect_lean_toolchain))
                        elif arg.startswith("{"):
                            emit(await asyncio.to_thread(synthesize_engineering_proof, json.loads(arg)))
                        elif Path(arg.strip('"')).is_file():
                            emit((await asyncio.to_thread(verify_lean_file, Path(arg.strip('"')))).to_dict())
                        else:
                            emit((await asyncio.to_thread(verify_lean_code, arg)).to_dict())
                    elif cmd == "/catalogo":
                        from .engineering_db import dispatch_catalog_operation
                        if not arg or arg.lower() == "listar":
                            emit(dispatch_catalog_operation({"op": "list"}))
                        elif arg.startswith("{"):
                            emit(dispatch_catalog_operation(json.loads(arg)))
                        elif re.fullmatch(r"[Mm]?\d+(?:\.\d+)?", arg):
                            op_c = {"op": "bearing", "code": arg} if arg.isdigit() and len(arg) == 4 else {"op": "thread", "size": arg}
                            emit(dispatch_catalog_operation(op_c))
                        else:
                            emit(dispatch_catalog_operation({"op": "material", "name": arg}))
                    elif cmd == "/certificar":
                        from .certified_design import certify_structural_plate, render_certificate_markdown
                        cert = await asyncio.to_thread(certify_structural_plate, json.loads(arg))
                        last_output_md = render_certificate_markdown(cert)
                        print(clean(last_output_md))
                    elif cmd == "/pot":
                        from .pot_engine import run_pot_engineering
                        emit((await asyncio.to_thread(run_pot_engineering, arg)).to_dict())
                    elif cmd == "/laudo":
                        from .math_sandbox import dispatch_math_operation
                        from .report import build_report, render_report_markdown
                        payload = json.loads(arg)
                        rep = build_report(str(payload.get("op") or "Análise"), payload, await asyncio.to_thread(dispatch_math_operation, payload))
                        last_output_md = render_report_markdown(rep)
                        print(clean(last_output_md))
                    elif cmd == "/exportar":
                        cfg.outputs_dir.mkdir(parents=True, exist_ok=True)
                        fname = re.sub(r"[^a-zA-Z0-9_-]+", "_", arg or f"novaforge_{int(time.time())}").strip("_") or "export"
                        out_p = (cfg.outputs_dir / f"{fname}.md").resolve()
                        out_p.relative_to(cfg.outputs_dir.resolve())
                        out_p.write_text(last_output_md, encoding="utf-8")
                        print(f"  Exportado: {out_p.name}")
                    elif cmd == "/doctor":
                        from .doctor import run_doctor
                        emit(await asyncio.to_thread(run_doctor, cfg))
                    elif cmd == "/treinar":
                        from .intelligence import get_intelligence_core
                        per_cls = int(arg) if arg.isdigit() and 20 <= int(arg) <= 400 else 75
                        emit(await asyncio.to_thread(get_intelligence_core().train_from_scratch, 202604, per_cls, True))
                    elif cmd == "/aprender":
                        parts = [p.strip() for p in arg.split("|", 2)]
                        if len(parts) != 3:
                            raise ValueError("Use: /aprender domínio | título | regra")
                        emit(evo.record_approved_lesson_sync(*parts) or {"saved": False})
                    elif cmd == "/avaliar":
                        if last is None or arg not in ("+", "-"):
                            raise ValueError("Use /avaliar + ou -.")
                        evo.apply_session_feedback_sync(last, arg == "+")
                        last = None
                        print("  Avaliação registrada.")
                    elif cmd == "/aprendizado":
                        emit({"bandit": db.get_bandit_stats_sync(), "structural_metrics": db.get_structural_metrics_sync()})
                    elif cmd == "/liberar":
                        await engine.unload(force=True)
                        print("  Motor liberado.")
                    elif cmd == "/indexar":
                        emit(await asyncio.to_thread(kb.sync_index_sync))
                    elif cmd == "/memoria":
                        from .memory_graph import LocalMemoryGraph
                        mg = LocalMemoryGraph(cfg.db_path.parent / "memory_graph.db")
                        sub, _, rest = arg.partition(" ")
                        if sub == "salvar" and "|" in rest:
                            ent, fact = [p.strip() for p in rest.split("|", 1)]
                            emit(mg.remember(ent, fact))
                        else:
                            q_mem = rest.strip() if sub == "buscar" else arg
                            emit(mg.search(q_mem))
                    elif cmd == "/arquivos":
                        from .fs_code_tools import list_workspace_files, read_workspace_file
                        sub, _, rest = arg.partition(" ")
                        if sub == "ler" and rest.strip():
                            emit(read_workspace_file(Path.cwd(), rest.strip()))
                        else:
                            emit(list_workspace_files(Path.cwd(), rest.strip() if sub == "listar" and rest.strip() else "."))
                    elif cmd == "/stl":
                        from .cad import run
                        path, sep, spec = arg.partition("|")
                        report = await asyncio.to_thread(run, Path(path.strip().strip('"')), spec if sep else None)
                        if os.getenv("NOVAFORGE_HIDE_HOST"):
                            report["path"] = Path(report["path"]).name
                        emit(report)
                    elif cmd == "/simbolos":
                        from .fs_code_tools import search_python_symbols
                        emit(search_python_symbols(Path.cwd(), arg))
                    elif cmd == "/nuvem":
                        from .openrouter_bridge import ask_openrouter_async
                        if not arg:
                            raise ValueError("Use: /nuvem <pergunta para o OpenRouter>")
                        res_or = await ask_openrouter_async(arg)
                        print(f"\n  {ink('[OpenRouter · ' + res_or['model'] + ']', GREEN)}\n{clean(res_or['content'])}\n")
                    else:
                        print("  Comando desconhecido. Use /ajuda.")
                    if cmd != "/analisar":
                        continue

                last = None
                if pinned_model is None and collab_pool:
                    decision = select_specialist_model(raw, selected, collab_pool)
                    if decision is not None:
                        if decision.switched:
                            print(ink(
                                f"  [Handoff] {decision.from_model} recomenda {decision.to_model} ({decision.reason})",
                                BLUE,
                            ))
                        selected = decision.to_model
                previous = "\n---\n".join(history_turns[-3:])
                spinner = asyncio.create_task(progress()) if TTY else None
                streamed_buf: list[str] = []
                try:
                    async for event in council.run_stream(raw, MODES[mode], op, profile, semantic, selected if mode != "auto" else None, previous):
                        kind = event["type"]
                        if kind == "token":
                            tok = clean(event.get("text") or "")
                            if tok:
                                if not streamed_buf:
                                    if spinner:
                                        spinner.cancel()
                                        with suppress(asyncio.CancelledError):
                                            await spinner
                                        spinner = None
                                    print("\r" + " " * 32 + "\r", end="", flush=True)
                                streamed_buf.append(tok)
                                print(tok, end="", flush=True)
                        elif kind == "done":
                            answer = clean(event["final_answer"])
                            last_output_md = answer
                            streamed_txt = "".join(streamed_buf)
                            if event["needs_review"]:
                                print(ink("\n  REVISÃO NECESSÁRIA", GOLD))
                            else:
                                history_turns.append(raw[:240] + "\n" + answer[:450])
                                del history_turns[:-3]
                            last = event["session_id"]
                            if not streamed_buf:
                                print("\r" + " " * 32 + "\n" + answer)
                            elif answer.strip() != streamed_txt.strip():
                                print("\n\n" + ink("  [Verificado/corrigido]", TEAL) + "\n" + answer)
                            else:
                                print()
                            print(ink(f"\n  {event['total_ms']/1000:.1f} s  ·  {event.get('verification_level') or ''}\n", DIM))
                        elif kind == "error":
                            print("\r  ", ink(clean(event["message"]), GOLD))
                finally:
                    if spinner:
                        spinner.cancel()
                        with suppress(asyncio.CancelledError):
                            await spinner
            except (EOFError, KeyboardInterrupt):
                break
            except Exception as exc:
                print(ink("\r  " + clean(exc), GOLD))
    return 0


def start(argv) -> int:
    parser = argparse.ArgumentParser(prog="nova-forge chat")
    parser.add_argument("--gpu", dest="gpu", action="store_true", default=True)
    parser.add_argument("--cpu", "--no-gpu", dest="gpu", action="store_false")
    try:
        return asyncio.run(interact(parser.parse_args(argv)))
    except KeyboardInterrupt:
        return 130

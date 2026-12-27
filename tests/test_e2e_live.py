"""Teste ponta-a-ponta (E2E) ao vivo contra o servidor real do NovaLLM."""

from __future__ import annotations

import json
import socket
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import httpx
import psutil

ROOT_DIR = Path(__file__).resolve().parent.parent


def _pick_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _wait_server_ready(base_url: str, proc: subprocess.Popen, timeout: float = 20.0) -> None:
    deadline = time.time() + timeout
    while time.time() < deadline:
        if proc.poll() is not None:
            raise RuntimeError(f"Servidor NovaLLM encerrou prematuramente com código {proc.returncode}")
        try:
            r = httpx.get(f"{base_url}/api/version", timeout=1.5)
            if r.status_code == 200:
                return
        except httpx.HTTPError:
            pass
        time.sleep(0.2)
    raise RuntimeError(f"Timeout ({timeout}s) aguardando servidor NovaLLM em {base_url}")


def _llama_children(server_pid: int) -> List[int]:
    try:
        parent = psutil.Process(server_pid)
        return [
            c.pid
            for c in parent.children(recursive=True)
            if "llama-server" in (c.name() or "").lower()
        ]
    except psutil.Error:
        return []


def _terminate_tree(proc: subprocess.Popen) -> None:
    if proc.poll() is not None:
        return
    try:
        parent = psutil.Process(proc.pid)
        children = parent.children(recursive=True)
    except psutil.Error:
        children = []
    for c in children:
        try:
            c.terminate()
        except psutil.Error:
            pass
    try:
        proc.terminate()
        proc.wait(timeout=5)
    except subprocess.TimeoutExpired:
        for c in children:
            try:
                c.kill()
            except psutil.Error:
                pass
        try:
            proc.kill()
            proc.wait(timeout=3)
        except (OSError, subprocess.SubprocessError):
            pass


def main() -> int:
    port = _pick_free_port()
    base_url = f"http://127.0.0.1:{port}"
    results: Dict[str, Any] = {
        "base_url": base_url,
        "model": None,
        "checks": {},
        "all_passed": False,
    }
    failures: List[str] = []

    def record(name: str, ok: bool, detail: Any) -> None:
        results["checks"][name] = {"passed": ok, **(detail if isinstance(detail, dict) else {"info": detail})}
        if not ok:
            failures.append(name)

    cmd = [sys.executable, "-m", "nova_forge.runtime", "serve", "--host", "127.0.0.1", "--port", str(port)]
    proc = subprocess.Popen(
        cmd,
        cwd=str(ROOT_DIR),
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )

    try:
        _wait_server_ready(base_url, proc)

        with httpx.Client(base_url=base_url, timeout=180.0) as client:
            # 1. GET /
            r_root = client.get("/")
            record("GET /", r_root.status_code == 200 and "NovaLLM" in r_root.text, {"status": r_root.status_code})

            # 2. GET /ui
            r_ui = client.get("/ui")
            record(
                "GET /ui",
                r_ui.status_code == 200 and "text/html" in r_ui.headers.get("content-type", "") and len(r_ui.text) > 100,
                {"status": r_ui.status_code, "bytes": len(r_ui.content)},
            )

            # 3. GET /api/version
            r_ver = client.get("/api/version")
            ver_json = r_ver.json() if r_ver.status_code == 200 else {}
            record("GET /api/version", r_ver.status_code == 200 and bool(ver_json.get("version")), ver_json)

            # 4. GET /api/tags e seleção do modelo
            r_tags = client.get("/api/tags")
            tags_json = r_tags.json() if r_tags.status_code == 200 else {}
            models = tags_json.get("models") or []
            model_names = [m["name"] for m in models if isinstance(m, dict) and "name" in m]
            record("GET /api/tags", r_tags.status_code == 200 and len(model_names) > 0, {"count": len(model_names), "models": model_names})

            if not model_names:
                raise RuntimeError("Nenhum modelo disponível em /api/tags para executar o E2E.")

            model = "qwen2.5:3b" if "qwen2.5:3b" in model_names else model_names[0]
            results["model"] = model

            # 5. POST /api/show
            r_show = client.post("/api/show", json={"model": model})
            show_json = r_show.json() if r_show.status_code == 200 else {}
            record(
                "POST /api/show",
                r_show.status_code == 200 and "details" in show_json and "model_info" in show_json,
                {"status": r_show.status_code, "family": (show_json.get("details") or {}).get("family")},
            )

            # 6. POST /api/generate (stream=False)
            r_gen = client.post(
                "/api/generate",
                json={
                    "model": model,
                    "prompt": "Responda apenas com uma frase curta: qual a capital do Brasil?",
                    "stream": False,
                    "options": {"num_predict": 32, "temperature": 0.1},
                },
            )
            gen_json = r_gen.json() if r_gen.status_code == 200 else {}
            gen_text = (gen_json.get("response") or "").strip()
            gen_ec = int(gen_json.get("eval_count") or 0)
            gen_ed_ns = int(gen_json.get("eval_duration") or 0)
            gen_tps = round(gen_ec / (gen_ed_ns / 1e9), 2) if (gen_ec > 0 and gen_ed_ns > 0) else 0.0
            record(
                "POST /api/generate (non-stream)",
                r_gen.status_code == 200 and bool(gen_text) and gen_ec > 0,
                {
                    "status": r_gen.status_code,
                    "eval_count": gen_ec,
                    "tok_per_sec": gen_tps,
                    "response_preview": gen_text[:80],
                },
            )

            # 7. POST /api/generate (stream=True)
            t0 = time.perf_counter()
            ttft_gen_ms: Optional[float] = None
            gen_chunks: List[str] = []
            gen_final: Dict[str, Any] = {}
            with client.stream(
                "POST",
                "/api/generate",
                json={
                    "model": model,
                    "prompt": "Conte de 1 a 5 em uma linha.",
                    "stream": True,
                    "options": {"num_predict": 32, "temperature": 0.1},
                },
            ) as resp:
                gen_stream_status = resp.status_code
                for line in resp.iter_lines():
                    if not line:
                        continue
                    obj = json.loads(line)
                    txt = obj.get("response") or ""
                    if txt:
                        if ttft_gen_ms is None:
                            ttft_gen_ms = round((time.perf_counter() - t0) * 1000.0, 1)
                        gen_chunks.append(txt)
                    if obj.get("done"):
                        gen_final = obj
            stream_gen_text = "".join(gen_chunks).strip()
            s_gen_ec = int(gen_final.get("eval_count") or 0)
            s_gen_ed = int(gen_final.get("eval_duration") or 0)
            s_gen_tps = round(s_gen_ec / (s_gen_ed / 1e9), 2) if (s_gen_ec > 0 and s_gen_ed > 0) else 0.0
            record(
                "POST /api/generate (stream)",
                gen_stream_status == 200 and bool(stream_gen_text) and s_gen_ec > 0 and (ttft_gen_ms or 0) > 0,
                {
                    "status": gen_stream_status,
                    "eval_count": s_gen_ec,
                    "tok_per_sec": s_gen_tps,
                    "ttft_ms": ttft_gen_ms,
                    "response_preview": stream_gen_text[:80],
                },
            )

            # 8. POST /api/chat (stream=True)
            t0 = time.perf_counter()
            ttft_chat_ms: Optional[float] = None
            chat_chunks: List[str] = []
            chat_final: Dict[str, Any] = {}
            with client.stream(
                "POST",
                "/api/chat",
                json={
                    "model": model,
                    "messages": [{"role": "user", "content": "Diga apenas: Olá NovaLLM."}],
                    "stream": True,
                    "options": {"num_predict": 24, "temperature": 0.1},
                },
            ) as resp:
                chat_status = resp.status_code
                for line in resp.iter_lines():
                    if not line:
                        continue
                    obj = json.loads(line)
                    txt = (obj.get("message") or {}).get("content") or ""
                    if txt:
                        if ttft_chat_ms is None:
                            ttft_chat_ms = round((time.perf_counter() - t0) * 1000.0, 1)
                        chat_chunks.append(txt)
                    if obj.get("done"):
                        chat_final = obj
            chat_text = "".join(chat_chunks).strip()
            c_ec = int(chat_final.get("eval_count") or 0)
            c_ed = int(chat_final.get("eval_duration") or 0)
            c_tps = round(c_ec / (c_ed / 1e9), 2) if (c_ec > 0 and c_ed > 0) else 0.0
            record(
                "POST /api/chat (stream)",
                chat_status == 200
                and bool(chat_text)
                and c_ec > 0
                and int(chat_final.get("total_duration") or 0) > 0
                and (ttft_chat_ms or 0) > 0,
                {
                    "status": chat_status,
                    "eval_count": c_ec,
                    "tok_per_sec": c_tps,
                    "ttft_ms": ttft_chat_ms,
                    "total_duration_ns": chat_final.get("total_duration"),
                    "response_preview": chat_text[:80],
                },
            )

            # 9. POST /v1/chat/completions (OpenAI compatível)
            r_oai = client.post(
                "/v1/chat/completions",
                json={
                    "model": model,
                    "messages": [{"role": "user", "content": "Responda apenas 'OK'."}],
                    "max_tokens": 16,
                    "temperature": 0.1,
                    "stream": False,
                },
            )
            oai_json = r_oai.json() if r_oai.status_code == 200 else {}
            oai_content = (((oai_json.get("choices") or [{}])[0]).get("message") or {}).get("content") or ""
            record(
                "POST /v1/chat/completions",
                r_oai.status_code == 200 and bool(oai_content.strip()),
                {"status": r_oai.status_code, "response_preview": oai_content.strip()[:80]},
            )

            # 10. GET /v1/nova/health (captura backend, active_ngl, engine_ram_mb, vram_used_mb, pid)
            r_health = client.get("/v1/nova/health")
            health_json = r_health.json() if r_health.status_code == 200 else {}
            eng_info = health_json.get("engine") or {}
            mem_info = eng_info.get("memory") or {}
            has_gpu = float(mem_info.get("vram_total_mb") or 0) > 0
            active_ngl = int(eng_info.get("active_ngl") or 0)
            vram_loaded_mb = float(mem_info.get("vram_used_mb") or 0)
            loaded_pid = eng_info.get("pid")
            health_ok = (
                r_health.status_code == 200
                and eng_info.get("running") is True
                and bool(eng_info.get("backend"))
                and eng_info.get("engine_ram_mb") is not None
                and (not has_gpu or "vram_used_mb" in mem_info)
            )
            record(
                "GET /v1/nova/health",
                health_ok,
                {
                    "backend": eng_info.get("backend"),
                    "active_ngl": active_ngl,
                    "engine_ram_mb": eng_info.get("engine_ram_mb"),
                    "vram_used_mb": vram_loaded_mb,
                    "pid": loaded_pid,
                },
            )

            # 11. GET /api/ps
            r_ps = client.get("/api/ps")
            ps_json = r_ps.json() if r_ps.status_code == 200 else {}
            ps_models = ps_json.get("models") or []
            ps_first = ps_models[0] if ps_models else {}
            ps_vram = int(ps_first.get("size_vram") or 0)
            ps_ok = (
                r_ps.status_code == 200
                and len(ps_models) == 1
                and ps_first.get("name") == model
                and (not (has_gpu and active_ngl > 0) or ps_vram > 0)
            )
            record(
                "GET /api/ps",
                ps_ok,
                {"loaded_model": ps_first.get("name"), "size_vram": ps_vram, "has_gpu": has_gpu},
            )

            # 12. POST /api/unload + confirmação de queda de VRAM e ausência de zumbis llama-server.exe
            r_unload = client.post("/api/unload")
            unload_json = r_unload.json() if r_unload.status_code == 200 else {}
            mem_after = unload_json.get("memory") or {}
            vram_after_mb = float(mem_after.get("vram_used_mb") or 0)

            # Aguarda até 2s para garantir liberação de processo no SO
            deadline = time.time() + 2.0
            pid_still_alive = bool(loaded_pid and psutil.pid_exists(int(loaded_pid)))
            child_llamas = _llama_children(proc.pid)
            while (pid_still_alive or child_llamas) and time.time() < deadline:
                time.sleep(0.15)
                pid_still_alive = bool(loaded_pid and psutil.pid_exists(int(loaded_pid)))
                child_llamas = _llama_children(proc.pid)

            vram_dropped = (vram_after_mb < vram_loaded_mb) if (has_gpu and active_ngl > 0) else True
            unload_ok = (
                r_unload.status_code == 200
                and unload_json.get("unloaded") is True
                and vram_dropped
                and not pid_still_alive
                and len(child_llamas) == 0
            )
            record(
                "POST /api/unload",
                unload_ok,
                {
                    "unloaded": unload_json.get("unloaded"),
                    "vram_before_mb": vram_loaded_mb,
                    "vram_after_mb": vram_after_mb,
                    "vram_dropped": vram_dropped,
                    "pid_still_alive": pid_still_alive,
                    "zombie_children": child_llamas,
                },
            )

    except Exception as exc:
        record("exception", False, {"error": str(exc)})
    finally:
        _terminate_tree(proc)
        if proc.stderr is not None:
            try:
                proc.stderr.close()
            except OSError:
                pass

    results["all_passed"] = len(failures) == 0
    results["failures"] = failures
    print(json.dumps(results, indent=2, ensure_ascii=False))
    return 0 if results["all_passed"] else 1


if __name__ == "__main__":
    sys.exit(main())

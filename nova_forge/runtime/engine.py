"""Motor de inferência profissional gerenciando llama-server com GPU CUDA/Vulkan, Windows Job Object, concorrência segura e Memory Guard."""

from __future__ import annotations

import asyncio
import atexit
import ctypes
import logging
import os
import shutil
import socket
import subprocess
import sys
import threading
import time
import weakref
from collections import deque
from contextlib import asynccontextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import AsyncIterator, Deque, Dict, List, Optional, Tuple

import httpx
import psutil

from .registry import ModelEntry

logger = logging.getLogger("nova_forge.runtime.engine")

_CREATION_FLAGS = getattr(subprocess, "CREATE_NO_WINDOW", 0)
_MEM_CACHE: Tuple[float, Dict[str, object]] = (0.0, {})
_MEM_CACHE_LOCK = threading.Lock()

# Custo real em bytes por elemento de KV-cache conforme quantização GGML
_KV_BYTES_PER_ELEM: Dict[str, float] = {
    "f32": 4.0,
    "f16": 2.0,
    "bf16": 2.0,
    "q8_0": 1.0625,
    "q5_1": 0.75,
    "q5_0": 0.6875,
    "q4_1": 0.625,
    "q4_0": 0.5625,
}


# ---------------------------------------------------------------------------
# Windows Job Object (garante ZERO processos llama-server órfãos mesmo em crash/taskkill)
# ---------------------------------------------------------------------------
class _JOBOBJECT_BASIC_LIMIT_INFORMATION(ctypes.Structure):
    _fields_ = [
        ("PerProcessUserTimeLimit", ctypes.c_int64),
        ("PerJobUserTimeLimit", ctypes.c_int64),
        ("LimitFlags", ctypes.c_uint32),
        ("MinimumWorkingSetSize", ctypes.c_size_t),
        ("MaximumWorkingSetSize", ctypes.c_size_t),
        ("ActiveProcessLimit", ctypes.c_uint32),
        ("Affinity", ctypes.c_size_t),
        ("PriorityClass", ctypes.c_uint32),
        ("SchedulingClass", ctypes.c_uint32),
    ]


class _IO_COUNTERS(ctypes.Structure):
    _fields_ = [
        ("ReadOperationCount", ctypes.c_uint64),
        ("WriteOperationCount", ctypes.c_uint64),
        ("OtherOperationCount", ctypes.c_uint64),
        ("ReadTransferCount", ctypes.c_uint64),
        ("WriteTransferCount", ctypes.c_uint64),
        ("OtherTransferCount", ctypes.c_uint64),
    ]


class _JOBOBJECT_EXTENDED_LIMIT_INFORMATION(ctypes.Structure):
    _fields_ = [
        ("BasicLimitInformation", _JOBOBJECT_BASIC_LIMIT_INFORMATION),
        ("IoInfo", _IO_COUNTERS),
        ("ProcessMemoryLimit", ctypes.c_size_t),
        ("JobMemoryLimit", ctypes.c_size_t),
        ("PeakProcessMemoryUsed", ctypes.c_size_t),
        ("PeakJobMemoryUsed", ctypes.c_size_t),
    ]


_JOB_OBJECT_EXTENDED_LIMIT_INFO = 9
_JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE = 0x00002000


class _WindowsJobObject:
    """Mantém um Job Object Win32/Win64 com KILL_ON_JOB_CLOSE e fallback gracioso."""

    def __init__(self) -> None:
        self._handle: Optional[int] = None
        if sys.platform != "win32":
            return
        try:
            k32 = ctypes.windll.kernel32
            k32.CreateJobObjectW.argtypes = [ctypes.c_void_p, ctypes.c_wchar_p]
            k32.CreateJobObjectW.restype = ctypes.c_void_p
            k32.SetInformationJobObject.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_uint32]
            k32.SetInformationJobObject.restype = ctypes.c_int
            k32.AssignProcessToJobObject.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
            k32.AssignProcessToJobObject.restype = ctypes.c_int
            k32.CloseHandle.argtypes = [ctypes.c_void_p]
            k32.CloseHandle.restype = ctypes.c_int

            h = k32.CreateJobObjectW(None, None)
            if not h:
                return
            info = _JOBOBJECT_EXTENDED_LIMIT_INFORMATION()
            info.BasicLimitInformation.LimitFlags = _JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
            ok = k32.SetInformationJobObject(
                ctypes.c_void_p(h),
                _JOB_OBJECT_EXTENDED_LIMIT_INFO,
                ctypes.byref(info),
                ctypes.sizeof(info),
            )
            if not ok:
                k32.CloseHandle(ctypes.c_void_p(h))
                return
            self._handle = int(h)
        except Exception as exc:
            logger.debug("Windows Job Object indisponível (fallback para process tree): %s", exc)
            self._handle = None

    @property
    def active(self) -> bool:
        return self._handle is not None

    def assign(self, proc: subprocess.Popen) -> bool:
        if not self._handle or sys.platform != "win32":
            return False
        raw_handle = getattr(proc, "_handle", None)
        if not raw_handle:
            return False
        try:
            k32 = ctypes.windll.kernel32
            ok = k32.AssignProcessToJobObject(ctypes.c_void_p(self._handle), ctypes.c_void_p(int(raw_handle)))
            if not ok:
                logger.debug("AssignProcessToJobObject retornou False (fallback para process tree)")
            return bool(ok)
        except Exception as exc:
            logger.debug("Falha ao associar processo ao Job Object: %s", exc)
            return False

    def close(self) -> None:
        if self._handle and sys.platform == "win32":
            h = self._handle
            self._handle = None
            try:
                ctypes.windll.kernel32.CloseHandle(ctypes.c_void_p(h))
            except Exception:
                pass


def find_llama_server() -> Optional[Path]:
    """Localiza llama-server.exe via env, PATH ou instalação local do Ollama."""
    env_bin = os.environ.get("NOVA_LLAMA_SERVER")
    if env_bin and Path(env_bin).is_file():
        return Path(env_bin).resolve()

    in_path = shutil.which("llama-server")
    if in_path:
        return Path(in_path).resolve()

    candidates = [
        Path(os.environ.get("LOCALAPPDATA", "")) / "Programs" / "Ollama" / "lib" / "ollama" / "llama-server.exe",
        Path(__file__).resolve().parents[2] / "bin" / "llama-server.exe",
    ]
    for c in candidates:
        if c.is_file():
            return c.resolve()
    return None


def _pick_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def get_system_memory(cache_ttl: float = 0.0) -> Dict[str, object]:
    global _MEM_CACHE
    now = time.monotonic()
    if cache_ttl > 0:
        with _MEM_CACHE_LOCK:
            if (now - _MEM_CACHE[0]) < cache_ttl and _MEM_CACHE[1]:
                return dict(_MEM_CACHE[1])

    vm = psutil.virtual_memory()
    info: Dict[str, object] = {
        "ram_total_mb": round(vm.total / (1024 * 1024), 1),
        "ram_available_mb": round(vm.available / (1024 * 1024), 1),
        "ram_used_percent": round(vm.percent, 1),
    }
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=name,memory.total,memory.free,memory.used",
                "--format=csv,noheader,nounits",
            ],
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=2,
            creationflags=_CREATION_FLAGS,
        ).strip()
        if out:
            parts = [p.strip() for p in out.splitlines()[0].split(",")]
            if len(parts) == 4:
                info["gpu_name"] = parts[0]
                info["vram_total_mb"] = float(parts[1])
                info["vram_free_mb"] = float(parts[2])
                info["vram_used_mb"] = float(parts[3])
    except (OSError, subprocess.SubprocessError, ValueError):
        pass

    with _MEM_CACHE_LOCK:
        _MEM_CACHE = (now, dict(info))
    return info


async def get_system_memory_async(cache_ttl: float = 2.0) -> Dict[str, object]:
    return await asyncio.to_thread(get_system_memory, cache_ttl)


def estimate_kv_cache_mb_per_layer(
    ctx_size: int,
    kv_cache_type: str = "q8_0",
    head_count_kv: int = 0,
    head_dim: int = 0,
) -> float:
    """Calcula custo real de KV-cache por camada (K + V) em MiB usando metadados do GGUF."""
    b_kv = _KV_BYTES_PER_ELEM.get((kv_cache_type or "q8_0").lower(), 1.0625)
    if head_count_kv > 0 and head_dim > 0:
        return (2.0 * head_count_kv * head_dim * ctx_size * b_kv) / (1024.0 * 1024.0)
    # Fallback conservador quando GGUF não informa heads (assume 4 KV heads × dim 128)
    return (2.0 * 4 * 128 * ctx_size * b_kv) / (1024.0 * 1024.0)


def estimate_gpu_layers(
    model_size_bytes: int,
    vram_free_mb: float,
    requested_ngl: int,
    model_layer_count: int = 0,
    ctx_size: int = 2048,
    kv_cache_type: str = "q8_0",
    head_count_kv: int = 0,
    head_dim: int = 0,
) -> int:
    """Calcula offload exato e seguro por camada (pesos + KV-cache real) para GPUs modestas."""
    if requested_ngl <= 0 or vram_free_mb <= 640:
        return 0

    model_mb = model_size_bytes / (1024.0 * 1024.0)
    # Reserva fixa para compute buffer CUDA/Vulkan + Windows DWM (~450 MiB)
    reserve_mb = 450.0
    usable_mb = max(0.0, vram_free_mb - reserve_mb)
    if usable_mb <= 0:
        return 0

    total_layers = model_layer_count if model_layer_count > 0 else 36
    kv_per_layer_mb = estimate_kv_cache_mb_per_layer(
        ctx_size=ctx_size,
        kv_cache_type=kv_cache_type,
        head_count_kv=head_count_kv,
        head_dim=head_dim,
    )
    # Overhead de embeddings/output head (~10% dos pesos, distribuído + margem)
    weight_per_layer_mb = model_mb / float(total_layers)
    cost_per_layer_mb = weight_per_layer_mb + kv_per_layer_mb

    total_needed_mb = model_mb + (kv_per_layer_mb * total_layers)
    if total_needed_mb <= usable_mb:
        return min(requested_ngl, total_layers + 1) if model_layer_count > 0 else requested_ngl

    if cost_per_layer_mb <= 0:
        return 0
    fit_layers = int(usable_mb // cost_per_layer_mb)
    if fit_layers <= 0:
        return 0
    return min(requested_ngl, total_layers, fit_layers)


def _terminate_process_tree(proc: subprocess.Popen, wait_timeout: float = 5.0) -> None:
    """Encerra o processo filho e quaisquer subprocessos derivados sem deixar zumbis no Windows."""
    if proc.poll() is not None:
        return
    try:
        parent = psutil.Process(proc.pid)
        children = parent.children(recursive=True)
    except psutil.Error:
        children = []

    for child in children:
        try:
            child.terminate()
        except psutil.Error:
            pass

    try:
        proc.terminate()
        proc.wait(timeout=wait_timeout)
    except subprocess.TimeoutExpired:
        for child in children:
            try:
                child.kill()
            except psutil.Error:
                pass
        try:
            proc.kill()
            proc.wait(timeout=3)
        except (OSError, subprocess.SubprocessError):
            pass
    except OSError:
        pass


def _weak_shutdown(ref: weakref.ReferenceType["LlamaEngine"]) -> None:
    inst = ref()
    if inst is not None:
        inst.shutdown_sync()


@dataclass
class EngineConfig:
    ctx_size: int = 2048
    max_ctx_size: int = 8192
    n_gpu_layers: int = 99
    threads: int = max(2, (os.cpu_count() or 4) // 2)
    kv_cache_type: str = "q8_0"
    flash_attn: bool = True
    reasoning_budget: int = 256  # limita <think> no C++ llama-server para nunca esgotar max_tokens antes da resposta
    ubatch_size: int = 256
    cache_ram_mb: int = 256  # evita o default de 8192 MiB do llama-server
    keep_alive_seconds: int = 300
    min_free_ram_mb: int = 1024
    startup_timeout_seconds: int = 60
    model_switch_wait_seconds: int = 120


class LlamaEngine:
    """Controla no máximo 1 processo llama-server por vez, com Job Object, fila segura e Memory Guard."""

    def __init__(self, config: Optional[EngineConfig] = None) -> None:
        self.config = config or EngineConfig()
        self.binary = find_llama_server()
        self._cond = asyncio.Condition()
        self._switching: bool = False
        self._proc: Optional[subprocess.Popen] = None
        self._port: Optional[int] = None
        self._loaded_model: Optional[ModelEntry] = None
        self._loaded_mode: str = "chat"  # "chat" | "embedding"
        self._backend_label: str = "cpu"
        self._active_ngl: int = 0
        self._active_ctx: int = self.config.ctx_size
        self._last_used_mono: float = 0.0
        self._loaded_at_mono: float = 0.0
        self._last_load_duration_ns: int = 0
        self._in_flight: int = 0
        self._keep_alive_override: Optional[float] = None
        self._stderr_tail: Deque[str] = deque(maxlen=80)
        self._stderr_thread: Optional[threading.Thread] = None
        self._total_requests: int = 0
        self._total_tokens: int = 0
        self._last_tok_per_sec: float = 0.0
        self._last_ttft_ms: float = 0.0
        self._job = _WindowsJobObject()
        atexit.register(_weak_shutdown, weakref.ref(self))

    @property
    def base_url(self) -> Optional[str]:
        if self._port is None:
            return None
        return f"http://127.0.0.1:{self._port}"

    @property
    def is_running(self) -> bool:
        return self._proc is not None and self._proc.poll() is None

    @property
    def is_busy(self) -> bool:
        return self._in_flight > 0 or self._switching

    @property
    def loaded_model(self) -> Optional[ModelEntry]:
        return self._loaded_model if self.is_running else None

    @property
    def loaded_mode(self) -> Optional[str]:
        return self._loaded_mode if self.is_running else None

    @property
    def active_ctx(self) -> int:
        return self._active_ctx if self.is_running else 0

    @property
    def last_load_duration_ns(self) -> int:
        return self._last_load_duration_ns

    def record_metrics(self, tokens: int = 0, tok_per_sec: float = 0.0, ttft_ms: float = 0.0) -> None:
        self._total_requests += 1
        if tokens > 0:
            self._total_tokens += tokens
        if tok_per_sec > 0:
            self._last_tok_per_sec = round(tok_per_sec, 2)
        if ttft_ms > 0:
            self._last_ttft_ms = round(ttft_ms, 1)

    def estimated_vram_bytes(self) -> int:
        if not self.loaded_model or self._active_ngl <= 0:
            return 0
        total_layers = self.loaded_model.layer_count if self.loaded_model.layer_count > 0 else 36
        if self._active_ngl >= total_layers:
            return self.loaded_model.size_bytes
        return int(self.loaded_model.size_bytes * min(1.0, self._active_ngl / float(total_layers)))

    def expires_at_iso(self) -> str:
        ka = self._effective_keep_alive()
        if ka < 0:
            return "2099-12-31T23:59:59Z"
        idle = (time.monotonic() - self._last_used_mono) if self._last_used_mono else 0.0
        remaining = max(0.0, ka - idle)
        exp = time.time() + remaining
        return datetime.fromtimestamp(exp, tz=timezone.utc).isoformat().replace("+00:00", "Z")

    def _effective_keep_alive(self) -> float:
        if self._keep_alive_override is not None:
            return self._keep_alive_override
        return float(self.config.keep_alive_seconds)

    def set_keep_alive(self, seconds: Optional[float]) -> None:
        if seconds is not None:
            self._keep_alive_override = seconds

    def _backend_candidates(self) -> List[Tuple[str, Optional[Path], bool]]:
        """Ordem de preferência: CUDA v12 -> CUDA v13 -> Vulkan -> CPU."""
        cands: List[Tuple[str, Optional[Path], bool]] = []
        if self.binary:
            parent = self.binary.parent
            if self.config.n_gpu_layers > 0:
                for label, dll in (
                    ("cuda_v12", "ggml-cuda.dll"),
                    ("cuda_v13", "ggml-cuda.dll"),
                    ("vulkan", "ggml-vulkan.dll"),
                ):
                    bdir = parent / label
                    if (bdir / dll).is_file():
                        cands.append((label, bdir, True))
        cands.append(("cpu", None, False))
        return cands

    def _drain_stderr(self, stream, tail: Deque[str]) -> None:
        try:
            for raw in iter(stream.readline, b""):
                line = raw.decode("utf-8", errors="ignore").rstrip()
                if line:
                    tail.append(line)
        except (OSError, ValueError):
            pass
        finally:
            try:
                stream.close()
            except OSError:
                pass

    def resolve_target_ctx(self, model: ModelEntry, requested_ctx: Optional[int] = None) -> int:
        """Calcula o contexto alvo JÁ CAPADO (evita thrashing de cold reload quando cliente pede acima do teto)."""
        effective_max = max(self.config.max_ctx_size, self.config.ctx_size)
        if requested_ctx is not None and requested_ctx >= 256:
            desired = min(requested_ctx, effective_max)
        else:
            desired = self.config.ctx_size
            default_ctx = model.default_params.get("num_ctx")
            if isinstance(default_ctx, int) and not isinstance(default_ctx, bool) and default_ctx >= 256:
                desired = min(desired, default_ctx)
        if model.context_length > 0:
            desired = min(desired, model.context_length)
        return max(256, desired)

    def _build_command(self, model: ModelEntry, port: int, gpu_layers: int, mode: str, ctx_size: int) -> List[str]:
        assert self.binary is not None
        ubatch = min(ctx_size, 2048) if mode == "embedding" else min(self.config.ubatch_size, ctx_size)
        cmd = [
            str(self.binary),
            "-m", str(model.path),
            "--host", "127.0.0.1",
            "--port", str(port),
            "-c", str(ctx_size),
            "-t", str(self.config.threads),
            "-ngl", str(gpu_layers),
            "--ubatch-size", str(ubatch),
            "--cache-ram", str(self.config.cache_ram_mb),
            "--no-webui",
            "--parallel", "1",
        ]
        if mode == "embedding":
            cmd.append("--embedding")
        else:
            # Flags de KV-cache causal e Flash Attention aplicam-se apenas a modelos generativos
            if self.config.kv_cache_type:
                cmd.extend(["-ctk", self.config.kv_cache_type, "-ctv", self.config.kv_cache_type])
            if self.config.flash_attn:
                cmd.extend(["-fa", "on"])
            if self.config.reasoning_budget >= 0:
                cmd.extend(["--reasoning-budget", str(self.config.reasoning_budget)])
        return cmd

    def _build_env(self, backend_dir: Optional[Path]) -> Dict[str, str]:
        env = os.environ.copy()
        if self.binary:
            extra = [str(self.binary.parent)]
            if backend_dir is not None:
                extra.insert(0, str(backend_dir))
            env["PATH"] = os.pathsep.join(extra + [env.get("PATH", "")])
        return env

    async def status_async(self) -> Dict[str, object]:
        mem = await get_system_memory_async(cache_ttl=1.5)
        proc_ram = None
        if self.is_running and self._proc is not None:
            try:
                proc_ram = round(psutil.Process(self._proc.pid).memory_info().rss / (1024 * 1024), 1)
            except psutil.Error:
                proc_ram = None
        now = time.monotonic()
        return {
            "engine_binary": str(self.binary) if self.binary else None,
            "running": self.is_running,
            "job_object_active": self._job.active,
            "mode": self._loaded_mode if self.is_running else None,
            "backend": self._backend_label if self.is_running else None,
            "active_ngl": self._active_ngl if self.is_running else 0,
            "active_ctx": self._active_ctx if self.is_running else 0,
            "model_layers": self.loaded_model.layer_count if self.loaded_model else 0,
            "in_flight": self._in_flight,
            "switching": self._switching,
            "pid": self._proc.pid if self.is_running and self._proc else None,
            "engine_ram_mb": proc_ram,
            "loaded_model": self._loaded_model.name if self.loaded_model else None,
            "backend_url": self.base_url if self.is_running else None,
            "idle_seconds": round(now - self._last_used_mono, 1) if self._last_used_mono else 0.0,
            "uptime_seconds": round(now - self._loaded_at_mono, 1) if self.is_running and self._loaded_at_mono else 0.0,
            "metrics": {
                "total_requests": self._total_requests,
                "total_tokens": self._total_tokens,
                "last_tok_per_sec": self._last_tok_per_sec,
                "last_ttft_ms": self._last_ttft_ms,
            },
            "memory": mem,
            "config": {
                "ctx_size": self.config.ctx_size,
                "max_ctx_size": max(self.config.max_ctx_size, self.config.ctx_size),
                "kv_cache_type": self.config.kv_cache_type,
                "ubatch_size": self.config.ubatch_size,
                "cache_ram_mb": self.config.cache_ram_mb,
                "n_gpu_layers": self.config.n_gpu_layers,
                "keep_alive_seconds": self.config.keep_alive_seconds,
                "min_free_ram_mb": self.config.min_free_ram_mb,
            },
        }

    def _matches_loaded(self, model: ModelEntry, mode: str, target_ctx: int) -> bool:
        return (
            self.is_running
            and self._loaded_model is not None
            and self._loaded_model.name == model.name
            and self._loaded_mode == mode
            and target_ctx <= self._active_ctx
        )

    @asynccontextmanager
    async def acquire(
        self,
        model: ModelEntry,
        mode: str = "chat",
        keep_alive: Optional[float] = None,
        requested_ctx: Optional[int] = None,
    ) -> AsyncIterator[Tuple[str, int]]:
        """Garante o modelo no modo e contexto pedidos sem reter lock durante cold load e sem matar streams ativos."""
        target_ctx = self.resolve_target_ctx(model, requested_ctx)
        deadline = time.monotonic() + self.config.model_switch_wait_seconds
        base: Optional[str] = None
        load_ns = 0
        need_load = False

        async with self._cond:
            while self._switching:
                rem = deadline - time.monotonic()
                if rem <= 0:
                    raise TimeoutError("Timeout aguardando troca de modelo em andamento.")
                await asyncio.wait_for(self._cond.wait(), timeout=rem)

            if self._matches_loaded(model, mode, target_ctx):
                self._in_flight += 1
                self._last_used_mono = time.monotonic()
                if keep_alive is not None:
                    self._keep_alive_override = keep_alive
                base = self.base_url
                load_ns = 0
            else:
                self._switching = True
                need_load = True
                try:
                    while self._in_flight > 0:
                        rem = deadline - time.monotonic()
                        if rem <= 0:
                            raise TimeoutError("Timeout aguardando requisições em voo encerrarem para trocar modelo.")
                        await asyncio.wait_for(self._cond.wait(), timeout=rem)
                except BaseException:
                    self._switching = False
                    self._cond.notify_all()
                    raise

        if need_load:
            # Cold load ocorre FORA do self._cond (self._switching == True garante exclusividade)
            try:
                base, load_ns = await self._load_unlocked(model, mode, target_ctx)
            except BaseException:
                async with self._cond:
                    self._switching = False
                    self._cond.notify_all()
                raise
            async with self._cond:
                if keep_alive is not None:
                    self._keep_alive_override = keep_alive
                self._in_flight += 1
                self._last_used_mono = time.monotonic()
                self._switching = False
                self._cond.notify_all()

        assert base is not None
        try:
            yield base, load_ns
        finally:
            async with self._cond:
                self._in_flight = max(0, self._in_flight - 1)
                self._last_used_mono = time.monotonic()
                if self._in_flight == 0:
                    self._cond.notify_all()

    async def preload(
        self,
        model: ModelEntry,
        mode: str = "chat",
        keep_alive: Optional[float] = None,
        requested_ctx: Optional[int] = None,
    ) -> int:
        """Pré-carrega um modelo em memória sem executar inferência (comportamento Ollama)."""
        async with self.acquire(model, mode=mode, keep_alive=keep_alive, requested_ctx=requested_ctx) as (_base, load_ns):
            return load_ns

    async def _load_unlocked(self, model: ModelEntry, mode: str, ctx_size: int) -> Tuple[str, int]:
        if not self.binary:
            raise RuntimeError("llama-server.exe não encontrado. Defina NOVA_LLAMA_SERVER ou instale o Ollama.")

        mem = await get_system_memory_async(cache_ttl=0.0)
        if float(mem["ram_available_mb"]) < self.config.min_free_ram_mb:
            await self._unload_unlocked()
            mem = await get_system_memory_async(cache_ttl=0.0)
            if float(mem["ram_available_mb"]) < self.config.min_free_ram_mb:
                raise RuntimeError(
                    f"Memory Guard bloqueou carregamento: RAM livre {mem['ram_available_mb']} MB "
                    f"< mínimo {self.config.min_free_ram_mb} MB."
                )

        await self._unload_unlocked()

        vram_free = float(mem.get("vram_free_mb", 0.0))
        last_err = ""
        for label, backend_dir, use_gpu in self._backend_candidates():
            ngl = (
                estimate_gpu_layers(
                    model.size_bytes,
                    vram_free,
                    self.config.n_gpu_layers,
                    model_layer_count=model.layer_count,
                    ctx_size=ctx_size,
                    kv_cache_type=self.config.kv_cache_type,
                    head_count_kv=model.head_count_kv,
                    head_dim=model.head_dim,
                )
                if use_gpu
                else 0
            )
            if use_gpu and ngl <= 0:
                continue
            try:
                base, load_ns = await self._start_unlocked(model, label, backend_dir, ngl, mode, ctx_size)
                logger.info(
                    "Modelo carregado: %s | mode=%s backend=%s ngl=%d/%d ctx=%d load=%.1fms",
                    model.name,
                    mode,
                    label,
                    ngl,
                    model.layer_count,
                    ctx_size,
                    load_ns / 1_000_000,
                )
                return base, load_ns
            except RuntimeError as exc:
                last_err = f"[{label}] {exc}"
                logger.warning("Falha no backend %s: %s", label, exc)
                await self._unload_unlocked()

        raise RuntimeError(f"Falha ao iniciar llama-server em todos os backends: {last_err}")

    async def _start_unlocked(
        self,
        model: ModelEntry,
        backend_label: str,
        backend_dir: Optional[Path],
        gpu_layers: int,
        mode: str,
        ctx_size: int,
    ) -> Tuple[str, int]:
        """Inicia llama-server em variáveis locais e só commita estado após /health == 200 (imune a CancelledError)."""
        t0 = time.perf_counter_ns()
        port = _pick_free_port()
        cmd = self._build_command(model, port, gpu_layers, mode, ctx_size)
        local_tail: Deque[str] = deque(maxlen=80)

        proc = subprocess.Popen(
            cmd,
            cwd=str(backend_dir) if backend_dir is not None else str(self.binary.parent),  # type: ignore[union-attr]
            env=self._build_env(backend_dir),
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            creationflags=_CREATION_FLAGS,
        )
        self._job.assign(proc)

        err_thread: Optional[threading.Thread] = None
        if proc.stderr is not None:
            err_thread = threading.Thread(
                target=self._drain_stderr,
                args=(proc.stderr, local_tail),
                daemon=True,
                name="nova-stderr-drain",
            )
            err_thread.start()

        deadline = time.monotonic() + self.config.startup_timeout_seconds
        url = f"http://127.0.0.1:{port}/health"
        try:
            async with httpx.AsyncClient(timeout=2.0) as client:
                while time.monotonic() < deadline:
                    if proc.poll() is not None:
                        err = "\n".join(list(local_tail)[-12:])
                        raise RuntimeError(f"llama-server encerrou prematuramente: {err}")
                    try:
                        r = await client.get(url)
                        if r.status_code == 200:
                            load_ns = time.perf_counter_ns() - t0
                            # Commit atômico do estado somente após pronto
                            self._proc = proc
                            self._stderr_thread = err_thread
                            self._stderr_tail = local_tail
                            self._port = port
                            self._loaded_model = model
                            self._loaded_mode = mode
                            self._backend_label = backend_label
                            self._active_ngl = gpu_layers
                            self._active_ctx = ctx_size
                            now = time.monotonic()
                            self._loaded_at_mono = now
                            self._last_used_mono = now
                            self._last_load_duration_ns = load_ns
                            return f"http://127.0.0.1:{port}", load_ns
                    except httpx.HTTPError:
                        pass
                    await asyncio.sleep(0.15)
            raise RuntimeError(f"Timeout ({self.config.startup_timeout_seconds}s) aguardando llama-server subir.")
        except BaseException:
            # Limpa processo local mesmo em asyncio.CancelledError (evita vazamento de RAM/VRAM)
            await asyncio.to_thread(_terminate_process_tree, proc, 3.0)
            if err_thread is not None and err_thread.is_alive():
                await asyncio.to_thread(err_thread.join, 1.0)
            if proc.stderr is not None:
                try:
                    proc.stderr.close()
                except OSError:
                    pass
            raise

    async def touch(self) -> None:
        self._last_used_mono = time.monotonic()

    async def unload(self, force: bool = True) -> bool:
        """Descarrega modelo coordenando com _switching (timeout finito de 5s no force=True para não travar shutdown)."""
        if not force:
            return await self.unload_if_idle()

        deadline = time.monotonic() + 5.0
        acquired_switch = False
        async with self._cond:
            while self._switching:
                rem = deadline - time.monotonic()
                if rem <= 0:
                    break
                try:
                    await asyncio.wait_for(self._cond.wait(), timeout=rem)
                except asyncio.TimeoutError:
                    break
            if not self._switching:
                self._switching = True
                acquired_switch = True
        try:
            return await self._unload_unlocked()
        finally:
            if acquired_switch:
                async with self._cond:
                    self._switching = False
                    self._cond.notify_all()

    async def unload_if_idle(self) -> bool:
        """Descarrega apenas se não houver requisições em voo nem troca em andamento."""
        async with self._cond:
            if self._in_flight > 0 or self._switching:
                return False
            self._switching = True
        try:
            return await self._unload_unlocked()
        finally:
            async with self._cond:
                self._switching = False
                self._cond.notify_all()

    async def _unload_unlocked(self) -> bool:
        if self._proc is None:
            return False
        proc = self._proc
        err_thread = self._stderr_thread
        model_name = self._loaded_model.name if self._loaded_model else "?"
        self._proc = None
        self._stderr_thread = None
        self._port = None
        self._loaded_model = None
        self._active_ngl = 0
        self._loaded_at_mono = 0.0
        self._keep_alive_override = None

        await asyncio.to_thread(_terminate_process_tree, proc, 5.0)
        if err_thread is not None and err_thread.is_alive():
            await asyncio.to_thread(err_thread.join, 1.0)
        if proc.stderr is not None:
            try:
                proc.stderr.close()
            except OSError:
                pass
        logger.info("Modelo descarregado da RAM/VRAM: %s", model_name)
        return True

    def shutdown_sync(self) -> None:
        try:
            if self._proc is not None:
                proc = self._proc
                self._proc = None
                _terminate_process_tree(proc, wait_timeout=3.0)
                if proc.stderr is not None:
                    try:
                        proc.stderr.close()
                    except OSError:
                        pass
        finally:
            self._job.close()

    async def check_idle_and_pressure(self) -> Optional[str]:
        """Limpa processo morto ou descarrega modelo ocioso/sob pressão de RAM quando não há requisições em voo."""
        if self._proc is not None and self._proc.poll() is not None:
            if await self.unload_if_idle():
                return "dead_process_cleanup"
            return None

        if not self.is_running or self._in_flight > 0 or self._switching:
            return None

        mem = await get_system_memory_async(cache_ttl=1.5)
        if float(mem["ram_available_mb"]) < self.config.min_free_ram_mb * 0.75:
            if await self.unload_if_idle():
                return "ram_pressure"

        ka = self._effective_keep_alive()
        if ka >= 0 and (time.monotonic() - self._last_used_mono) > ka:
            if await self.unload_if_idle():
                return "idle_timeout"
        return None

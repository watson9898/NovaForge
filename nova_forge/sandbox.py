"""Sandbox de execução Python em 3 camadas para distribuição pública:
1) Allowlist positiva de módulos + bloqueio AST de gadgets/dunders;
2) Hook CPython PEP 578 (sys.addaudithook, irremovível em runtime) + builtins sanitizados em -I -B -S;
3) Contenção de kernel do SO: Win32 Job Object (ActiveProcessLimit=1, limite de RAM 256 MiB, UI restrictions) / POSIX rlimit.
"""

from __future__ import annotations

import ast
import ctypes
import os
import shutil
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, FrozenSet, List, Optional

SAFE_STDLIB_MODULES: FrozenSet[str] = frozenset({
    "abc", "array", "base64", "bisect", "cmath", "collections", "copy",
    "dataclasses", "datetime", "decimal", "enum", "fractions", "functools",
    "hashlib", "heapq", "hmac", "itertools", "json", "math", "numbers",
    "operator", "pprint", "random", "re", "statistics", "string", "textwrap",
    "typing",
})
SCIENTIFIC_MODULES: FrozenSet[str] = frozenset({"numpy", "scipy", "sympy"})

_FORBIDDEN_CALLS: FrozenSet[str] = frozenset({
    "eval", "exec", "compile", "__import__", "open", "input", "breakpoint",
    "help", "getattr", "setattr", "delattr", "vars", "globals", "locals",
    "dir", "memoryview",
})
_FORBIDDEN_ATTRS: FrozenSet[str] = frozenset({
    "__subclasses__", "__bases__", "__base__", "__mro__", "__globals__",
    "__builtins__", "__code__", "__closure__", "__loader__", "__spec__",
    "__dict__", "f_globals", "f_locals", "f_back", "f_builtins", "f_code",
    "gi_frame", "cr_frame", "ag_frame", "system", "popen", "remove",
    "unlink", "rmdir",
})

_MAX_OUTPUT_BYTES = 16 * 1024
_CREATION_FLAGS = getattr(subprocess, "CREATE_NO_WINDOW", 0) | getattr(subprocess, "BELOW_NORMAL_PRIORITY_CLASS", 0)


# ---------------------------------------------------------------------------
# Camada 3 (Windows): Win32 Job Object com memória máxima, 1 processo e bloqueio de UI/Clipboard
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


class _JOBOBJECT_BASIC_UI_RESTRICTIONS(ctypes.Structure):
    _fields_ = [("UIRestrictionsClass", ctypes.c_uint32)]


_JOB_INFO_BASIC_UI_RESTRICTIONS = 4
_JOB_INFO_EXTENDED_LIMIT = 9
_JOB_LIMIT_ACTIVE_PROCESS = 0x00000008
_JOB_LIMIT_PROCESS_MEMORY = 0x00000100
_JOB_LIMIT_JOB_MEMORY = 0x00000200
_JOB_LIMIT_DIE_ON_UNHANDLED_EXCEPTION = 0x00000400
_JOB_LIMIT_KILL_ON_JOB_CLOSE = 0x00002000
_JOB_UI_ALL_RESTRICTIONS = 0x000000FF


class _WindowsSandboxJob:
    """Contêiner de kernel Win32 por execução: teto rígido de RAM, ActiveProcessLimit=1 e UI isolada."""

    def __init__(self, max_memory_mb: int = 256) -> None:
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
            mem_bytes = max(64, int(max_memory_mb)) * 1024 * 1024
            info = _JOBOBJECT_EXTENDED_LIMIT_INFORMATION()
            info.BasicLimitInformation.LimitFlags = (
                _JOB_LIMIT_KILL_ON_JOB_CLOSE
                | _JOB_LIMIT_ACTIVE_PROCESS
                | _JOB_LIMIT_PROCESS_MEMORY
                | _JOB_LIMIT_JOB_MEMORY
                | _JOB_LIMIT_DIE_ON_UNHANDLED_EXCEPTION
            )
            info.BasicLimitInformation.ActiveProcessLimit = 1
            info.ProcessMemoryLimit = mem_bytes
            info.JobMemoryLimit = mem_bytes

            ok = k32.SetInformationJobObject(
                ctypes.c_void_p(h),
                _JOB_INFO_EXTENDED_LIMIT,
                ctypes.byref(info),
                ctypes.sizeof(info),
            )
            if not ok:
                k32.CloseHandle(ctypes.c_void_p(h))
                return

            ui = _JOBOBJECT_BASIC_UI_RESTRICTIONS(_JOB_UI_ALL_RESTRICTIONS)
            k32.SetInformationJobObject(
                ctypes.c_void_p(h),
                _JOB_INFO_BASIC_UI_RESTRICTIONS,
                ctypes.byref(ui),
                ctypes.sizeof(ui),
            )
            self._handle = int(h)
        except Exception:
            self._handle = None

    @property
    def active(self) -> bool:
        return self._handle is not None

    def assign(self, proc: subprocess.Popen) -> bool:
        if not self._handle or sys.platform != "win32":
            return False
        raw_h = getattr(proc, "_handle", None)
        if not raw_h:
            return False
        try:
            return bool(
                ctypes.windll.kernel32.AssignProcessToJobObject(
                    ctypes.c_void_p(self._handle),
                    ctypes.c_void_p(int(raw_h)),
                )
            )
        except Exception:
            return False

    def close(self) -> None:
        if self._handle and sys.platform == "win32":
            h = self._handle
            self._handle = None
            try:
                ctypes.windll.kernel32.CloseHandle(ctypes.c_void_p(h))
            except Exception:
                pass


# ---------------------------------------------------------------------------
# Camada 2: Bootstrap com hook CPython PEP 578 irremovível + builtins restritos
# ---------------------------------------------------------------------------
_BOOTSTRAP_RUNNER = r'''import builtins
import os
import sys

ALLOWED_USER = frozenset(os.environ.pop("NF_ALLOWED_MODS", "").split(","))
NEVER_IMPORT = frozenset({
    "socket", "_socket", "ssl", "_ssl", "subprocess", "_winapi", "msvcrt",
    "ctypes", "_ctypes", "winreg", "urllib", "http", "ftplib", "smtplib",
    "poplib", "imaplib", "telnetlib", "shutil", "tempfile", "webbrowser",
    "multiprocessing", "_multiprocessing", "concurrent", "sqlite3", "_sqlite3",
    "pty", "mmap",
})
STDLIB_ROOTS = tuple(
    os.path.normcase(os.path.abspath(p))
    for p in {sys.prefix, sys.base_prefix, sys.exec_prefix}
    if p
)

with open("snippet.py", "rb") as _f:
    _SRC = _f.read()
_CODE = compile(_SRC, "<sandbox>", "exec")
try:
    os.remove("snippet.py")
except OSError:
    pass

_ORIG_IMPORT = builtins.__import__
_IMP_DEPTH = 0


def _guarded_import(name, globals=None, locals=None, fromlist=(), level=0):
    global _IMP_DEPTH
    root = name.split(".")[0] if name else ""
    if root in NEVER_IMPORT:
        raise ImportError(f"Módulo bloqueado por política de segurança: '{name}'")
    if _IMP_DEPTH == 0 and level == 0 and root not in ALLOWED_USER:
        raise ImportError(f"Módulo fora da allowlist do sandbox: '{name}'")
    _IMP_DEPTH += 1
    try:
        return _ORIG_IMPORT(name, globals, locals, fromlist, level)
    finally:
        _IMP_DEPTH -= 1


_BLOCKED_EVENT_PREFIXES = (
    "socket.", "urllib.", "http.", "ftplib.", "smtplib.", "poplib.", "imaplib.",
    "telnetlib.", "subprocess.", "ctypes.", "winreg.", "msvcrt.", "mmap.",
    "shutil.", "tempfile.", "glob.", "webbrowser.", "sqlite3.",
)
_BLOCKED_EXACT_EVENTS = frozenset({
    "os.system", "os.popen", "os.spawn", "os.exec", "os.fork", "os.forkpty",
    "os.kill", "os.killpg", "os.remove", "os.unlink", "os.rmdir", "os.mkdir",
    "os.renames", "os.rename", "os.replace", "os.chmod", "os.chown",
    "os.symlink", "os.link", "os.truncate",
    "os.putenv", "os.unsetenv", "os.startfile", "code.__new__",
    "function.__new__", "sys._getframe", "sys._current_frames",
    "builtins.input", "pdb.Pdb",
})


def _is_stdlib_path(p) -> bool:
    if isinstance(p, int) or p is None:
        return False
    try:
        p_norm = os.path.normcase(os.path.abspath(os.fspath(p)))
        return p_norm.startswith(STDLIB_ROOTS)
    except Exception:
        return False


def _audit_hook(event, args):
    if event in _BLOCKED_EXACT_EVENTS or event.startswith(_BLOCKED_EVENT_PREFIXES):
        raise PermissionError(f"PEP578 audit bloqueou evento '{event}'")
    if event in ("os.listdir", "os.scandir"):
        target = args[0] if args else None
        if not _is_stdlib_path(target):
            raise PermissionError(f"PEP578 audit bloqueou listagem de diretório fora da stdlib")
    elif event == "open":
        path, mode, _flags = args[0], args[1], args[2]
        if isinstance(path, int):
            raise PermissionError("PEP578 audit bloqueou abertura de descritor bruto")
        if mode and any(c in str(mode) for c in ("w", "a", "x", "+")):
            raise PermissionError("PEP578 audit bloqueou escrita em disco no sandbox")
        if not _is_stdlib_path(path):
            raise PermissionError("PEP578 audit bloqueou leitura fora da stdlib do Python")


builtins.__import__ = _guarded_import
_SAFE_BUILTINS = dict(builtins.__dict__)
for _bad in (
    "open", "eval", "exec", "compile", "input", "breakpoint", "help",
    "getattr", "setattr", "delattr", "vars", "globals", "locals", "dir",
    "memoryview",
):
    _SAFE_BUILTINS.pop(_bad, None)
_SAFE_BUILTINS["__import__"] = _guarded_import

_NS = {"__name__": "__main__", "__builtins__": _SAFE_BUILTINS}
sys.addaudithook(_audit_hook)
exec(_CODE, _NS, _NS)
'''


@dataclass
class SandboxResult:
    allowed: bool
    executed: bool
    passed: bool
    returncode: int | None
    stdout: str
    stderr: str
    duration_ms: float
    policy_violations: List[str] = field(default_factory=list)
    linters: Dict[str, str] = field(default_factory=dict)
    isolation_layers: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "allowed": self.allowed,
            "executed": self.executed,
            "passed": self.passed,
            "returncode": self.returncode,
            "stdout": self.stdout,
            "stderr": self.stderr,
            "duration_ms": round(self.duration_ms, 1),
            "policy_violations": self.policy_violations,
            "linters": self.linters,
            "isolation_layers": self.isolation_layers,
        }


def check_ast_policy(code: str, *, allow_scientific: bool = False) -> List[str]:
    """Camada 1: Allowlist positiva de módulos + bloqueio estático de chamadas/atributos de escape."""
    if not isinstance(code, str) or len(code) > 64_000:
        return ["Código inválido ou acima do limite de 64 KB."]
    try:
        tree = ast.parse(code)
    except SyntaxError as exc:
        return [f"SyntaxError (linha {exc.lineno}): {exc.msg}"]

    allowed_mods = SAFE_STDLIB_MODULES | (SCIENTIFIC_MODULES if allow_scientific else frozenset())
    violations: List[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root = alias.name.split(".")[0]
                if root not in allowed_mods:
                    violations.append(f"Import fora da allowlist do sandbox: '{alias.name}'")
        elif isinstance(node, ast.ImportFrom):
            if node.level and node.level > 0:
                violations.append("Import relativo não permitido no sandbox.")
            elif node.module:
                root = node.module.split(".")[0]
                if root not in allowed_mods:
                    violations.append(f"Import fora da allowlist do sandbox: 'from {node.module}'")
        elif isinstance(node, ast.Attribute):
            if node.attr in _FORBIDDEN_ATTRS:
                violations.append(f"Atributo restrito bloqueado no sandbox: '.{node.attr}'")
        elif isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name) and node.func.id in _FORBIDDEN_CALLS:
                violations.append(f"Chamada restrita bloqueada no sandbox: '{node.func.id}()'")
            elif isinstance(node.func, ast.Attribute) and node.func.attr in _FORBIDDEN_ATTRS:
                violations.append(f"Método restrito bloqueado no sandbox: '.{node.func.attr}()'")
    return list(dict.fromkeys(violations))


def _optional_linter(tool: str, path: Path) -> str:
    exe = shutil.which(tool)
    if not exe:
        return "not_installed"
    try:
        res = subprocess.run(
            [exe, str(path)] if tool != "ruff" else [exe, "check", str(path)],
            capture_output=True,
            text=True,
            timeout=6,
            creationflags=_CREATION_FLAGS,
        )
        return "ok" if res.returncode == 0 else (res.stdout + res.stderr).strip()[:500]
    except (OSError, subprocess.SubprocessError) as exc:
        return f"error: {exc}"


def _make_posix_limiter(max_memory_mb: int, cpu_sec: int):
    def _apply() -> None:
        import resource

        mem_b = max(64, int(max_memory_mb)) * 1024 * 1024
        resource.setrlimit(resource.RLIMIT_CPU, (cpu_sec, cpu_sec))
        resource.setrlimit(resource.RLIMIT_AS, (mem_b, mem_b))
        resource.setrlimit(resource.RLIMIT_FSIZE, (1024 * 1024, 1024 * 1024))
        resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
        if hasattr(resource, "RLIMIT_NPROC"):
            try:
                resource.setrlimit(resource.RLIMIT_NPROC, (0, 0))
            except (ValueError, OSError):
                pass

    return _apply


def run_python_sandbox(
    code: str,
    *,
    timeout_sec: float = 4.0,
    max_memory_mb: int = 256,
    allow_scientific: bool = False,
    run_linters: bool = False,
) -> SandboxResult:
    """Executa código Python sob isolamento em 3 camadas (AST allowlist + PEP 578 C-hook + OS Job Object/rlimit)."""
    t0 = time.perf_counter()
    violations = check_ast_policy(code, allow_scientific=allow_scientific)
    if violations:
        return SandboxResult(
            allowed=False,
            executed=False,
            passed=False,
            returncode=None,
            stdout="",
            stderr="",
            duration_ms=(time.perf_counter() - t0) * 1000.0,
            policy_violations=violations,
            isolation_layers=["ast_allowlist"],
        )

    safe_timeout = max(0.2, min(float(timeout_sec), 15.0))
    allowed_mods = SAFE_STDLIB_MODULES | (SCIENTIFIC_MODULES if allow_scientific else frozenset())
    layers = ["ast_allowlist", "pep578_audit_hook"]

    with tempfile.TemporaryDirectory(prefix="nf_sbx_") as tmp:
        tmp_path = Path(tmp)
        snippet = tmp_path / "snippet.py"
        runner = tmp_path / "_runner.py"
        snippet.write_text(code, encoding="utf-8")
        runner.write_text(_BOOTSTRAP_RUNNER, encoding="utf-8")

        linters: Dict[str, str] = {}
        if run_linters:
            linters["ruff"] = _optional_linter("ruff", snippet)
            linters["mypy"] = _optional_linter("mypy", snippet)

        # Ambiente esterilizado: ZERO variáveis pessoais, chaves, HOME/USERPROFILE ou PATH do host
        env = {
            "PYTHONNOUSERSITE": "1",
            "PYTHONDONTWRITEBYTECODE": "1",
            "PYTHONUTF8": "1",
            "SYSTEMROOT": os.environ.get("SYSTEMROOT", ""),
            "TEMP": str(tmp_path),
            "TMP": str(tmp_path),
            "NF_ALLOWED_MODS": ",".join(sorted(allowed_mods)),
        }

        py_args = [sys.executable, "-I", "-B"]
        if not allow_scientific:
            py_args.append("-S")
        py_args.append(str(runner))

        job = _WindowsSandboxJob(max_memory_mb=max_memory_mb) if os.name == "nt" else None
        popen_kwargs: Dict[str, Any] = {
            "cwd": str(tmp_path),
            "env": env,
            "stdin": subprocess.DEVNULL,
            "stdout": subprocess.PIPE,
            "stderr": subprocess.PIPE,
            "creationflags": _CREATION_FLAGS,
        }
        if os.name == "posix":
            popen_kwargs["preexec_fn"] = _make_posix_limiter(max_memory_mb, max(2, int(safe_timeout) + 2))
            layers.append("posix_rlimit")

        proc: Optional[subprocess.Popen] = None
        try:
            proc = subprocess.Popen(py_args, **popen_kwargs)
            if job is not None and job.assign(proc):
                layers.append("win32_job_object")
            raw_out, raw_err = proc.communicate(timeout=safe_timeout)
            stdout = (raw_out or b"")[:_MAX_OUTPUT_BYTES].decode("utf-8", errors="replace")
            stderr = (raw_err or b"")[:_MAX_OUTPUT_BYTES].decode("utf-8", errors="replace")
            return SandboxResult(
                allowed=True,
                executed=True,
                passed=proc.returncode == 0,
                returncode=proc.returncode,
                stdout=stdout,
                stderr=stderr,
                duration_ms=(time.perf_counter() - t0) * 1000.0,
                linters=linters,
                isolation_layers=layers,
            )
        except subprocess.TimeoutExpired:
            if proc is not None:
                try:
                    proc.kill()
                    proc.communicate(timeout=2)
                except (OSError, subprocess.SubprocessError):
                    pass
            return SandboxResult(
                allowed=True,
                executed=True,
                passed=False,
                returncode=None,
                stdout="",
                stderr=f"Timeout excedido ({safe_timeout:.1f}s) no sandbox isolado.",
                duration_ms=(time.perf_counter() - t0) * 1000.0,
                linters=linters,
                isolation_layers=layers,
            )
        finally:
            if job is not None:
                job.close()

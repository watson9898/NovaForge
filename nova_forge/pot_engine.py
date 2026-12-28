"""Motor Program-of-Thought (PoT) Verificado com Guarda Dimensional SI (SymPy + Pint).

Resolve problemas abertos de física e engenharia que não cabem nas operações fixas do `math_sandbox`:
- Audita AST (zero I/O, zero rede, zero dunder/eval/exec/import arbitrário);
- Injeta apenas `math`, `sp` (SymPy), `ureg` e `Q_` (Pint UnitRegistry) em subprocesso isolado;
- Falha fechado em qualquer `DimensionalityError` (ex.: somar metros com segundos ou tensão com corrente);
- Extrai `RESULT` com valor numérico, unidade SI canônica e dimensão física para o `ProvenanceLedger`.
"""

from __future__ import annotations

import ast
from dataclasses import dataclass, field
import json
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

MAX_POT_CODE_BYTES = 16 * 1024
DEFAULT_POT_TIMEOUT = 5.0
_CREATION_FLAGS = getattr(subprocess, "CREATE_NO_WINDOW", 0) | getattr(subprocess, "BELOW_NORMAL_PRIORITY_CLASS", 0)

_FORBIDDEN_NAMES = frozenset({
    "eval", "exec", "compile", "__import__", "open", "input", "breakpoint",
    "getattr", "setattr", "delattr", "globals", "locals", "vars", "dir",
    "__builtins__", "__subclasses__", "__class__", "__bases__", "__mro__",
})
_ALLOWED_IMPORTS = frozenset({"math", "fractions", "decimal", "sympy", "pint"})


@dataclass
class PoTResult:
    passed: bool
    executed: bool
    value: float | None = None
    unit: str = "1"
    si_dimension: str = "adimensional"
    symbolic: str | None = None
    dimensional_error: bool = False
    policy_violations: list[str] = field(default_factory=list)
    stdout: str = ""
    stderr: str = ""
    duration_ms: float = 0.0
    feedback: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "operation": "pot_physics",
            "passed": self.passed,
            "executed": self.executed,
            "value": self.value,
            "unit": self.unit,
            "si_dimension": self.si_dimension,
            "symbolic": self.symbolic,
            "dimensional_error": self.dimensional_error,
            "policy_violations": list(self.policy_violations),
            "duration_ms": round(self.duration_ms, 1),
            "feedback": self.feedback,
            **({"stdout": self.stdout} if self.stdout else {}),
            **({"stderr": self.stderr} if self.stderr else {}),
        }


def audit_pot_code(code: str) -> list[str]:
    """Auditoria AST fail-closed para scripts Program-of-Thought de engenharia."""
    if not isinstance(code, str) or not code.strip():
        return ["Código Program-of-Thought vazio."]
    if len(code.encode("utf-8", errors="ignore")) > MAX_POT_CODE_BYTES:
        return ["Código PoT excede o limite de 16 KiB."]
    try:
        tree = ast.parse(code)
    except SyntaxError as exc:
        return [f"Erro de sintaxe Python (linha {exc.lineno}): {exc.msg}"]

    violations: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root = alias.name.split(".")[0]
                if root not in _ALLOWED_IMPORTS:
                    violations.append(f"Import não permitido em PoT: {alias.name}")
        elif isinstance(node, ast.ImportFrom):
            root = (node.module or "").split(".")[0]
            if root not in _ALLOWED_IMPORTS:
                violations.append(f"ImportFrom não permitido em PoT: {node.module}")
        elif isinstance(node, ast.Name) and node.id in _FORBIDDEN_NAMES:
            violations.append(f"Identificador bloqueado em PoT: {node.id}")
        elif isinstance(node, ast.Attribute) and (node.attr.startswith("__") or node.attr in ("system", "popen", "remove", "unlink")):
            violations.append(f"Atributo bloqueado em PoT: .{node.attr}")
    return sorted(set(violations))


_POT_RUNNER_SCRIPT = r'''
import json
import math
import sys
from fractions import Fraction

try:
    import sympy as sp
except ImportError:
    sp = None

try:
    import pint
    ureg = pint.UnitRegistry()
    Q_ = ureg.Quantity
except ImportError:
    pint = None
    ureg = None
    Q_ = None

user_path = sys.argv[1]
with open(user_path, "r", encoding="utf-8") as fh:
    user_code = fh.read()

safe_builtins = {
    "abs": abs, "all": all, "any": any, "bool": bool, "dict": dict,
    "enumerate": enumerate, "float": float, "int": int, "len": len,
    "list": list, "max": max, "min": min, "pow": pow, "print": print,
    "range": range, "round": round, "set": set, "sorted": sorted,
    "str": str, "sum": sum, "tuple": tuple, "zip": zip, "ValueError": ValueError,
}
ns = {
    "__builtins__": safe_builtins,
    "math": math,
    "Fraction": Fraction,
    "sp": sp,
    "sympy": sp,
    "ureg": ureg,
    "Q_": Q_,
    "pi": math.pi,
    "e": math.e,
    "sqrt": math.sqrt,
    "sin": math.sin,
    "cos": math.cos,
    "tan": math.tan,
    "log": math.log,
    "exp": math.exp,
}

out = {"ok": False}
try:
    exec(compile(user_code, "<pot>", "exec"), ns, ns)
    if "RESULT" not in ns:
        raise ValueError("O script PoT deve atribuir a resposta final à variável `RESULT`.")
    res = ns["RESULT"]
    if pint is not None and isinstance(res, ureg.Quantity):
        mag = float(res.magnitude)
        if not math.isfinite(mag):
            raise ValueError("Resultado numérico não finito (NaN/Inf).")
        out = {
            "ok": True,
            "value": round(mag, 10),
            "unit": f"{res.units:~P}" or "1",
            "si_dimension": str(res.dimensionality),
            "symbolic": None,
        }
    elif sp is not None and isinstance(res, sp.Basic):
        ev = float(res.evalf(20)) if res.is_number else None
        out = {
            "ok": True,
            "value": round(ev, 10) if (ev is not None and math.isfinite(ev)) else None,
            "unit": "1",
            "si_dimension": "adimensional",
            "symbolic": str(sp.simplify(res)),
        }
    elif isinstance(res, (int, float)) and not isinstance(res, bool):
        fv = float(res)
        if not math.isfinite(fv):
            raise ValueError("Resultado numérico não finito (NaN/Inf).")
        out = {
            "ok": True,
            "value": round(fv, 10),
            "unit": str(ns.get("RESULT_UNIT") or "1"),
            "si_dimension": "adimensional",
            "symbolic": None,
        }
    else:
        raise ValueError(f"Tipo de RESULT não suportado: {type(res).__name__}")
except Exception as exc:
    is_dim = (pint is not None and isinstance(exc, pint.DimensionalityError)) or ("DimensionalityError" in type(exc).__name__)
    out = {
        "ok": False,
        "dimensional_error": bool(is_dim),
        "error": f"{type(exc).__name__}: {exc}",
    }

print("__POT_JSON__:" + json.dumps(out, ensure_ascii=False))
'''


def run_pot_engineering(code: str, *, timeout_sec: float = DEFAULT_POT_TIMEOUT) -> PoTResult:
    """Executa um script Program-of-Thought de engenharia com guarda dimensional Pint + SymPy."""
    started = time.perf_counter()
    violations = audit_pot_code(code)
    if violations:
        return PoTResult(
            passed=False,
            executed=False,
            policy_violations=violations,
            duration_ms=(time.perf_counter() - started) * 1000.0,
            feedback="PoT bloqueado pela auditoria AST: " + " | ".join(violations),
        )

    eff_timeout = max(0.5, min(float(timeout_sec), 15.0))
    with tempfile.TemporaryDirectory(prefix="novaforge_pot_") as td:
        runner_p = Path(td) / "runner.py"
        user_p = Path(td) / "user_pot.py"
        runner_p.write_text(_POT_RUNNER_SCRIPT, encoding="utf-8")
        user_p.write_text(code, encoding="utf-8")
        try:
            proc = subprocess.run(
                [sys.executable, "-B", str(runner_p), str(user_p)],
                cwd=td,
                check=False,
                capture_output=True,
                text=True,
                timeout=eff_timeout,
                creationflags=_CREATION_FLAGS if sys.platform == "win32" else 0,
            )
        except subprocess.TimeoutExpired:
            return PoTResult(
                passed=False,
                executed=True,
                duration_ms=(time.perf_counter() - started) * 1000.0,
                feedback=f"Timeout ({eff_timeout:g}s) ao executar Program-of-Thought.",
            )

    elapsed = (time.perf_counter() - started) * 1000.0
    stdout = (proc.stdout or "").strip()
    stderr = (proc.stderr or "").strip()

    payload: dict[str, Any] | None = None
    for line in reversed(stdout.splitlines()):
        if line.startswith("__POT_JSON__:"):
            try:
                payload = json.loads(line[len("__POT_JSON__:") :])
                break
            except json.JSONDecodeError:
                pass

    if not payload or not payload.get("ok"):
        err_msg = (payload or {}).get("error") or stderr or stdout or f"PoT falhou (rc={proc.returncode})"
        dim_err = bool((payload or {}).get("dimensional_error", False))
        return PoTResult(
            passed=False,
            executed=True,
            dimensional_error=dim_err,
            stdout=stdout[:2000],
            stderr=stderr[:2000],
            duration_ms=elapsed,
            feedback=(
                f"Erro dimensional SI detectado pelo Pint: {err_msg}"
                if dim_err
                else f"Falha na execução PoT: {err_msg}"
            ),
        )

    return PoTResult(
        passed=True,
        executed=True,
        value=payload.get("value"),
        unit=str(payload.get("unit") or "1"),
        si_dimension=str(payload.get("si_dimension") or "adimensional"),
        symbolic=payload.get("symbolic"),
        stdout=stdout[:2000],
        stderr=stderr[:2000],
        duration_ms=elapsed,
        feedback=f"PoT verificado com guarda dimensional: {payload.get('value')} {payload.get('unit') or ''}".strip(),
    )

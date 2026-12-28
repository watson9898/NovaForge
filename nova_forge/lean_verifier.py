"""Verificador Formal Lean 4 do NovaForge (fail-closed, anti-sorry, ciclo IA <-> Lean).

Integra o assistente de provas Lean 4 (criado por Leonardo de Moura) ao pipeline de verificação
do NovaForge sem embutir binários pesados no repositório:
1) Detecta automaticamente `lean` / `lake` (NOVA_LEAN_BIN, PATH, ~/.elan/bin, instalações locais);
2) Audita política de solidez antes de compilar (bloqueia `sorry`, `admit`, `axiom` não autorizado,
   `unsafe`, `@[implemented_by]`, `@[extern]`, `ofReduceBool`, `trustCompiler`, `IO.Process`/`IO.FS`);
3) Executa o compilador Lean 4 em diretório temporário isolado com timeout rígido;
4) Extrai diagnósticos estruturados (linha, coluna, erro, `unsolved goals`) para retroalimentar a IA
   no ciclo de autocorreção;
5) Suporta síntese e verificação formal de invariantes de engenharia (fator de segurança, rpm->Hz,
   limites operacionais) com aritmética exata em Lean 4 puro (zero dependência da Mathlib).
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass, field
from fractions import Fraction
from pathlib import Path
from typing import Any

MAX_LEAN_CODE_BYTES = 128 * 1024
MAX_OUTPUT_BYTES = 24 * 1024
DEFAULT_TIMEOUT_SEC = 15.0
_CREATION_FLAGS = getattr(subprocess, "CREATE_NO_WINDOW", 0) | getattr(subprocess, "BELOW_NORMAL_PRIORITY_CLASS", 0)

INSTALL_HINT = (
    "Instale o Lean 4 com elan (https://lean-lang.org/lean4/doc/setup.html) "
    "ou defina a variável de ambiente NOVA_LEAN_BIN apontando para o executável `lean`."
)

# Diagnóstico padrão do compilador Lean 4: <arquivo>:<linha>:<col>: <severity>: <mensagem>
_DIAG_HEADER_RE = re.compile(
    r"^(?P<file>.+?):(?P<line>\d+):(?P<col>\d+):\s*(?P<sev>error|warning|info):\s*(?P<msg>.*)$"
)
_THEOREM_DECL_RE = re.compile(
    r"(?m)^\s*(?:(?:private|protected|noncomputable)\s+)*(theorem|lemma|example)\s+([A-Za-z_][A-Za-z0-9_'.]*)?"
)

# Regras estáticas fail-closed de solidez e segurança
_SORRY_RE = re.compile(r"\bsorry\b")
_ADMIT_RE = re.compile(r"\badmit\b")
_AXIOM_RE = re.compile(r"(?m)^\s*(?:(?:private|protected)\s+)*axiom\b")
_UNSAFE_RE = re.compile(r"\bunsafe\b")
_NATIVE_DECIDE_RE = re.compile(r"\bnative_decide\b")
_TRUST_BYPASS_RE = re.compile(
    r"(?:@\[[^\]]*\b(?:implemented_by|extern)\b[^\]]*\]|\b(?:Lean\.)?(?:ofReduceBool|trustCompiler)\b)"
)
_IO_ESCAPE_RE = re.compile(
    r"\b(?:IO\.Process|IO\.FS|System\.Process|IO\.getEnv|IO\.appPath)\b"
)


@dataclass
class LeanDiagnostic:
    severity: str  # error | warning | info
    line: int
    col: int
    message: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "severity": self.severity,
            "line": self.line,
            "col": self.col,
            "message": self.message,
        }


@dataclass
class LeanVerificationResult:
    available: bool
    executed: bool
    passed: bool
    verification_level: str  # formal_verified | formal_failed | lean_unavailable
    lean_version: str | None = None
    duration_ms: float = 0.0
    theorems_checked: list[str] = field(default_factory=list)
    policy_violations: list[str] = field(default_factory=list)
    diagnostics: list[LeanDiagnostic] = field(default_factory=list)
    stdout: str = ""
    stderr: str = ""
    feedback: str = ""
    install_hint: str | None = None
    used_project: bool = False

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "available": self.available,
            "executed": self.executed,
            "passed": self.passed,
            "verification_level": self.verification_level,
            "lean_version": self.lean_version,
            "duration_ms": round(self.duration_ms, 1),
            "theorems_checked": list(self.theorems_checked),
            "policy_violations": list(self.policy_violations),
            "diagnostics": [d.to_dict() for d in self.diagnostics],
            "feedback": self.feedback,
            "used_project": self.used_project,
        }
        if self.stdout:
            out["stdout"] = self.stdout
        if self.stderr:
            out["stderr"] = self.stderr
        if self.install_hint:
            out["install_hint"] = self.install_hint
        return out


def strip_lean_comments(code: str) -> str:
    """Remove comentários de linha (`--`) e bloco aninhado (`/- ... -/`) preservando strings e quebras de linha."""
    out: list[str] = []
    i = 0
    n = len(code)
    block_depth = 0
    in_string = False

    while i < n:
        ch = code[i]
        nxt = code[i + 1] if i + 1 < n else ""

        if block_depth > 0:
            if ch == "/" and nxt == "-":
                block_depth += 1
                i += 2
                continue
            if ch == "-" and nxt == "/":
                block_depth -= 1
                i += 2
                continue
            if ch == "\n":
                out.append("\n")
            i += 1
            continue

        if in_string:
            out.append(ch)
            if ch == "\\" and i + 1 < n:
                out.append(nxt)
                i += 2
                continue
            if ch == '"':
                in_string = False
            i += 1
            continue

        if ch == '"':
            in_string = True
            out.append(ch)
            i += 1
            continue

        if ch == "/" and nxt == "-":
            block_depth = 1
            i += 2
            continue

        if ch == "-" and nxt == "-":
            while i < n and code[i] != "\n":
                i += 1
            continue

        out.append(ch)
        i += 1

    return "".join(out)


def extract_theorem_names(code: str) -> list[str]:
    """Lista nomes de `theorem`, `lemma` e `example` declarados no trecho Lean."""
    cleaned = strip_lean_comments(code)
    names: list[str] = []
    example_idx = 0
    for kind, name in _THEOREM_DECL_RE.findall(cleaned):
        if kind == "example":
            example_idx += 1
            names.append(f"example#{example_idx}")
        elif name:
            names.append(name)
    return names


def audit_lean_policy(
    code: str,
    *,
    allow_axioms: bool = False,
    allow_sorry: bool = False,
    strict_kernel: bool = True,
) -> list[str]:
    """Auditoria estática fail-closed de solidez lógica e segurança antes de acionar o compilador Lean."""
    violations: list[str] = []
    if not isinstance(code, str) or not code.strip():
        return ["Código Lean vazio."]
    if len(code.encode("utf-8", errors="ignore")) > MAX_LEAN_CODE_BYTES:
        return [f"Código Lean excede o limite seguro de {MAX_LEAN_CODE_BYTES // 1024} KiB."]

    cleaned = strip_lean_comments(code)

    if not allow_sorry:
        if _SORRY_RE.search(cleaned):
            violations.append("Uso de `sorry` proibido: a prova está incompleta e não foi verificada.")
        if _ADMIT_RE.search(cleaned):
            violations.append("Uso de `admit` proibido: a prova está incompleta e não foi verificada.")

    if not allow_axioms and _AXIOM_RE.search(cleaned):
        violations.append("Declaração de `axiom` customizado bloqueada por padrão (evita provas triviais não fundamentadas).")

    if _UNSAFE_RE.search(cleaned):
        violations.append("Palavra-chave `unsafe` bloqueada pela política de verificação formal.")

    if _TRUST_BYPASS_RE.search(cleaned):
        violations.append("Atributo/primitiva que contorna o kernel puro do Lean bloqueado (`implemented_by`/`extern`/`trustCompiler`).")

    if strict_kernel and _NATIVE_DECIDE_RE.search(cleaned):
        violations.append("Tática `native_decide` bloqueada em modo strict_kernel (prefira `decide`, `omega` ou `rfl`).")

    if _IO_ESCAPE_RE.search(cleaned):
        violations.append("Chamada de IO/processo externo bloqueada em verificação formal (`IO.Process`/`IO.FS`).")

    return violations


def parse_lean_diagnostics(stdout: str, stderr: str) -> list[LeanDiagnostic]:
    """Extrai diagnósticos estruturados (incluindo blocos multi-linha de `unsolved goals`) da saída do Lean."""
    combined = "\n".join(part for part in (stdout, stderr) if part).splitlines()
    diags: list[LeanDiagnostic] = []
    current: LeanDiagnostic | None = None

    for raw_line in combined:
        m = _DIAG_HEADER_RE.match(raw_line)
        if m:
            if current is not None:
                current.message = current.message.strip()
                diags.append(current)
            current = LeanDiagnostic(
                severity=m.group("sev").lower(),
                line=int(m.group("line")),
                col=int(m.group("col")),
                message=m.group("msg").rstrip(),
            )
        elif current is not None:
            if raw_line.strip():
                current.message += "\n" + raw_line.rstrip()
        else:
            stripped = raw_line.strip()
            if stripped and ("error:" in stripped.lower() or "failed" in stripped.lower()):
                diags.append(LeanDiagnostic("error", 0, 0, stripped))

    if current is not None:
        current.message = current.message.strip()
        diags.append(current)
    return diags


def _candidate_bin_names(base: str) -> tuple[str, ...]:
    return (f"{base}.exe", base) if sys.platform == "win32" else (base,)


def find_lean_binary() -> Path | None:
    """Localiza o executável `lean` sem exigir configuração manual quando elan ou instalação local existe."""
    env_bin = os.environ.get("NOVA_LEAN_BIN", "").strip()
    if env_bin:
        p = Path(env_bin).expanduser()
        if p.is_file():
            return p

    for name in _candidate_bin_names("lean"):
        hit = shutil.which(name)
        if hit:
            return Path(hit)

    home = Path.home()
    root_dir = Path(__file__).resolve().parent.parent
    candidates: list[Path] = []
    for name in _candidate_bin_names("lean"):
        candidates.append(home / ".elan" / "bin" / name)
        candidates.append(root_dir / "bin" / name)
        local_lean = home / ".local" / "lean4"
        if local_lean.is_dir():
            candidates.extend(sorted(local_lean.glob("lean-*/bin/" + name), reverse=True))
            candidates.append(local_lean / "bin" / name)

    for cand in candidates:
        if cand.is_file():
            return cand
    return None


def find_lake_binary(lean_bin: Path | None = None) -> Path | None:
    """Localiza o gerenciador `lake` correspondente ao `lean` detectado."""
    env_bin = os.environ.get("NOVA_LAKE_BIN", "").strip()
    if env_bin:
        p = Path(env_bin).expanduser()
        if p.is_file():
            return p

    if lean_bin is not None:
        for name in _candidate_bin_names("lake"):
            sib = lean_bin.parent / name
            if sib.is_file():
                return sib

    for name in _candidate_bin_names("lake"):
        hit = shutil.which(name)
        if hit:
            return Path(hit)

    home = Path.home()
    for name in _candidate_bin_names("lake"):
        p = home / ".elan" / "bin" / name
        if p.is_file():
            return p
    return None


def get_lean_version(lean_bin: Path | None = None) -> str | None:
    """Consulta `lean --version` de forma segura com timeout curto."""
    binary = lean_bin or find_lean_binary()
    if binary is None:
        return None
    try:
        proc = subprocess.run(
            [str(binary), "--version"],
            check=False,
            capture_output=True,
            text=True,
            timeout=5.0,
            creationflags=_CREATION_FLAGS if sys.platform == "win32" else 0,
        )
        out = (proc.stdout or proc.stderr or "").strip().splitlines()
        return out[0].strip() if out else None
    except (OSError, subprocess.SubprocessError):
        return None


def default_lean_project_dir() -> Path | None:
    """Retorna o diretório `lean/` embutido no NovaForge caso possua lakefile."""
    cand = Path(__file__).resolve().parent.parent / "lean"
    if cand.is_dir() and ((cand / "lakefile.toml").is_file() or (cand / "lakefile.lean").is_file()):
        return cand
    return None


def detect_lean_toolchain(project_dir: Path | None = None) -> dict[str, Any]:
    """Resumo sanitizado (sem caminhos pessoais) da disponibilidade do Lean 4 para `/doctor` e MCP."""
    lean_bin = find_lean_binary()
    lake_bin = find_lake_binary(lean_bin)
    proj = project_dir or default_lean_project_dir()
    has_mathlib = False
    if proj is not None and proj.is_dir():
        for lf in ("lakefile.toml", "lakefile.lean"):
            p = proj / lf
            if p.is_file():
                try:
                    txt = p.read_text(encoding="utf-8", errors="ignore").lower()
                    if "mathlib" in txt:
                        has_mathlib = True
                except OSError:
                    pass
    version = get_lean_version(lean_bin) if lean_bin else None
    return {
        "available": lean_bin is not None,
        "lake_available": lake_bin is not None,
        "version": version,
        "engineering_library_found": proj is not None,
        "has_mathlib": has_mathlib,
        "install_hint": None if lean_bin is not None else INSTALL_HINT,
    }


def _needs_project_env(code: str) -> bool:
    cleaned = strip_lean_comments(code)
    return bool(re.search(r"(?m)^\s*import\s+(?:NovaForge|Mathlib)\b", cleaned))


def _ensure_library_built(lake_bin: Path, project_dir: Path, timeout_sec: float) -> tuple[bool, str]:
    """Compila a biblioteca `lean/` local se ainda não houver artefatos `.olean` prontos."""
    build_dir = project_dir / ".lake" / "build" / "lib"
    if build_dir.is_dir() and any(build_dir.rglob("*.olean")):
        return True, ""
    try:
        proc = subprocess.run(
            [str(lake_bin), "build"],
            cwd=str(project_dir),
            check=False,
            capture_output=True,
            text=True,
            timeout=max(20.0, timeout_sec),
            creationflags=_CREATION_FLAGS if sys.platform == "win32" else 0,
        )
        if proc.returncode == 0:
            return True, ""
        err = (proc.stderr or proc.stdout or "falha em lake build").strip()[:800]
        return False, err
    except (OSError, subprocess.SubprocessError) as exc:
        return False, str(exc)


def verify_lean_code(
    code: str,
    *,
    timeout_sec: float = DEFAULT_TIMEOUT_SEC,
    project_dir: Path | None = None,
    allow_axioms: bool = False,
    allow_sorry: bool = False,
    strict_kernel: bool = True,
) -> LeanVerificationResult:
    """Verifica formalmente um trecho de código Lean 4 (política fail-closed + compilação real)."""
    started = time.perf_counter()
    theorems = extract_theorem_names(code if isinstance(code, str) else "")

    violations = audit_lean_policy(
        code,
        allow_axioms=allow_axioms,
        allow_sorry=allow_sorry,
        strict_kernel=strict_kernel,
    )
    if violations:
        return LeanVerificationResult(
            available=find_lean_binary() is not None,
            executed=False,
            passed=False,
            verification_level="formal_failed",
            duration_ms=(time.perf_counter() - started) * 1000.0,
            theorems_checked=theorems,
            policy_violations=violations,
            feedback="Verificação formal bloqueada por política de solidez: " + " | ".join(violations),
        )

    lean_bin = find_lean_binary()
    if lean_bin is None:
        return LeanVerificationResult(
            available=False,
            executed=False,
            passed=False,
            verification_level="lean_unavailable",
            duration_ms=(time.perf_counter() - started) * 1000.0,
            theorems_checked=theorems,
            feedback="Compilador Lean 4 não encontrado no ambiente local. " + INSTALL_HINT,
            install_hint=INSTALL_HINT,
        )

    version = get_lean_version(lean_bin)
    eff_timeout = max(1.0, min(float(timeout_sec), 60.0))
    proj = project_dir if project_dir is not None else default_lean_project_dir()
    lake_bin = find_lake_binary(lean_bin)
    use_project = bool(proj is not None and lake_bin is not None and _needs_project_env(code))

    if use_project and proj is not None and lake_bin is not None:
        built_ok, build_err = _ensure_library_built(lake_bin, proj, eff_timeout)
        if not built_ok:
            return LeanVerificationResult(
                available=True,
                executed=False,
                passed=False,
                verification_level="formal_failed",
                lean_version=version,
                duration_ms=(time.perf_counter() - started) * 1000.0,
                theorems_checked=theorems,
                stderr=build_err,
                feedback=f"Falha ao preparar biblioteca Lean local (`lake build`): {build_err}",
                used_project=True,
            )

    with tempfile.TemporaryDirectory(prefix="novaforge_lean_") as td:
        src_path = Path(td) / "Check.lean"
        src_path.write_text(code, encoding="utf-8")

        if use_project and proj is not None and lake_bin is not None:
            cmd = [str(lake_bin), "env", str(lean_bin), str(src_path)]
            cwd = str(proj)
        else:
            cmd = [str(lean_bin), str(src_path)]
            cwd = td

        try:
            proc = subprocess.run(
                cmd,
                cwd=cwd,
                check=False,
                capture_output=True,
                text=True,
                timeout=eff_timeout,
                creationflags=_CREATION_FLAGS if sys.platform == "win32" else 0,
            )
        except subprocess.TimeoutExpired:
            return LeanVerificationResult(
                available=True,
                executed=True,
                passed=False,
                verification_level="formal_failed",
                lean_version=version,
                duration_ms=(time.perf_counter() - started) * 1000.0,
                theorems_checked=theorems,
                feedback=f"Tempo limite excedido ({eff_timeout:g}s) durante a verificação formal no Lean 4.",
                used_project=use_project,
            )

    stdout = (proc.stdout or "")[:MAX_OUTPUT_BYTES]
    stderr = (proc.stderr or "")[:MAX_OUTPUT_BYTES]
    diags = parse_lean_diagnostics(stdout, stderr)
    elapsed_ms = (time.perf_counter() - started) * 1000.0

    # Defesa em profundidade: mesmo que `sorry` tenha surgido via macro, o compilador avisa "uses 'sorry'"
    compiler_sorry = any("uses 'sorry'" in d.message.lower() for d in diags)
    if compiler_sorry and not allow_sorry:
        violations.append("O compilador Lean reportou uso indireto de `sorry` na demonstração.")

    errors = [d for d in diags if d.severity == "error"]
    passed = proc.returncode == 0 and len(errors) == 0 and len(violations) == 0

    if passed:
        label = ", ".join(theorems[:4]) if theorems else "módulo Lean"
        feedback = f"Verificação formal Lean 4 aprovada sem `sorry` ({label})."
    else:
        parts: list[str] = list(violations)
        for err in errors[:4]:
            loc = f"L{err.line}:{err.col}" if err.line > 0 else "erro"
            parts.append(f"[{loc}] {err.message[:260]}")
        if not parts:
            parts.append((stderr or stdout or f"Lean saiu com código {proc.returncode}").strip()[:300])
        feedback = "Falha na verificação formal Lean 4: " + " | ".join(parts)

    return LeanVerificationResult(
        available=True,
        executed=True,
        passed=passed,
        verification_level="formal_verified" if passed else "formal_failed",
        lean_version=version,
        duration_ms=elapsed_ms,
        theorems_checked=theorems,
        policy_violations=violations,
        diagnostics=diags,
        stdout=stdout.strip(),
        stderr=stderr.strip(),
        feedback=feedback,
        used_project=use_project,
    )


def verify_lean_file(
    file_path: Path,
    *,
    timeout_sec: float = DEFAULT_TIMEOUT_SEC,
    project_dir: Path | None = None,
    allow_axioms: bool = False,
    allow_sorry: bool = False,
    strict_kernel: bool = True,
) -> LeanVerificationResult:
    """Lê e verifica um arquivo `.lean` existente."""
    p = Path(file_path)
    if not p.is_file():
        return LeanVerificationResult(
            available=find_lean_binary() is not None,
            executed=False,
            passed=False,
            verification_level="formal_failed",
            feedback=f"Arquivo Lean não encontrado: {p.name}",
        )
    code = p.read_text(encoding="utf-8")
    return verify_lean_code(
        code,
        timeout_sec=timeout_sec,
        project_dir=project_dir,
        allow_axioms=allow_axioms,
        allow_sorry=allow_sorry,
        strict_kernel=strict_kernel,
    )


def _to_exact_fraction(value: Any, name: str) -> Fraction:
    if value is None or isinstance(value, bool):
        raise ValueError(f"Parâmetro '{name}' deve ser número real finito.")
    try:
        frac = Fraction(str(value).strip().replace(",", "."))
    except (ValueError, ZeroDivisionError) as exc:
        raise ValueError(f"Parâmetro '{name}' inválido para aritmética exata: {value!r}") from exc
    return frac


def _lcm(a: int, b: int) -> int:
    import math
    return abs(a * b) // math.gcd(a, b)


def synthesize_engineering_proof(payload: dict[str, Any]) -> dict[str, Any]:
    """Sintetiza um teorema Lean 4 exato para invariantes comuns de engenharia e o verifica no compilador.

    Operações suportadas (`op`):
    - `verify`: verifica código Lean arbitrário (`code`)
    - `safety_factor`: prova formalmente que `allowable >= min_fs * actual` (ex.: tensão admissível >= FS * tensão atuante)
    - `rpm_to_hz`: prova exatamente que `60 * hz = rpm` com racionais exatos
    - `bounds_check`: prova que `lower <= value <= upper` (ex.: faixa operacional segura)
    """
    if not isinstance(payload, dict):
        raise ValueError("Payload Lean deve ser um objeto JSON.")

    op = str(payload.get("op") or ("verify" if "code" in payload else "")).strip().lower()
    timeout_sec = float(payload.get("timeout_sec") or DEFAULT_TIMEOUT_SEC)
    allow_axioms = bool(payload.get("allow_axioms", False))
    strict_kernel = bool(payload.get("strict_kernel", True))

    if op in ("verify", "check", "prove"):
        code = str(payload.get("code") or "")
        rep = verify_lean_code(
            code,
            timeout_sec=timeout_sec,
            allow_axioms=allow_axioms,
            strict_kernel=strict_kernel,
        )
        return {"operation": "lean_verify", **rep.to_dict()}

    if op == "safety_factor":
        allowable = _to_exact_fraction(payload.get("allowable"), "allowable")
        actual = _to_exact_fraction(payload.get("actual"), "actual")
        min_fs = _to_exact_fraction(payload.get("min_fs", "1.5"), "min_fs")
        if actual <= 0 or allowable < 0 or min_fs <= 0:
            raise ValueError("Parâmetros de fator de segurança devem satisfazer actual > 0, allowable >= 0 e min_fs > 0.")
        # Escala exata para inteiros: allowable * denom_total >= min_fs * actual * denom_total
        prod = min_fs * actual
        scale = _lcm(allowable.denominator, prod.denominator)
        lhs_int = int(allowable * scale)
        rhs_int = int(prod * scale)
        achieved_fs = float(allowable / actual)
        lean_code = (
            "-- Teorema de fator de segurança gerado pelo NovaForge (aritmética racional exata)\n"
            f"theorem novaforge_safety_factor_ok : ({lhs_int} : Int) ≥ {rhs_int} := by\n"
            "  omega\n"
        )
        rep = verify_lean_code(lean_code, timeout_sec=timeout_sec, strict_kernel=True)
        return {
            "operation": "lean_safety_factor",
            "allowable": str(allowable),
            "actual": str(actual),
            "min_fs": str(min_fs),
            "achieved_fs": round(achieved_fs, 6),
            "meets_criterion": lhs_int >= rhs_int,
            "generated_lean": lean_code,
            **rep.to_dict(),
        }

    if op == "rpm_to_hz":
        rpm = _to_exact_fraction(payload.get("rpm"), "rpm")
        hz = _to_exact_fraction(payload.get("hz"), "hz")
        rhs = hz * 60
        scale = _lcm(rpm.denominator, rhs.denominator)
        rpm_int = int(rpm * scale)
        rhs_int = int(rhs * scale)
        lean_code = (
            "-- Verificação formal exata: rpm = 60 * Hz\n"
            f"theorem novaforge_rpm_hz_exact : ({rpm_int} : Int) = {rhs_int} := by\n"
            "  omega\n"
        )
        rep = verify_lean_code(lean_code, timeout_sec=timeout_sec, strict_kernel=True)
        return {
            "operation": "lean_rpm_to_hz",
            "rpm": str(rpm),
            "hz": str(hz),
            "expected_hz": float(rpm / 60),
            "generated_lean": lean_code,
            **rep.to_dict(),
        }

    if op == "bounds_check":
        val = _to_exact_fraction(payload.get("value"), "value")
        low = _to_exact_fraction(payload.get("lower"), "lower")
        high = _to_exact_fraction(payload.get("upper"), "upper")
        if low > high:
            raise ValueError("Intervalo inválido: lower > upper.")
        scale = _lcm(_lcm(val.denominator, low.denominator), high.denominator)
        v_i, l_i, h_i = int(val * scale), int(low * scale), int(high * scale)
        lean_code = (
            "-- Verificação formal de faixa operacional segura\n"
            f"theorem novaforge_bounds_ok : ({l_i} : Int) ≤ {v_i} ∧ ({v_i} : Int) ≤ {h_i} := by\n"
            "  omega\n"
        )
        rep = verify_lean_code(lean_code, timeout_sec=timeout_sec, strict_kernel=True)
        return {
            "operation": "lean_bounds_check",
            "value": str(val),
            "lower": str(low),
            "upper": str(high),
            "within_bounds": l_i <= v_i <= h_i,
            "generated_lean": lean_code,
            **rep.to_dict(),
        }

    raise ValueError(
        f"Operação Lean desconhecida ({op!r}). Use: 'verify', 'safety_factor', 'rpm_to_hz' ou 'bounds_check'."
    )


def compute_statement_hash(statement: str) -> str:
    """Calcula hash SHA-256 canônico do enunciado de um teorema (sem comentários/espaços extras)."""
    import hashlib

    cleaned = strip_lean_comments(statement)
    canonical = re.sub(r"\s+", " ", cleaned).strip()
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def verify_lean_with_frozen_statement(
    expected_statement: str,
    full_lean_code: str,
    *,
    timeout_sec: float = DEFAULT_TIMEOUT_SEC,
    allow_axioms: bool = False,
    strict_kernel: bool = True,
) -> dict[str, Any]:
    """Verifica prova Lean 4 garantindo que a IA não alterou o enunciado original (Statement Freeze-Hash).

    Inspirado em harnesses modernos de verificação (ex.: hardy): congela o enunciado esperado sob
    hash SHA-256 antes da compilação e falha fechado se o código submetido alterar a assinatura/proposição.
    """
    expected_clean = re.sub(r"\s+", " ", strip_lean_comments(expected_statement)).strip()
    expected_hash = compute_statement_hash(expected_statement)
    body_clean = re.sub(r"\s+", " ", strip_lean_comments(full_lean_code)).strip()

    if not expected_clean or expected_clean not in body_clean:
        return {
            "operation": "lean_verify_frozen",
            "statement_hash": expected_hash,
            "statement_preserved": False,
            "available": find_lean_binary() is not None,
            "executed": False,
            "passed": False,
            "verification_level": "formal_failed",
            "feedback": (
                "Enunciado do teorema alterado ou ausente na prova submetida "
                f"(hash esperado: {expected_hash[:12]}). A IA não pode enfraquecer o teorema original."
            ),
        }

    rep = verify_lean_code(
        full_lean_code,
        timeout_sec=timeout_sec,
        allow_axioms=allow_axioms,
        strict_kernel=strict_kernel,
    )
    return {
        "operation": "lean_verify_frozen",
        "statement_hash": expected_hash,
        "statement_preserved": True,
        **rep.to_dict(),
    }

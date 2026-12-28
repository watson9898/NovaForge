"""Verificador mecânico determinístico honesto (AST/escopo, execução sandbox segura, grounding numérico)."""

from __future__ import annotations

import ast
import builtins
import json
import math
import re
from dataclasses import dataclass, field
from html.parser import HTMLParser
from typing import Any, Dict, List, Optional, Set, Tuple

from .acceptance import run_acceptance_verification
from .claims import audit_claims
from .provenance import ProvenanceLedger, ReconciliationReport, _count_text_decimals, is_value_compatible_with_reference

CODE_BLOCK_RE = re.compile(r"```([a-zA-Z0-9_+-]*)\s*\n(.*?)```", re.DOTALL)
_NUM_EXTRACT_RE = re.compile(r"(?<![A-Za-z0-9_])-?\d+(?:[.,]\d+)?(?:[eE][+-]?\d+)?(?![A-Za-z0-9_])")

HTML5_VOID_ELEMENTS = frozenset(
    {
        "area", "base", "br", "col", "embed", "hr", "img", "input",
        "link", "meta", "param", "source", "track", "wbr",
    }
)

RISKY_PY_CALLS = frozenset({"eval", "exec", "compile", "__import__"})
_BUILTIN_NAMES = frozenset(dir(builtins))


@dataclass
class CheckResult:
    kind: str
    passed: bool
    message: str
    severity: str = "error"  # error | warning | info

    def to_dict(self) -> Dict[str, Any]:
        return {
            "kind": self.kind,
            "passed": self.passed,
            "message": self.message,
            "severity": self.severity,
        }


@dataclass
class VerificationReport:
    passed: bool
    score: float
    checks: List[CheckResult] = field(default_factory=list)
    feedback: str = ""
    verification_level: str = "static_verified"  # executed | static_verified | unverified_prose | failed
    has_contradiction: bool = False
    reconciliation: Optional[Dict[str, Any]] = None

    def to_dict(self) -> Dict[str, Any]:
        out: Dict[str, Any] = {
            "passed": self.passed,
            "score": round(self.score, 3),
            "verification_level": self.verification_level,
            "has_contradiction": self.has_contradiction,
            "checks": [c.to_dict() for c in self.checks],
            "feedback": self.feedback,
        }
        if self.reconciliation is not None:
            out["reconciliation"] = self.reconciliation
        return out


class _HTMLBalanceParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.stack: List[str] = []
        self.errors: List[str] = []
        self._in_raw_text: str = ""

    def handle_starttag(self, tag: str, attrs) -> None:
        t = tag.lower()
        if self._in_raw_text:
            return
        if t in HTML5_VOID_ELEMENTS:
            return
        self.stack.append(t)
        if t in ("script", "style"):
            self._in_raw_text = t

    def handle_startendtag(self, tag: str, attrs) -> None:
        return

    def handle_endtag(self, tag: str) -> None:
        t = tag.lower()
        if self._in_raw_text:
            if t == self._in_raw_text:
                self._in_raw_text = ""
                if self.stack and self.stack[-1] == t:
                    self.stack.pop()
            return
        if t in HTML5_VOID_ELEMENTS:
            return
        if not self.stack:
            self.errors.append(f"Tag de fechamento inesperada </{t}>")
            return
        if self.stack[-1] == t:
            self.stack.pop()
        elif t in self.stack:
            while self.stack and self.stack[-1] != t:
                unclosed = self.stack.pop()
                self.errors.append(f"Tag <{unclosed}> não fechada antes de </{t}>")
            if self.stack:
                self.stack.pop()
        else:
            self.errors.append(f"Tag de fechamento </{t}> sem abertura correspondente")


def _find_suspicious_undefined_names(tree: ast.Module) -> List[str]:
    """Detecta nomes globais obviamente indefinidos sem executar o código."""
    defined: Set[str] = set(_BUILTIN_NAMES) | {"__name__", "__file__", "__doc__", "__package__"}
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            defined.add(node.name)
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                args = node.args
                for a in (*args.posonlyargs, *args.args, *args.kwonlyargs):
                    defined.add(a.arg)
                if args.vararg:
                    defined.add(args.vararg.arg)
                if args.kwarg:
                    defined.add(args.kwarg.arg)
        elif isinstance(node, ast.Import):
            for alias in node.names:
                defined.add((alias.asname or alias.name.split(".")[0]))
        elif isinstance(node, ast.ImportFrom):
            for alias in node.names:
                if alias.name == "*":
                    return []
                defined.add(alias.asname or alias.name)
        elif isinstance(node, ast.Name) and isinstance(node.ctx, (ast.Store, ast.Del)):
            defined.add(node.id)
        elif isinstance(node, ast.ExceptHandler) and node.name:
            defined.add(node.name)
        elif isinstance(node, ast.Lambda):
            for a in (*node.args.posonlyargs, *node.args.args, *node.args.kwonlyargs):
                defined.add(a.arg)
            if node.args.vararg:
                defined.add(node.args.vararg.arg)
            if node.args.kwarg:
                defined.add(node.args.kwarg.arg)
        elif isinstance(node, ast.comprehension):
            for t in ast.walk(node.target):
                if isinstance(t, ast.Name):
                    defined.add(t.id)
    missing: List[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load) and node.id not in defined:
            missing.append(node.id)
    return sorted(set(missing))[:5]


def verify_python_code(code: str, *, execute_safe: bool = False, goal: str = "") -> List[CheckResult]:
    results: List[CheckResult] = []
    try:
        tree = ast.parse(code)
        results.append(CheckResult("python_ast", True, "Sintaxe Python AST válida"))
    except SyntaxError as exc:
        line_info = f"linha {exc.lineno}" if exc.lineno else "erro"
        results.append(CheckResult("python_ast", False, f"SyntaxError Python ({line_info}): {exc.msg}"))
        return results

    risky_found: List[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name) and node.func.id in RISKY_PY_CALLS:
                risky_found.append(node.func.id)
            elif isinstance(node.func, ast.Attribute) and node.func.attr in ("system", "popen"):
                risky_found.append(f".{node.func.attr}")
    if risky_found:
        uniq = ", ".join(sorted(set(risky_found)))
        results.append(
            CheckResult(
                "python_security",
                True,
                f"Alerta de segurança: uso de {uniq} detectado (prefira ast.literal_eval ou funções tipadas)",
                severity="warning",
            )
        )

    undef = _find_suspicious_undefined_names(tree)
    if undef:
        results.append(
            CheckResult(
                "python_undefined_name",
                True,
                f"Possíveis nomes indefinidos: {', '.join(undef)}",
                severity="warning",
            )
        )

    if execute_safe and not risky_found:
        from .sandbox import check_ast_policy, run_python_sandbox

        if not check_ast_policy(code):
            sb = run_python_sandbox(code, timeout_sec=2.5)
            if sb.executed:
                if sb.passed:
                    results.append(CheckResult("sandbox_exec", True, "Código Python executado com sucesso no sandbox isolado"))
                    if goal:
                        acc = run_acceptance_verification(code, goal, timeout_sec=2.5)
                        if acc.synthesized_count > 0 and (acc.executed or not acc.passed):
                            results.append(CheckResult("acceptance_tests", acc.passed, acc.message))
                else:
                    err_tail = (sb.stderr.strip().splitlines() or ["erro de execução"])[-1][:180]
                    results.append(CheckResult("sandbox_exec", False, f"Falha ao executar no sandbox: {err_tail}"))
    return results


def verify_numeric_grounding(text: str, math_result: Optional[Dict[str, Any]]) -> Optional[CheckResult]:
    """Confere se o resultado escalar determinístico do math_sandbox aparece fielmente na resposta textual."""
    if not isinstance(math_result, dict):
        return None
    primary_keys = ("value", "nominal_value", "shaft_freq_hz", "current_a", "max_deflection_mm", "phase_margin_deg", "determinant")
    expected_val: Optional[float] = None
    expected_key = ""
    for k in primary_keys:
        v = math_result.get(k)
        if isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(float(v)):
            expected_val = float(v)
            expected_key = k
            break
    if expected_val is None:
        return None

    found_pairs: List[Tuple[float, int]] = []
    for raw in _NUM_EXTRACT_RE.findall(text):
        try:
            found_pairs.append((float(raw.replace(",", ".")), _count_text_decimals(raw)))
        except ValueError:
            continue

    if any(is_value_compatible_with_reference(n, expected_val, decs) for n, decs in found_pairs):
        return CheckResult("numeric_grounding", True, f"Valor determinístico ({expected_key}={expected_val:g}) preservado", "info")
    return CheckResult(
        "numeric_grounding",
        False,
        f"A resposta omitiu ou contradisse o resultado determinístico verificado ({expected_key}={expected_val:g}).",
    )


def verify_json_block(raw: str) -> CheckResult:
    try:
        json.loads(raw)
        return CheckResult("json_syntax", True, "JSON válido")
    except json.JSONDecodeError as exc:
        return CheckResult("json_syntax", False, f"JSON inválido (linha {exc.lineno}, col {exc.colno}): {exc.msg}")


def verify_html_block(html: str) -> CheckResult:
    parser = _HTMLBalanceParser()
    try:
        parser.feed(html)
        parser.close()
    except Exception as exc:
        return CheckResult("html_balance", False, f"Erro ao analisar HTML: {exc}")
    if parser.stack:
        for tag in reversed(parser.stack):
            parser.errors.append(f"Tag <{tag}> não fechada")
    if parser.errors:
        return CheckResult("html_balance", False, "; ".join(parser.errors[:4]))
    return CheckResult("html_balance", True, "Estrutura HTML5 balanceada")


def verify_lean_block(code: str, *, execute_lean: bool = True) -> List[CheckResult]:
    """Audita política fail-closed de provas Lean 4 e executa o compilador Lean quando disponível."""
    from .lean_verifier import audit_lean_policy, verify_lean_code

    violations = audit_lean_policy(code)
    if violations:
        return [CheckResult("lean_policy", False, " | ".join(violations))]

    if not execute_lean:
        return [CheckResult("lean_policy", True, "Política estática Lean 4 aprovada (sem sorry/axiom/unsafe)", severity="info")]

    rep = verify_lean_code(code)
    if not rep.available:
        return [
            CheckResult(
                "lean_policy",
                True,
                "Política estática Lean 4 aprovada (compilador Lean 4 ausente no ambiente; verificação formal pendente).",
                severity="warning",
            )
        ]
    return [CheckResult("lean_formal", rep.passed, rep.feedback)]


def extract_code_blocks(text: str) -> List[Tuple[str, str]]:
    return [(lang.strip().lower(), body.strip()) for lang, body in CODE_BLOCK_RE.findall(text)]


def verify_response(
    text: str,
    extra_checks: List[CheckResult] | None = None,
    *,
    math_result: Optional[Dict[str, Any]] = None,
    ledger: Optional[ProvenanceLedger] = None,
    execute_safe_python: bool = False,
    execute_lean: bool = True,
    goal: str = "",
) -> VerificationReport:
    """Executa verificações determinísticas honestas + Lean 4 formal + testes de aceitação + reconciliação."""
    checks: List[CheckResult] = list(extra_checks or [])
    blocks = extract_code_blocks(text)
    verified_artifact = False

    for lang, body in blocks:
        if not body:
            continue
        if lang in ("py", "python"):
            checks.extend(verify_python_code(body, execute_safe=execute_safe_python, goal=goal))
            verified_artifact = True
        elif lang in ("lean", "lean4"):
            checks.extend(verify_lean_block(body, execute_lean=execute_lean))
            verified_artifact = True
        elif lang == "json":
            checks.append(verify_json_block(body))
            verified_artifact = True
        elif lang in ("html", "htm"):
            checks.append(verify_html_block(body))
            verified_artifact = True

    active_ledger = ledger
    if active_ledger is None and isinstance(math_result, dict):
        active_ledger = ProvenanceLedger()
        active_ledger.record_tool_result("math_sandbox", math_result)

    reconcil_rep: Optional[ReconciliationReport] = None
    has_contradiction = False
    if active_ledger is not None and len(text.strip()) >= 8:
        reconcil_rep = active_ledger.audit_final_text(text)
        claim_rep = audit_claims(text, active_ledger)
        has_contradiction = reconcil_rep.has_contradiction or (not claim_rep.passed)
        if reconcil_rep.has_contradiction:
            for c in reconcil_rep.contradictions[:4]:
                checks.append(CheckResult(c.code, False, c.message, severity="error"))
        if not claim_rep.passed:
            for iss in claim_rep.issues[:4]:
                checks.append(CheckResult(iss.code, False, iss.message, severity=iss.severity))
        elif not reconcil_rep.has_contradiction and (
            any(e.origin == "deterministic_tool" for e in active_ledger.entries) or active_ledger.verdicts
        ):
            checks.append(CheckResult("numeric_grounding", True, reconcil_rep.summary, severity="info"))
        if reconcil_rep.rag_leak_count > 0:
            checks.append(
                CheckResult(
                    "rag_number_leak",
                    True,
                    f"{reconcil_rep.rag_leak_count} número(s) com unidade coincidem apenas com exemplos do RAG (verifique se não foram presumidos).",
                    severity="warning",
                )
            )

    if len(checks) == len(extra_checks or []):
        non_empty = len(text.strip()) >= 12
        checks.append(
            CheckResult(
                "completeness",
                non_empty,
                "Texto presente, porém sem bloco verificável automaticamente; revisão técnica recomendada."
                if non_empty
                else "Resposta vazia ou curta demais",
                severity="info" if non_empty else "error",
            )
        )

    failed = [c for c in checks if not c.passed]
    warnings = [c for c in checks if c.passed and c.severity == "warning"]
    formal_ok = any(c.kind == "lean_formal" and c.passed for c in checks)
    executed = any(c.kind == "sandbox_exec" and c.passed for c in checks)
    acceptance_ok = any(c.kind == "acceptance_tests" and c.passed for c in checks)

    passed = len(failed) == 0
    if not passed:
        total_n = max(1, len(checks))
        score = min(0.45, max(0.0, (total_n - len(failed) - 0.15 * len(warnings)) / float(total_n)))
        level = "failed"
    elif not verified_artifact and not formal_ok and not executed and not any(c.kind in ("math_sandbox", "numeric_grounding") and c.passed for c in checks):
        score = 0.50 if not warnings else 0.40
        level = "unverified_prose"
    else:
        total_n = max(1, len(checks))
        score = max(0.0, (total_n - 0.15 * len(warnings)) / float(total_n))
        level = (
            "formal_verified"
            if formal_ok
            else ("acceptance_verified" if acceptance_ok else ("executed" if executed else "static_verified"))
        )

    feedback = ""
    if failed:
        feedback = "Corrija os erros mecânicos detectados: " + " | ".join(f"[{c.kind}] {c.message}" for c in failed[:4])
    elif warnings:
        feedback = "Avisos: " + " | ".join(c.message for c in warnings[:2])
    elif level == "unverified_prose":
        feedback = "Resposta em prosa sem código/cálculo verificável automaticamente."

    return VerificationReport(
        passed=passed,
        score=score,
        checks=checks,
        feedback=feedback,
        verification_level=level,
        has_contradiction=has_contradiction,
        reconciliation=reconcil_rep.to_dict() if reconcil_rep is not None else None,
    )

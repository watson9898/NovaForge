"""Síntese e execução determinística de testes automáticos de aceitação para código Python no sandbox de 3 camadas."""

from __future__ import annotations

import ast
import re
from dataclasses import dataclass
from typing import List, Optional, Tuple

from .domain_router import normalize
from .sandbox import check_ast_policy, run_python_sandbox

_EXCEPTIONS_MAP = {
    "valueerror": "ValueError",
    "typeerror": "TypeError",
    "zerodivisionerror": "ZeroDivisionError",
    "keyerror": "KeyError",
    "indexerror": "IndexError",
    "runtimeerror": "RuntimeError",
    "overflowerror": "OverflowError",
}

_FUNC_NAME_IN_GOAL_RE = re.compile(
    r"(?:funcao|função|def|metodo|método)\s+(?:python\s+)?([a-zA-Z_][a-zA-Z0-9_]*)\s*\(",
    re.IGNORECASE,
)
_EXPLICIT_EQ_RE = re.compile(
    r"\b([a-zA-Z_][a-zA-Z0-9_]*)\s*\(\s*([^()]{1,60})\s*\)\s*(?:==|->|=>|=)\s*([-+]?\d+(?:\.\d+)?|True|False|'[^']*'|\"[^\"]*\")"
)


@dataclass
class AcceptanceResult:
    synthesized_count: int
    executed: bool
    passed: bool
    message: str


def _discover_functions(tree: ast.Module) -> List[Tuple[str, int, int]]:
    """Retorna [(nome, min_positional_args, total_positional_args)] das funções públicas de topo."""
    funcs: List[Tuple[str, int, int]] = []
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and not node.name.startswith("_"):
            total_pos = len(node.args.posonlyargs) + len(node.args.args)
            n_defaults = len(node.args.defaults)
            min_pos = max(0, total_pos - n_defaults)
            funcs.append((node.name, min_pos, total_pos))
    return funcs


def _detect_requested_exceptions(goal_raw: str, goal_norm: str) -> List[Tuple[str, str, str]]:
    """Extrai pares (ExceptionName, trigger_expr_python, descricao) do pedido do usuário."""
    contracts: List[Tuple[str, str, str]] = []
    low_raw = goal_raw.lower()

    found_exc: Optional[str] = None
    for k, canon in _EXCEPTIONS_MAP.items():
        if k in low_raw:
            found_exc = canon
            break
    if not found_exc and any(w in goal_norm for w in ("lance erro", "lancar erro", "levante excecao", "raise ")):
        found_exc = "ValueError"

    if not found_exc:
        return contracts

    if any(w in goal_norm for w in ("lista vazia", "vetor vazio", "sequencia vazia", "array vazio", "entrada vazia", "empty list", "vazia", "vazio")):
        contracts.append((found_exc, "[]", "lista vazia []"))
    if any(w in goal_norm for w in ("negativo", "negativa", "menor que zero", "< 0")):
        contracts.append((found_exc, "-1", "valor negativo -1"))
    if any(w in goal_norm for w in ("igual a zero", "for zero", "divisao por zero", "divisor zero")):
        contracts.append((found_exc, "0", "valor zero 0"))
    if found_exc == "TypeError" and not contracts:
        contracts.append(("TypeError", "None", "entrada None"))

    return contracts


def synthesize_acceptance_harness(code: str, goal: str) -> Tuple[str, int, Optional[str]]:
    """Gera script Python de testes de aceitação a partir dos requisitos do prompt e da assinatura AST.

    Retorna (harness_script, num_assertions, early_error).
    """
    if not goal or not goal.strip():
        return "", 0, None
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return "", 0, None

    goal_norm = normalize(goal)
    funcs = _discover_functions(tree)

    req_match = _FUNC_NAME_IN_GOAL_RE.search(goal)
    req_name = req_match.group(1) if req_match and req_match.group(1).lower() not in ("python", "que", "para", "com") else None
    if req_name:
        defined_names = {f[0] for f in funcs}
        if req_name not in defined_names:
            return "", 0, f"A função solicitada '{req_name}' não foi definida no código."

    target_fn: Optional[Tuple[str, int, int]] = None
    if req_name:
        target_fn = next((f for f in funcs if f[0] == req_name), None)
    elif len(funcs) == 1:
        target_fn = funcs[0]
    elif funcs:
        # Escolhe função cujo nome aparece no prompt ou a primeira função pública não-main
        for f in funcs:
            if f[0].lower() in goal_norm and f[0].lower() not in ("main", "test", "teste"):
                target_fn = f
                break
        if target_fn is None:
            non_main = [f for f in funcs if f[0].lower() not in ("main", "test", "teste")]
            target_fn = non_main[0] if non_main else funcs[0]

    if target_fn is None:
        return "", 0, None

    fn_name, min_args, max_args = target_fn
    assertions: List[str] = []

    # 1. Contratos de exceção explícitos (ex.: lista vazia -> ValueError, NÃO AssertionError!)
    exc_contracts = _detect_requested_exceptions(goal, goal_norm)
    if min_args <= 1 <= max_args or max_args == 0:
        for exc_cls, trig_expr, trig_desc in exc_contracts:
            assertions.append(
                "try:\n"
                f"    {fn_name}({trig_expr})\n"
                f"    raise RuntimeError('Requisito violado: {fn_name}({trig_expr}) não lançou {exc_cls} para {trig_desc}')\n"
                f"except {exc_cls}:\n"
                "    pass\n"
                "except Exception as _nf_e:\n"
                f"    raise RuntimeError('Requisito violado: para {trig_desc}, esperava {exc_cls}, mas lançou ' + type(_nf_e).__name__)"
            )

    # 2. Oráculos matemáticos/algorítmicos determinísticos quando compatíveis com aridade 1
    if min_args <= 1 and (max_args >= 1):
        # RMS / Valor eficaz
        if re.search(r"\brms\b", goal_norm) or "valor eficaz" in goal_norm or "raiz media quadratica" in goal_norm:
            assertions.append(
                "import math as _nf_m\n"
                f"_nf_r1 = float({fn_name}([3.0, 4.0]))\n"
                "if not _nf_m.isclose(_nf_r1, _nf_m.sqrt(12.5), rel_tol=1e-5, abs_tol=1e-6):\n"
                "    raise RuntimeError(f'Cálculo RMS incorreto para [3.0, 4.0]: obtido {_nf_r1}, esperado 3.5355339')\n"
                f"_nf_r2 = float({fn_name}([5.0, -5.0, 5.0, -5.0]))\n"
                "if not _nf_m.isclose(_nf_r2, 5.0, rel_tol=1e-5, abs_tol=1e-6):\n"
                "    raise RuntimeError(f'Cálculo RMS incorreto para sinais alternados [5, -5, 5, -5]: obtido {_nf_r2}, esperado 5.0')"
            )

        # Soma dos quadrados 1..n
        elif "soma_quadrados" in fn_name.lower() or ("soma" in goal_norm and ("k**2" in goal.lower() or "k^2" in goal.lower() or "quadrados de 1" in goal_norm)):
            assertions.append(
                f"if {fn_name}(1) != 1 or {fn_name}(4) != 30:\n"
                f"    raise RuntimeError(f'Soma de quadrados incorreta: {fn_name}(4) retornou {{{fn_name}(4)}}, esperado 30')"
            )

        # Fatorial
        elif "fatorial" in goal_norm or "factorial" in goal_norm:
            assertions.append(
                f"if {fn_name}(0) != 1 or {fn_name}(5) != 120:\n"
                f"    raise RuntimeError('Cálculo de fatorial incorreto para casos base n=0 ou n=5')"
            )

        # Média aritmética simples
        elif ("media" in fn_name.lower() or "mean" in fn_name.lower()) and "ponderada" not in goal_norm and "movel" not in goal_norm:
            assertions.append(
                "import math as _nf_m\n"
                f"_nf_mv = float({fn_name}([2.0, 4.0, 6.0]))\n"
                "if not _nf_m.isclose(_nf_mv, 4.0, rel_tol=1e-6):\n"
                "    raise RuntimeError(f'Média incorreta para [2, 4, 6]: obtido {_nf_mv}, esperado 4.0')"
            )

        # Número primo
        elif fn_name.lower() in ("eh_primo", "is_prime", "primo") or ("funcao" in goal_norm and "numero primo" in goal_norm):
            assertions.append(
                f"if not bool({fn_name}(2)) or not bool({fn_name}(17)) or bool({fn_name}(1)) or bool({fn_name}(15)):\n"
                f"    raise RuntimeError('Verificação de primalidade falhou em casos canônicos (1, 2, 15, 17)')"
            )

    # 3. Exemplos literais explícitos no enunciado (ex.: soma(2, 3) == 5)
    for m in _EXPLICIT_EQ_RE.finditer(goal):
        call_name, raw_args, raw_exp = m.group(1), m.group(2), m.group(3)
        if call_name != fn_name:
            continue
        try:
            # Garante que argumentos e esperado são apenas literais seguros antes de incluir no harness
            ast.literal_eval(f"({raw_args},)")
            ast.literal_eval(raw_exp)
        except Exception:
            continue
        assertions.append(
            f"_nf_got = {fn_name}({raw_args})\n"
            f"if _nf_got != {raw_exp}:\n"
            f"    raise RuntimeError(f'Exemplo do enunciado falhou: {fn_name}({raw_args}) retornou {{_nf_got!r}}, esperado {raw_exp}')"
        )

    if not assertions:
        return "", 0, None

    harness = "\n\n# --- NovaForge Automatic Acceptance Suite ---\n" + "\n".join(assertions) + "\n"
    return harness, len(assertions), None


def run_acceptance_verification(code: str, goal: str, timeout_sec: float = 3.0) -> AcceptanceResult:
    """Sintetiza e executa os testes de aceitação do pedido do usuário dentro do sandbox de 3 camadas."""
    harness, count, early_err = synthesize_acceptance_harness(code, goal)
    if early_err:
        return AcceptanceResult(synthesized_count=1, executed=False, passed=False, message=early_err)
    if count == 0 or not harness:
        return AcceptanceResult(synthesized_count=0, executed=False, passed=True, message="")

    combined = code + harness
    if check_ast_policy(combined):
        return AcceptanceResult(synthesized_count=count, executed=False, passed=True, message="")

    sb = run_python_sandbox(combined, timeout_sec=timeout_sec)
    if not sb.executed:
        return AcceptanceResult(synthesized_count=count, executed=False, passed=False, message="Sandbox recusou execução do teste de aceitação.")
    if sb.passed:
        return AcceptanceResult(
            synthesized_count=count,
            executed=True,
            passed=True,
            message=f"{count} teste(s) automático(s) de aceitação executados e aprovados no sandbox.",
        )
    err_lines = [ln.strip() for ln in sb.stderr.strip().splitlines() if ln.strip()]
    tail = err_lines[-1][:220] if err_lines else "falha nos testes de aceitação"
    return AcceptanceResult(
        synthesized_count=count,
        executed=True,
        passed=False,
        message=f"Falha nos testes automáticos de aceitação: {tail}",
    )

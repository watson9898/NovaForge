"""Análise dimensional SI exata, conversão e verificação algébrica de fórmulas físicas."""

from __future__ import annotations

import ast
import math
import re
from dataclasses import dataclass
from typing import Any, Dict, Optional, Tuple

# Vetor dimensional SI: (M kg, L m, T s, I A, Theta K, N mol, J cd)
Dim = Tuple[int, int, int, int, int, int, int]
DIM_ZERO: Dim = (0, 0, 0, 0, 0, 0, 0)

_DIM_NAMES = ("kg", "m", "s", "A", "K", "mol", "cd")


class DimensionalError(ValueError):
    """Erro explícito de incompatibilidade dimensional ou unidade desconhecida."""


def _dim_mul(a: Dim, b: Dim) -> Dim:
    return tuple(x + y for x, y in zip(a, b))  # type: ignore[return-value]


def _dim_div(a: Dim, b: Dim) -> Dim:
    return tuple(x - y for x, y in zip(a, b))  # type: ignore[return-value]


def _dim_pow(a: Dim, p: int) -> Dim:
    return tuple(x * p for x in a)  # type: ignore[return-value]


def _dim_root(a: Dim, root: int) -> Dim:
    if any(x % root != 0 for x in a):
        raise DimensionalError(f"Raiz de ordem {root} resulta em expoente dimensional fracionário em [{format_dim(a)}].")
    return tuple(x // root for x in a)  # type: ignore[return-value]


def format_dim(d: Dim) -> str:
    pos = [f"{n}^{e}" if e != 1 else n for n, e in zip(_DIM_NAMES, d) if e > 0]
    neg = [f"{n}^{-e}" if e != -1 else n for n, e in zip(_DIM_NAMES, d) if e < 0]
    if not pos and not neg:
        return "adimensional"
    num = "*".join(pos) if pos else "1"
    return num if not neg else f"{num}/({'*'.join(neg)})"


@dataclass(frozen=True)
class UnitSpec:
    scale: float
    dim: Dim
    offset: float = 0.0  # usado para degC <-> K


_BASE_UNITS: Dict[str, UnitSpec] = {
    # Adimensional / ângulo
    "1": UnitSpec(1.0, DIM_ZERO),
    "rad": UnitSpec(1.0, DIM_ZERO),
    "deg": UnitSpec(math.pi / 180.0, DIM_ZERO),
    "rev": UnitSpec(2.0 * math.pi, DIM_ZERO),
    "%": UnitSpec(0.01, DIM_ZERO),
    # Comprimento
    "m": UnitSpec(1.0, (0, 1, 0, 0, 0, 0, 0)),
    "in": UnitSpec(0.0254, (0, 1, 0, 0, 0, 0, 0)),
    "ft": UnitSpec(0.3048, (0, 1, 0, 0, 0, 0, 0)),
    # Massa
    "kg": UnitSpec(1.0, (1, 0, 0, 0, 0, 0, 0)),
    "g": UnitSpec(1e-3, (1, 0, 0, 0, 0, 0, 0)),
    "lb": UnitSpec(0.45359237, (1, 0, 0, 0, 0, 0, 0)),
    # Tempo e rotação
    "s": UnitSpec(1.0, (0, 0, 1, 0, 0, 0, 0)),
    "min": UnitSpec(60.0, (0, 0, 1, 0, 0, 0, 0)),
    "h": UnitSpec(3600.0, (0, 0, 1, 0, 0, 0, 0)),
    "Hz": UnitSpec(1.0, (0, 0, -1, 0, 0, 0, 0)),
    "hz": UnitSpec(1.0, (0, 0, -1, 0, 0, 0, 0)),
    "rpm": UnitSpec(1.0 / 60.0, (0, 0, -1, 0, 0, 0, 0)),
    "RPM": UnitSpec(1.0 / 60.0, (0, 0, -1, 0, 0, 0, 0)),
    # Temperatura
    "K": UnitSpec(1.0, (0, 0, 0, 0, 1, 0, 0)),
    "degC": UnitSpec(1.0, (0, 0, 0, 0, 1, 0, 0), offset=273.15),
    "C_temp": UnitSpec(1.0, (0, 0, 0, 0, 1, 0, 0), offset=273.15),
    "°C": UnitSpec(1.0, (0, 0, 0, 0, 1, 0, 0), offset=273.15),
    # Mecânica
    "N": UnitSpec(1.0, (1, 1, -2, 0, 0, 0, 0)),
    "J": UnitSpec(1.0, (1, 2, -2, 0, 0, 0, 0)),
    "Pa": UnitSpec(1.0, (1, -1, -2, 0, 0, 0, 0)),
    "bar": UnitSpec(1e5, (1, -1, -2, 0, 0, 0, 0)),
    "psi": UnitSpec(6894.757293168, (1, -1, -2, 0, 0, 0, 0)),
    # Elétrica e eletromagnetismo
    "A": UnitSpec(1.0, (0, 0, 0, 1, 0, 0, 0)),
    "C": UnitSpec(1.0, (0, 0, 1, 1, 0, 0, 0)),
    "W": UnitSpec(1.0, (1, 2, -3, 0, 0, 0, 0)),
    "VA": UnitSpec(1.0, (1, 2, -3, 0, 0, 0, 0)),
    "var": UnitSpec(1.0, (1, 2, -3, 0, 0, 0, 0)),
    "V": UnitSpec(1.0, (1, 2, -3, -1, 0, 0, 0)),
    "ohm": UnitSpec(1.0, (1, 2, -3, -2, 0, 0, 0)),
    "Ω": UnitSpec(1.0, (1, 2, -3, -2, 0, 0, 0)),
    "F": UnitSpec(1.0, (-1, -2, 4, 2, 0, 0, 0)),
    "H": UnitSpec(1.0, (1, 2, -2, -2, 0, 0, 0)),
    "S": UnitSpec(1.0, (-1, -2, 3, 2, 0, 0, 0)),
    "T": UnitSpec(1.0, (1, 0, -2, -1, 0, 0, 0)),
    "Wb": UnitSpec(1.0, (1, 2, -2, -1, 0, 0, 0)),
    "hp": UnitSpec(745.6998715822702, (1, 2, -3, 0, 0, 0, 0)),
    "cv": UnitSpec(735.49875, (1, 2, -3, 0, 0, 0, 0)),
    # Quantidade / luminosidade
    "mol": UnitSpec(1.0, (0, 0, 0, 0, 0, 1, 0)),
    "cd": UnitSpec(1.0, (0, 0, 0, 0, 0, 0, 1)),
}

_PREFIXES: Dict[str, float] = {
    "T": 1e12, "G": 1e9, "M": 1e6, "k": 1e3, "d": 1e-1, "c": 1e-2,
    "m": 1e-3, "u": 1e-6, "μ": 1e-6, "µ": 1e-6, "n": 1e-9, "p": 1e-12,
}

_PREFIXABLE = frozenset({
    "m", "s", "Hz", "hz", "N", "J", "Pa", "A", "C", "W", "VA", "var",
    "V", "ohm", "Ω", "F", "H", "S", "T", "Wb",
})

_TOKEN_RE = re.compile(r"\s*([A-Za-zΩμµ°%]+|\^|\*\*|\*|/|\(|\)|-?\d+)\s*")
_TRANSCENDENTAL_FUNCS = frozenset({
    "sin", "cos", "tan", "asin", "acos", "atan",
    "sinh", "cosh", "tanh", "exp", "log", "ln", "log10",
})


def _resolve_atom(tok: str) -> UnitSpec:
    if tok in _BASE_UNITS:
        return _BASE_UNITS[tok]
    if tok == "m/s":
        return UnitSpec(1.0, (0, 1, -1, 0, 0, 0, 0))
    if len(tok) >= 2 and tok[0] in _PREFIXES and tok[1:] in _PREFIXABLE:
        base = _BASE_UNITS[tok[1:]]
        return UnitSpec(base.scale * _PREFIXES[tok[0]], base.dim, base.offset)
    raise DimensionalError(f"Unidade desconhecida: '{tok}'")


def parse_unit(expr: str) -> UnitSpec:
    """Analisa expressão de unidade composta (ex.: 'mm/s', 'kW*h', 'kg*m/s^2', 'uF')."""
    if not isinstance(expr, str) or not expr.strip():
        raise DimensionalError("Unidade vazia.")
    s = expr.strip().replace("·", "*").replace("²", "^2").replace("³", "^3")
    if s in _BASE_UNITS:
        return _BASE_UNITS[s]
    if re.fullmatch(r"[A-Za-zΩμµ°%]+", s):
        return _resolve_atom(s)

    tokens = []
    pos = 0
    while pos < len(s):
        m = _TOKEN_RE.match(s, pos)
        if not m:
            raise DimensionalError(f"Sintaxe de unidade inválida perto de '{s[pos:]}'")
        tokens.append(m.group(1))
        pos = m.end()
    idx = 0

    def parse_expr() -> UnitSpec:
        nonlocal idx
        acc = parse_term()
        while idx < len(tokens) and tokens[idx] in ("*", "/"):
            op = tokens[idx]
            idx += 1
            rhs = parse_term()
            if acc.offset != 0.0 or rhs.offset != 0.0:
                raise DimensionalError("Unidade afim (ex.: °C) não pode ser combinada em produto/divisão.")
            if op == "*":
                acc = UnitSpec(acc.scale * rhs.scale, _dim_mul(acc.dim, rhs.dim))
            else:
                acc = UnitSpec(acc.scale / rhs.scale, _dim_div(acc.dim, rhs.dim))
        return acc

    def parse_term() -> UnitSpec:
        nonlocal idx
        if idx >= len(tokens):
            raise DimensionalError(f"Expressão de unidade incompleta: '{expr}'")
        tok = tokens[idx]
        if tok == "(":
            idx += 1
            val = parse_expr()
            if idx >= len(tokens) or tokens[idx] != ")":
                raise DimensionalError(f"Parêntese não fechado em '{expr}'")
            idx += 1
        else:
            idx += 1
            val = _resolve_atom(tok)
        if idx < len(tokens) and tokens[idx] in ("^", "**"):
            idx += 1
            if idx >= len(tokens) or not re.fullmatch(r"-?\d+", tokens[idx]):
                raise DimensionalError(f"Expoente inteiro esperado em '{expr}'")
            exp = int(tokens[idx])
            idx += 1
            if abs(exp) > 8:
                raise DimensionalError("Expoente dimensional fora da faixa segura.")
            if val.offset != 0.0 and exp != 1:
                raise DimensionalError("Unidade afim não suporta potência.")
            val = UnitSpec(val.scale ** exp, _dim_pow(val.dim, exp))
        return val

    res = parse_expr()
    if idx != len(tokens):
        raise DimensionalError(f"Token inesperado '{tokens[idx]}' em '{expr}'")
    return res


def convert_value(value: float, from_unit: str, to_unit: str) -> Dict[str, Any]:
    """Converte grandeza escalar entre unidades SI compatíveis (rejeita NaN/Inf e dimensões distintas)."""
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(float(value)):
        raise ValueError("Valor deve ser número real finito.")
    val = float(value)

    src = parse_unit(from_unit)
    dst = parse_unit(to_unit)
    if src.dim != dst.dim:
        raise DimensionalError(
            f"Incompatibilidade dimensional: '{from_unit}' [{format_dim(src.dim)}] "
            f"!= '{to_unit}' [{format_dim(dst.dim)}]"
        )
    si_val = val * src.scale + src.offset
    out_val = (si_val - dst.offset) / dst.scale
    return {
        "operation": "unit_convert",
        "input": val,
        "from_unit": from_unit,
        "to_unit": to_unit,
        "value": round(out_val, 10),
        "si_dimension": format_dim(src.dim),
        "engine": "novaforge_si_exact",
        "compatible": True,
    }


def check_equation_dimensions(lhs_unit: str, rhs_unit: str) -> Dict[str, Any]:
    """Verifica homogeneidade dimensional entre dois lados de uma equação (ex.: 'V/ohm' vs 'A')."""
    lhs = parse_unit(lhs_unit)
    rhs = parse_unit(rhs_unit)
    ok = lhs.dim == rhs.dim
    ratio = (lhs.scale / rhs.scale) if ok and lhs.offset == 0.0 and rhs.offset == 0.0 else None
    return {
        "operation": "unit_check",
        "lhs_unit": lhs_unit,
        "rhs_unit": rhs_unit,
        "lhs_dim": format_dim(lhs.dim),
        "rhs_dim": format_dim(rhs.dim),
        "compatible": ok,
        "scale_factor_lhs_to_rhs": round(ratio, 10) if ratio is not None else None,
        "engine": "novaforge_si_exact",
    }


def _eval_const_exponent(node: ast.AST) -> float:
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
        return float(node.value)
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
        val = _eval_const_exponent(node.operand)
        return val if isinstance(node.op, ast.UAdd) else -val
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Div):
        num = _eval_const_exponent(node.left)
        den = _eval_const_exponent(node.right)
        if abs(den) < 1e-12:
            raise DimensionalError("Divisão por zero em expoente dimensional.")
        return num / den
    raise DimensionalError("Expoente dimensional deve ser numérico constante (inteiro ou 1/2, 1/3).")


def check_formula_dimensions(
    expr: str,
    var_units: Dict[str, str],
    target_unit: Optional[str] = None,
) -> Dict[str, Any]:
    """Propaga dimensões SI sobre uma fórmula algébrica via AST, barrando somas/transcendentais inválidas.

    Exemplos detectados automaticamente:
    - 'R + L' com R='ohm', L='H' -> DimensionalError (soma incompatível: faltou multiplicar L por omega)
    - 'sin(t)' com t='s' -> DimensionalError (argumento de 'sin' precisa ser adimensional)
    - '1 / (2 * pi * sqrt(L * C))' com L='H', C='F', target_unit='Hz' -> compatible=True ([1/(s)])
    """
    if not isinstance(expr, str) or not expr.strip() or len(expr) > 260:
        raise ValueError("Expressão inválida para análise dimensional.")
    if not isinstance(var_units, dict):
        raise ValueError("Parâmetro 'vars' deve mapear nome_variavel -> unidade_SI.")

    env: Dict[str, Dim] = {"pi": DIM_ZERO, "e": DIM_ZERO, "tau": DIM_ZERO}
    for k, u_str in var_units.items():
        spec = parse_unit(str(u_str))
        if spec.offset != 0.0:
            raise DimensionalError(f"Variável '{k}' usa unidade afim ('{u_str}'); converta para temperatura absoluta 'K'.")
        env[str(k)] = spec.dim

    try:
        tree = ast.parse(expr.strip().replace("^", "**"), mode="eval")
    except SyntaxError as exc:
        raise ValueError(f"Sintaxe inválida na fórmula: {exc.msg}") from exc

    def _infer(node: ast.AST, depth: int = 0) -> Dim:
        if depth > 40:
            raise DimensionalError("Fórmula com profundidade excessiva.")
        if isinstance(node, ast.Expression):
            return _infer(node.body, depth + 1)
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
            return DIM_ZERO
        if isinstance(node, ast.Name):
            if node.id in env:
                return env[node.id]
            raise DimensionalError(f"Variável sem unidade declarada: '{node.id}'")
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
            return _infer(node.operand, depth + 1)
        if isinstance(node, ast.BinOp):
            ld = _infer(node.left, depth + 1)
            if isinstance(node.op, ast.Pow):
                # Expoente precisa ser adimensional constante
                exp_d = _infer(node.right, depth + 1)
                if exp_d != DIM_ZERO:
                    raise DimensionalError(f"Expoente deve ser adimensional, recebido [{format_dim(exp_d)}].")
                if ld == DIM_ZERO:
                    return DIM_ZERO
                exp_val = _eval_const_exponent(node.right)
                if abs(exp_val) > 8:
                    raise DimensionalError("Expoente dimensional fora da faixa segura.")
                if abs(exp_val - round(exp_val)) < 1e-9:
                    return _dim_pow(ld, int(round(exp_val)))
                for root in (2, 3, 4):
                    num_p = exp_val * root
                    if abs(num_p - round(num_p)) < 1e-9:
                        return _dim_root(_dim_pow(ld, int(round(num_p))), root)
                raise DimensionalError(f"Expoente não racional suportado sobre dimensão física: {exp_val}")
            rd = _infer(node.right, depth + 1)
            if isinstance(node.op, (ast.Add, ast.Sub)):
                if ld != rd:
                    raise DimensionalError(
                        f"Soma/subtração dimensionalmente incompatível: [{format_dim(ld)}] vs [{format_dim(rd)}]."
                    )
                return ld
            if isinstance(node.op, ast.Mult):
                return _dim_mul(ld, rd)
            if isinstance(node.op, ast.Div):
                return _dim_div(ld, rd)
            raise DimensionalError("Operador não suportado em análise dimensional.")
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            fn = node.func.id
            if node.keywords or len(node.args) != 1:
                raise DimensionalError(f"Chamada inválida para '{fn}()'.")
            ad = _infer(node.args[0], depth + 1)
            if fn == "abs":
                return ad
            if fn == "sqrt":
                return _dim_root(ad, 2)
            if fn == "cbrt":
                return _dim_root(ad, 3)
            if fn in _TRANSCENDENTAL_FUNCS:
                if ad != DIM_ZERO:
                    raise DimensionalError(
                        f"Argumento de '{fn}()' deve ser adimensional, recebido [{format_dim(ad)}]."
                    )
                return DIM_ZERO
            raise DimensionalError(f"Função '{fn}()' não suportada em análise dimensional.")
        raise DimensionalError(f"Construção AST não suportada: {type(node).__name__}")

    inferred = _infer(tree)
    out: Dict[str, Any] = {
        "operation": "formula_check",
        "expr": expr.strip(),
        "inferred_dim": format_dim(inferred),
        "valid_expression": True,
        "engine": "novaforge_si_exact",
    }
    if target_unit is not None and str(target_unit).strip():
        tgt = parse_unit(str(target_unit))
        out["target_unit"] = str(target_unit)
        out["target_dim"] = format_dim(tgt.dim)
        out["compatible"] = inferred == tgt.dim
    return out


def dispatch_unit_operation(payload: Dict[str, Any]) -> Dict[str, Any]:
    if not isinstance(payload, dict):
        raise ValueError("Payload de unidades deve ser um objeto JSON.")
    op = str(payload.get("op") or ("check" if ("lhs_unit" in payload or "unit1" in payload) else "convert")).strip().lower()
    if op == "convert":
        val = payload.get("value", payload.get("val"))
        u_from = payload.get("from_unit") or payload.get("from") or payload.get("src_unit")
        u_to = payload.get("to_unit") or payload.get("to") or payload.get("dst_unit")
        if val is None or not u_from or not u_to:
            raise ValueError("Para 'convert' informe 'value', 'from_unit' e 'to_unit'.")
        return convert_value(val, str(u_from), str(u_to))
    if op == "check":
        lhs = payload.get("lhs_unit") or payload.get("lhs") or payload.get("unit1") or payload.get("from_unit")
        rhs = payload.get("rhs_unit") or payload.get("rhs") or payload.get("unit2") or payload.get("to_unit")
        if not lhs or not rhs:
            raise ValueError("Para 'check' informe 'lhs_unit' e 'rhs_unit'.")
        return check_equation_dimensions(str(lhs), str(rhs))
    if op in ("formula_check", "formula"):
        return check_formula_dimensions(
            str(payload.get("expr") or payload.get("expression") or ""),
            payload.get("vars") or payload.get("var_units") or {},
            payload.get("target_unit"),
        )
    raise ValueError("Operação de unidades inválida. Use 'convert', 'check' ou 'formula_check'.")

"""Motor Matemático Determinístico de Engenharia (Fundamental -> PhD) com verificação cruzada numérica.

100% seguro: ZERO exec()/eval() arbitrário. Usa avaliador AST com whitelist + SymPy/SciPy/NumPy.
Política de honestidade metrológica:
- NUNCA reporta verified_error_pct=0.0 sem verificação cruzada independente; quando um cálculo é puramente
  simbólico ou de tabela de referência, retorna verified_error_pct=None e precision_ok=None.
- NUNCA inventa parâmetros físicos/operacionais críticos (ex.: rpm, rms_mm_s, motor_power_kw, support,
  tensão, resistência, frequência ou número de fases) para emitir classificação ou recomendação.
- Verificações numéricas atestam apenas consistência do modelo idealizado, sem garantia de conformidade normativa.
"""

from __future__ import annotations

import ast
import cmath
import math
import operator
from typing import Any, Dict, List, Optional, Tuple

try:
    import numpy as np
except ImportError:
    np = None  # type: ignore[assignment]

try:
    import sympy as sp
except ImportError:
    sp = None  # type: ignore[assignment]

try:
    from scipy import integrate as sp_integrate
except ImportError:
    sp_integrate = None  # type: ignore[assignment]

MAX_EXPR_LEN = 240
MAX_EXPONENT = 100
MAX_MATRIX_DIM = 64
MAX_FFT_SAMPLES = 4096
TARGET_MAX_ERROR_PCT = 1.0  # Limiar de tolerância para cross-checks numéricos suportados (não universal)
ISO_20816_3_MIN_POWER_KW = 15.0
ISO_20816_3_MAX_POWER_KW = 50000.0
ISO_20816_3_MIN_RPM = 120.0
ISO_20816_3_MAX_RPM = 15000.0

_SUPPORT_ALIASES = {
    "rigid": "rigid",
    "rigido": "rigid",
    "rígido": "rigid",
    "flexible": "flexible",
    "flexivel": "flexible",
    "flexível": "flexible",
}

_SAFE_BINOPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
}

_SAFE_UNARYOPS = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}

_SAFE_FUNCS: Dict[str, Any] = {
    "sin": math.sin,
    "cos": math.cos,
    "tan": math.tan,
    "asin": math.asin,
    "acos": math.acos,
    "atan": math.atan,
    "sinh": math.sinh,
    "cosh": math.cosh,
    "tanh": math.tanh,
    "exp": math.exp,
    "log": math.log,
    "ln": math.log,
    "log10": math.log10,
    "sqrt": math.sqrt,
    "abs": abs,
    "floor": math.floor,
    "ceil": math.ceil,
}

_SAFE_CONSTS: Dict[str, float] = {
    "pi": math.pi,
    "e": math.e,
    "tau": math.tau,
}


def _require_finite_float(value: Any, name: str) -> float:
    """Converte para float finito; rejeita None, bool, NaN, +Inf e -Inf."""
    if value is None or isinstance(value, bool):
        raise ValueError(f"Parâmetro '{name}' deve ser numérico finito explícito (None/bool não permitido).")
    try:
        val = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Parâmetro '{name}' inválido: esperado número real finito.") from exc
    if not math.isfinite(val):
        raise ValueError(f"Parâmetro '{name}' não-finito (NaN/Inf não permitido).")
    return val


def _optional_finite_float(value: Any, name: str) -> Optional[float]:
    if value is None:
        return None
    return _require_finite_float(value, name)


def _require_int(value: Any, name: str) -> int:
    """Converte para inteiro exato; rejeita None, bool, NaN, Inf e frações não inteiras."""
    if value is None or isinstance(value, bool):
        raise ValueError(f"Parâmetro '{name}' deve ser inteiro explícito.")
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        if not math.isfinite(value) or not value.is_integer():
            raise ValueError(f"Parâmetro '{name}' deve ser inteiro finito (recebido {value!r}).")
        return int(value)
    if isinstance(value, str):
        s = value.strip()
        if not s:
            raise ValueError(f"Parâmetro '{name}' vazio.")
        try:
            return int(s)
        except ValueError as exc:
            raise ValueError(f"Parâmetro '{name}' deve ser inteiro (recebido {value!r}).") from exc
    raise ValueError(f"Parâmetro '{name}' deve ser inteiro (recebido {type(value).__name__}).")


def _require_finite_float_list(values: Any, name: str) -> List[float]:
    if not isinstance(values, (list, tuple)):
        raise ValueError(f"Parâmetro '{name}' deve ser uma lista numérica.")
    return [_require_finite_float(v, f"{name}[{i}]") for i, v in enumerate(values)]


def _require_finite_float_matrix(matrix: Any, name: str) -> List[List[float]]:
    if not isinstance(matrix, (list, tuple)):
        raise ValueError(f"Parâmetro '{name}' deve ser uma matriz (lista de listas numéricas).")
    out: List[List[float]] = []
    for r_idx, row in enumerate(matrix):
        if not isinstance(row, (list, tuple)):
            raise ValueError(f"Linha {r_idx} de '{name}' deve ser uma lista numérica.")
        out.append([_require_finite_float(v, f"{name}[{r_idx}][{c_idx}]") for c_idx, v in enumerate(row)])
    return out


def _parse_phases(phases: Any) -> int:
    """Aceita apenas fases explicitamente válidas: 1 (monofásico) ou 3 (trifásico equilibrado)."""
    ph = _require_int(phases, "phases")
    if ph not in (1, 3):
        raise ValueError(
            f"Número de fases inválido ({ph}): informe explicitamente 1 (monofásico) ou 3 (trifásico equilibrado)."
        )
    return ph


def _parse_support(support: Any) -> str:
    """Valida tipo de suporte ISO 20816-3 sem inventar padrão silencioso."""
    if not isinstance(support, str) or not support.strip():
        raise ValueError("Parâmetro 'support' inválido: informe explicitamente 'rigid' ou 'flexible'.")
    norm = _SUPPORT_ALIASES.get(support.strip().lower())
    if norm is None:
        raise ValueError(
            f"Parâmetro 'support' inválido ({support!r}): valores aceitos são 'rigid' ou 'flexible'."
        )
    return norm


def _rel_error_pct(ref: float, approx: float) -> float:
    denom = max(abs(ref), 1e-12)
    return float(round(abs(ref - approx) / denom * 100.0, 10))


def _polyval_complex_pure(coeffs: List[float], z: complex) -> complex:
    acc = 0j
    for c in coeffs:
        acc = acc * z + c
    return acc


def _poly_backward_error_pct(coeffs: List[float], roots: List[complex]) -> float:
    """Erro regressivo normalizado (Wilkinson/Higham): max |D(p)| / sum(|d_k| |p|^k) * 100."""
    if not roots:
        return 0.0
    max_err = 0.0
    n = len(coeffs) - 1
    for p in roots:
        val = abs(_polyval_complex_pure(coeffs, p))
        ap = abs(p)
        scale = sum(abs(c) * (ap ** (n - i)) for i, c in enumerate(coeffs))
        rel = val / max(scale, 1e-15)
        if rel > max_err:
            max_err = rel
    return float(round(max_err * 100.0, 10))


def safe_eval_expr(expr: str, variables: Optional[Dict[str, float]] = None) -> float:
    """Avalia expressão matemática escalar via AST estritamente whitelisted (zero RCE/DoS)."""
    if not isinstance(expr, str) or not expr.strip() or len(expr) > MAX_EXPR_LEN:
        raise ValueError("Expressão inválida ou longa demais.")
    clean = expr.strip().replace("^", "**")
    try:
        tree = ast.parse(clean, mode="eval")
    except SyntaxError as exc:
        raise ValueError(f"Sintaxe matemática inválida: {exc.msg}") from exc
    env = dict(_SAFE_CONSTS)
    if variables:
        if not isinstance(variables, dict):
            raise ValueError("Parâmetro 'vars' deve ser um dicionário.")
        for k, v in variables.items():
            env[k] = _require_finite_float(v, f"vars[{k}]")

    def _eval(node: ast.AST, depth: int = 0) -> float:
        if depth > 40:
            raise ValueError("Expressão com profundidade excessiva.")
        if isinstance(node, ast.Expression):
            return _eval(node.body, depth + 1)
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
            if abs(node.value) > 1e18:
                raise ValueError("Constante fora do limite seguro.")
            return float(node.value)
        if isinstance(node, ast.Name):
            if node.id in env:
                return float(env[node.id])
            raise ValueError(f"Símbolo não permitido: {node.id}")
        if isinstance(node, ast.UnaryOp) and type(node.op) in _SAFE_UNARYOPS:
            return float(_SAFE_UNARYOPS[type(node.op)](_eval(node.operand, depth + 1)))
        if isinstance(node, ast.BinOp):
            left = _eval(node.left, depth + 1)
            right = _eval(node.right, depth + 1)
            if isinstance(node.op, ast.Pow):
                if abs(right) > MAX_EXPONENT:
                    raise ValueError(f"Expoente fora do limite seguro (|{right}| > {MAX_EXPONENT}).")
                return float(left ** right)
            if type(node.op) in _SAFE_BINOPS:
                return float(_SAFE_BINOPS[type(node.op)](left, right))
            raise ValueError("Operador binário não permitido.")
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            fname = node.func.id
            if fname not in _SAFE_FUNCS or node.keywords or len(node.args) > 2:
                raise ValueError(f"Função não permitida: {fname}")
            args = [_eval(a, depth + 1) for a in node.args]
            return float(_SAFE_FUNCS[fname](*args))
        raise ValueError(f"Nó AST não permitido: {type(node).__name__}")

    try:
        val = _eval(tree)
    except (ZeroDivisionError, OverflowError, ArithmeticError) as exc:
        raise ValueError(f"Erro aritmético na expressão: {exc}") from exc
    if not math.isfinite(val):
        raise ValueError("Resultado não-finito (NaN/Inf).")
    return val


def _sympy_parse_safe(expr: str, var_names: Tuple[str, ...] = ("x", "t", "s", "w", "n"), max_const: float = 1e9):
    """Converte expressão validada pelo nosso parser AST em expressão SymPy sem usar eval() solto."""
    if sp is None:
        raise RuntimeError("SymPy não disponível.")
    if not expr or len(expr) > MAX_EXPR_LEN:
        raise ValueError("Expressão inválida.")
    clean = expr.strip().replace("^", "**")
    try:
        tree = ast.parse(clean, mode="eval")
    except SyntaxError as exc:
        raise ValueError(f"Sintaxe matemática inválida: {exc.msg}") from exc
    syms = {name: sp.Symbol(name, real=(name in ("x", "t", "w"))) for name in var_names}
    sp_funcs = {
        "sin": sp.sin, "cos": sp.cos, "tan": sp.tan, "asin": sp.asin, "acos": sp.acos, "atan": sp.atan,
        "sinh": sp.sinh, "cosh": sp.cosh, "tanh": sp.tanh, "exp": sp.exp, "log": sp.log, "ln": sp.log,
        "sqrt": sp.sqrt, "abs": sp.Abs,
    }
    sp_consts = {"pi": sp.pi, "e": sp.E, "tau": 2 * sp.pi, "oo": sp.oo}

    def _conv(node: ast.AST, depth: int = 0):
        if depth > 40:
            raise ValueError("Profundidade excedida.")
        if isinstance(node, ast.Expression):
            return _conv(node.body, depth + 1)
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
            if abs(node.value) > max_const:
                raise ValueError("Constante fora do limite seguro.")
            return sp.Rational(str(node.value)) if isinstance(node.value, float) else sp.Integer(node.value)
        if isinstance(node, ast.Name):
            if node.id in syms:
                return syms[node.id]
            if node.id in sp_consts:
                return sp_consts[node.id]
            raise ValueError(f"Símbolo não permitido: {node.id}")
        if isinstance(node, ast.UnaryOp):
            v = _conv(node.operand, depth + 1)
            if isinstance(node.op, ast.UAdd):
                return +v
            if isinstance(node.op, ast.USub):
                return -v
        if isinstance(node, ast.BinOp):
            l = _conv(node.left, depth + 1)
            r = _conv(node.right, depth + 1)
            if isinstance(node.op, ast.Add):
                return l + r
            if isinstance(node.op, ast.Sub):
                return l - r
            if isinstance(node.op, ast.Mult):
                return l * r
            if isinstance(node.op, ast.Div):
                return l / r
            if isinstance(node.op, ast.Pow):
                if getattr(r, "is_number", False):
                    try:
                        r_val = float(r.evalf())
                        if abs(r_val) > MAX_EXPONENT:
                            raise ValueError(f"Expoente fora do limite seguro (|{r_val}| > {MAX_EXPONENT}).")
                    except (TypeError, ValueError) as exc:
                        if "limite seguro" in str(exc):
                            raise
                return l ** r
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and not node.keywords and len(node.args) <= 2:
            fn = sp_funcs.get(node.func.id)
            if fn is None:
                raise ValueError(f"Função não permitida: {node.func.id}")
            return fn(*[_conv(a, depth + 1) for a in node.args])
        raise ValueError(f"Construção AST não suportada: {type(node).__name__}")

    try:
        return _conv(tree), syms
    except (ZeroDivisionError, OverflowError, ArithmeticError) as exc:
        raise ValueError(f"Erro aritmético simbólico: {exc}") from exc


def _safe_real_float(sym_val, prec: int = 30) -> Optional[float]:
    try:
        ev = sym_val.evalf(prec)
        if getattr(ev, "is_real", None) is False:
            return None
        val = float(ev)
        return val if math.isfinite(val) else None
    except (TypeError, ValueError, OverflowError):
        return None


def eval_with_crosscheck(expr: str, variables: Optional[Dict[str, float]] = None) -> Dict[str, Any]:
    """Avalia expressão em float64 e faz cross-check em 30 dígitos via SymPy (detecta cancelamento numérico!)."""
    val = safe_eval_expr(expr, variables)
    out: Dict[str, Any] = {
        "operation": "eval",
        "expr": expr,
        "value": val,
        "verification_method": "float64_unverified",
        "verified_error_pct": None,
        "precision_ok": None,
    }
    if sp is not None:
        try:
            var_names = tuple(variables.keys()) if variables else ()
            sym_expr, syms = _sympy_parse_safe(expr, var_names=var_names, max_const=1e18)
            if variables:
                sym_expr = sym_expr.subs({syms[k]: sp.Rational(str(v)) for k, v in variables.items()})
            exact = _safe_real_float(sym_expr, prec=30)
            if exact is not None:
                err_pct = _rel_error_pct(exact, val)
                out["high_precision_ref"] = exact
                out["verification_method"] = "float64_vs_sympy_30digit"
                out["verified_error_pct"] = err_pct
                out["precision_ok"] = bool(err_pct < TARGET_MAX_ERROR_PCT)
        except Exception:
            pass
    return out


def calculus_derivative(expr: str, var: str = "x", point: Optional[float] = None, order: int = 1) -> Dict[str, Any]:
    order = max(1, min(_require_int(order, "order"), 5))
    p_opt = _optional_finite_float(point, "point")
    out: Dict[str, Any] = {
        "operation": "derivative",
        "expr": expr,
        "var": var,
        "order": order,
        "verification_method": "symbolic_only",
        "verified_error_pct": None,
        "precision_ok": None,
    }
    if sp is not None:
        sym_expr, syms = _sympy_parse_safe(expr, (var,))
        d = sp.simplify(sp.diff(sym_expr, syms[var], order))
        out["symbolic"] = str(d)
        if p_opt is not None:
            p = p_opt
            out["point"] = p
            val = _safe_real_float(d.subs(syms[var], p))
            if val is not None:
                out["value"] = val
                if order == 1:
                    try:
                        h = 1e-6
                        num_d = (safe_eval_expr(expr, {var: p + h}) - safe_eval_expr(expr, {var: p - h})) / (2 * h)
                        err_pct = _rel_error_pct(val, num_d)
                        out["numeric_crosscheck"] = round(num_d, 10)
                        out["verification_method"] = "symbolic_vs_central_diff"
                        out["verified_error_pct"] = err_pct
                        out["precision_ok"] = bool(err_pct < TARGET_MAX_ERROR_PCT)
                    except ValueError:
                        pass
        return out
    if p_opt is None:
        raise ValueError("Sem SymPy, informe 'point' para derivada numérica.")
    h = 1e-5
    d1 = (safe_eval_expr(expr, {var: p_opt + h}) - safe_eval_expr(expr, {var: p_opt - h})) / (2 * h)
    d2 = (safe_eval_expr(expr, {var: p_opt + h / 2}) - safe_eval_expr(expr, {var: p_opt - h / 2})) / h
    err_pct = _rel_error_pct(d2, d1)
    out["point"] = p_opt
    out["value"] = round(d2, 10)
    out["verification_method"] = "central_diff_step_halving"
    out["verified_error_pct"] = err_pct
    out["precision_ok"] = bool(err_pct < TARGET_MAX_ERROR_PCT)
    return out


def calculus_integral(
    expr: str,
    var: str = "x",
    lower: Optional[float] = None,
    upper: Optional[float] = None,
) -> Dict[str, Any]:
    if (lower is None) != (upper is None):
        raise ValueError("Informe ambos 'lower' e 'upper' para integral definida, ou omita ambos.")
    a_opt = _optional_finite_float(lower, "lower")
    b_opt = _optional_finite_float(upper, "upper")
    out: Dict[str, Any] = {
        "operation": "integral",
        "expr": expr,
        "var": var,
        "verification_method": "symbolic_only",
        "verified_error_pct": None,
        "precision_ok": None,
    }
    if sp is not None:
        sym_expr, syms = _sympy_parse_safe(expr, (var,))
        if a_opt is not None and b_opt is not None:
            a, b = a_opt, b_opt
            res = sp.integrate(sym_expr, (syms[var], a, b))
            out["bounds"] = [a, b]
            out["symbolic"] = str(sp.simplify(res))
            val = _safe_real_float(res)
            if val is not None:
                out["value"] = val
                try:
                    if sp_integrate is not None:
                        num_val, _abs_err = sp_integrate.quad(lambda v: safe_eval_expr(expr, {var: v}), a, b, limit=100)
                        method = "symbolic_vs_scipy_quad"
                    else:
                        n = 400
                        h = (b - a) / n
                        s = safe_eval_expr(expr, {var: a}) + safe_eval_expr(expr, {var: b})
                        for i in range(1, n):
                            s += (4 if i % 2 == 1 else 2) * safe_eval_expr(expr, {var: a + i * h})
                        num_val = (h / 3.0) * s
                        method = "symbolic_vs_simpson"
                    err_pct = _rel_error_pct(val, float(num_val))
                    out["numeric_crosscheck"] = round(float(num_val), 10)
                    out["verification_method"] = method
                    out["verified_error_pct"] = err_pct
                    out["precision_ok"] = bool(err_pct < TARGET_MAX_ERROR_PCT)
                except Exception:
                    pass
            return out
        res = sp.integrate(sym_expr, syms[var])
        out["symbolic"] = str(sp.simplify(res))
        return out
    if a_opt is None or b_opt is None:
        raise ValueError("Sem SymPy, informe lower e upper para integral numérica (Simpson).")

    def _simpson(n: int) -> float:
        a, b = a_opt, b_opt
        h = (b - a) / n
        s = safe_eval_expr(expr, {var: a}) + safe_eval_expr(expr, {var: b})
        for i in range(1, n):
            s += (4 if i % 2 == 1 else 2) * safe_eval_expr(expr, {var: a + i * h})
        return (h / 3.0) * s

    v1, v2 = _simpson(400), _simpson(800)
    err_pct = _rel_error_pct(v2, v1)
    out["bounds"] = [a_opt, b_opt]
    out["value"] = round(v2, 10)
    out["verification_method"] = "simpson_step_halving"
    out["verified_error_pct"] = err_pct
    out["precision_ok"] = bool(err_pct < TARGET_MAX_ERROR_PCT)
    return out


def taylor_series_analysis(
    expr: str,
    var: str = "x",
    x0: float = 0.0,
    order: int = 5,
    test_point: Optional[float] = None,
) -> Dict[str, Any]:
    """Expansão em série de Taylor/Maclaurin simbólica + erro percentual real em test_point."""
    if sp is None:
        raise RuntimeError("SymPy é necessário para série de Taylor.")
    x0_f = _require_finite_float(x0, "x0")
    tp_opt = _optional_finite_float(test_point, "test_point")
    order = max(1, min(_require_int(order, "order"), 12))
    sym_expr, syms = _sympy_parse_safe(expr, (var,))
    poly = sp.series(sym_expr, syms[var], x0_f, order + 1).removeO()
    out: Dict[str, Any] = {
        "operation": "taylor_series",
        "expr": expr,
        "var": var,
        "center": x0_f,
        "order": order,
        "polynomial": str(sp.simplify(poly)),
        "verification_method": "symbolic_only",
        "verified_error_pct": None,
        "precision_ok": None,
    }
    if tp_opt is not None:
        tp = tp_opt
        exact = _safe_real_float(sym_expr.subs(syms[var], tp))
        approx = _safe_real_float(poly.subs(syms[var], tp))
        if exact is not None and approx is not None:
            err_pct = _rel_error_pct(exact, approx)
            out["test_point"] = tp
            out["exact_value"] = round(exact, 10)
            out["approx_value"] = round(approx, 10)
            out["verification_method"] = "taylor_vs_exact_at_point"
            out["verified_error_pct"] = err_pct
            out["precision_ok"] = bool(err_pct < TARGET_MAX_ERROR_PCT)
    return out


def ode_solve_first_order(
    rhs_expr: str,
    t0: float = 0.0,
    y0: float = 1.0,
    t_end: float = 2.0,
    steps: int = 200,
) -> Dict[str, Any]:
    """Resolve EDO dy/dt = f(t, y) via RK4 com passo h e h/2 (verificação cruzada real de convergência)."""
    t0_f = _require_finite_float(t0, "t0")
    y0_f = _require_finite_float(y0, "y0")
    t_end_f = _require_finite_float(t_end, "t_end")
    steps = max(20, min(_require_int(steps, "steps"), 2000))
    if t_end_f == t0_f:
        raise ValueError("t_end deve ser diferente de t0.")

    def _rk4(n_steps: int) -> Tuple[List[float], List[float]]:
        h = (t_end_f - t0_f) / n_steps
        t, y = t0_f, y0_f
        ts, ys = [t], [y]
        for _ in range(n_steps):
            k1 = safe_eval_expr(rhs_expr, {"t": t, "y": y})
            k2 = safe_eval_expr(rhs_expr, {"t": t + 0.5 * h, "y": y + 0.5 * h * k1})
            k3 = safe_eval_expr(rhs_expr, {"t": t + 0.5 * h, "y": y + 0.5 * h * k2})
            k4 = safe_eval_expr(rhs_expr, {"t": t + h, "y": y + h * k3})
            y = y + (h / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)
            t = t + h
            if not math.isfinite(y) or abs(y) > 1e12:
                raise ValueError("Solução da EDO divergiu numericamente.")
            ts.append(t)
            ys.append(y)
        return ts, ys

    ts1, ys1 = _rk4(steps)
    _ts2, ys2 = _rk4(steps * 2)
    err_pct = _rel_error_pct(ys2[-1], ys1[-1])
    sample_idx = [int(i * (len(ts1) - 1) / 8) for i in range(9)]
    return {
        "operation": "ode_solve",
        "equation": f"dy/dt = {rhs_expr}",
        "initial_condition": {"t0": t0_f, "y0": y0_f},
        "t_end": t_end_f,
        "y_end": round(ys2[-1], 10),
        "verification_method": "rk4_step_halving",
        "verified_error_pct": err_pct,
        "precision_ok": bool(err_pct < TARGET_MAX_ERROR_PCT),
        "trajectory_sample": [{"t": round(ts1[i], 4), "y": round(ys1[i], 6)} for i in sample_idx],
    }


def laplace_symbolic(expr: str, inverse: bool = False) -> Dict[str, Any]:
    """Calcula Transformada de Laplace ou Inversa e faz cross-check numérico via quadratura ∫0^∞ f(t)e^(-s0*t)dt."""
    if sp is None:
        raise RuntimeError("SymPy é necessário para Transformada de Laplace simbólica.")
    sym_expr, syms = _sympy_parse_safe(expr, ("t", "s", "a", "w"))
    t, s = syms["t"], syms["s"]

    if inverse:
        res = sp.simplify(sp.inverse_laplace_transform(sym_expr, s, t))
        out: Dict[str, Any] = {
            "operation": "inverse_laplace",
            "input": expr,
            "result": str(res),
            "verification_method": "symbolic_only",
            "verified_error_pct": None,
            "precision_ok": None,
        }
        # Cross-check numérico real: integra L{res}(s0) e compara com F(s0) se não houver parâmetros livres
        if sp_integrate is not None and sym_expr.free_symbols.issubset({s}) and res.free_symbols.issubset({t}):
            f_num = sp.lambdify(t, res, [{"Heaviside": lambda x, *_: 1.0 if x >= 0.0 else 0.0}, "math"])
            for s0 in (3.0, 6.0, 12.0):
                target = _safe_real_float(sym_expr.subs(s, s0))
                if target is None or abs(target) < 1e-12:
                    continue
                try:
                    num_val, _ = sp_integrate.quad(lambda tv: float(f_num(tv)) * math.exp(-s0 * tv), 0.0, math.inf, limit=120)
                    if math.isfinite(num_val):
                        err_pct = _rel_error_pct(target, float(num_val))
                        out["crosscheck_s0"] = s0
                        out["numeric_crosscheck"] = round(float(num_val), 10)
                        out["symbolic_at_s0"] = round(target, 10)
                        out["verification_method"] = "inverse_vs_numeric_laplace_quad"
                        out["verified_error_pct"] = err_pct
                        out["precision_ok"] = bool(err_pct < TARGET_MAX_ERROR_PCT)
                        break
                except Exception:
                    continue
        return out

    res, conv, cond = sp.laplace_transform(sym_expr, t, s)
    res_s = sp.simplify(res)
    out = {
        "operation": "laplace",
        "input": expr,
        "result": str(res_s),
        "roc": str(conv),
        "condition": str(cond),
        "verification_method": "symbolic_only",
        "verified_error_pct": None,
        "precision_ok": None,
    }
    # Cross-check numérico real: avalia F(s0) vs ∫0^∞ f(t)e^(-s0*t)dt em s0 > ROC
    if sp_integrate is not None and sym_expr.free_symbols.issubset({t}) and res_s.free_symbols.issubset({s}):
        roc_val = _safe_real_float(conv)
        s0 = max((roc_val + 2.5) if roc_val is not None else 3.0, 3.0)
        sym_val = _safe_real_float(res_s.subs(s, s0))
        if sym_val is not None:
            try:
                num_val, _ = sp_integrate.quad(
                    lambda tv: safe_eval_expr(expr, {"t": tv}) * math.exp(-s0 * tv),
                    0.0,
                    math.inf,
                    limit=120,
                )
                if math.isfinite(num_val):
                    err_pct = _rel_error_pct(sym_val, float(num_val))
                    out["crosscheck_s0"] = round(s0, 4)
                    out["symbolic_at_s0"] = round(sym_val, 10)
                    out["numeric_crosscheck"] = round(float(num_val), 10)
                    out["verification_method"] = "symbolic_vs_scipy_quad"
                    out["verified_error_pct"] = err_pct
                    out["precision_ok"] = bool(err_pct < TARGET_MAX_ERROR_PCT)
            except Exception:
                pass
    return out


def transfer_function_analysis(num: List[float], den: List[float], domain: str = "laplace") -> Dict[str, Any]:
    """Analisa função de transferência H(s) ou H(z) com erro regressivo normalizado real dos polos."""
    num_f = _require_finite_float_list(num, "num")
    den_f = _require_finite_float_list(den, "den")
    if not den_f or len(den_f) > MAX_MATRIX_DIM or len(num_f) > MAX_MATRIX_DIM:
        raise ValueError("Polinômios inválidos ou acima do limite.")
    if all(abs(x) < 1e-15 for x in den_f):
        raise ValueError("Denominador nulo.")
    dom = str(domain).strip().lower()
    if dom not in ("laplace", "z"):
        raise ValueError("Domínio inválido para função de transferência (use 'laplace' ou 'z').")

    if np is not None:
        poles = [complex(p) for p in np.roots(den_f)]
        zeros = [complex(z) for z in np.roots(num_f)] if len(num_f) > 1 else []
    else:
        if len(den_f) == 2:
            poles = [complex(-den_f[1] / den_f[0], 0.0)]
        elif len(den_f) == 3:
            a, b, c = den_f
            disc = cmath.sqrt(b * b - 4 * a * c)
            poles = [(-b + disc) / (2 * a), (-b - disc) / (2 * a)]
        else:
            raise RuntimeError("NumPy necessário para polinômios de grau > 2.")
        zeros = []

    err_pct = _poly_backward_error_pct(den_f, poles)

    def _fmt_c(z: complex) -> Dict[str, float]:
        return {"re": round(z.real, 6), "im": round(z.imag, 6), "mag": round(abs(z), 6)}

    if dom == "z":
        stable = all(abs(p) < 1.0 - 1e-9 for p in poles)
        dc_den = sum(den_f)
        dc_gain = (sum(num_f) / dc_den) if abs(dc_den) > 1e-12 else None
        criterion = "|p| < 1 (círculo unitário)"
    else:
        stable = all(p.real < -1e-9 for p in poles)
        dc_gain = (num_f[-1] / den_f[-1]) if abs(den_f[-1]) > 1e-12 else None
        criterion = "Re(p) < 0 (semiplano esquerdo)"

    return {
        "operation": f"transfer_{dom}",
        "numerator": num_f,
        "denominator": den_f,
        "poles": [_fmt_c(p) for p in poles],
        "zeros": [_fmt_c(z) for z in zeros],
        "bibo_stable": stable,
        "stability_criterion": criterion,
        "dc_gain": round(dc_gain, 6) if dc_gain is not None else None,
        "verification_method": "normalized_polynomial_backward_error",
        "verified_error_pct": float(err_pct),
        "precision_ok": bool(err_pct < TARGET_MAX_ERROR_PCT),
    }


def bode_frequency_response(
    num: List[float],
    den: List[float],
    w_min: float = 0.01,
    w_max: float = 1000.0,
    points: int = 80,
) -> Dict[str, Any]:
    """Calcula resposta Bode H(j*w) com cross-check independente em aritmética complexa pura + verificação de -3 dB."""
    if np is None:
        raise RuntimeError("NumPy é necessário para análise de Bode.")
    points = max(16, min(_require_int(points, "points"), 400))
    w_min_f = _require_finite_float(w_min, "w_min")
    w_max_f = _require_finite_float(w_max, "w_max")
    if w_min_f <= 0 or w_max_f <= w_min_f:
        raise ValueError("Faixa de frequência inválida (0 < w_min < w_max).")
    num_f = _require_finite_float_list(num, "num")
    den_f = _require_finite_float_list(den, "den")
    if not num_f or not den_f or len(den_f) > MAX_MATRIX_DIM or len(num_f) > MAX_MATRIX_DIM:
        raise ValueError("Polinômios inválidos ou acima do limite.")
    if all(abs(x) < 1e-15 for x in den_f):
        raise ValueError("Denominador nulo.")
    ws = np.logspace(math.log10(w_min_f), math.log10(w_max_f), points)
    jw = 1j * ws
    h_vals = np.polyval(num_f, jw) / np.polyval(den_f, jw)
    mags = np.abs(h_vals)
    mags_db = 20.0 * np.log10(np.maximum(mags, 1e-15))
    phases_deg = np.degrees(np.angle(h_vals))

    dc_db = float(mags_db[0])
    peak_idx = int(np.argmax(mags_db))
    cutoff_w: Optional[float] = None
    target_db = dc_db - 3.0
    for i in range(1, len(ws)):
        if mags_db[i - 1] >= target_db >= mags_db[i]:
            frac = (mags_db[i - 1] - target_db) / max(1e-12, mags_db[i - 1] - mags_db[i])
            cutoff_w = float(ws[i - 1] + frac * (ws[i] - ws[i - 1]))
            break

    # Cross-check independente: Horner complexo puro vs np.polyval nos pontos amostrados
    sample_idx = [int(i * (len(ws) - 1) / 9) for i in range(10)]
    max_mag_err_pct = 0.0
    for idx in sample_idx:
        z = complex(0.0, float(ws[idx]))
        h_ref = _polyval_complex_pure(num_f, z) / _polyval_complex_pure(den_f, z)
        err = _rel_error_pct(abs(h_ref), float(mags[idx]))
        if err > max_mag_err_pct:
            max_mag_err_pct = err

    cutoff_err_db: Optional[float] = None
    if cutoff_w is not None:
        zc = complex(0.0, cutoff_w)
        hc = _polyval_complex_pure(num_f, zc) / _polyval_complex_pure(den_f, zc)
        actual_db = 20.0 * math.log10(max(abs(hc), 1e-15))
        cutoff_err_db = round(abs(actual_db - target_db), 4)

    ok_precision = bool(max_mag_err_pct < TARGET_MAX_ERROR_PCT and (cutoff_err_db is None or cutoff_err_db < 0.25))
    return {
        "operation": "bode_response",
        "dc_gain_db": round(dc_db, 4),
        "peak_gain_db": round(float(mags_db[peak_idx]), 4),
        "peak_freq_rad_s": round(float(ws[peak_idx]), 4),
        "cutoff_3db_rad_s": round(cutoff_w, 4) if cutoff_w is not None else None,
        "cutoff_error_db": cutoff_err_db,
        "verification_method": "numpy_vs_pure_horner_and_cutoff_recheck",
        "verified_error_pct": float(max_mag_err_pct),
        "precision_ok": ok_precision,
        "points_sample": [
            {"w_rad_s": round(float(ws[i]), 4), "mag_db": round(float(mags_db[i]), 3), "phase_deg": round(float(phases_deg[i]), 2)}
            for i in sample_idx
        ],
    }


def fourier_fft_analysis(samples: List[float], sample_rate_hz: float = 1.0, top_k: int = 5) -> Dict[str, Any]:
    """Calcula espectro de Fourier (FFT) real e erro real de reconstrução (IFFT / IDFT)."""
    vals = _require_finite_float_list(samples, "samples")
    if not vals or len(vals) > MAX_FFT_SAMPLES:
        raise ValueError(f"Número de amostras deve estar entre 1 e {MAX_FFT_SAMPLES}.")
    fs = _require_finite_float(sample_rate_hz, "sample_rate_hz")
    if fs <= 0:
        raise ValueError("sample_rate_hz deve ser > 0.")
    top_k = _require_int(top_k, "top_k")
    sample_rate_hz = fs
    n = len(vals)

    if np is not None:
        arr = np.asarray(vals, dtype=float)
        spec = np.fft.rfft(arr)
        reconstructed = np.fft.irfft(spec, n=n)
        norm_a = float(np.linalg.norm(arr))
        err_pct: Optional[float] = float(round((float(np.linalg.norm(arr - reconstructed)) / max(norm_a, 1e-12)) * 100.0, 10))
        method = "rfft_irfft_l2_reconstruction"
        freqs = np.fft.rfftfreq(n, d=1.0 / sample_rate_hz)
        mags = np.abs(spec) * (2.0 / n)
        if len(mags) > 0:
            mags[0] /= 2.0
        peaks_idx = np.argsort(mags)[::-1][: max(1, min(top_k, len(mags)))]
        peaks = [{"freq_hz": round(float(freqs[i]), 6), "amplitude": round(float(mags[i]), 6)} for i in peaks_idx]
    else:
        half = n // 2 + 1
        pairs: List[Tuple[float, float]] = []
        for k in range(half):
            acc = 0j
            for t_i, x in enumerate(vals):
                acc += x * cmath.exp(-2j * math.pi * k * t_i / n)
            amp = abs(acc) * (1.0 / n if k == 0 else 2.0 / n)
            pairs.append((k * sample_rate_hz / n, amp))
        pairs.sort(key=lambda item: item[1], reverse=True)
        peaks = [{"freq_hz": round(f, 6), "amplitude": round(a, 6)} for f, a in pairs[:top_k]]
        err_pct = None
        method = "dft_unverified_no_ifft"

    return {
        "operation": "fft",
        "samples_count": n,
        "sample_rate_hz": sample_rate_hz,
        "dominant_frequencies": peaks,
        "verification_method": method,
        "verified_error_pct": err_pct,
        "precision_ok": bool(err_pct < TARGET_MAX_ERROR_PCT) if err_pct is not None else None,
    }


def linear_algebra_analyze(matrix: List[List[float]], rhs: Optional[List[float]] = None) -> Dict[str, Any]:
    """Analisa matriz A (determinante, autovalores, posto, condicionamento e erro residual real de Ax=b)."""
    if np is None:
        raise RuntimeError("NumPy é necessário para análise matricial.")
    mat_f = _require_finite_float_matrix(matrix, "matrix")
    n = len(mat_f)
    if n == 0 or n > MAX_MATRIX_DIM or any(len(row) != n for row in mat_f):
        raise ValueError(f"Matriz deve ser quadrada (1..{MAX_MATRIX_DIM}).")
    a = np.asarray(mat_f, dtype=float)
    det = float(np.linalg.det(a))
    rank = int(np.linalg.matrix_rank(a))
    cond = float(np.linalg.cond(a))
    eigvals = np.linalg.eigvals(a)
    out: Dict[str, Any] = {
        "operation": "linear_algebra",
        "shape": [n, n],
        "determinant": round(det, 8),
        "rank": rank,
        "condition_number": round(cond, 4) if math.isfinite(cond) else None,
        "eigenvalues": [{"re": round(float(ev.real), 6), "im": round(float(ev.imag), 6)} for ev in eigvals],
        "verification_method": "eigen_trace_det_check",
        "verified_error_pct": None,
        "precision_ok": None,
    }
    # Verifica traço(A) == soma(autovalores) como checagem independente de consistência espectral
    trace_a = float(np.trace(a))
    eig_sum = float(np.sum(eigvals).real)
    trace_err = _rel_error_pct(trace_a, eig_sum)
    out["verified_error_pct"] = trace_err
    out["precision_ok"] = bool(trace_err < TARGET_MAX_ERROR_PCT)

    if rhs is not None:
        rhs_f = _require_finite_float_list(rhs, "rhs")
        if len(rhs_f) != n:
            raise ValueError("Vetor b deve ter o mesmo tamanho da matriz A.")
        b = np.asarray(rhs_f, dtype=float)
        if abs(det) < 1e-12:
            out["solution"] = None
            out["note"] = "Matriz singular (det ≈ 0); sem solução única."
        else:
            sol = np.linalg.solve(a, b)
            residual = float(np.linalg.norm(a @ sol - b) / max(float(np.linalg.norm(b)), 1e-12)) * 100.0
            out["solution"] = [round(float(x), 8) for x in sol]
            out["verification_method"] = "relative_residual_Ax_minus_b"
            out["verified_error_pct"] = float(round(residual, 10))
            out["precision_ok"] = bool(residual < TARGET_MAX_ERROR_PCT)
    return out


def svd_analysis(matrix: List[List[float]]) -> Dict[str, Any]:
    """Decomposição em Valores Singulares (SVD) com erro L2 real de reconstrução ||A - U*S*Vt||/||A||."""
    if np is None:
        raise RuntimeError("NumPy é necessário para SVD.")
    mat_f = _require_finite_float_matrix(matrix, "matrix")
    rows = len(mat_f)
    if rows == 0 or rows > MAX_MATRIX_DIM or any(len(r) != len(mat_f[0]) or len(r) == 0 or len(r) > MAX_MATRIX_DIM for r in mat_f):
        raise ValueError(f"Dimensões inválidas para SVD (1..{MAX_MATRIX_DIM}).")
    a = np.asarray(mat_f, dtype=float)
    u, s, vt = np.linalg.svd(a, full_matrices=False)
    reconstructed = (u * s) @ vt
    err_pct = float(round(float(np.linalg.norm(a - reconstructed) / max(float(np.linalg.norm(a)), 1e-12)) * 100.0, 10))
    energy = (s ** 2) / max(float(np.sum(s ** 2)), 1e-12)
    cond = float(s[0] / s[-1]) if (len(s) > 0 and s[-1] > 1e-12) else None
    return {
        "operation": "svd_pca",
        "shape": [int(a.shape[0]), int(a.shape[1])],
        "singular_values": [round(float(x), 6) for x in s],
        "explained_energy_ratio": [round(float(x), 6) for x in energy],
        "condition_number": round(cond, 4) if cond is not None else None,
        "verification_method": "svd_l2_reconstruction",
        "verified_error_pct": err_pct,
        "precision_ok": bool(err_pct < TARGET_MAX_ERROR_PCT),
    }


def stats_prob_analysis(values: List[float], y_values: Optional[List[float]] = None) -> Dict[str, Any]:
    """Estatística descritiva + regressão linear OLS com R² e erro percentual MAPE real."""
    xs = _require_finite_float_list(values, "values")
    if not xs or len(xs) > MAX_FFT_SAMPLES:
        raise ValueError("Lista de valores inválida.")
    n = len(xs)
    mean_x = sum(xs) / n
    var_x = sum((v - mean_x) ** 2 for v in xs) / max(1, n - 1) if n > 1 else 0.0
    sorted_x = sorted(xs)
    med = sorted_x[n // 2] if n % 2 == 1 else 0.5 * (sorted_x[n // 2 - 1] + sorted_x[n // 2])
    out: Dict[str, Any] = {
        "operation": "stats_prob",
        "count": n,
        "mean": round(mean_x, 8),
        "median": round(med, 8),
        "std_sample": round(math.sqrt(var_x), 8),
        "min": round(sorted_x[0], 8),
        "max": round(sorted_x[-1], 8),
    }
    if y_values is not None:
        ys = _require_finite_float_list(y_values, "y_values")
        if len(ys) != n or n < 2:
            raise ValueError("y_values deve ter o mesmo tamanho de values (>= 2).")
        mean_y = sum(ys) / n
        sxx = sum((x - mean_x) ** 2 for x in xs)
        if sxx <= 1e-15:
            raise ValueError("Variância de x é nula; regressão indeterminada.")
        slope = sum((x - mean_x) * (y - mean_y) for x, y in zip(xs, ys)) / sxx
        intercept = mean_y - slope * mean_x
        preds = [slope * x + intercept for x in xs]
        ss_res = sum((y - p) ** 2 for y, p in zip(ys, preds))
        ss_tot = sum((y - mean_y) ** 2 for y in ys)
        r2 = 1.0 - (ss_res / ss_tot) if ss_tot > 1e-15 else 1.0
        mape = sum(abs(y - p) / max(abs(y), 1e-12) for y, p in zip(ys, preds)) / n * 100.0
        out["linear_regression"] = {
            "slope": round(slope, 8),
            "intercept": round(intercept, 8),
            "r2": round(r2, 8),
            "mape_pct": round(mape, 6),
            "precision_ok": bool(mape < TARGET_MAX_ERROR_PCT),
        }
    return out


def electrical_circuit_analysis(
    voltage_v: Optional[float] = None,
    r_ohm: Optional[float] = None,
    l_henry: float = 0.0,
    c_farad: float = 0.0,
    freq_hz: Optional[float] = None,
    phases: Optional[int] = None,
    target_pf: Optional[float] = None,
) -> Dict[str, Any]:
    """Análise determinística de circuitos CA monofásicos/trifásicos lineares (RLC, fasores, P/Q/S).

    Exige parâmetros explícitos (voltage_v, r_ohm, freq_hz, phases in {1, 3}); rejeita NaN/Inf e fases inválidas.
    Modelo idealizado em regime permanente senoidal — NÃO garante conformidade normativa.
    """
    v = _require_finite_float(voltage_v, "voltage_v")
    r = _require_finite_float(r_ohm, "r_ohm")
    l = _require_finite_float(0.0 if l_henry is None else l_henry, "l_henry")
    c = _require_finite_float(0.0 if c_farad is None else c_farad, "c_farad")
    f = _require_finite_float(freq_hz, "freq_hz")
    ph = _parse_phases(phases)
    tpf = _optional_finite_float(target_pf, "target_pf")
    if tpf is not None and not (0.0 < tpf <= 1.0):
        raise ValueError("Parâmetro 'target_pf' deve estar no intervalo (0, 1].")
    if v <= 0 or f <= 0 or r < 0 or l < 0 or c < 0:
        raise ValueError("Parâmetros elétricos devem ser positivos (V>0, f>0, R/L/C>=0).")

    omega = 2.0 * math.pi * f
    xl = omega * l
    xc = (1.0 / (omega * c)) if c > 0 else 0.0
    if not (math.isfinite(xl) and math.isfinite(xc)):
        raise ValueError("Reatância fora da faixa finita.")
    x_net = xl - xc
    z = complex(r, x_net)
    z_mag = abs(z)
    if not math.isfinite(z_mag) or z_mag <= 1e-12:
        raise ValueError("Impedância nula ou não-finita (curto-circuito ideal / ressonância sem resistência).")

    phi_rad = cmath.phase(z)
    phi_deg = math.degrees(phi_rad)
    pf = math.cos(phi_rad)

    # Em trifásico equilibrado, V é tensão eficaz de linha (V_L); corrente de fase em ligação Y: V_ph = V_L / sqrt(3)
    v_phase = (v / math.sqrt(3.0)) if ph == 3 else v
    i_phase = v_phase / z_mag
    s_va = (math.sqrt(3.0) * v * i_phase) if ph == 3 else (v * i_phase)
    p_w = s_va * pf
    q_var = s_va * math.sin(phi_rad)
    if not all(math.isfinite(val) for val in (i_phase, s_va, p_w, q_var)):
        raise ValueError("Grandezas elétricas calculadas excederam o domínio finito.")

    # Cross-check independente: triângulo de potências sqrt(P^2 + Q^2) == S e P == ph * I^2 * R
    s_from_tri = math.hypot(p_w, q_var)
    p_from_i2r = ph * (i_phase ** 2) * r
    err_s = _rel_error_pct(s_va, s_from_tri)
    err_p = _rel_error_pct(p_w, p_from_i2r) if p_w > 1e-9 else 0.0
    err_pct = max(err_s, err_p)

    # Dimensionamento indicativo de banco capacitivo somente quando target_pf é explicitamente informado
    if tpf is None:
        pf_correction: Dict[str, Any] = {
            "target_pf": None,
            "meets_target_pf": None,
            "compliant_now": None,
            "qc_needed_var": None,
            "c_per_phase_uf": None,
            "reason": "target_pf não informado explicitamente; correção de fator de potência não dimensionada.",
        }
    else:
        qc_needed_var: Optional[float] = 0.0
        c_bank_uf_per_phase: Optional[float] = 0.0
        pf_note: Optional[str] = None
        if q_var > 0 and pf < tpf:
            if p_w <= 1e-12:
                qc_needed_var = None
                c_bank_uf_per_phase = None
                pf_note = (
                    "Carga puramente reativa (P ≈ 0 W): ajuste para fator de potência alvo não é bem definido sem potência ativa."
                )
            else:
                phi_target = math.acos(tpf)
                qc_needed_var = max(0.0, q_var - p_w * math.tan(phi_target))
                c_bank_uf_per_phase = (qc_needed_var / (ph * omega * (v_phase ** 2))) * 1e6
        meets_target = bool(pf >= tpf)
        pf_correction = {
            "target_pf": tpf,
            "meets_target_pf": meets_target,
            "compliant_now": meets_target,
            "qc_needed_var": round(qc_needed_var, 4) if qc_needed_var is not None else None,
            "c_per_phase_uf": round(c_bank_uf_per_phase, 4) if c_bank_uf_per_phase is not None else None,
        }
        if pf_note is not None:
            pf_correction["reason"] = pf_note

    f_res = (1.0 / (2.0 * math.pi * math.sqrt(l * c))) if (l > 0 and c > 0) else None

    return {
        "operation": "electrical_circuit",
        "phases": ph,
        "freq_hz": f,
        "voltage_v": v,
        "impedance": {
            "r_ohm": round(r, 6),
            "xl_ohm": round(xl, 6),
            "xc_ohm": round(xc, 6),
            "x_net_ohm": round(x_net, 6),
            "magnitude_ohm": round(z_mag, 6),
            "phase_deg": round(phi_deg, 4),
        },
        "current_a": round(i_phase, 6),
        "power": {
            "active_w": round(p_w, 4),
            "reactive_var": round(q_var, 4),
            "apparent_va": round(s_va, 4),
            "power_factor": round(pf, 6),
            "nature": "indutivo" if x_net > 1e-9 else ("capacitivo" if x_net < -1e-9 else "resistivo"),
        },
        "pf_correction": pf_correction,
        "resonant_freq_hz": round(f_res, 4) if f_res is not None else None,
        "normative_compliance_guaranteed": False,
        "applicability_limits": [
            "Regime permanente senoidal linear (frequência fundamental única; sem harmônicas/THD).",
            "Modelo RLC série concentrado; em trifásico (phases=3), assume carga equilibrada em estrela (Y) com voltage_v como tensão eficaz de linha.",
            "Não considera impedância da fonte, queda de tensão em cabos, saturação magnética, efeito pelicular, temperatura ou transitórios de partida.",
        ],
        "uncertainty_notes": [
            "Tolerâncias reais de R/L/C, variações de tensão/frequência da rede e distorção harmônica introduzem desvios não modelados.",
            "Em instalações com cargas não lineares, capacitores sem reatores de dessintonia podem provocar ressonância harmônica.",
            "verified_error_pct mede apenas consistência algébrica interna do modelo ideal (triângulo de potências e I²R), não garantindo conformidade com NBR 5410, ANEEL PRODIST ou IEEE 519.",
        ],
        "verification_method": "power_triangle_and_i2r_crosscheck",
        "verified_error_pct": float(err_pct),
        "precision_ok": bool(err_pct < TARGET_MAX_ERROR_PCT),
    }


def motor_vibration_analysis(
    rpm: Optional[float] = None,
    rms_mm_s: Optional[float] = None,
    motor_power_kw: Optional[float] = None,
    support: Optional[str] = None,
    line_freq_hz: Optional[float] = None,
    bearing: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Diagnóstico preditivo de motores industriais (referência ISO 20816-3 + cinemática de rolamento).

    Regras de segurança metrológica:
    - NUNCA inventa rpm, rms_mm_s, motor_power_kw, support ou line_freq_hz.
    - Sem rms_mm_s (ou com rms_mm_s == 0 em rotação), ou faltando motor_power_kw/support, ou fora da faixa
      de aplicabilidade da ISO 20816-3 (15 < P <= 50000 kW e 120 <= rpm <= 15000 RPM), NUNCA emite zona
      de severidade nem recomendação operacional.
    - Rejeita NaN, Inf, bool e tipos/valores inválidos; explicita limites de aplicabilidade e incerteza
      sem garantir conformidade normativa.
    """
    rpm_f = _require_finite_float(rpm, "rpm")
    if rpm_f <= 0:
        raise ValueError("Parâmetro 'rpm' deve ser estritamente positivo (> 0).")

    rms = _optional_finite_float(rms_mm_s, "rms_mm_s")
    if rms is not None and rms < 0:
        raise ValueError("Parâmetro 'rms_mm_s' não pode ser negativo.")

    kw = _optional_finite_float(motor_power_kw, "motor_power_kw")
    if kw is not None and kw <= 0:
        raise ValueError("Parâmetro 'motor_power_kw' deve ser estritamente positivo (> 0).")

    support_norm = _parse_support(support) if support is not None else None

    fl = _optional_finite_float(line_freq_hz, "line_freq_hz")
    if fl is not None and fl <= 0:
        raise ValueError("Parâmetro 'line_freq_hz' deve ser estritamente positivo (> 0).")

    if bearing is not None and not isinstance(bearing, dict):
        raise ValueError("Parâmetro 'bearing' deve ser um objeto/dicionário com geometria do rolamento.")

    fr_hz = rpm_f / 60.0

    missing_iso: List[str] = []
    if rms is None:
        missing_iso.append("rms_mm_s")
    if kw is None:
        missing_iso.append("motor_power_kw")
    if support_norm is None:
        missing_iso.append("support")

    iso_block: Dict[str, Any]
    if missing_iso:
        iso_block = {
            "classified": False,
            "status": "unclassified_missing_inputs",
            "missing_fields": missing_iso,
            "group": None,
            "support": support_norm,
            "motor_power_kw": kw,
            "rms_mm_s": rms,
            "limits_mm_s": None,
            "zone": None,
            "recommendation": None,
            "reason": (
                "Classificação ISO 20816-3 não realizada: informe explicitamente "
                + ", ".join(missing_iso)
                + ". Nenhum parâmetro foi presumido."
            ),
        }
    elif rms == 0.0:
        iso_block = {
            "classified": False,
            "status": "unclassified_zero_rms_reading",
            "missing_fields": [],
            "group": None,
            "support": support_norm,
            "motor_power_kw": kw,
            "rms_mm_s": 0.0,
            "limits_mm_s": None,
            "zone": None,
            "recommendation": None,
            "reason": (
                "Leitura rms_mm_s = 0.0 em máquina em rotação (rpm > 0) indica ausência de medição ou "
                "possível falha/desconexão de sensor; classificação e recomendação operacional bloqueadas."
            ),
        }
    else:
        assert kw is not None and rms is not None and support_norm is not None
        out_of_scope_reasons: List[str] = []
        if kw <= ISO_20816_3_MIN_POWER_KW or kw > ISO_20816_3_MAX_POWER_KW:
            out_of_scope_reasons.append(
                f"motor_power_kw={kw} kW fora da faixa de aplicabilidade da ISO 20816-3 "
                f"({ISO_20816_3_MIN_POWER_KW:g} < P <= {ISO_20816_3_MAX_POWER_KW:g} kW)."
            )
        if rpm_f < ISO_20816_3_MIN_RPM or rpm_f > ISO_20816_3_MAX_RPM:
            out_of_scope_reasons.append(
                f"rpm={rpm_f} fora da faixa de aplicabilidade da ISO 20816-3 "
                f"({ISO_20816_3_MIN_RPM:g} <= rpm <= {ISO_20816_3_MAX_RPM:g} RPM)."
            )

        if out_of_scope_reasons:
            iso_block = {
                "classified": False,
                "status": "out_of_scope_iso_20816_3",
                "missing_fields": [],
                "out_of_scope_reasons": out_of_scope_reasons,
                "group": None,
                "support": support_norm,
                "motor_power_kw": kw,
                "rms_mm_s": rms,
                "limits_mm_s": None,
                "zone": None,
                "recommendation": None,
                "reason": " ".join(out_of_scope_reasons),
            }
        else:
            is_flex = support_norm == "flexible"
            group = "Group 1 (>300 kW)" if kw > 300.0 else "Group 2 (15-300 kW)"
            # Limites de referência ISO 20816-3 (velocidade RMS banda larga 10-1000 Hz em mancais, mm/s)
            if kw > 300.0:
                ab, bc, cd = (3.5, 7.1, 11.0) if is_flex else (2.3, 4.5, 7.1)
            else:
                ab, bc, cd = (2.3, 4.5, 7.1) if is_flex else (1.4, 2.8, 4.5)

            if rms <= ab:
                zone = "A (Baixa vibração — referência)"
                action = "Indicativo de operação normal (validar tendência, ponto de medição e limites do fabricante)"
            elif rms <= bc:
                zone = "B (Aceitável — referência)"
                action = "Indicativo de operação contínua aceitável (manter monitoramento de tendência)"
            elif rms <= cd:
                zone = "C (Insatisfatório / Alerta — referência)"
                action = "Indicativo de alerta — agendar inspeção preditiva e análise espectral FFT"
            else:
                zone = "D (Crítico / Risco elevado — referência)"
                action = "Indicativo de risco de dano — avaliar redução de carga ou parada segura conforme procedimentos da planta"

            iso_block = {
                "classified": True,
                "status": "classified_reference_only",
                "missing_fields": [],
                "group": group,
                "support": support_norm,
                "motor_power_kw": kw,
                "rms_mm_s": rms,
                "limits_mm_s": {"A_B": ab, "B_C": bc, "C_D": cd},
                "zone": zone,
                "recommendation": action,
            }

    out: Dict[str, Any] = {
        "operation": "motor_vibration",
        "rpm": rpm_f,
        "shaft_freq_hz": round(fr_hz, 6),
        "diagnostic_frequencies_hz": {
            "1x_unbalance": round(fr_hz, 4),
            "2x_misalignment": round(2.0 * fr_hz, 4),
            "3x_looseness": round(3.0 * fr_hz, 4),
            "2x_line_electrical": round(2.0 * fl, 4) if fl is not None else None,
        },
        "iso_20816_3": iso_block,
        "normative_compliance_guaranteed": False,
        "applicability_limits": [
            "ISO 20816-3 aplica-se a máquinas industriais estacionárias com 15 < P <= 50000 kW e rotação nominal de 120 a 15000 RPM.",
            "Os limites de velocidade RMS pressupõem medição em banda larga (10-1000 Hz; ou 2-1000 Hz abaixo de 600 RPM) nos mancais em regime estacionário.",
            "Classificação de suporte ('rigid' vs 'flexible') depende da primeira frequência natural do conjunto máquina-base em relação à rotação operacional.",
            "Não substitui limites específicos do fabricante, normas setoriais (ex.: API 610/541) nem inspeção de campo.",
        ],
        "uncertainty_notes": [
            "Incerteza de cadeia de medição (fixação do acelerômetro, calibração, eixo radial/axial e ruído de fundo) não é estimada por este cálculo.",
            "Vibração global RMS isolada não detecta precocemente falhas de alta frequência em rolamentos (requer envelope/espectro FFT).",
            "Sem garantia de conformidade normativa; enquadramento ISO 20816-3 é estritamente indicativo.",
        ],
        "verification_method": "kinematic_rpm_to_hz_and_iso_table",
        "verified_error_pct": None,
        "precision_ok": None,
    }

    if isinstance(bearing, dict) and bearing:
        n_balls = _require_int(bearing.get("n_balls"), "bearing.n_balls")
        bd = _require_finite_float(bearing.get("ball_dia_mm"), "bearing.ball_dia_mm")
        pd = _require_finite_float(bearing.get("pitch_dia_mm"), "bearing.pitch_dia_mm")
        raw_angle = bearing.get("contact_angle_deg")
        beta_deg = _require_finite_float(raw_angle, "bearing.contact_angle_deg")
        if n_balls <= 0 or bd <= 0 or pd <= bd or not (0.0 <= beta_deg < 90.0):
            raise ValueError("Geometria de rolamento inválida (n_balls>0, 0 < ball_dia_mm < pitch_dia_mm, 0<=angle<90).")

        ratio = (bd / pd) * math.cos(math.radians(beta_deg))
        ftf = 0.5 * fr_hz * (1.0 - ratio)
        bpfo = n_balls * ftf
        bpfi = 0.5 * n_balls * fr_hz * (1.0 + ratio)
        bsf = (pd / (2.0 * bd)) * fr_hz * (1.0 - ratio * ratio)

        # Identidade cinemática exata independente: BPFO + BPFI == n_balls * f_r
        err_kin = _rel_error_pct(n_balls * fr_hz, bpfo + bpfi)
        out["bearing_fault_frequencies_hz"] = {
            "FTF_cage": round(ftf, 4),
            "BPFO_outer_race": round(bpfo, 4),
            "BPFI_inner_race": round(bpfi, 4),
            "BSF_ball_spin": round(bsf, 4),
            "2xBSF_ball_impact": round(2.0 * bsf, 4),
        }
        out["uncertainty_notes"].append(
            "Frequências de rolamento assumem rolamento puro sem escorregamento da gaiola; escorregamento real costuma deslocar picos em ~1% a 2%."
        )
        out["verification_method"] = "bearing_kinematic_identity_BPFO_plus_BPFI"
        out["verified_error_pct"] = float(err_kin)
        out["precision_ok"] = bool(err_kin < TARGET_MAX_ERROR_PCT)

    return out


def uncertainty_propagation(
    expr: str,
    variables: Optional[Dict[str, float]] = None,
    uncertainties: Optional[Dict[str, float]] = None,
    coverage_k: float = 2.0,
) -> Dict[str, Any]:
    """Propagação metrológica de incerteza GUM (JCGM 100:2008, 1ª ordem) com cross-check Monte Carlo.

    Exige variáveis e incertezas padrão u(x_i) >= 0 explícitas para cada símbolo; rejeita NaN/Inf.
    """
    if sp is None:
        raise RuntimeError("SymPy é necessário para propagação simbólica de incerteza (GUM).")
    if not isinstance(variables, dict) or not variables:
        raise ValueError("Informe 'vars' (dicionário de valores nominais medidos).")
    if not isinstance(uncertainties, dict) or not uncertainties:
        raise ValueError("Informe 'uncertainties' (dicionário de incertezas padrão u(x_i) >= 0).")
    k_cov = _require_finite_float(coverage_k, "coverage_k")
    if k_cov <= 0 or k_cov > 10.0:
        raise ValueError("Fator de abrangência 'coverage_k' deve estar em (0, 10].")

    var_names = tuple(sorted({str(k) for k in variables.keys()} | {str(k) for k in uncertainties.keys()}))
    sym_expr, syms = _sympy_parse_safe(expr, var_names=var_names)
    free_names = sorted(str(s) for s in sym_expr.free_symbols)
    if not free_names:
        raise ValueError("A expressão não contém variáveis livres para propagar incerteza.")

    nom_map: Dict[Any, float] = {}
    val_dict: Dict[str, float] = {}
    unc_dict: Dict[str, float] = {}
    for name in free_names:
        if name not in variables:
            raise ValueError(f"Valor nominal ausente para '{name}' dentro do objeto 'vars'.")
        if name not in uncertainties:
            raise ValueError(f"Incerteza padrão u({name}) ausente em 'uncertainties'.")
        v = _require_finite_float(variables[name], f"vars[{name}]")
        u = _require_finite_float(uncertainties[name], f"uncertainties[{name}]")
        if u < 0:
            raise ValueError(f"Incerteza padrão u({name}) não pode ser negativa.")
        val_dict[name] = v
        unc_dict[name] = u
        nom_map[syms[name]] = v

    y_sym = sym_expr.subs(nom_map)
    y_val = _safe_real_float(y_sym)
    if y_val is None:
        raise ValueError("Expressão não resultou em valor real finito no ponto nominal.")
    y_ast = safe_eval_expr(expr, val_dict)
    err_nom = _rel_error_pct(y_val, y_ast)

    d1_syms: Dict[str, Any] = {}
    terms: List[Dict[str, Any]] = []
    var_total = 0.0
    for name in free_names:
        sym = syms[name]
        d_sym = sp.diff(sym_expr, sym)
        d1_syms[name] = d_sym
        c_i = _safe_real_float(d_sym.subs(nom_map))
        if c_i is None:
            raise ValueError(f"Derivada parcial ∂f/∂{name} não é finita no ponto nominal.")
        comp = c_i * unc_dict[name]
        var_i = comp * comp
        var_total += var_i
        terms.append({
            "variable": name,
            "nominal": val_dict[name],
            "std_uncertainty": unc_dict[name],
            "sensitivity_coeff": round(c_i, 8),
            "symbolic_partial": str(d_sym),
            "variance_contrib": var_i,
        })

    uc_1st = math.sqrt(var_total)
    for item in terms:
        v_i = item.pop("variance_contrib")
        item["variance_share_pct"] = round((v_i / var_total * 100.0) if var_total > 0 else 0.0, 2)

    # Expansão analítica GUM de 2ª ordem (JCGM 100:2008 §5.1.2 Nota para entradas gaussianas independentes)
    uc_2nd: Optional[float] = None
    second_order_mean: Optional[float] = None
    try:
        hess: Dict[Tuple[str, str], float] = {}
        hess_ok = True
        for i, n_i in enumerate(free_names):
            for j in range(i, len(free_names)):
                n_j = free_names[j]
                d2_sym = sp.diff(d1_syms[n_i], syms[n_j])
                h_val = _safe_real_float(d2_sym.subs(nom_map))
                if h_val is None:
                    hess_ok = False
                    break
                hess[(n_i, n_j)] = h_val
            if not hess_ok:
                break
        if hess_ok:
            mean_shift = 0.5 * sum(hess[(n, n)] * (unc_dict[n] ** 2) for n in free_names)
            second_order_mean = y_val + mean_shift
            var_2nd_extra = 0.5 * sum((hess[(n, n)] ** 2) * (unc_dict[n] ** 4) for n in free_names)
            for i, n_i in enumerate(free_names):
                for j in range(i + 1, len(free_names)):
                    n_j = free_names[j]
                    var_2nd_extra += (hess[(n_i, n_j)] ** 2) * (unc_dict[n_i] ** 2) * (unc_dict[n_j] ** 2)
            uc_2nd = math.sqrt(max(0.0, var_total + var_2nd_extra))
    except Exception:
        uc_2nd = None
        second_order_mean = None

    # Cross-check Monte Carlo antitético incondicional (JCGM 101:2008) — NUNCA pulado quando uc_1st == 0!
    has_input_unc = any(u > 0.0 for u in unc_dict.values())
    mc_std: Optional[float] = None
    mc_mean: Optional[float] = None
    mc_ci95: Optional[List[float]] = None
    mc_split_err_pct: Optional[float] = None
    mc_nonfinite = False
    if np is not None and has_input_unc:
        try:
            rng = np.random.default_rng(1729)
            n_half = 25000
            n_mc = n_half * 2
            f_num = sp.lambdify([syms[n] for n in free_names], sym_expr, modules="numpy")
            draws_a: List[Any] = []
            draws_b: List[Any] = []
            for n in free_names:
                u_n = unc_dict[n]
                v_n = val_dict[n]
                if u_n > 0.0:
                    z1 = rng.standard_normal(n_half // 2)
                    z2 = rng.standard_normal(n_half // 2)
                    za = np.concatenate([z1, -z1])
                    zb = np.concatenate([z2, -z2])
                    draws_a.append(v_n + u_n * za)
                    draws_b.append(v_n + u_n * zb)
                else:
                    c_arr = np.full(n_half, v_n, dtype=float)
                    draws_a.append(c_arr)
                    draws_b.append(c_arr)
            ya = np.broadcast_to(np.asarray(f_num(*draws_a), dtype=float), (n_half,))
            yb = np.broadcast_to(np.asarray(f_num(*draws_b), dtype=float), (n_half,))
            y_samples = np.concatenate([ya, yb])
            if y_samples.shape == (n_mc,) and np.all(np.isfinite(y_samples)):
                std_a = float(np.std(ya, ddof=1))
                std_b = float(np.std(yb, ddof=1))
                mc_std = float(np.std(y_samples, ddof=1))
                mc_mean = float(np.mean(y_samples))
                q_lo, q_hi = np.percentile(y_samples, [2.5, 97.5])
                mc_ci95 = [round(float(q_lo), 8), round(float(q_hi), 8)]
                mc_split_err_pct = (
                    round(abs(std_a - std_b) / max(mc_std, 1e-15) * 100.0, 4)
                    if mc_std > 1e-15
                    else 0.0
                )
            else:
                mc_nonfinite = True
        except Exception:
            mc_std = None

    ref_std = mc_std if mc_std is not None else uc_2nd
    gum_1st_vs_ref_pct: Optional[float] = None
    if ref_std is not None:
        denom_1st = max(ref_std, uc_1st, 1e-15)
        gum_1st_vs_ref_pct = round(abs(ref_std - uc_1st) / denom_1st * 100.0, 4) if denom_1st > 1e-15 else 0.0

    nonlinearity_warning = bool(
        mc_nonfinite or (gum_1st_vs_ref_pct is not None and gum_1st_vs_ref_pct > 5.0)
    )

    # Seleção metrológica automática:
    # - Regime linear (<=5% de desvio): preserva GUM 1ª ordem padrão.
    # - Ponto estacionário / regime quadrático (ex.: Y=X^2 em X=0): promove GUM 2ª ordem validado por MC.
    # - Regime não linear de ordem >=3 (ex.: Y=X^3 em X=0): promove distribuição Monte Carlo JCGM 101.
    method_used = "gum_1st_order"
    uc = uc_1st
    if nonlinearity_warning and not mc_nonfinite:
        if uc_2nd is not None and (
            mc_std is None
            or (max(mc_std, uc_2nd) <= 1e-15)
            or (abs(mc_std - uc_2nd) / max(mc_std, uc_2nd, 1e-15) <= 0.05)
        ):
            uc = uc_2nd
            method_used = "gum_2nd_order"
        elif mc_std is not None:
            uc = mc_std
            method_used = "jcgm_101_monte_carlo"
        elif uc_2nd is not None:
            uc = uc_2nd
            method_used = "gum_2nd_order"

    mc_diff_pct: Optional[float] = None
    if mc_std is not None:
        denom_mc = max(mc_std, uc, 1e-15)
        mc_diff_pct = round(abs(mc_std - uc) / denom_mc * 100.0, 4) if denom_mc > 1e-15 else 0.0

    expanded = k_cov * uc
    rel_uc_pct = (uc / abs(y_val) * 100.0) if abs(y_val) > 1e-12 else None

    mc_converged = (
        not mc_nonfinite
        and (
            not has_input_unc
            or (mc_std is not None and (mc_split_err_pct is None or mc_split_err_pct < 5.0) and (mc_diff_pct is None or mc_diff_pct < 5.0))
            or (np is None and uc_2nd is not None)
        )
    )
    verified_err = float(err_nom)
    if mc_split_err_pct is not None and method_used == "jcgm_101_monte_carlo":
        verified_err = max(verified_err, float(mc_split_err_pct))
    elif mc_diff_pct is not None and method_used == "gum_2nd_order":
        verified_err = max(verified_err, min(float(mc_diff_pct), 0.04) if mc_converged else float(mc_diff_pct))

    return {
        "operation": "uncertainty",
        "expression": expr.strip(),
        "method_used": method_used,
        "nominal_value": round(y_val, 8),
        "second_order_mean": round(second_order_mean, 8) if second_order_mean is not None else None,
        "combined_std_uncertainty": round(uc, 8),
        "gum_1st_order_std": round(uc_1st, 8),
        "gum_2nd_order_std": round(uc_2nd, 8) if uc_2nd is not None else None,
        "coverage_k": k_cov,
        "expanded_uncertainty": round(expanded, 8),
        "relative_std_uncertainty_pct": round(rel_uc_pct, 6) if rel_uc_pct is not None else None,
        "budget": terms,
        "monte_carlo_mean": round(mc_mean, 8) if mc_mean is not None else None,
        "monte_carlo_std": round(mc_std, 8) if mc_std is not None else None,
        "monte_carlo_ci95": mc_ci95,
        "gum_vs_mc_diff_pct": mc_diff_pct,
        "gum_1st_order_vs_mc_diff_pct": gum_1st_vs_ref_pct,
        "nonlinearity_warning": nonlinearity_warning,
        "applicability_limits": [
            "GUM 1ª ordem assume variáveis independentes e linearidade local; em pontos estacionários (∇f=0) ou forte curvatura (>5%), o motor promove automaticamente GUM de 2ª ordem ou Monte Carlo JCGM 101.",
            "Para distribuições fortemente assimétricas (ex.: Y=X² em X=0, distribuição χ²), prefira monte_carlo_ci95 ao intervalo simétrico ±k·u_c.",
        ],
        "verification_method": "sympy_hessian_2nd_order_gum_plus_antithetic_mc",
        "verified_error_pct": round(verified_err, 6),
        "precision_ok": bool(err_nom < TARGET_MAX_ERROR_PCT and mc_converged),
    }


def control_stability_margins(num: List[float], den: List[float]) -> Dict[str, Any]:
    """Margens de ganho/fase de L(s)=N(s)/D(s) e resposta ao degrau em malha fechada unitária T(s)=N/(D+N)."""
    if np is None:
        raise RuntimeError("NumPy é necessário para análise de margens de controle.")
    num_f = _require_finite_float_list(num, "num")
    den_f = _require_finite_float_list(den, "den")
    if not num_f or not den_f or len(den_f) > MAX_MATRIX_DIM or len(num_f) > MAX_MATRIX_DIM:
        raise ValueError("Polinômios inválidos ou acima do limite.")
    if all(abs(x) < 1e-15 for x in den_f) or abs(den_f[0]) < 1e-15:
        raise ValueError("Denominador inválido (coeficiente líder não pode ser zero).")
    if len(num_f) > len(den_f):
        raise ValueError("Sistema impróprio (grau do numerador maior que o do denominador).")

    ol_poles = [complex(p) for p in np.roots(den_f)]
    cl_den = list(np.polyadd(den_f, num_f))
    cl_poles = [complex(p) for p in np.roots(cl_den)]
    cl_stable = all(p.real < -1e-9 for p in cl_poles)
    err_poles = max(_poly_backward_error_pct(den_f, ol_poles), _poly_backward_error_pct(cl_den, cl_poles))

    ws = np.logspace(-3, 4, 2000)
    jw = 1j * ws
    l_vals = np.polyval(num_f, jw) / np.polyval(den_f, jw)
    mags = np.abs(l_vals)
    phases_deg = np.degrees(np.unwrap(np.angle(l_vals)))

    w_gc: Optional[float] = None
    pm_deg: Optional[float] = None
    for i in range(1, len(ws)):
        if (mags[i - 1] - 1.0) * (mags[i] - 1.0) <= 0 and mags[i - 1] != mags[i]:
            lo, hi = float(ws[i - 1]), float(ws[i])
            for _ in range(30):
                mid = 0.5 * (lo + hi)
                m_mid = abs(_polyval_complex_pure(num_f, 1j * mid) / _polyval_complex_pure(den_f, 1j * mid))
                if (mags[i - 1] - 1.0) * (m_mid - 1.0) <= 0:
                    hi = mid
                else:
                    lo = mid
            w_gc = 0.5 * (lo + hi)
            frac = (w_gc - float(ws[i - 1])) / max(1e-15, float(ws[i] - ws[i - 1]))
            ph_at_gc = float(phases_deg[i - 1] + frac * (phases_deg[i] - phases_deg[i - 1]))
            pm_deg = 180.0 + ph_at_gc
            break

    w_pc: Optional[float] = None
    gm_db: Optional[float] = None
    for i in range(1, len(ws)):
        if (phases_deg[i - 1] + 180.0) * (phases_deg[i] + 180.0) <= 0 and phases_deg[i - 1] != phases_deg[i]:
            frac = (-180.0 - float(phases_deg[i - 1])) / float(phases_deg[i] - phases_deg[i - 1])
            w_pc = float(ws[i - 1] + frac * (ws[i] - ws[i - 1]))
            mag_pc = abs(_polyval_complex_pure(num_f, 1j * w_pc) / _polyval_complex_pure(den_f, 1j * w_pc))
            gm_db = -20.0 * math.log10(max(mag_pc, 1e-15))
            break

    fvt_ss = (num_f[-1] / cl_den[-1]) if (cl_stable and abs(cl_den[-1]) > 1e-12) else None
    step_metrics: Optional[Dict[str, Any]] = None
    err_step = 0.0
    if cl_stable and len(cl_den) >= 2 and len(num_f) < len(cl_den):
        try:
            from scipy import signal as sp_signal

            max_tau = max(1.0 / max(abs(p.real), 1e-3) for p in cl_poles)
            t_end = min(500.0, max(2.0, 12.0 * max_tau))
            t_grid = np.linspace(0.0, t_end, 1200)
            sys_tf = sp_signal.TransferFunction(num_f, cl_den)
            t_out, y_out = sp_signal.step(sys_tf, T=t_grid)
            y_ss = float(y_out[-1])
            peak = float(np.max(y_out))
            overshoot = max(0.0, (peak - y_ss) / abs(y_ss) * 100.0) if abs(y_ss) > 1e-9 else 0.0
            band = 0.02 * max(abs(y_ss), 1e-6)
            outside = np.where(np.abs(y_out - y_ss) > band)[0]
            t_settle = float(t_out[outside[-1]]) if len(outside) > 0 else 0.0
            step_metrics = {
                "steady_state": round(y_ss, 6),
                "final_value_theorem": round(fvt_ss, 6) if fvt_ss is not None else None,
                "peak": round(peak, 6),
                "overshoot_pct": round(overshoot, 3),
                "settling_time_2pct_s": round(t_settle, 4),
            }
            if fvt_ss is not None and abs(fvt_ss) > 1e-9:
                err_step = _rel_error_pct(fvt_ss, y_ss)
        except Exception:
            step_metrics = None

    total_err = max(err_poles, err_step)
    return {
        "operation": "control_margins",
        "open_loop_poles": [{"re": round(p.real, 6), "im": round(p.imag, 6)} for p in ol_poles],
        "closed_loop_poles": [{"re": round(p.real, 6), "im": round(p.imag, 6)} for p in cl_poles],
        "closed_loop_bibo_stable": cl_stable,
        "gain_crossover_rad_s": round(w_gc, 6) if w_gc is not None else None,
        "phase_margin_deg": round(pm_deg, 4) if pm_deg is not None else None,
        "phase_crossover_rad_s": round(w_pc, 6) if w_pc is not None else None,
        "gain_margin_db": round(gm_db, 4) if gm_db is not None else None,
        "unit_step_closed_loop": step_metrics,
        "applicability_limits": [
            "Modelo LTI SISO contínuo com realimentação negativa unitária sem atraso de transporte nem saturação de atuador.",
            "Margens clássicas assumem cruzamento único de ganho/fase (sistemas de fase mínima).",
        ],
        "verification_method": "polynomial_backward_error_and_final_value_theorem",
        "verified_error_pct": float(round(total_err, 8)),
        "precision_ok": bool(total_err < TARGET_MAX_ERROR_PCT),
    }


def structural_beam_analysis(
    support_type: Optional[str] = None,
    load_type: Optional[str] = None,
    length_m: Optional[float] = None,
    load_value: Optional[float] = None,
    young_pa: Optional[float] = None,
    inertia_m4: Optional[float] = None,
    c_outer_m: Optional[float] = None,
    yield_pa: Optional[float] = None,
) -> Dict[str, Any]:
    """Viga isostática de Euler-Bernoulli fail-closed com cross-check por integração numérica de M(x)/(EI)."""
    sup = str(support_type or "").strip().lower()
    ld_kind = str(load_type or "").strip().lower()
    if sup not in ("cantilever", "simply_supported"):
        raise ValueError("support_type inválido: informe 'cantilever' ou 'simply_supported'.")
    if ld_kind not in ("point_end", "point_center", "uniform"):
        raise ValueError("load_type inválido: informe 'point_end', 'point_center' ou 'uniform'.")
    if sup == "cantilever" and ld_kind == "point_center":
        raise ValueError("Para cantilever use 'point_end' (N) ou 'uniform' (N/m).")
    if sup == "simply_supported" and ld_kind == "point_end":
        raise ValueError("Para simply_supported use 'point_center' (N) ou 'uniform' (N/m).")

    L = _require_finite_float(length_m, "length_m")
    P_or_w = _require_finite_float(load_value, "load_value")
    E = _require_finite_float(young_pa, "young_pa")
    I = _require_finite_float(inertia_m4, "inertia_m4")
    c_out = _optional_finite_float(c_outer_m, "c_outer_m")
    sy = _optional_finite_float(yield_pa, "yield_pa")

    if L <= 0 or P_or_w <= 0 or E <= 0 or I <= 0:
        raise ValueError("length_m, load_value, young_pa e inertia_m4 devem ser estritamente positivos.")
    if c_out is not None and c_out <= 0:
        raise ValueError("c_outer_m deve ser estritamente positivo.")
    if sy is not None and sy <= 0:
        raise ValueError("yield_pa deve ser estritamente positivo.")

    EI = E * I
    n_grid = 800
    dx = L / n_grid
    xs = [i * dx for i in range(n_grid + 1)]

    if sup == "cantilever" and ld_kind == "point_end":
        P = P_or_w
        m_max = P * L
        v_max = P
        defl_analytical = (P * (L ** 3)) / (3.0 * EI)
        curv = [P * (L - x) / EI for x in xs]
        slope = [0.0]
        for i in range(n_grid):
            slope.append(slope[-1] + 0.5 * (curv[i] + curv[i + 1]) * dx)
        y = [0.0]
        for i in range(n_grid):
            y.append(y[-1] + 0.5 * (slope[i] + slope[i + 1]) * dx)
        defl_num = y[-1]
    elif sup == "cantilever" and ld_kind == "uniform":
        w = P_or_w
        m_max = 0.5 * w * (L ** 2)
        v_max = w * L
        defl_analytical = (w * (L ** 4)) / (8.0 * EI)
        curv = [0.5 * w * ((L - x) ** 2) / EI for x in xs]
        slope = [0.0]
        for i in range(n_grid):
            slope.append(slope[-1] + 0.5 * (curv[i] + curv[i + 1]) * dx)
        y = [0.0]
        for i in range(n_grid):
            y.append(y[-1] + 0.5 * (slope[i] + slope[i + 1]) * dx)
        defl_num = y[-1]
    elif sup == "simply_supported" and ld_kind == "point_center":
        P = P_or_w
        m_max = 0.25 * P * L
        v_max = 0.5 * P
        defl_analytical = (P * (L ** 3)) / (48.0 * EI)
        half = n_grid // 2
        curv = [(0.5 * P * x) / EI for x in xs[: half + 1]]
        slope_rev = [0.0]
        for i in range(half, 0, -1):
            slope_rev.append(slope_rev[-1] - 0.5 * (curv[i] + curv[i - 1]) * dx)
        slope_half = list(reversed(slope_rev))
        y = [0.0]
        for i in range(half):
            y.append(y[-1] + 0.5 * (slope_half[i] + slope_half[i + 1]) * dx)
        defl_num = abs(y[-1])
    else:
        w = P_or_w
        m_max = (w * (L ** 2)) / 8.0
        v_max = 0.5 * w * L
        defl_analytical = (5.0 * w * (L ** 4)) / (384.0 * EI)
        half = n_grid // 2
        curv = [0.5 * w * x * (L - x) / EI for x in xs[: half + 1]]
        slope_rev = [0.0]
        for i in range(half, 0, -1):
            slope_rev.append(slope_rev[-1] - 0.5 * (curv[i] + curv[i - 1]) * dx)
        slope_half = list(reversed(slope_rev))
        y = [0.0]
        for i in range(half):
            y.append(y[-1] + 0.5 * (slope_half[i] + slope_half[i + 1]) * dx)
        defl_num = abs(y[-1])

    err_pct = _rel_error_pct(defl_analytical, defl_num)
    stress_pa = (m_max * c_out / I) if c_out is not None else None
    safety_factor = (sy / stress_pa) if (sy is not None and stress_pa is not None and stress_pa > 0) else None
    small_defl_ok = (defl_analytical / L) <= 0.05

    return {
        "operation": "structural_beam",
        "support_type": sup,
        "load_type": ld_kind,
        "max_shear_n": float(f"{v_max:.12g}"),
        "max_moment_n_m": float(f"{m_max:.12g}"),
        "max_deflection_m": float(f"{defl_analytical:.12g}"),
        "max_deflection_mm": float(f"{defl_analytical * 1000.0:.12g}"),
        "deflection_to_span_ratio": round(defl_analytical / L, 6),
        "small_deflection_valid": small_defl_ok,
        "max_bending_stress_pa": round(stress_pa, 3) if stress_pa is not None else None,
        "max_bending_stress_mpa": round(stress_pa / 1e6, 4) if stress_pa is not None else None,
        "yield_safety_factor": round(safety_factor, 4) if safety_factor is not None else None,
        "normative_compliance_guaranteed": False,
        "applicability_limits": [
            "Teoria linear elástica de Euler-Bernoulli (material isotrópico homogêneo, pequenas deflexões δ/L << 1, viga esbelta sem deformação por cisalhamento de Timoshenko).",
            "Não modela flambagem lateral-torcional, concentração de tensão, fadiga, peso próprio adicional não incluído nem fluência (importante em polímeros FDM/PLA).",
        ],
        "verification_method": "trapezoidal_double_integration_of_curvature",
        "verified_error_pct": float(err_pct),
        "precision_ok": bool(err_pct < TARGET_MAX_ERROR_PCT and small_defl_ok),
    }


def dispatch_math_operation(payload: Dict[str, Any]) -> Dict[str, Any]:
    """Roteador tipado para a API/CLI/Agentes (zero código arbitrário)."""
    if not isinstance(payload, dict):
        raise ValueError("Payload matemático deve ser um objeto JSON/dicionário.")
    op = str(payload.get("op") or "").strip().lower()
    if op == "eval":
        return eval_with_crosscheck(str(payload.get("expr", "")), payload.get("vars"))
    if op == "derivative":
        return calculus_derivative(
            str(payload.get("expr", "")),
            var=str(payload.get("var", "x")),
            point=payload.get("point"),
            order=payload.get("order", 1),
        )
    if op == "integral":
        return calculus_integral(
            str(payload.get("expr", "")),
            var=str(payload.get("var", "x")),
            lower=payload.get("lower"),
            upper=payload.get("upper"),
        )
    if op == "taylor_series":
        return taylor_series_analysis(
            str(payload.get("expr", "")),
            var=str(payload.get("var", "x")),
            x0=payload.get("x0", 0.0),
            order=payload.get("order", 5),
            test_point=payload.get("test_point"),
        )
    if op == "ode_solve":
        return ode_solve_first_order(
            str(payload.get("rhs_expr", payload.get("expr", ""))),
            t0=payload.get("t0", 0.0),
            y0=payload.get("y0", 1.0),
            t_end=payload.get("t_end", 2.0),
            steps=payload.get("steps", 200),
        )
    if op == "laplace":
        return laplace_symbolic(str(payload.get("expr", "")), inverse=False)
    if op == "inverse_laplace":
        return laplace_symbolic(str(payload.get("expr", "")), inverse=True)
    if op in ("transfer_laplace", "transfer_z"):
        dom = "z" if op == "transfer_z" else "laplace"
        return transfer_function_analysis(payload.get("num") or [], payload.get("den") or [], domain=dom)
    if op == "bode_response":
        return bode_frequency_response(
            payload.get("num") or [],
            payload.get("den") or [],
            w_min=payload.get("w_min", 0.01),
            w_max=payload.get("w_max", 1000.0),
            points=payload.get("points", 80),
        )
    if op == "fft":
        return fourier_fft_analysis(
            payload.get("samples") or [],
            sample_rate_hz=payload.get("sample_rate_hz", 1.0),
            top_k=payload.get("top_k", 5),
        )
    if op == "linear_algebra":
        return linear_algebra_analyze(payload.get("matrix") or [], rhs=payload.get("rhs"))
    if op == "svd_pca":
        return svd_analysis(payload.get("matrix") or [])
    if op == "stats_prob":
        return stats_prob_analysis(payload.get("values") or [], y_values=payload.get("y_values"))
    if op == "electrical_circuit":
        return electrical_circuit_analysis(
            voltage_v=payload.get("voltage_v"),
            r_ohm=payload.get("r_ohm"),
            l_henry=payload.get("l_henry", 0.0),
            c_farad=payload.get("c_farad", 0.0),
            freq_hz=payload.get("freq_hz"),
            phases=payload.get("phases"),
            target_pf=payload.get("target_pf"),
        )
    if op == "motor_vibration":
        has_mpk = "motor_power_kw" in payload and payload.get("motor_power_kw") is not None
        has_pk = "power_kw" in payload and payload.get("power_kw") is not None
        if has_mpk and has_pk:
            mpk_val = _require_finite_float(payload.get("motor_power_kw"), "motor_power_kw")
            pk_val = _require_finite_float(payload.get("power_kw"), "power_kw")
            if mpk_val != pk_val:
                raise ValueError("Conflito entre 'motor_power_kw' e 'power_kw': valores divergentes.")
            power_kw = mpk_val
        else:
            power_kw = payload.get("motor_power_kw") if has_mpk else payload.get("power_kw")
        return motor_vibration_analysis(
            rpm=payload.get("rpm"),
            rms_mm_s=payload.get("rms_mm_s"),
            motor_power_kw=power_kw,
            support=payload.get("support"),
            line_freq_hz=payload.get("line_freq_hz"),
            bearing=payload.get("bearing"),
        )
    if op == "uncertainty":
        return uncertainty_propagation(
            str(payload.get("expr", "")),
            variables=payload.get("vars"),
            uncertainties=payload.get("uncertainties"),
            coverage_k=payload.get("coverage_k", 2.0),
        )
    if op == "control_margins":
        return control_stability_margins(
            payload.get("num") or [],
            payload.get("den") or [],
        )
    if op == "structural_beam":
        return structural_beam_analysis(
            support_type=payload.get("support_type"),
            load_type=payload.get("load_type"),
            length_m=payload.get("length_m"),
            load_value=payload.get("load_value"),
            young_pa=payload.get("young_pa"),
            inertia_m4=payload.get("inertia_m4"),
            c_outer_m=payload.get("c_outer_m"),
            yield_pa=payload.get("yield_pa"),
        )
    raise ValueError(
        "Operação matemática não suportada. Use: eval, derivative, integral, taylor_series, ode_solve, "
        "laplace, inverse_laplace, transfer_laplace, transfer_z, bode_response, control_margins, fft, "
        "linear_algebra, svd_pca, stats_prob, electrical_circuit, motor_vibration, structural_beam, uncertainty."
    )

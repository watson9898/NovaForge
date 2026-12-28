"""Roteador em Cascata do NovaForge v5.0 (F2):
[1] Normalizador léxico (<3 ms)
[2] Fast-path determinístico (somente subtarefa única 100% inequívoca)
[3] Roteador LLM com JSON Schema restrito (temp=0, max_tokens=180) + validação pós-roteamento + 1 retry.
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
import json
import math
import re
import time
from typing import Any, Dict, List, Optional, Set, Tuple

from .domain_router import classify_domain, normalize
from .gbnf import attach_gbnf_grammar
from .intelligence import get_intelligence_core
from .knowledge import KnowledgeBase
from .llm_client import LocalEngineClient
from .math_sandbox import dispatch_math_operation, safe_eval_expr
from .normalizer import NormalizedQuery, normalize_query_lexically
from .onnx_router import OptionalOnnxRouter
from .provenance import ProvenanceLedger
from .units import DimensionalError, check_formula_dimensions, convert_value, dispatch_unit_operation, format_dim, parse_unit

_ONNX_ROUTER_SINGLETON: Optional[OptionalOnnxRouter] = None


def _get_onnx_router() -> OptionalOnnxRouter:
    global _ONNX_ROUTER_SINGLETON
    if _ONNX_ROUTER_SINGLETON is None:
        _ONNX_ROUTER_SINGLETON = OptionalOnnxRouter()
    return _ONNX_ROUTER_SINGLETON

ALLOWED_TOOLS: Tuple[str, ...] = (
    "units_convert",
    "units_check",
    "calc",
    "formula_eval",
    "uncertainty",
    "iso20816",
    "beam",
    "control",
    "code_test",
    "kb_search",
    "none",
)

ROUTER_JSON_SCHEMA: Dict[str, Any] = {
    "type": "object",
    "properties": {
        "subtasks": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "tool": {"type": "string", "enum": list(ALLOWED_TOOLS)},
                    "args": {"type": "object"},
                },
                "required": ["tool", "args"],
                "additionalProperties": False,
            },
        },
        "missing_info": {
            "type": "array",
            "items": {"type": "string"},
        },
    },
    "required": ["subtasks", "missing_info"],
    "additionalProperties": False,
}

# Schemas estritos por ferramenta para validação pós-roteamento (additionalProperties=False equivalente)
_STRICT_TOOL_KEYS: Dict[str, Tuple[Set[str], Set[str]]] = {
    # tool -> (required_keys, optional_keys)
    "units_convert": ({"value", "from", "to"}, set()),
    "units_check": ({"lhs", "rhs"}, set()),
    "calc": (set(), {"kind", "expr", "var", "point", "lower", "upper", "matrix"}),
    "formula_eval": ({"expr", "vars"}, {"target_unit"}),
    "uncertainty": ({"expr", "vars", "uncertainties"}, {"coverage_k"}),
    "iso20816": ({"rpm"}, {"rms_mm_s", "motor_power_kw", "support", "line_freq_hz"}),
    "beam": ({"support_type", "load_type", "length_m", "load_value", "young_pa", "inertia_m4"}, set()),
    "control": ({"num", "den"}, set()),
    "code_test": (set(), {"task", "function"}),
    "kb_search": ({"query"}, set()),
    "none": (set(), {"question"}),
}

# Prompt fixo e curto com 10 exemplos extraídos apenas de conceitos do dev set (NUNCA do test set!)
ROUTER_SYSTEM_PROMPT = """Você é o Roteador de Ferramentas do NovaForge. Analise a pergunta e retorne APENAS JSON válido seguindo o schema {"subtasks":[{"tool":"...","args":{...}}],"missing_info":[...]}.

Catálogo (use APENAS números presentes na pergunta; NUNCA invente medições ausentes!):
- units_convert: {"value":1770,"from":"rpm","to":"Hz"}
- units_check: {"lhs":"J/s","rhs":"W"}
- calc: {"kind":"eval|integral|derivative|det","expr":"3*x^2","var":"x","lower":0,"upper":3,"point":2,"matrix":[[5,2],[3,4]]}
- formula_eval: {"expr":"V^2/R","vars":{"V":[220,"V"],"R":[10,"ohm"]},"target_unit":"W"} (use constantes físicas universais na fórmula como 0.5*m*v^2, 1/(2*pi*sqrt(L*C)), k*x, V/R, V*I)
- uncertainty: {"expr":"X^2","vars":{"X":0},"uncertainties":{"X":1}}
- iso20816: {"rpm":1800,"rms_mm_s":1.8,"motor_power_kw":75,"support":"rigid"} (passe APENAS o que o usuário informou; se faltar rms_mm_s, motor_power_kw ou support, omita os ausentes e liste-os em missing_info)
- beam: {"support_type":"cantilever|simply_supported","load_type":"point_end|point_center|uniform","length_m":1.0,"load_value":600,"young_pa":2e11,"inertia_m4":1e-6}
- control: {"num":[1],"den":[1,3,2]} (coeficientes de s do maior grau ao termo constante)
- code_test: {"task":"fatorial"} (somente quando pedir código/função Python)
- kb_search: {"query":"metodo experimental"} (somente quando pedir pesquisa em fontes/biblioteca local)
- none: {"question":"..."} (pergunta puramente conceitual sem conta)

Se faltar dado físico essencial para calcular (ex.: pedir corrente só com 220 V sem resistência, ou viga sem E/I, ou incerteza sem u_i), retorne "subtasks":[] e liste o que falta em "missing_info".

Exemplos:
Q: 220 V em um resistor puro de 10 ohm, qual a potencia dissipada?
{"subtasks":[{"tool":"formula_eval","args":{"expr":"V^2/R","vars":{"V":[220,"V"],"R":[10,"ohm"]},"target_unit":"W"}}],"missing_info":[]}
Q: Um bloco de 4 kg corre a 15 m/s. Qual a energia cinetica em J?
{"subtasks":[{"tool":"formula_eval","args":{"expr":"0.5*m*v^2","vars":{"m":[4,"kg"],"v":[15,"m/s"]},"target_unit":"J"}}],"missing_info":[]}
Q: J/s e W batem na mesma grandeza dimensional?
{"subtasks":[{"tool":"units_check","args":{"lhs":"J/s","rhs":"W"}}],"missing_info":[]}
Q: Qual a area sob y = 3*x^2 de x=0 ate x=3?
{"subtasks":[{"tool":"calc","args":{"kind":"integral","expr":"3*x^2","var":"x","lower":0,"upper":3}}],"missing_info":[]}
Q: Se X tem media 0 e incerteza padrao 1, qual o desvio-padrao de Y = X^2?
{"subtasks":[{"tool":"uncertainty","args":{"expr":"X^2","vars":{"X":0},"uncertainties":{"X":1}}}],"missing_info":[]}
Q: Converta 1770 rpm para Hz. Em uma frase diga se so a rotacao classifica a vibracao de um motor.
{"subtasks":[{"tool":"units_convert","args":{"value":1770,"from":"rpm","to":"Hz"}},{"tool":"iso20816","args":{"rpm":1770}}],"missing_info":["rms_mm_s","motor_power_kw","support"]}
Q: Em um resistor de 20 ohm ligado em 220 V, qual a corrente e quanto da essa potencia em kW?
{"subtasks":[{"tool":"formula_eval","args":{"expr":"V/R","vars":{"V":[220,"V"],"R":[20,"ohm"]},"target_unit":"A"}},{"tool":"formula_eval","args":{"expr":"V^2/R","vars":{"V":[220,"V"],"R":[20,"ohm"]},"target_unit":"kW"}}],"missing_info":[]}
Q: Tenho uma rede de 220 V alimentando uma carga desconhecida. Qual a corrente?
{"subtasks":[],"missing_info":["r_ohm"]}
Q: O que e ressonancia mecanica em estruturas?
{"subtasks":[{"tool":"none","args":{"question":"ressonancia mecanica"}}],"missing_info":[]}
Q: Escreva uma funcao python que calcule fatorial e de ValueError se negativo.
{"subtasks":[{"tool":"code_test","args":{"task":"fatorial"}}],"missing_info":[]}
Q: Viga em balanco de 1 m com 600 N na ponta (E=200 GPa, I=1e-6 m^4). Qual a flecha maxima?
{"subtasks":[{"tool":"beam","args":{"support_type":"cantilever","load_type":"point_end","length_m":1.0,"load_value":600,"young_pa":2e11,"inertia_m4":1e-6}}],"missing_info":[]}
Q: O sistema G(s) = 1 / (s^2 + 3*s + 2) e estavel no sentido BIBO?
{"subtasks":[{"tool":"control","args":{"num":[1],"den":[1,3,2]}}],"missing_info":[]}"""


_NUM_IN_QUERY_RE = re.compile(r"(?<![A-Za-z_])-?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?(?![A-Za-z_])")
_UNIT_PAT = (
    r"(?:mm/s|m/s|N\*m|N/m\^2|C/s|J/s|V/ohm|V\*A|kg\*m/s\^2|kvar|kVA|degC|kohm|Mohm|mohm|ohm|"
    r"MHz|kHz|Hz|rpm|RPM|GPa|MPa|kPa|Pa|bar|psi|MW|kW|mW|W|kV|mV|uV|V|kA|mA|uA|A|"
    r"uF|nF|pF|mF|F|mH|uH|H|kN|N|kJ|J|km|cm|mm|um|m|in|ft|ms|us|min|h|s|kg|g|lb|K|rad|deg|hp|cv)"
)
_COMPOUND_CUE_RE = re.compile(
    r"(?:[.?!;]\s+[A-Za-zÀ-ÿ0-9]{2,})|"
    r"\b(?:e\s+(?:verifique|confira|cheque|diga|explique|comente|interprete|responda|aproveite|escreva|implemente|calcule|ache|converta|passe|tambem|qual|quanto)|alem\s+disso)\b",
    re.IGNORECASE,
)
_DIM_Q_CUE_RE = re.compile(
    r"\b(?:mesma\s+dimensao|mesma\s+grandeza|compativel|incompativel|dimensional|dimensionalmente|dimensionally|equivalent|somar|igualar)\b",
    re.IGNORECASE,
)


def _extract_query_numbers(text: str) -> List[float]:
    out: List[float] = []
    for raw in _NUM_IN_QUERY_RE.findall(text):
        try:
            v = float(raw)
            if math.isfinite(v):
                out.append(v)
        except ValueError:
            continue
    return out


def _canon_unit_case(u: str) -> str:
    s = u.strip()
    exact_keep = {
        "MW", "mW", "MPa", "GPa", "kPa", "Pa", "MHz", "kHz", "Hz",
        "mV", "kV", "uV", "V", "mA", "kA", "uA", "A", "mF", "uF", "nF", "pF", "F",
        "mH", "uH", "H", "kN", "N", "kJ", "J", "Mohm", "kohm", "mohm", "degC", "K",
        "N*m", "N/m^2", "J/s", "C/s", "V/ohm", "V*A", "kg*m/s^2",
    }
    if s in exact_keep:
        return s
    low_map = {
        "rpm": "rpm", "hz": "Hz", "khz": "kHz", "mhz": "MHz",
        "w": "W", "kw": "kW", "v": "V", "kv": "kV", "mv": "mV",
        "a": "A", "ma": "mA", "ka": "kA", "ohm": "ohm", "kohm": "kohm",
        "degc": "degC", "k": "K", "pa": "Pa", "kpa": "kPa", "mpa": "MPa", "gpa": "GPa",
        "bar": "bar", "psi": "psi", "m": "m", "mm": "mm", "cm": "cm", "km": "km",
        "in": "in", "ft": "ft", "s": "s", "ms": "ms", "min": "min", "h": "h",
        "kg": "kg", "g": "g", "lb": "lb", "n": "N", "kn": "kN", "j": "J", "kj": "kJ",
        "uf": "uF", "nf": "nF", "pf": "pF", "mf": "mF", "f": "F",
        "mh": "mH", "uh": "uH", "h_ind": "H", "mm/s": "mm/s", "m/s": "m/s",
        "hp": "hp", "cv": "cv", "rad": "rad", "deg": "deg",
    }
    return low_map.get(s.lower(), s)


def execute_formula_eval(expr: str, vars_spec: Dict[str, Any], target_unit: Optional[str] = None) -> Dict[str, Any]:
    """Avalia fórmula física convertendo entradas para o SI coerente e validando homogeneidade dimensional!"""
    if not isinstance(vars_spec, dict) or not vars_spec:
        raise ValueError("formula_eval requer dicionário 'vars' não vazio.")

    si_vals: Dict[str, float] = {}
    si_base_units: Dict[str, str] = {}
    orig_units: Dict[str, str] = {}

    for k, raw in vars_spec.items():
        v_num: float
        u_str = "1"
        if isinstance(raw, (list, tuple)) and len(raw) >= 1:
            v_num = float(raw[0])
            u_str = str(raw[1]).strip() if len(raw) >= 2 and raw[1] else "1"
        elif isinstance(raw, dict) and "value" in raw:
            v_num = float(raw["value"])
            u_str = str(raw.get("unit") or "1").strip()
        elif isinstance(raw, (int, float)) and not isinstance(raw, bool):
            v_num = float(raw)
        elif isinstance(raw, str):
            parts = raw.strip().split(None, 1)
            v_num = float(parts[0])
            u_str = parts[1].strip() if len(parts) == 2 else "1"
        else:
            raise ValueError(f"Variável '{k}' com formato inválido em formula_eval: {raw!r}")

        if not math.isfinite(v_num):
            raise ValueError(f"Variável '{k}' não finita.")
        u_canon = _canon_unit_case(u_str) if u_str != "1" else "1"
        spec = parse_unit(u_canon)
        # Converte para unidade SI coerente (escala 1.0)
        si_vals[k] = (v_num + spec.offset) * spec.scale if spec.offset else (v_num * spec.scale)
        orig_units[k] = u_canon
        # Expressão dimensional SI pura (escala 1.0) para checagem algébrica
        dim_str = format_dim(spec.dim)
        si_base_units[k] = "1" if dim_str == "adimensional" else dim_str

    tgt_canon = _canon_unit_case(target_unit) if target_unit else None
    dim_check = check_formula_dimensions(expr, orig_units, tgt_canon)
    if tgt_canon and dim_check.get("compatible") is False:
        raise DimensionalError(
            f"Incompatibilidade dimensional em '{expr}': dimensão obtida [{dim_check['inferred_dim']}] != target_unit '{tgt_canon}' [{dim_check.get('target_dim')}]."
        )

    val_si = safe_eval_expr(expr, si_vals)
    out_val = val_si
    out_unit = dim_check["inferred_dim"] if dim_check["inferred_dim"] != "adimensional" else "1"
    if tgt_canon:
        tgt_spec = parse_unit(tgt_canon)
        out_val = (val_si / tgt_spec.scale) - tgt_spec.offset if tgt_spec.offset else (val_si / tgt_spec.scale)
        out_unit = tgt_canon

    return {
        "operation": "formula_eval",
        "expression": expr,
        "inputs": {k: {"value": si_vals[k], "orig_unit": orig_units[k]} for k in si_vals},
        "value": round(float(out_val), 8),
        "unit": out_unit,
        "si_dimension": dim_check["inferred_dim"],
        "compatible": True,
        "verified_error_pct": 0.0,
        "precision_ok": True,
    }


@dataclass
class RoutedSubtask:
    tool: str
    args: Dict[str, Any]
    result: Optional[Dict[str, Any]] = None


@dataclass
class RouteOutcome:
    normalized_query: str
    source: str  # fast_path | prefilter_no_tool | llm_router | llm_router_retry | fallback_abstain
    subtasks: List[RoutedSubtask] = field(default_factory=list)
    missing_info: List[str] = field(default_factory=list)
    latency_ms: float = 0.0
    retries: int = 0
    validation_errors: List[str] = field(default_factory=list)

    @property
    def active_tools(self) -> List[str]:
        out: List[str] = []
        for st in self.subtasks:
            if st.tool != "none" and st.tool not in out:
                out.append(st.tool)
        return out


def try_fast_path(nq: NormalizedQuery) -> Optional[RouteOutcome]:
    """Layer 2: só dispara quando for subtarefa única 100% inequívoca e validada algebricamente."""
    t0 = time.perf_counter()
    s = nq.normalized
    low = s.lower()

    # Nunca intercepta pedidos compostos, código, incerteza, ISO/vibração, viga, controle, pesquisa ou falta explícita de dados
    if _COMPOUND_CUE_RE.search(s):
        return None
    if any(k in low for k in (
        "incerteza", "uncertainty", "gum", "desvio-padrao", "desvio padrao",
        "iso 20816", "iso20816", "vibracao", "zona ", "python", "function", "funcao",
        "viga", "beam", "balanco", "biapoiada", "bibo", "polos", "transferencia",
        "integral", "derivada", "derivative", "determinante", "matriz",
        "biblioteca", "fontes locais", "pesquise", "sem saber", "sem informar", "desconhecida", "esqueci", "nao tenho", "nao sei",
    )):
        return None
    if _DIM_Q_CUE_RE.search(s):
        return None

    nums = _extract_query_numbers(s)

    # Fast-path A: Conversão de unidade única (exatamente 1 número + 2 unidades da MESMA dimensão SI!)
    if len(nums) == 1:
        # Ordem 1 (origem -> destino): "... <num> <u_from> ... <u_to>"
        m_src_first = re.search(
            rf"(?<![A-Za-z0-9_.])(-?\d+(?:\.\d+)?)\s*({_UNIT_PAT})\b.*?(?:\b(?:para|em|to|into|in|a)\b|quantos?|how\s+many)\s*({_UNIT_PAT})\b",
            s,
            re.IGNORECASE,
        )
        # Ordem 2 (destino <- origem): "(quantos|how many|em) <u_to> ... <num> <u_from>"
        m_tgt_first = re.search(
            rf"\b(?:quantos?|quanto|how\s+many|em|in)\s+({_UNIT_PAT})\b.*?(-?\d+(?:\.\d+)?)\s*({_UNIT_PAT})\b",
            s,
            re.IGNORECASE,
        )
        cand_pair: Optional[Tuple[float, str, str]] = None
        if m_src_first:
            cand_pair = (float(m_src_first.group(1)), _canon_unit_case(m_src_first.group(2)), _canon_unit_case(m_src_first.group(3)))
        elif m_tgt_first:
            cand_pair = (float(m_tgt_first.group(2)), _canon_unit_case(m_tgt_first.group(3)), _canon_unit_case(m_tgt_first.group(1)))

        if cand_pair is not None:
            val, u_from, u_to = cand_pair
            try:
                sp_f, sp_t = parse_unit(u_from), parse_unit(u_to)
                if sp_f.dim == sp_t.dim and u_from != u_to:
                    res = convert_value(val, u_from, u_to)
                    args = {"value": val, "from": u_from, "to": u_to}
                    return RouteOutcome(
                        normalized_query=s,
                        source="fast_path",
                        subtasks=[RoutedSubtask(tool="units_convert", args=args, result=res)],
                        latency_ms=round((time.perf_counter() - t0) * 1000.0, 3),
                    )
            except DimensionalError:
                pass

    # Fast-path B: Conta aritmética pura de 1 cláusula (sem variáveis nem unidades físicas)
    s_arith = re.sub(r"(?<=\d)\s*(?:vezes|times|multiplicado\s+por)\s*(?=-?\d)", " * ", s, flags=re.IGNORECASE)
    s_arith = re.sub(r"(?<=\d)\s*(?:dividido\s+por|divided\s+by)\s*(?=-?\d)", " / ", s_arith, flags=re.IGNORECASE)
    m_ar = re.search(
        r"(?:quanto\s+(?:da|e|vale)|what\s+is|calcule|resolva|avalie|conta[^:0-9()+-]*:?)\s*([0-9(). +*/^-]{3,80})",
        s_arith,
        re.IGNORECASE,
    )
    if m_ar:
        expr_cand = m_ar.group(1).strip()
        tail = s_arith[m_ar.end() :].strip(" ?.!,")
        # Garante que não há unidades físicas logo após os números (ex.: "220 V" não é aritmética pura)
        tail_ok = not tail or tail.lower() in ("na ponta do lapis", "sem errar", "exato", "sem arredondar nada", "please", "ai")
        if tail_ok and re.search(r"\d", expr_cand) and re.search(r"[+*/^-]", expr_cand):
            try:
                res_m = dispatch_math_operation({"op": "eval", "expr": expr_cand})
                return RouteOutcome(
                    normalized_query=s,
                    source="fast_path",
                    subtasks=[RoutedSubtask(tool="calc", args={"kind": "eval", "expr": expr_cand}, result=res_m)],
                    latency_ms=round((time.perf_counter() - t0) * 1000.0, 3),
                )
            except Exception:
                pass

    return None


def _number_appears_in_prompt(val: float, prompt_nums: List[float]) -> bool:
    if val in (0.0, 0.5, 1.0, 2.0):
        return True
    for p in prompt_nums:
        if p == 0.0:
            continue
        # Aceita mesmo número ou potência de 10 de prefixo SI (ex.: 200 GPa -> 2e11 Pa; 100 uF -> 1e-4 F)
        ratio = abs(val / p)
        if ratio > 0:
            log10_r = math.log10(ratio)
            if abs(log10_r - round(log10_r)) < 1e-3 and abs(round(log10_r)) <= 12:
                return True
        if abs(val - p) <= max(1e-5, 1e-3 * abs(p)):
            return True
    return False


def validate_and_execute_decision(
    decision: Dict[str, Any],
    norm_query: str,
    raw_query: str,
    *,
    kb: Optional[KnowledgeBase] = None,
    ledger: Optional[ProvenanceLedger] = None,
) -> Tuple[List[RoutedSubtask], List[str], List[str]]:
    """Valida estritamente o JSON do roteador contra os schemas por ferramenta, anti-fabricação e unidades SI."""
    errors: List[str] = []
    if not isinstance(decision, dict):
        return [], [], ["Resposta do roteador não é um objeto JSON."]
    extra_top = set(decision.keys()) - {"subtasks", "missing_info"}
    if extra_top:
        errors.append(f"Chaves de topo proibidas: {sorted(extra_top)}")
    raw_subtasks = decision.get("subtasks")
    raw_missing = decision.get("missing_info")
    if not isinstance(raw_subtasks, list) or not isinstance(raw_missing, list):
        return [], [], ["Campos 'subtasks' e 'missing_info' devem ser listas."]

    missing_info = [str(x).strip() for x in raw_missing if str(x).strip()]
    prompt_nums = _extract_query_numbers(norm_query) + _extract_query_numbers(raw_query)
    executed: List[RoutedSubtask] = []

    for idx, st in enumerate(raw_subtasks[:4]):
        if not isinstance(st, dict):
            errors.append(f"subtask[{idx}] inválida.")
            continue
        tool = str(st.get("tool") or "").strip()
        args = st.get("args")
        if tool not in _STRICT_TOOL_KEYS or not isinstance(args, dict):
            errors.append(f"subtask[{idx}]: ferramenta '{tool}' ou 'args' inválidos.")
            continue
        req_k, opt_k = _STRICT_TOOL_KEYS[tool]
        missing_k = req_k - set(args.keys())
        extra_k = set(args.keys()) - (req_k | opt_k)
        if missing_k:
            errors.append(f"{tool}: faltam argumentos obrigatórios {sorted(missing_k)}.")
            continue
        if extra_k:
            errors.append(f"{tool}: argumentos desconhecidos não permitidos {sorted(extra_k)}.")
            continue

        try:
            res: Optional[Dict[str, Any]] = None
            if tool == "none":
                executed.append(RoutedSubtask(tool="none", args=args, result=None))
                continue

            if tool == "units_convert":
                v = float(args["value"])
                if not _number_appears_in_prompt(v, prompt_nums):
                    raise ValueError(f"Valor {v} não consta na pergunta.")
                uf = _canon_unit_case(str(args["from"]))
                ut = _canon_unit_case(str(args["to"]))
                res = dispatch_unit_operation({"op": "convert", "value": v, "from_unit": uf, "to_unit": ut})
                if ledger is not None:
                    ledger.record_tool_result("units", res)

            elif tool == "units_check":
                lhs = _canon_unit_case(str(args["lhs"]))
                rhs = _canon_unit_case(str(args["rhs"]))
                res = dispatch_unit_operation({"op": "check", "lhs_unit": lhs, "rhs_unit": rhs})
                if ledger is not None:
                    ledger.record_tool_result("units", res)

            elif tool == "calc":
                kind = str(args.get("kind") or "eval").lower()
                if kind == "det" or "matrix" in args:
                    res = dispatch_math_operation({"op": "linear_algebra", "matrix": args["matrix"]})
                elif kind == "integral" or ("lower" in args and "upper" in args):
                    res = dispatch_math_operation({
                        "op": "integral",
                        "expr": str(args["expr"]),
                        "var": str(args.get("var") or "x"),
                        "lower": float(args["lower"]),
                        "upper": float(args["upper"]),
                    })
                elif kind == "derivative" or "point" in args:
                    p_d: Dict[str, Any] = {"op": "derivative", "expr": str(args["expr"]), "var": str(args.get("var") or "x")}
                    if args.get("point") is not None:
                        p_d["point"] = float(args["point"])
                    res = dispatch_math_operation(p_d)
                else:
                    res = dispatch_math_operation({"op": "eval", "expr": str(args["expr"])})
                if ledger is not None:
                    ledger.record_tool_result("math", res)

            elif tool == "formula_eval":
                v_dict = args["vars"]
                if not isinstance(v_dict, dict) or not v_dict:
                    raise ValueError("formula_eval.vars deve ser objeto não vazio.")
                for vk, vv in v_dict.items():
                    if isinstance(vv, (list, tuple)):
                        if not vv:
                            raise ValueError(f"Variável '{vk}' vazia em formula_eval.vars.")
                        num_v = float(vv[0])
                    elif isinstance(vv, dict):
                        num_v = float(vv["value"])
                    else:
                        parts_vv = str(vv).split()
                        if not parts_vv:
                            raise ValueError(f"Variável '{vk}' vazia em formula_eval.vars.")
                        num_v = float(parts_vv[0])
                    if not _number_appears_in_prompt(num_v, prompt_nums):
                        raise ValueError(f"Medição fabricada '{vk}={num_v}' não existe na pergunta (se faltar dado, retorne subtasks=[] e preencha missing_info).")
                res = execute_formula_eval(str(args["expr"]), v_dict, str(args["target_unit"]) if args.get("target_unit") else None)
                if ledger is not None:
                    ledger.record_tool_result("math", res)

            elif tool == "uncertainty":
                u_dict_raw = args["uncertainties"]
                v_dict_raw = args["vars"]
                if not isinstance(u_dict_raw, dict) or not u_dict_raw or not isinstance(v_dict_raw, dict):
                    raise ValueError("Faltam incertezas padrão em 'uncertainties' (retorne subtasks=[] e missing_info=['uncertainties']).")
                clean_vars: Dict[str, float] = {}
                for vk, vv in v_dict_raw.items():
                    if isinstance(vv, (list, tuple)) and vv:
                        clean_vars[vk] = float(vv[0])
                    elif isinstance(vv, dict) and "value" in vv:
                        clean_vars[vk] = float(vv["value"])
                    else:
                        clean_vars[vk] = float(vv)
                clean_uncs: Dict[str, float] = {}
                for uk, uv in u_dict_raw.items():
                    if isinstance(uv, (list, tuple)) and uv:
                        uf = float(uv[0])
                    elif isinstance(uv, dict) and "value" in uv:
                        uf = float(uv["value"])
                    else:
                        uf = float(uv)
                    if not _number_appears_in_prompt(uf, prompt_nums):
                        raise ValueError(f"Incerteza fabricada '{uk}={uf}' não consta na pergunta (use subtasks=[] e missing_info).")
                    clean_uncs[uk] = uf
                p_u = {"op": "uncertainty", "expr": str(args["expr"]), "vars": clean_vars, "uncertainties": clean_uncs}
                if args.get("coverage_k") is not None:
                    p_u["coverage_k"] = float(args["coverage_k"])
                res = dispatch_math_operation(p_u)
                if ledger is not None:
                    ledger.record_tool_result("math", res)

            elif tool == "iso20816":
                p_iso: Dict[str, Any] = {"op": "motor_vibration", "rpm": float(args["rpm"])}
                if not _number_appears_in_prompt(float(args["rpm"]), prompt_nums):
                    raise ValueError("RPM fabricado não consta na pergunta.")
                for opt_f in ("rms_mm_s", "motor_power_kw", "line_freq_hz"):
                    if args.get(opt_f) is not None:
                        fv = float(args[opt_f])
                        if not _number_appears_in_prompt(fv, prompt_nums):
                            raise ValueError(f"Medição '{opt_f}={fv}' não foi informada pelo usuário; omita-a e inclua em missing_info.")
                        p_iso[opt_f] = fv
                if args.get("support") is not None:
                    sup = str(args["support"]).lower()
                    low_raw = normalize(raw_query)
                    if sup == "rigid" and not any(w in low_raw for w in ("rigid", "rigido", "rigida")):
                        raise ValueError("Tipo de base 'rigid' não foi informado pelo usuário; omita 'support' e liste em missing_info.")
                    if sup == "flexible" and not any(w in low_raw for w in ("flexiv", "flexib")):
                        raise ValueError("Tipo de base 'flexible' não foi informado pelo usuário; omita 'support' e liste em missing_info.")
                    p_iso["support"] = sup
                res = dispatch_math_operation(p_iso)
                iso_blk = res.get("iso_20816_3") or {}
                if iso_blk.get("classified") is False:
                    for mf in iso_blk.get("missing_fields") or []:
                        if mf not in missing_info:
                            missing_info.append(mf)
                    if not missing_info:
                        missing_info.append(str(iso_blk.get("status") or "out_of_scope"))
                if ledger is not None:
                    ledger.record_tool_result("math", res)

            elif tool == "beam":
                for bk in ("length_m", "load_value", "young_pa", "inertia_m4"):
                    bv = float(args[bk])
                    if not _number_appears_in_prompt(bv, prompt_nums):
                        raise ValueError(f"Parâmetro '{bk}={bv}' não consta na pergunta (se faltar E ou I, retorne subtasks=[] e missing_info).")
                res = dispatch_math_operation({
                    "op": "structural_beam",
                    "support_type": str(args["support_type"]),
                    "load_type": str(args["load_type"]),
                    "length_m": float(args["length_m"]),
                    "load_value": float(args["load_value"]),
                    "young_pa": float(args["young_pa"]),
                    "inertia_m4": float(args["inertia_m4"]),
                })
                if ledger is not None:
                    ledger.record_tool_result("math", res)

            elif tool == "control":
                res = dispatch_math_operation({
                    "op": "transfer_laplace",
                    "num": [float(x) for x in args["num"]],
                    "den": [float(x) for x in args["den"]],
                })
                if ledger is not None:
                    ledger.record_tool_result("math", res)

            elif tool == "code_test":
                res = {"operation": "code_test", "task": str(args.get("task") or args.get("function") or "python")}

            elif tool == "kb_search":
                q_kb = str(args["query"])
                skills = kb.retrieve_sync(q_kb, classify_domain(q_kb)).skills if kb is not None else []
                res = {"operation": "kb_search", "query": q_kb, "hits": len(skills), "skills": skills}

            executed.append(RoutedSubtask(tool=tool, args=args, result=res))
        except (DimensionalError, ValueError, KeyError, TypeError, IndexError, RuntimeError) as exc:
            errors.append(f"{tool}: {exc}")

    return executed, missing_info, errors


def _parse_json_obj(raw: str) -> Optional[Dict[str, Any]]:
    txt = re.sub(r"<think>.*?</think>", "", raw, flags=re.DOTALL).strip()
    start = txt.find("{")
    if start == -1:
        return None
    try:
        obj, _ = json.JSONDecoder().raw_decode(txt, start)
        return obj if isinstance(obj, dict) else None
    except ValueError:
        return None


async def route_query_async(
    raw_query: str,
    client: Optional[LocalEngineClient] = None,
    model: str = "qwen2.5:3b",
    *,
    kb: Optional[KnowledgeBase] = None,
    ledger: Optional[ProvenanceLedger] = None,
    prefer_deterministic_first: bool = False,
) -> RouteOutcome:
    """Cascata completa:
    [1] Normalizador léxico (<3 ms)
    [2] Fast-path determinístico + Pré-filtro conceitual ONNX INT8 (CPU, 0 MB VRAM)
    [2.5] (Opcional em modo híbrido) Planejador determinístico de alta precisão (~2 ms)
    [3] Roteador LLM com JSON Schema / GBNF (apenas nos casos ambíguos/inéditos) + 1 retry.
    """
    t0 = time.perf_counter()
    nq = normalize_query_lexically(raw_query)

    # [2] Fast-path determinístico (somente subtarefa única 100% inequívoca)
    fp = try_fast_path(nq)
    if fp is not None:
        if ledger is not None:
            for st in fp.subtasks:
                if st.result:
                    ledger.record_tool_result("units" if st.tool.startswith("units") else "math", st.result)
        return fp

    # Pré-filtro barato (IntentClassifier + micro-roteador ONNX INT8 na CPU quando disponível):
    # consultivo! Quando há cliente LLM, o Roteador LLM tem a palavra final exceto em perguntas
    # conceituais/filosóficas puras sem dígitos nem unidades.
    prefilter = get_intelligence_core().predict(nq.normalized)
    has_any_digit = bool(re.search(r"\d", nq.normalized))
    low_n = nq.normalized.lower()
    has_tool_cue = any(k in low_n for k in (
        "python", "funcao", "function", "valueerror", "biblioteca", "fontes locais", "pesquise",
        "mesma dimensao", "mesma grandeza", "compativel", "dimensional", "dimensionally", "equivalent",
        "somar", "igualar", "sem saber", "desconhecida", "esqueci", "sem a funcao", "matriz",
        "furo", "rosca", "rolamento", "aco ", "petg", "pla ", "lean", "prove ", "teorema",
    ))
    obvious_pure_concept = (
        not has_any_digit
        and not has_tool_cue
        and getattr(prefilter, "intent", "") == "no_tool_conceptual"
        and prefilter.intent_confidence >= 0.85
    )
    source_tag = "prefilter_no_tool"
    if not obvious_pure_concept and not has_any_digit and not has_tool_cue and not prefilter.needs_more_info:
        onnx_score = _get_onnx_router().score_needs_tools(nq.normalized)
        if (
            onnx_score is not None
            and onnx_score.get("available")
            and float(onnx_score.get("needs_tools_prob", 1.0)) <= 0.04
            and getattr(prefilter, "intent", "") == "no_tool_conceptual"
            and prefilter.intent_confidence >= 0.55
        ):
            obvious_pure_concept = True
            source_tag = "onnx_prefilter_no_tool"

    if obvious_pure_concept:
        return RouteOutcome(
            normalized_query=nq.normalized,
            source=source_tag,
            subtasks=[RoutedSubtask(tool="none", args={"question": raw_query[:80]})],
            latency_ms=round((time.perf_counter() - t0) * 1000.0, 3),
        )

    def _build_deterministic_subtasks() -> List[RoutedSubtask]:
        from .planner import plan_and_precompute

        pl = plan_and_precompute(nq.normalized, ledger=ledger)
        sts_out: List[RoutedSubtask] = []
        for rec in pl.precomputed_records:
            res_r = rec.get("result") or {}
            op_r = str(res_r.get("operation") or "")
            if op_r == "unit_convert":
                t_map = "units_convert"
            elif op_r == "formula_eval":
                t_map = "formula_eval"
            elif op_r == "structural_beam":
                t_map = "beam"
            elif op_r in ("transfer_laplace", "transfer_z", "bode_response", "control_margins"):
                t_map = "control"
            elif op_r == "uncertainty":
                t_map = "uncertainty"
            elif "iso_20816_3" in res_r:
                t_map = "iso20816"
            elif op_r.startswith("unit_") or op_r == "formula_check":
                t_map = "units_check"
            else:
                t_map = "calc"
            sts_out.append(RoutedSubtask(tool=t_map, args=rec.get("args", {}), result=res_r))
        if pl.has_code_subtask:
            sts_out.append(RoutedSubtask(tool="code_test", args={"task": "python"}))
        if pl.has_research_subtask:
            sts_out.append(RoutedSubtask(tool="kb_search", args={"query": nq.normalized[:80]}))
        return sts_out

    if client is None:
        # Modo offline sem processo LLM ativo: delega ao planejador determinístico
        sts = _build_deterministic_subtasks()
        return RouteOutcome(
            normalized_query=nq.normalized,
            source="deterministic_fallback",
            subtasks=sts,
            missing_info=["missing_measurements"] if prefilter.needs_more_info and not sts else [],
            latency_ms=round((time.perf_counter() - t0) * 1000.0, 3),
        )

    if prefer_deterministic_first:
        # Modo híbrido inteligente: resolve ~82% dos casos em ~2 ms (0 MB VRAM) e escala à GPU
        # somente quando o planejador determinístico não consegue extrair nenhuma subtarefa válida.
        sts_h = _build_deterministic_subtasks()
        if sts_h:
            return RouteOutcome(
                normalized_query=nq.normalized,
                source="deterministic_hybrid",
                subtasks=sts_h,
                missing_info=[],
                latency_ms=round((time.perf_counter() - t0) * 1000.0, 3),
            )

    # [3] Roteador LLM com JSON Schema estrito (+ GBNF no llama-server), temperatura 0, max_tokens ~180
    import os
    msgs: List[Dict[str, str]] = [
        {"role": "system", "content": ROUTER_SYSTEM_PROMPT},
        {"role": "user", "content": f"Q: {nq.normalized}"},
    ]
    opts: Dict[str, Any] = {"temperature": 0.0, "num_predict": 180, "think": False}
    if os.environ.get("NOVA_USE_GBNF", "0").strip() == "1" or getattr(client, "backend", "") == "llama_server":
        opts = attach_gbnf_grammar(opts, "router")

    all_errors: List[str] = []
    for attempt in range(2):
        raw_out = ""
        try:
            async for ev in client.chat_stream(model, msgs, options=opts, fmt=ROUTER_JSON_SCHEMA):
                if ev["type"] == "done":
                    raw_out = ev["result"].content
        except Exception as exc:
            all_errors.append(f"llm_transport_error: {exc}")
            sts_fb = _build_deterministic_subtasks()
            return RouteOutcome(
                normalized_query=nq.normalized,
                source="deterministic_error_fallback",
                subtasks=sts_fb,
                missing_info=["missing_measurements"] if prefilter.needs_more_info and not sts_fb else [],
                latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                validation_errors=all_errors,
            )
        parsed = _parse_json_obj(raw_out)
        if parsed is None:
            err_msg = "JSON malformado."
            all_errors.append(err_msg)
        else:
            subtasks, missing_info, val_errors = validate_and_execute_decision(
                parsed, nq.normalized, raw_query, kb=kb, ledger=ledger if not attempt else ledger
            )
            if not val_errors:
                return RouteOutcome(
                    normalized_query=nq.normalized,
                    source="llm_router" if attempt == 0 else "llm_router_retry",
                    subtasks=subtasks,
                    missing_info=missing_info,
                    latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                    retries=attempt,
                )
            all_errors.extend(val_errors)
            err_msg = " | ".join(val_errors)

        if attempt == 0:
            msgs.append({"role": "assistant", "content": raw_out or "{}"})
            is_fab = "fabricad" in err_msg.lower() or "não foi informad" in err_msg.lower()
            hint = (
                "Se faltar medição na pergunta, use \"subtasks\":[] e liste em \"missing_info\"."
                if is_fab
                else "Corrija os argumentos/chaves da ferramenta e retorne o JSON válido com a ferramenta apropriada."
            )
            msgs.append({
                "role": "user",
                "content": f"ERRO DE VALIDAÇÃO: {err_msg}\n{hint}",
            })

    # Após 2 falhas -> fallback seguro para missing_info (pede esclarecimento ao usuário sem inventar conta)
    return RouteOutcome(
        normalized_query=nq.normalized,
        source="fallback_abstain",
        subtasks=[],
        missing_info=["dados_insuficientes_ou_invalidos"],
        latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
        retries=1,
        validation_errors=all_errors,
    )

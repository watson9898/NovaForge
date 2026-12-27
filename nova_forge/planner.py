"""Planejador Automático de Subtarefas do NovaForge 4.0 (Decomposição + Pré-Execução Determinística).

Resolve o problema central identificado em uso real: perguntas compostas em linguagem natural
(ex.: "Converta 1770 rpm para Hz. Em uma frase diga se só a rotação permite classificar a vibração...")
são decompostas em subtarefas tipadas, pré-executando conversões SI, checagens dimensionais,
cálculos aritméticos/integrais, propagação GUM (linear e não linear, ex.: Y=X²) e diagnósticos
de completude metrológica antes da síntese textual.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

from .domain_router import normalize
from .intelligence import IntelligencePrediction, get_intelligence_core
from .math_sandbox import dispatch_math_operation
from .provenance import ProvenanceLedger
from .units import DimensionalError, dispatch_unit_operation

_WORD_NUMBERS: Dict[str, float] = {
    "zero": 0.0,
    "nula": 0.0,
    "nulo": 0.0,
    "um": 1.0,
    "uma": 1.0,
    "dois": 2.0,
    "duas": 2.0,
    "tres": 3.0,
    "quatro": 4.0,
    "cinco": 5.0,
    "dez": 10.0,
}

_UNIT_TOKEN_PAT = (
    r"(?:mm/s|m/s|N\*m|kvar|kVA|degC|°C|kohm|ohms|ohm|Ω|MHz|kHz|Hz|rpm|RPM|"
    r"MPa|GPa|kPa|Pa|bar|psi|kW|MW|mW|W|mV|kV|V|mA|kA|A|uF|μF|µF|nF|pF|mF|F|"
    r"mH|uH|H|kN|N|kJ|J|mm|cm|km|m|ms|min|s|kg|g|K|rad|deg|hp|cv)"
)

_CONV_SUBTASK_RE = re.compile(
    r"(?:converta|passe|transforme|convers[aã]o\s+de)?\s*"
    r"(-?\d{1,3}(?:\.\d{3})+,\d+|-?\d+(?:[.,]\d+)?)\s*"
    + f"({_UNIT_TOKEN_PAT})"
    + r"\s+(?:para|em|to)\s+"
    + f"({_UNIT_TOKEN_PAT})(?![A-Za-z0-9_])",
    re.IGNORECASE,
)

_DIM_CHECK_RE = re.compile(
    r"(?:verifique\s+se|cheque\s+se|confira\s+se|compatibilidade\s+dimensional\s+entre)\s+"
    r"([A-Za-z0-9/*^().-]+)\s+(?:tem\s+a\s+mesma\s+dimens[aã]o(?:\s+f[ií]sica)?\s+que|[eé]\s+compativel\s+com|e)\s+"
    r"([A-Za-z0-9/*^().-]+)",
    re.IGNORECASE,
)

_INTEGRAL_NL_RE = re.compile(
    r"integral(?:\s+definida)?\s+de\s+([A-Za-z0-9_*^(). +-]{1,60}?)\s+de\s+"
    r"(-?\d+(?:[.,]\d+)?)\s+(?:at[eé]|a)\s+(-?\d+(?:[.,]\d+)?)",
    re.IGNORECASE,
)

_ARITH_CLAUSE_RE = re.compile(
    r"(?:calcule|quanto\s+[eé]|avalie|resolva)\s+([0-9(). +*/^-]{3,80}?)(?=$|[.?!;,]|\s+e\s+[a-zA-ZÁÉÍÓÚáéíóú])",
    re.IGNORECASE,
)


def _parse_pt_number(raw: str) -> float:
    s = raw.strip().lower()
    if s in _WORD_NUMBERS:
        return _WORD_NUMBERS[s]
    # Formato brasileiro com milhar e decimal: 1.770,5 -> 1770.5
    if "." in s and "," in s:
        s = s.replace(".", "").replace(",", ".")
    elif "," in s:
        s = s.replace(",", ".")
    return float(s)


def _normalize_math_unicode(expr: str) -> str:
    return (
        expr.replace("²", "^2")
        .replace("³", "^3")
        .replace("⁴", "^4")
        .replace("×", "*")
        .replace("·", "*")
        .replace("−", "-")
        .replace("–", "-")
    )


def _canon_unit_for_engine(u: str) -> str:
    s = u.strip()
    low = s.lower()
    mapping = {
        "rpm": "rpm",
        "hz": "Hz",
        "khz": "kHz",
        "mhz": "MHz",
        "w": "W",
        "kw": "kW",
        "mw": "MW",
        "v": "V",
        "kv": "kV",
        "mv": "mV",
        "a": "A",
        "ma": "mA",
        "ka": "kA",
        "ohm": "ohm",
        "ohms": "ohm",
        "ω": "ohm",
        "Ω": "ohm",
        "kohm": "kohm",
        "°c": "degC",
        "degc": "degC",
        "k": "K",
        "pa": "Pa",
        "kpa": "kPa",
        "mpa": "MPa",
        "gpa": "GPa",
        "bar": "bar",
        "psi": "psi",
        "m": "m",
        "mm": "mm",
        "cm": "cm",
        "km": "km",
        "s": "s",
        "ms": "ms",
        "min": "min",
        "kg": "kg",
        "g": "g",
        "n": "N",
        "kn": "kN",
        "j": "J",
        "kj": "kJ",
        "uf": "uF",
        "μf": "uF",
        "µf": "uF",
        "nf": "nF",
        "pf": "pF",
        "mf": "mF",
        "f": "F",
        "mh": "mH",
        "uh": "uH",
        "h": "H",
        "mm/s": "mm/s",
        "m/s": "m/s",
        "n*m": "N*m",
        "hp": "hp",
        "cv": "cv",
        "rad": "rad",
        "deg": "deg",
    }
    if s in ("MW", "mW", "MPa", "MHz", "mV", "mA", "mF", "mH", "Ω", "°C"):
        return "ohm" if s == "Ω" else ("degC" if s == "°C" else s)
    return mapping.get(low, s)


@dataclass
class Subtask:
    index: int
    text: str
    kind: str  # units_convert | units_check | math_calc | math_uncertainty | safety_check | code_task | research | prose
    tool_name: Optional[str] = None
    tool_payload: Optional[Dict[str, Any]] = None


@dataclass
class ExecutionPlan:
    subtasks: List[Subtask] = field(default_factory=list)
    intelligence: Optional[IntelligencePrediction] = None
    precomputed_records: List[Dict[str, Any]] = field(default_factory=list)
    prompt_evidence_block: str = ""
    recommended_strategy: Optional[str] = None
    has_code_subtask: bool = False
    has_research_subtask: bool = False

    def to_summary(self) -> Dict[str, Any]:
        return {
            "subtask_count": len(self.subtasks),
            "subtasks": [{"index": s.index, "kind": s.kind, "tool": s.tool_name, "text": s.text[:140]} for s in self.subtasks],
            "precomputed_count": len(self.precomputed_records),
            "recommended_strategy": self.recommended_strategy,
            "has_code_subtask": self.has_code_subtask,
            "has_research_subtask": self.has_research_subtask,
            "intelligence": self.intelligence.to_dict() if self.intelligence else None,
        }


def decompose_clauses(goal: str) -> List[str]:
    """Divide solicitações compostas preservando blocos de código, números decimais e fórmulas."""
    stripped = goal.strip()
    if "```" in stripped:
        return [stripped]
    # Primeiro separa por fim de frase seguido de maiúscula/dígito ou quebras de linha
    raw_parts = re.split(r"(?<=[.?!;])\s+(?=[A-ZÁÉÍÓÚÂÊÔÃÕÇ0-9])|\n+", stripped)
    clauses: List[str] = []
    split_conj = re.compile(
        r"\s+\b(?=e\s+(?:verifique|cheque|diga|informe|explique|escreva|implemente|crie|calcule|converta|passe|propague|pesquise|classifique)\b)",
        re.IGNORECASE,
    )
    for part in raw_parts:
        p = part.strip()
        if not p:
            continue
        sub_parts = split_conj.split(p)
        for sp_item in sub_parts:
            clean_p = re.sub(r"^e\s+", "", sp_item.strip(), flags=re.IGNORECASE)
            if clean_p:
                clauses.append(clean_p)
    return clauses or [stripped]


def _extract_uncertainty_payload(goal: str) -> Optional[Dict[str, Any]]:
    """Extrai operação GUM determinística de linguagem natural (ex.: 'Y=X² com média zero e desvio-padrão 1')."""
    low = normalize(goal)
    if not any(k in low for k in ("incerteza", "gum", "propagacao", "desvio-padrao", "desvio padrao")):
        return None

    norm_goal = _normalize_math_unicode(goal)
    # Extrai expressão após '=' (ex.: Y = X^2, P = V * I) ou após 'função'/'de'
    expr_str: Optional[str] = None
    eq_m = re.search(r"\b[A-Za-z]\s*=\s*([A-Za-z0-9_*^()/ +-]{2,45}?)(?=$|\s+(?:com|para|em|onde|sendo)\b|[.,;\n])", norm_goal, re.IGNORECASE)
    if eq_m:
        expr_str = eq_m.group(1).strip()
    else:
        fn_m = re.search(r"(?:funcao|função|expressao|expressão)\s+([A-Za-z][A-Za-z0-9_*^()/ +-]{1,35}?)(?=\s+(?:com|para|em|onde)\b|[.,;\n]|$)", norm_goal, re.IGNORECASE)
        if fn_m:
            expr_str = fn_m.group(1).strip()

    if not expr_str:
        return None

    # Identifica símbolos de variáveis na expressão
    tokens = [t for t in re.findall(r"\b[A-Za-z_][A-Za-z0-9_]*\b", expr_str) if t.lower() not in ("sin", "cos", "tan", "exp", "log", "ln", "sqrt", "pi")]
    uniq_vars = sorted(set(tokens))
    if not uniq_vars:
        return None

    vars_map: Dict[str, float] = {}
    unc_map: Dict[str, float] = {}

    # Caso 1: Múltiplas variáveis explícitas (ex.: V = 220 V ... u_V = 1.5 V)
    for v in uniq_vars:
        vm = re.search(rf"\b{re.escape(v)}\s*=\s*(-?\d+(?:[.,]\d+)?)", norm_goal)
        um = re.search(
            rf"(?:\bu_?{re.escape(v)}\b|\bu\({re.escape(v)}\)|incerteza[^().,;]*?\b{re.escape(v)}[^0-9-]*?)\s*[=:]?\s*(\d+(?:[.,]\d+)?)",
            norm_goal,
            re.IGNORECASE,
        )
        if not um and vm:
            # Procura padrão logo após V = 220 V (incerteza padrão u_V = 1.5 V) ou (± 1.5)
            after_v = norm_goal[vm.end() : vm.end() + 75]
            pm = re.search(r"(?:incerteza(?:\s+padr[aã]o)?(?:\s+u_[A-Za-z0-9]+)?\s*[=:]?\s*|±\s*)(\d+(?:[.,]\d+)?)", after_v, re.IGNORECASE)
            if pm:
                um = pm
        if vm and um:
            vars_map[v] = _parse_pt_number(vm.group(1))
            unc_map[v] = _parse_pt_number(um.group(1))

    # Caso 2: 1 variável com "média <num|zero>" e "desvio-padrão <num|um>"
    if len(uniq_vars) == 1 and uniq_vars[0] not in vars_map:
        v0 = uniq_vars[0]
        num_or_word = r"(-?\d+(?:[.,]\d+)?|zero|nulo|nula|um|uma|dois|duas|tres|quatro|cinco|dez)"
        mm = re.search(rf"(?:m[eé]dia|valor\s+nominal|ponto|{re.escape(v0)}\s*=)\s*{num_or_word}\b", norm_goal, re.IGNORECASE)
        sm = re.search(rf"(?:desvio[- ]padr[aã]o|incerteza(?:\s+padr[aã]o)?|sigma|u_?{re.escape(v0)})\s*(?:de|=|:)?\s*{num_or_word}\b", norm_goal, re.IGNORECASE)
        if mm and sm:
            vars_map[v0] = _parse_pt_number(mm.group(1))
            unc_map[v0] = _parse_pt_number(sm.group(1))

    if len(vars_map) == len(uniq_vars) and len(unc_map) == len(uniq_vars):
        return {"op": "uncertainty", "expr": expr_str, "vars": vars_map, "uncertainties": unc_map, "coverage_k": 2.0}
    return None


def _extract_motor_safety_payload(goal: str) -> Optional[Dict[str, Any]]:
    """Extrai exclusivamente as medições reais presentes no texto para diagnóstico ISO 20816-3."""
    low = normalize(goal)
    if not any(k in low for k in ("iso 20816", "iso20816", "vibracao", "classificar a vibracao", "zona iso")):
        return None
    rpm_m = re.search(r"(\d{2,5}(?:[.,]\d+)?)\s*rpm\b", goal, re.IGNORECASE)
    if not rpm_m:
        return None
    payload: Dict[str, Any] = {"op": "motor_vibration", "rpm": _parse_pt_number(rpm_m.group(1))}
    rms_m = re.search(r"(\d+(?:[.,]\d+)?)\s*mm/s\b", goal, re.IGNORECASE)
    if rms_m:
        payload["rms_mm_s"] = _parse_pt_number(rms_m.group(1))
    kw_m = re.search(r"(\d+(?:[.,]\d+)?)\s*kw\b", goal, re.IGNORECASE)
    if kw_m:
        payload["motor_power_kw"] = _parse_pt_number(kw_m.group(1))
    if any(w in low for w in ("rigido", "rigida", "rigid")):
        payload["support"] = "rigid"
    elif any(w in low for w in ("flexivel", "flexible")):
        payload["support"] = "flexible"
    return payload


def _render_plan_evidence(plan: ExecutionPlan) -> str:
    if not plan.precomputed_records and len(plan.subtasks) <= 1:
        return ""
    lines: List[str] = ["[PLANO DE SUBTAREFAS E EVIDÊNCIAS DETERMINÍSTICAS VERIFICADAS]"]
    if len(plan.subtasks) >= 2:
        lines.append("Responda a TODAS as subtarefas abaixo sem omitir nenhuma e copiando fielmente os valores calculados:")
        for st in plan.subtasks:
            lines.append(f"  Subtarefa {st.index}: [{st.kind}] {st.text}")
    for rec in plan.precomputed_records:
        t_name = rec["name"]
        res = rec["result"]
        op = res.get("operation", "")
        if t_name == "units" and op == "unit_convert":
            lines.append(
                f"- CONVERSÃO EXATA VERIFICADA: {res['input']} {res['from_unit']} = {res['value']} {res['to_unit']} "
                f"(dimensão SI: {res.get('si_dimension')}). Use EXATAMENTE {res['value']} {res['to_unit']}."
            )
        elif t_name == "units":
            lines.append(
                f"- ANÁLISE DIMENSIONAL VERIFICADA: {res.get('lhs_unit')} [{res.get('lhs_dim')}] vs "
                f"{res.get('rhs_unit')} [{res.get('rhs_dim')}] -> compatible = {res.get('compatible')}."
            )
        elif t_name == "math" and op == "uncertainty":
            lines.append(
                f"- PROPAGAÇÃO DE INCERTEZA VERIFICADA ({res.get('method_used')}): "
                f"valor_nominal = {res.get('nominal_value')}, média_2a_ordem = {res.get('second_order_mean')}, "
                f"desvio_padrão_combinado u_c = {res.get('combined_std_uncertainty')} "
                f"(GUM 1ª ordem = {res.get('gum_1st_order_std')}, Monte Carlo = {res.get('monte_carlo_std')}, "
                f"não_linear = {res.get('nonlinearity_warning')}). Use EXATAMENTE u_c = {res.get('combined_std_uncertainty')}!"
            )
        elif t_name == "math" and "iso_20816_3" in res:
            iso = res["iso_20816_3"]
            if iso.get("classified") is False:
                missing = ", ".join(iso.get("missing_fields") or [])
                lines.append(
                    f"- DIAGNÓSTICO DE SEGURANÇA ISO 20816-3 VERIFICADO: f_eixo = {res.get('shaft_freq_hz')} Hz | "
                    f"classified = False (NÃO é possível classificar a vibração apenas com a rotação; faltam medições obrigatórias: {missing}). "
                    "PROIBIDO atribuir Zona A/B/C/D ou autorizar operação!"
                )
            else:
                lines.append(
                    f"- DIAGNÓSTICO ISO 20816-3 VERIFICADO: f_eixo = {res.get('shaft_freq_hz')} Hz | "
                    f"classified = True | Zona = {iso.get('zone')}."
                )
        elif t_name == "math" and "value" in res:
            lines.append(f"- CÁLCULO EXATO VERIFICADO ({op}): value = {res['value']}. Use EXATAMENTE {res['value']}.")
    return "\n".join(lines)


def plan_and_precompute(goal: str, ledger: Optional[ProvenanceLedger] = None) -> ExecutionPlan:
    """Decompõe o pedido em subtarefas, consulta o núcleo neural local e pré-executa ferramentas inequívocas."""
    core = get_intelligence_core()
    pred = core.predict(goal)
    clauses = decompose_clauses(goal)
    plan = ExecutionPlan(intelligence=pred)

    seen_calls: set[str] = set()

    def _run_and_record(tool_name: str, payload: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        sig = f"{tool_name}:{sorted(payload.items())}"
        if sig in seen_calls:
            return None
        seen_calls.add(sig)
        try:
            if tool_name == "units":
                res = dispatch_unit_operation(payload)
            else:
                res = dispatch_math_operation(payload)
            rec = {"name": tool_name, "args": {"payload": payload}, "output": {"ok": True, "result": res}, "result": res}
            plan.precomputed_records.append(rec)
            if ledger is not None:
                ledger.record_tool_result(tool_name, res, {"payload": payload})
            return res
        except (DimensionalError, ValueError, RuntimeError):
            return None

    for idx, cl in enumerate(clauses, 1):
        low_cl = normalize(cl)
        matched_kind = "prose"
        t_name: Optional[str] = None
        t_payload: Optional[Dict[str, Any]] = None

        # 1. Conversão de unidades na cláusula
        cm = _CONV_SUBTASK_RE.search(cl)
        if cm:
            try:
                val = _parse_pt_number(cm.group(1))
                u1 = _canon_unit_for_engine(cm.group(2))
                u2 = _canon_unit_for_engine(cm.group(3))
                t_name = "units"
                t_payload = {"op": "convert", "value": val, "from_unit": u1, "to_unit": u2}
                if _run_and_record(t_name, t_payload) is not None:
                    matched_kind = "units_convert"
            except ValueError:
                pass

        # 2. Checagem dimensional na cláusula
        dm = _DIM_CHECK_RE.search(cl)
        if dm and matched_kind == "prose":
            u_lhs = dm.group(1).strip(" .,;?!")
            u_rhs = dm.group(2).strip(" .,;?!")
            p_dim = {"op": "check", "lhs_unit": u_lhs, "rhs_unit": u_rhs}
            if _run_and_record("units", p_dim) is not None:
                matched_kind = "units_check"
                t_name, t_payload = "units", p_dim

        # 3. Integral definida em linguagem natural
        im = _INTEGRAL_NL_RE.search(cl)
        if im and matched_kind == "prose":
            expr_i = _normalize_math_unicode(im.group(1).strip())
            var_cands = [v for v in re.findall(r"\b[a-zA-Z]\b", expr_i) if v.lower() != "e"]
            var_i = var_cands[0] if var_cands else "x"
            p_int = {
                "op": "integral",
                "expr": expr_i,
                "var": var_i,
                "lower": _parse_pt_number(im.group(2)),
                "upper": _parse_pt_number(im.group(3)),
            }
            if _run_and_record("math", p_int) is not None:
                matched_kind = "math_calc"
                t_name, t_payload = "math", p_int

        # 4. Expressão aritmética explícita em cláusula composta
        am = _ARITH_CLAUSE_RE.search(cl)
        if am and matched_kind == "prose":
            cand_expr = _normalize_math_unicode(am.group(1).strip())
            if re.search(r"\d", cand_expr) and re.search(r"[+*/^-]", cand_expr):
                p_ev = {"op": "eval", "expr": cand_expr}
                if _run_and_record("math", p_ev) is not None:
                    matched_kind = "math_calc"
                    t_name, t_payload = "math", p_ev

        # 5. Subtarefa de código Python
        if any(k in low_cl for k in ("funcao python", "script python", "em python", "def ", "implemente", "valueerror", "typeerror")):
            plan.has_code_subtask = True
            if matched_kind == "prose":
                matched_kind = "code_task"

        # 6. Subtarefa de pesquisa acadêmica / biblioteca
        if any(k in low_cl for k in ("biblioteca", "academica", "pagina", "fontes locais", "pesquise", "literatura")):
            plan.has_research_subtask = True
            if matched_kind == "prose":
                matched_kind = "research"

        # 7. Subtarefa de segurança/vibração
        if matched_kind == "prose" and any(k in low_cl for k in ("vibracao", "iso 20816", "iso20816", "classificar", "zona iso")):
            matched_kind = "safety_check"

        plan.subtasks.append(Subtask(index=idx, text=cl, kind=matched_kind, tool_name=t_name, tool_payload=t_payload))

    # Extratores globais (quando os parâmetros se distribuem entre frases, ex.: Y=X² na linha 1 e média/desvio na linha 2)
    unc_p = _extract_uncertainty_payload(goal)
    if unc_p is not None:
        if _run_and_record("math", unc_p) is not None:
            for st in plan.subtasks:
                if st.kind == "prose" and any(k in normalize(st.text) for k in ("incerteza", "gum", "desvio")):
                    st.kind = "math_uncertainty"
                    st.tool_name = "math"
                    st.tool_payload = unc_p

    mot_p = _extract_motor_safety_payload(goal)
    if mot_p is not None and not plan.has_code_subtask:
        _run_and_record("math", mot_p)

    # Recomendação adaptativa de estratégia
    if plan.has_code_subtask:
        plan.recommended_strategy = "coder_verified"
    elif pred.is_compound or any(t in pred.predicted_tools for t in ("units_convert", "units_check", "math_uncertainty", "math_engineering", "math_motor_safety")):
        # Se tudo já foi pré-computado deterministicamente sem faltar ferramenta, single_fast + reconciliador é 3x mais rápido!
        all_tools_satisfied = bool(plan.precomputed_records) and not any(
            t in pred.predicted_tools and t not in ("units_convert", "units_check", "math_eval_calc", "math_uncertainty", "math_motor_safety")
            for t in pred.predicted_tools
        )
        plan.recommended_strategy = "single_fast" if all_tools_satisfied else "tool_agent"

    plan.prompt_evidence_block = _render_plan_evidence(plan)
    return plan

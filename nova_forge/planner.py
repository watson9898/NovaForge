"""Planejador Automático de Subtarefas do NovaForge v5.2 (Normalização + Decomposição + Extração OOD Determinística).

Resolve perguntas reais de engenharia em PT-BR e EN (simples, coloquiais, com typos, unidades por
extenso ou compostas), aplicando normalização léxica, detecção honesta de dados faltantes e
pré-execução determinística (conversões SI bidirecionais, checagem dimensional, fórmulas físicas,
cálculo simbólico/numérico, vigas, controle BIBO, incerteza GUM e ISO 20816-3).
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

from .domain_router import normalize
from .intelligence import (
    IntelligencePrediction,
    get_intelligence_core,
    has_explicit_missing_data_cue,
)
from .math_sandbox import dispatch_math_operation
from .normalizer import normalize_query_lexically
from .provenance import ProvenanceLedger
from .units import DimensionalError, dispatch_unit_operation, parse_unit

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
    r"(?:kg\*m/s\^2|N/m\^2|N/m2|N\*m|V/ohm|V\*A|J/s|C/s|mm/s|m/s|kvar|kVA|degC|°C|"
    r"kohm|Mohm|mohm|ohms|ohm|Ω|MHz|kHz|Hz|rpm|RPM|"
    r"MPa|GPa|kPa|Pa|bar|psi|kW|MW|mW|W|mV|kV|V|mA|kA|A|uF|μF|µF|nF|pF|mF|F|"
    r"mH|uH|H|kN|N|kJ|J|mm|cm|km|um|m|in|ft|ms|us|min|h|s|kg|g|lb|K|rad|deg|hp|cv)"
)

_COMPOUND_UNIT_PAT = (
    r"(?:kg\*m/s\^2|N/m\^2|N/m2|N\*m|V/ohm|V\*A|J/s|C/s|mm/s|m/s|kvar|kVA|degC|"
    r"kohm|Mohm|mohm|ohm|MHz|kHz|Hz|rpm|GPa|MPa|kPa|Pa|bar|psi|MW|kW|mW|W|kV|mV|V|"
    r"kA|mA|A|uF|nF|pF|mF|F|mH|uH|H|kN|N|kJ|J|km|cm|mm|m|in|ft|ms|min|h|s|kg|g|lb|K|rad|deg|hp|cv)"
)

_NUM_PAT = r"-?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?"

_DIM_CUE_RE = re.compile(
    r"\b(?:mesma\s+dimensao|mesma\s+grandeza|compativel|incompativel|dimensional|"
    r"dimensionalmente|dimensionally|same\s+(?:si\s+)?dimension|homogeneidade|"
    r"somar\s+.+?\s+com|igualar\s+.+?\s+com|igual\s+a\s+.+?\s+dimensionalmente)\b",
    re.IGNORECASE,
)

_CONCEPTUAL_ONLY_RE = re.compile(
    r"^\s*(?:o\s+que\s+e|qual\s+a\s+diferenca|por\s+que|para\s+que\s+serve|"
    r"explique\s+em\s+poucas\s+palavras|o\s+que\s+diz|em\s+python,\s*qual\s+a\s+diferenca)\b",
    re.IGNORECASE,
)

_CODE_IMPL_VERB_RE = re.compile(
    r"\b(?:escrev\w*|implement\w*|crie|criar|faca|def\s+[a-z_]|write\s+a\s+python|script\s+python)\b",
    re.IGNORECASE,
)


def _parse_pt_number(raw: str) -> float:
    s = raw.strip().lower()
    if s in _WORD_NUMBERS:
        return _WORD_NUMBERS[s]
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
    s = u.strip().rstrip(".,;?!:")
    exact_keep = {
        "MW", "mW", "MPa", "GPa", "kPa", "Pa", "MHz", "kHz", "Hz",
        "mV", "kV", "uV", "V", "mA", "kA", "uA", "A", "mF", "uF", "nF", "pF", "F",
        "mH", "uH", "H", "kN", "N", "kJ", "J", "Mohm", "kohm", "mohm", "degC", "K",
        "N*m", "N/m^2", "J/s", "C/s", "V/ohm", "V*A", "kg*m/s^2",
    }
    if s in exact_keep:
        return s
    if s == "Ω":
        return "ohm"
    if s == "°C":
        return "degC"
    if s == "N/m2":
        return "N/m^2"
    mapping = {
        "rpm": "rpm", "hz": "Hz", "khz": "kHz", "mhz": "MHz",
        "w": "W", "kw": "kW", "v": "V", "kv": "kV", "mv": "mV",
        "a": "A", "ma": "mA", "ka": "kA", "ohm": "ohm", "ohms": "ohm", "kohm": "kohm",
        "degc": "degC", "k": "K", "pa": "Pa", "kpa": "kPa", "mpa": "MPa", "gpa": "GPa",
        "bar": "bar", "psi": "psi", "m": "m", "mm": "mm", "cm": "cm", "km": "km",
        "in": "in", "ft": "ft", "s": "s", "ms": "ms", "min": "min", "h": "h",
        "kg": "kg", "g": "g", "lb": "lb", "n": "N", "kn": "kN", "j": "J", "kj": "kJ",
        "uf": "uF", "μf": "uF", "µf": "uF", "nf": "nF", "pf": "pF", "mf": "mF", "f": "F",
        "mh": "mH", "uh": "uH", "mm/s": "mm/s", "m/s": "m/s", "n*m": "N*m",
        "hp": "hp", "cv": "cv", "rad": "rad", "deg": "deg",
    }
    return mapping.get(s.lower(), s)


@dataclass
class Subtask:
    index: int
    text: str
    kind: str  # units_convert | units_check | math_calc | math_uncertainty | formula_eval | beam | control | safety_check | code_task | research | prose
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
    raw_parts = re.split(r"(?<=[.?!;])\s+(?=[A-ZÁÉÍÓÚÂÊÔÃÕÇ0-9])|\n+", stripped)
    clauses: List[str] = []
    split_conj = re.compile(
        r"\s+\b(?=e\s+(?:verifique|confira|cheque|diga|informe|explique|escreva|implemente|crie|calcule|converta|passe|propague|pesquise|classifique|tambem|qual\s+o\s+periodo|quanto\s+da)\b)",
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


def _extract_unit_conversions_in_clause(cl: str) -> List[Dict[str, Any]]:
    """Extrai conversões SI (diretas, inversas e multi-destino) validadas por igualdade dimensional."""
    if _DIM_CUE_RE.search(cl):
        return []
    low = normalize(cl)
    # Não confundir enunciados de viga, incerteza, controle ou energia cinética com conversão simples
    if any(k in low for k in ("incerteza", "gum", "desvio-padrao", "desvio padrao", "viga", "beam", "bibo", "transferencia", "energia cinetica", "ressonancia", "iso 20816", "iso20816", "vibracao")):
        # Exceção: cláusula explícita de conversão de rotação (ex.: "Converta 1770 rpm para Hz")
        if not re.search(r"\b(?:converta|passe|transforme|quantos?\s+hz|em\s+hz)\b", low):
            return []

    out: List[Dict[str, Any]] = []
    seen: set[Tuple[float, str, str]] = set()

    def _try_add(val_s: str, u1_s: str, u2_s: str) -> None:
        try:
            val = _parse_pt_number(val_s)
            u1 = _canon_unit_for_engine(u1_s)
            u2 = _canon_unit_for_engine(u2_s)
            if u1 == u2:
                return
            sp1, sp2 = parse_unit(u1), parse_unit(u2)
            if sp1.dim != sp2.dim:
                return
            key = (val, u1, u2)
            if key not in seen:
                seen.add(key)
                out.append({"op": "convert", "value": val, "from_unit": u1, "to_unit": u2})
        except (ValueError, DimensionalError):
            return

    # 1) Ordem direta: "<num> <u1> ... (para|em|to|into|in|equivale a|corresponde a|quantos|quanto|fica|da) ... <u2>"
    for m in re.finditer(
        rf"(?<![A-Za-z0-9_.])({_NUM_PAT})\s*({_UNIT_TOKEN_PAT})(?![A-Za-z0-9_])",
        cl,
        re.IGNORECASE,
    ):
        val_s, u1_s = m.group(1), m.group(2)
        tail = cl[m.end() :]
        # Procura uma ou mais unidades alvo na cauda após preposição/interrogativo
        for tm in re.finditer(
            rf"(?:\b(?:para|em|to|into|in|a|quantos?|quanto|how\s+many|equivale\s+a|corresponde\s+a)\b)\s+(?:o\s+|a\s+)?({_UNIT_TOKEN_PAT})(?![A-Za-z0-9_])",
            tail,
            re.IGNORECASE,
        ):
            _try_add(val_s, u1_s, tm.group(1))
            if len(out) >= 2:
                break

    # 2) Ordem inversa: "(quantos|quanto|how many|em|in) <u2> ... <num> <u1>"
    if not out:
        m_inv = re.search(
            rf"\b(?:quantos?|quanto|how\s+many|em|in)\s+({_UNIT_TOKEN_PAT})(?![A-Za-z0-9_]).*?(?<![A-Za-z0-9_.])({_NUM_PAT})\s*({_UNIT_TOKEN_PAT})(?![A-Za-z0-9_])",
            cl,
            re.IGNORECASE,
        )
        if m_inv:
            _try_add(m_inv.group(2), m_inv.group(3), m_inv.group(1))

    return out


def _extract_dim_check_in_clause(cl: str) -> Optional[Dict[str, Any]]:
    """Extrai verificação dimensional entre duas expressões de unidade SI em frases naturais PT/EN."""
    if not _DIM_CUE_RE.search(cl):
        return None

    # Remove palavras de ruído sem apagar tokens de unidades compostas
    # Busca todas as ocorrências de tokens de unidade (priorizando compostas como J/s, N/m^2, kg*m/s^2, V/ohm)
    # Exige que não sejam precedidas por dígito (para não confundir com medições numéricas)
    pat = re.compile(rf"(?<![A-Za-z0-9_/*^-])({_COMPOUND_UNIT_PAT})(?![A-Za-z0-9_/*^-])")
    found: List[str] = []
    # Ignora palavras comuns que coincidem com símbolos de 1 letra fora de contexto de unidade (ex.: "a", "e", "g", "m", "s", "h")
    _AMBIGUOUS_SINGLE = {"a", "e", "g", "h", "in", "m", "min", "s"}
    for m in pat.finditer(cl):
        raw_tok = m.group(1)
        if raw_tok in _AMBIGUOUS_SINGLE:
            # Só aceita se estiver maiúsculo ou próximo de palavras-chave de comparação
            before = cl[max(0, m.start() - 18) : m.start()].lower()
            if not any(k in before for k in ("igual a ", "que ", "com ", "as ", "entre ", " e ", "se ")):
                continue
        canon = _canon_unit_for_engine(raw_tok)
        try:
            parse_unit(canon)
        except DimensionalError:
            continue
        if canon not in found:
            found.append(canon)
        if len(found) == 2:
            break

    if len(found) == 2:
        return {"op": "check", "lhs_unit": found[0], "rhs_unit": found[1]}
    return None


def _extract_integral_in_clause(cl: str) -> Optional[Dict[str, Any]]:
    low = normalize(cl)
    if not any(k in low for k in ("integral", "area embaixo", "area sob", "under the curve")):
        return None
    norm_cl = _normalize_math_unicode(cl)
    pats = (
        r"(?:definite\s+)?integral(?:\s+definida)?\s+(?:de|of)\s+(?:y\s*=\s*)?([A-Za-z0-9_*^(). +-]{1,60}?)\s+(?:de|from)\s+(?:[a-zA-Z]\s*=\s*)?(" + _NUM_PAT + r")\s+(?:ate|a|to)\s+(?:[a-zA-Z]\s*=\s*)?(" + _NUM_PAT + r")",
        r"area\s+(?:embaixo|sob)\s+(?:da\s+)?curva\s+(?:[a-zA-Z]\s*=\s*)?([A-Za-z0-9_*^(). +-]{1,60}?)\s+(?:indo\s+)?de\s+(?:[a-zA-Z]\s*=\s*)?(" + _NUM_PAT + r")\s+(?:ate|a)\s+(?:[a-zA-Z]\s*=\s*)?(" + _NUM_PAT + r")",
    )
    for pat in pats:
        m = re.search(pat, norm_cl, re.IGNORECASE)
        if m:
            expr_i = m.group(1).strip()
            var_cands = [v for v in re.findall(r"\b[a-zA-Z]\b", expr_i) if v.lower() != "e"]
            var_i = var_cands[0] if var_cands else "x"
            return {
                "op": "integral",
                "expr": expr_i,
                "var": var_i,
                "lower": _parse_pt_number(m.group(2)),
                "upper": _parse_pt_number(m.group(3)),
            }
    return None


def _extract_derivative_in_clause(cl: str) -> Optional[Dict[str, Any]]:
    low = normalize(cl)
    if not any(k in low for k in ("derivada", "derivative", "inclinacao")):
        return None
    norm_cl = _normalize_math_unicode(cl)
    m = re.search(
        r"(?:derivada|derivative|inclinacao(?:\s*\(derivada\))?)\s+(?:de|of)\s+(?:f\([a-zA-Z]\)\s*=\s*|y\s*=\s*)?"
        r"([A-Za-z0-9_*^(). +-]{1,60}?)(?:\s+(?:exatamente\s+)?(?:no\s+ponto|em|at)\s+(?:([a-zA-Z])\s*=\s*)?(" + _NUM_PAT + r")|$|[.?])",
        norm_cl,
        re.IGNORECASE,
    )
    if not m:
        return None
    expr_d = m.group(1).strip().rstrip(".,;?")
    var_d = m.group(2) if m.group(2) else None
    if not var_d:
        cands = [v for v in re.findall(r"\b[a-zA-Z]\b", expr_d) if v.lower() != "e"]
        var_d = cands[0] if cands else "x"
    payload: Dict[str, Any] = {"op": "derivative", "expr": expr_d, "var": var_d}
    if m.group(3) is not None:
        payload["point"] = _parse_pt_number(m.group(3))
    return payload


def _extract_matrix_det_in_clause(cl: str) -> Optional[Dict[str, Any]]:
    low = normalize(cl)
    if "determinant" not in low:
        return None
    rows_raw = re.findall(r"\[([0-9.,eE+\-\s]+)\]", cl)
    matrix: List[List[float]] = []
    for row in rows_raw:
        nums = [x.strip() for x in re.split(r"[,;\s]+", row.strip()) if x.strip()]
        if len(nums) >= 2:
            try:
                matrix.append([_parse_pt_number(x) for x in nums])
            except ValueError:
                continue
    if len(matrix) >= 2 and len({len(r) for r in matrix}) == 1 and len(matrix) == len(matrix[0]):
        return {"op": "linear_algebra", "matrix": matrix}
    return None


def _extract_arithmetic_in_clause(cl: str) -> Optional[Dict[str, Any]]:
    low = normalize(cl)
    if any(k in low for k in ("integral", "derivada", "derivative", "incerteza", "viga", "bibo", "transferencia", "matriz", "determinante", "python", "funcao", "iso 20816", "vibracao")):
        return None
    s_arith = _normalize_math_unicode(cl)
    s_arith = re.sub(r"(?<=\d)\s*(?:vezes|times|multiplicado\s+por)\s*(?=-?\d)", " * ", s_arith, flags=re.IGNORECASE)
    s_arith = re.sub(r"(?<=\d)\s*(?:dividido\s+por|divided\s+by)\s*(?=-?\d)", " / ", s_arith, flags=re.IGNORECASE)
    m = re.search(
        r"(?:quanto\s+(?:da|e|vale)|what\s+is|calcule|resolva|avalie|conta[^:0-9()+-]*:?)\s*([0-9(). +*/^-]{3,80})",
        s_arith,
        re.IGNORECASE,
    )
    if not m:
        return None
    cand = m.group(1).strip().rstrip(".,;?")
    # Evita pegar números seguidos de unidade física (ex.: "220 V")
    after = s_arith[m.end() :].lstrip()
    if re.match(rf"^(?:{_UNIT_TOKEN_PAT})\b", after):
        return None
    if re.search(r"\d", cand) and re.search(r"[+*/^-]", cand):
        return {"op": "eval", "expr": cand}
    return None


def _extract_control_payload(text: str) -> Optional[Dict[str, Any]]:
    low = normalize(text)
    if not any(k in low for k in ("bibo", "funcao de transferencia", "transfer function", "polos", "g(s)")):
        return None
    m = re.search(r"([0-9sS+*^(). -]{1,30}?)\s*/\s*\(([0-9sS+*^(). -]{2,60}?)\)", _normalize_math_unicode(text))
    if not m:
        return None
    try:
        import sympy as sp
        s_sym = sp.Symbol("s")
        num_e = sp.sympify(m.group(1).strip().replace("^", "**"), locals={"s": s_sym, "S": s_sym})
        den_e = sp.sympify(m.group(2).strip().replace("^", "**"), locals={"s": s_sym, "S": s_sym})
        num_c = [float(c) for c in sp.Poly(num_e, s_sym).all_coeffs()] if num_e.has(s_sym) else [float(num_e)]
        den_c = [float(c) for c in sp.Poly(den_e, s_sym).all_coeffs()]
        if len(den_c) >= 2:
            return {"op": "transfer_laplace", "num": num_c, "den": den_c}
    except Exception:
        return None
    return None


def _extract_beam_payload(text: str) -> Optional[Dict[str, Any]]:
    low = normalize(text)
    if not any(k in low for k in ("viga", "beam")):
        return None
    norm_t = _normalize_math_unicode(text)
    # Comprimento L
    lm = re.search(r"(?:\bL\s*=\s*|(?:viga|balanco|biapoiada|engastada)\s+(?:de\s+)?)(" + _NUM_PAT + r")\s*(m|mm|cm)\b", norm_t, re.IGNORECASE)
    # Carga P/F
    pm = re.search(r"(?:\b[PF]\s*=\s*|com\s+|carga\s+(?:de\s+)?)(" + _NUM_PAT + r")\s*(kN|N)\b", norm_t, re.IGNORECASE)
    # Módulo de Young E
    em = re.search(r"\bE\s*=\s*(" + _NUM_PAT + r")\s*(GPa|MPa|Pa)\b", norm_t, re.IGNORECASE)
    # Momento de inércia I
    im = re.search(r"\bI\s*=\s*(" + _NUM_PAT + r")\s*(?:m\^4|m4)\b", norm_t, re.IGNORECASE)
    if not (lm and pm and em and im):
        return None

    length_m = _parse_pt_number(lm.group(1))
    lu = lm.group(2).lower()
    if lu == "mm":
        length_m *= 1e-3
    elif lu == "cm":
        length_m *= 1e-2

    load_n = _parse_pt_number(pm.group(1))
    if pm.group(2).lower() == "kn":
        load_n *= 1e3

    young_pa = _parse_pt_number(em.group(1))
    eu = em.group(2).lower()
    if eu == "gpa":
        young_pa *= 1e9
    elif eu == "mpa":
        young_pa *= 1e6

    inertia_m4 = _parse_pt_number(im.group(1))
    support_type = "simply_supported" if any(k in low for k in ("biapoiada", "simply supported")) else "cantilever"
    if any(k in low for k in ("distribuida", "uniform")):
        load_type = "uniform"
    elif support_type == "simply_supported" or any(k in low for k in ("centro", "meio", "center")):
        load_type = "point_center"
    else:
        load_type = "point_end"

    return {
        "op": "structural_beam",
        "support_type": support_type,
        "load_type": load_type,
        "length_m": length_m,
        "load_value": load_n,
        "young_pa": young_pa,
        "inertia_m4": inertia_m4,
    }


def _extract_physics_formulas(text: str) -> List[Tuple[str, Dict[str, Any]]]:
    """Extrai fórmulas físicas universais (Ohm/Potência, Energia Cinética, Ressonância LC) usando SI coerente."""
    low = normalize(text)
    if any(k in low for k in ("incerteza", "gum", "desvio-padrao", "desvio padrao", "iso 20816", "iso20816", "vibracao")):
        return []

    from .router import execute_formula_eval

    calls: List[Tuple[str, Dict[str, Any]]] = []

    # 1) Lei de Ohm / Potência elétrica (V + R)
    vm = re.search(r"(?<![A-Za-z0-9_.])(" + _NUM_PAT + r")\s*(kV|mV|V)(?![A-Za-z0-9_])", text)
    rm = re.search(r"(?<![A-Za-z0-9_.])(" + _NUM_PAT + r")\s*(Mohm|kohm|mohm|ohm)(?![A-Za-z0-9_])", text, re.IGNORECASE)
    if vm and rm:
        v_pair = [_parse_pt_number(vm.group(1)), _canon_unit_for_engine(vm.group(2))]
        r_pair = [_parse_pt_number(rm.group(1)), _canon_unit_for_engine(rm.group(2))]
        asks_current = any(k in low for k in ("corrente", "current", "ampere", "amper"))
        asks_power = any(k in low for k in ("potencia", "power", "dissipad"))
        if asks_current:
            calls.append(("formula_eval", {"expr": "V/R", "vars": {"V": v_pair, "R": r_pair}, "target_unit": "A"}))
        if asks_power:
            tgt_p = "kW" if re.search(r"\bkw\b", low) else "W"
            if asks_current and tgt_p == "kW":
                # Calcula potência em W e converte para kW (cobre compound formula_eval + units_convert)
                p_w = execute_formula_eval("V^2/R", {"V": v_pair, "R": r_pair}, "W")["value"]
                calls.append(("units_convert", {"op": "convert", "value": p_w, "from_unit": "W", "to_unit": "kW"}))
            else:
                calls.append(("formula_eval", {"expr": "V^2/R", "vars": {"V": v_pair, "R": r_pair}, "target_unit": tgt_p}))
        if calls:
            return calls

    # 2) Energia cinética: 0.5 * m * v^2
    if any(k in low for k in ("energia cinetica", "kinetic energy")):
        mm = re.search(r"(?<![A-Za-z0-9_.])(" + _NUM_PAT + r")\s*(kg|g)(?![A-Za-z0-9_])", text, re.IGNORECASE)
        velm = re.search(r"(?<![A-Za-z0-9_.])(" + _NUM_PAT + r")\s*(m/s)(?![A-Za-z0-9_])", text, re.IGNORECASE)
        if mm and velm:
            return [(
                "formula_eval",
                {
                    "expr": "0.5*m*v^2",
                    "vars": {
                        "m": [_parse_pt_number(mm.group(1)), _canon_unit_for_engine(mm.group(2))],
                        "v": [_parse_pt_number(velm.group(1)), "m/s"],
                    },
                    "target_unit": "J",
                },
            )]

    # 3) Frequência de ressonância LC: 1 / (2*pi*sqrt(L*C))
    if any(k in low for k in ("ressonancia", "resonance", "lc")):
        lm = re.search(r"(?<![A-Za-z0-9_.])(" + _NUM_PAT + r")\s*(mH|uH|H)(?![A-Za-z0-9_])", text)
        cm = re.search(r"(?<![A-Za-z0-9_.])(" + _NUM_PAT + r")\s*(mF|uF|nF|pF|F)(?![A-Za-z0-9_])", text)
        if lm and cm:
            return [(
                "formula_eval",
                {
                    "expr": "1/(2*pi*sqrt(L*C))",
                    "vars": {
                        "L": [_parse_pt_number(lm.group(1)), _canon_unit_for_engine(lm.group(2))],
                        "C": [_parse_pt_number(cm.group(1)), _canon_unit_for_engine(cm.group(2))],
                    },
                    "target_unit": "Hz",
                },
            )]

    return []


def _extract_uncertainty_payload(goal: str) -> Optional[Dict[str, Any]]:
    """Extrai operação GUM determinística de linguagem natural (ex.: 'Y=X² com média zero e desvio-padrão 1')."""
    low = normalize(goal)
    if not any(k in low for k in ("incerteza", "gum", "propagacao", "desvio-padrao", "desvio padrao")):
        return None

    norm_goal = _normalize_math_unicode(goal)
    expr_str: Optional[str] = None
    eq_m = re.search(r"\b[A-Za-z]\s*=\s*([A-Za-z0-9_*^()/ +-]{2,45}?)(?=$|\s+(?:com|para|em|onde|sendo|qdo|quando)\b|[.,;?\n])", norm_goal, re.IGNORECASE)
    if eq_m:
        expr_str = eq_m.group(1).strip()
    else:
        fn_m = re.search(r"(?:funcao|função|expressao|expressão)\s+([A-Za-z][A-Za-z0-9_*^()/ +-]{1,35}?)(?=\s+(?:com|para|em|onde)\b|[.,;?\n]|$)", norm_goal, re.IGNORECASE)
        if fn_m:
            expr_str = fn_m.group(1).strip()

    if not expr_str:
        return None

    tokens = [t for t in re.findall(r"\b[A-Za-z_][A-Za-z0-9_]*\b", expr_str) if t.lower() not in ("sin", "cos", "tan", "exp", "log", "ln", "sqrt", "pi")]
    uniq_vars = sorted(set(tokens))
    if not uniq_vars:
        return None

    vars_map: Dict[str, float] = {}
    unc_map: Dict[str, float] = {}

    for v in uniq_vars:
        vm = re.search(rf"\b{re.escape(v)}\s*=\s*(-?\d+(?:[.,]\d+)?)", norm_goal)
        um = re.search(
            rf"(?:\bu_?{re.escape(v)}\b|\bu\({re.escape(v)}\)|incerteza(?:\s+padr[aã]o)?\s+(?:de\s+)?{re.escape(v)})\s*[=:]?\s*(\d+(?:[.,]\d+)?)",
            norm_goal,
            re.IGNORECASE,
        )
        if not um and vm:
            after_v = norm_goal[vm.end() : vm.end() + 75]
            pm = re.search(r"(?:incerteza(?:\s+padr[aã]o)?(?:\s+u_[A-Za-z0-9]+)?\s*[=:]?\s*|±\s*)(\d+(?:[.,]\d+)?)", after_v, re.IGNORECASE)
            if pm:
                um = pm
        if vm and um:
            vars_map[v] = _parse_pt_number(vm.group(1))
            unc_map[v] = _parse_pt_number(um.group(1))

    if len(uniq_vars) == 1 and uniq_vars[0] not in vars_map:
        v0 = uniq_vars[0]
        num_or_word = r"(-?\d+(?:[.,]\d+)?|zero|nulo|nula|um|uma|dois|duas|tres|quatro|cinco|dez)"
        mm = re.search(rf"(?:m[eé]dia|valor\s+m[eé]dio|valor\s+nominal|ponto|{re.escape(v0)}\s*=)\s*(?:de\s+)?{num_or_word}\b", norm_goal, re.IGNORECASE)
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
    if not any(k in low for k in ("iso 20816", "iso20816", "vibracao", "classificar a vibracao", "zona iso", "zona da iso")):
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
    # Não atribui suporte quando o usuário explicitamente diz que NÃO sabe se é rígida ou flexível
    unsure_sup = bool(re.search(r"(?:nao\s+anotei|nao\s+sei|desconhec)\s+[^.?!]*(?:rigid|flexiv)", low))
    if not unsure_sup:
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
        elif t_name == "math" and op == "formula_eval":
            lines.append(
                f"- FÓRMULA FÍSICA VERIFICADA ({res.get('expression')}): "
                f"value = {res.get('value')} {res.get('unit')} [{res.get('si_dimension')}]."
            )
        elif t_name == "math" and op == "structural_beam":
            lines.append(
                f"- VIGA ESTRUTURAL VERIFICADA: flecha_max = {res.get('max_deflection_mm')} mm | "
                f"M_max = {res.get('max_moment_n_m')} N*m."
            )
        elif t_name == "math" and op == "transfer_laplace":
            lines.append(
                f"- CONTROLE BIBO VERIFICADO: bibo_stable = {res.get('bibo_stable')} | polos = {res.get('poles')}."
            )
        elif t_name == "math" and "value" in res:
            lines.append(f"- CÁLCULO EXATO VERIFICADO ({op}): value = {res['value']}. Use EXATAMENTE {res['value']}.")
    return "\n".join(lines)


def plan_and_precompute(goal: str, ledger: Optional[ProvenanceLedger] = None) -> ExecutionPlan:
    """Decompõe o pedido em subtarefas após normalização léxica e pré-executa ferramentas inequívocas."""
    nq = normalize_query_lexically(goal)
    norm_goal = nq.normalized
    low_goal = normalize(norm_goal)

    core = get_intelligence_core()
    pred = core.predict(norm_goal)
    clauses = decompose_clauses(norm_goal)
    plan = ExecutionPlan(intelligence=pred)

    # Pergunta puramente conceitual sem números, sem comparação dimensional e sem pedido de implementação/pesquisa
    has_digit = bool(re.search(r"\d", norm_goal))
    if (
        not has_digit
        and _CONCEPTUAL_ONLY_RE.search(low_goal)
        and not _DIM_CUE_RE.search(norm_goal)
        and not _CODE_IMPL_VERB_RE.search(low_goal)
        and not any(k in low_goal for k in ("biblioteca", "fontes locais", "pesquise", "literatura"))
    ):
        plan.subtasks.append(Subtask(index=1, text=norm_goal, kind="prose"))
        return plan

    explicit_missing = has_explicit_missing_data_cue(norm_goal)
    seen_calls: set[str] = set()

    def _run_and_record(tool_name: str, payload: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        sig = f"{tool_name}:{sorted((k, str(v)) for k, v in payload.items())}"
        if sig in seen_calls:
            return None
        seen_calls.add(sig)
        try:
            if tool_name == "units":
                res = dispatch_unit_operation(payload)
            elif tool_name == "formula_eval":
                from .router import execute_formula_eval
                res = execute_formula_eval(payload["expr"], payload["vars"], payload.get("target_unit"))
                tool_name = "math"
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

        # 1. Checagem dimensional na cláusula
        dim_p = _extract_dim_check_in_clause(cl)
        if dim_p is not None and _run_and_record("units", dim_p) is not None:
            matched_kind = "units_check"
            t_name, t_payload = "units", dim_p

        # 2. Conversões de unidades (direta, inversa ou multi-destino)
        if matched_kind == "prose":
            convs = _extract_unit_conversions_in_clause(cl)
            for cv in convs:
                if _run_and_record("units", cv) is not None:
                    matched_kind = "units_convert"
                    t_name, t_payload = "units", cv

        # 3. Integral definida em linguagem natural (PT/EN)
        if matched_kind == "prose":
            int_p = _extract_integral_in_clause(cl)
            if int_p is not None and _run_and_record("math", int_p) is not None:
                matched_kind = "math_calc"
                t_name, t_payload = "math", int_p

        # 4. Derivada em linguagem natural (PT/EN)
        if matched_kind == "prose":
            der_p = _extract_derivative_in_clause(cl)
            if der_p is not None and _run_and_record("math", der_p) is not None:
                matched_kind = "math_calc"
                t_name, t_payload = "math", der_p

        # 5. Determinante de matriz
        if matched_kind == "prose":
            mat_p = _extract_matrix_det_in_clause(cl)
            if mat_p is not None and _run_and_record("math", mat_p) is not None:
                matched_kind = "math_calc"
                t_name, t_payload = "math", mat_p

        # 6. Expressão aritmética explícita (PT/EN)
        if matched_kind == "prose":
            ar_p = _extract_arithmetic_in_clause(cl)
            if ar_p is not None and _run_and_record("math", ar_p) is not None:
                matched_kind = "math_calc"
                t_name, t_payload = "math", ar_p

        # 7. Subtarefa de código Python (exige verbo de implementação ou sintaxe de definição)
        if _CODE_IMPL_VERB_RE.search(low_cl) and any(k in low_cl for k in ("python", "funcao", "function", "def ", "valueerror", "typeerror", "rms", "fatorial", "soma_quadrados")):
            plan.has_code_subtask = True
            if matched_kind == "prose":
                matched_kind = "code_task"

        # 8. Subtarefa de pesquisa acadêmica / biblioteca
        if any(k in low_cl for k in ("biblioteca", "academica", "pagina", "fontes locais", "pesquise", "literatura")):
            plan.has_research_subtask = True
            if matched_kind == "prose":
                matched_kind = "research"

        # 9. Subtarefa de segurança/vibração
        if matched_kind == "prose" and any(k in low_cl for k in ("vibracao", "iso 20816", "iso20816", "classificar", "zona iso", "zona da iso")):
            matched_kind = "safety_check"

        plan.subtasks.append(Subtask(index=idx, text=cl, kind=matched_kind, tool_name=t_name, tool_payload=t_payload))

    # Extratores globais (quando parâmetros se espalham entre frases)
    if not explicit_missing:
        # Período em ms/s pedido junto de RPM (ex.: "3000 rpm: qual a frequência em Hz e qual o período em ms?")
        if "periodo" in low_goal:
            rpm_per = re.search(r"(" + _NUM_PAT + r")\s*rpm\b", norm_goal, re.IGNORECASE)
            if rpm_per:
                rpm_v = _parse_pt_number(rpm_per.group(1))
                _run_and_record("units", {"op": "convert", "value": rpm_v, "from_unit": "rpm", "to_unit": "Hz"})
                hz_val = rpm_v / 60.0
                if hz_val > 0:
                    expr_t = f"1000/({hz_val})" if re.search(r"\bms\b", low_goal) else f"1/({hz_val})"
                    _run_and_record("math", {"op": "eval", "expr": expr_t})

        # Fórmulas físicas (Ohm/Potência, Energia cinética, Ressonância LC)
        for kind_f, payload_f in _extract_physics_formulas(norm_goal):
            if kind_f == "units_convert":
                _run_and_record("units", payload_f)
            else:
                _run_and_record("formula_eval", payload_f)

        # Viga estrutural (só se todos os parâmetros E, I, L, P estiverem presentes!)
        beam_p = _extract_beam_payload(norm_goal)
        if beam_p is not None:
            _run_and_record("math", beam_p)

        # Controle BIBO
        ctrl_p = _extract_control_payload(norm_goal)
        if ctrl_p is not None:
            _run_and_record("math", ctrl_p)

        # Propagação de incerteza GUM
        unc_p = _extract_uncertainty_payload(norm_goal)
        if unc_p is not None:
            if _run_and_record("math", unc_p) is not None:
                for st in plan.subtasks:
                    if st.kind == "prose" and any(k in normalize(st.text) for k in ("incerteza", "gum", "desvio")):
                        st.kind = "math_uncertainty"
                        st.tool_name = "math"
                        st.tool_payload = unc_p

    # ISO 20816-3 roda mesmo com dados faltantes porque seu retorno estruturado (`classified: False, missing_fields: [...]`) é o contrato de segurança!
    mot_p = _extract_motor_safety_payload(norm_goal)
    if mot_p is not None and not plan.has_code_subtask:
        _run_and_record("math", mot_p)

    # Recomendação adaptativa de estratégia
    if plan.has_code_subtask:
        plan.recommended_strategy = "coder_verified"
    elif pred.is_compound or any(t in pred.predicted_tools for t in ("units_convert", "units_check", "math_uncertainty", "math_engineering", "math_motor_safety")):
        all_tools_satisfied = bool(plan.precomputed_records) and not any(
            t in pred.predicted_tools and t not in ("units_convert", "units_check", "math_eval_calc", "math_uncertainty", "math_motor_safety")
            for t in pred.predicted_tools
        )
        plan.recommended_strategy = "single_fast" if all_tools_satisfied else "tool_agent"

    plan.prompt_evidence_block = _render_plan_evidence(plan)
    return plan

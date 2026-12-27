"""Rastreamento de Proveniência Metrológica (grandeza física + unidade SI + origem) e Reconciliação Texto-Matemática."""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

from .domain_router import normalize
from .units import DimensionalError, convert_value, format_dim, parse_unit

# Mapeamento canônico de campos conhecidos -> (unidade_SI, grandeza_física, primário_na_resposta)
KNOWN_QUANTITY_SPECS: Dict[str, Tuple[str, str, bool]] = {
    "voltage_v": ("V", "tensão elétrica eficaz", False),
    "r_ohm": ("ohm", "resistência elétrica", False),
    "l_henry": ("H", "indutância", False),
    "c_farad": ("F", "capacitância", False),
    "freq_hz": ("Hz", "frequência elétrica", False),
    "line_freq_hz": ("Hz", "frequência da rede", False),
    "resonant_freq_hz": ("Hz", "frequência de ressonância", False),
    "current_a": ("A", "corrente elétrica", True),
    "active_w": ("W", "potência ativa", True),
    "reactive_var": ("var", "potência reativa", False),
    "apparent_va": ("VA", "potência aparente", False),
    "power_factor": ("1", "fator de potência", False),
    "qc_needed_var": ("var", "potência reativa capacitiva", False),
    "c_per_phase_uf": ("uF", "capacitância por fase", False),
    "magnitude_ohm": ("ohm", "módulo da impedância", False),
    "phase_deg": ("deg", "ângulo de fase", False),
    "rpm": ("rpm", "rotação mecânica", False),
    "shaft_freq_hz": ("Hz", "frequência de rotação do eixo", True),
    "rms_mm_s": ("mm/s", "velocidade de vibração RMS", False),
    "motor_power_kw": ("kW", "potência nominal do motor", False),
    "power_kw": ("kW", "potência nominal", False),
    "FTF_cage": ("Hz", "frequência da gaiola (FTF)", False),
    "BPFO_outer_race": ("Hz", "frequência de pista externa (BPFO)", False),
    "BPFI_inner_race": ("Hz", "frequência de pista interna (BPFI)", False),
    "BSF_ball_spin": ("Hz", "frequência de giro de esfera (BSF)", False),
    "length_m": ("m", "comprimento da viga", False),
    "young_pa": ("Pa", "módulo de Young", False),
    "yield_pa": ("Pa", "tensão de escoamento", False),
    "max_shear_n": ("N", "esforço cortante máximo", False),
    "max_moment_n_m": ("N*m", "momento fletor máximo", False),
    "max_deflection_m": ("m", "flecha máxima", False),
    "max_deflection_mm": ("mm", "flecha máxima", True),
    "max_bending_stress_pa": ("Pa", "tensão normal máxima de flexão", False),
    "max_bending_stress_mpa": ("MPa", "tensão normal máxima de flexão", False),
    "yield_safety_factor": ("1", "fator de segurança ao escoamento", False),
    "gain_crossover_rad_s": ("rad/s", "frequência de cruzamento de ganho", False),
    "phase_crossover_rad_s": ("rad/s", "frequência de cruzamento de fase", False),
    "phase_margin_deg": ("deg", "margem de fase", True),
    "gain_margin_db": ("dB", "margem de ganho", False),
    "settling_time_2pct_s": ("s", "tempo de acomodação (2%)", False),
    "overshoot_pct": ("%", "sobressinal percentual", False),
    "steady_state": ("1", "valor em regime permanente", False),
    "dc_gain": ("1", "ganho estático CC", False),
    "cutoff_3db_rad_s": ("rad/s", "frequência de corte (-3 dB)", False),
    "nominal_value": ("1", "valor nominal calculado", True),
    "combined_std_uncertainty": ("1", "incerteza padrão combinada (u_c)", True),
    "expanded_uncertainty": ("1", "incerteza expandida (U)", False),
    "determinant": ("1", "determinante matricial", True),
    "mean": ("1", "média amostral", True),
    "y_end": ("1", "estado final EDO y(t_end)", True),
    "value": ("1", "resultado matemático", True),
}

# Dimensão -> nome da grandeza física inferida para números extraídos de texto livre
_DIM_TO_QUANTITY: Dict[str, str] = {
    "kg*m^2/(s^3*A)": "tensão elétrica",
    "kg*m^2/(s^3*A^2)": "resistência/impedância elétrica",
    "A": "corrente elétrica",
    "kg*m^2/(s^3)": "potência",
    "1/(s)": "frequência / rotação",
    "s": "tempo / período",
    "m": "comprimento / deflexão",
    "m/(s)": "velocidade",
    "m/(s^2)": "aceleração",
    "kg": "massa",
    "K": "temperatura termodinâmica",
    "kg*m/(s^2)": "força",
    "kg*m^2/(s^2)": "energia / torque / momento",
    "kg/(m*s^2)": "pressão / tensão mecânica",
    "kg*m^2/(s^2*A^2)": "indutância",
    "s^4*A^2/(kg*m^2)": "capacitância",
    "s*A": "carga elétrica",
    "adimensional": "grandeza adimensional",
}

_UNIT_ALIASES_TEXT: Dict[str, str] = {
    "hz": "Hz",
    "khz": "kHz",
    "mhz": "MHz",
    "rpm": "rpm",
    "v": "V",
    "kv": "kV",
    "mv": "mV",
    "a": "A",
    "ma": "mA",
    "ka": "kA",
    "w": "W",
    "kw": "kW",
    "mw": "MW",
    "va": "VA",
    "kva": "kVA",
    "var": "var",
    "kvar": "kvar",
    "ohm": "ohm",
    "ohms": "ohm",
    "ω": "ohm",
    "Ω": "ohm",
    "kohm": "kohm",
    "f": "F",
    "uf": "uF",
    "μf": "uF",
    "µf": "uF",
    "nf": "nF",
    "pf": "pF",
    "mf": "mF",
    "h": "H",
    "mh": "mH",
    "uh": "uH",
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
    "pa": "Pa",
    "kpa": "kPa",
    "mpa": "MPa",
    "gpa": "GPa",
    "bar": "bar",
    "psi": "psi",
    "j": "J",
    "kj": "kJ",
    "k": "K",
    "°c": "degC",
    "degc": "degC",
    "mm/s": "mm/s",
    "m/s": "m/s",
    "n*m": "N*m",
    "rad": "rad",
    "deg": "deg",
    "graus": "deg",
    "hp": "hp",
    "cv": "cv",
    "%": "%",
}

# Captura número seguido opcionalmente de unidade explícita (ex.: "29,5 Hz", "7.5 kW", "3,2 mm/s")
_QTY_TEXT_RE = re.compile(
    r"(?<![A-Za-z0-9_])(-?\d+(?:[.,]\d+)?(?:[eE][+-]?\d+)?)"
    r"(?:\s*(mm/s|m/s|N\*m|kvar|kVA|degC|°C|kohm|ohms|ohm|graus|MHz|kHz|Hz|rpm|RPM|MPa|GPa|kPa|Pa|bar|psi|"
    r"kW|MW|mV|kV|mA|kA|uF|μF|µF|nF|pF|mF|mH|uH|kN|kJ|mm|cm|km|ms|min|kg|rad|deg|hp|cv|VA|var|"
    r"[VAWFHsJmNKgΩ%]))?(?![A-Za-z0-9_/])"
)
_CODE_FENCE_STRIP_RE = re.compile(r"```.*?```", re.DOTALL)


def _safe_si_dim(unit: str) -> str:
    if unit in ("dB", "rad/s"):
        return "1/(s)" if unit == "rad/s" else "adimensional (log)"
    try:
        return format_dim(parse_unit(unit).dim)
    except (DimensionalError, ValueError):
        return "não_mapeada"


def _canon_text_unit(raw_u: str) -> Optional[str]:
    if not raw_u:
        return None
    if raw_u in ("Ω", "°C", "%", "N*m", "mm/s", "m/s"):
        return "ohm" if raw_u == "Ω" else ("degC" if raw_u == "°C" else raw_u)
    # Diferencia 'mH'/'mF'/'mV'/'mA'/'MW'/'MPa'/'MHz' sensíveis a caixa antes de lower()
    if raw_u in ("MW", "MPa", "MHz", "mW", "mV", "mA", "mF", "mH", "F", "H", "V", "A", "W", "N", "J", "K", "Pa", "Hz"):
        return raw_u
    return _UNIT_ALIASES_TEXT.get(raw_u.lower())


@dataclass
class TrackedQuantity:
    name: str
    physical_quantity: str
    value: float
    unit: str
    si_dimension: str
    origin: str  # user_input | deterministic_tool | rag_reference | unverified_llm
    source_ref: str
    primary: bool = False
    decimals: int = -1  # casas decimais escritas no texto (-1 = ponto flutuante de máquina/científico)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "physical_quantity": self.physical_quantity,
            "value": round(self.value, 10),
            "unit": self.unit,
            "si_dimension": self.si_dimension,
            "origin": self.origin,
            "source_ref": self.source_ref,
            "primary": self.primary,
        }


@dataclass
class Contradiction:
    code: str
    message: str
    expected: Any
    observed: Any
    severity: str = "error"

    def to_dict(self) -> Dict[str, Any]:
        return {
            "code": self.code,
            "message": self.message,
            "expected": self.expected,
            "observed": self.observed,
            "severity": self.severity,
        }


@dataclass
class ReconciliationReport:
    passed: bool
    has_contradiction: bool
    contradictions: List[Contradiction] = field(default_factory=list)
    attributed_prose_quantities: List[Dict[str, Any]] = field(default_factory=list)
    unverified_claims_count: int = 0
    rag_leak_count: int = 0
    summary: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return {
            "passed": self.passed,
            "has_contradiction": self.has_contradiction,
            "contradictions": [c.to_dict() for c in self.contradictions],
            "attributed_prose_quantities": self.attributed_prose_quantities,
            "unverified_claims_count": self.unverified_claims_count,
            "rag_leak_count": self.rag_leak_count,
            "summary": self.summary,
        }


def strip_host_evidence_header(text: str) -> str:
    """Remove o bloco determinístico injetado pelo host para auditar apenas a prosa gerada pelo modelo."""
    s = text.strip()
    marker = "[Evidência determinística verificada]"
    if s.startswith(marker):
        parts = s.split("\n\n", 1)
        return parts[1].strip() if len(parts) == 2 else ""
    return s


def _count_text_decimals(raw_num: str) -> int:
    s = raw_num.strip()
    if "e" in s.lower():
        return -1
    norm_s = s.replace(",", ".")
    if "." not in norm_s:
        return 0
    return len(norm_s.split(".", 1)[1])


def is_value_compatible_with_reference(obs_val: float, ref_val_in_obs_unit: float, obs_decimals: int = -1) -> bool:
    """Compara número escrito no texto contra valor de referência (já na mesma unidade):
    - Inteiros exatos (ex.: 17 * 3 = 51): tolerância zero para inteiros distintos (52 JAMAIS aprova para 51!).
    - Reais não inteiros (ex.: 29.5, 1.41421356): aceita arredondamento legítimo na casa decimal exibida (half-ULP)
      ou tolerância metrológica estrita de 0.5% quando escrito com >= 2 casas decimais.
    """
    diff = abs(obs_val - ref_val_in_obs_unit)
    # 1. Referência inteira exata na unidade observada -> nunca aceita outro inteiro nem desvio > 1e-6!
    if abs(ref_val_in_obs_unit - round(ref_val_in_obs_unit)) < 1e-9:
        return diff <= 1e-6

    # 2. Referência não inteira, mas o texto escreveu um inteiro sem casas decimais (obs_decimals == 0)
    if obs_decimals == 0:
        # Só aceita arredondamento para inteiro se a magnitude for grande (>= 100) e for o inteiro mais próximo
        if abs(ref_val_in_obs_unit) >= 100.0 and diff <= 0.500001:
            return True
        return False

    # 3. Referência não inteira escrita com casas decimais ou notação científica
    if obs_decimals >= 1:
        half_ulp = 0.55 * (10.0 ** (-obs_decimals))
        rel_tol = (0.005 * abs(ref_val_in_obs_unit)) if obs_decimals >= 2 else 0.0
        return diff <= max(half_ulp, rel_tol, 1e-6)

    # Fallback para comparação programática sem string textual (obs_decimals == -1)
    return diff <= max(1e-6, 0.005 * abs(ref_val_in_obs_unit))


def extract_quantities_from_text(text: str, origin: str, source_ref: str) -> List[TrackedQuantity]:
    clean = _CODE_FENCE_STRIP_RE.sub(" ", text)
    items: List[TrackedQuantity] = []
    for idx, m in enumerate(_QTY_TEXT_RE.finditer(clean)):
        raw_num, raw_u = m.group(1), m.group(2) or ""
        try:
            val = float(raw_num.replace(",", "."))
        except ValueError:
            continue
        if not math.isfinite(val):
            continue
        decs = _count_text_decimals(raw_num)
        unit = _canon_text_unit(raw_u) or "1"
        dim = _safe_si_dim(unit)
        q_label = _DIM_TO_QUANTITY.get(dim, "escalar numérico" if unit == "1" else f"grandeza [{dim}]")
        items.append(
            TrackedQuantity(
                name=f"txt_{idx}",
                physical_quantity=q_label,
                value=val,
                unit=unit,
                si_dimension=dim,
                origin=origin,
                source_ref=source_ref,
                primary=False,
                decimals=decs,
            )
        )
    return items


class ProvenanceLedger:
    """Livro-razão metrológico de uma sessão: rastreia origem, unidade SI e grandeza de cada número e veredicto."""

    def __init__(self) -> None:
        self.entries: List[TrackedQuantity] = []
        self.verdicts: Dict[str, Tuple[Any, str]] = {}
        self.retrieved_sources: List[Dict[str, Any]] = []
        self.has_rag_context: bool = False

    def add_quantity(
        self,
        name: str,
        value: float,
        unit: str,
        physical_quantity: str,
        origin: str,
        source_ref: str,
        *,
        primary: bool = False,
    ) -> None:
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(float(value)):
            return
        dim = _safe_si_dim(unit)
        self.entries.append(
            TrackedQuantity(
                name=name,
                physical_quantity=physical_quantity,
                value=float(value),
                unit=unit,
                si_dimension=dim,
                origin=origin,
                source_ref=source_ref,
                primary=primary,
            )
        )

    def record_user_goal(self, goal: str) -> None:
        for q in extract_quantities_from_text(goal, origin="user_input", source_ref="prompt:user"):
            self.entries.append(q)

    def record_rag_skills(self, skills: List[Dict[str, Any]]) -> None:
        if skills:
            self.has_rag_context = True
        for sk in skills:
            title = str(sk.get("title") or "skill")
            ref = f"rag:{title}"
            excerpt = str(sk.get("excerpt") or "")
            pages = {
                int(m.group(1))
                for m in re.finditer(r"(?:\[PDF\s*p\.|·\s*p\.)\s*(\d{1,5})\b", f"{title} {excerpt}", re.IGNORECASE)
            }
            self.retrieved_sources.append({
                "title": title,
                "source_id": str(sk.get("source_id") or ""),
                "source_type": str(sk.get("source_type") or ""),
                "pages": sorted(pages),
            })
            for q in extract_quantities_from_text(excerpt, origin="rag_reference", source_ref=ref):
                self.entries.append(q)

    def record_math_payload(self, payload: Optional[Dict[str, Any]], source_ref: str = "input:math_payload") -> None:
        if not isinstance(payload, dict):
            return
        self._ingest_dict(payload, origin="user_input", source_ref=source_ref, mark_primary=False)

    def record_tool_result(self, tool_name: str, result: Any, args: Optional[Dict[str, Any]] = None) -> None:
        ref = f"tool:{tool_name}"
        if isinstance(args, dict):
            inner_p = args.get("payload") if isinstance(args.get("payload"), dict) else args
            self._ingest_dict(inner_p, origin="user_input", source_ref=f"{ref}:args", mark_primary=False)
        if not isinstance(result, dict):
            return
        op = str(result.get("operation") or tool_name)
        ref_op = f"tool:{tool_name}.{op}"

        # Caso especial: conversão de unidades ou avaliação de fórmula física com unidade dinâmica
        if op == "formula_eval" and "value" in result:
            u_fe = str(result.get("unit") or "1")
            d_fe = _safe_si_dim(u_fe)
            self.add_quantity(
                "formula_value",
                float(result["value"]),
                u_fe,
                _DIM_TO_QUANTITY.get(d_fe, "resultado da fórmula física"),
                "deterministic_tool",
                ref_op,
                primary=True,
            )
            return

        if op == "unit_convert" and "value" in result and "to_unit" in result:
            if "input" in result and "from_unit" in result:
                u_in = str(result["from_unit"])
                d_in = _safe_si_dim(u_in)
                self.add_quantity(
                    "unit_input",
                    float(result["input"]),
                    u_in,
                    _DIM_TO_QUANTITY.get(d_in, "entrada dimensional"),
                    "user_input",
                    ref_op,
                )
            u_out = str(result["to_unit"])
            d_out = _safe_si_dim(u_out)
            self.add_quantity(
                "unit_converted_value",
                float(result["value"]),
                u_out,
                _DIM_TO_QUANTITY.get(d_out, "resultado convertido"),
                "deterministic_tool",
                ref_op,
                primary=True,
            )
            return

        # Veredictos booleanos e categóricos
        if "compatible" in result and isinstance(result["compatible"], bool):
            self.verdicts["dimensional_compatible"] = (result["compatible"], ref_op)
        if "bibo_stable" in result and isinstance(result["bibo_stable"], bool):
            self.verdicts["bibo_stable"] = (result["bibo_stable"], ref_op)
        if "closed_loop_bibo_stable" in result and isinstance(result["closed_loop_bibo_stable"], bool):
            self.verdicts["bibo_stable"] = (result["closed_loop_bibo_stable"], ref_op)
        if isinstance(result.get("iso_20816_3"), dict):
            iso = result["iso_20816_3"]
            if isinstance(iso.get("classified"), bool):
                self.verdicts["iso_classified"] = (iso["classified"], ref_op)
            if isinstance(iso.get("zone"), str) and iso["zone"]:
                self.verdicts["iso_zone"] = (iso["zone"][0].upper(), ref_op)
        if isinstance(result.get("precision_ok"), bool):
            self.verdicts["precision_ok"] = (result["precision_ok"], ref_op)

        self._ingest_dict(result, origin="deterministic_tool", source_ref=ref_op, mark_primary=True)

    def _ingest_dict(self, data: Dict[str, Any], origin: str, source_ref: str, *, mark_primary: bool) -> None:
        for k, v in data.items():
            if k in ("points_sample", "applicability_limits", "uncertainty_notes", "poles", "zeros", "open_loop_poles", "closed_loop_poles"):
                continue
            if isinstance(v, dict):
                self._ingest_dict(v, origin=origin, source_ref=source_ref, mark_primary=mark_primary)
            elif isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(float(v)):
                if k in KNOWN_QUANTITY_SPECS:
                    u, q_name, is_prim = KNOWN_QUANTITY_SPECS[k]
                    self.add_quantity(k, float(v), u, q_name, origin, source_ref, primary=(mark_primary and is_prim))

    def _matches_quantity(
        self,
        obs_val: float,
        obs_unit: str,
        ref: TrackedQuantity,
        obs_decimals: int = -1,
    ) -> Tuple[bool, Optional[str]]:
        """Compara valor observado na prosa com quantidade rastreada respeitando exatidão inteira e conversão SI."""
        # Se a prosa não declarou unidade ("1"), compara valor numérico direto na unidade de ref
        if obs_unit == "1" or ref.unit in ("1", "dB", "rad/s"):
            if is_value_compatible_with_reference(obs_val, ref.value, obs_decimals):
                return True, None
            # Detecta inversão de sinal explícita
            if abs(ref.value) > 1e-6 and is_value_compatible_with_reference(-obs_val, ref.value, obs_decimals):
                return False, "sign_inversion"
            return False, None

        # Ambos possuem unidades SI -> converte ref para obs_unit para respeitar casas decimais na unidade exibida!
        try:
            conv_ref = convert_value(ref.value, ref.unit, obs_unit)
            ref_in_obs = float(conv_ref["value"])
            if is_value_compatible_with_reference(obs_val, ref_in_obs, obs_decimals):
                return True, None
            # Mesmo número escrito com prefixo errado (ex.: 4500 W escrito como 4500 kW!)
            if is_value_compatible_with_reference(obs_val, ref.value, obs_decimals) and abs(obs_val - ref_in_obs) > max(1e-3, 0.05 * abs(ref_in_obs)):
                return False, f"unit_scale_contradiction ({obs_val:g} {obs_unit} != {ref.value:g} {ref.unit})"
            if abs(ref_in_obs) > 1e-6 and is_value_compatible_with_reference(-obs_val, ref_in_obs, obs_decimals):
                return False, "sign_inversion"
            return False, None
        except DimensionalError:
            # Mesmo número com unidade de outra dimensão física (ex.: 29.5 Hz escrito como 29.5 N!)
            if is_value_compatible_with_reference(obs_val, ref.value, obs_decimals) and abs(ref.value) > 0:
                return False, f"unit_dimension_contradiction ({obs_val:g} {obs_unit} vs esperado {ref.value:g} {ref.unit})"
            return False, None

    def audit_final_text(self, full_text: str) -> ReconciliationReport:
        """Confronta a prosa final do modelo contra TODOS os resultados matemáticos, unidades e veredictos."""
        prose = strip_host_evidence_header(full_text)
        prose_clean = _CODE_FENCE_STRIP_RE.sub(" ", prose).strip()
        contradictions: List[Contradiction] = []

        tool_entries = [e for e in self.entries if e.origin == "deterministic_tool"]
        primary_tools = [e for e in tool_entries if e.primary]
        user_entries = [e for e in self.entries if e.origin == "user_input"]
        rag_entries = [e for e in self.entries if e.origin == "rag_reference"]

        prose_quants = extract_quantities_from_text(prose_clean, origin="unverified_llm", source_ref="prose:assistant")

        # 1. Atribuição de proveniência de cada número na prosa + detecção de erro de unidade/sinal/vazamento RAG
        attributed: List[Dict[str, Any]] = []
        unverified_count = 0
        rag_leak_count = 0

        for pq in prose_quants:
            matched_origin: Optional[TrackedQuantity] = None
            unit_anomaly: Optional[str] = None

            for ref in (*primary_tools, *[e for e in tool_entries if not e.primary], *user_entries):
                ok, err_kind = self._matches_quantity(pq.value, pq.unit, ref, pq.decimals)
                if ok:
                    matched_origin = ref
                    break
                if err_kind and ref in primary_tools and unit_anomaly is None:
                    unit_anomaly = f"{ref.name}: {err_kind}"

            if matched_origin is not None:
                entry_dict = {
                    "value": pq.value,
                    "unit": pq.unit if pq.unit != "1" else matched_origin.unit,
                    "physical_quantity": matched_origin.physical_quantity,
                    "si_dimension": matched_origin.si_dimension,
                    "origin": matched_origin.origin,
                    "source_ref": matched_origin.source_ref,
                }
                attributed.append(entry_dict)
                continue

            if unit_anomaly is not None:
                contradictions.append(
                    Contradiction(
                        code="unit_or_sign_contradiction",
                        message=f"Contradição de unidade ou sinal na prosa: {unit_anomaly}",
                        expected=unit_anomaly,
                        observed=f"{pq.value:g} {pq.unit}",
                    )
                )

            # Verifica se o número veio exclusivamente de um trecho RAG (contaminação de exemplo!)
            rag_hit = next(
                (r for r in rag_entries if abs(pq.value) not in (0.0, 1.0, 2.0, 3.0, 100.0) and self._matches_quantity(pq.value, pq.unit, r, pq.decimals)[0]),
                None,
            )
            if rag_hit is not None and pq.unit != "1":
                rag_leak_count += 1
                attributed.append({
                    **pq.to_dict(),
                    "origin": "rag_reference_leak",
                    "source_ref": rag_hit.source_ref,
                })
            else:
                # Ignora ordinais triviais sem unidade (1, 2, 3) na contagem de afirmações não verificadas
                if pq.unit != "1" or abs(pq.value) not in (0.0, 1.0, 2.0, 3.0):
                    unverified_count += 1
                attributed.append(pq.to_dict())

        # 2. Confronto obrigatório de todos os resultados primários determinísticos contra a prosa
        if primary_tools and len(prose_clean) >= 8:
            for ref in primary_tools:
                matched_any = any(self._matches_quantity(pq.value, pq.unit, ref, pq.decimals)[0] for pq in prose_quants)
                if not matched_any:
                    observed_vals = [f"{pq.value:g}" + (f" {pq.unit}" if pq.unit != "1" else "") for pq in prose_quants[:5]]
                    contradictions.append(
                        Contradiction(
                            code="numeric_contradiction",
                            message=(
                                f"O texto final não preserva (ou contradiz) o resultado determinístico "
                                f"'{ref.physical_quantity}' ({ref.name} = {ref.value:g} {ref.unit})."
                            ),
                            expected=f"{ref.value:g} {ref.unit}",
                            observed=observed_vals or "ausente",
                        )
                    )

        # 3. Confronto de veredictos lógicos/físicos (estabilidade, compatibilidade dimensional, segurança ISO)
        low = normalize(prose_clean)
        if low:
            if "bibo_stable" in self.verdicts:
                stable_val, s_ref = self.verdicts["bibo_stable"]
                claims_unstable = bool(re.search(r"\b(instavel|instaveis|nao e estavel|nao estavel)\b", low))
                claims_stable = bool(re.search(r"\b(estavel|estaveis)\b", low)) and not claims_unstable
                if stable_val is False and claims_stable:
                    contradictions.append(
                        Contradiction(
                            code="stability_contradiction",
                            message=f"Texto afirma estabilidade, mas {s_ref} determinou bibo_stable=False (instável).",
                            expected="instável (bibo_stable=False)",
                            observed="afirmação de estabilidade",
                        )
                    )
                elif stable_val is True and claims_unstable:
                    contradictions.append(
                        Contradiction(
                            code="stability_contradiction",
                            message=f"Texto afirma instabilidade, mas {s_ref} determinou bibo_stable=True (estável).",
                            expected="estável (bibo_stable=True)",
                            observed="afirmação de instabilidade",
                        )
                    )

            if "dimensional_compatible" in self.verdicts:
                comp_val, c_ref = self.verdicts["dimensional_compatible"]
                claims_incomp = bool(re.search(
                    r"\b(incompativel|incompativeis|dimensoes diferentes|dimensao diferente|"
                    r"nao tem a mesma dimensao|nao sao compativeis|nao e compativel)\b",
                    low,
                ))
                claims_comp = bool(re.search(
                    r"\b(compativel|compativeis|mesma dimensao|dimensionalmente homogenea|equivalentes)\b",
                    low,
                )) and not claims_incomp
                if comp_val is True and claims_incomp:
                    contradictions.append(
                        Contradiction(
                            code="dimensional_verdict_contradiction",
                            message=f"Texto afirma incompatibilidade dimensional, mas {c_ref} provou compatible=True.",
                            expected="compatible=True",
                            observed="afirmação de incompatibilidade",
                        )
                    )
                elif comp_val is False and claims_comp:
                    contradictions.append(
                        Contradiction(
                            code="dimensional_verdict_contradiction",
                            message=f"Texto afirma compatibilidade dimensional, mas {c_ref} provou compatible=False.",
                            expected="compatible=False",
                            observed="afirmação de compatibilidade",
                        )
                    )

            if "iso_classified" in self.verdicts:
                classified_val, i_ref = self.verdicts["iso_classified"]
                if classified_val is False:
                    # Permite mencionar "não classificado", mas bloqueia atribuir Zona A/B/C/D ou autorizar operação
                    zone_claim = re.search(r"\bzona\s+([abcd])\b", low)
                    negated_zone = bool(re.search(r"\b(sem|nenhuma|nao\s+\w+\s+)zona\b", low))
                    op_ok_claim = bool(re.search(r"\b(operacao normal|pode operar normalmente|opere normalmente|excelente estado)\b", low))
                    if (zone_claim and not negated_zone) or op_ok_claim:
                        contradictions.append(
                            Contradiction(
                                code="unclassified_safety_contradiction",
                                message=f"Texto emite zona ou recomendação operacional apesar de {i_ref} bloquear classificação (classified=False).",
                                expected="abstenção (classified=False)",
                                observed=zone_claim.group(0) if zone_claim else "recomendação operacional indevida",
                            )
                        )
            if "iso_zone" in self.verdicts:
                true_zone, z_ref = self.verdicts["iso_zone"]
                zones_mentioned = {m.group(1).upper() for m in re.finditer(r"\bzona\s+([abcd])\b", low)}
                if zones_mentioned and true_zone not in zones_mentioned:
                    contradictions.append(
                        Contradiction(
                            code="iso_zone_contradiction",
                            message=f"Texto classificou na Zona {sorted(zones_mentioned)}, mas {z_ref} determinou Zona {true_zone}.",
                            expected=f"Zona {true_zone}",
                            observed=f"Zona {sorted(zones_mentioned)}",
                        )
                    )

        # 4. Auditoria de citações de página PDF contra as fontes realmente recuperadas no RAG
        if self.has_rag_context and prose_clean:
            valid_pages = {p for src in self.retrieved_sources for p in src.get("pages", [])}
            user_int_vals = {int(round(u.value)) for u in user_entries if abs(u.value - round(u.value)) < 1e-9}
            for pm in re.finditer(r"(?:\[PDF\s*p\.|(?:\bp[áa]g(?:ina)?\.?|\bp\.)\s*)(\d{1,4})\b", prose_clean, re.IGNORECASE):
                cited_p = int(pm.group(1))
                if cited_p not in valid_pages and cited_p not in user_int_vals:
                    contradictions.append(
                        Contradiction(
                            code="fabricated_citation_page",
                            message=(
                                f"Citação de página não comprovada (p. {cited_p}): "
                                + (f"páginas recuperadas no contexto = {sorted(valid_pages)}." if valid_pages else "nenhuma página PDF foi recuperada no contexto.")
                            ),
                            expected=sorted(valid_pages) if valid_pages else "sem página PDF",
                            observed=f"p. {cited_p}",
                        )
                    )

        has_contra = len(contradictions) > 0
        summary = (
            "OK: texto reconciliado com resultados determinísticos e unidades SI."
            if not has_contra
            else "CONTRADIÇÃO DETECTADA: " + " | ".join(c.message for c in contradictions[:3])
        )
        return ReconciliationReport(
            passed=not has_contra,
            has_contradiction=has_contra,
            contradictions=contradictions,
            attributed_prose_quantities=attributed,
            unverified_claims_count=unverified_count,
            rag_leak_count=rag_leak_count,
            summary=summary,
        )

    def to_summary(self) -> Dict[str, Any]:
        return {
            "tracked_quantities": [e.to_dict() for e in self.entries],
            "verdicts": {k: {"value": v[0], "source_ref": v[1]} for k, v in self.verdicts.items()},
            "retrieved_sources": self.retrieved_sources,
        }

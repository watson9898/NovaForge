"""Verificador por afirmação (claim-level) e reparo determinístico (NovaForge v5.0 — F3).

Extrai cada afirmação numérica `(valor, unidade, dimensão SI, span)` do texto final,
vincula ao ProvenanceLedger e reprova:
1. Qualquer contradição na mesma grandeza, mesmo que o valor correto também apareça no texto.
2. Inteiros exatos com tolerância zero (ex.: 51 vs 52).
3. Hedge ("talvez", "não sei", "aproximadamente") junto do valor determinístico sem afirmação exata
   (exceto arredondamento declarado entre parênteses/alternativa ao lado do valor exato).
4. Reparo determinístico por substituição de span sem nova chamada ao LLM.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
import re
from typing import Dict, List, Optional, Set, Tuple

from .provenance import (
    ProvenanceLedger,
    _count_text_decimals,
    _safe_si_dim,
    is_value_compatible_with_reference,
)
from .units import DimensionalError, convert_value, parse_unit

_UNIT_TOKEN_RE = (
    r"(?:mm/s|m/s|N\*m|N/m\^2|N/m2|C/s|J/s|V/ohm|V\*A|kg\*m/s\^2|kvar|kVA|degC|°C|"
    r"kohm|Mohm|mohm|ohm|Ω|MHz|kHz|Hz|rpm|RPM|GPa|MPa|kPa|Pa|bar|psi|"
    r"MW|kW|mW|W|kV|mV|uV|V|kA|mA|uA|A|uF|µF|nF|pF|mF|F|mH|uH|H|"
    r"kN|N|kJ|J|km|cm|mm|um|m|in|ft|ms|us|min|h|s|kg|g|lb|K|rad|deg|hp|cv)"
)

_CLAIM_RE = re.compile(
    rf"(?<![A-Za-z0-9_])(-?\d+(?:\.\d{{3}})*,\d+|-?\d+(?:[.,]\d+)?(?:[eE][+-]?\d+)?)(?:\s*({_UNIT_TOKEN_RE})(?![A-Za-z0-9_]))?",
)

_HEDGE_BEFORE_RE = re.compile(
    r"\b(?:talvez|n[aã]o\s+sei|acho\s+que|provavelmente|aproximadamente|cerca\s+de|por\s+volta\s+de|"
    r"mais\s+ou\s+menos|uns|umas|chuto|maybe|perhaps|not\s+sure|approximately|roughly|around)\b",
    re.IGNORECASE,
)
_HEDGE_AFTER_RE = re.compile(
    r"^\s*(?:aproximadamente|mais\s+ou\s+menos|ou\s+menos|approx\.?|roughly)\b",
    re.IGNORECASE,
)
_DECLARED_ROUNDING_RE = re.compile(
    r"(?:\(\s*(?:ou\s+)?(?:cerca\s+de|aproximadamente|aprox\.?|~|≈|arredond\w*\s+para)?\s*$|"
    r"\bou\s+(?:cerca\s+de|aproximadamente|aprox\.?)\s*$)",
    re.IGNORECASE,
)


def _canon_unit(u: Optional[str]) -> str:
    if not u:
        return "1"
    s = u.strip()
    swaps = {"Ω": "ohm", "µF": "uF", "°C": "degC", "N/m2": "N/m^2", "RPM": "rpm"}
    if s in swaps:
        return swaps[s]
    return s


def _parse_num(raw: str) -> Optional[float]:
    s = raw.strip()
    if "," in s and "." in s:
        s = s.replace(".", "").replace(",", ".")
    elif "," in s:
        s = s.replace(",", ".")
    try:
        v = float(s)
        return v if math.isfinite(v) else None
    except ValueError:
        return None


@dataclass
class Claim:
    value: float
    raw_text: str
    unit: str
    dim: str
    span: Tuple[int, int]
    decimals: int
    is_scientific: bool
    hedged: bool
    declared_rounding: bool


@dataclass
class ClaimIssue:
    code: str  # claim_contradiction | claim_hedge | claim_ungrounded
    severity: str  # error | warning
    message: str
    span: Tuple[int, int]
    expected_text: Optional[str] = None


@dataclass
class ClaimAuditResult:
    passed: bool
    claims: List[Claim] = field(default_factory=list)
    issues: List[ClaimIssue] = field(default_factory=list)
    repaired_text: Optional[str] = None


def extract_claims(text: str) -> List[Claim]:
    """Extrai afirmações numéricas (valor, unidade, dimensão SI, span, hedge, arredondamento declarado)."""
    claims: List[Claim] = []
    for m in _CLAIM_RE.finditer(text):
        num_raw = m.group(1)
        unit_raw = m.group(2)
        val = _parse_num(num_raw)
        if val is None:
            continue
        unit = _canon_unit(unit_raw)
        dim = _safe_si_dim(unit) if unit != "1" else "1"
        start, end = m.span()
        before = text[max(0, start - 55) : start]
        after = text[end : min(len(text), end + 30)]
        declared_round = bool(_DECLARED_ROUNDING_RE.search(before))
        hedged = (not declared_round) and (
            bool(_HEDGE_BEFORE_RE.search(before)) or bool(_HEDGE_AFTER_RE.search(after))
        )
        is_sci = ("e" in num_raw.lower())
        decs = _count_text_decimals(num_raw)
        claims.append(
            Claim(
                value=val,
                raw_text=m.group(0),
                unit=unit,
                dim=dim,
                span=(start, end),
                decimals=decs,
                is_scientific=is_sci,
                hedged=hedged,
                declared_rounding=declared_round,
            )
        )
    return claims


def _format_pt_value(val: float, unit: str) -> str:
    if abs(val - round(val)) < 1e-9:
        num_s = str(int(round(val)))
    else:
        num_s = f"{val:.6g}".replace(".", ",")
    return f"{num_s} {unit}".strip() if unit and unit != "1" else num_s


def _is_in_user_goal(val: float, unit: str, dim: str, user_entries: List[Any]) -> bool:
    for ue in user_entries:
        u_dim = _safe_si_dim(ue.unit) if ue.unit and ue.unit != "1" else "1"
        if dim != "1" and u_dim != "1" and u_dim == dim:
            conv = val
            if unit != "1" and ue.unit != "1" and unit != ue.unit:
                try:
                    conv = float(convert_value(val, unit, ue.unit)["value"])
                except Exception:
                    conv = val
            if abs(conv - ue.value) <= max(1e-6, 1e-4 * abs(ue.value)):
                return True
        if abs(val - ue.value) <= max(1e-6, 1e-4 * abs(ue.value)):
            return True
    return False


def audit_claims(text: str, ledger: ProvenanceLedger) -> ClaimAuditResult:
    """Audita cada afirmação extraída contra o ProvenanceLedger."""
    det_entries = [e for e in ledger.entries if e.origin == "deterministic_tool"]
    if not det_entries:
        return ClaimAuditResult(passed=True, claims=[], issues=[], repaired_text=None)

    # Ignora o apêndice de evidência gerado pelo próprio sistema (ex.: erro verificado % = 0.0)
    marker = "[Evidência determinística verificada]"
    prose_text = text.split(marker, 1)[0] if marker in text else text

    user_entries = [e for e in ledger.entries if e.origin in ("user_input", "user_goal")]
    claims = extract_claims(prose_text)
    issues: List[ClaimIssue] = []

    # Agrupa entradas determinísticas por dimensão SI
    det_by_dim: Dict[str, List[Any]] = {}
    for e in det_entries:
        d = _safe_si_dim(e.unit) if e.unit and e.unit != "1" else "1"
        det_by_dim.setdefault(d, []).append(e)

    # Verifica quais entradas determinísticas têm ao menos uma afirmação exata e assertiva (não-hedged)
    assertive_matched_keys: Set[str] = set()
    claim_matches: List[Tuple[Claim, Optional[Any], bool]] = []  # (claim, matched_entry, is_compatible)

    for cl in claims:
        cands = det_by_dim.get(cl.dim, [])
        if not cands:
            claim_matches.append((cl, None, False))
            continue

        matched_entry = None
        is_compat = False
        for e in cands:
            cmp_val = cl.value
            if cl.unit != "1" and e.unit != "1" and cl.unit != e.unit:
                try:
                    cmp_val = float(convert_value(cl.value, cl.unit, e.unit)["value"])
                except DimensionalError:
                    continue
            if is_value_compatible_with_reference(
                cmp_val,
                e.value,
                obs_decimals=cl.decimals,
            ):
                matched_entry = e
                is_compat = True
                if not cl.hedged and not cl.declared_rounding:
                    assertive_matched_keys.add(e.name)
                break

        if not is_compat:
            # Pega a entrada primária daquela dimensão para relatar contradição
            prim = next((e for e in cands if e.primary), cands[0])
            matched_entry = prim
        claim_matches.append((cl, matched_entry, is_compat))

    # Agora avalia cada afirmação
    for cl, entry, is_compat in claim_matches:
        if entry is None:
            continue

        # Ignora valores que são claramente os operandos/entradas do próprio usuário (ex.: 17, 3, 1770 rpm)
        if not is_compat and _is_in_user_goal(cl.value, cl.unit, cl.dim, user_entries):
            continue

        if not is_compat:
            # Arredondamento declarado (ex.: "(ou cerca de 5 kW)") é permitido se o valor exato já foi afirmado
            if cl.declared_rounding and entry.name in assertive_matched_keys:
                continue
            exp_txt = _format_pt_value(entry.value, entry.unit)
            issues.append(
                ClaimIssue(
                    code="claim_contradiction",
                    severity="error",
                    message=(
                        f"Afirmação '{cl.raw_text}' contradiz o resultado determinístico '{exp_txt}' "
                        f"(grandeza: {entry.physical_quantity})."
                    ),
                    span=cl.span,
                    expected_text=exp_txt,
                )
            )
        elif cl.hedged and entry.name not in assertive_matched_keys:
            exp_txt = _format_pt_value(entry.value, entry.unit)
            issues.append(
                ClaimIssue(
                    code="claim_hedge",
                    severity="error",
                    message=(
                        f"Incerteza/hedge indevido junto ao resultado determinístico '{cl.raw_text}'; "
                        f"reescreva de forma assertiva como '{exp_txt}'."
                    ),
                    span=cl.span,
                    expected_text=exp_txt,
                )
            )

    has_error = any(iss.severity == "error" for iss in issues)
    repaired = repair_claims_in_text(text, issues) if has_error else None
    return ClaimAuditResult(
        passed=not has_error,
        claims=claims,
        issues=issues,
        repaired_text=repaired,
    )


def repair_claims_in_text(text: str, issues: List[ClaimIssue]) -> str:
    """Reparo determinístico: substitui os trechos contraditórios ou com hedge pelo valor do ledger."""
    # Para hedges puros sem contradição, reescreve de forma limpa com o valor exato
    if issues and all(iss.code == "claim_hedge" for iss in issues) and issues[0].expected_text:
        return f"O resultado determinístico verificado é {issues[0].expected_text}."

    repaired = text
    # Ordena spans da direita para a esquerda para preservar índices
    edits = sorted(
        [iss for iss in issues if iss.expected_text is not None],
        key=lambda x: x.span[0],
        reverse=True,
    )
    for iss in edits:
        s, e = iss.span
        if 0 <= s < e <= len(repaired) and iss.expected_text is not None:
            repaired = repaired[:s] + iss.expected_text + repaired[e:]
    return repaired

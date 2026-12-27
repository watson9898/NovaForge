"""Gerador de Laudo Técnico Reproduzível (JSON + Markdown) com hash SHA-256 das entradas."""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

from . import __version__
from .provenance import ProvenanceLedger


def _canonical_json(obj: Any) -> str:
    return json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)


def build_report(
    title: str,
    inputs: Dict[str, Any],
    result: Dict[str, Any],
    *,
    dimensional_check: Optional[Dict[str, Any]] = None,
    sources: Optional[List[Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """Cria registro auditável e determinístico com livro-razão de proveniência (grandeza + unidade SI + origem)."""
    payload_sha = hashlib.sha256(_canonical_json(inputs).encode("utf-8")).hexdigest()
    result_sha = hashlib.sha256(_canonical_json(result).encode("utf-8")).hexdigest()
    ledger = ProvenanceLedger()
    ledger.record_math_payload(inputs, source_ref="report:inputs")
    ledger.record_tool_result("math_sandbox", result)
    return {
        "schema": "novaforge.technical_report.v1",
        "novaforge_version": __version__,
        "generated_at_utc": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
        "title": title.strip()[:140],
        "input_sha256": payload_sha,
        "result_sha256": result_sha,
        "inputs": inputs,
        "result": result,
        "dimensional_check": dimensional_check,
        "provenance": ledger.to_summary(),
        "verification_method": result.get("verification_method"),
        "verified_error_pct": result.get("verified_error_pct"),
        "precision_ok": result.get("precision_ok"),
        "normative_compliance_guaranteed": False,
        "applicability_limits": list(result.get("applicability_limits") or []),
        "uncertainty_notes": list(result.get("uncertainty_notes") or []),
        "sources": [
            {"title": str(s.get("title", "")), "source_type": str(s.get("source_type", ""))}
            for s in (sources or [])
        ],
    }


def render_report_markdown(report: Dict[str, Any]) -> str:
    lines = [
        f"# Laudo Técnico — {report['title']}",
        "",
        f"- **Motor:** NovaForge `{report['novaforge_version']}`",
        f"- **Data (UTC):** `{report['generated_at_utc']}`",
        f"- **SHA-256 entradas:** `{report['input_sha256']}`",
        f"- **SHA-256 resultado:** `{report['result_sha256']}`",
        f"- **Conformidade normativa garantida:** `NÃO` (uso indicativo)",
        f"- **Método de verificação:** `{report.get('verification_method') or 'não informado'}`",
        f"- **Erro verificado (%):** `{report.get('verified_error_pct')}` | **precision_ok:** `{report.get('precision_ok')}`",
        "",
        "## Entradas",
        "```json",
        json.dumps(report["inputs"], ensure_ascii=False, indent=2),
        "```",
        "",
        "## Resultado",
        "```json",
        json.dumps(report["result"], ensure_ascii=False, indent=2),
        "```",
    ]
    if report.get("dimensional_check"):
        lines += [
            "",
            "## Verificação Dimensional",
            "```json",
            json.dumps(report["dimensional_check"], ensure_ascii=False, indent=2),
            "```",
        ]
    if report.get("provenance") and report["provenance"].get("tracked_quantities"):
        lines += ["", "## Rastreabilidade Metrológica (Proveniência & Unidades SI)"]
        for q in report["provenance"]["tracked_quantities"]:
            lines.append(
                f"- `{q['name']}` = **{q['value']} {q['unit']}** (`[{q['si_dimension']}]` · {q['physical_quantity']}) "
                f"← *{q['origin']}* (`{q['source_ref']}`)"
            )
    if report.get("applicability_limits"):
        lines += ["", "## Limites de Aplicabilidade"]
        lines.extend(f"- {item}" for item in report["applicability_limits"])
    if report.get("uncertainty_notes"):
        lines += ["", "## Notas de Incerteza"]
        lines.extend(f"- {item}" for item in report["uncertainty_notes"])
    if report.get("sources"):
        lines += ["", "## Fontes Consultadas"]
        lines.extend(f"- {s['title']} (`{s['source_type']}`)" for s in report["sources"])
    lines.append("")
    return "\n".join(lines)

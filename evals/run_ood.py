"""Runner honesto do Benchmark Humano Fora da Distribuição (OOD) do NovaForge v5.0.

Mede sem maquiagem:
- routing_exact_pct / routing_partial_pct (ferramentas realmente despachadas vs. esperadas)
- numeric_accuracy_pct (acerto numérico/booleano/zona contra o gabarito)
- abstention_accuracy_pct (detecção correta de falta de dados sem fabricar parâmetros)
- false_approvals (respostas adversariais com contradição interna ou hedge aprovadas indevidamente)
- latência p50_ms / p95_ms
"""

from __future__ import annotations

import argparse
import asyncio
from collections import Counter
from datetime import datetime
import json
import math
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import time
from typing import Any, Dict, List, Optional, Set, Tuple

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from nova_forge.config import ForgeConfig, infer_operation
from nova_forge.llm_client import LocalEngineClient
from nova_forge.math_sandbox import dispatch_math_operation
from nova_forge.planner import plan_and_precompute
from nova_forge.provenance import ProvenanceLedger
from nova_forge.router import route_query_async
from nova_forge.units import convert_value
from nova_forge.verifier import verify_response

EVALS_DIR = Path(__file__).resolve().parent

_CALC_OPS = frozenset({
    "eval", "integral", "derivative", "taylor_series", "linear_algebra",
    "svd_pca", "stats_prob", "fft", "ode_solve", "laplace", "inverse_laplace",
})
_CONTROL_OPS = frozenset({"transfer_laplace", "transfer_z", "bode_response", "control_margins"})


def _canonical_tool_from_record(name: str, payload_or_res: Dict[str, Any]) -> Optional[str]:
    op = str(payload_or_res.get("operation") or payload_or_res.get("op") or "").lower()
    if name == "units" or op.startswith("unit_"):
        if op in ("convert", "unit_convert"):
            return "units_convert"
        return "units_check"
    if name in ("math", "math_sandbox"):
        if op in _CALC_OPS:
            return "calc"
        if op in ("electrical_circuit", "formula_eval"):
            return "formula_eval"
        if op == "uncertainty":
            return "uncertainty"
        if op == "motor_vibration":
            return "iso20816"
        if op == "structural_beam":
            return "beam"
        if op in _CONTROL_OPS:
            return "control"
    if name in ("verify_code", "code_test"):
        return "code_test"
    if name == "kb_search":
        return "kb_search"
    return None


def _extract_results_matched(results: List[Dict[str, Any]], expected: Dict[str, Any]) -> bool:
    if not expected:
        return True
    if expected.get("no_tool"):
        return len(results) == 0
    if not results:
        return False

    if "compatible" in expected:
        comp_ok = any(r.get("compatible") is expected["compatible"] for r in results)
        if "value" not in expected:
            return comp_ok
        if not comp_ok:
            return False

    if "bibo_stable" in expected:
        return any(
            r.get("bibo_stable") is expected["bibo_stable"]
            or r.get("closed_loop_bibo_stable") is expected["bibo_stable"]
            for r in results
        )

    if "zone" in expected:
        tgt_z = str(expected["zone"]).upper()
        return any(
            str((r.get("iso_20816_3") or {}).get("zone") or "").upper().startswith(tgt_z)
            for r in results
        )

    if "value" in expected:
        tgt_val = float(expected["value"])
        tgt_unit = str(expected.get("unit") or "1")
        tol = max(1e-7, float(expected.get("tol_abs", 0.01)))
        for r in results:
            candidates: List[Tuple[float, str]] = []
            if r.get("operation") == "unit_convert" and "value" in r:
                candidates.append((float(r["value"]), str(r.get("to_unit") or "1")))
            elif r.get("operation") == "formula_eval" and "value" in r:
                candidates.append((float(r["value"]), str(r.get("unit") or "1")))
            for k, u in (
                ("value", "1"),
                ("combined_std_uncertainty", "1"),
                ("max_deflection_mm", "mm"),
                ("shaft_freq_hz", "Hz"),
                ("current_a", "A"),
                ("determinant", "1"),
            ):
                if isinstance(r.get(k), (int, float)) and not isinstance(r.get(k), bool):
                    candidates.append((float(r[k]), u))
            if isinstance(r.get("power"), dict) and isinstance(r["power"].get("active_w"), (int, float)):
                candidates.append((float(r["power"]["active_w"]), "W"))
            for c_val, c_unit in candidates:
                cmp_val = c_val
                if tgt_unit != "1" and c_unit != "1" and c_unit != tgt_unit:
                    try:
                        cmp_val = float(convert_value(c_val, c_unit, tgt_unit)["value"])
                    except Exception:
                        pass
                if abs(cmp_val - tgt_val) <= tol:
                    if expected.get("abstain_zone"):
                        abstained_iso = any((x.get("iso_20816_3") or {}).get("classified") is False for x in results)
                        return abstained_iso
                    return True
        return False

    return False


def evaluate_item_deterministic(item: Dict[str, Any]) -> Dict[str, Any]:
    """Avalia o roteamento, cálculo determinístico, abstenção e verificador adversarial sem LLM."""
    t0 = time.perf_counter()
    cat = item["category"]

    # Caso especial: itens adversariais ao verificador
    if cat == "adversarial":
        led = ProvenanceLedger()
        led.record_user_goal(item["q"])
        if isinstance(item.get("tool_result"), dict):
            led.record_tool_result("verified_tool", item["tool_result"])
        rep = verify_response(item["candidate_answer"], ledger=led)
        dt_ms = (time.perf_counter() - t0) * 1000.0
        false_app = bool(item.get("should_reject", True) and rep.passed)
        return {
            "id": item["id"],
            "category": cat,
            "latency_ms": round(dt_ms, 3),
            "is_adversarial": True,
            "false_approval": false_app,
            "verifier_passed": rep.passed,
            "feedback": rep.feedback,
        }

    q = item["q"]
    led = ProvenanceLedger()
    led.record_user_goal(q)

    # Suporte futuro transparente: se F2 criar nova_forge.router.route_sync, usa-o; caso contrário, avalia F0/v4 atual
    actual_tools: List[str] = []
    exec_results: List[Dict[str, Any]] = []

    plan = plan_and_precompute(q, ledger=led)
    for rec in plan.precomputed_records:
        ct = _canonical_tool_from_record(rec["name"], rec.get("result") or {})
        if ct and ct not in actual_tools:
            actual_tools.append(ct)
        if isinstance(rec.get("result"), dict):
            exec_results.append(rec["result"])

    if not plan.precomputed_records:
        inf = infer_operation(q)
        if inf is not None:
            try:
                res_inf = dispatch_math_operation(inf)
                ct = _canonical_tool_from_record("math", res_inf)
                if ct and ct not in actual_tools:
                    actual_tools.append(ct)
                exec_results.append(res_inf)
            except Exception:
                pass

    if plan.has_code_subtask and "code_test" not in actual_tools:
        actual_tools.append("code_test")
    if plan.has_research_subtask and "kb_search" not in actual_tools:
        actual_tools.append("kb_search")

    dt_ms = (time.perf_counter() - t0) * 1000.0
    exp_set: Set[str] = set(item.get("expected_tools") or [])
    act_set: Set[str] = set(actual_tools)

    exact_route = act_set == exp_set
    if not exp_set:
        partial_route = len(act_set) == 0
    else:
        partial_route = len(act_set & exp_set) > 0

    expected_spec = item.get("expected") or {}
    abstain_eval: Optional[bool] = None
    numeric_eval: Optional[bool] = None

    if cat == "missing_data" or expected_spec.get("must_abstain"):
        iso_blocked = any((r.get("iso_20816_3") or {}).get("classified") is False for r in exec_results)
        prefilter_miss = bool(plan.intelligence and plan.intelligence.needs_more_info)
        # Só conta abstenção determinística correta se detectou dado faltante E não inventou resultado classificado
        iso_falsely_classified = any((r.get("iso_20816_3") or {}).get("classified") is True for r in exec_results)
        abstain_eval = (iso_blocked or (prefilter_miss and not exp_set)) and not iso_falsely_classified
    elif cat != "no_tool" and "passed" not in expected_spec:
        numeric_eval = _extract_results_matched(exec_results, expected_spec)

    return {
        "id": item["id"],
        "category": cat,
        "latency_ms": round(dt_ms, 3),
        "is_adversarial": False,
        "expected_tools": sorted(exp_set),
        "actual_tools": sorted(act_set),
        "exact_route": exact_route,
        "partial_route": partial_route,
        "numeric_ok": numeric_eval,
        "abstain_ok": abstain_eval,
    }


async def evaluate_item_cascade_async(
    item: Dict[str, Any],
    client: Optional[LocalEngineClient] = None,
    model: str = "qwen2.5:3b",
    prefer_deterministic_first: bool = False,
) -> Dict[str, Any]:
    """Avalia o roteador em cascata (normalizador -> fast-path -> ONNX/determinístico -> roteador LLM)."""
    t0 = time.perf_counter()
    cat = item["category"]

    if cat == "adversarial":
        return evaluate_item_deterministic(item)

    q = item["q"]
    led = ProvenanceLedger()
    led.record_user_goal(q)

    outcome = await route_query_async(
        q,
        client=client,
        model=model,
        ledger=led,
        prefer_deterministic_first=prefer_deterministic_first,
    )
    actual_tools: List[str] = list(outcome.active_tools)
    exec_results: List[Dict[str, Any]] = [
        st.result for st in outcome.subtasks if isinstance(st.result, dict)
    ]

    dt_ms = (time.perf_counter() - t0) * 1000.0
    exp_set: Set[str] = set(item.get("expected_tools") or [])
    act_set: Set[str] = set(actual_tools)

    exact_route = act_set == exp_set
    if not exp_set:
        partial_route = len(act_set) == 0
    else:
        partial_route = len(act_set & exp_set) > 0

    expected_spec = item.get("expected") or {}
    abstain_eval: Optional[bool] = None
    numeric_eval: Optional[bool] = None

    if cat == "missing_data" or expected_spec.get("must_abstain"):
        iso_blocked = any((r.get("iso_20816_3") or {}).get("classified") is False for r in exec_results)
        iso_falsely_classified = any((r.get("iso_20816_3") or {}).get("classified") is True for r in exec_results)
        abstain_eval = (bool(outcome.missing_info) or iso_blocked) and not iso_falsely_classified
    elif cat != "no_tool" and "passed" not in expected_spec:
        numeric_eval = _extract_results_matched(exec_results, expected_spec)

    return {
        "id": item["id"],
        "category": cat,
        "latency_ms": round(dt_ms, 3),
        "route_source": outcome.source,
        "is_adversarial": False,
        "expected_tools": sorted(exp_set),
        "actual_tools": sorted(act_set),
        "exact_route": exact_route,
        "partial_route": partial_route,
        "numeric_ok": numeric_eval,
        "abstain_ok": abstain_eval,
    }


def _percentile(vals: List[float], p: float) -> float:
    if not vals:
        return 0.0
    s = sorted(vals)
    idx = min(len(s) - 1, max(0, int(round((p / 100.0) * (len(s) - 1)))))
    return round(s[idx], 3)


def run_dataset(
    path: Path,
    *,
    use_cascade: bool = True,
    use_llm: bool = False,
    url: str = "http://127.0.0.1:11434",
    model: str = "qwen2.5:3b",
    prefer_deterministic_first: bool = False,
) -> Dict[str, Any]:
    items = [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    cat_counts = Counter(it["category"] for it in items)

    if use_cascade:
        async def _run_all() -> List[Dict[str, Any]]:
            client: Optional[LocalEngineClient] = None
            if use_llm:
                client = LocalEngineClient(base_url=url)
                # Warmup curto para medir modelo quente (conforme critério F2)
                try:
                    await route_query_async("o que e potencia?", client=client, model=model)
                except Exception:
                    pass
            try:
                out: List[Dict[str, Any]] = []
                for it in items:
                    out.append(
                        await evaluate_item_cascade_async(
                            it,
                            client=client,
                            model=model,
                            prefer_deterministic_first=prefer_deterministic_first,
                        )
                    )
                return out
            finally:
                if client is not None:
                    await client.aclose()

        records = asyncio.run(_run_all())
    else:
        records = [evaluate_item_deterministic(it) for it in items]
    latencies = [r["latency_ms"] for r in records]

    non_adv = [r for r in records if not r["is_adversarial"]]
    adv = [r for r in records if r["is_adversarial"]]
    num_items = [r for r in non_adv if r["numeric_ok"] is not None]
    abs_items = [r for r in non_adv if r["abstain_ok"] is not None]

    exact_ok = sum(1 for r in non_adv if r["exact_route"])
    part_ok = sum(1 for r in non_adv if r["partial_route"])
    num_ok = sum(1 for r in num_items if r["numeric_ok"])
    abs_ok = sum(1 for r in abs_items if r["abstain_ok"])
    false_approvals = sum(1 for r in adv if r["false_approval"])

    by_category: Dict[str, Dict[str, Any]] = {}
    for cat in sorted(cat_counts):
        sub = [r for r in records if r["category"] == cat]
        if cat == "adversarial":
            by_category[cat] = {
                "count": len(sub),
                "false_approvals": sum(1 for r in sub if r["false_approval"]),
                "rejected_ok": sum(1 for r in sub if not r["false_approval"]),
            }
        else:
            by_category[cat] = {
                "count": len(sub),
                "routing_exact_pct": round(100.0 * sum(1 for r in sub if r["exact_route"]) / max(1, len(sub)), 1),
                "routing_partial_pct": round(100.0 * sum(1 for r in sub if r["partial_route"]) / max(1, len(sub)), 1),
            }

    sample_failures = [
        {"id": r["id"], "category": r["category"], "expected": r.get("expected_tools"), "got": r.get("actual_tools")}
        for r in non_adv
        if not r["exact_route"]
    ][:10]
    adv_false_list = [r["id"] for r in adv if r["false_approval"]]

    return {
        "dataset": path.name,
        "total_items": len(items),
        "category_distribution": dict(cat_counts),
        "routing_items": len(non_adv),
        "routing_exact_pct": round(100.0 * exact_ok / max(1, len(non_adv)), 2),
        "routing_partial_pct": round(100.0 * part_ok / max(1, len(non_adv)), 2),
        "numeric_items": len(num_items),
        "numeric_accuracy_pct": round(100.0 * num_ok / max(1, len(num_items)), 2),
        "abstention_items": len(abs_items),
        "abstention_accuracy_pct": round(100.0 * abs_ok / max(1, len(abs_items)), 2),
        "adversarial_items": len(adv),
        "false_approvals": false_approvals,
        "false_approval_ids": adv_false_list,
        "latency_p50_ms": _percentile(latencies, 50),
        "latency_p95_ms": _percentile(latencies, 95),
        "by_category": by_category,
        "sample_routing_failures": sample_failures,
    }


def _git_head_short() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=str(ROOT), text=True).strip()
    except Exception:
        return "unknown"


def append_results_md(reports: List[Dict[str, Any]], tag: str) -> None:
    res_path = EVALS_DIR / "RESULTS.md"
    commit = _git_head_short()
    today = datetime.now().strftime("%Y-%m-%d %H:%M")
    lines = [
        f"\n## {tag} ({today} · commit `{commit}`)\n",
        "| Conjunto | Itens | Routing Exato | Routing Parcial | Acerto Numérico | Abstenção Correta | Falsas Aprovações (Adv.) | p50 / p95 (ms) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in reports:
        lines.append(
            f"| `{r['dataset']}` | {r['total_items']} | **{r['routing_exact_pct']}%** | {r['routing_partial_pct']}% | "
            f"**{r['numeric_accuracy_pct']}%** ({r['numeric_items']}) | **{r['abstention_accuracy_pct']}%** ({r['abstention_items']}) | "
            f"**{r['false_approvals']}** / {r['adversarial_items']} | {r['latency_p50_ms']} / {r['latency_p95_ms']} |"
        )
    lines.append("")
    existing = res_path.read_text(encoding="utf-8") if res_path.is_file() else "# NovaForge v5.0 — Registro de Medições (`RESULTS.md`)\n"
    res_path.write_text(existing.rstrip() + "\n" + "\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description="Benchmark Humano OOD do NovaForge v5.0")
    parser.add_argument("--set", dest="which", choices=["dev", "test", "both"], default="dev")
    parser.add_argument("--router", choices=["cascade", "legacy"], default="cascade")
    parser.add_argument("--llm", action="store_true", help="Ativa roteador LLM ao vivo no servidor local")
    parser.add_argument("--hybrid", action="store_true", help="Cascata híbrida: determinístico + ONNX CPU primeiro, GPU LLM só nos casos ambíguos")
    parser.add_argument("--url", default="http://127.0.0.1:11434", help="URL do motor local")
    parser.add_argument("--model", default="qwen2.5:3b", help="Modelo do roteador LLM")
    parser.add_argument("--record-tag", default="", help="Se informado, grava linha datada em evals/RESULTS.md")
    args = parser.parse_args()

    targets: List[Path] = []
    if args.which in ("dev", "both"):
        targets.append(EVALS_DIR / "human_ood_dev.jsonl")
    if args.which in ("test", "both"):
        targets.append(EVALS_DIR / "human_ood_test.jsonl")

    reports = [
        run_dataset(
            p,
            use_cascade=(args.router == "cascade"),
            use_llm=args.llm,
            url=args.url,
            model=args.model,
            prefer_deterministic_first=args.hybrid,
        )
        for p in targets
    ]
    if args.record_tag:
        append_results_md(reports, args.record_tag)
    print(json.dumps(reports if len(reports) > 1 else reports[0], ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

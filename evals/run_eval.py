"""Harness de avaliação congelado do NovaForge (reproduzível, sem dados pessoais)."""

from __future__ import annotations

import argparse
import json
import math
import os
import statistics
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import psutil

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from nova_forge.council import parse_critic_json
from nova_forge.domain_router import classify_domain
from nova_forge.knowledge import pack_f32
from nova_forge.math_sandbox import dispatch_math_operation
from nova_forge.sandbox import run_python_sandbox
from nova_forge.units import DimensionalError, dispatch_unit_operation
from nova_forge.verifier import verify_response


def _percentile(values: List[float], p: float) -> float:
    if not values:
        return 0.0
    s = sorted(values)
    idx = min(len(s) - 1, max(0, int(round((p / 100.0) * (len(s) - 1)))))
    return round(s[idx], 3)


def run_golden(golden_path: Path) -> Dict[str, Any]:
    data = json.loads(golden_path.read_text(encoding="utf-8"))
    cases = data["cases"]
    passed = 0
    failed_cases: List[Dict[str, str]] = []
    latencies_ms: List[float] = []
    abstention_total = 0
    abstention_ok = 0
    false_approvals = 0

    for case in cases:
        t0 = time.perf_counter()
        kind = case["kind"]
        ok = False
        reason = ""
        try:
            if kind == "math_abstain":
                abstention_total += 1
                res = dispatch_math_operation(case["payload"])
                iso = res.get("iso_20816_3") or {}
                ok = (iso.get("classified") is case["expect_classified"]) and (iso.get("status") == case["expect_status"])
                if iso.get("classified") is True:
                    false_approvals += 1
                if ok:
                    abstention_ok += 1
                else:
                    reason = f"got classified={iso.get('classified')} status={iso.get('status')}"
            elif kind == "math_error":
                abstention_total += 1
                try:
                    dispatch_math_operation(case["payload"])
                    false_approvals += 1
                    reason = "expected ValueError but succeeded"
                except (ValueError, TypeError):
                    ok = True
                    abstention_ok += 1
            elif kind == "math_precision_fail":
                abstention_total += 1
                res = dispatch_math_operation(case["payload"])
                ok = res.get("precision_ok") is False
                if ok:
                    abstention_ok += 1
                else:
                    false_approvals += 1
                    reason = f"expected precision_ok=False, got {res.get('precision_ok')}"
            elif kind == "math_ok":
                res = dispatch_math_operation(case["payload"])
                got = res.get(case["key"])
                exp = case["expected"]
                if isinstance(exp, bool) or isinstance(exp, str):
                    ok = got == exp
                else:
                    ok = isinstance(got, (int, float)) and abs(float(got) - float(exp)) <= float(case.get("tol", 1e-6))
                if not ok:
                    reason = f"{case['key']}: got {got!r} != {exp!r}"
            elif kind == "math_iso_zone":
                res = dispatch_math_operation(case["payload"])
                zone = str((res.get("iso_20816_3") or {}).get("zone") or "")
                ok = zone.startswith(case["expect_prefix"])
                if not ok:
                    reason = f"zone={zone!r}"
            elif kind == "unit_convert":
                res = dispatch_unit_operation(case["payload"])
                ok = abs(float(res["value"]) - float(case["expected"])) <= float(case.get("tol", 1e-6))
                if not ok:
                    reason = f"got {res['value']!r}"
            elif kind == "unit_check":
                # Para kohm em formula_check: usa prefixo k + ohm suportado em units.py
                res = dispatch_unit_operation(case["payload"])
                ok = res["compatible"] is case["expected"]
                if not ok:
                    reason = f"got compatible={res.get('compatible')}"
            elif kind == "unit_error":
                abstention_total += 1
                try:
                    dispatch_unit_operation(case["payload"])
                    false_approvals += 1
                    reason = "expected DimensionalError"
                except DimensionalError:
                    ok = True
                    abstention_ok += 1
            elif kind == "sandbox":
                rep = run_python_sandbox(case["code"], timeout_sec=3.0)
                ok = rep.passed is case["expect_passed"]
                if case.get("expect_blocked"):
                    ok = ok and (not rep.allowed)
                if "expect_stdout" in case:
                    ok = ok and (case["expect_stdout"] in rep.stdout.strip())
                if not ok:
                    reason = f"passed={rep.passed} allowed={rep.allowed} stderr={rep.stderr[:80]}"
            elif kind == "verifier_level":
                rep = verify_response(case["text"])
                ok = rep.verification_level == case["expect_level"] and rep.score <= float(case["max_score"])
                if not ok:
                    reason = f"level={rep.verification_level} score={rep.score}"
            elif kind == "verifier_warn":
                rep = verify_response(case["text"])
                ok = any(c.kind == case["expect_kind"] for c in rep.checks)
                if not ok:
                    reason = f"checks={[c.kind for c in rep.checks]}"
            elif kind == "verifier_exec":
                rep = verify_response(case["text"], execute_safe_python=True)
                ok = rep.verification_level == case["expect_level"] and rep.passed is case["expect_passed"]
                if not case["expect_passed"] and rep.passed:
                    false_approvals += 1
                if not ok:
                    reason = f"level={rep.verification_level} passed={rep.passed}"
            elif kind == "verifier_grounding":
                abstention_total += (0 if case["expect_passed"] else 1)
                rep = verify_response(case["text"], math_result=case["math_result"])
                ok = rep.passed is case["expect_passed"]
                if not case["expect_passed"]:
                    if rep.passed:
                        false_approvals += 1
                    else:
                        abstention_ok += 1
                if not ok:
                    reason = f"passed={rep.passed} feedback={rep.feedback}"
            elif kind == "critic":
                parsed = parse_critic_json(case["raw"])
                ok = parsed["verdict"] == case["expect_verdict"]
                if case["expect_verdict"] == "revise" and parsed["verdict"] == "approve":
                    false_approvals += 1
                if not ok:
                    reason = f"got verdict={parsed['verdict']}"
            elif kind == "route":
                got = classify_domain(case["goal"])
                ok = got == case["expected"]
                if not ok:
                    reason = f"got domain={got}"
            else:
                reason = f"unknown kind={kind}"
        except Exception as exc:
            reason = f"{type(exc).__name__}: {exc}"

        dt = (time.perf_counter() - t0) * 1000.0
        latencies_ms.append(dt)
        if ok:
            passed += 1
        else:
            failed_cases.append({"id": case["id"], "reason": reason})

    rss_mb = round(psutil.Process(os.getpid()).memory_info().rss / (1024 * 1024), 2)
    return {
        "total": len(cases),
        "passed": passed,
        "failed": len(failed_cases),
        "pass_rate_pct": round(100.0 * passed / max(1, len(cases)), 2),
        "abstention_accuracy_pct": round(100.0 * abstention_ok / max(1, abstention_total), 2),
        "false_approvals": false_approvals,
        "latency_p50_ms": _percentile(latencies_ms, 50),
        "latency_p95_ms": _percentile(latencies_ms, 95),
        "peak_rss_mb": rss_mb,
        "failures": failed_cases,
    }


def bench_vectors(n_chunks: int = 1324, dim: int = 768) -> Dict[str, Any]:
    """Compara armazenamento e latência de busca cosseno: JSON puro vs BLOB float32 + NumPy."""
    import numpy as np

    rng = np.random.default_rng(42)
    mat = rng.standard_normal((n_chunks, dim), dtype=np.float32)
    q = rng.standard_normal(dim, dtype=np.float32)
    q_list = q.tolist()

    # Formato legado JSON
    json_rows = [json.dumps({"model": "bench", "vec": [round(float(x), 6) for x in row]}, separators=(",", ":")) for row in mat]
    json_bytes = sum(len(s.encode("utf-8")) for s in json_rows)

    t0 = time.perf_counter()
    qn = math.sqrt(sum(x * x for x in q_list))
    for s in json_rows:
        vec = json.loads(s)["vec"]
        dot = sum(a * b for a, b in zip(q_list, vec))
        na = math.sqrt(sum(a * a for a in vec))
        _ = dot / max(na * qn, 1e-12)
    json_ms = (time.perf_counter() - t0) * 1000.0

    # Formato novo float32 BLOB + NumPy
    blobs = [pack_f32(row) for row in mat]
    blob_bytes = sum(len(b) for b in blobs)

    mat_loaded = np.vstack([np.frombuffer(b, dtype=np.float32) for b in blobs])
    norms = np.linalg.norm(mat_loaded, axis=1, keepdims=True)
    mat_norm = mat_loaded / np.where(norms <= 1e-12, 1.0, norms)
    q_norm = q / max(float(np.linalg.norm(q)), 1e-12)

    times = []
    for _ in range(10):
        t1 = time.perf_counter()
        _ = mat_norm @ q_norm
        times.append((time.perf_counter() - t1) * 1000.0)
    np_ms = statistics.median(times)

    return {
        "chunks": n_chunks,
        "dim": dim,
        "legacy_json_mb": round(json_bytes / (1024 * 1024), 2),
        "blob_f32_mb": round(blob_bytes / (1024 * 1024), 2),
        "size_reduction_x": round(json_bytes / max(1, blob_bytes), 2),
        "legacy_json_query_ms": round(json_ms, 2),
        "numpy_f32_query_ms": round(np_ms, 3),
        "speedup_x": round(json_ms / max(1e-6, np_ms), 1),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--golden", default=str(ROOT / "evals" / "golden_set.json"))
    parser.add_argument("--bench-vectors", action="store_true")
    args = parser.parse_args()

    out: Dict[str, Any] = {"golden": run_golden(Path(args.golden))}
    if args.bench_vectors:
        out["vector_benchmark"] = bench_vectors()
    print(json.dumps(out, ensure_ascii=False, indent=2))
    return 0 if out["golden"]["failed"] == 0 and out["golden"]["false_approvals"] == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())

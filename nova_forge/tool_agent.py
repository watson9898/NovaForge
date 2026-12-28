"""Loop ReAct de 1 modelo quente com batch de ferramentas, recuperação para código e trava anti-fabricação."""

from __future__ import annotations

import asyncio
import json
import re
from typing import Any, AsyncIterator, Dict, List, Optional, Set

from .domain_router import classify_domain, normalize
from .knowledge import KnowledgeBase
from .lean_verifier import synthesize_engineering_proof
from .llm_client import ChatResult, LocalEngineClient
from .math_sandbox import dispatch_math_operation
from .provenance import ProvenanceLedger
from .sandbox import run_python_sandbox
from .units import dispatch_unit_operation
from .verifier import extract_code_blocks, verify_python_code, verify_response

TOOL_ACTION_SCHEMA: Dict[str, Any] = {
    "type": "object",
    "properties": {
        "action": {"type": "string", "enum": ["tool", "tools", "final"]},
        "name": {
            "type": "string",
            "enum": ["math", "units", "kb_search", "verify_code", "lean"],
        },
        "args": {"type": "object"},
        "calls": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "name": {"type": "string", "enum": ["math", "units", "kb_search", "verify_code", "lean"]},
                    "args": {"type": "object"},
                },
                "required": ["name", "args"],
            },
        },
        "answer": {"type": "string"},
    },
    "required": ["action"],
}

TOOL_SYSTEM_PROMPT = (
    "Você é o Agente Verificável do NovaForge. Responda EXCLUSIVAMENTE um JSON válido por turno:\n"
    '1) Uma ferramenta: {"action":"tool","name":"math|units|kb_search|verify_code|lean","args":{...}}\n'
    '2) Várias ferramentas juntas: {"action":"tools","calls":[{"name":"units","args":{...}},{"name":"units","args":{...}}]}\n'
    '3) Resposta final: {"action":"final","answer":"Explique aqui o resultado técnico completo em português com os valores calculados."}\n\n'
    "REGRAS OBRIGATÓRIAS:\n"
    "- Para CÁLCULO -> CHAME 'math' ANTES de 'final' com {\"payload\": ...}:\n"
    "  * eval: {\"op\":\"eval\",\"expr\":\"...\"}\n"
    "  * derivative/integral: {\"op\":\"integral\",\"expr\":\"...\",\"var\":\"x\",\"lower\":0,\"upper\":1}\n"
    "  * uncertainty (GUM): {\"op\":\"uncertainty\",\"expr\":\"...\",\"vars\":{\"X\":10},\"uncertainties\":{\"X\":0.1}}\n"
    "  * control_margins: {\"op\":\"control_margins\",\"num\":[...],\"den\":[...]}\n"
    "  * structural_beam: {\"op\":\"structural_beam\",\"support_type\":\"cantilever|simply_supported\",\"load_type\":\"point_end|point_center|uniform\",\"length_m\":1,\"load_value\":100,\"young_pa\":2e11,\"inertia_m4\":1e-6}\n"
    "  * electrical_circuit / motor_vibration: passe APENAS medições dadas pelo usuário.\n"
    "- Para UNIDADES / DIMENSÕES SI -> CHAME 'units' ANTES de 'final' com {\"payload\": ...}:\n"
    "  * convert: {\"op\":\"convert\",\"value\":100,\"from_unit\":\"...\",\"to_unit\":\"...\"}\n"
    "  * check: {\"op\":\"check\",\"lhs_unit\":\"...\",\"rhs_unit\":\"...\"}\n"
    "  * formula_check: {\"op\":\"formula_check\",\"expr\":\"...\",\"vars\":{\"L\":\"H\"},\"target_unit\":\"Hz\"}\n"
    "  Se o pedido tiver 2 verificações, use action='tools' para fazer ambas no mesmo turno!\n"
    "- Para PROVA FORMAL / LEAN 4 -> CHAME 'lean' ANTES de 'final' com {\"payload\": ...}:\n"
    "  * verify: {\"op\":\"verify\",\"code\":\"theorem ... := by ...\"} (nunca use sorry/admit/axiom)\n"
    "  * safety_factor: {\"op\":\"safety_factor\",\"allowable\":250,\"actual\":100,\"min_fs\":1.5}\n"
    "  * rpm_to_hz: {\"op\":\"rpm_to_hz\",\"rpm\":1770,\"hz\":29.5}\n"
    "  * bounds_check: {\"op\":\"bounds_check\",\"value\":2.1,\"lower\":0,\"upper\":2.8}\n"
    "- Para CÓDIGO Python/HTML/JSON -> NUNCA chame 'math'; entregue em 'final' com bloco ```python ... ```.\n"
    "- NUNCA contrarie o <tool_result>."
)

_MATH_OP_ALIASES = frozenset({
    "eval", "derivative", "integral", "taylor_series", "ode_solve",
    "laplace", "inverse_laplace", "transfer_laplace", "transfer_z",
    "bode_response", "control_margins", "fft", "linear_algebra", "svd_pca",
    "stats_prob", "electrical_circuit", "motor_vibration", "structural_beam",
    "uncertainty",
})
_UNIT_OP_ALIASES = frozenset({"convert", "check", "formula_check", "formula"})
_LEAN_OP_ALIASES = frozenset({"lean_verify", "safety_factor", "rpm_to_hz", "bounds_check"})

_NUM_RE = re.compile(r"(?<![A-Za-z0-9_])-?\d+(?:[.,]\d+)?(?![A-Za-z0-9_])")
_CRITICAL_MEASUREMENT_FIELDS = (
    "rms_mm_s",
    "motor_power_kw",
    "power_kw",
    "voltage_v",
    "r_ohm",
    "l_henry",
    "c_farad",
    "freq_hz",
)


def _is_pure_code_goal(goal: str) -> bool:
    low = normalize(goal)
    asks_code = any(k in low for k in ("funcao python", "script python", "```python", "escreva uma funcao", "implemente em python", "classe python"))
    asks_motor = any(k in low for k in ("iso 20816", "iso20816", "motor", "vibracao", "mancal", "rolamento"))
    return asks_code and not asks_motor


def _goal_numbers(goal: str) -> Set[float]:
    vals: Set[float] = set()
    for raw in _NUM_RE.findall(goal):
        try:
            vals.add(float(raw.replace(",", ".")))
        except ValueError:
            continue
    return vals


def _check_fabricated_measurements(payload: Dict[str, Any], goal: str) -> List[str]:
    """Impede o LLM de inventar ou copiar medições físicas de exemplos que não estão no pedido do usuário."""
    op = str(payload.get("op") or "").strip().lower()
    if op not in ("motor_vibration", "electrical_circuit"):
        return []
    user_nums = _goal_numbers(goal)
    fabricated: List[str] = []
    for key in _CRITICAL_MEASUREMENT_FIELDS:
        if key not in payload or payload[key] is None:
            continue
        val = payload[key]
        if isinstance(val, (int, float)) and not isinstance(val, bool):
            fval = float(val)
            if key in ("l_henry", "c_farad") and fval == 0.0:
                continue
            if not any(abs(fval - u) <= max(1e-6, 1e-4 * abs(u)) for u in user_nums):
                fabricated.append(f"{key}={val}")
    if op == "motor_vibration" and payload.get("support") is not None:
        low_goal = goal.casefold()
        sup = str(payload["support"]).strip().casefold()
        if sup in ("rigid", "rigido", "rígido") and not any(w in low_goal for w in ("rigid", "rigido", "rígido")):
            fabricated.append(f"support={payload['support']}")
        elif sup in ("flexible", "flexivel", "flexível") and not any(w in low_goal for w in ("flexiv", "flexív", "flexib")):
            fabricated.append(f"support={payload['support']}")
    return fabricated


def _format_tool_evidence(records: List[Dict[str, Any]]) -> str:
    """Renderiza evidências determinísticas com nomes canônicos diretamente na resposta."""
    if not records:
        return ""
    lines = ["[Evidência determinística verificada]"]
    for rec in records:
        name = rec["name"]
        out = rec["output"]
        if not out.get("ok"):
            lines.append(f"- {name}: BLOQUEADO/ERRO — {out.get('error', 'falha')}")
            continue
        res = out.get("result")
        if name == "math" and isinstance(res, dict):
            op = res.get("operation", "")
            if "value" in res:
                lines.append(f"- math ({op}): value = {res['value']} (erro verificado % = {res.get('verified_error_pct')})")
            elif op == "uncertainty":
                lines.append(
                    f"- math (uncertainty): y = {res.get('nominal_value')} ± {res.get('expanded_uncertainty')} "
                    f"(k={res.get('coverage_k')}, u_c={res.get('combined_std_uncertainty')})"
                )
            elif op == "control_margins":
                lines.append(
                    f"- math (control_margins): stable={res.get('closed_loop_bibo_stable')} | "
                    f"PM={res.get('phase_margin_deg')} deg | GM={res.get('gain_margin_db')} dB"
                )
            elif op == "structural_beam":
                lines.append(
                    f"- math (structural_beam): defl_max={res.get('max_deflection_mm')} mm | "
                    f"M_max={res.get('max_moment_n_m')} N*m | FS={res.get('yield_safety_factor')}"
                )
            elif "iso_20816_3" in res:
                iso = res["iso_20816_3"]
                lines.append(
                    f"- math (motor_vibration): shaft_freq_hz = {res.get('shaft_freq_hz')} Hz | "
                    f"classified = {iso.get('classified')} | status = {iso.get('status')} | "
                    f"missing = {iso.get('missing_fields')}"
                )
            else:
                lines.append(f"- math ({op}): {json.dumps(res, ensure_ascii=False)[:300]}")
        elif name == "units" and isinstance(res, dict):
            op = res.get("operation", "")
            if op == "unit_convert" or "value" in res:
                lines.append(
                    f"- units (unit_convert): {res.get('input')} {res.get('from_unit')} = "
                    f"{res.get('value')} {res.get('to_unit')} [{res.get('si_dimension')}]"
                )
            elif op == "formula_check":
                lines.append(
                    f"- units (formula_check): {res.get('expr')} -> [{res.get('inferred_dim')}]"
                    + (f" (compatible={res.get('compatible')})" if "compatible" in res else "")
                )
            else:
                lines.append(
                    f"- units (unit_check): {res.get('lhs_unit')} [{res.get('lhs_dim')}] vs "
                    f"{res.get('rhs_unit')} [{res.get('rhs_dim')}] -> compatible = {res.get('compatible')}"
                )
        elif name == "verify_code" and isinstance(res, dict):
            lines.append(f"- verify_code: executed={res.get('executed')} passed={res.get('passed')}")
        elif name == "lean" and isinstance(res, dict):
            thms = ", ".join(res.get("theorems_checked") or []) or res.get("operation", "lean_verify")
            lines.append(
                f"- lean ({res.get('verification_level')}): passed={res.get('passed')} "
                f"teoremas=[{thms}] ({res.get('duration_ms')} ms)"
            )
    return "\n".join(lines)


def parse_tool_action(raw: str) -> Optional[Dict[str, Any]]:
    text = re.sub(r"<think>.*?</think>", "", raw, flags=re.DOTALL).strip()
    fence = re.fullmatch(r"```(?:json)?\s*(\{.*\})\s*```", text, re.DOTALL | re.IGNORECASE)
    if fence:
        text = fence.group(1)
    start = text.find("{")
    if start == -1:
        return None
    try:
        obj, end = json.JSONDecoder().raw_decode(text, start)
    except (ValueError, RecursionError):
        return None
    if not isinstance(obj, dict) or "{" in text[end:]:
        return None
    action = str(obj.get("action") or "").strip().lower()
    if (
        action in ("math", "units", "kb_search", "verify_code", "lean")
        or action in _MATH_OP_ALIASES
        or action in _UNIT_OP_ALIASES
        or action in _LEAN_OP_ALIASES
    ):
        t_name = str(obj.get("name") or "").strip().lower()
        t_args = obj.get("args") if isinstance(obj.get("args"), dict) else {k: v for k, v in obj.items() if k not in ("action", "name")}
        if action in ("math", "units", "lean") and t_name in (_MATH_OP_ALIASES | _UNIT_OP_ALIASES | _LEAN_OP_ALIASES) and "op" not in t_args:
            t_args = {"payload": {"op": t_name, **(t_args.get("payload") if isinstance(t_args.get("payload"), dict) else t_args)}}
            return {"action": "tools", "calls": [{"name": action, "args": t_args}]}
        return {"action": "tools", "calls": [{"name": action, "args": t_args}]}
    if action == "tool" and isinstance(obj.get("name"), str) and isinstance(obj.get("args"), dict):
        return {"action": "tools", "calls": [{"name": obj["name"].strip().lower(), "args": obj["args"]}]}
    if action == "tools" and isinstance(obj.get("calls"), list):
        valid_calls = [
            {"name": str(c["name"]).strip().lower(), "args": c["args"]}
            for c in obj["calls"]
            if isinstance(c, dict) and isinstance(c.get("name"), str) and isinstance(c.get("args"), dict)
        ][:4]
        if valid_calls:
            return {"action": "tools", "calls": valid_calls}
    if action == "final" and isinstance(obj.get("answer"), str) and obj["answer"].strip():
        return {"action": "final", "answer": obj["answer"].strip()}
    return None


async def execute_tool(name: str, args: Dict[str, Any], kb: KnowledgeBase, *, goal: str = "") -> Dict[str, Any]:
    low_name = name.strip().lower()
    if low_name in _MATH_OP_ALIASES:
        raw_p = args.get("payload") if isinstance(args.get("payload"), dict) else args
        args = {"payload": {"op": low_name, **raw_p}}
        low_name = "math"
    elif low_name in _UNIT_OP_ALIASES:
        raw_p = args.get("payload") if isinstance(args.get("payload"), dict) else args
        args = {"payload": {"op": low_name, **raw_p}}
        low_name = "units"
    elif low_name in _LEAN_OP_ALIASES:
        raw_p = args.get("payload") if isinstance(args.get("payload"), dict) else args
        op_mapped = "verify" if low_name == "lean_verify" else low_name
        args = {"payload": {"op": op_mapped, **raw_p}}
        low_name = "lean"

    if low_name in ("math", "novaforge_math"):
        payload = args.get("payload") if isinstance(args.get("payload"), dict) else args
        op_in = str(payload.get("op") or "").strip().lower()
        if op_in in _UNIT_OP_ALIASES:
            res_u = await asyncio.to_thread(dispatch_unit_operation, payload)
            return {"ok": True, "canonical_name": "units", "result": res_u}
        if goal and op_in in ("motor_vibration", "electrical_circuit") and _is_pure_code_goal(goal):
            return {
                "ok": False,
                "canonical_name": "math",
                "blocked_reason": "irrelevant_tool_for_code_task",
                "error": (
                    "O pedido é para escrever CÓDIGO Python (não diagnóstico físico de motor/circuito). "
                    "Não chame 'math'; responda com action='final' contendo o bloco ```python ... ```."
                ),
            }
        if goal:
            fabricated = _check_fabricated_measurements(payload, goal)
            if fabricated:
                return {
                    "ok": False,
                    "canonical_name": "math",
                    "blocked_reason": "fabricated_measurements",
                    "fabricated_fields": fabricated,
                    "error": (
                        "Medições não encontradas no pedido do usuário (proibido inventar ou copiar de exemplos): "
                        + ", ".join(fabricated)
                    ),
                }
        return {"ok": True, "canonical_name": "math", "result": await asyncio.to_thread(dispatch_math_operation, payload)}
    if low_name in ("units", "novaforge_units"):
        payload = args.get("payload") if isinstance(args.get("payload"), dict) else args
        return {"ok": True, "canonical_name": "units", "result": await asyncio.to_thread(dispatch_unit_operation, payload)}
    if low_name in ("lean", "verify_lean", "novaforge_lean_verify"):
        payload = args.get("payload") if isinstance(args.get("payload"), dict) else args
        res_l = await asyncio.to_thread(synthesize_engineering_proof, payload)
        return {
            "ok": bool(res_l.get("passed")),
            "canonical_name": "lean",
            "result": res_l,
            **({"error": res_l.get("feedback")} if not res_l.get("passed") else {}),
        }
    if low_name in ("kb_search", "novaforge_search_kb"):
        query = str(args.get("query") or "").strip()
        bundle = await asyncio.to_thread(kb.retrieve_sync, query, classify_domain(query))
        return {"ok": True, "canonical_name": "kb_search", "result": bundle.skills}
    if low_name in ("verify_code", "novaforge_verify_code"):
        code = str(args.get("code") or "")
        if args.get("execute"):
            rep = await asyncio.to_thread(run_python_sandbox, code, timeout_sec=3.0)
            return {"ok": rep.passed, "canonical_name": "verify_code", "result": rep.to_dict()}
        checks = [c.to_dict() for c in verify_python_code(code)]
        return {"ok": all(c["passed"] for c in checks), "canonical_name": "verify_code", "result": {"executed": False, "passed": all(c["passed"] for c in checks), "checks": checks}}
    return {"ok": False, "canonical_name": low_name, "error": f"Ferramenta desconhecida: {name}"}


async def run_tool_loop(
    client: LocalEngineClient,
    model: str,
    goal: str,
    kb: KnowledgeBase,
    contract: str,
    *,
    context_block: str = "",
    math_block: str = "",
    max_steps: int = 3,
    max_tokens: int = 1024,
    ledger: Optional[ProvenanceLedger] = None,
    precomputed_records: Optional[List[Dict[str, Any]]] = None,
) -> AsyncIterator[Dict[str, Any]]:
    """Executa até max_steps turnos (com batch, proveniência, aceitação de código e autocorreção) com 1 modelo quente."""
    active_ledger = ledger or ProvenanceLedger()
    if not active_ledger.entries:
        active_ledger.record_user_goal(goal)
    steps = max(1, min(int(max_steps), 5))
    user_parts = [p for p in (context_block, math_block, f"[MISSÃO]\n{goal}") if p]
    is_qwen3 = "qwen3" in model.lower()
    is_thinking_model = any(k in model.lower() for k in ("r1", "qwen3", "qwq"))
    no_think_suffix = "\n/no_think" if is_qwen3 else ""
    messages: List[Dict[str, Any]] = [
        {"role": "system", "content": TOOL_SYSTEM_PROMPT + contract},
        {"role": "user", "content": "\n\n".join(user_parts) + no_think_suffix},
    ]
    fmt = None if is_thinking_model else TOOL_ACTION_SCHEMA
    eff_max_tokens = max(max_tokens, 1280) if (is_thinking_model and not is_qwen3) else max_tokens
    chat_opts: Dict[str, Any] = {"num_predict": eff_max_tokens, "temperature": 0.1}
    if is_qwen3:
        chat_opts["think"] = False
    last_answer = ""
    last_thinking = ""
    total_tps = 0.0
    total_eval = 0
    total_ms = 0.0
    truncated = False
    used_tools: List[str] = [r["name"] for r in (precomputed_records or [])]
    tool_records: List[Dict[str, Any]] = list(precomputed_records or [])
    abstained = False
    abstain_reason = ""

    for step in range(1, steps + 1):
        res: Optional[ChatResult] = None
        async for ev in client.chat_stream(
            model,
            messages,
            options=chat_opts,
            fmt=fmt,
        ):
            if ev["type"] == "fallback":
                yield ev
            elif ev["type"] == "done":
                res = ev["result"]
        assert res is not None
        total_eval += res.eval_count
        total_ms += res.duration_ms
        total_tps = res.tokens_per_sec or total_tps
        last_thinking = res.thinking
        truncated = truncated or res.truncated

        parsed = parse_tool_action(res.content)
        if parsed is None:
            last_answer = res.content
            break
        if parsed["action"] == "final":
            last_answer = parsed["answer"]
            break

        step_outputs: List[str] = []
        for call in parsed["calls"]:
            raw_name = call["name"]
            t_args = call["args"]
            try:
                t_out = await execute_tool(raw_name, t_args, kb, goal=goal)
            except Exception as exc:
                t_out = {"ok": False, "canonical_name": raw_name, "error": str(exc)}
            canon_name = str(t_out.get("canonical_name") or raw_name)
            if canon_name not in used_tools:
                used_tools.append(canon_name)
            yield {"type": "tool_call", "step": step, "name": canon_name, "args": t_args}
            # Não polui o cabeçalho final com tentativa irrelevante de motor em tarefa de código
            if t_out.get("blocked_reason") != "irrelevant_tool_for_code_task":
                tool_records.append({"name": canon_name, "args": t_args, "output": t_out})
                if t_out.get("ok"):
                    active_ledger.record_tool_result(canon_name, t_out.get("result"), t_args)
            yield {"type": "tool_result", "step": step, "name": canon_name, "ok": bool(t_out.get("ok"))}

            if t_out.get("blocked_reason") == "fabricated_measurements":
                abstained = True
                abstain_reason = t_out["error"]
                last_answer = (
                    "Análise operacional bloqueada por segurança metrológica.\n"
                    f"{abstain_reason}\n"
                    "Informe explicitamente as medições reais (ex.: para ISO 20816-3: rpm, rms_mm_s, motor_power_kw e support)."
                )
                break

            if t_out.get("ok") and isinstance(t_out.get("result"), dict):
                iso = t_out["result"].get("iso_20816_3") or {}
                if iso.get("classified") is False:
                    has_other_ok_tools = any(
                        r["output"].get("ok") and not (isinstance(r["output"].get("result"), dict) and "iso_20816_3" in r["output"]["result"])
                        for r in tool_records
                    ) or len(parsed["calls"]) > 1
                    if not has_other_ok_tools:
                        abstained = True
                        missing = ", ".join(iso.get("missing_fields") or [])
                        abstain_reason = iso.get("reason") or str(iso.get("status"))
                        shaft_hz = t_out["result"].get("shaft_freq_hz")
                        hz_line = f"Frequência de rotação do eixo calculada: {shaft_hz} Hz.\n" if shaft_hz is not None else ""
                        last_answer = (
                            hz_line
                            + "Classificação ISO 20816-3 não realizada por dados insuficientes ou fora de escopo.\n"
                            f"Motivo: {abstain_reason}\n"
                            + (f"Campos ausentes: {missing}" if missing else "")
                        )
                        break

            step_outputs.append(
                f"<tool_result name=\"{canon_name}\">\n"
                f"{json.dumps(t_out, ensure_ascii=False)[:1800]}\n"
                "</tool_result>"
            )

        if abstained:
            break

        messages.append({"role": "assistant", "content": json.dumps(parsed, ensure_ascii=False)})
        messages.append({
            "role": "user",
            "content": (
                "\n".join(step_outputs)
                + "\n"
                + ("Use EXATAMENTE este resultado (sem inventar ou contradizer) para action='final'."
                   if step == steps else "Se ainda faltar uma verificação pedida pelo usuário, chame a próxima ferramenta; senão conclua com action='final' usando EXATAMENTE os dados acima.")
                + no_think_suffix
            ),
        })
        last_answer = ""

    if not last_answer:
        res_final: Optional[ChatResult] = None
        async for ev in client.chat_stream(
            model,
            messages + [{"role": "user", "content": "Responda agora com texto claro (sem chamar mais ferramentas), copiando os números exatos do <tool_result>." + no_think_suffix}],
            options=chat_opts,
        ):
            if ev["type"] == "fallback":
                yield ev
            elif ev["type"] == "done":
                res_final = ev["result"]
        if res_final is not None:
            parsed_f = parse_tool_action(res_final.content)
            last_answer = (
                parsed_f["answer"]
                if parsed_f is not None and parsed_f.get("action") == "final"
                else res_final.content
            )
            total_eval += res_final.eval_count
            total_ms += res_final.duration_ms
            total_tps = res_final.tokens_per_sec or total_tps
            truncated = truncated or res_final.truncated

    # Confronto pós-geração: se a prosa contradiz resultado determinístico OU falha nos testes automáticos de aceitação, força 1 reparo!
    if last_answer and not abstained:
        repair_reasons: List[str] = []
        if any(r["output"].get("ok") for r in tool_records):
            rec = active_ledger.audit_final_text(last_answer)
            if rec.has_contradiction:
                yield {
                    "type": "self_correction",
                    "contradictions": [c.to_dict() for c in rec.contradictions],
                }
                repair_reasons.extend(c.message for c in rec.contradictions[:4])
        if extract_code_blocks(last_answer):
            code_rep = verify_response(last_answer, execute_safe_python=True, execute_lean=True, goal=goal)
            failed_code = [
                c for c in code_rep.checks
                if not c.passed and c.kind in ("python_ast", "sandbox_exec", "acceptance_tests", "lean_policy", "lean_formal")
            ]
            if failed_code:
                yield {
                    "type": "self_correction",
                    "contradictions": [{"code": c.kind, "message": c.message} for c in failed_code],
                }
                repair_reasons.extend(f"[{c.kind}] {c.message}" for c in failed_code[:3])

        if repair_reasons:
            corr_msgs = messages + [
                {"role": "assistant", "content": last_answer},
                {
                    "role": "user",
                    "content": (
                        "FALHA DE VALIDAÇÃO INDEPENDENTE DETECTADA ANTES DA ENTREGA:\n"
                        + "\n".join(f"- {msg}" for msg in repair_reasons[:5])
                        + "\nCorrija exatamente os pontos acima (mantendo blocos ```python``` ou ```lean``` completos sem sorry/axiom e copiando fielmente os números/unidades SI verificados)."
                        + no_think_suffix
                    ),
                },
            ]
            res_corr: Optional[ChatResult] = None
            async for ev in client.chat_stream(model, corr_msgs, options=chat_opts):
                if ev["type"] == "fallback":
                    yield ev
                elif ev["type"] == "done":
                    res_corr = ev["result"]
            if res_corr is not None and res_corr.content.strip():
                parsed_c = parse_tool_action(res_corr.content)
                last_answer = (
                    parsed_c["answer"]
                    if parsed_c is not None and parsed_c.get("action") == "final"
                    else res_corr.content
                )
                total_eval += res_corr.eval_count
                total_ms += res_corr.duration_ms
                truncated = truncated or res_corr.truncated

    evidence_hdr = _format_tool_evidence(tool_records)
    final_text = f"{evidence_hdr}\n\n{last_answer.strip()}" if (evidence_hdr and not abstained) else last_answer.strip()

    yield {
        "type": "tool_done",
        "used_tools": used_tools,
        "tool_records": tool_records,
        "ledger": active_ledger,
        "abstained": abstained,
        "abstain_reason": abstain_reason,
        "result": ChatResult(
            content=final_text,
            thinking=last_thinking,
            model=model,
            eval_count=total_eval,
            tokens_per_sec=total_tps,
            duration_ms=round(total_ms, 1),
            done_reason="length" if truncated else "stop",
            truncated=truncated,
        ),
    }

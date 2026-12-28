"""Orquestrador Central do NovaForge (fluxo padrão: 1 geração + verificação + no máximo 1 reparo; conselho só via /modo conselho)."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
import json
import re
import time
from typing import Any, AsyncIterator, Dict, List, Optional

from .blackboard import BlackboardDB
from .claims import audit_claims
from .config import EVIDENCE, PROFILES, ForgeConfig, ModelResolver, ResolvedRoles, infer_operation
from .domain_router import classify_domain, is_cad, is_lean
from .evolution import EvolutionEngine
from .intelligence import get_intelligence_core
from .knowledge import KnowledgeBase
from .llm_client import ChatResult, LocalEngineClient
from .math_sandbox import dispatch_math_operation
from .normalizer import normalize_query_lexically
from .planner import ExecutionPlan, plan_and_precompute
from .provenance import ProvenanceLedger
from .router import try_fast_path
from .tool_agent import run_tool_loop
from .verifier import CheckResult, VerificationReport, verify_response

JSON_FENCE_RE = re.compile(r"```(?:json)?\s*(\{.*?\})\s*```", re.DOTALL | re.IGNORECASE)

CRITIC_JSON_SCHEMA: Dict[str, Any] = {
    "type": "object",
    "properties": {
        "verdict": {"type": "string", "enum": ["approve", "revise"]},
        "score": {"type": "number", "minimum": 0, "maximum": 1},
        "issues": {"type": "array", "items": {"type": "string"}},
        "lesson_title": {"type": "string"},
        "lesson": {"type": "string"},
    },
    "required": ["verdict", "score", "issues"],
}

ARCHITECT_PROMPT = (
    "Você é o Arquiteto Sênior do NovaForge (IA offline). "
    "Defina uma arquitetura objetiva e especifique os contratos essenciais em até 6 tópicos diretos em português."
)

CODER_PROMPT = (
    "Você é o Engenheiro Sênior de Código e Matemática do NovaForge (IA offline). "
    "Entregue solução limpa, segura (zero eval/exec, zero innerHTML) com blocos cercados (```python, ```html, ```json) "
    "e respeite estritamente os resultados determinísticos fornecidos. Responda em português."
)

DIRECT_ASSISTANT_PROMPT = (
    "Você é o Engenheiro Verificável do NovaForge (IA offline). "
    "Responda de forma direta, curta, clara e fiel aos resultados determinísticos verificados fornecidos. "
    "Não gere blocos de código se o usuário não pediu código. Responda em português."
)

CRITIC_PROMPT = (
    "Você é o Crítico Sênior do NovaForge. Audite rigorosamente a resposta candidata e responda EXCLUSIVAMENTE JSON válido:\n"
    '{"verdict":"approve"|"revise","score":0.0..1.0,"issues":["..."],"lesson_title":"...","lesson":"..."}'
)


@dataclass
class Candidate:
    cycle: int
    content: str
    thinking: str
    model: str
    mech_report: VerificationReport
    critic_score: Optional[float]
    critic_verdict: str
    critic_issues: List[str]
    truncated: bool = False

    @property
    def combined_score(self) -> float:
        mech_bonus = 0.55 if self.mech_report.passed else 0.0
        if self.critic_score is None:
            return round(mech_bonus + 0.45 * self.mech_report.score, 4)
        return round(mech_bonus + 0.25 * self.mech_report.score + 0.20 * self.critic_score, 4)


def parse_critic_json(raw: str) -> Dict[str, Any]:
    text = re.sub(r"<think>.*?</think>", "", raw, flags=re.DOTALL).strip()
    fence = JSON_FENCE_RE.fullmatch(text)
    if fence:
        text = fence.group(1)
    start = text.find("{")
    obj = None
    if start != -1:
        try:
            parsed_obj, end = json.JSONDecoder().raw_decode(text, start)
            if "{" not in text[end:] and isinstance(parsed_obj, dict):
                obj = parsed_obj
        except (ValueError, RecursionError):
            obj = None
    if isinstance(obj, dict):
        verdict = str(obj.get("verdict", "")).lower()
        score = obj.get("score")
        issues = obj.get("issues")
        if (
            verdict in {"approve", "revise"}
            and type(score) in (int, float)
            and 0 <= score <= 1
            and isinstance(issues, list)
            and all(isinstance(issue, str) for issue in issues)
        ):
            return {
                "verdict": verdict,
                "score": float(score),
                "issues": [i.strip() for i in issues if i.strip()][:5],
                "lesson_title": str(obj.get("lesson_title") or "").strip()[:90],
                "lesson": str(obj.get("lesson") or "").strip()[:320],
                "truncated": False,
            }
    return {
        "verdict": "revise",
        "score": 0.0,
        "issues": ["Parecer do crítico ausente ou inválido."],
        "lesson_title": "",
        "lesson": "",
        "truncated": True,
    }


def _prepare_chat_turn(
    model: str,
    messages: List[Dict[str, str]],
    options: Dict[str, Any],
) -> tuple[List[Dict[str, str]], Dict[str, Any]]:
    opts = dict(options)
    if "qwen3" in model.lower():
        opts["think"] = False
        msgs = [dict(m) for m in messages]
        if msgs and msgs[-1].get("role") == "user" and "/no_think" not in msgs[-1].get("content", ""):
            msgs[-1]["content"] = msgs[-1]["content"] + "\n/no_think"
        return msgs, opts
    return messages, opts


class CouncilOrchestrator:
    """Fluxo padrão: 1 geração + verificação + no máximo 1 reparo (conselho multi-modelo apenas sob /modo conselho)."""

    def __init__(
        self,
        config: ForgeConfig,
        db: BlackboardDB,
        kb: KnowledgeBase,
        evolution: EvolutionEngine,
        client: LocalEngineClient,
    ) -> None:
        self.config = config
        self.db = db
        self.kb = kb
        self.evolution = evolution
        self.client = client
        self.resolver = ModelResolver()

    async def resolve_roles(self) -> ResolvedRoles:
        try:
            avail = await self.client.list_models()
        except Exception:
            avail = []
        return self.resolver.resolve(avail)

    async def run_stream(
        self,
        goal: str,
        strategy: str = "auto",
        math_op: Optional[Dict[str, Any]] = None,
        profile: str = "geral",
        semantic: bool = False,
        selected_model: Optional[str] = None,
        previous: str = "",
    ) -> AsyncIterator[Dict[str, Any]]:
        t_start = time.perf_counter()
        if profile not in PROFILES:
            raise ValueError("Perfil desconhecido")
        explicit_math_op = math_op is not None
        if profile == "geral" and not explicit_math_op and is_cad(goal):
            profile = "cad"
        elif profile == "geral" and not explicit_math_op and is_lean(goal):
            profile = "formal"
        ledger = ProvenanceLedger()
        ledger.record_user_goal(goal)
        plan = ExecutionPlan()
        if not explicit_math_op:
            fp_out = await asyncio.to_thread(try_fast_path, normalize_query_lexically(goal))
            if fp_out is not None and fp_out.subtasks and fp_out.subtasks[0].result:
                for st in fp_out.subtasks:
                    if st.result:
                        t_name = "units" if st.tool.startswith("units") else "math"
                        ledger.record_tool_result(t_name, st.result)
                        plan.precomputed_records.append({
                            "name": t_name, "args": st.args, "result": st.result,
                            "output": {"ok": True, "result": st.result},
                        })
                plan.prompt_evidence_block = (
                    "[FAST-PATH DETERMINÍSTICO VERIFICADO]\n"
                    + json.dumps([r["result"] for r in plan.precomputed_records], ensure_ascii=False)
                )
                plan.recommended_strategy = "single_fast"
            else:
                plan = await asyncio.to_thread(plan_and_precompute, goal, ledger)
                if not plan.precomputed_records:
                    math_op = infer_operation(goal)
        domain = (
            "math"
            if (math_op or any(r["name"] in ("math", "units") for r in plan.precomputed_records))
            else ("code" if plan.has_code_subtask else classify_domain(goal))
        )
        guardrails = await asyncio.to_thread(self.evolution.get_self_correction_guardrails_sync, domain)
        contract = EVIDENCE + PROFILES[profile] + guardrails
        roles = await self.resolve_roles()
        if selected_model and (
            selected_model not in roles.available_models
            or selected_model == roles.embedder
            or "embed" in selected_model.lower()
        ):
            raise ValueError("Selecione um modelo de texto disponível.")

        if not roles.architect and not roles.coder:
            yield {"type": "error", "message": "Nenhum modelo de texto disponível."}
            return

        explicit_arms = ("single_fast", "coder_verified", "tool_agent", "full_council")
        auto_arms = ["single_fast", "coder_verified", "tool_agent"]  # conselho desligado por padrão (F0.4)
        if strategy in explicit_arms:
            chosen_strategy = strategy
        elif plan.recommended_strategy in auto_arms and (len(plan.subtasks) >= 2 or plan.precomputed_records or plan.has_code_subtask):
            chosen_strategy = plan.recommended_strategy
        else:
            chosen_strategy = await asyncio.to_thread(self.evolution.select_arm_sync, domain, auto_arms)

        session_id = await asyncio.to_thread(self.db.create_session_sync, goal, domain, chosen_strategy)
        completed = False
        try:
            yield {"type": "route", "session_id": session_id, "domain": domain, "strategy": chosen_strategy, "roles": roles.to_dict()}

            use_semantic = semantic and bool(self.config.embed_url)
            ctx_bundle, search_mode = await self.kb.search(goal, domain, use_semantic)
            if semantic and not self.config.embed_url:
                search_mode = "FTS5 (defina NOVA_EMBED_URL para vetores ao vivo)"
            yield {"type": "context", "search_mode": search_mode, "profile": profile, **ctx_bundle.to_summary()}

            ledger.record_rag_skills(ctx_bundle.skills)
            if math_op:
                ledger.record_math_payload(math_op)
            if plan.subtasks or plan.precomputed_records:
                yield {"type": "plan", **plan.to_summary()}

            math_result: Optional[Dict[str, Any]] = None
            blocked = ""
            extra_checks: List[CheckResult] = []
            if math_op:
                try:
                    math_result = await asyncio.to_thread(dispatch_math_operation, math_op)
                    ledger.record_tool_result("math_sandbox", math_result)
                    precision = math_result.get("precision_ok")
                    if precision is False:
                        blocked = "Precisão fora da tolerância. Revise o método e os dados."
                        await asyncio.to_thread(self.evolution.record_structural_event_sync, domain, "math_precision", "out_of_tolerance")
                    elif precision is not True:
                        extra_checks.append(CheckResult("math_sandbox", True, "Precisão não aferida", "warning"))
                    else:
                        extra_checks.append(CheckResult("math_sandbox", True, "Cálculo determinístico verificado", "info"))
                    classification = math_result.get("iso_20816_3") or {}
                    if classification.get("classified") is False:
                        missing = ", ".join(classification.get("missing_fields", []))
                        blocked = "Motor sem classificação. " + ("Faltam " + missing if missing else str(classification.get("status")))
                        await asyncio.to_thread(self.evolution.record_structural_event_sync, domain, "math_abstain", str(classification.get("status") or "missing_inputs"))
                    yield {"type": "math", "passed": not blocked, "result": math_result}
                except Exception as exc:
                    blocked = f"Dados ou cálculo inválidos. {exc}"
                    await asyncio.to_thread(self.evolution.record_structural_event_sync, domain, "math_error", type(exc).__name__)
                    yield {"type": "math", "passed": False, "error": str(exc)}
                if blocked:
                    elapsed = (time.perf_counter() - t_start) * 1000
                    await asyncio.to_thread(self.db.finish_session_sync, session_id, "needs_review", blocked, 0.0, elapsed)
                    completed = True
                    yield {"type": "error", "message": blocked}
                    return

            context_block = ctx_bundle.render_prompt_block()
            math_parts: List[str] = []
            if math_result:
                math_parts.append(f"[RESULTADO MATEMÁTICO. Informe limitações.]\n{json.dumps(math_result, ensure_ascii=False)}")
            if plan.prompt_evidence_block:
                math_parts.append(plan.prompt_evidence_block)
                extra_checks.append(CheckResult("math_sandbox", True, f"Planejador pré-executou {len(plan.precomputed_records)} verificação(ões).", "info"))
            math_block = "\n\n".join(math_parts)

            if chosen_strategy == "tool_agent":
                agent_model = selected_model or roles.architect or roles.coder
                assert agent_model is not None
                yield {"type": "agent_start", "role": "tool_agent", "model": agent_model, "cycle": 1}
                final_res: Optional[ChatResult] = None
                used_tools: List[str] = []
                tool_records: List[Dict[str, Any]] = []
                abstained = False
                async for ev in run_tool_loop(
                    self.client, agent_model, goal, self.kb, contract,
                    context_block=context_block, math_block=math_block,
                    max_steps=self.config.max_tool_steps, max_tokens=self.config.coder_max_tokens,
                    ledger=ledger, precomputed_records=plan.precomputed_records,
                ):
                    if ev["type"] == "tool_done":
                        final_res = ev["result"]
                        used_tools = ev["used_tools"]
                        tool_records = ev.get("tool_records") or []
                        abstained = bool(ev.get("abstained"))
                        ledger = ev.get("ledger") or ledger
                    else:
                        yield ev
                assert final_res is not None
                for tn in used_tools:
                    await asyncio.to_thread(self.evolution.record_structural_event_sync, domain, "tool_used", tn)
                turn_checks = list(extra_checks)
                if abstained:
                    await asyncio.to_thread(self.evolution.record_structural_event_sync, domain, "tool_abstain", "missing_or_fabricated_inputs")
                    turn_checks.append(CheckResult("safety_abstention", True, "Abstenção determinística acionada.", "info"))
                elif any(r.get("output", {}).get("ok") and r["name"] == "lean" for r in tool_records):
                    turn_checks.append(CheckResult("lean_formal", True, "Prova formal verificada no kernel Lean 4.", "info"))
                elif any(r.get("output", {}).get("ok") and r["name"] in ("math", "units") for r in tool_records):
                    turn_checks.append(CheckResult("math_sandbox", True, "Saída determinística anexada.", "info"))
                if final_res.truncated:
                    turn_checks.append(CheckResult("completeness_truncated", False, "Resposta truncada pelo limite num_predict."))
                get_intelligence_core().perf.record_telemetry(final_res.model, final_res.tokens_per_sec, final_res.duration_ms)
                mech = verify_response(final_res.content, extra_checks=turn_checks, math_result=math_result, ledger=None if abstained else ledger, execute_safe_python=True, goal=goal)
                await asyncio.to_thread(self.db.add_turn_sync, session_id, 1, "tool_agent", final_res.model, final_res.content, final_res.thinking, {"used_tools": used_tools, "truncated": final_res.truncated}, final_res.duration_ms)
                await asyncio.to_thread(self.db.add_verification_sync, session_id, 1, mech.passed, mech.score, [c.to_dict() for c in mech.checks], mech.feedback)
                yield {"type": "verification", "cycle": 1, **mech.to_dict()}
                best = Candidate(1, final_res.content, final_res.thinking, final_res.model, mech, None, "skipped", [], final_res.truncated)
                total_ms = round((time.perf_counter() - t_start) * 1000.0, 1)
                used_lids = [int(l["lesson_id"]) for l in ctx_bundle.lessons]
                has_contra = best.mech_report.has_contradiction
                needs_review = not best.mech_report.passed or best.truncated or has_contra
                if has_contra:
                    c_codes = [c["code"] for c in (best.mech_report.reconciliation or {}).get("contradictions", [])]
                    await asyncio.to_thread(self.evolution.record_contradiction_sync, domain, c_codes, used_lids)
                for chk in mech.checks:
                    if not chk.passed:
                        await asyncio.to_thread(self.evolution.record_structural_event_sync, domain, "check_failed", chk.kind)
                reward = 0.0 if needs_review else self.evolution.compute_reward(best.mech_report.score, None, total_ms, has_contradiction=has_contra)
                await asyncio.to_thread(self.evolution.record_outcome_sync, domain, chosen_strategy, reward)
                await asyncio.to_thread(self.db.finish_session_sync, session_id, "needs_review" if needs_review else "completed", best.content, best.combined_score, total_ms)
                completed = True
                yield {
                    "type": "done", "session_id": session_id, "domain": domain, "strategy": chosen_strategy,
                    "selected_cycle": 1, "combined_score": best.combined_score, "mechanical_passed": best.mech_report.passed,
                    "verification_level": best.mech_report.verification_level, "has_contradiction": has_contra,
                    "provenance": ledger.to_summary(), "reconciliation": best.mech_report.reconciliation,
                    "truncated": best.truncated, "needs_review": needs_review, "independent_model": False,
                    "critic_score": None, "critic_verdict": None, "used_tools": used_tools, "reward": reward,
                    "total_ms": total_ms, "used_lesson_ids": used_lids, "final_answer": best.content,
                }
                return

            plan_text = ""
            if chosen_strategy == "full_council" and roles.architect:
                yield {"type": "agent_start", "role": "architect", "model": roles.architect, "cycle": 0}
                arch_msgs, arch_opts = _prepare_chat_turn(
                    roles.architect,
                    [{"role": "system", "content": ARCHITECT_PROMPT + contract}, {"role": "user", "content": f"{context_block}\n\n{math_block}\n\nMissão:\n{goal}".strip()}],
                    {"num_predict": self.config.architect_max_tokens, "temperature": 0.3},
                )
                arch_res: Optional[ChatResult] = None
                async for ev in self.client.chat_stream(roles.architect, arch_msgs, options=arch_opts):
                    if ev["type"] in ("token", "thinking"):
                        yield {"type": ev["type"], "role": "architect", "text": ev["text"]}
                    elif ev["type"] == "done":
                        arch_res = ev["result"]
                assert arch_res is not None
                plan_text = arch_res.content
                await asyncio.to_thread(self.db.add_turn_sync, session_id, 0, "architect", arch_res.model, arch_res.content, arch_res.thinking, {"tok_per_sec": arch_res.tokens_per_sec}, arch_res.duration_ms)
                yield {"type": "agent_done", "role": "architect", "model": arch_res.model, "duration_ms": arch_res.duration_ms, "tokens_per_sec": arch_res.tokens_per_sec}

            producer_role = "architect" if chosen_strategy == "single_fast" else "coder"
            producer_model = selected_model or roles.model_for(producer_role) or roles.architect or roles.coder
            assert producer_model is not None

            candidates: List[Candidate] = []
            had_initial_error = False
            last_feedback = ""
            prev_content = ""
            # Fluxo padrão F0.4: 1 geração + verificação + no máximo 1 reparo (max_cycles <= 2)
            needs_strict_gate = (
                chosen_strategy != "single_fast"
                or profile == "formal"
                or math_result is not None
                or bool(plan.precomputed_records)
                or plan.has_code_subtask
                or plan.has_research_subtask
            )
            max_cycles = max(1, min(self.config.max_repair_cycles, 2)) if needs_strict_gate else 1

            base_parts = [p for p in (
                ("[CONTEXTO DA ÚLTIMA TROCA]\n" + previous[-1100:]) if previous else "",
                context_block,
                math_block,
                (f"[PLANO DO ARQUITETO]\n{plan_text}") if plan_text else "",
                f"[MISSÃO]\n{goal}",
            ) if p]
            base_user_msg = "\n\n".join(base_parts)

            for cycle in range(1, max_cycles + 1):
                yield {"type": "cycle", "cycle": cycle, "max_cycles": max_cycles}
                yield {"type": "agent_start", "role": producer_role, "model": producer_model, "cycle": cycle}

                use_coder_sys = chosen_strategy in ("coder_verified", "full_council") or domain in ("code", "web") or plan.has_code_subtask
                prod_msgs: List[Dict[str, str]] = [
                    {"role": "system", "content": (CODER_PROMPT if use_coder_sys else DIRECT_ASSISTANT_PROMPT) + contract},
                    {"role": "user", "content": base_user_msg},
                ]
                if cycle >= 2 and prev_content and last_feedback:
                    prod_msgs.append({"role": "assistant", "content": prev_content[:2400]})
                    prod_msgs.append({"role": "user", "content": f"Corrija exatamente estes problemas e entregue DIRETAMENTE a resposta final limpa:\n{last_feedback}"})

                prod_msgs_run, prod_opts = _prepare_chat_turn(producer_model, prod_msgs, {"num_predict": self.config.coder_max_tokens, "temperature": 0.2})
                prod_res: Optional[ChatResult] = None
                async for ev in self.client.chat_stream(producer_model, prod_msgs_run, options=prod_opts):
                    if ev["type"] in ("token", "thinking"):
                        yield {"type": ev["type"], "role": producer_role, "text": ev["text"]}
                    elif ev["type"] == "done":
                        prod_res = ev["result"]
                assert prod_res is not None
                prev_content = prod_res.content

                await asyncio.to_thread(self.db.add_turn_sync, session_id, cycle, producer_role, prod_res.model, prod_res.content, prod_res.thinking, {"tok_per_sec": prod_res.tokens_per_sec, "truncated": prod_res.truncated}, prod_res.duration_ms)
                yield {"type": "agent_done", "role": producer_role, "model": prod_res.model, "duration_ms": prod_res.duration_ms, "tokens_per_sec": prod_res.tokens_per_sec, "truncated": prod_res.truncated}

                get_intelligence_core().perf.record_telemetry(prod_res.model, prod_res.tokens_per_sec, prod_res.duration_ms)
                turn_checks = list(extra_checks)
                if prod_res.truncated:
                    turn_checks.append(CheckResult("completeness_truncated", False, "Resposta truncada pelo limite num_predict."))
                mech = verify_response(prod_res.content, extra_checks=turn_checks, math_result=math_result, ledger=ledger, execute_safe_python=True, goal=goal)
                await asyncio.to_thread(self.db.add_verification_sync, session_id, cycle, mech.passed, mech.score, [c.to_dict() for c in mech.checks], mech.feedback)
                yield {"type": "verification", "cycle": cycle, **mech.to_dict()}

                if not mech.passed:
                    had_initial_error = True
                    for chk in mech.checks:
                        if not chk.passed:
                            await asyncio.to_thread(self.evolution.record_structural_event_sync, domain, "check_failed", chk.kind)
                    candidates.append(Candidate(cycle, prod_res.content, prod_res.thinking, prod_res.model, mech, None, "revise", [mech.feedback], prod_res.truncated))
                    last_feedback = mech.feedback
                    continue

                critic_score: Optional[float] = None
                critic_verdict = "skipped"
                critic_issues: List[str] = []
                critic_lesson_title, critic_lesson = "", ""

                if chosen_strategy == "full_council" and roles.critic:
                    yield {"type": "agent_start", "role": "critic", "model": roles.critic, "cycle": cycle}
                    critic_msgs = [
                        {"role": "system", "content": EVIDENCE + PROFILES[profile] + " " + CRITIC_PROMPT},
                        {"role": "user", "content": f"Missão: {goal}\nVerificação: PASSOU\n{math_block}\nFontes: {[s['title'] for s in ctx_bundle.skills]}\nResposta:\n{prod_res.content}"},
                    ]
                    is_reasoning = any(k in roles.critic.lower() for k in ("r1", "qwen3", "qwq"))
                    crit_res: Optional[ChatResult] = None
                    async for ev in self.client.chat_stream(roles.critic, critic_msgs, options={"num_predict": self.config.critic_max_tokens, "temperature": 0.1}, fmt=None if is_reasoning else CRITIC_JSON_SCHEMA):
                        if ev["type"] in ("token", "thinking"):
                            yield {"type": ev["type"], "role": "critic", "text": ev["text"]}
                        elif ev["type"] == "done":
                            crit_res = ev["result"]
                    assert crit_res is not None
                    parsed = parse_critic_json(crit_res.content)
                    critic_verdict, critic_score = parsed["verdict"], float(parsed["score"])
                    critic_issues = list(parsed["issues"])
                    critic_lesson_title, critic_lesson = parsed["lesson_title"], parsed["lesson"]
                    await asyncio.to_thread(self.db.add_turn_sync, session_id, cycle, "critic", crit_res.model, crit_res.content, crit_res.thinking, {"parsed": parsed}, crit_res.duration_ms)
                    yield {"type": "agent_done", "role": "critic", "model": crit_res.model, "duration_ms": crit_res.duration_ms, "tokens_per_sec": crit_res.tokens_per_sec, "verdict": critic_verdict, "score": critic_score, "issues": critic_issues}

                candidates.append(Candidate(cycle, prod_res.content, prod_res.thinking, prod_res.model, mech, critic_score, critic_verdict, critic_issues, prod_res.truncated))
                if critic_verdict == "skipped":
                    break
                if critic_verdict == "approve":
                    if not self.db.retain_text:
                        await asyncio.to_thread(self.evolution.record_structural_event_sync, domain, "critic_outcome", "approved_after_repair" if had_initial_error else "approved_first_try")
                        break
                    if had_initial_error and mech.passed:
                        l_text = critic_lesson or (f"Evitar falha recorrente: {last_feedback}" if last_feedback else "")
                        if l_text:
                            proposed = await asyncio.to_thread(self.evolution.propose_lesson_sync, domain, critic_lesson_title or f"Correção em {domain}", goal[:120], l_text, session_id, True, "verified")
                            if proposed:
                                yield {"type": "lesson_proposed", "lesson": proposed}
                    elif critic_lesson and mech.passed:
                        proposed = await asyncio.to_thread(self.evolution.propose_lesson_sync, domain, critic_lesson_title or f"Candidata em {domain}", goal[:120], critic_lesson, session_id, True, "candidate")
                        if proposed:
                            yield {"type": "lesson_proposed", "lesson": proposed}
                    break
                had_initial_error = True
                await asyncio.to_thread(self.evolution.record_structural_event_sync, domain, "critic_outcome", "revise")
                last_feedback = "; ".join(critic_issues) if critic_issues else "Refine precisão técnica."

            best = max(candidates, key=lambda c: (not c.mech_report.has_contradiction, c.mech_report.passed, c.critic_verdict == "approve", c.combined_score))
            # Reparo determinístico por span (<1 ms) se o verificador por afirmação detectou contradição/hedge
            # Uma correção posterior não apaga uma contradição já enviada no stream.
            original_report = best.mech_report
            if best.mech_report.has_contradiction and ledger.entries:
                claim_rep = audit_claims(best.content, ledger)
                if claim_rep.repaired_text and claim_rep.repaired_text != best.content:
                    repaired_mech = verify_response(
                        claim_rep.repaired_text,
                        extra_checks=extra_checks,
                        math_result=math_result,
                        ledger=ledger,
                        execute_safe_python=True,
                        goal=goal,
                    )
                    if repaired_mech.passed and not repaired_mech.has_contradiction:
                        best = Candidate(
                            best.cycle,
                            claim_rep.repaired_text,
                            best.thinking,
                            best.model,
                            repaired_mech,
                            best.critic_score,
                            best.critic_verdict,
                            best.critic_issues,
                            best.truncated,
                        )
            total_ms = round((time.perf_counter() - t_start) * 1000.0, 1)
            used_lids = [int(l["lesson_id"]) for l in ctx_bundle.lessons]
            has_contra = original_report.has_contradiction
            if has_contra:
                c_codes = [c["code"] for c in (original_report.reconciliation or {}).get("contradictions", [])]
                await asyncio.to_thread(self.evolution.record_contradiction_sync, domain, c_codes, used_lids)
            needs_review = not best.mech_report.passed or best.critic_verdict == "revise" or best.truncated or has_contra
            reward_critic = best.critic_score if best.critic_verdict != "skipped" else None
            reward = 0.0 if needs_review else self.evolution.compute_reward(best.mech_report.score, reward_critic, total_ms, has_contradiction=has_contra)
            await asyncio.to_thread(self.evolution.record_outcome_sync, domain, chosen_strategy, reward)
            await asyncio.to_thread(self.db.finish_session_sync, session_id, "needs_review" if needs_review else "completed", best.content, best.combined_score, total_ms)
            completed = True
            if not has_contra and best.mech_report.passed and best.critic_verdict == "approve" and best.combined_score >= 0.75:
                for lid in used_lids:
                    await asyncio.to_thread(self.db.update_lesson_feedback_sync, lid, True)
            elif not best.mech_report.passed and not has_contra:
                for lid in used_lids:
                    await asyncio.to_thread(self.db.update_lesson_feedback_sync, lid, False)

            yield {
                "type": "done", "session_id": session_id, "domain": domain, "strategy": chosen_strategy,
                "selected_cycle": best.cycle, "combined_score": best.combined_score, "mechanical_passed": best.mech_report.passed,
                "verification_level": best.mech_report.verification_level, "has_contradiction": has_contra,
                "provenance": ledger.to_summary(), "reconciliation": best.mech_report.reconciliation,
                "truncated": best.truncated, "needs_review": needs_review,
                "independent_model": best.critic_verdict != "skipped" and best.mech_report.passed and roles.critic != best.model,
                "critic_score": best.critic_score if chosen_strategy == "full_council" and best.mech_report.passed else None,
                "critic_verdict": best.critic_verdict if chosen_strategy == "full_council" and best.mech_report.passed else None,
                "reward": reward, "total_ms": total_ms, "used_lesson_ids": used_lids, "final_answer": best.content,
            }
        except BaseException:
            if not completed:
                try:
                    await asyncio.to_thread(self.db.finish_session_sync, session_id, "aborted", "", 0.0, round((time.perf_counter() - t_start) * 1000.0, 1))
                except Exception:
                    pass
            raise

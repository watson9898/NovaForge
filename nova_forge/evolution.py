"""Motor de Auto-Aprimoramento Real: Bandit UCB1 sem viés, telemetria estrutural sem texto e Promotion Gate."""

from __future__ import annotations

import math
import re
from pathlib import Path
from typing import Any, Dict, List, Optional

from .blackboard import BlackboardDB
from .config import ForgeConfig

ALL_ARMS = ("single_fast", "coder_verified", "tool_agent", "full_council")
DEFAULT_AUTO_ARMS = ("single_fast", "coder_verified", "tool_agent")
SAFE_SLUG_RE = re.compile(r"[^a-z0-9-]+")


def _safe_slug(title: str) -> str:
    s = SAFE_SLUG_RE.sub("-", title.lower().strip()).strip("-")
    return (s[:48] or "learned-skill").strip("-")


def _token_set(text: str) -> set[str]:
    return {t for t in re.findall(r"[a-zA-Z0-9_]{3,}", text.lower())}


def _jaccard(a: str, b: str) -> float:
    sa, sb = _token_set(a), _token_set(b)
    if not sa or not sb:
        return 0.0
    return len(sa & sb) / float(len(sa | sb))


class EvolutionEngine:
    """Aprende qual estratégia rende melhor por domínio (UCB1) sem viesar braços sem crítico."""

    def __init__(self, db: BlackboardDB, config: ForgeConfig) -> None:
        self.db = db
        self.config = config

    def select_arm_sync(self, domain: str, valid_arms: Optional[List[str]] = None) -> str:
        """Seleciona estratégia via UCB1 (conselho multi-candidato fica desligado por padrão; só via /modo conselho)."""
        arms = [a for a in (valid_arms or list(DEFAULT_AUTO_ARMS)) if a in ALL_ARMS]
        if not arms:
            return "single_fast"
        if len(arms) == 1:
            return arms[0]

        stats = {row["arm"]: row for row in self.db.get_bandit_stats_sync(domain)}
        total_pulls = sum(int(stats[a]["pulls"]) for a in arms if a in stats)

        if total_pulls == 0:
            if domain in ("code", "web") and "coder_verified" in arms:
                return "coder_verified"
            if domain in ("math", "architecture") and "tool_agent" in arms:
                return "tool_agent"
            return arms[0]

        for a in arms:
            if a not in stats or int(stats[a]["pulls"]) == 0:
                return a

        best_arm = arms[0]
        best_ucb = -1.0
        for a in arms:
            row = stats[a]
            auto_pulls = int(row.get("auto_pulls") or 0)
            auto_reward = float(row.get("auto_reward") or 0.0)
            human_up = int(row.get("human_up") or 0)
            human_down = int(row.get("human_down") or 0)
            human_n = human_up + human_down

            # Se veio de linha legada sem decomposição, usa total_reward/pulls
            if auto_pulls == 0 and human_n == 0:
                pulls = int(row["pulls"])
                mean = float(row["total_reward"]) / float(pulls)
            else:
                pulls = max(1, auto_pulls + human_n)
                auto_mean = (auto_reward / auto_pulls) if auto_pulls > 0 else 0.5
                # Posterior Beta(1,1) para avaliações humanas (evita ruído com n=1)
                human_mean = (human_up + 1.0) / (human_n + 2.0)
                if human_n > 0 and auto_pulls > 0:
                    w_h = min(0.65, human_n / (human_n + 2.0))
                    mean = (1.0 - w_h) * auto_mean + w_h * human_mean
                elif human_n > 0:
                    mean = human_mean
                else:
                    mean = auto_mean

            bonus = math.sqrt(2.0 * math.log(total_pulls + 1.0) / float(pulls))
            ucb = mean + 0.35 * bonus
            if ucb > best_ucb:
                best_ucb = ucb
                best_arm = a
        return best_arm

    def compute_reward(
        self,
        mechanical_score: float,
        critic_score: Optional[float],
        duration_ms: float,
        *,
        has_contradiction: bool = False,
    ) -> float:
        """Recompensa normalizada sobre sinais presentes — ZERO absoluto quando há qualquer contradição!"""
        if has_contradiction:
            return 0.0
        speed_score = max(0.0, min(1.0, 1.0 - (duration_ms / 90_000.0)))
        weights = [("mech", 0.55, max(0.0, min(1.0, float(mechanical_score))))]
        if critic_score is not None:
            weights.append(("critic", 0.30, max(0.0, min(1.0, float(critic_score)))))
        weights.append(("speed", 0.15, speed_score))
        w_sum = sum(w for _, w, _ in weights)
        return round(sum(w * val for _, w, val in weights) / w_sum, 4)

    def record_contradiction_sync(
        self,
        domain: str,
        contradiction_codes: List[str],
        used_lesson_ids: Optional[List[int]] = None,
    ) -> None:
        """Registra contradições anonimizadas e penaliza lições ativas durante resposta contraditória."""
        for code in contradiction_codes or ["unspecified_contradiction"]:
            self.db.record_structural_metric_sync(domain, "contradiction", code)
        for lid in used_lesson_ids or []:
            self.db.update_lesson_feedback_sync(int(lid), helpful=False)

    def get_self_correction_guardrails_sync(self, domain: str) -> str:
        """Converte padrões recorrentes anonimizados em guardrails preventivos (aprendizado autocorretivo sem texto pessoal)."""
        rows = [
            r for r in self.db.get_structural_metrics_sync(limit=40)
            if r.get("domain") == domain and int(r.get("count") or 0) >= 1
        ]
        if not rows:
            return ""
        rules: List[str] = []
        seen_codes = {(r["event_kind"], r["code"]) for r in rows}
        if any(c in seen_codes for c in (("contradiction", "numeric_contradiction"), ("contradiction", "unit_or_sign_contradiction"))):
            rules.append("copie com precisão os números calculados e suas unidades SI (sem inverter sinal nem trocar prefixo k/m/M)")
        if ("contradiction", "stability_contradiction") in seen_codes:
            rules.append("confira o booleano bibo_stable antes de afirmar estabilidade ou instabilidade")
        if ("contradiction", "dimensional_verdict_contradiction") in seen_codes:
            rules.append("respeite exatamente o booleano compatible da análise dimensional")
        if ("contradiction", "unclassified_safety_contradiction") in seen_codes or ("tool_abstain", "missing_or_fabricated_inputs") in seen_codes:
            rules.append("jamais emita Zona ISO ou recomendação operacional quando faltarem medições")
        if ("contradiction", "fabricated_citation_page") in seen_codes:
            rules.append("cite apenas páginas PDF explicitamente presentes nos trechos recuperados do contexto")
        if ("check_failed", "sandbox_exec") in seen_codes or ("check_failed", "acceptance_tests") in seen_codes:
            rules.append("lance exatamente a exceção pedida (ex.: raise ValueError, nunca assert) e valide casos extremos no código Python")
        if not rules:
            return ""
        return " [AUTOCORREÇÃO ATIVA (" + domain + "): " + "; ".join(rules[:3]) + ".]"

    def record_outcome_sync(self, domain: str, arm: str, reward: float) -> None:
        self.db.record_bandit_reward_sync(domain, arm, reward, source="auto")

    def record_structural_event_sync(self, domain: str, event_kind: str, code: str) -> None:
        """Registra padrão estrutural anonimizado (zero texto de usuário), ativo mesmo com retain_text=False."""
        self.db.record_structural_metric_sync(domain, event_kind, code)

    def propose_lesson_sync(
        self,
        domain: str,
        title: str,
        pattern: str,
        lesson: str,
        source_session_id: str,
        verified_by_gate: bool,
        initial_status: str = "verified",
    ) -> Optional[Dict[str, Any]]:
        """Promotion Gate com deduplicação e bloqueio de ressurreição de lições deprecadas."""
        clean_title = title.strip()[:90]
        clean_lesson = lesson.strip()[:360]
        clean_pattern = pattern.strip()[:140]
        if len(clean_lesson) < 18 or not verified_by_gate:
            return None

        existing = self.db.search_lessons_fts_sync(
            f"{clean_title} {clean_lesson}", domain=domain, limit=8, include_all_statuses=True
        )
        for item in existing:
            if _jaccard(clean_lesson, str(item["lesson"])) >= 0.65:
                if item.get("status") == "deprecated":
                    return None
                return self.db.update_lesson_feedback_sync(int(item["lesson_id"]), helpful=True)

        status = initial_status if initial_status in ("candidate", "verified") else "candidate"
        conf = 0.72 if status == "verified" else 0.55
        lid = self.db.insert_lesson_sync(
            domain=domain,
            title=clean_title,
            pattern=clean_pattern,
            lesson=clean_lesson,
            status=status,
            confidence=conf,
            source_session_id=source_session_id,
        )
        return {
            "lesson_id": lid,
            "domain": domain,
            "title": clean_title,
            "lesson": clean_lesson,
            "status": status,
            "confidence": conf,
        }

    def record_approved_lesson_sync(self, domain: str, title: str, rule: str) -> Optional[Dict[str, Any]]:
        """Fluxo explícito opt-in (/aprender): usuário revisa e aprova a regra antes de salvar."""
        return self.propose_lesson_sync(
            domain=domain,
            title=title,
            pattern="user_approved",
            lesson=rule,
            source_session_id="manual",
            verified_by_gate=True,
            initial_status="verified",
        )

    def apply_session_feedback_sync(
        self,
        session_id: str,
        helpful: bool,
        used_lesson_ids: Optional[List[int]] = None,
    ) -> Optional[Dict[str, Any]]:
        session = self.db.set_user_feedback_sync(session_id, 1 if helpful else -1)
        if not session:
            return None
        self.db.record_bandit_reward_sync(
            session["domain"],
            session["strategy"],
            1.0 if helpful else 0.05,
            source="human",
        )
        for lid in used_lesson_ids or []:
            updated = self.db.update_lesson_feedback_sync(int(lid), helpful=helpful)
            if updated and self._eligible_for_skill_promotion(updated):
                self.promote_lesson_to_skill_sync(int(lid))
        return session

    @staticmethod
    def _eligible_for_skill_promotion(lesson_row: Dict[str, Any]) -> bool:
        if lesson_row.get("status") == "promoted":
            return False
        h_ok = int(lesson_row.get("helpful_count", 0))
        h_bad = int(lesson_row.get("harmful_count", 0))
        total = h_ok + h_bad
        if h_ok < 3 or total == 0:
            return False
        return (h_ok / float(total)) >= 0.85

    def promote_lesson_to_skill_sync(self, lesson_id: int) -> Optional[Dict[str, Any]]:
        """Promove uma lição comprovada para arquivo .md seguro em learned/ (anti path-traversal)."""
        row = self.db.get_lesson_sync(int(lesson_id))
        if not row:
            return None
        learned_root = self.config.learned_skills_dir.resolve()
        learned_root.mkdir(parents=True, exist_ok=True)
        slug = f"{lesson_id:04d}-{_safe_slug(str(row['title']))}.md"
        target = (learned_root / slug).resolve()
        target.relative_to(learned_root)

        md_content = (
            f"# {row['title']}\n\n"
            f"- **Domínio:** `{row['domain']}`\n"
            f"- **Confiança:** `{row['confidence']}` (útil: {row['helpful_count']}, falhas: {row['harmful_count']})\n"
            f"- **Contexto:** {row['pattern']}\n\n"
            f"## Regra Validada\n\n{row['lesson']}\n"
        )
        target.write_text(md_content, encoding="utf-8")
        return self.db.set_lesson_status_sync(int(lesson_id), status="promoted", skill_path=str(target))

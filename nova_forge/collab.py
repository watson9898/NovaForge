"""Coordenador colaborativo de IAs locais (handoff automático por especialidade).

Em GPUs de 4 GB VRAM (ex.: GTX 1650), inicia direto na melhor IA geral disponível
e, conforme o pedido da conversa, a IA ativa recomenda e passa o turno automaticamente
para a IA especialista (código, lógica/matemática, escrita/visão ou geral).
"""

from __future__ import annotations

from dataclasses import dataclass
import re
from typing import Dict, List, Optional, Sequence, Tuple

from .domain_router import classify_domain
from .intelligence import PerformancePredictor

# Ordem de preferência por especialidade calibrada por medição real na GTX 1650 (4 GB VRAM):
# Modelos <= 2,0 GB rodam 100% na GPU (> 50 tok/s); modelos 2,5-3,4 GB ficam como fallback sob demanda.
SPECIALIST_PREFERENCES: Dict[str, Tuple[str, ...]] = {
    "geral": (
        "qwen2.5:3b",
        "qwen2.5-3b-instruct",
        "qwen2.5-fast",
        "qwen3.5:4b",
        "phi4-mini",
        "gemma3:4b",
    ),
    "codigo": (
        "qwen2.5-coder:3b",
        "qwen2.5:3b",
        "qwen3.5:4b",
        "phi4-mini",
    ),
    "logica": (
        "qwen2.5:3b",
        "phi4-mini",
        "qwen3.5:4b",
    ),
    "escrita": (
        "qwen2.5:3b",
        "gemma3:4b",
        "qwen3.5:4b",
    ),
}

SPECIALTY_LABELS: Dict[str, str] = {
    "geral": "raciocínio geral e português",
    "codigo": "geração e revisão de código",
    "logica": "lógica, cálculo e engenharia",
    "escrita": "redação natural, resumo e visão",
}

_CODE_CUE_RE = re.compile(
    r"\b(?:python|javascript|typescript|sql|bash|powershell|html|css|c\+\+|rust|golang|"
    r"c[oó]digo|script|refator\w*|dockerfile|git\s+(?:commit|merge|rebase)|"
    r"implemente\s+um|escreva\s+uma?\s+(?:fun[cç][aã]o|script|classe)|debug\w*|unittest|pytest)\b",
    re.IGNORECASE,
)
_LOGIC_CUE_RE = re.compile(
    r"\b(?:calcule|converta|equa[cç][aã]o|integral|derivada|matriz|determinante|incerteza|gum|"
    r"iso\s*20816|vibra[cç][aã]o|viga|bibo|laplace|pot[eê]ncia|corrente|resistor|ohm|rpm|hz|kwh|kw|pa|bar|psi)\b",
    re.IGNORECASE,
)
_WRITING_CUE_RE = re.compile(
    r"\b(?:redija|reescreva|resuma|resumo|e-?mail|carta|artigo|relat[oó]rio|texto|"
    r"imagem|foto|descreva\s+a\s+imagem|traduza|melhore\s+o\s+texto|copy|roteiro)\b",
    re.IGNORECASE,
)


@dataclass
class HandoffDecision:
    from_model: Optional[str]
    to_model: str
    specialty: str
    reason: str
    switched: bool


def _is_generative(name: str) -> bool:
    low = name.lower()
    return not any(k in low for k in ("embed", "bge-", "rerank"))


def filter_vram_safe_models(models: Sequence[object], ram_available_mb: float, vram_free_mb: float = 0.0) -> List[str]:
    """Filtra apenas modelos generativos que cabem confortavelmente na GPU/RAM (evita modelos 7B/8B lentos em 4 GB)."""
    gen = [m for m in models if _is_generative(getattr(m, "name", str(m)))]
    if not gen:
        return []
    has_size = all(hasattr(m, "size_bytes") for m in gen)
    if not has_size:
        return [str(getattr(m, "name", m)) for m in gen]

    fits = gen
    if vram_free_mb >= 1024:
        vram_fits = [m for m in gen if (m.size_bytes / 2**20) * 1.18 + 420 <= vram_free_mb]
        if vram_fits:
            fits = vram_fits
    elif ram_available_mb > 0:
        ram_fits = [m for m in gen if (m.size_bytes / 2**20) * 1.15 + 1200 < ram_available_mb]
        if ram_fits:
            fits = ram_fits

    non_think = [m for m in fits if not PerformancePredictor.is_heavy_thinking_model(m.name)]
    if non_think:
        fits = non_think
    return [m.name for m in fits]


def _match_preference(prefs: Sequence[str], pool: Sequence[str]) -> Optional[str]:
    for pref in prefs:
        low_p = pref.lower()
        for cand in pool:
            if cand.lower() == low_p or cand.lower().startswith(low_p):
                return cand
    return pool[0] if pool else None


def infer_specialty(prompt: str) -> str:
    """Detecta a especialidade mais adequada para a mensagem atual."""
    if _CODE_CUE_RE.search(prompt):
        return "codigo"
    if _LOGIC_CUE_RE.search(prompt):
        return "logica"
    if _WRITING_CUE_RE.search(prompt):
        return "escrita"
    dom = classify_domain(prompt)
    if dom == "code":
        return "codigo"
    if dom == "math":
        return "logica"
    return "geral"


def choose_best_startup_model(available_pool: Sequence[str]) -> Optional[str]:
    """Escolhe automaticamente a melhor IA geral para iniciar o terminal sem menu de escolha."""
    return _match_preference(SPECIALIST_PREFERENCES["geral"], available_pool)


def select_specialist_model(
    prompt: str,
    current_model: Optional[str],
    available_pool: Sequence[str],
    *,
    avoid_vram_pingpong: bool = True,
) -> Optional[HandoffDecision]:
    """A IA ativa analisa o pedido e recomenda/passa o turno para a especialista ideal (com histerese de VRAM)."""
    if not available_pool:
        return None
    specialty = infer_specialty(prompt)
    target = _match_preference(SPECIALIST_PREFERENCES.get(specialty, SPECIALIST_PREFERENCES["geral"]), available_pool)
    if not target:
        return None

    # Histerese de VRAM (parecer crítico): em tarefas de cálculo/lógica onde Python resolve 100% da conta,
    # se já há um modelo geral/lógico quente na VRAM, evita swap desnecessário para preservar o KV cache.
    if (
        avoid_vram_pingpong
        and specialty == "logica"
        and current_model
        and current_model in available_pool
        and any(current_model.lower().startswith(p) for p in ("qwen3.5:4b", "qwen2.5:3b", "phi4-mini"))
    ):
        target = current_model

    switched = bool(current_model and target != current_model)
    reason = SPECIALTY_LABELS.get(specialty, "uso geral")
    return HandoffDecision(
        from_model=current_model,
        to_model=target,
        specialty=specialty,
        reason=reason,
        switched=switched,
    )

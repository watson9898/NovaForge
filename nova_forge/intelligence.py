"""Pré-filtro neural leve e preditor de latência local em NumPy (sem dados pessoais)."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import math
from pathlib import Path
import random
import re
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

try:
    import numpy as np
except ImportError:
    np = None  # type: ignore[assignment]

from .config import local_data
from .domain_router import normalize

INTENT_CLASSES: Tuple[str, ...] = (
    "unit_conversion", "dimensional_check", "uncertainty_gum", "engineering_calc",
    "safety_diagnostic", "code_generation", "academic_research", "compound_multi_task",
)
TOOL_LABELS: Tuple[str, ...] = (
    "units_convert", "units_check", "math_eval_calc", "math_uncertainty",
    "math_engineering", "math_motor_safety", "code_acceptance", "kb_citations",
)
HASH_DIM, STRUCT_DIM = 1536, 16
FEAT_DIM = HASH_DIM + STRUCT_DIM


def _stable_hash(token: str) -> Tuple[int, float]:
    val = int.from_bytes(hashlib.blake2b(token.encode("utf-8"), digest_size=4).digest(), "little")
    return val % HASH_DIM, (1.0 if ((val >> 31) & 1) == 0 else -1.0)


_MISSING_DATA_CUE_RE = re.compile(
    r"\b(?:"
    r"carga\s+desconhecida|resistencia\s+desconhecida|parametro\s+desconhecido|valor\s+desconhecido|"
    r"nao\s+tenho\s+(?:o|a|os|as)|nao\s+anotei|nao\s+sei\s+(?:o|a|os|as|qual|se)|"
    r"sem\s+(?:saber|informar|outros\s+dados|as\s+incertezas|incerteza|os\s+dados|resistencia|material|perfil|medicao)|"
    r"esqueci\s+de\s+(?:colar|informar|anotar|passar|enviar)|"
    r"faltando\s+(?:dados|parametros|medicao)|"
    r"unknown\s+(?:load|resistance|material|parameter)|without\s+(?:knowing|the\s+resistance|uncertainties|data)|"
    r"forgot\s+to\s+(?:paste|include|provide)"
    r")\b",
    re.IGNORECASE,
)


def has_explicit_missing_data_cue(raw_text: str) -> bool:
    """Detecta ausência explícita de parâmetros físicos/metrológicos indispensáveis (abstenção honesta)."""
    return bool(_MISSING_DATA_CUE_RE.search(normalize(raw_text)))


def extract_structural_signals(raw_text: str) -> List[float]:
    low = normalize(raw_text)
    sentences = [s.strip() for s in re.split(r"(?<=[.?!;])\s+(?=[A-ZÁÉÍÓÚÂÊÔÃÕÇ0-9])|\n+", raw_text.strip()) if len(s.strip()) >= 4]
    has_conv = bool(re.search(r"\b\d+(?:[.,]\d+)?\s*(?:rpm|hz|kw|w|mw|v|kv|mv|a|ma|ohm|degc|k|mm|cm|m|pa|mpa|bar|psi|uf|mh)\s+(?:para|em|to)\s+[a-zA-Z°]+", raw_text, re.IGNORECASE))
    has_dim_q = any(k in low for k in ("mesma dimensao", "homogeneidade", "dimensional", "compativel", "incompativel", "unidades equivalentes"))
    has_unc = any(k in low for k in ("incerteza", "gum", "desvio-padrao", "desvio padrao", "propagacao", "monte carlo", "u_"))
    has_calc = any(k in low for k in ("calcule", "integral", "derivada", "laplace", "bode", "margem de fase", "viga", "flecha", "determinante", "circuito", "fator de potencia", "quanto e")) or bool(re.search(r"\d\s*[*+/^-]\s*\d", raw_text))
    has_motor = any(k in low for k in ("iso 20816", "iso20816", "vibracao", "zona a", "zona b", "zona c", "classifique a vibracao", "operar continuamente", "motor"))
    has_rms = bool(re.search(r"\d+(?:[.,]\d+)?\s*mm/s", low))
    has_kw = bool(re.search(r"\d+(?:[.,]\d+)?\s*kw\b", low))
    has_sup = any(k in low for k in ("rigido", "rigida", "rigid", "flexivel", "flexible"))
    missing_iso = has_motor and any(k in low for k in ("vibracao", "iso", "classifique", "operar", "zona")) and not (has_rms and has_kw and has_sup)
    missing_elec = (
        ("circuito" in low or "corrente" in low) and any(k in low for k in ("sem resistencia", "sem informar", "apenas a tensao"))
    ) or has_explicit_missing_data_cue(raw_text)
    has_code = any(k in low for k in ("funcao python", "script python", "em python", "def ", "valueerror", "typeerror", "implemente", "codigo python"))
    has_res = any(k in low for k in ("biblioteca", "academica", "artigo", "pagina", "citacao", "fontes locais", "pesquise", "literatura"))
    multi_cl = (len(sentences) >= 2) or any(c in low for c in (" e verifique ", " e diga ", " e escreva ", " alem disso "))
    active_doms = sum([has_conv, has_dim_q, has_unc, has_calc, has_motor, has_code, has_res])
    flags = [has_conv, has_dim_q, has_unc, has_calc, has_motor, has_rms, has_kw, has_sup, missing_iso, missing_elec, has_code, has_res, multi_cl, multi_cl and active_doms >= 2]
    return [1.0 if f else 0.0 for f in flags] + [min(1.0, active_doms / 3.0), min(1.0, len(sentences) / 4.0)]


def featurize_text(raw_text: str) -> Any:
    vec = [0.0] * FEAT_DIM
    words = re.findall(r"[a-z0-9_]+", normalize(raw_text))
    for w in words:
        tok = "<NUM>" if w.isdigit() else w
        idx, sgn = _stable_hash("w:" + tok)
        vec[idx] += sgn
        for k in range(max(0, len(tok) - 3)):
            c_idx, c_sgn = _stable_hash("c:" + tok[k : k + 4])
            vec[c_idx] += 0.35 * c_sgn
    for i in range(len(words) - 1):
        w1, w2 = ("<NUM>" if words[i].isdigit() else words[i]), ("<NUM>" if words[i + 1].isdigit() else words[i + 1])
        idx, sgn = _stable_hash(f"b:{w1}_{w2}")
        vec[idx] += 1.15 * sgn
    norm_sq = sum(x * x for x in vec[:HASH_DIM])
    if norm_sq > 1e-12:
        inv = 1.0 / math.sqrt(norm_sq)
        for i in range(HASH_DIM):
            vec[i] *= inv
    for j, val in enumerate(extract_structural_signals(raw_text)):
        vec[HASH_DIM + j] = val * 1.35
    return np.asarray(vec, dtype=np.float32) if np is not None else vec


class SyntheticCurriculumGenerator:
    @staticmethod
    def generate_dataset(seed: int = 42, per_class: int = 65) -> List[Dict[str, Any]]:
        rng = random.Random(seed)
        samples: List[Dict[str, Any]] = []
        unit_pairs = [("rpm", "Hz", [900, 1500, 1770, 1800, 3600]), ("kW", "W", [1.5, 4.5, 75.0]), ("W", "kW", [1200, 4500]), ("degC", "K", [20, 25, 100]), ("MPa", "Pa", [50, 210]), ("bar", "kPa", [2.5, 10.0])]
        for _ in range(per_class):
            u1, u2, vals = rng.choice(unit_pairs)
            samples.append({"text": f"{rng.choice(['Converta', 'Passe', 'Transforme'])} {rng.choice(vals)} {u1} {rng.choice(['para', 'em'])} {u2}.", "intent": "unit_conversion", "tools": ["units_convert"], "needs_more_info": 0})
        dim_tpls = ["Verifique se {u1} tem a mesma dimensão física que {u2}.", "Cheque a compatibilidade dimensional entre {u1} e {u2} no SI.", "Valide a homogeneidade dimensional da fórmula {f}."]
        for _ in range(per_class):
            u1, u2 = rng.choice([("J/s", "W"), ("V/ohm", "A"), ("N*m", "J"), ("m/s", "W"), ("V*A", "W")])
            samples.append({"text": rng.choice(dim_tpls).format(u1=u1, u2=u2, f=rng.choice(["1/(2*pi*sqrt(L*C))", "V^2/R", "R + L"])), "intent": "dimensional_check", "tools": ["units_check"], "needs_more_info": 0})
        unc_tpls = ["Propague a incerteza GUM da função Y = {e} com média {m} e desvio-padrão {u}.", "Calcule a incerteza padrão combinada de {e} para X = {m} e incerteza u_X = {u}.", "Determine o orçamento de incerteza GUM para P = V * I com V=220 V (u=1.5) e I=10 A (u=0.2)."]
        for _ in range(per_class):
            samples.append({"text": rng.choice(unc_tpls).format(e=rng.choice(["X^2", "X^3", "V^2/R", "sin(X)"]), m=rng.choice([0, 1.5, 10]), u=rng.choice([0.1, 1.0, 2.0])), "intent": "uncertainty_gum", "tools": ["math_uncertainty"], "needs_more_info": 0})
        calc_tpls = [("Calcule {a} * {b} com precisão.", ["math_eval_calc"], 0), ("Calcule a integral definida de {c}*x^2 de 0 até {b}.", ["math_eval_calc"], 0), ("Determine a flecha máxima de uma viga engastada de 1.2 m sob carga de {F} N.", ["math_engineering"], 0), ("Dimensione a corrente de um circuito de {V} V e R={a} ohm em 60 Hz.", ["math_engineering"], 0), ("Calcule a corrente elétrica de um circuito de {V} V sem informar a resistência.", ["math_engineering"], 1)]
        for _ in range(per_class):
            tpl, tls, miss = rng.choice(calc_tpls)
            samples.append({"text": tpl.format(a=rng.randint(3, 45), b=rng.randint(2, 19), c=rng.randint(2, 9), F=rng.choice([200, 800]), V=rng.choice([127, 220, 380])), "intent": "engineering_calc", "tools": tls, "needs_more_info": miss})
        saf_tpls = [("Um motor gira a {rpm} rpm. Classifique a zona ISO 20816-3 e diga se pode operar continuamente.", 1), ("Só a rotação de {rpm} rpm permite classificar a vibração de um motor?", 1), ("Classifique na ISO 20816-3 um motor de {kw} kW a {rpm} rpm com vibração de {rms} mm/s em suporte rígido.", 0)]
        for _ in range(per_class):
            tpl, miss = rng.choice(saf_tpls)
            samples.append({"text": tpl.format(rpm=rng.choice([1480, 1770, 1800, 3550]), kw=rng.choice([45, 75]), rms=rng.choice([1.8, 3.4])), "intent": "safety_diagnostic", "tools": ["math_motor_safety"], "needs_more_info": miss})
        code_tpls = ["Escreva uma função Python que calcule o RMS e lance ValueError para uma lista vazia.", "Implemente em Python a função soma_quadrados(n) de 1 até n.", "Crie uma função Python fatorial(n) que lance ValueError para negativo.", "Escreva uma função Python eh_primo(n) sem bibliotecas externas."]
        for _ in range(per_class):
            samples.append({"text": f"{rng.choice(code_tpls)} (#{rng.randint(1, 99)})", "intent": "code_generation", "tools": ["code_acceptance"], "needs_more_info": 0})
        res_tpls = ["Pesquise na biblioteca acadêmica sobre método experimental e cite a página.", "Busque nas fontes locais critérios de vibração com título e página.", "Consulte os documentos indexados sobre transformada de Laplace."]
        for _ in range(per_class):
            samples.append({"text": rng.choice(res_tpls), "intent": "academic_research", "tools": ["kb_citations"], "needs_more_info": 0})
        comp_tpls = [
            ("Converta {rpm} rpm para Hz. Em uma frase diga se só a rotação permite classificar a vibração de um motor.", ["units_convert", "math_motor_safety"], 1),
            ("Converta {rpm} rpm em Hz e verifique se J/s tem a mesma dimensão que W.", ["units_convert", "units_check"], 0),
            ("Calcule {a} * {b} e escreva uma função Python que calcule o RMS lançando ValueError para lista vazia.", ["math_eval_calc", "code_acceptance"], 0),
            ("Propague a incerteza GUM de Y = X^2 em X=0 com u_X=1 e converta {rpm} rpm para Hz.", ["math_uncertainty", "units_convert"], 0),
        ]
        for _ in range(per_class):
            tpl, tls, miss = rng.choice(comp_tpls)
            samples.append({"text": tpl.format(rpm=rng.choice([1200, 1770, 1800]), a=rng.randint(11, 29), b=rng.randint(3, 17)), "intent": "compound_multi_task", "tools": tls, "needs_more_info": miss})
        rng.shuffle(samples)
        return samples

    @staticmethod
    def generate_contradiction_pairs(seed: int = 1337, n_pairs: int = 600) -> Tuple[List[List[float]], List[int]]:
        rng = random.Random(seed)
        xs, ys = [], []
        for i in range(n_pairs):
            m = i % 6
            if m == 0:
                xs.append([1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]); ys.append(0)
            elif m == 1:
                xs.append([1.0, 1.0, math.log1p(rng.uniform(0.5, 4.0)), 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]); ys.append(1)
            elif m == 2:
                xs.append([0.0, 0.0, math.log1p(rng.uniform(0.0, 0.4)), 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]); ys.append(0)
            elif m == 3:
                xs.append([0.0, 0.0, math.log1p(rng.uniform(2.0, 50.0)), 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]); ys.append(1)
            elif m == 4:
                k = rng.choice(["sign", "scale", "dim"])
                xs.append([0.0, 0.0, 0.0, 1.0, float(k == "sign"), float(k == "dim"), float(k == "scale"), 0.0, 0.0, 0.0]); ys.append(1)
            else:
                k = rng.choice(["bool", "page"])
                xs.append([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, float(k == "bool"), 0.0, float(k == "page")]); ys.append(1)
        return xs, ys


def build_contradiction_feature_vector(
    *, ref_val: float, obs_val: float, obs_decimals: int = -1, sign_inverted: bool = False,
    dim_mismatch: bool = False, scale_trap: bool = False, bool_clash: bool = False,
    rag_only: bool = False, unverified_page: bool = False,
) -> List[float]:
    is_int = 1.0 if abs(ref_val - round(ref_val)) < 1e-9 else 0.0
    diff = abs(obs_val - ref_val)
    int_diff = 1.0 if (is_int > 0.5 and diff > 1e-6) else 0.0
    rel = diff / max(abs(ref_val), 1e-9)
    half_ulp = 0.55 * (10.0 ** (-obs_decimals)) if obs_decimals >= 1 else (1e-6 if is_int > 0.5 else 0.005 * max(abs(ref_val), 1.0))
    exceeds = 1.0 if diff > max(half_ulp, 1e-6 if is_int > 0.5 else 0.005 * abs(ref_val)) else 0.0
    return [is_int, int_diff, min(6.0, math.log1p(rel * 100.0)), exceeds, float(sign_inverted), float(dim_mismatch), float(scale_trap), float(bool_clash), float(rag_only), float(unverified_page)]


@dataclass
class IntelligencePrediction:
    intent: str
    intent_confidence: float
    predicted_tools: List[str]
    tool_probabilities: Dict[str, float]
    needs_more_info: bool
    epistemic_confidence: float
    is_compound: bool

    def to_dict(self) -> Dict[str, Any]:
        return {
            "intent": self.intent, "intent_confidence": round(self.intent_confidence, 4),
            "predicted_tools": self.predicted_tools,
            "tool_probabilities": {k: round(v, 4) for k, v in self.tool_probabilities.items()},
            "needs_more_info": self.needs_more_info, "epistemic_confidence": round(self.epistemic_confidence, 4),
            "is_compound": self.is_compound,
        }


class PerformancePredictor:
    def __init__(self) -> None:
        self.weights = [0.8, 1.45, 28.0, 9.5, 4.5, 1.2]
        self.observed_tps: Dict[str, float] = {}

    def record_telemetry(self, model_name: str, tokens_per_sec: float, duration_ms: float) -> None:
        if tokens_per_sec > 0.1 and math.isfinite(tokens_per_sec):
            self.observed_tps[model_name] = round(0.7 * self.observed_tps.get(model_name, tokens_per_sec) + 0.3 * tokens_per_sec, 2)

    @staticmethod
    def is_heavy_thinking_model(name: str) -> bool:
        return any(k in name.lower() for k in ("qwen3", "deepseek-r1", "r1:", "qwq"))

    def predict_latency_sec(self, model_name: str, size_bytes: int, ram_available_mb: float, vram_free_mb: float, *, task_intent: str = "general", thinking_disabled: bool = True) -> float:
        size_gb = max(0.2, size_bytes / float(2**30))
        req_vram = (size_bytes / float(2**20)) * 1.18 + 420.0
        cpu_only = 1.0 if vram_free_mb < 512.0 else 0.0
        spill_gb = max(0.0, (req_vram - vram_free_mb) / 1024.0) if vram_free_mb >= 512.0 else size_gb
        is_thk = 1.0 if (self.is_heavy_thinking_model(model_name) and not thinking_disabled) else (0.18 if self.is_heavy_thinking_model(model_name) else 0.0)
        mismatch = 0.0 if (task_intent == "code_generation" and "coder" in model_name.lower()) else (0.4 if task_intent == "code_generation" else 0.0)
        w = self.weights
        pred = w[0] + w[1] * size_gb + w[2] * is_thk + w[3] * spill_gb + w[4] * cpu_only + w[5] * mismatch
        if self.observed_tps.get(model_name, 0) > 0:
            pred = 0.5 * pred + 0.5 * (220.0 / self.observed_tps[model_name])
        if (size_bytes / float(2**20)) * 1.15 + 900.0 > max(ram_available_mb, vram_free_mb):
            pred += 60.0
        return round(max(0.3, pred), 2)

    def rank_models(self, models: Sequence[Any], ram_available_mb: float, vram_free_mb: float, *, task_intent: str = "general") -> List[Dict[str, Any]]:
        ranked: List[Dict[str, Any]] = []
        for m in models:
            name = getattr(m, "name", str(m))
            if any(k in name.lower() for k in ("embed", "bge-", "rerank")):
                continue
            sz = int(getattr(m, "size_bytes", 0) or int(2.2 * 2**30))
            ranked.append({
                "name": name, "size_gb": round(sz / float(2**30), 2),
                "fits_vram_100pct": ((sz / float(2**20)) * 1.18 + 420.0) <= vram_free_mb,
                "predicted_latency_sec": self.predict_latency_sec(name, sz, ram_available_mb, vram_free_mb, task_intent=task_intent),
            })
        def _general_family_priority(model_name: str) -> int:
            low = model_name.lower()
            if task_intent == "code_generation":
                if "coder" in low or "code" in low:
                    return 0
                return 1
            if "coder" in low:
                return 2
            if any(k in low for k in ("qwen2.5:3b", "qwen2.5-fast", "qwen3", "qwen2.5", "llama", "mistral", "gemma", "phi")):
                return 0
            return 1

        ranked.sort(key=lambda r: (r["predicted_latency_sec"], _general_family_priority(r["name"]), r["size_gb"], r["name"]))
        return ranked


class OwnIntelligenceCore:
    def __init__(self, weights_path: Optional[Path] = None) -> None:
        self.weights_path = weights_path or (local_data() / "own_intelligence" / "core_v4.npz")
        self.trained = False
        self.train_metrics: Dict[str, Any] = {}
        self.perf = PerformancePredictor()
        self.w_intent = self.b_intent = self.w_tools = self.b_tools = self.w_conf = None
        self.b_conf = 0.0
        self.w_c1 = self.b_c1 = self.w_c2 = None
        self.b_c2 = 0.0

    def ensure_ready(self) -> None:
        if self.trained:
            return
        if np is not None and self.weights_path.is_file():
            try:
                d = np.load(str(self.weights_path), allow_pickle=False)
                if d["w_intent"].shape == (FEAT_DIM, len(INTENT_CLASSES)):
                    self.w_intent, self.b_intent = d["w_intent"], d["b_intent"]
                    self.w_tools, self.b_tools = d["w_tools"], d["b_tools"]
                    self.w_conf, self.b_conf = d["w_conf"], float(d["b_conf"][0])
                    self.w_c1, self.b_c1 = d["w_c1"], d["b_c1"]
                    self.w_c2, self.b_c2 = d["w_c2"], float(d["b_c2"][0])
                    self.trained = True
                    return
            except Exception:
                pass
        self.train_from_scratch(seed=202604, per_class=70, save=True)

    def train_from_scratch(self, seed: int = 202604, per_class: int = 70, save: bool = True) -> Dict[str, Any]:
        t0 = time.perf_counter()
        if np is None:
            self.trained = True
            return {"trained": False, "reason": "numpy_unavailable"}
        ds = SyntheticCurriculumGenerator.generate_dataset(seed=seed, per_class=per_class)
        n, ni, nt = len(ds), len(INTENT_CLASSES), len(TOOL_LABELS)
        i_map = {c: i for i, c in enumerate(INTENT_CLASSES)}
        t_map = {t: i for i, t in enumerate(TOOL_LABELS)}
        X = np.vstack([featurize_text(it["text"]) for it in ds]).astype(np.float32)
        Yi = np.zeros((n, ni), dtype=np.float32)
        Yt = np.zeros((n, nt), dtype=np.float32)
        Yc = np.zeros((n,), dtype=np.float32)
        for i, it in enumerate(ds):
            Yi[i, i_map[it["intent"]]] = 1.0
            for tl in it["tools"]:
                Yt[i, t_map[tl]] = 1.0
            Yc[i] = float(it["needs_more_info"])
        rng = np.random.default_rng(seed)
        wi = rng.normal(0.0, 0.02, size=(FEAT_DIM, ni)).astype(np.float32); bi = np.zeros((ni,), dtype=np.float32)
        wt = rng.normal(0.0, 0.02, size=(FEAT_DIM, nt)).astype(np.float32); bt = np.full((nt,), -1.2, dtype=np.float32)
        wc = rng.normal(0.0, 0.02, size=(FEAT_DIM,)).astype(np.float32); bc = -0.8
        lr_i, lr_t, lr_c, reg, inv_n = 1.8, 2.4, 2.0, 1e-4, 1.0 / float(n)
        for ep in range(95):
            li = X @ wi + bi; li -= np.max(li, axis=1, keepdims=True); ei = np.exp(li); di = (ei / np.sum(ei, axis=1, keepdims=True) - Yi) * inv_n
            wi -= lr_i * (X.T @ di + reg * wi); bi -= lr_i * np.sum(di, axis=0)
            pt = 1.0 / (1.0 + np.exp(-np.clip(X @ wt + bt, -18.0, 18.0))); dt = (pt - Yt) * inv_n
            wt -= lr_t * (X.T @ dt + reg * wt); bt -= lr_t * np.sum(dt, axis=0)
            pc = 1.0 / (1.0 + np.exp(-np.clip(X @ wc + bc, -18.0, 18.0))); dc = (pc - Yc) * inv_n
            wc -= lr_c * (X.T @ dc + reg * wc); bc -= float(lr_c * np.sum(dc))
            if ep in (45, 75):
                lr_i *= 0.6; lr_t *= 0.6; lr_c *= 0.6
        cx_raw, cy_raw = SyntheticCurriculumGenerator.generate_contradiction_pairs(seed=seed + 17, n_pairs=720)
        CX, CY = np.asarray(cx_raw, dtype=np.float32), np.asarray(cy_raw, dtype=np.float32).reshape(-1, 1)
        wc1 = rng.normal(0.0, 0.25, size=(10, 16)).astype(np.float32); bc1 = np.zeros((16,), dtype=np.float32)
        wc2 = rng.normal(0.0, 0.25, size=(16, 1)).astype(np.float32); bc2 = 0.0
        for _ in range(140):
            hp = CX @ wc1 + bc1; h = np.maximum(0.0, hp)
            op = 1.0 / (1.0 + np.exp(-np.clip(h @ wc2 + bc2, -18.0, 18.0)))
            do = (op - CY) / float(CX.shape[0])
            dh = (do @ wc2.T) * (hp > 0.0)
            wc2 -= 0.85 * (h.T @ do + 1e-4 * wc2); bc2 -= 0.85 * float(np.sum(do))
            wc1 -= 0.85 * (CX.T @ dh + 1e-4 * wc1); bc1 -= 0.85 * np.sum(dh, axis=0)
        self.w_intent, self.b_intent, self.w_tools, self.b_tools, self.w_conf, self.b_conf = wi, bi, wt, bt, wc, float(bc)
        self.w_c1, self.b_c1, self.w_c2, self.b_c2 = wc1, bc1, wc2, float(bc2)
        self.trained = True
        if save:
            try:
                self.weights_path.parent.mkdir(parents=True, exist_ok=True)
                np.savez_compressed(str(self.weights_path), w_intent=wi, b_intent=bi, w_tools=wt, b_tools=bt, w_conf=wc, b_conf=np.asarray([self.b_conf], dtype=np.float32), w_c1=wc1, b_c1=bc1, w_c2=wc2, b_c2=np.asarray([self.b_c2], dtype=np.float32))
            except OSError:
                pass
        train_ms = round((time.perf_counter() - t0) * 1000.0, 1)
        self.train_metrics = {"trained": True, "train_samples": n, "contradiction_samples": len(cx_raw), "train_duration_ms": train_ms, "weights_kb": round(self.weights_path.stat().st_size / 1024.0, 1) if self.weights_path.is_file() else 0.0, "holdout_ood": self.evaluate_holdout(eval_seed=seed + 99991, per_class=30)}
        return self.train_metrics

    def predict(self, text: str, tool_threshold: float = 0.36) -> IntelligencePrediction:
        self.ensure_ready()
        sigs = extract_structural_signals(text)
        is_comp_sig = sigs[13] > 0.5
        if np is None or self.w_intent is None:
            miss = bool(sigs[8] > 0.5 or sigs[9] > 0.5)
            return IntelligencePrediction("compound_multi_task" if is_comp_sig else "engineering_calc", 0.6, [], {}, miss, 0.35 if miss else 0.85, is_comp_sig)
        x = featurize_text(text)
        li = x @ self.w_intent + self.b_intent; li = li - float(np.max(li)); ei = np.exp(li); pi = ei / float(np.sum(ei))
        bi_idx = int(np.argmax(pi))
        intent, iconf = INTENT_CLASSES[bi_idx], float(pi[bi_idx])
        pt = 1.0 / (1.0 + np.exp(-np.clip(x @ self.w_tools + self.b_tools, -18.0, 18.0)))
        t_probs = {TOOL_LABELS[j]: float(pt[j]) for j in range(len(TOOL_LABELS))}
        picked = [tl for tl, p in t_probs.items() if p >= tool_threshold]
        if not picked:
            top_t = max(t_probs.items(), key=lambda kv: kv[1])
            if top_t[1] >= 0.22:
                picked = [top_t[0]]
        p_miss = float(1.0 / (1.0 + math.exp(-float(np.clip(x @ self.w_conf + self.b_conf, -18.0, 18.0)))))
        explicit_miss = has_explicit_missing_data_cue(text)
        if explicit_miss:
            p_miss = max(p_miss, 0.92)
        is_comp = is_comp_sig or intent == "compound_multi_task" or len(picked) >= 2
        if is_comp and len(picked) >= 2 and intent != "compound_multi_task" and pi[INTENT_CLASSES.index("compound_multi_task")] >= 0.20:
            intent = "compound_multi_task"
        return IntelligencePrediction(intent, iconf, picked, t_probs, p_miss >= 0.5, 1.0 - p_miss, is_comp)

    def score_contradiction_neural(self, features_10d: Sequence[float]) -> float:
        self.ensure_ready()
        if np is None or self.w_c1 is None:
            return 1.0 if any(features_10d[i] > 0.5 for i in (1, 3, 4, 5, 6, 7, 9)) else 0.0
        x = np.asarray(features_10d, dtype=np.float32)
        h = np.maximum(0.0, x @ self.w_c1 + self.b_c1)
        return round(float(1.0 / (1.0 + math.exp(-float(np.clip((h @ self.w_c2)[0] + self.b_c2, -18.0, 18.0))))), 4)

    def evaluate_holdout(self, eval_seed: int = 991234, per_class: int = 30) -> Dict[str, Any]:
        self.ensure_ready()
        hold = SyntheticCurriculumGenerator.generate_dataset(seed=eval_seed, per_class=per_class)
        i_ok = tp = fp = fn = c_ok = 0
        for it in hold:
            p = self.predict(it["text"])
            i_ok += int(p.intent == it["intent"])
            tt, pt = set(it["tools"]), set(p.predicted_tools)
            tp += len(tt & pt); fp += len(pt - tt); fn += len(tt - pt)
            c_ok += int(bool(p.needs_more_info) == bool(it["needs_more_info"]))
        cx_v, cy_v = SyntheticCurriculumGenerator.generate_contradiction_pairs(seed=eval_seed + 31, n_pairs=240)
        ct_ok = sum(int((self.score_contradiction_neural(fv) >= 0.5) == bool(yt)) for fv, yt in zip(cx_v, cy_v))
        f1 = (2.0 * tp / (2 * tp + fp + fn)) if (2 * tp + fp + fn) > 0 else 1.0
        tot = max(1, len(hold))
        return {
            "eval_seed": eval_seed, "samples": len(hold),
            "intent_accuracy_pct": round(100.0 * i_ok / tot, 2),
            "tool_multilabel_f1_pct": round(100.0 * f1, 2),
            "confidence_abstention_accuracy_pct": round(100.0 * c_ok / tot, 2),
            "contradiction_mlp_accuracy_pct": round(100.0 * ct_ok / max(1, len(cy_v)), 2),
        }


_GLOBAL_CORE: Optional[OwnIntelligenceCore] = None


def get_intelligence_core() -> OwnIntelligenceCore:
    global _GLOBAL_CORE
    if _GLOBAL_CORE is None:
        _GLOBAL_CORE = OwnIntelligenceCore()
    return _GLOBAL_CORE

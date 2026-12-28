"""Normalizador léxico determinístico (< 5 ms) para engenharia em PT-BR e EN.

Executa antes do fast-path e do roteador LLM:
1. Símbolos Unicode e potências de unidades (Ω→ohm, kΩ→kohm, µF→uF, °C→degC, N/m2→N/m^2, ²→^2).
2. Números PT-BR (1.770,5 → 1770.5; 1.770 RPM → 1770 RPM; 4,5 → 4.5 sem quebrar listas [5, 2]).
3. Correção de typos por distância de edição Damerau-Levenshtein <= 1 (rmp→rpm, omh→ohm, wats→watts, etc.).
4. Composição morfológica de prefixos SI e unidades por extenso ("rotações por minuto"→rpm, "quilowatts"→kW).
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple


def _strip_accents(s: str) -> str:
    return "".join(c for c in unicodedata.normalize("NFKD", s) if not unicodedata.combining(c))


def damerau_levenshtein_le1(a: str, b: str) -> bool:
    """Retorna True se a distância de Damerau-Levenshtein entre `a` e `b` for 0 ou 1 (O(L) sem matriz)."""
    if a == b:
        return True
    la, lb = len(a), len(b)
    if abs(la - lb) > 1:
        return False
    i = 0
    limit = min(la, lb)
    while i < limit and a[i] == b[i]:
        i += 1
    if la == lb:
        # Transposição adjacente (ex.: rmp <-> rpm, omh <-> ohm)
        if i + 1 < la and a[i] == b[i + 1] and a[i + 1] == b[i]:
            return a[i + 2 :] == b[i + 2 :]
        # Substituição simples (ex.: herts <-> hertz, celcius <-> celsius)
        return a[i + 1 :] == b[i + 1 :]
    if la < lb:
        # Inserção em `a` (ex.: wats <-> watts, pyton <-> python)
        return a[i:] == b[i + 1 :]
    # Remoção em `a`
    return a[i + 1 :] == b[i:]


# Vocabulário canônico para correção de typos por distância <= 1
_UNIT_AND_MATH_VOCAB: Tuple[str, ...] = (
    "rpm", "ohm", "ohms", "hertz", "watt", "watts", "volt", "volts",
    "amper", "ampere", "amperes", "kelvin", "celsius", "joule", "joules",
    "newton", "newtons", "pascal", "farad", "farads", "henry", "henrys",
    "converta", "transforma", "transforme", "integral", "derivada", "incerteza",
    "potencia", "corrente", "resistor", "fatorial", "funcao", "python",
    "rotacoes", "minuto", "vezes", "quanto", "vazia", "vibracao", "frequencia",
    "determinante", "matriz", "estavel", "inclinacao", "dimensao", "dimensional",
)

# Palavras curtas legítimas PT/EN que jamais devem sofrer "correção" para unidade/termo vizinho
_PROTECTED_WORDS = frozenset({
    "para", "como", "pelo", "pela", "mais", "menos", "onde", "qual", "quais",
    "esse", "essa", "isso", "este", "esta", "cada", "todo", "toda", "dois",
    "duas", "tres", "zero", "base", "eixo", "rede", "tubo", "mola", "viga",
    "peso", "area", "meio", "puro", "pura", "dado", "dados", "erro", "zona",
    "modo", "taxa", "valor", "sinal", "lista", "vetor", "ram", "rom", "rem",
    "what", "from", "into", "beam", "list", "same", "mean", "time", "rate",
    "load", "wire", "with", "that", "this", "have", "does", "pure", "line",
    "passa", "passe", "soma", "onda", "fase", "polo", "polos", "grau", "graus",
    "barra", "carga", "forca", "massa", "tempo", "ciclo", "malha", "planta",
    "quantos", "quantas", "converter", "converte", "meters", "metros",
    "cabo", "cabos", "muda", "alta", "alto", "baixo", "baixa", "agua", "curva",
    "ponto", "ponta", "bloco", "bomba", "motor", "ensaio", "folga", "chapa",
    "placa", "furo", "furos", "norma", "valor", "media", "medio", "sobre",
    "entre", "antes", "agora", "ainda", "muito", "pouco", "saber", "tenho",
    "volta", "voltas", "conta", "contas", "pontos", "parte", "partes",
})

_COLLOQUIAL_MAP: Dict[str, str] = {
    "pra": "para",
    "pro": "para o",
    "qdo": "quando",
    "qnto": "quanto",
    "qunto": "quanto",
    "qntos": "quantos",
    "qntas": "quantas",
    "eh": "e",
    "ta": "esta",
    "pasa": "passa",
    "conveta": "converta",
    "veses": "vezes",
    "funsao": "funcao",
    "funssao": "funcao",
    "pyton": "python",
    "integrau": "integral",
    "incertesa": "incerteza",
    "corente": "corrente",
    "resitor": "resistor",
    "tranforma": "transforma",
    "celcius": "celsius",
    "kelvim": "kelvin",
    "herts": "hertz",
}

_SI_PREFIX_WORDS: Tuple[Tuple[str, str], ...] = (
    ("giga", "G"),
    ("mega", "M"),
    ("quilo", "k"),
    ("kilo", "k"),
    ("mili", "m"),
    ("micro", "u"),
    ("nano", "n"),
    ("pico", "p"),
    ("centi", "c"),
)

_SI_BASE_WORDS: Tuple[Tuple[str, str], ...] = (
    (r"watts?", "W"),
    (r"hertz", "Hz"),
    (r"ohms?", "ohm"),
    (r"volts?", "V"),
    (r"amperes?|amper", "A"),
    (r"pascais|pascals?|pascal", "Pa"),
    (r"joules?", "J"),
    (r"newtons?", "N"),
    (r"farads?", "F"),
    (r"henrys?|henries", "H"),
    (r"kelvins?", "K"),
    (r"gramas?|grams?", "g"),
    (r"metros?|meters?|metres?", "m"),
    (r"segundos?|seconds?", "s"),
)

_PREFIXED_COMPILED: List[Tuple[re.Pattern[str], str]] = []
for _pw, _psym in _SI_PREFIX_WORDS:
    for _bw, _bsym in _SI_BASE_WORDS:
        _PREFIXED_COMPILED.append((
            re.compile(rf"\b{_pw}-?(?:{_bw})\b", re.IGNORECASE),
            f"{_psym}{_bsym}",
        ))

_STANDALONE_BASE_COMPILED: List[Tuple[re.Pattern[str], str]] = [
    (re.compile(r"\bwatts?\b", re.IGNORECASE), "W"),
    (re.compile(r"\bhertz\b", re.IGNORECASE), "Hz"),
    (re.compile(r"\bohms?\b", re.IGNORECASE), "ohm"),
    (re.compile(r"\bvolts?\b", re.IGNORECASE), "V"),
    (re.compile(r"\b(?:amp[eéè]res?|amper)\b", re.IGNORECASE), "A"),
    (re.compile(r"\b(?:pascais|pascals?|pascal)\b", re.IGNORECASE), "Pa"),
    (re.compile(r"\bjoules?\b", re.IGNORECASE), "J"),
    (re.compile(r"\bnewtons?\b", re.IGNORECASE), "N"),
    (re.compile(r"\bfarads?\b", re.IGNORECASE), "F"),
    (re.compile(r"\b(?:henrys?|henries)\b", re.IGNORECASE), "H"),
    (re.compile(r"\bkelvins?\b", re.IGNORECASE), "K"),
    (re.compile(r"\b(?:minutos?|minutes?)\b", re.IGNORECASE), "min"),
    (re.compile(r"\b(?:horas?|hours?)\b", re.IGNORECASE), "h"),
]

# "metros/meters" e "segundos/seconds" só viram "m" / "s" quando adjacentes a número ou preposição/interrogativo de conversão
_CONTEXT_M_RE = re.compile(r"(?:(?<=\d\s)|(?<=\bpara\s)|(?<=\bem\s)|(?<=\bto\s)|(?<=\bin\s)|(?<=\bquantos\s))(?:metros?|meters?|metres?)\b", re.IGNORECASE)
_CONTEXT_S_RE = re.compile(r"(?:(?<=\d\s)|(?<=\bpara\s)|(?<=\bem\s)|(?<=\bto\s)|(?<=\bin\s)|(?<=\bquantos\s))(?:segundos?|seconds?)\b", re.IGNORECASE)

_MULTIWORD_UNITS: Tuple[Tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"\brotac(?:oes|ao)\s+por\s+minuto\b", re.IGNORECASE), "rpm"),
    (re.compile(r"\bcavalos?[- ]vapor\b", re.IGNORECASE), "cv"),
    (re.compile(r"\bgraus?\s+celsius\b", re.IGNORECASE), "degC"),
    (re.compile(r"\bcelsius\b", re.IGNORECASE), "degC"),
    (re.compile(r"\bmilimetros?\s+por\s+segundo\b", re.IGNORECASE), "mm/s"),
    (re.compile(r"\bmetros?\s+por\s+segundo\b", re.IGNORECASE), "m/s"),
    (re.compile(r"\bnewtons?[- ]metros?\b", re.IGNORECASE), "N*m"),
    (re.compile(r"\bjoules?\s+por\s+segundos?\b", re.IGNORECASE), "J/s"),
    (re.compile(r"\bcoulombs?\s+por\s+segundos?\b", re.IGNORECASE), "C/s"),
    (re.compile(r"\bvolts?\s+divididos?\s+por\s+ohms?\b", re.IGNORECASE), "V/ohm"),
    (re.compile(r"\bvolts?\s+vezes\s+amp[eéè]res?\b", re.IGNORECASE), "V*A"),
)

_EN_HINT_RE = re.compile(r"\b(what|convert|compute|evaluate|how\s+many|write|implement|check\s+if|are)\b", re.IGNORECASE)
_TOKEN_WORD_RE = re.compile(r"\b([A-Za-zÀ-ÿ]{3,14})\b")


@dataclass
class NormalizedQuery:
    original: str
    normalized: str
    corrections: List[str]


def _fix_token_typos(text: str) -> Tuple[str, List[str]]:
    corrections: List[str] = []

    def _repl(m: re.Match[str]) -> str:
        word = m.group(1)
        low_clean = _strip_accents(word.lower())
        if low_clean in _COLLOQUIAL_MAP:
            rep = _COLLOQUIAL_MAP[low_clean]
            if rep != low_clean:
                corrections.append(f"{word}->{rep}")
            return rep
        if low_clean in _PROTECTED_WORDS or low_clean in _UNIT_AND_MATH_VOCAB:
            return word
        # Não altera identificadores em maiúsculas tipo BIBO, PRODIST, ValueError, AssertionError
        if any(c.isupper() for c in word[1:]):
            return word
        for target in _UNIT_AND_MATH_VOCAB:
            if len(target) == 3 and len(low_clean) != 3:
                continue  # Para siglas de 3 letras (rpm, ohm), só aceita substituição/transposição de mesmo comprimento
            if damerau_levenshtein_le1(low_clean, target):
                corrections.append(f"{word}->{target}")
                return target
        return word

    return _TOKEN_WORD_RE.sub(_repl, text), corrections


def normalize_query_lexically(raw: str) -> NormalizedQuery:
    """Normaliza símbolos, números PT-BR, typos de edição <= 1 e unidades por extenso em < 3 ms."""
    s = raw.strip()
    corrections: List[str] = []

    # 1. Símbolos Unicode de unidades e operadores matemáticos
    sym_swaps = (
        ("kΩ", " kohm"), ("MΩ", " Mohm"), ("mΩ", " mohm"), ("Ω", " ohm"),
        ("µF", "uF"), ("μF", "uF"), ("µH", "uH"), ("μH", "uH"),
        ("µA", "uA"), ("μA", "uA"), ("µV", "uV"), ("μV", "uV"),
        ("µm", "um"), ("μm", "um"), ("°C", " degC"),
        ("²", "^2"), ("³", "^3"), ("⁴", "^4"),
        ("×", "*"), ("−", "-"), ("–", "-"),
    )
    for src, dst in sym_swaps:
        if src in s:
            s = s.replace(src, dst)
    # Potências coladas em unidades comuns (ex.: N/m2 -> N/m^2, m4 -> m^4, cm3 -> cm^3)
    s = re.sub(r"\b(mm|cm|m|s)([234])\b", r"\1^\2", s)
    # Unidades coladas a dígitos (ex.: 110v -> 110 V, 200v -> 200 V) exceto notação científica 1e-6 / 200e9
    s = re.sub(r"(?<=\d)(rpm|hz|kw|mw|kv|mv|ma|ka|kohm|ohm|mpa|gpa|kpa|pa|bar|psi|uf|mh|mm|cm|km|kg)\b", r" \1", s, flags=re.IGNORECASE)
    s = re.sub(r"(?<=\d)([vawnhjkVAWNHJK])\b", lambda m: " " + m.group(1).upper(), s)

    # 2. Números PT-BR: 1.770,5 -> 1770.5; 1.770 RPM -> 1770 RPM; 4,5 -> 4.5
    s = re.sub(r"\b(\d{1,3}(?:\.\d{3})+),(\d+)\b", lambda m: m.group(1).replace(".", "") + "." + m.group(2), s)
    if not _EN_HINT_RE.search(s):
        s = re.sub(r"\b([1-9]\d{0,2})\.(\d{3})\b", r"\1\2", s)
    else:
        s = re.sub(r"\b([1-9]\d{0,2})\.(\d{3})(?=\s*(?:rpm|hz|w|n|pa|j)\b)", r"\1\2", s, flags=re.IGNORECASE)
    s = re.sub(r"(?<=\d),(?=\d)", ".", s)

    # 3. Correção de typos por distância de Damerau-Levenshtein <= 1
    s, typo_corrs = _fix_token_typos(s)
    corrections.extend(typo_corrs)

    # 4. Expressões multi-palavra sem acento temporário -> unidades canônicas
    # Aplicamos em cópia sem acento apenas nas frases de unidades conhecidas
    s_no_acc = _strip_accents(s)
    for pat, canon in _MULTIWORD_UNITS:
        if pat.search(s_no_acc):
            s_no_acc = pat.sub(canon, s_no_acc)
    # Mantemos `s_no_acc` para substituição segura de prefixos SI por extenso
    for pat, canon in _PREFIXED_COMPILED:
        s_no_acc = pat.sub(canon, s_no_acc)
    for pat, canon in _STANDALONE_BASE_COMPILED:
        s_no_acc = pat.sub(canon, s_no_acc)
    s_no_acc = _CONTEXT_M_RE.sub("m", s_no_acc)
    s_no_acc = _CONTEXT_S_RE.sub("s", s_no_acc)

    # Normaliza espaços múltiplos
    s_final = re.sub(r"[ \t]{2,}", " ", s_no_acc).strip()
    return NormalizedQuery(original=raw, normalized=s_final, corrections=corrections)

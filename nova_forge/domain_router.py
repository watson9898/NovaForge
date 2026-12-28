"""Classificador multinomial local unificado (fonte única de taxonomia para roteamento e RAG)."""

from collections import Counter
from math import log
import re
import unicodedata


def normalize(text: str) -> str:
    return "".join(c for c in unicodedata.normalize("NFD", text.casefold())
                   if not unicodedata.combining(c))


def words(text: str) -> set[str]:
    return set(re.findall(r"[a-z0-9]{3,}", normalize(text))) - {
        "para", "com", "dos", "das", "uma", "por", "sem", "que", "como",
    }


def _contains_keyword(low_norm: str, keyword: str) -> bool:
    return bool(re.search(r"(?<!\w)" + re.escape(normalize(keyword)) + r"(?!\w)", low_norm))


DOMAIN_KEYWORDS: dict[str, tuple[str, ...]] = {
    "math": (
        "vibração", "vibrações", "rolamento", "bpfo", "bpfi", "rpm",
        "trifásico", "rlc", "impedância", "fator de potência", "bode",
        "laplace", "fourier", "fft", "integral", "derivada", "autovalor",
        "matriz", "edo", "transformada z", "polos", "cálculo", "calculo",
        "circuito elétrico", "circuito eletrico",
    ),
    "architecture": (
        "openscad", "stl", "bambu", "impressão 3d", "blender",
        "arquitetura", "hardware", "gpu", "vram", "kernel", "cpu",
        "sistema operacional", "microkernel", "distribuído",
    ),
    "web": (
        "html", "css", "dashboard", "painel", "interface", "frontend",
        "página", "pagina", "landing",
    ),
    "code": (
        "android", "apk", "kotlin", "flutter", "python", "código", "codigo",
        "script", "função", "funcao", "api", "classe", "rust", "c++", "sql",
        "algoritmo", "debug",
    ),
}


class DomainRouter:
    """Naive Bayes com suavização de Laplace e abstenção em casos ambíguos."""

    def __init__(self, examples: dict[str, tuple[str, ...]]):
        self.counts = {
            label: Counter(w for sample in samples for w in words(sample))
            for label, samples in examples.items()
        }
        self.vocabulary = set().union(*self.counts.values())
        self.totals = {k: sum(v.values()) + len(self.vocabulary)
                       for k, v in self.counts.items()}

    def predict(self, text: str) -> str:
        known = words(text) & self.vocabulary
        if len(known) < 2:
            return "general"
        scores = sorted(
            (sum(log((counts[w] + 1) / self.totals[label]) for w in known), label)
            for label, counts in self.counts.items()
        )
        best, label = scores[-1]
        if len(scores) > 1 and best - scores[-2][0] < log(2):
            return "general"
        return label


# Exemplos curados. Nenhum histórico pessoal é usado no treinamento.
ROUTER = DomainRouter({
    "architecture": (
        "placa eletrônica sensor temperatura microcontrolador arduino esp32 firmware",
        "memória ram processador placa cache barramento latência",
    ),
    "math": (
        "circuito elétrico capacitor indutor resistor tensão corrente alimentação",
        "equações diferenciais sistemas lineares vetores",
        "probabilidade estatística média variância desvio padrão",
        "raízes polinômio equação quadrática coeficientes",
        "amostras sinais frequência espectro filtro resposta bode",
    ),
    "web": (
        "layout responsivo botões menu navegação acessibilidade",
        "formulário login botão campos tela cadastro",
        "site responsivo cores fontes tipografia contraste",
        "componentes react navegador flexbox grid layout",
    ),
    "code": (
        "testes unitários refatorar módulo biblioteca",
        "corrigir bug exceção compilador compilação erro",
        "consulta banco dados tabela índice registros",
        "implementar recursão lista ordenar vetor loop variáveis",
    ),
})


def is_cad(goal: str) -> bool:
    return bool(re.search(
        r"\b(?:stl|3mf|openscad|build123d|cadquery|freecad|cad|blender|bambu studio|"
        r"(?:modelagem|modelo|modelar|impressao|impressora|imprimir em|escultura|peca) 3d|"
        r"fatiamento 3d|malha 3d|fdm)\b", normalize(goal)))


def is_lean(goal: str) -> bool:
    return bool(re.search(
        r"\b(?:lean\s*4|lean4|mathlib|verificacao formal|prova formal|demonstracao formal|"
        r"assistente de provas|theorem\s+[a-z0-9_]+)\b",
        normalize(goal),
    ))


def classify_domain(goal: str) -> str:
    """Roteamento unificado por regras exatas + Naive Bayes com abstenção."""
    low = normalize(goal)
    if is_lean(goal):
        return "math"
    for domain in ("math", "architecture", "web", "code"):
        if any(_contains_keyword(low, k) for k in DOMAIN_KEYWORDS[domain]):
            return domain
    return ROUTER.predict(goal)

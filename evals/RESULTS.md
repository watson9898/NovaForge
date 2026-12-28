# NovaForge v5.0 — Registro de Medições (`RESULTS.md`)

## Fase F0 — Congelar, limpar e focar (2026-12-26)

- **Snapshot pré-v5:** `883bc7c` (`snapshot pre-v5`)
- **Branch da fase:** `v5/f0-limpeza`

| Métrica | Antes (pré-v5 `883bc7c`) | Depois (F0 `v5/f0-limpeza`) | Variação / Meta |
|---|---:|---:|---|
| Arquivos Python em `nova_forge/` | 40 | 30 | −10 arquivos |
| Linhas de código do núcleo (`nova_forge/`) | 15.828 | 11.746 | **−4.082 linhas (−25,79 %)** (meta: −25 %) |
| Skills no núcleo (`skills/*.md`) | 18 | 11 | 7 movidas para `plugins/skills/` |
| Dependências obrigatórias (`pyproject.toml`) | 4 (`starlette` incluso) | 3 (sem `starlette`) | `starlette` movido para `[web]` |
| `import nova_forge` importa `plugins/` | n/a | `[]` (0 módulos) | Isolado |
| `pip install -e .` em venv limpo instala `starlette` | Sim | Não (`starlette=None`) | Isolado |
| Testes unitários (`unittest discover -s tests`) | 77/77 | 77/77 | 100 % verdes |
| Golden set (`evals/run_eval.py`) | 92/92 (`failed=0`, `false_approvals=0`) | 92/92 (`failed=0`, `false_approvals=0`) | p50: `0,125 ms → 0,106 ms` · p95: `104,31 ms → 87,13 ms` |
| `human_ood` (dev / test) | não criado (escopo F1) | pendente F1 | — |

## Fase F1 — Baseline Humano OOD (2026-12-26 23:51 · commit `1169ba0`)

| Conjunto | Itens | Routing Exato | Routing Parcial | Acerto Numérico | Abstenção Correta | Falsas Aprovações (Adv.) | p50 / p95 (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `human_ood_dev.jsonl` | 100 | **34.44%** | 36.67% | **13.24%** (68) | **40.0%** (10) | **3** / 10 | 0.84 / 2.366 |
| `human_ood_test.jsonl` | 100 | **34.44%** | 36.67% | **17.65%** (68) | **30.0%** (10) | **4** / 10 | 0.854 / 1.382 |

## Fase F2 — Roteador LLM em Cascata (2026-12-27 00:53 · commit `a4d5b7d`)

| Conjunto | Itens | Routing Exato | Routing Parcial | Acerto Numérico | Abstenção Correta | Falsas Aprovações (Adv.) | p50 / p95 (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `human_ood_dev.jsonl` | 100 | **84.44%** | 86.67% | **83.82%** (68) | **70.0%** (10) | **3** / 10 | 657.341 / 2517.839 |
| `human_ood_test.jsonl` | 100 | **83.33%** | 85.56% | **79.41%** (68) | **80.0%** (10) | **4** / 10 | 797.071 / 2342.824 |

## Fase F3 — Verificador por Afirmação (adversariais) (2026-12-27 00:55 · commit `a1af252`)

| Conjunto | Itens | Routing Exato | Routing Parcial | Acerto Numérico | Abstenção Correta | Falsas Aprovações (Adv.) | p50 / p95 (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `human_ood_dev.jsonl` | 100 | **70.0%** | 71.11% | **60.29%** (68) | **40.0%** (10) | **0** / 10 | 2.026 / 4.168 |
| `human_ood_test.jsonl` | 100 | **57.78%** | 60.0% | **48.53%** (68) | **30.0%** (10) | **0** / 10 | 2.081 / 3.134 |


## Fase F4 — Velocidade (2026-12-27 · `qwen2.5:3b` na NVIDIA GeForce GTX 1650 4 GB VRAM)

| Métrica | Antes (pré-v5 Qwen3 4B / frio) | Depois (F4 `qwen2.5:3b` quente, `-ngl 99`, KV `q8_0`) | Meta v5.0 | Status |
|---|---:|---:|---:|---|
| Latência Fast-path (cálculo puro sem LLM) p50 / p95 | — | **0,37 ms** / **4,47 ms** | < 200 ms | **Atingida** |
| TTFT com LLM (modelo quente) p50 / p95 | 15–150 s | **144,1 ms** / **339,9 ms** | < 1.500 ms | **Atingida** |
| Resposta completa típica (≤ 160 tokens) p50 / p95 | 15–40 s | **452,2 ms** / **902,9 ms** | < 6.000 ms | **Atingida** |
| Throughput médio (GPU) | — | **61,2 tok/s** | — | Medido |
| VRAM utilizada / total | — | **2.012 MB / 4.096 MB** | ≤ 3.700 MB | **Atingida** |

## Fase v5.2 — Normalização + Extratores OOD + PoT/Pint + Catálogo + Projeto Certificado Lean 4 + RLVR (2026-12-28)

Medição 100% determinística offline (sem chamada LLM; `human_ood_test.jsonl` mantido estritamente cego durante o desenvolvimento):

| Conjunto | Itens | Routing Exato | Routing Parcial | Acerto Numérico | Abstenção Correta | Falsas Aprovações (Adv.) | p50 / p95 (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `golden_set.json` | 92 | **100.0%** | 100.0% | **100.0%** | **100.0%** | **0** | 0.054 / 24.114 |
| `human_ood_dev.jsonl` | 100 | **98.89%** | 98.89% | **97.06%** (68) | **90.0%** (10) | **0** / 10 | 1.405 / 6.495 |
| `human_ood_test.jsonl` *(cego)* | 100 | **82.22%** | 85.56% | **83.82%** (68) | **50.0%** (10) | **0** / 10 | 1.752 / 9.295 |

Delta real no conjunto **cego** (`human_ood_test.jsonl`, F3 v5.0 → v5.2):
- Routing Exato: `57.78%` → **`82.22%`** (`+24.44 pp`)
- Acerto Numérico: `48.53%` → **`83.82%`** (`+35.29 pp`, superando inclusive o roteador LLM F2 `79.41%` com latência ~455× menor)
- Abstenção Correta: `30.0%` → **`50.0%`** (`+20.0 pp`)
- Falsas Aprovações Adversariais: **`0 / 10`** (mantido)

## Fase v5.3 — Cascata Híbrida ONNX INT8 CPU + GTX 1650 + Lean 4 Foundations + Peterson Kt + RLVR 3k (2026-12-28)

Medição ao vivo no Dell G15 (Core i5 + ONNX INT8 `3,5 ms` + NVIDIA GeForce GTX 1650 4 GB VRAM com `qwen2.5:3b` acionado **somente** nos casos ambíguos via `--hybrid`; Lean 4 v4.37.1 ativo no kernel):

| Conjunto | Itens | Routing Exato | Routing Parcial | Acerto Numérico | Abstenção Correta | Falsas Aprovações (Adv.) | p50 / p95 (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `golden_set.json` | 92 | **100.0%** | 100.0% | **100.0%** | **100.0%** | **0** | 0.105 / 77.976 |
| `human_ood_dev.jsonl` *(híbrido)* | 100 | **98.89%** | 98.89% | **98.53%** (67/68) | **90.0%** (10) | **0** / 10 | 3.199 / 844.584 |
| `human_ood_test.jsonl` *(cego, híbrido)* | 100 | **91.11%** | **94.44%** | **94.12%** (64/68) | **80.0%** (10) | **0** / 10 | 3.438 / 1703.669 |

Delta real acumulado no conjunto **cego** (`human_ood_test.jsonl`, F3 v5.0 → v5.3 Híbrido):
- Routing Exato: `57.78%` → **`91.11%`** (`+33.33 pp`)
- Routing Parcial: `60.00%` → **`94.44%`** (`+34.44 pp`)
- Acerto Numérico: `48.53%` → **`94.12%`** (`+45.59 pp`, superando em +14,71 pp o LLM F2 puro `79.41%`)
- Paráfrases cegas (`paraphrase`, 25 itens): `68.0%` → **`96.0%`** (`+28.0 pp`)
- Abstenção Correta: `30.0%` → **`80.0%`** (`+50.0 pp`)
- Falsas Aprovações Adversariais: **`0 / 10`** (mantido)
- Latência p50: **`3.438 ms`** (~232× mais rápido que o roteador LLM F2 puro `797 ms`)
- Suíte de testes + Lean 4.37.1 nativo: **111/111 testes verdes** (0 erros, 0 `sorry`), incluindo `NovaForge.Foundations` (Lógica Formal, Teoria dos Números e Indução de Gauss) e dataset RLVR verificado de **3.000 amostras** (`novaforge_rlvr_v53_3000.jsonl`).


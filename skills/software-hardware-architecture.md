# Arquitetura de Software e Hardware

Guia técnico da interação entre código, CPU/GPU, hierarquia de memória e SO, voltado a sistemas enxutos (16 GB RAM / 4 GB VRAM).

## 1. Hierarquia de Memória e Localidade
| Nível | Capacidade Típica | Latência Aproximada | Característica Operacional |
| :--- | :--- | :--- | :--- |
| Registradores | ~KB | < 1 ns (1 ciclo) | Acesso direto pela ULA |
| Cache L1 (I/D) | 32–64 KB / núcleo | ~1 ns (3–4 ciclos) | Linha de cache de 64 bytes |
| Cache L2 / L3 | 256 KB–1 MB / 8–32 MB | ~4 ns / ~15–25 ns | L3 compartilhada entre núcleos |
| RAM (DDR4/DDR5) | 16 GB+ | ~60–100 ns | ~25–50 GB/s dual-channel |
| VRAM (GDDR6) | 4 GB (ex.: GPU NVIDIA compatível) | ~200+ ns | ~128–192 GB/s (alta banda) |
| SSD NVMe | 256 GB–2 TB | ~20–100 µs | Páginas 4 KB; mmap e WAL |

- **Localidade Espacial**: percorrer vetores contíguos (*Struct of Arrays*) aproveita linhas de cache de 64 B e *hardware prefetcher*.
- **Localidade Temporal**: manter estruturas quentes pequenas para residirem em L1/L2 reduz drasticamente *cache misses*.
- **Anti-padrão**: *pointer chasing* (listas encadeadas, árvores dispersas no heap) serializa acessos à RAM (~100 ns por salto) e desperdiça 90% da linha de cache.
- **False Sharing**: em threads paralelas, variáveis modificadas por núcleos diferentes na mesma linha de 64 B invalidam caches continuamente; alinhe contadores críticos.

## 2. Pipeline de CPU e Execução Moderna
- **Ciclo Superescalar**:
  - *Fetch $\to$ Decode $\to$ Rename/Dispatch $\to$ Execute (OoO) $\to$ Retire*.
  - Execução fora de ordem (*Out-of-Order*) oculta latência de memória mantendo múltiplas unidades funcionais ocupadas via *reorder buffer*.
- **Branch Prediction**:
  - Desvios previsíveis custam ~1 ciclo; *branch misprediction* descarta o pipeline (penalidade de 12–20 ciclos).
  - Em *hot loops*, preferir aritmética *branchless* ou ordenar condições pelo caso mais frequente.
- **SIMD & Vetorização**:
  - AVX2 (256 bits) / NEON (128 bits) operam múltiplos floats/inteiros por instrução (ex.: produto escalar de embeddings).
  - Evite dependências carregadas entre iterações (`loop-carried dependencies`) para habilitar autovetorização do compilador.

## 3. Arquitetura de GPU e Execução SIMT (CUDA / Vulkan)
- **Modelo SIMT (*Single Instruction, Multiple Threads*)**:
  - Threads agrupam-se em *warps* (32 em NVIDIA) ou *subgroups* (Vulkan) executando instruções em passo único.
  - **Warp Divergence**: ramos `if/else` distintos dentro do mesmo *warp* serializam a execução de ambos os caminhos.
- **Hierarquia de Memória na GPU**:
  - **Global (VRAM)**: gigabytes, alta latência; exige acessos **coalescidos** (threads consecutivas lendo endereços consecutivos).
  - **Shared Memory / L1 por SM**: dezenas de KB, baixíssima latência, usada para *tiling* de matrizes e redução intra-bloco.
  - **Registradores**: recurso escasso; excesso reduz ocupação (*occupancy*) de *warps* para ocultar latência da VRAM.

## 4. Gargalo de Largura de Banda na Inferência LLM
- **Fase Prefill vs. Fase Decode**:
  - **Prefill** (processar prompt): multiplicação matriz-matriz (*GEMM*) densa — **compute-bound**, escala com FLOPs.
  - **Decode** (gerar 1 token por passo): multiplicação matriz-vetor (*GEMV*, batch=1) — estritamente **memory-bandwidth bound**, pois lê todos os pesos ativos + KV-Cache para cada token.
- **Modelo Roofline**:
  - Intensidade aritmética $I = \frac{\mathrm{FLOPs}}{\mathrm{Bytes}}$. Em *decode*, $I \approx 1$–$2\ \mathrm{FLOP/B}$, limitando a velocidade a:
  $$\mathrm{tokens/s} \lesssim \frac{\text{Banda de Memória (GB/s)}}{\text{Tamanho dos Pesos Ativos (GB)}}$$
- **Custo do Offload Híbrido (PCIe)**:
  - Camadas fora da VRAM caem de ~128–192 GB/s (GDDR6) para ~25–40 GB/s (DDR4) via PCIe.
  - **Regra de ouro**: evite alternar modelos diferentes a cada sub-etapa (**zero thrashing**); agrupe trabalho por modelo antes de trocar pesos carregados.

## 5. Processos, Isolamento e Job Objects no Windows
- **Processos vs. Threads**:
  - Processos possuem espaço virtual isolado e evitam o GIL do Python; threads compartilham heap e descritores.
- **Windows Job Objects (`kernel32`)**:
  - `CreateJobObjectW` + `AssignProcessToJobObject` permitem impor limites rígidos de memória, tempo e a flag `JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE`.
  - Garante encerramento atômico de toda a árvore de subprocessos filhos caso o processo pai caia ou o timeout estoure (evitando processos zumbis).
- **Sandbox de Código e Matemática**:
  - Executar scripts não confiáveis em subprocesso dedicado com diretório temporário, `env` mínimo, sem rede e timeout curto.

## 6. Control Plane e Protocolos (HTTP / ASGI / SSE)
- **ASGI (Starlette + Uvicorn)**:
  - Loop assíncrono com baixa pegada (~30–60 MB RAM) servindo simultaneamente API JSON, UI estática e streaming.
- **Server-Sent Events (SSE)**:
  - Streaming unidirecional sobre HTTP (`Content-Type: text/event-stream`, `Cache-Control: no-cache`), mais simples e tolerante a proxies que WebSockets:
  ```text
  event: token
  data: {"text": "olá"}
  ```
- **Resiliência de Rede Local**:
  - Usar `httpx.AsyncClient` com timeouts granulares (`connect`, `read`), `AbortController`/cancelamento ao desconectar cliente e filas delimitadas para evitar acúmulo de requisições presas.

## 7. Design Enxuto para Hardware Modesto (16 GB RAM / 4 GB VRAM)
- **Orçamento de VRAM (4 GB)**:
  - Reservar no máximo ~3.0–3.5 GB para o modelo residente + KV-Cache, deixando margem para o compositor gráfico do Windows (DWM).
- **Estratégia de Conselho Sem Thrashing**:
  - Modelos compactos (`qwen3:4b` ~2.6 GB + `nomic-embed-text` ~274 MB) cabem juntos 100% na VRAM da GPU NVIDIA compatível.
  - Modelos maiores em `Q4_K_M` (`qwen2.5-coder:7b` ~4.7 GB, `deepseek-r1:8b` ~4.9 GB) operam em modo híbrido GPU+RAM e devem ser invocados sequencialmente sem ping-pong.
- **Pegada Mínima do Host**:
  - SQLite embarcado (zero servidor externo), assets web servidos sem Node.js/Electron em runtime e caches LRU limitados mantêm o Control Plane abaixo de ~150 MB de RAM.

## 8. Telemetria e Diagnóstico de Gargalos
- **Uso de Memória (`psutil`)**:
  - Monitorar RSS (*Resident Set Size*) do processo Control Plane e RAM disponível no sistema antes de acionar modelos híbridos.
  - Evitar vazamentos em buffers de streaming ou histórico sem paginação no SQLite.
- **Latência de Inferência (TTFT vs. TPOT)**:
  - **TTFT (*Time to First Token*)**: dominado pelo *prefill* do prompt + eventual carregamento de modelo (reduza `ctx_budget_tokens` e evite trocar modelos).
  - **TPOT (*Time per Output Token*)**: dominado por largura de banda de memória (reduza `max_tokens` desnecessários e use quantização `Q4_K_M`).
- **Diagnóstico de Thrashing**:
  - Sinais típicos: pico de leitura em disco (*pagefile*/swap), queda súbita de tokens/s (< 3 tok/s) e alternância frequente entre `qwen2.5-coder:7b` e `deepseek-r1:8b`.
  - Mitigação: executar todas as etapas de um mesmo papel em lote antes de passar o bastão ao próximo modelo.

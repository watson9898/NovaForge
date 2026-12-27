# Cânone de Linguagens de Programação e Engenharia de Software

Referência concisa de fundamentos teóricos, runtime, arquitetura limpa e boas práticas multi-linguagem para sistemas confiáveis.

## 1. Abstração e Modelos de Execução (SICP)
- **Três Pilares de Toda Linguagem**:
  - **Expressões primitivas**: valores, operadores e tipos básicos.
  - **Meios de combinação**: composição de funções, pipelines e estruturas compostas.
  - **Meios de abstração**: funções de ordem superior, *closures*, interfaces e tipos algébricos.
- **Substituição vs. Ambiente**:
  - Funções puras possuem **transparência referencial**: dependem apenas das entradas, facilitando testes unitários, memoização e paralelismo.
  - Estado mutável exige modelo de ambientes; isole efeitos colaterais na borda (*functional core, imperative shell*).
- **Estratégias de Avaliação**:
  - *Eager* (estrita, padrão em Python/C/Rust/TS): avalia argumentos antes da chamada.
  - *Lazy* (geradores, iteradores, *streams*): produz elementos sob demanda em $O(1)$ de memória para sequências grandes ou infinitas.

## 2. Algoritmos, Estruturas de Dados e Complexidade (CLRS)
- **Notação Assintótica**:
  - $O(g(n))$ (limite superior), $\Omega(g(n))$ (inferior), $\Theta(g(n))$ (justo) e análise amortizada (ex.: realocação exponencial em `list.append` / `Vec::push` resulta em $O(1)$ amortizado).
- **Estruturas Fundamentais e Trade-offs**:
  - **Hash Table**: busca/inserção $O(1)$ esperado, $O(n)$ pior caso; exige função de hash uniforme e *load factor* controlado.
  - **Árvores Balanceadas & B-Trees**: $O(\log n)$ garantido para busca e consultas por intervalo; B+Trees minimizam I/O de página (base do SQLite).
  - **Heaps & Grafos**: heap binário $O(\log n)$ para filas de prioridade; ordenação topológica $O(V+E)$ em DAGs; Dijkstra $O((V+E)\log V)$ sem arestas negativas.
- **Localidade vs. Assintótica**:
  - Para $n$ moderado, algoritmos $O(n\log n)$ em vetores contíguos vencem $O(n)$ baseado em nós dispersos devido à menor taxa de *cache misses*.

## 3. Compiladores, Parsers e ASTs
- **Fases do Compilador**:
  1. **Léxico**: transforma caracteres em *stream* de tokens via autômatos finitos.
  2. **Sintático (Parser)**: constrói a Árvore Sintática Abstrata (AST) via *Recursive Descent*, *Pratt parsing* (precedência de operadores) ou LR.
  3. **Semântico**: resolução de escopos, tabela de símbolos e verificação/inferência de tipos.
  4. **IR & Otimização**: forma SSA (*Static Single Assignment*), *constant folding*, eliminação de código morto (*DCE*) e *inlining*.
  5. **Codegen**: emissão de bytecode ou código de máquina nativo.
- **Análise Estática via AST**:
  - Usar `ast.parse` (Python) ou parsers formais em vez de regex frágil para validar sintaxe, auditar chamadas perigosas (`eval`, `exec`, `os.system`) e inspecionar assinaturas sem executar código.

## 4. Sistemas de Tipos e Gerenciamento de Memória
- **Classificação de Tipos**:
  - Estática vs. dinâmica; forte vs. fraca; nominal (classes/structs) vs. estrutural (`Protocol` em Python, interfaces TypeScript).
  - *Sum types* (`Result<T,E>`, `Optional`, uniões discriminadas) tornam estados inválidos irrepresentáveis.
- **Modelos de Memória**:
  - **Manual (`C/C++`)**: controle determinístico sem GC; riscos de *use-after-free*, *double free* e *buffer overflow*. Mitigação: RAII, `std::unique_ptr`, `std::span` e `-fsanitize=address,undefined`.
  - **Ownership & Borrowing (`Rust`)**: um único dono por valor; ou $N$ empréstimos imutáveis (`&T`) ou $1$ mutável (`&mut T`), eliminando *data races* em tempo de compilação.
  - **GC & Refcounting (`Python/V8`)**: contagem de referências + coletor cíclico (Python) ou GC geracional *tracing* (V8). Evite caches globais sem limite e ciclos em objetos com destrutores.

## 5. Concorrência, `asyncio`, Locks e Deadlocks
- **Modelo `asyncio` (Cooperativo)**:
  - Um único *event loop* alterna tarefas apenas em pontos `await`.
  - Jamais bloqueie o loop com I/O síncrono (`time.sleep`, `requests`) ou CPU pesado; delegue com `asyncio.to_thread` ou pool de processos.
- **Condições de Coffman para Deadlock**:
  1. Exclusão mútua;
  2. *Hold and wait*;
  3. Não-preempção;
  4. Espera circular.
  - Prevenção prática: **ordenação global de aquisição de locks**, transações curtas e timeouts obrigatórios (`asyncio.wait_for`).
- **Backpressure e Cancelamento**:
  - Use filas delimitadas (`asyncio.Queue(maxsize=N)`) e semáforos (`asyncio.Semaphore`) para limitar concorrência e impedir exaustão de RAM.
  - Trate `asyncio.CancelledError` limpando recursos sem engolir o cancelamento.

## 6. Clean Architecture & DDIA (Kleppmann)
- **Clean Architecture (Regra da Dependência)**:
  - Entidades e casos de uso no núcleo não importam frameworks HTTP, UI ou drivers de banco.
  - Adaptadores (Starlette, SQLite, clientes HTTP) implementam portas/protocolos definidos pelo domínio.
- **Consistência e Transações (DDIA)**:
  - ACID garante atomicidade e isolamento; em escritas concorrentes sob *Snapshot Isolation*, previna *write skew* serializando transações críticas (`BEGIN IMMEDIATE`).
  - Idempotência em operações de escrita (chaves de idempotência / `UPSERT`) evita duplicidade em retentativas.
- **SQLite WAL (Configuração Recomendada)**:
  - `PRAGMA journal_mode=WAL;` — leitores simultâneos sem bloquear o escritor único.
  - `PRAGMA synchronous=NORMAL;` — ótimo equilíbrio entre durabilidade e latência em WAL.
  - `PRAGMA busy_timeout=5000;` — evita falha imediata `SQLITE_BUSY` sob contenção breve.
  - `PRAGMA foreign_keys=ON;` — impõe integridade referencial em nível de engine.

## 7. Boas Práticas por Linguagem
- **Python**:
  - `from __future__ import annotations`, *type hints* explícitos, `@dataclass(frozen=True)` para objetos de valor, `pathlib.Path` e `subprocess.run(..., shell=False)`.
  - Evitar argumentos mutáveis padrão (`def f(x=[])`) e preferir gerenciadores de contexto (`with`).
- **C / C++**:
  - Compilar com `-Wall -Wextra -Werror`, preferir `std::string_view`, `std::vector` e RAII; validar comprimentos antes de cópias de buffer.
- **Rust**:
  - Propagar falhas com `?` (`Result<T, E>`), banir `.unwrap()` em caminhos de erro esperados, usar iteradores idiomáticos e isolar `unsafe` com invariantes provadas.
- **TypeScript**:
  - `"strict": true` e `"noUncheckedIndexedAccess": true`, evitar `any`, validar payloads JSON externos na borda e modelar fluxos com uniões discriminadas.
- **SQL**:
  - Usar exclusivamente *prepared statements* parametrizados (`?` / `$1`), criar índices compostos na ordem de seletividade (`WHERE` antes de `ORDER BY`) e auditar consultas com `EXPLAIN QUERY PLAN`.

## 8. Checklist Rápido de Qualidade de Código
- **Funções Coesas**: máximo ~30–40 linhas, retorno antecipado (*early return*) para reduzir aninhamento.
- **Zero Duplicação**: extrair helpers compartilhados quando dois blocos repetirem lógica ou contrato.
- **Fronteiras Explícitas**: validar entrada externa na borda (tipos, faixas, caminhos) e falhar rápido com mensagens claras.
- **Testabilidade**: manter lógica pura separada de I/O (rede, disco, clock) para testes determinísticos sem mocks frágeis.
- **Observabilidade**: logs estruturados sem vazar segredos/tokens, métricas de latência e códigos de saída consistentes na CLI.

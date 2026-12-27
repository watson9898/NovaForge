# CAD Paramétrico (Build123d), 3D Web (Three.js) e Padrões de Arquitetura

Referência técnica unificando modelagem CAD em Python (**Build123d**), fatiamento/render (**Bambu Studio** / **Blender 5.2.3**), **Three.js** com assets CC0, **Refactoring Guru**, **Roadmap.sh**, **Mermaid** e arquitetura edge (**NeuroSense ESP32** + Python).

## 1. CAD Paramétrico em Python com Build123d
- **Arquitetura Declarativa (*Context Builders* & *Algebra*)**:
  - `BuildPart`: contexto de sólido 3D B-Rep (kernel OpenCASCADE, geometria analítica exata).
  - `BuildSketch`: perfis 2D em planos (`Plane.XY`, faces selecionadas `part.faces().sort_by(Axis.Z)[-1]`).
  - Operações principais: `extrude`, `revolve`, `loft`, `sweep`, `fillet` (arredondamento) e `chamfer` (chanfro).
- **Exemplo Paramétrico Pronto para Bambu Studio (`.STEP` e `.STL`)**:
  ```python
  from build123d import (
      BuildPart, BuildSketch, Rectangle, Circle, Mode,
      extrude, fillet, chamfer, export_step, export_stl,
  )

  L, W, H, D_HOLE, CLEARANCE = 60.0, 40.0, 8.0, 5.0, 0.4  # folga FDM M5
  with BuildPart() as suporte:
      with BuildSketch():
          Rectangle(L, W)
          Circle((D_HOLE + CLEARANCE) / 2, mode=Mode.SUBTRACT)
      extrude(amount=H)
      fillet(suporte.edges().filter_by(lambda e: abs(e.length - H) < 1e-3), radius=3.0)
      chamfer(suporte.faces().sort_by().last.edges(), length=0.6)
  export_step(suporte.part, "suporte.step")
  export_stl(suporte.part, "suporte.stl")
  ```
- **Fluxo CAD $\to$ Impressão 3D / Render**:
  - Preferir **`.STEP`** ao importar no **Bambu Studio** (preserva arcos suaves sem facetas) e manter **`.STL`** para interoperabilidade.
  - Em peças FDM, parametrizar folgas ($+0{,}2\text{–}0{,}4\text{ mm}$) e espessura mínima múltipla do bico ($0{,}4\text{ mm}$).
  - Usar **Blender (5.2.3)** apenas para visualização, iluminação e animação de malhas — nunca para engenharia dimensional.

## 2. Visualização 3D Web com Three.js e Assets CC0
- **Cena Three.js Enxuta**:
  - `WebGLRenderer({ antialias: true })` com `outputColorSpace = SRGBColorSpace` e `toneMapping = ACESFilmicToneMapping`.
  - Iluminação baseada em imagem (**IBL**) via `PMREMGenerator` + mapa HDRI, combinada a `OrbitControls` com `enableDamping = true`.
  - Em hardware com **4 GB VRAM**, limitar texturas a `1024×1024` (`1K`) e descartar geometrias/materiais não usados (`dispose()`).
- **Fontes CC0 Recomendadas (Uso Comercial/Técnico Livre)**:
  - **Poly Haven**: HDRIs (`.hdr`/`.exr`) para reflexos realistas, texturas calibradas e modelos `.glb`.
  - **ambientCG**: conjuntos PBR completos (*Color*, *NormalGL*, *Roughness*, *Metallic*, *AO*) padronizados para `MeshStandardMaterial`.
  - **Kenney**: kits 2D/3D *low-poly* modulares e leves para prototipagem rápida de interfaces, painéis e gêmeos digitais.

## 3. Padrões de Projeto (Refactoring Guru) e Arquitetura Limpa
Aplicar padrões apenas quando reduzem acoplamento mensurável (seguir **YAGNI** e trilhas de fundamentos do **Roadmap.sh**):

| Padrão | Problema que Resolve | Quando Evitar (*Over-Engineering*) |
| :--- | :--- | :--- |
| **Strategy** | Alternar algoritmos em runtime (scoring, roteamento, filtro) | Quando há 1–2 variações simples que um `if` claro resolve |
| **Observer** | Publicar eventos de telemetria/SSE para múltiplos assinantes | Quando existe apenas um consumidor síncrono direto |
| **Adapter** | Padronizar drivers heterogêneos (Serial, Modbus, MQTT) | Quando você controla integralmente o produtor e o consumidor |
| **Factory** | Instanciar conectores/modelos por configuração ou tipo | Quando `Classe(**cfg)` direto não exige lógica de seleção |
| **Circuit Breaker** | Proteger o sistema abrindo circuito após falhas seguidas de I/O | Em funções puras locais ou sem dependência externa instável |
| **Blackboard / Control Plane** | Coordenar múltiplos agentes/etapas sobre estado persistente | Em fluxos lineares simples de 2 ou 3 chamadas fixas |

## 4. Diagramas Arquiteturais com Mermaid
Usar blocos `mermaid` concisos para documentar contratos e fluxos em specs e PRs (sem tags HTML e com rótulos complexos entre aspas):
- **`flowchart LR`**: topologia hardware $\to$ ingestão $\to$ persistência $\to$ UI:
  ```mermaid
  flowchart LR
      ESP["ESP32 (ADC/I2C)"] -->|MQTT / JSON| ING["Ingestor Async Python"]
      ING --> RISK["Motor de Risco (Histerese)"]
      RISK --> DB["SQLite WAL"]
      RISK -->|SSE| UI["Dashboard Web / Three.js"]
  ```
- **`sequenceDiagram`**: handshake HTTP/SSE, cancelamento e timeouts.
- **`stateDiagram-v2`**: máquina de estados de sensores e *circuit breakers*:
  ```mermaid
  stateDiagram-v2
      [*] --> CLOSED
      CLOSED --> OPEN: "falhas >= limite"
      OPEN --> HALF_OPEN: "cooldown expirado"
      HALF_OPEN --> CLOSED: "sonda OK"
      HALF_OPEN --> OPEN: "falha na sonda"
  ```

## 5. Arquitetura Edge/Embarcada (ESP32 + Motor de Risco Python)
Referência aplicada a telemetria contínua (como *NeuroSense ESP32* e monitoramento preditivo industrial):
1. **Firmware Embarcado (ESP32)**:
   - Amostragem em taxa fixa por *timer* de hardware ($I^2C$/SPI/ADC) gravando em *ring buffer* (evitar alocação dinâmica no *loop*).
   - Transporte leve via **MQTT**, **WebSocket** ou **Serial/HTTP JSON** com *timestamp* monotônico e *hardware watchdog* ativo.
2. **Motor de Risco Local em Python (Control Plane)**:
   - Separar tarefa assíncrona de ingestão da tarefa de análise (RMS, FFT, tendência térmica) para não perder pacotes.
   - Aplicar validação de sanidade física (sensor desconectado/saturado) e **histerese temporal** (ex.: $N$ janelas consecutivas acima do limiar antes de emitir alerta, evitando *flapping*).
3. **Resiliência Offline e Observabilidade**:
   - Persistir eventos críticos localmente em **SQLite WAL** com fila circular limitada, garantindo operação autônoma mesmo sem rede.
   - Expor estado de saúde (`/health`) com latência de fila, taxa de amostragem efetiva e último *heartbeat* do dispositivo.

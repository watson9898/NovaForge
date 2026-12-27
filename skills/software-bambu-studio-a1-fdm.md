# Bambu Studio & Bambu Lab A1 (Bico 0.4 mm): Fatiamento FDM e Zero-Suporte

Guia operacional para fatiamento no **Bambu Studio** (`C:\Program Files\Bambu Studio\bambu-studio.exe`) e projeto geométrico otimizado para a impressora **Bambu Lab A1 (volume 256×256×256 mm, bico 0.4 mm)**.

## 1. Executável Local e Fatiamento via CLI
- **Exemplo de caminho**: `C:\Program Files\Bambu Studio\bambu-studio.exe`.
- **Automação Reproduzível (Organizar Mesa e Exportar `.3MF`)**:
  ```powershell
  & "C:\Program Files\Bambu Studio\bambu-studio.exe" `
    --load-settings "perfil_maquina_a1.json;perfil_processo_020.json" `
    --load-filaments "pla_generico.json" `
    --arrange 1 --orient 1 --slice 0 `
    --export-3mf "projeto_pronto.3mf" "peca_a.stl" "peca_b.stl"
  ```
- **Flags Úteis da CLI**:
  - `--load-settings`: carrega JSONs de máquina e processo (separados por `;`).
  - `--load-filaments`: associa perfis de filamento (PLA/PETG/TPU).
  - `--arrange 1`: distribui automaticamente as peças na mesa PEI sem colisões.
  - `--export-3mf`: grava o pacote completo `.3MF` pronto para abrir ou enviar via Bambu Connect / LAN Mode.
- **Preferência de Formato**: importar `.STEP` (de Build123d) preserva arcos perfeitos sem facetas; `.STL` binário funciona universalmente desde que esteja em **milímetros (mm)** e *manifold*.

## 2. Regras Geométricas Zero-Suporte (*Design for FDM*)
Projetar peças que dispensam suportes economiza filamento, elimina marcas de remoção e evita falhas de impressão:
- **Ângulo Máximo de *Overhang***: manter balanços em **$\le 42^\circ$** em relação à vertical (margem de segurança sobre os $45^\circ$ clássicos para a alta velocidade da A1).
- **Pontes (*Bridges*) Curtas**: limitar vãos horizontais sem apoio a **$\le 15\text{–}20\text{ mm}$**, garantindo ancoragem sólida nas duas extremidades e orientação reta.
- **Bases Chanfradas em vez de *Fillets***: na interface com a mesa ($Z = 0$), substituir arredondamentos inferiores por **chanfros de $45^\circ$** (`0.6–1.2 mm`), evitando *overhang* extremo nas primeiras camadas e *elephant's foot*.
- **Furos Horizontais**: usar perfil em **gota (*teardrop*)** ou hexágono acima de $\varnothing 6\text{ mm}$ para impedir queda de teto no topo do furo.
- **Espessura Mínima e Tolerâncias**: paredes $\ge 1{,}2\text{–}1{,}6\text{ mm}$ (3–4 linhas de bico `0.4 mm`) e folgas de encaixe de **`0.20–0.40 mm`**.

## 3. Parâmetros Recomendados para Bambu Lab A1 (Bico 0.4 mm)
| Parâmetro | Valor Recomendado | Objetivo Técnico |
| :--- | :--- | :--- |
| **Altura de Camada** | `0.16 mm` (detalhe) ou `0.20 mm` (padrão) | Equilíbrio entre resolução Z e tempo de impressão |
| **Primeira Camada** | `0.20 mm` (velocidade reduzida `~50 mm/s`) | Aderência uniforme na placa texturizada PEI |
| **Paredes (Perímetros)** | `3` paredes (`~1.26 mm` efetivos) | Resistência mecânica (impacta mais que *infill* alto) |
| **Camadas Topo / Base** | `4` a `5` camadas sólidas (`~0.8–1.0 mm`) | Evita *pillowing* e fecha superfícies com rigidez |
| **Preenchimento (*Infill*)** | **Gyroid `15%`** (ou `20%–25%` estrutural) | Isotropia multidirecional sem cruzamentos no mesmo plano |
| **Velocidade Parede Externa** | **`90 mm/s`** | Reduz *ringing*/ghosting e melhora precisão dimensional |
| **Adesão (*Brim*)** | **Brim `5 mm`** (contorno externo, gap `0.1 mm`) | Previne *warping* em peças altas ou área de contato estreita |
| **Costura (*Seam*)** | `Aligned` ou `Back` | Oculta a linha de início/fim de perímetro |

## 4. Materiais, Mesa PEI, Suportes de Último Caso e Anisotropia Mecânica
- **Anisotropia Z (Regra Estrutural)**: a adesão entre camadas Z é menor que ao longo dos filamentos depositados em XY. Oriente suportes, ganchos e braços submetidos a flexão/tração de modo que o esforço atue **paralelo ao plano da mesa XY**.
- **PLA vs. PETG na Bambu Lab A1**:
  - **PLA**: mesa texturizada PEI a `60–65 °C`, bico `210–220 °C`, ventoinha auxiliar/peça alta após camada 2 (`100%`) para *overhangs* limpos e pontes firmes.
  - **PETG**: mesa PEI a `70–80 °C`, bico `240–255 °C`, ventoinha moderada (`30–50%`) e velocidade volumétrica menor para evitar *stringing* e delaminação.
  - **Limpeza da Placa PEI**: lavar periodicamente com detergente neutro e água morna (álcool isopropílico apenas não remove resíduos de gordura acumulada).
- **Quando Suporte for Inevitável**: preferir tipo **Tree (Auto / Organic)** apenas *On build plate only*, ângulo limite `30°`, distância Z superior `0.20 mm` (igual a 1 camada) e `2–3` camadas de interface para destaque limpo com alicate.
- **Calibração Dimensional Rápida**: antes de imprimir lotes funcionais com roscas ou rolamentos, imprimir cubo/furo de teste de `20 mm` e ajustar *X-Y hole compensation* (`+0.05 a +0.15 mm`) caso furos internos encolham.

## 5. Estratégias de Impressão Multi-Peça e Qualidade Superficial
- **Sequência por Objeto vs. por Camada**:
  - **Por Camada (*By Layer*)**: padrão para múltiplas peças baixas; otimiza troca de temperatura e reduz tempo de viagem quando peças estão próximas.
  - **Por Objeto (*By Object*)**: imprime uma peça completa antes de iniciar a próxima (ideal para evitar perda total do lote se uma peça soltar, respeitando a folga da cabeça de impressão da A1).
- **Prevenção de *Warping* e *Stringing***:
  - Manter filamento seco (especialmente PETG/TPU; umidade causa bolhas, estalos e perda de resistência).
  - Evitar correntes de ar direto sobre a mesa aberta da A1 durante peças grandes em PLA/PETG.
  - Usar *Arachne* como gerador de paredes para textos finos e paredes com espessura variável sem lacunas internas.
- **Redução de *Ringing* e Acabamento**: calibrar aceleração de parede externa (`3000–5000 mm/s²`) quando a superfície exigir reflexo uniforme sem *ghosting*.

## 6. Checklist de Pré-Impressão no Bambu Studio
1. Conferir se não há aviso de **arestas não-manifold** (usar *Fix Model* se necessário) e confirmar unidades em **mm** dentro do volume `256×256×256 mm`.
2. Posicionar a **maior face plana** na mesa (`Place on Face`), verificar se o primeiro contato está sólido em $Z = 0$ e ajustar a posição da costura (*Seam*).
3. Ativar **Dynamic Flow Calibration** e **Auto Bed Leveling** antes de peças mecânicas com encaixes de precisão.
4. Inspecionar camada a camada na aba **Preview** (tipos de linha, *overhangs* e velocidade) garantindo zero **ilhas flutuantes no ar** e folgas respeitadas antes de exportar o `.3MF` ou enviar à A1.
5. Conferir estimativa de massa de filamento (g), tempo total e presença do *brim* nas peças de base estreita.

## 7. Diagnóstico Rápido de Defeitos na Bambu Lab A1
| Sintoma na Peça | Causa Provável | Correção no Bambu Studio |
| :--- | :--- | :--- |
| Cantos levantando (*Warping*) | Mesa fria/suja ou ausência de *brim* | Lavar PEI com detergente e ativar *brim* `5 mm` |
| Fiapos finos (*Stringing*) | Filamento úmido ou retração baixa | Secar filamento e reduzir temperatura em `5–10 °C` |
| *Elephant's foot* na base | Primeira camada muito esmagada | Aplicar *Elephant foot compensation* (`0.15 mm`) |
| Furos apertados demais | Contração térmica e parede interna | Ajustar *X-Y hole compensation* (`+0.1 mm`) |
| Topo poroso (*Pillowing*) | Poucas camadas de topo sobre *infill* aberto | Aumentar para `5` camadas de topo e *infill* $\ge 15\%$ |

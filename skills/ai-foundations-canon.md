# Cânone de Fundamentos da Inteligência Artificial

Guia técnico compacto da evolução dos fundamentos clássicos de IA até LLMs modernos, otimizado para chunking FTS5/RAG (seções `##` de 200–400 tokens).

## 1. Origens, Computabilidade e Teoria da Informação
- **Turing (1950) & Agentes Racionais (Russell & Norvig, *AIMA*)**:
  - Do Teste de Turing (imitabilidade operacional) ao conceito de agente racional que seleciona ações maximizando utilidade esperada $\mathbb{E}[U]$.
  - Ambientes reais impõem observabilidade parcial, estocasticidade, dinamismo e *bounded rationality* (otimalidade sob orçamento finito de tempo/memória).
- **Shannon (1948) — Entropia**:
  - Incerteza média de uma variável aleatória discreta $X$:
  $$H(X) = -\sum_{x} p(x)\log_2 p(x) \quad \text{(bits)}$$
- **Entropia Cruzada & Divergência KL**:
  - Entropia cruzada: $H(p, q) = -\sum_x p(x)\log q(x) = H(p) + D_{\mathrm{KL}}(p \parallel q)$.
  - Divergência de Kullback-Leibler: $D_{\mathrm{KL}}(p \parallel q) = \sum_x p(x)\log\frac{p(x)}{q(x)} \ge 0$ (assimétrica: $D_{\mathrm{KL}}(p\parallel q) \neq D_{\mathrm{KL}}(q\parallel p)$).
  - Minimizar *cross-entropy* em classificação e pré-treino autoregressivo de LLMs equivale a minimizar $D_{\mathrm{KL}}$ entre a distribuição empírica dos dados e o modelo.

## 2. Busca Heurística e Planejamento (*AIMA*)
- **Busca Não-Informada**:
  - **BFS**: completo e ótimo para custo unitário; complexidade de tempo e memória $O(b^d)$.
  - **DFS**: memória $O(bm)$, não completo em grafos com ciclos ou profundidade infinita.
  - **Iterative Deepening (IDS)**: combina otimalidade de BFS com memória linear $O(bd)$.
- **Busca Informada — Algoritmo A\***:
  - Avalia nós por $f(n) = g(n) + h(n)$ (custo acumulado + heurística até o objetivo).
  - **Admissibilidade** ($0 \le h(n) \le h^*(n)$): garante solução ótima em busca em árvore.
  - **Consistência / Monotonicidade** ($h(n) \le c(n,n') + h(n')$): garante $f(n)$ não-decrescente e otimalidade em grafo sem reabrir nós fechados.
- **MCTS (*Monte Carlo Tree Search*)**:
  - Quatro fases: Seleção via UCT ($\frac{Q}{N} + c\sqrt{\frac{\ln N_p}{N}}$), Expansão, Simulação (*rollout*) e Retropropagação.
  - Base moderna de planejamento em espaços grandes e inferência *Tree-of-Thought*.

## 3. Inferência Probabilística e Aprendizado Bayesiano (Bishop, *PRML*)
- **Teorema de Bayes**:
  $$P(\theta \mid D) = \frac{P(D \mid \theta)P(\theta)}{P(D)}$$
  - Separa verossimilhança (*likelihood*), conhecimento prévio (*prior*, atua como regularizador) e evidência marginal.
- **MLE vs. MAP vs. Inferência Bayesiana**:
  - **MLE**: maximiza $\log P(D \mid \theta)$ (propenso a *overfitting* com poucos dados).
  - **MAP**: maximiza $\log P(D \mid \theta) + \log P(\theta)$ (prior Gaussiano $\leftrightarrow$ L2; prior Laplace $\leftrightarrow$ L1).
  - **Inferência Variacional**: aproxima a posterior intratável por $q(\theta)$ maximizando a $\mathrm{ELBO}$ (equivalente a minimizar $D_{\mathrm{KL}}(q(\theta)\parallel p(\theta\mid D))$).
- **Redes Bayesianas (DAGs)**:
  - Fatoram a conjunta pela regra da cadeia estrutural: $P(X_1,\dots,X_n) = \prod_i P(X_i \mid \mathrm{Pa}(X_i))$.
  - Exploram independência condicional (*d-separation*) para inferência exata (eliminação de variáveis) ou aproximada (MCMC / Gibbs sampling).

## 4. Do Perceptron ao Deep Learning (Goodfellow et al.)
- **Perceptron (Rosenblatt) e Limite Linear**:
  - $y = \mathrm{sign}(w^\top x + b)$ converge garantidamente apenas para conjuntos linearmente separáveis (incapaz de resolver XOR, Minsky & Papert).
- **MLPs e Backpropagation**:
  - Composição diferenciável de camadas afins + não-linearidades (ReLU, GELU, SiLU/SwiGLU).
  - Gradientes calculados via regra da cadeia (modo reverso / *autodiff*) em $O(1)$ passagens pelo grafo computacional.
- **Otimização e Estabilidade Profunda**:
  - **Otimizadores**: SGD + Momentum e **AdamW** (*decoupled weight decay*, separando regularização da escala adaptativa do gradiente).
  - **Normalização & Residuais**: inicialização Xavier/He preserva variância; LayerNorm/RMSNorm estabilizam ativações; conexões residuais ($x + F(x)$) permitem fluxo direto de gradiente mitigando *vanishing gradients*.

## 5. Transformers e Self-Attention (Vaswani et al., 2017)
- **Scaled Dot-Product Attention**:
  $$\mathrm{Attention}(Q,K,V) = \mathrm{softmax}\!\left(\frac{QK^\top}{\sqrt{d_k}} + M\right)V$$
  - O fator $1/\sqrt{d_k}$ mantém variância unitária antes do softmax evitando gradientes nulos; $M$ aplica máscara causal ($-\infty$ para $j > i$).
- **MHA, GQA e RoPE**:
  - **MHA**: múltiplas cabeças projetam subespaços sintáticos e semânticos em paralelo.
  - **GQA (*Grouped-Query Attention*)**: compartilha cabeças $K,V$ entre grupos de $Q$, reduzindo drasticamente o KV-Cache.
  - **RoPE (*Rotary Position Embeddings*)**: codifica distância relativa por rotação ortogonal de pares de dimensões no plano complexo.
- **Métricas e Amostragem**:
  - Perplexidade: $\mathrm{PPL} = \exp\!\big(-\frac{1}{N}\sum_{t=1}^N \log P(x_t \mid x_{<t})\big)$.
  - Decodificação: temperatura $T$ escala logits; *top-k*, *top-p* (nucleus) e *min-p* podam a cauda mantendo coerência.

## 6. Aprendizado por Reforço e Bandits (Sutton & Barto)
- **MDP e Equação de Bellman**:
  - Tupla $(\mathcal{S}, \mathcal{A}, P, R, \gamma)$; função de valor ótima: $V^*(s) = \max_a \sum_{s'} P(s'|s,a)[R(s,a,s') + \gamma V^*(s')]$.
- **Exploração vs. Explotação — Multi-Armed Bandits**:
  - **UCB1**: escolhe braço $\arg\max_a \big(\hat{\mu}_a + c\sqrt{\frac{\ln t}{N_a}}\big)$, atingindo arrependimento logarítmico $O(\ln T)$.
  - **LinUCB (Contextual Bandit)**: dado contexto $x_t$, estima $\hat{r}_a = \theta_a^\top x_t + \alpha\sqrt{x_t^\top A_a^{-1} x_t}$ com $A_a = D_a^\top D_a + \lambda I$. Excelente para rotear modelos e ranquear *skills* por histórico de sucesso.
- **Alinhamento de LLMs**:
  - **PPO/RLHF**: maximiza recompensa penalizada por $D_{\mathrm{KL}}(\pi_\theta \parallel \pi_{\mathrm{ref}})$ para evitar *reward hacking*.
  - **DPO**: otimiza diretamente sobre pares $(y_w, y_l)$ sem modelo de recompensa separado; **GRPO** usa *baseline* relativa ao grupo para raciocínio verificável.

## 7. RAG Híbrido: FTS5 + Embeddings Densos
- **Busca Léxica (BM25 / SQLite FTS5)**:
  - Alta precisão em identificadores exatos, nomes de API, fórmulas e termos raros; índice invertido local com custo sublinear.
- **Busca Semântica (Vetorial)**:
  - Embeddings densos (ex.: `nomic-embed-text`) capturam sinonímia e paráfrase via similaridade cosseno: $\cos(u,v) = \frac{u \cdot v}{\|u\|\|v\|}$.
- **Fusão Híbrida (RRF — *Reciprocal Rank Fusion*)**:
  $$\mathrm{RRF}(d) = \sum_{r \in \{\mathrm{FTS5}, \mathrm{Vec}\}} \frac{1}{k + \mathrm{rank}_r(d)}, \quad k \approx 60$$
  - Combina rankings heterogêneos sem exigir normalização de *scores* incompatíveis.
- **Chunking Consciente de Estrutura**:
  - Fatiar por cabeçalhos `##` (250–450 tokens) preserva unidades semânticas inteiras dentro de orçamentos rígidos de contexto (ex.: 2048–4096 tokens).

## 8. Quantização GGUF e KV-Cache em Hardware Modesto
- **Quantização de Pesos (GGUF)**:
  - Comprime pesos FP16 (2 B/parâm.) em blocos quantizados com fatores de escala: `Q4_K_M` (~0.56 B/parâm.), `Q5_K_M` (~0.68 B), `Q8_0` (~1.06 B).
  - Reduz tráfego de memória em ~3–4× preservando ~98–99% da capacidade de raciocínio em modelos 4B–8B.
- **KV-Cache**:
  - Armazena tensores $K, V$ já processados para evitar recomputação $O(T^2)$ na geração autoregressiva:
  $$\mathrm{Mem}_{\mathrm{KV}} = 2 \cdot L \cdot n_{\mathrm{kv\_heads}} \cdot d_{\mathrm{head}} \cdot T \cdot \mathrm{bytes}$$
- **Disciplina de Contexto**:
  - Manter prompts enxutos e janelas `ctx` calibradas (2048–4096) evita vazamento do KV-Cache para RAM via PCIe e garante *throughput* estável em GPUs de 4 GB VRAM.

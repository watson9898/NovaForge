# Skills Aprendidas (`skills/learned/`)

Esta pasta armazena **skills promovidas automaticamente pela memória evolutiva do NovaForge**.

## Como funciona a promoção automática
1. Durante execuções reais (`ask`, `serve`, ciclos *Architect $\to$ Coder $\to$ Critic $\to$ Verifier*), soluções bem-sucedidas, correções recorrentes e padrões verificados são registrados como lições no banco SQLite (`data/novaforge.db`).
2. Quando uma lição atinge estabilidade e recorrência comprovadas (validadas por testes/verificador e pontuação de utilidade via *Bandit* contextual), o motor evolutivo do NovaForge promove o conhecimento consolidado para um arquivo `.md` estruturado neste diretório.
3. Uma vez aqui, a skill passa a ser indexada automaticamente no mecanismo híbrido **FTS5 + Embeddings** junto às skills canônicas de `skills/`, tornando-se reutilizável offline em futuras tarefas.

> **Nota**: Não é necessário editar estes arquivos manualmente, embora você possa revisá-los, refiná-los ou removê-los caso deseje ajustar o comportamento aprendido do sistema.

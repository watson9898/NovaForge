# Código Limpo, Mínimo e Sem Over-Engineering

> Princípio YAGNI: a menor mudança que resolve o problema completo é a melhor mudança.

## Regras Práticas
- **Simplicidade primeiro:** prefira funções pequenas, diretas e legíveis a abstrações/classes genéricas criadas para "uso futuro".
- **Sem dependências desnecessárias:** use a biblioteca padrão do Python quando ela resolve com clareza.
- **Erros explícitos:** valide entradas na fronteira (tipos, unidades, valores finitos) e falhe com mensagem clara em vez de retornar valores silenciosamente errados.
- **Contratos curtos:** ao gerar código para o usuário, entregue o trecho completo e executável, com 1 exemplo de uso ou teste unitário mínimo.

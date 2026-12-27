# Debugging Sistemático (Fluxo de Engenharia)

> Regra de ouro: nunca proponha correção antes de identificar a causa raiz com evidência.

## 4 Fases Obrigatórias
1. **Reproduzir e isolar:** leia a mensagem de erro e o stack trace completos; confirme a entrada mínima que dispara o bug.
2. **Identificar causa raiz:** rastreie o dado inválido até a origem (não mascare o sintoma com `try/except: pass` ou regex remendada).
3. **Hipótese única e correção mínima:** altere apenas o ponto que corrige a causa raiz; evite refatorações paralelas durante um bugfix.
4. **Verificar e travar regressão:** rode o teste que falhava + a suíte existente; se falhar 2 vezes seguidas, pare e reavalie a arquitetura em vez de empilhar remendos.

# Disciplina de Verificação Antes de Responder

> Evidência antes de afirmação: nunca declare "corrigido", "exato" ou "passou" sem resultado medido.

## Checklist Obrigatório
1. **Números e unidades:** todo cálculo físico, conversão SI ou resultado numérico deve vir da ferramenta determinística (`math_sandbox` / `units`), nunca de estimativa mental.
2. **Dados faltantes:** se faltar parâmetro físico essencial (ex.: resistência, base rígida/flexível, incerteza padrão), **abstenha-se e pergunte** em vez de presumir valores.
3. **Zero contradição interna:** não escreva dois valores incompatíveis para a mesma grandeza; se mostrar arredondamento, declare explicitamente ao lado do valor verificado (ex.: `4840 W (ou cerca de 5 kW)`).
4. **Honestidade sobre limites:** prosa conceitual sem cálculo ou fonte local deve ser apresentada como explicação teórica, não como medição certificada.
5. **Provas formais em Lean 4:** nunca declare um teorema provado se houver `sorry`, `admit` ou `axiom` customizado; execute o verificador `lean` e corrija todos os erros/objetivos não resolvidos antes de concluir.

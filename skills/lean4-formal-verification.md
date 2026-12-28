# Verificação Formal em Lean 4 (Ciclo IA ↔ Kernel)

> O **Lean 4** (criado por Leonardo de Moura) é um assistente de provas e linguagem funcional que verifica matematicamente cada passo de uma demonstração. No NovaForge, ele fecha o ciclo de verificação formal: a IA propõe a prova, o kernel do Lean checa e os erros voltam para correção automática.

## Regras Fail-Closed do NovaForge
1. **Zero `sorry` ou `admit`:** uma prova com `sorry` compila com aviso mas **não prova nada**; o NovaForge bloqueia automaticamente.
2. **Zero `axiom` customizado:** não introduza axiomas arbitrários para "forçar" uma demonstração.
3. **Kernel puro (`strict_kernel`):** evite `unsafe`, `@[implemented_by]`, `@[extern]` e `native_decide`; prefira `rfl`, `simp`, `omega`, `decide`, `intro`, `exact`, `cases`, `induction`.
4. **Conferência de enunciado:** verifique sempre se o teorema formalizado traduz fielmente o problema físico ou matemático original.

## Táticas Nativas do Lean 4 Puro (sem precisar baixar Mathlib)
- `rfl` — igualdade definicional (ex.: `2 + 2 = 4`, identidades estruturais).
- `omega` — aritmética linear exata sobre `Nat` e `Int` (desigualdades, divisões por constante, fatores de segurança escalados, limites operacionais).
- `decide` — proposições decidíveis finitas.
- `simp [def1, def2]` — simplificação por reescrita de definições e lemas.
- `intro h` / `exact h` / `apply h` — introdução e aplicação de hipóteses.
- `cases x` / `induction n with | zero => ... | succ k ih => ...` — análise de casos e indução estrutural.
- `constructor` — provar conjunções `A ∧ B` ou estruturas.

## Exemplos Verificáveis em Lean 4 Puro

### 1. Identidade algébrica / aritmética exata
```lean
theorem rpm_1770_eq_29_5_hz : (17700 : Nat) = 60 * 295 := by
  omega
```

### 2. Invariante de fator de segurança estrutural
```lean
theorem safety_margin_preserved
    (allowable actual1 actual2 fs : Nat)
    (h_safe : allowable ≥ fs * actual2)
    (h_less : actual1 ≤ actual2) :
    allowable ≥ fs * actual1 := by
  have hmul : fs * actual1 ≤ fs * actual2 := Nat.mul_le_mul_left fs h_less
  omega
```

### 3. Usando a biblioteca local do NovaForge (`lean/NovaForge`)
```lean
import NovaForge

example : NovaForge.Units.dimMul NovaForge.Units.dimCurrent NovaForge.Units.dimResistance =
    NovaForge.Units.dimVoltage :=
  NovaForge.Units.dim_ohm_law
```

## Ferramentas no NovaForge
- **Terminal:** `/provar <código ou arquivo.lean ou JSON>` e `/perfil formal`
- **CLI:** `python -m nova_forge lean --code "theorem t : 2 + 2 = 4 := by rfl"` ou `python -m nova_forge lean '{"op":"safety_factor","allowable":250,"actual":100,"min_fs":1.5}'`
- **MCP:** ferramenta `novaforge_lean_verify`
- **Diagnóstico:** `/doctor` ou `python -m nova_forge lean --status`

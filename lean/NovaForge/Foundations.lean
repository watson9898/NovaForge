/-
  NovaForge.Foundations — Matemática Pura e Lógica Formal em Lean 4
  Zero dependências externas (compila 100% offline no kernel Lean 4).
  Base formal que conecta Lógica (Aristóteles / Leibniz), Teoria dos Números e Álgebra.
-/

namespace NovaForge.Foundations

-- ============================================================================
-- 1. Lógica Formal & Silogística (Ponte para Filosofia Rigorosa)
-- ============================================================================

/-- Modus Ponens: se P implica Q e P é verdadeiro, então Q é verdadeiro. -/
theorem modus_ponens {P Q : Prop} (hpq : P → Q) (hp : P) : Q :=
  hpq hp

/-- Modus Tollens: se P implica Q e Q é falso, então P é falso. -/
theorem modus_tollens {P Q : Prop} (hpq : P → Q) (hnq : ¬ Q) : ¬ P :=
  fun hp => hnq (hpq hp)

/-- Silogismo Hipotético (Barbara / Transitividade da Implicação):
    se P → Q e Q → R, então P → R. -/
theorem hypothetical_syllogism {P Q R : Prop} (hpq : P → Q) (hqr : Q → R) : P → R :=
  fun hp => hqr (hpq hp)

/-- Lei de De Morgan (negação da disjunção). -/
theorem de_morgan_or {P Q : Prop} : ¬ (P ∨ Q) ↔ (¬ P ∧ ¬ Q) := by
  constructor
  · intro h
    exact ⟨fun hp => h (Or.inl hp), fun hq => h (Or.inr hq)⟩
  · intro ⟨hnp, hnq⟩ hpq
    cases hpq with
    | inl hp => exact hnp hp
    | inr hq => exact hnq hq

-- ============================================================================
-- 2. Teoria dos Números (Divisibilidade e Paridade)
-- ============================================================================

/-- Transitividade da divisibilidade em números naturais: se a | b e b | c, então a | c. -/
theorem dvd_trans_nat {a b c : Nat} (hab : a ∣ b) (hbc : b ∣ c) : a ∣ c := by
  rcases hab with ⟨k1, hk1⟩
  rcases hbc with ⟨k2, hk2⟩
  refine ⟨k1 * k2, ?_⟩
  rw [hk2, hk1, Nat.mul_assoc]

/-- A soma de dois números pares é par. -/
theorem even_add_even {m n : Nat} (hm : ∃ a, m = 2 * a) (hn : ∃ b, n = 2 * b) :
    ∃ c, m + n = 2 * c := by
  rcases hm with ⟨a, rfl⟩
  rcases hn with ⟨b, rfl⟩
  exact ⟨a + b, by omega⟩

/-- O produto de um número par por qualquer natural é par. -/
theorem even_mul_any {m n : Nat} (hm : ∃ a, m = 2 * a) :
    ∃ c, m * n = 2 * c := by
  rcases hm with ⟨a, rfl⟩
  exact ⟨a * n, by rw [Nat.mul_assoc]⟩

-- ============================================================================
-- 3. Álgebra, Indução e Desigualdades
-- ============================================================================

/-- Soma dos primeiros n naturais: 2 * sum(n) = n * (n + 1) (Fórmula de Gauss por indução). -/
def sumTo : Nat → Nat
  | 0 => 0
  | n + 1 => sumTo n + (n + 1)

theorem gauss_sum_formula (n : Nat) : 2 * sumTo n = n * (n + 1) := by
  induction n with
  | zero => rfl
  | succ k ih =>
    simp only [sumTo]
    have h1 : 2 * (sumTo k + (k + 1)) = 2 * sumTo k + 2 * (k + 1) := by omega
    rw [h1, ih]
    have h2 : k * (k + 1) + 2 * (k + 1) = (k + 1) * (k + 2) := by
      rw [Nat.mul_comm k (k + 1), Nat.mul_comm 2 (k + 1), ← Nat.mul_add]
    exact h2

/-- Todo quadrado de um número inteiro é não-negativo: ∀ a ∈ ℤ, a² ≥ 0. -/
theorem int_sq_nonneg (a : Int) : a * a ≥ 0 := by
  cases a with
  | ofNat n => exact Int.natCast_nonneg (n * n)
  | negSucc n =>
    have h : Int.negSucc n * Int.negSucc n = Int.ofNat ((n + 1) * (n + 1)) := by rfl
    rw [h]
    exact Int.natCast_nonneg _

/-- Desigualdade quadrática fundamental em inteiros: para todo x, y ∈ ℤ, x² + y² ≥ 2xy. -/
theorem square_sum_ge_two_mul (x y : Int) : x * x + y * y ≥ 2 * (x * y) := by
  have h : (x - y) * (x - y) ≥ 0 := int_sq_nonneg (x - y)
  have hexp : (x - y) * (x - y) = x * x - 2 * (x * y) + y * y := by
    rw [Int.sub_mul, Int.mul_sub, Int.mul_sub]
    have hxy : y * x = x * y := Int.mul_comm y x
    rw [hxy]
    omega
  omega

end NovaForge.Foundations

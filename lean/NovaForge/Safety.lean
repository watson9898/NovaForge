/-
  NovaForge.Safety — Invariantes Formais de Segurança Estrutural e Elétrica em Lean 4
-/

namespace NovaForge.Safety

/-- Critério inteiro exato de fator de segurança: `allowable ≥ fs * actual`. -/
def meetsSafetyFactor (allowable actual fs : Nat) : Prop :=
  allowable ≥ fs * actual

/-- Aumentar a tensão/capacidade admissível preserva a certificação de segurança. -/
theorem safety_factor_monotone_allowable
    {allow1 allow2 actual fs : Nat}
    (h_safe : meetsSafetyFactor allow1 actual fs)
    (h_le : allow1 ≤ allow2) :
    meetsSafetyFactor allow2 actual fs := by
  unfold meetsSafetyFactor at *
  omega

/-- Reduzir a solicitação atuante preserva a certificação de segurança. -/
theorem safety_factor_monotone_load
    {allowable act1 act2 fs : Nat}
    (h_safe : meetsSafetyFactor allowable act2 fs)
    (h_le : act1 ≤ act2) :
    meetsSafetyFactor allowable act1 fs := by
  unfold meetsSafetyFactor at *
  have hmul : fs * act1 ≤ fs * act2 := Nat.mul_le_mul_left fs h_le
  omega

/-- Se o critério passa com fator de segurança `fs2 ≥ fs1`, então passa também para `fs1`. -/
theorem safety_factor_implies_lower_fs
    {allowable actual fs1 fs2 : Nat}
    (h_safe : meetsSafetyFactor allowable actual fs2)
    (h_le : fs1 ≤ fs2) :
    meetsSafetyFactor allowable actual fs1 := by
  unfold meetsSafetyFactor at *
  have hmul : fs1 * actual ≤ fs2 * actual := Nat.mul_le_mul_right actual h_le
  omega

/-- Resistência equivalente em série nunca é menor que cada resistor individual. -/
theorem series_resistance_ge_parts (r1 r2 : Nat) :
    r1 + r2 ≥ r1 ∧ r1 + r2 ≥ r2 := by
  omega

/-- Equilíbrio estático de viga biapoiada sob carga central simétrica `P = 2 * R`:
    a soma das reações nos apoios equivale exatamente à carga aplicada. -/
theorem simply_supported_symmetric_equilibrium (reaction load : Nat)
    (h_sym : load = 2 * reaction) :
    reaction + reaction = load := by
  omega

/-- Margem operacional segura: valor dentro de `[low, high]` respeita qualquer envelope mais amplo. -/
theorem operating_envelope_widening
    {val low1 high1 low2 high2 : Int}
    (h_in : low1 ≤ val ∧ val ≤ high1)
    (h_low : low2 ≤ low1)
    (h_high : high1 ≤ high2) :
    low2 ≤ val ∧ val ≤ high2 := by
  omega

end NovaForge.Safety

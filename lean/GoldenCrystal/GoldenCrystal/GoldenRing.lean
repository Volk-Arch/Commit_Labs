module

/-!
# GoldenRing: The ring Z[τ], Galois conjugation, and absence of null intervals.
Self-contained Lean 4 core (zero external dependencies, zero `sorry`).
An element `a + b*τ ∈ Z[τ]` is represented by `(a, b) : Int × Int`, using `τ² = τ + 1`,
with Galois conjugate `σ(a + bτ) = (a + b) - bτ` (since `τ' = 1 - τ`).
-/

@[expose] public section

namespace GoldenCrystal

structure ZTau where
  a : Int
  b : Int
  deriving DecidableEq, Repr

namespace ZTau

def zero   : ZTau := ⟨0, 0⟩
def one    : ZTau := ⟨1, 0⟩
def tau    : ZTau := ⟨0, 1⟩
def tauInv : ZTau := ⟨-1, 1⟩   -- τ⁻¹ = τ - 1

def add  (x y : ZTau) : ZTau := ⟨x.a + y.a, x.b + y.b⟩
def sub  (x y : ZTau) : ZTau := ⟨x.a - y.a, x.b - y.b⟩
def neg  (x : ZTau)   : ZTau := ⟨-x.a, -x.b⟩
def mul  (x y : ZTau) : ZTau :=
  ⟨x.a * y.a + x.b * y.b, x.a * y.b + x.b * y.a + x.b * y.b⟩
def conj (x : ZTau)   : ZTau := ⟨x.a + x.b, -x.b⟩
def norm (x : ZTau)   : Int  := x.a * x.a + x.a * x.b - x.b * x.b

instance : Add ZTau := ⟨add⟩
instance : Sub ZTau := ⟨sub⟩
instance : Neg ZTau := ⟨neg⟩
instance : Mul ZTau := ⟨mul⟩

theorem tau_sq : mul tau tau = add tau one := by decide
theorem tau_mul_inv : mul tau tauInv = one := by decide

theorem conj_involutive (x : ZTau) : conj (conj x) = x := by
  cases x with | mk a b => simp [conj]; omega

theorem mul_conj_eq_norm (x : ZTau) : mul x (conj x) = ⟨norm x, 0⟩ := by
  cases x with | mk a b =>
  simp [mul, conj, norm]
  have h0 : a * (a + b) = a * a + a * b := Int.mul_add a a b
  have h1 : b * (a + b) = b * a + b * b := Int.mul_add b a b
  have h2 : a * (-b) = -(a * b) := Int.mul_neg a b
  have h3 : b * (-b) = -(b * b) := Int.mul_neg b b
  have h4 : b * a = a * b := Int.mul_comm b a
  constructor <;> omega

theorem four_mul_norm (x : ZTau) :
    4 * norm x = (2 * x.a + x.b) * (2 * x.a + x.b) - 5 * (x.b * x.b) := by
  cases x with | mk a b =>
  simp [norm]
  have h1 : (2 * a + b) * (2 * a + b) = (2 * a) * (2 * a) + (2 * a) * b + b * (2 * a) + b * b := by
    rw [Int.add_mul, Int.mul_add, Int.mul_add]; omega
  have h2 : (2 * a) * (2 * a) = 4 * (a * a) := by
    rw [Int.mul_assoc, Int.mul_left_comm a 2 a, ← Int.mul_assoc]; omega
  have h3 : (2 * a) * b = 2 * (a * b) := Int.mul_assoc 2 a b
  have h4 : b * (2 * a) = 2 * (a * b) := by rw [Int.mul_comm b (2 * a), Int.mul_assoc]
  omega

private theorem mod5_zero_of_sq (m : Int) (h0 : (m * m) % 5 = 0) : m % 5 = 0 := by
  have hlt := Int.emod_lt_of_pos m (by decide : (0 : Int) < 5)
  have hge := Int.emod_nonneg m (by decide : (5 : Int) ≠ 0)
  rw [Int.mul_emod] at h0
  have rc : m % 5 = 0 ∨ m % 5 = 1 ∨ m % 5 = 2 ∨ m % 5 = 3 ∨ m % 5 = 4 := by omega
  rcases rc with r | r | r | r | r
  · exact r
  · simp [r] at h0
  · simp [r] at h0
  · simp [r] at h0
  · simp [r] at h0

/-- Theorem (Absence of Null Pairs in Z[τ]):
    `a² + ab - b² = 0 ↔ a = 0 ∧ b = 0`.
    Hence every nonzero element of Z[τ] has `|N(x)| ≥ 1` (Golden Inequality). -/
theorem norm_eq_zero_iff (a b : Int) :
    a * a + a * b - b * b = 0 ↔ a = 0 ∧ b = 0 := by
  constructor
  · intro h
    suffices ∀ n : Nat, ∀ x y : Int, x.natAbs + y.natAbs = n →
        x * x + x * y - y * y = 0 → x = 0 ∧ y = 0 by
      exact this (a.natAbs + b.natAbs) a b rfl h
    intro n
    induction n using Nat.strongRecOn with
    | ind n ih =>
      intro x y hsz hxy
      by_cases hn : n = 0
      · subst hn
        exact ⟨Int.natAbs_eq_zero.mp (by omega), Int.natAbs_eq_zero.mp (by omega)⟩
      · have h4 : (2 * x + y) * (2 * x + y) = 5 * (y * y) := by
          have e := four_mul_norm ⟨x, y⟩; simp [norm] at e; omega
        have hdu : (2 * x + y) % 5 = 0 := mod5_zero_of_sq (2 * x + y) (by rw [h4]; exact Int.mul_emod_right 5 (y * y))
        let u := (2 * x + y) / 5
        have hu : 2 * x + y = 5 * u := by omega
        have h5 : 5 * (5 * (u * u)) = 5 * (y * y) := by
          calc 5 * (5 * (u * u)) = (5 * u) * (5 * u) := by
                  rw [Int.mul_assoc, Int.mul_left_comm u 5 u, ← Int.mul_assoc]
            _ = (2 * x + y) * (2 * x + y) := by rw [← hu]
            _ = 5 * (y * y) := h4
        have hyy : y * y = 5 * (u * u) := by omega
        have hdy : y % 5 = 0 := mod5_zero_of_sq y (by rw [hyy]; exact Int.mul_emod_right 5 (u * u))
        have hdx : x % 5 = 0 := by omega
        let x' := x / 5; let y' := y / 5
        have hx5 : x = 5 * x' := by omega
        have hy5 : y = 5 * y' := by omega
        have hsm : x'.natAbs + y'.natAbs < n := by
          have ha : x.natAbs = 5 * x'.natAbs := by rw [hx5, Int.natAbs_mul]; rfl
          have hb : y.natAbs = 5 * y'.natAbs := by rw [hy5, Int.natAbs_mul]; rfl
          omega
        have hq : x' * x' + x' * y' - y' * y' = 0 := by
          have e1 : (5 * x') * (5 * x') = 25 * (x' * x') := by
            rw [Int.mul_assoc, Int.mul_left_comm x' 5 x', ← Int.mul_assoc]; rfl
          have e2 : (5 * x') * (5 * y') = 25 * (x' * y') := by
            rw [Int.mul_assoc, Int.mul_left_comm x' 5 y', ← Int.mul_assoc]; rfl
          have e3 : (5 * y') * (5 * y') = 25 * (y' * y') := by
            rw [Int.mul_assoc, Int.mul_left_comm y' 5 y', ← Int.mul_assoc]; rfl
          have h25 : 25 * (x' * x' + x' * y' - y' * y') = x * x + x * y - y * y := by
            rw [hx5, hy5, Int.mul_sub, Int.mul_add, e1, e2, e3]
          omega
        have ⟨hx0, hy0⟩ := ih (x'.natAbs + y'.natAbs) hsm x' y' rfl hq
        exact ⟨by omega, by omega⟩
  · rintro ⟨rfl, rfl⟩; simp

end ZTau
end GoldenCrystal

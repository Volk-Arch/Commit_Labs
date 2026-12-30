module

/-!
# GoldenQuasicrystal.Ring: Ring `Z[τ]`, Galois Conjugation, Absence of Null Elements, and 1D Aperiodicity
-/

@[expose] public section

namespace GoldenQuasicrystal

structure ZTau where
  a : Int
  b : Int
  deriving DecidableEq, Repr

namespace ZTau

def zero : ZTau := ⟨0, 0⟩
def one : ZTau := ⟨1, 0⟩
def tau : ZTau := ⟨0, 1⟩
def tauInv : ZTau := ⟨-1, 1⟩
def add (x y : ZTau) : ZTau := ⟨x.a + y.a, x.b + y.b⟩
def sub (x y : ZTau) : ZTau := ⟨x.a - y.a, x.b - y.b⟩
def neg (x : ZTau) : ZTau := ⟨-x.a, -x.b⟩
def mul (x y : ZTau) : ZTau :=
  ⟨x.a * y.a + x.b * y.b, x.a * y.b + x.b * y.a + x.b * y.b⟩
def conj (x : ZTau) : ZTau := ⟨x.a + x.b, -x.b⟩
def norm (x : ZTau) : Int := x.a * x.a + x.a * x.b - x.b * x.b
def scale (k : Int) (x : ZTau) : ZTau := ⟨k * x.a, k * x.b⟩

def isPos (x : ZTau) : Prop :=
  let s := 2 * x.a + x.b
  (0 ≤ s ∧ 0 ≤ x.b ∧ (s ≠ 0 ∨ x.b ≠ 0)) ∨
  (0 < s ∧ x.b < 0 ∧ s * s > 5 * (x.b * x.b)) ∨
  (s < 0 ∧ 0 < x.b ∧ 5 * (x.b * x.b) > s * s)

theorem four_mul_norm (x : ZTau) :
    4 * norm x = (2 * x.a + x.b) * (2 * x.a + x.b) - 5 * (x.b * x.b) := by
  cases x with | mk a b =>
  simp only [norm]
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
        have hdu : (2 * x + y) % 5 = 0 :=
          mod5_zero_of_sq (2 * x + y) (by rw [h4]; exact Int.mul_emod_right 5 (y * y))
        let u := (2 * x + y) / 5
        have hu : 2 * x + y = 5 * u := by omega
        have h5 : 5 * (5 * (u * u)) = 5 * (y * y) := by
          calc 5 * (5 * (u * u)) = (5 * u) * (5 * u) := by
                  rw [Int.mul_assoc, Int.mul_left_comm u 5 u, ← Int.mul_assoc]
            _ = (2 * x + y) * (2 * x + y) := by rw [← hu]
            _ = 5 * (y * y) := h4
        have hyy : y * y = 5 * (u * u) := by omega
        have hdy : y % 5 = 0 :=
          mod5_zero_of_sq y (by rw [hyy]; exact Int.mul_emod_right 5 (u * u))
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

theorem norm_ne_zero_of_ne_zero (x : ZTau) (hx : x ≠ zero) : norm x ≠ 0 := by
  intro hz
  have h0 := (norm_eq_zero_iff x.a x.b).mp hz
  cases x with | mk a b =>
  simp only at h0
  apply hx
  simp [zero, h0.1, h0.2]

theorem scale_norm (k : Int) (x : ZTau) :
    norm (scale k x) = (k * k) * norm x := by
  cases x with | mk a b =>
  simp only [scale, norm]
  have h1 : (k * a) * (k * a) = (k * k) * (a * a) := by ac_rfl
  have h2 : (k * a) * (k * b) = (k * k) * (a * b) := by ac_rfl
  have h3 : (k * b) * (k * b) = (k * k) * (b * b) := by ac_rfl
  rw [h1, h2, h3, Int.mul_sub, Int.mul_add]

theorem aperiodic_1d (T : ZTau) (hT : T ≠ zero) (R : Nat) :
    (norm (scale (R + 1 : Int) T)).natAbs > R * R := by
  have hnorm_ne : norm T ≠ 0 := norm_ne_zero_of_ne_zero T hT
  have hpos : (norm T).natAbs ≥ 1 := by omega
  have hsc := scale_norm (R + 1 : Int) T
  rw [hsc, Int.natAbs_mul]
  have hk : ((R + 1 : Int) * (R + 1 : Int)).natAbs = (R + 1) * (R + 1) := by
    rw [Int.natAbs_mul]
    have h1 : ((R + 1 : Int)).natAbs = R + 1 := by omega
    rw [h1]
  rw [hk]
  have hmul : (R + 1) * (R + 1) * 1 ≤ (R + 1) * (R + 1) * (norm T).natAbs :=
    Nat.mul_le_mul_left ((R + 1) * (R + 1)) hpos
  have hgt : R * R < (R + 1) * (R + 1) := by
    have : (R + 1) * (R + 1) = R * R + 2 * R + 1 := by
      rw [Nat.add_mul, Nat.mul_add, Nat.mul_add]; omega
    omega
  omega

theorem conj_ne_zero_of_ne_zero (x : ZTau) (hx : x ≠ zero) : conj x ≠ zero := by
  intro hz
  cases x with | mk a b =>
  simp [conj, zero] at hz
  apply hx
  simp [zero]
  omega

theorem conj_sub (x y : ZTau) : conj (sub x y) = sub (conj x) (conj y) := by
  cases x; cases y; simp [conj, sub]; constructor <;> omega

theorem conj_mul (x y : ZTau) : conj (mul x y) = mul (conj x) (conj y) := by
  cases x with | mk x1 x2 =>
  cases y with | mk y1 y2 =>
  simp [conj, mul]
  constructor
  · simp only [Int.add_mul, Int.mul_add, Int.neg_mul, Int.mul_neg]; omega
  · simp only [Int.add_mul, Int.mul_add, Int.neg_mul, Int.mul_neg]; omega

theorem neg_sub_eq_add_neg (x y : ZTau) : neg (sub x y) = add (neg x) y := by
  cases x; cases y; simp [neg, sub, add]; constructor <;> omega

theorem neg_mul_left (x y : ZTau) : neg (mul x y) = mul (neg x) y := by
  cases x; cases y; simp [neg, mul, Int.neg_mul]; constructor <;> omega

theorem neg_conj_tau : neg (conj tau) = tauInv := by decide

end ZTau

theorem no_null_elements_ztau_proof (x : ZTau) :
    ZTau.norm x = 0 ↔ x = ZTau.zero := by
  cases x with | mk a b =>
  simp only [ZTau.norm, ZTau.zero, ZTau.mk.injEq]
  exact ZTau.norm_eq_zero_iff a b

end GoldenQuasicrystal

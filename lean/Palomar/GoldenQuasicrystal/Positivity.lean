module

public import GoldenQuasicrystal.Ring

/-!
# GoldenQuasicrystal.Positivity: Exact Real Positivity in `Z[τ]` via Integer Inequalities
-/

@[expose] public section

namespace GoldenQuasicrystal
namespace ZTau

private theorem sq_gt_of_pos_gt {u v : Int} (hu : 0 ≤ u) (hv : 0 ≤ v) (h : u * u > v * v) : u > v := by
  by_cases hlt : v < u
  · exact hlt
  · have hle : u ≤ v := by omega
    have h2 : u * u ≤ v * u := Int.mul_le_mul_of_nonneg_right hle hu
    have h3 : v * u ≤ v * v := Int.mul_le_mul_of_nonneg_left hle hv
    omega

private theorem sq_le_of_nonneg_le {u v : Int} (hu : 0 ≤ u) (h : u ≤ v) : u * u ≤ v * v := by
  have hv : 0 ≤ v := by omega
  have h1 : u * u ≤ v * u := Int.mul_le_mul_of_nonneg_right h hu
  have h2 : v * u ≤ v * v := Int.mul_le_mul_of_nonneg_left h hv
  omega

private theorem mul_sq_pos_cancel {k x y : Int} (hk : 0 < k) (h : k * x > k * y) : x > y := by
  by_cases hlt : y < x
  · exact hlt
  · have hle : x ≤ y := by omega
    have h2 : k * x ≤ k * y := Int.mul_le_mul_of_nonneg_left hle (by omega)
    omega

private theorem sq_strict_pos {a : Int} (ha : a ≠ 0) : a * a > 0 := by
  rcases Int.lt_trichotomy a 0 with hlt | rfl | hgt
  · have hn : -a > 0 := by omega
    have hmul : (-a) * (-a) > 0 := Int.mul_pos hn hn
    rw [Int.neg_mul_neg] at hmul
    exact hmul
  · exact absurd rfl ha
  · exact Int.mul_pos hgt hgt

theorem isPos_sq_of_ne_zero (x : ZTau) (hx : x ≠ zero) : isPos (mul x x) := by
  have hnorm_ne : norm x ≠ 0 := norm_ne_zero_of_ne_zero x hx
  have hnorm_sq_pos : norm x * norm x > 0 := sq_strict_pos hnorm_ne
  cases x with | mk a b =>
  simp only [isPos, mul]
  let s := 2 * (a * a + b * b) + (a * b + b * a + b * b)
  let v := a * b + b * a + b * b
  change (0 ≤ s ∧ 0 ≤ v ∧ (s ≠ 0 ∨ v ≠ 0)) ∨
         (0 < s ∧ v < 0 ∧ s * s > 5 * (v * v)) ∨
         (s < 0 ∧ 0 < v ∧ 5 * (v * v) > s * s)
  have h2s : 2 * s = (2 * a + b) * (2 * a + b) + 5 * (b * b) := by
    have h1 : (2 * a + b) * (2 * a + b) = 4 * (a * a) + 4 * (a * b) + b * b := by
      simp only [Int.add_mul, Int.mul_add]
      have _ := Int.mul_comm b a
      have _ : (2 * a) * (2 * a) = 4 * (a * a) := by ac_rfl
      have _ : (2 * a) * b = 2 * (a * b) := by ac_rfl
      have _ : b * (2 * a) = 2 * (a * b) := by ac_rfl
      omega
    have _ := Int.mul_comm b a
    dsimp only [s]; omega
  have hs_pos : 0 < s := by
    have hsq1 : 0 ≤ (2 * a + b) * (2 * a + b) := by
      by_cases h0 : 2 * a + b = 0
      · simp [h0]
      · have := sq_strict_pos h0; omega
    have hsq2 : 0 ≤ b * b := by
      by_cases h0 : b = 0
      · simp [h0]
      · have := sq_strict_pos h0; omega
    by_cases h0 : b = 0
    · by_cases ha0 : a = 0
      · exact absurd (by simp [zero, ha0, h0]) hx
      · have hne1 : 2 * a + b ≠ 0 := by omega
        have := sq_strict_pos hne1; omega
    · have := sq_strict_pos h0; omega
  by_cases hv : 0 ≤ v
  · left; exact ⟨by omega, hv, Or.inl (by omega)⟩
  · right; left
    refine ⟨hs_pos, by omega, ?_⟩
    have h4n : s * s - 5 * (v * v) = 4 * (norm ⟨a, b⟩ * norm ⟨a, b⟩) := by
      simp only [norm, s, v]
      have hab : b * a = a * b := Int.mul_comm b a
      rw [hab]
      simp only [Int.add_mul, Int.mul_add, Int.sub_mul, Int.mul_sub]
      have e1 : (a * a) * (b * b) = (a * b) * (a * b) := by ac_rfl
      have e2 : (b * b) * (a * a) = (a * b) * (a * b) := by ac_rfl
      have e3 : (a * a) * (a * b) = a * (a * (a * b)) := by ac_rfl
      have e4 : (a * b) * (a * a) = a * (a * (a * b)) := by ac_rfl
      have e5 : (b * b) * (a * b) = b * (b * (a * b)) := by ac_rfl
      have e6 : (a * b) * (b * b) = b * (b * (a * b)) := by ac_rfl
      have e7 : 2 * (a * a) * (2 * (a * a)) = 4 * ((a * a) * (a * a)) := by ac_rfl
      have e8 : 2 * (b * b) * (2 * (b * b)) = 4 * ((b * b) * (b * b)) := by ac_rfl
      have e9 : 2 * (a * a) * (2 * (b * b)) = 4 * ((a * b) * (a * b)) := by ac_rfl
      have e10 : 2 * (b * b) * (2 * (a * a)) = 4 * ((a * b) * (a * b)) := by ac_rfl
      have e11 : 2 * (a * a) * (a * b) = 2 * (a * (a * (a * b))) := by ac_rfl
      have e12 : (a * b) * (2 * (a * a)) = 2 * (a * (a * (a * b))) := by ac_rfl
      have e13 : 2 * (b * b) * (a * b) = 2 * (b * (b * (a * b))) := by ac_rfl
      have e14 : (a * b) * (2 * (b * b)) = 2 * (b * (b * (a * b))) := by ac_rfl
      have e15 : 2 * (a * a) * (b * b) = 2 * ((a * b) * (a * b)) := by ac_rfl
      have e16 : (b * b) * (2 * (a * a)) = 2 * ((a * b) * (a * b)) := by ac_rfl
      have e17 : 2 * (b * b) * (b * b) = 2 * ((b * b) * (b * b)) := by ac_rfl
      have e18 : (b * b) * (2 * (b * b)) = 2 * ((b * b) * (b * b)) := by ac_rfl
      omega
    omega

theorem isPos_tauInv_mul (y : ZTau) (hy : isPos y) : isPos (mul tauInv y) := by
  have hy_ne : y ≠ zero := by
    intro h0; subst h0; simp [isPos, zero] at hy
  have hnorm_ne : norm y ≠ 0 := norm_ne_zero_of_ne_zero y hy_ne
  have h4 := four_mul_norm y
  cases y with | mk u v =>
  simp only [isPos, mul, tauInv] at hy h4 ⊢
  generalize hs_def : 2 * u + v = s at hy h4
  let s' := 2 * (-1 * u + 1 * v) + (-1 * v + 1 * u + 1 * v)
  let b' := -1 * v + 1 * u + 1 * v
  change (0 ≤ s' ∧ 0 ≤ b' ∧ (s' ≠ 0 ∨ b' ≠ 0)) ∨
         (0 < s' ∧ b' < 0 ∧ s' * s' > 5 * (b' * b')) ∨
         (s' < 0 ∧ 0 < b' ∧ 5 * (b' * b') > s' * s')
  have hs' : s' = 2 * v - u := by dsimp only [s']; omega
  have hb' : b' = u := by dsimp only [b']; omega
  have h2s' : 2 * s' = 5 * v - s := by omega
  have h2b' : 2 * b' = s - v := by omega
  have hdiff : s' * s' - 5 * (b' * b') = 5 * (v * v) - s * s := by
    rw [hs', hb', ← hs_def]
    have h1 : (2 * v - u) * (2 * v - u) = 4 * (v * v) - 4 * (u * v) + u * u := by
      simp only [Int.sub_mul, Int.mul_sub]
      have _ := Int.mul_comm v u
      have _ : (2 * v) * (2 * v) = 4 * (v * v) := by ac_rfl
      have _ : (2 * v) * u = 2 * (u * v) := by ac_rfl
      have _ : u * (2 * v) = 2 * (u * v) := by ac_rfl
      omega
    have h2 : (2 * u + v) * (2 * u + v) = 4 * (u * u) + 4 * (u * v) + v * v := by
      simp only [Int.add_mul, Int.mul_add]
      have _ := Int.mul_comm v u
      have _ : (2 * u) * (2 * u) = 4 * (u * u) := by ac_rfl
      have _ : (2 * u) * v = 2 * (u * v) := by ac_rfl
      have _ : v * (2 * u) = 2 * (u * v) := by ac_rfl
      omega
    omega
  have hne_sq : s * s ≠ 5 * (v * v) := by omega
  rcases Int.lt_trichotomy (s * s) (5 * (v * v)) with hlt | heq | hgt
  · have hv_pos : 0 < v := by
      rcases hy with ⟨hs0, hv0, _⟩ | ⟨hs0, hv0, hsq⟩ | ⟨_, hv0, _⟩
      · by_cases hvz : v = 0
        · subst hvz; have := sq_le_of_nonneg_le (by omega : (0 : Int) ≤ 0) (by omega : (0 : Int) ≤ s); omega
        · omega
      · omega
      · exact hv0
    have hs'_pos : 0 < s' := by
      by_cases hpos : 0 < s'
      · exact hpos
      · have h5v_le : 5 * v ≤ s := by omega
        have h25 : (5 * v) * (5 * v) ≤ s * s := sq_le_of_nonneg_le (by omega) h5v_le
        have h25e : (5 * v) * (5 * v) = 25 * (v * v) := by ac_rfl
        have hv2 : v * v > 0 := Int.mul_pos hv_pos hv_pos
        omega
    by_cases hb0 : 0 ≤ b'
    · left; exact ⟨by omega, hb0, Or.inl (by omega)⟩
    · right; left; exact ⟨hs'_pos, by omega, by omega⟩
  · exact absurd heq hne_sq
  · have hs_pos : 0 < s := by
      rcases hy with ⟨hs0, hv0, hne⟩ | ⟨hs0, _, _⟩ | ⟨_, _, hsq⟩
      · by_cases hsz : s = 0
        · have hv2 : 0 ≤ v * v := by
            by_cases h0 : v = 0
            · simp [h0]
            · have := sq_strict_pos h0; omega
          simp [hsz] at hgt; omega
        · omega
      · exact hs0
      · omega
    have hb'_pos : 0 < b' := by
      by_cases hpos : 0 < b'
      · exact hpos
      · have hs_le : s ≤ v := by omega
        have hsq : s * s ≤ v * v := sq_le_of_nonneg_le (by omega) hs_le
        have hv2 : 0 ≤ v * v := by
          by_cases h0 : v = 0
          · simp [h0]
          · have := sq_strict_pos h0; omega
        omega
    by_cases hs'0 : 0 ≤ s'
    · left; exact ⟨hs'0, by omega, Or.inr (by omega)⟩
    · right; right; exact ⟨by omega, hb'_pos, by omega⟩

private theorem cross_gt {A B C D : Int} (hA : 0 < A) (hB : 0 < B) (hC : 0 < C) (hD : 0 < D)
    (h1 : A * A > 5 * (B * B)) (h2 : 5 * (C * C) > D * D) : A * C > B * D := by
  have hc2 : 0 < C * C := Int.mul_pos hC hC
  have hb2 : 0 < B * B := Int.mul_pos hB hB
  have m1 : (A * A) * (C * C) > (5 * (B * B)) * (C * C) := Int.mul_lt_mul_of_pos_right h1 hc2
  have m2 : (5 * (C * C)) * (B * B) > (D * D) * (B * B) := Int.mul_lt_mul_of_pos_right h2 hb2
  have e1 : (A * A) * (C * C) = (A * C) * (A * C) := by ac_rfl
  have e2 : (5 * (B * B)) * (C * C) = (5 * (C * C)) * (B * B) := by ac_rfl
  have e3 : (D * D) * (B * B) = (B * D) * (B * D) := by ac_rfl
  have hsq : (A * C) * (A * C) > (B * D) * (B * D) := by omega
  exact sq_gt_of_pos_gt (by have := Int.mul_pos hA hC; omega) (by have := Int.mul_pos hB hD; omega) hsq

private theorem add_case2_case3 {s1 b1 s2 b2 : Int}
    (hs1 : 0 < s1) (hb1 : b1 < 0) (hsq1 : s1 * s1 > 5 * (b1 * b1))
    (hs2 : s2 < 0) (hb2 : 0 < b2) (hsq2 : 5 * (b2 * b2) > s2 * s2) :
    (0 ≤ s1 + s2 ∧ 0 ≤ b1 + b2 ∧ (s1 + s2 ≠ 0 ∨ b1 + b2 ≠ 0)) ∨
    (0 < s1 + s2 ∧ b1 + b2 < 0 ∧ (s1 + s2) * (s1 + s2) > 5 * ((b1 + b2) * (b1 + b2))) ∨
    (s1 + s2 < 0 ∧ 0 < b1 + b2 ∧ 5 * ((b1 + b2) * (b1 + b2)) > (s1 + s2) * (s1 + s2)) := by
  let A := s1
  let B := -b1
  let C := b2
  let D := -s2
  have hA : 0 < A := hs1
  have hB : 0 < B := by dsimp only [B]; omega
  have hC : 0 < C := hb2
  have hD : 0 < D := by dsimp only [D]; omega
  have h1 : A * A > 5 * (B * B) := by
    have : B * B = b1 * b1 := Int.neg_mul_neg b1 b1
    dsimp only [A] at *; omega
  have h2 : 5 * (C * C) > D * D := by
    have : D * D = s2 * s2 := Int.neg_mul_neg s2 s2
    dsimp only [C] at *; omega
  have hcross : A * C > B * D := cross_gt hA hB hC hD h1 h2
  by_cases hs : 0 ≤ s1 + s2
  · by_cases hb : 0 ≤ b1 + b2
    · left
      refine ⟨hs, hb, ?_⟩
      by_cases h1z : s1 + s2 = 0
      · right
        intro h2z
        have heq1 : A = D := by dsimp only [A, D]; omega
        have heq2 : B = C := by dsimp only [B, C]; omega
        rw [heq1, heq2] at h1
        omega
      · exact Or.inl h1z
    · right; left
      have hAD : A - D > 0 := by
        have hBC : B > C := by dsimp only [B, C]; omega
        by_cases hpos : 0 < A - D
        · exact hpos
        · have hAD0 : A = D := by dsimp only [A, D] at *; omega
          rw [hAD0] at hcross
          have hlt : D * C < D * B := Int.mul_lt_mul_of_pos_left hBC hD
          have : B * D = D * B := Int.mul_comm B D
          omega
      refine ⟨by dsimp only [A, D] at hAD; omega, by omega, ?_⟩
      have hBC : B - C > 0 := by dsimp only [B, C]; omega
      have hlin : B * (A - D) > A * (B - C) := by
        have e1 : B * (A - D) = B * A - B * D := Int.mul_sub B A D
        have e2 : A * (B - C) = A * B - A * C := Int.mul_sub A B C
        have e3 : B * A = A * B := Int.mul_comm B A
        omega
      have hsq : (B * (A - D)) * (B * (A - D)) > (A * (B - C)) * (A * (B - C)) := by
        have hp1 : 0 < A * (B - C) := Int.mul_pos hA hBC
        have hp2 : 0 < B * (A - D) := by omega
        have m1 : (A * (B - C)) * (A * (B - C)) < (B * (A - D)) * (A * (B - C)) :=
          Int.mul_lt_mul_of_pos_right hlin hp1
        have m2 : (B * (A - D)) * (A * (B - C)) < (B * (A - D)) * (B * (A - D)) :=
          Int.mul_lt_mul_of_pos_left hlin hp2
        omega
      have hstep : (A * A) * ((B - C) * (B - C)) > (5 * (B * B)) * ((B - C) * (B - C)) :=
        Int.mul_lt_mul_of_pos_right h1 (Int.mul_pos hBC hBC)
      have e1 : (B * (A - D)) * (B * (A - D)) = (B * B) * ((A - D) * (A - D)) := by ac_rfl
      have e2 : (A * (B - C)) * (A * (B - C)) = (A * A) * ((B - C) * (B - C)) := by ac_rfl
      have e3 : (5 * (B * B)) * ((B - C) * (B - C)) = (B * B) * (5 * ((B - C) * (B - C))) := by ac_rfl
      have hmul : (B * B) * ((A - D) * (A - D)) > (B * B) * (5 * ((B - C) * (B - C))) := by omega
      have hres := mul_sq_pos_cancel (Int.mul_pos hB hB) hmul
      have es : A - D = s1 + s2 := by dsimp only [A, D]; omega
      have eb : (B - C) * (B - C) = (b1 + b2) * (b1 + b2) := by
        have : B - C = -(b1 + b2) := by dsimp only [B, C]; omega
        rw [this, Int.neg_mul_neg]
      rw [es, eb] at hres
      exact hres
  · have hDA : D - A > 0 := by dsimp only [A, D]; omega
    have hCB : C - B > 0 := by
      by_cases hpos : 0 < C - B
      · exact hpos
      · have hC_le : C ≤ B := by omega
        have m1 : A * C ≤ A * B := Int.mul_le_mul_of_nonneg_left hC_le (by omega)
        have m2 : A * B < D * B := Int.mul_lt_mul_of_pos_right (by omega : A < D) hB
        have : D * B = B * D := Int.mul_comm D B
        omega
    right; right
    refine ⟨by omega, by omega, ?_⟩
    have hlin : D * (C - B) > C * (D - A) := by
      have e1 : D * (C - B) = D * C - D * B := Int.mul_sub D C B
      have e2 : C * (D - A) = C * D - C * A := Int.mul_sub C D A
      have e3 : D * C = C * D := Int.mul_comm D C
      have e4 : D * B = B * D := Int.mul_comm D B
      have e5 : C * A = A * C := Int.mul_comm C A
      omega
    have hsq : (D * (C - B)) * (D * (C - B)) > (C * (D - A)) * (C * (D - A)) := by
      have hp1 : 0 < C * (D - A) := Int.mul_pos hC hDA
      have hp2 : 0 < D * (C - B) := by omega
      have m1 : (C * (D - A)) * (C * (D - A)) < (D * (C - B)) * (C * (D - A)) :=
        Int.mul_lt_mul_of_pos_right hlin hp1
      have m2 : (D * (C - B)) * (C * (D - A)) < (D * (C - B)) * (D * (C - B)) :=
        Int.mul_lt_mul_of_pos_left hlin hp2
      omega
    have hstep : (5 * (C * C)) * ((C - B) * (C - B)) > (D * D) * ((C - B) * (C - B)) :=
      Int.mul_lt_mul_of_pos_right h2 (Int.mul_pos hCB hCB)
    have e1 : (D * (C - B)) * (D * (C - B)) = (D * D) * ((C - B) * (C - B)) := by ac_rfl
    have e2 : (C * (D - A)) * (C * (D - A)) = (C * C) * ((D - A) * (D - A)) := by ac_rfl
    have e3 : (5 * (C * C)) * ((C - B) * (C - B)) = (C * C) * (5 * ((C - B) * (C - B))) := by ac_rfl
    have hmul : (C * C) * (5 * ((C - B) * (C - B))) > (C * C) * ((D - A) * (D - A)) := by omega
    have hres := mul_sq_pos_cancel (Int.mul_pos hC hC) hmul
    have eb : C - B = b1 + b2 := by dsimp only [B, C]; omega
    have es : (D - A) * (D - A) = (s1 + s2) * (s1 + s2) := by
      have : D - A = -(s1 + s2) := by dsimp only [A, D]; omega
      rw [this, Int.neg_mul_neg]
    rw [eb, es] at hres
    exact hres

theorem isPos_add (x y : ZTau) (hx : isPos x) (hy : isPos y) : isPos (add x y) := by
  cases x with | mk a1 b1 =>
  cases y with | mk a2 b2 =>
  simp only [isPos, add] at hx hy ⊢
  generalize hs1_def : 2 * a1 + b1 = s1 at hx
  generalize hs2_def : 2 * a2 + b2 = s2 at hy
  have hs_eq : 2 * (a1 + a2) + (b1 + b2) = s1 + s2 := by omega
  rw [hs_eq]
  rcases hx with ⟨hs1, hb1, hne1⟩ | ⟨hs1, hb1, hsq1⟩ | ⟨hs1, hb1, hsq1⟩
  · rcases hy with ⟨hs2, hb2, _⟩ | ⟨hs2, hb2, hsq2⟩ | ⟨hs2, hb2, hsq2⟩
    · left; refine ⟨by omega, by omega, ?_⟩
      rcases hne1 with h | h
      · exact Or.inl (by omega)
      · exact Or.inr (by omega)
    · by_cases hb : 0 ≤ b1 + b2
      · left; exact ⟨by omega, hb, Or.inl (by omega)⟩
      · right; left
        refine ⟨by omega, by omega, ?_⟩
        have h1 : s2 * s2 ≤ (s1 + s2) * (s1 + s2) := sq_le_of_nonneg_le (by omega) (by omega)
        have h2 : (-(b1 + b2)) * (-(b1 + b2)) ≤ (-b2) * (-b2) := sq_le_of_nonneg_le (by omega) (by omega)
        rw [Int.neg_mul_neg, Int.neg_mul_neg] at h2
        omega
    · by_cases hs : 0 ≤ s1 + s2
      · left; exact ⟨hs, by omega, Or.inr (by omega)⟩
      · right; right
        refine ⟨by omega, by omega, ?_⟩
        have h1 : b2 * b2 ≤ (b1 + b2) * (b1 + b2) := sq_le_of_nonneg_le (by omega) (by omega)
        have h2 : (-(s1 + s2)) * (-(s1 + s2)) ≤ (-s2) * (-s2) := sq_le_of_nonneg_le (by omega) (by omega)
        rw [Int.neg_mul_neg, Int.neg_mul_neg] at h2
        omega
  · rcases hy with ⟨hs2, hb2, _⟩ | ⟨hs2, hb2, hsq2⟩ | ⟨hs2, hb2, hsq2⟩
    · by_cases hb : 0 ≤ b1 + b2
      · left; exact ⟨by omega, hb, Or.inl (by omega)⟩
      · right; left
        refine ⟨by omega, by omega, ?_⟩
        have h1 : s1 * s1 ≤ (s1 + s2) * (s1 + s2) := sq_le_of_nonneg_le (by omega) (by omega)
        have h2 : (-(b1 + b2)) * (-(b1 + b2)) ≤ (-b1) * (-b1) := sq_le_of_nonneg_le (by omega) (by omega)
        rw [Int.neg_mul_neg, Int.neg_mul_neg] at h2
        omega
    · right; left
      refine ⟨by omega, by omega, ?_⟩
      have hcross : s1 * s2 > 5 * (b1 * b2) := by
        have m1 : (s1 * s1) * (s2 * s2) > (5 * (b1 * b1)) * (s2 * s2) :=
          Int.mul_lt_mul_of_pos_right hsq1 (Int.mul_pos hs2 hs2)
        have m2 : (5 * (b1 * b1)) * (s2 * s2) > (5 * (b1 * b1)) * (5 * (b2 * b2)) :=
          Int.mul_lt_mul_of_pos_left hsq2 (by have := Int.mul_pos (by omega : 0 < -b1) (by omega : 0 < -b1); rw [Int.neg_mul_neg] at this; omega)
        have e1 : (s1 * s1) * (s2 * s2) = (s1 * s2) * (s1 * s2) := by ac_rfl
        have e2 : (5 * (b1 * b1)) * (5 * (b2 * b2)) = (5 * (b1 * b2)) * (5 * (b1 * b2)) := by ac_rfl
        have hpos2 : 0 ≤ 5 * (b1 * b2) := by
          have := Int.mul_pos (by omega : 0 < -b1) (by omega : 0 < -b2)
          rw [Int.neg_mul_neg] at this; omega
        exact sq_gt_of_pos_gt (by have := Int.mul_pos hs1 hs2; omega) hpos2 (by omega)
      have eL : (s1 + s2) * (s1 + s2) = s1 * s1 + 2 * (s1 * s2) + s2 * s2 := by
        simp only [Int.add_mul, Int.mul_add]; have _ := Int.mul_comm s2 s1; omega
      have eR : (b1 + b2) * (b1 + b2) = b1 * b1 + 2 * (b1 * b2) + b2 * b2 := by
        simp only [Int.add_mul, Int.mul_add]; have _ := Int.mul_comm b2 b1; omega
      omega
    · exact add_case2_case3 hs1 hb1 hsq1 hs2 hb2 hsq2
  · rcases hy with ⟨hs2, hb2, _⟩ | ⟨hs2, hb2, hsq2⟩ | ⟨hs2, hb2, hsq2⟩
    · by_cases hs : 0 ≤ s1 + s2
      · left; exact ⟨hs, by omega, Or.inr (by omega)⟩
      · right; right
        refine ⟨by omega, by omega, ?_⟩
        have h1 : b1 * b1 ≤ (b1 + b2) * (b1 + b2) := sq_le_of_nonneg_le (by omega) (by omega)
        have h2 : (-(s1 + s2)) * (-(s1 + s2)) ≤ (-s1) * (-s1) := sq_le_of_nonneg_le (by omega) (by omega)
        rw [Int.neg_mul_neg, Int.neg_mul_neg] at h2
        omega
    · have h := add_case2_case3 hs2 hb2 hsq2 hs1 hb1 hsq1
      have es : s2 + s1 = s1 + s2 := Int.add_comm s2 s1
      have eb : b2 + b1 = b1 + b2 := Int.add_comm b2 b1
      rw [es, eb] at h
      exact h
    · right; right
      refine ⟨by omega, by omega, ?_⟩
      have hcross : 5 * (b1 * b2) > s1 * s2 := by
        have m1 : (5 * (b1 * b1)) * (5 * (b2 * b2)) > (s1 * s1) * (5 * (b2 * b2)) :=
          Int.mul_lt_mul_of_pos_right hsq1 (by have := Int.mul_pos hb2 hb2; omega)
        have m2 : (s1 * s1) * (5 * (b2 * b2)) > (s1 * s1) * (s2 * s2) :=
          Int.mul_lt_mul_of_pos_left hsq2 (by have := Int.mul_pos (by omega : 0 < -s1) (by omega : 0 < -s1); rw [Int.neg_mul_neg] at this; omega)
        have e1 : (5 * (b1 * b1)) * (5 * (b2 * b2)) = (5 * (b1 * b2)) * (5 * (b1 * b2)) := by ac_rfl
        have e2 : (s1 * s1) * (s2 * s2) = (s1 * s2) * (s1 * s2) := by ac_rfl
        have hpos2 : 0 ≤ s1 * s2 := by
          have := Int.mul_pos (by omega : 0 < -s1) (by omega : 0 < -s2)
          rw [Int.neg_mul_neg] at this; omega
        exact sq_gt_of_pos_gt (by have := Int.mul_pos hb1 hb2; omega) hpos2 (by omega)
      have eL : (s1 + s2) * (s1 + s2) = s1 * s1 + 2 * (s1 * s2) + s2 * s2 := by
        simp only [Int.add_mul, Int.mul_add]; have _ := Int.mul_comm s2 s1; omega
      have eR : (b1 + b2) * (b1 + b2) = b1 * b1 + 2 * (b1 * b2) + b2 * b2 := by
        simp only [Int.add_mul, Int.mul_add]; have _ := Int.mul_comm b2 b1; omega
      omega

end ZTau
end GoldenQuasicrystal

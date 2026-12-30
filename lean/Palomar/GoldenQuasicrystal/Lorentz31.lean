module

public import GoldenQuasicrystal.Ring
public import GoldenQuasicrystal.Positivity

/-!
# GoldenQuasicrystal.Lorentz31: `(3+1)D` Minkowski Form, Shadow Sphere, and Infinite Non-Abelian Golden Boost Group
-/

@[expose] public section

namespace GoldenQuasicrystal

structure Event31 where
  t : ZTau
  x : ZTau
  y : ZTau
  z : ZTau
  deriving DecidableEq, Repr

namespace Event31
def zero : Event31 := ⟨ZTau.zero, ZTau.zero, ZTau.zero, ZTau.zero⟩
end Event31

def minkowskiQ31 (e : Event31) : ZTau :=
  ZTau.sub
    (ZTau.sub
      (ZTau.sub (ZTau.mul ZTau.tau (ZTau.mul e.t e.t)) (ZTau.mul e.x e.x))
      (ZTau.mul e.y e.y))
    (ZTau.mul e.z e.z)

def shadowNormSq (e : Event31) : ZTau :=
  ZTau.neg (ZTau.conj (minkowskiQ31 e))

def boostX (e : Event31) : Event31 :=
  ⟨ZTau.sub (ZTau.mul ZTau.tau e.t) e.x,
   ZTau.sub (ZTau.mul ZTau.tau e.x) (ZTau.mul ZTau.tau e.t), e.y, e.z⟩

def boostXInv (e : Event31) : Event31 :=
  ⟨ZTau.add (ZTau.mul ZTau.tau e.t) e.x,
   ZTau.add (ZTau.mul ZTau.tau e.t) (ZTau.mul ZTau.tau e.x), e.y, e.z⟩

def boostY (e : Event31) : Event31 :=
  ⟨ZTau.sub (ZTau.mul ZTau.tau e.t) e.y, e.x,
   ZTau.sub (ZTau.mul ZTau.tau e.y) (ZTau.mul ZTau.tau e.t), e.z⟩

def boostYInv (e : Event31) : Event31 :=
  ⟨ZTau.add (ZTau.mul ZTau.tau e.t) e.y, e.x,
   ZTau.add (ZTau.mul ZTau.tau e.t) (ZTau.mul ZTau.tau e.y), e.z⟩

def boostZ (e : Event31) : Event31 :=
  ⟨ZTau.sub (ZTau.mul ZTau.tau e.t) e.z, e.x, e.y,
   ZTau.sub (ZTau.mul ZTau.tau e.z) (ZTau.mul ZTau.tau e.t)⟩

def boostZInv (e : Event31) : Event31 :=
  ⟨ZTau.add (ZTau.mul ZTau.tau e.t) e.z, e.x, e.y,
   ZTau.add (ZTau.mul ZTau.tau e.t) (ZTau.mul ZTau.tau e.z)⟩

def rotXYZ (e : Event31) : Event31 := ⟨e.t, e.y, e.z, e.x⟩

def iter (f : Event31 → Event31) : Nat → Event31 → Event31
  | 0, e => e
  | n + 1, e => f (iter f n e)

theorem aperiodic_no_window_period_4d_proof (T : Event31) (hT : T ≠ Event31.zero) (R : Nat) :
    (ZTau.norm (ZTau.scale (R + 1 : Int) T.t)).natAbs > R * R ∨
    (ZTau.norm (ZTau.scale (R + 1 : Int) T.x)).natAbs > R * R ∨
    (ZTau.norm (ZTau.scale (R + 1 : Int) T.y)).natAbs > R * R ∨
    (ZTau.norm (ZTau.scale (R + 1 : Int) T.z)).natAbs > R * R := by
  cases T with | mk t x y z =>
  by_cases ht : t = ZTau.zero
  · by_cases hx : x = ZTau.zero
    · by_cases hy : y = ZTau.zero
      · by_cases hz : z = ZTau.zero
        · exact absurd (by simp [Event31.zero, ht, hx, hy, hz]) hT
        · exact Or.inr (Or.inr (Or.inr (ZTau.aperiodic_1d z hz R)))
      · exact Or.inr (Or.inr (Or.inl (ZTau.aperiodic_1d y hy R)))
    · exact Or.inr (Or.inl (ZTau.aperiodic_1d x hx R))
  · exact Or.inl (ZTau.aperiodic_1d t ht R)

private theorem shadowNormSq_expand (e : Event31) :
    shadowNormSq e =
      ZTau.add
        (ZTau.add
          (ZTau.add
            (ZTau.mul ZTau.tauInv (ZTau.mul (ZTau.conj e.t) (ZTau.conj e.t)))
            (ZTau.mul (ZTau.conj e.x) (ZTau.conj e.x)))
          (ZTau.mul (ZTau.conj e.y) (ZTau.conj e.y)))
        (ZTau.mul (ZTau.conj e.z) (ZTau.conj e.z)) := by
  simp only [shadowNormSq, minkowskiQ31, ZTau.conj_sub, ZTau.neg_sub_eq_add_neg,
             ZTau.conj_mul, ZTau.neg_mul_left, ZTau.neg_conj_tau]

private theorem add_zero_left (x : ZTau) : ZTau.add ZTau.zero x = x := by
  cases x; simp [ZTau.add, ZTau.zero]

private theorem add_zero_right (x : ZTau) : ZTau.add x ZTau.zero = x := by
  cases x; simp [ZTau.add, ZTau.zero]

private theorem isPos_sum4 (a b c d : ZTau)
    (ha : ZTau.isPos a ∨ a = ZTau.zero)
    (hb : ZTau.isPos b ∨ b = ZTau.zero)
    (hc : ZTau.isPos c ∨ c = ZTau.zero)
    (hd : ZTau.isPos d ∨ d = ZTau.zero)
    (hne : ZTau.isPos a ∨ ZTau.isPos b ∨ ZTau.isPos c ∨ ZTau.isPos d) :
    ZTau.isPos (ZTau.add (ZTau.add (ZTau.add a b) c) d) := by
  have helper : ∀ u v : ZTau,
      (ZTau.isPos u ∨ u = ZTau.zero) → (ZTau.isPos v ∨ v = ZTau.zero) →
      (ZTau.isPos u ∨ ZTau.isPos v) → ZTau.isPos (ZTau.add u v) := by
    intro u v hu hv huv
    rcases huv with hu' | hv'
    · rcases hv with hv' | rfl
      · exact ZTau.isPos_add u v hu' hv'
      · rwa [add_zero_right]
    · rcases hu with hu' | rfl
      · exact ZTau.isPos_add u v hu' hv'
      · rwa [add_zero_left]
  have hab : ZTau.isPos (ZTau.add a b) ∨ ZTau.add a b = ZTau.zero := by
    rcases ha with ha' | rfl
    · exact Or.inl (helper a b (Or.inl ha') hb (Or.inl ha'))
    · rcases hb with hb' | rfl
      · exact Or.inl (by rw [add_zero_left]; exact hb')
      · exact Or.inr rfl
  have habc : ZTau.isPos (ZTau.add (ZTau.add a b) c) ∨ ZTau.add (ZTau.add a b) c = ZTau.zero := by
    rcases hab with hab' | h0
    · exact Or.inl (helper _ c (Or.inl hab') hc (Or.inl hab'))
    · rw [h0]; rcases hc with hc' | rfl
      · exact Or.inl (by rw [add_zero_left]; exact hc')
      · exact Or.inr rfl
  rcases hne with ha' | hb' | hc' | hd'
  · have h1 : ZTau.isPos (ZTau.add a b) := helper a b ha hb (Or.inl ha')
    have h2 : ZTau.isPos (ZTau.add (ZTau.add a b) c) := helper _ c (Or.inl h1) hc (Or.inl h1)
    exact helper _ d (Or.inl h2) hd (Or.inl h2)
  · have h1 : ZTau.isPos (ZTau.add a b) := helper a b ha hb (Or.inr hb')
    have h2 : ZTau.isPos (ZTau.add (ZTau.add a b) c) := helper _ c (Or.inl h1) hc (Or.inl h1)
    exact helper _ d (Or.inl h2) hd (Or.inl h2)
  · have h2 : ZTau.isPos (ZTau.add (ZTau.add a b) c) := helper _ c hab hc (Or.inr hc')
    exact helper _ d (Or.inl h2) hd (Or.inl h2)
  · exact helper _ d habc hd (Or.inr hd')

theorem shadow_form_positive_definite_proof (e : Event31) (he : e ≠ Event31.zero) :
    ZTau.isPos (shadowNormSq e) := by
  rw [shadowNormSq_expand]
  have ht : ZTau.isPos (ZTau.mul ZTau.tauInv (ZTau.mul (ZTau.conj e.t) (ZTau.conj e.t))) ∨
            ZTau.mul ZTau.tauInv (ZTau.mul (ZTau.conj e.t) (ZTau.conj e.t)) = ZTau.zero := by
    by_cases h0 : e.t = ZTau.zero
    · right; rw [h0]; rfl
    · left; exact ZTau.isPos_tauInv_mul _ (ZTau.isPos_sq_of_ne_zero _ (ZTau.conj_ne_zero_of_ne_zero _ h0))
  have hx : ZTau.isPos (ZTau.mul (ZTau.conj e.x) (ZTau.conj e.x)) ∨
            ZTau.mul (ZTau.conj e.x) (ZTau.conj e.x) = ZTau.zero := by
    by_cases h0 : e.x = ZTau.zero
    · right; rw [h0]; rfl
    · left; exact ZTau.isPos_sq_of_ne_zero _ (ZTau.conj_ne_zero_of_ne_zero _ h0)
  have hy : ZTau.isPos (ZTau.mul (ZTau.conj e.y) (ZTau.conj e.y)) ∨
            ZTau.mul (ZTau.conj e.y) (ZTau.conj e.y) = ZTau.zero := by
    by_cases h0 : e.y = ZTau.zero
    · right; rw [h0]; rfl
    · left; exact ZTau.isPos_sq_of_ne_zero _ (ZTau.conj_ne_zero_of_ne_zero _ h0)
  have hz : ZTau.isPos (ZTau.mul (ZTau.conj e.z) (ZTau.conj e.z)) ∨
            ZTau.mul (ZTau.conj e.z) (ZTau.conj e.z) = ZTau.zero := by
    by_cases h0 : e.z = ZTau.zero
    · right; rw [h0]; rfl
    · left; exact ZTau.isPos_sq_of_ne_zero _ (ZTau.conj_ne_zero_of_ne_zero _ h0)
  have hne : ZTau.isPos (ZTau.mul ZTau.tauInv (ZTau.mul (ZTau.conj e.t) (ZTau.conj e.t))) ∨
             ZTau.isPos (ZTau.mul (ZTau.conj e.x) (ZTau.conj e.x)) ∨
             ZTau.isPos (ZTau.mul (ZTau.conj e.y) (ZTau.conj e.y)) ∨
             ZTau.isPos (ZTau.mul (ZTau.conj e.z) (ZTau.conj e.z)) := by
    cases e with | mk t x y z =>
    by_cases ht0 : t = ZTau.zero
    · by_cases hx0 : x = ZTau.zero
      · by_cases hy0 : y = ZTau.zero
        · by_cases hz0 : z = ZTau.zero
          · exact absurd (by simp [Event31.zero, ht0, hx0, hy0, hz0]) he
          · exact Or.inr (Or.inr (Or.inr (ZTau.isPos_sq_of_ne_zero _ (ZTau.conj_ne_zero_of_ne_zero _ hz0))))
        · exact Or.inr (Or.inr (Or.inl (ZTau.isPos_sq_of_ne_zero _ (ZTau.conj_ne_zero_of_ne_zero _ hy0))))
      · exact Or.inr (Or.inl (ZTau.isPos_sq_of_ne_zero _ (ZTau.conj_ne_zero_of_ne_zero _ hx0)))
    · exact Or.inl (ZTau.isPos_tauInv_mul _ (ZTau.isPos_sq_of_ne_zero _ (ZTau.conj_ne_zero_of_ne_zero _ ht0)))
  exact isPos_sum4 _ _ _ _ ht hx hy hz hne

private theorem boost11_preserves_Q (t x : ZTau) :
    ZTau.sub
      (ZTau.mul ZTau.tau (ZTau.mul (ZTau.sub (ZTau.mul ZTau.tau t) x) (ZTau.sub (ZTau.mul ZTau.tau t) x)))
      (ZTau.mul (ZTau.sub (ZTau.mul ZTau.tau x) (ZTau.mul ZTau.tau t)) (ZTau.sub (ZTau.mul ZTau.tau x) (ZTau.mul ZTau.tau t)))
    = ZTau.sub (ZTau.mul ZTau.tau (ZTau.mul t t)) (ZTau.mul x x) := by
  cases t with | mk t1 t2 =>
  cases x with | mk x1 x2 =>
  simp [ZTau.mul, ZTau.sub, ZTau.tau]
  constructor
  · simp only [Int.add_mul, Int.mul_add, Int.sub_mul, Int.mul_sub]
    have _ := Int.mul_comm t1 t2; have _ := Int.mul_comm x1 x2
    have _ := Int.mul_comm t1 x1; have _ := Int.mul_comm t1 x2
    have _ := Int.mul_comm t2 x1; have _ := Int.mul_comm t2 x2
    omega
  · simp only [Int.add_mul, Int.mul_add, Int.sub_mul, Int.mul_sub]
    have _ := Int.mul_comm t1 t2; have _ := Int.mul_comm x1 x2
    have _ := Int.mul_comm t1 x1; have _ := Int.mul_comm t1 x2
    have _ := Int.mul_comm t2 x1; have _ := Int.mul_comm t2 x2
    omega

private theorem sub_sub_swap (a b c : ZTau) :
    ZTau.sub (ZTau.sub a b) c = ZTau.sub (ZTau.sub a c) b := by
  cases a; cases b; cases c; simp [ZTau.sub]; constructor <;> omega

theorem boostX_inv_left (e : Event31) : boostXInv (boostX e) = e := by
  cases e with | mk t x y z =>
  cases t; cases x
  simp [boostX, boostXInv, ZTau.mul, ZTau.add, ZTau.sub, ZTau.tau]
  constructor <;> constructor <;> omega

theorem boostX_inv_right (e : Event31) : boostX (boostXInv e) = e := by
  cases e with | mk t x y z =>
  cases t; cases x
  simp [boostX, boostXInv, ZTau.mul, ZTau.add, ZTau.sub, ZTau.tau]
  constructor <;> constructor <;> omega

theorem boostY_inv_left (e : Event31) : boostYInv (boostY e) = e := by
  cases e with | mk t x y z =>
  cases t; cases y
  simp [boostY, boostYInv, ZTau.mul, ZTau.add, ZTau.sub, ZTau.tau]
  constructor <;> constructor <;> omega

theorem boostY_inv_right (e : Event31) : boostY (boostYInv e) = e := by
  cases e with | mk t x y z =>
  cases t; cases y
  simp [boostY, boostYInv, ZTau.mul, ZTau.add, ZTau.sub, ZTau.tau]
  constructor <;> constructor <;> omega

theorem boostZ_inv_left (e : Event31) : boostZInv (boostZ e) = e := by
  cases e with | mk t x y z =>
  cases t; cases z
  simp [boostZ, boostZInv, ZTau.mul, ZTau.add, ZTau.sub, ZTau.tau]
  constructor <;> constructor <;> omega

theorem boostZ_inv_right (e : Event31) : boostZ (boostZInv e) = e := by
  cases e with | mk t x y z =>
  cases t; cases z
  simp [boostZ, boostZInv, ZTau.mul, ZTau.add, ZTau.sub, ZTau.tau]
  constructor <;> constructor <;> omega

theorem golden_boosts_31_bijections_proof :
    (ZTau.sub (ZTau.mul ZTau.tau ZTau.tau) ZTau.tau = ZTau.one ∧
     ZTau.add (ZTau.mul ZTau.tauInv ZTau.tauInv) ZTau.tauInv = ZTau.one) ∧
    (∀ e : Event31, boostXInv (boostX e) = e ∧ boostX (boostXInv e) = e) ∧
    (∀ e : Event31, boostYInv (boostY e) = e ∧ boostY (boostYInv e) = e) ∧
    (∀ e : Event31, boostZInv (boostZ e) = e ∧ boostZ (boostZInv e) = e) :=
  ⟨by decide,
   fun e => ⟨boostX_inv_left e, boostX_inv_right e⟩,
   fun e => ⟨boostY_inv_left e, boostY_inv_right e⟩,
   fun e => ⟨boostZ_inv_left e, boostZ_inv_right e⟩⟩

theorem boostX_preserves_Q (e : Event31) : minkowskiQ31 (boostX e) = minkowskiQ31 e := by
  cases e with | mk t x y z =>
  simp only [minkowskiQ31, boostX]
  rw [boost11_preserves_Q t x]

theorem boostY_preserves_Q (e : Event31) : minkowskiQ31 (boostY e) = minkowskiQ31 e := by
  cases e with | mk t x y z =>
  simp only [minkowskiQ31, boostY]
  rw [sub_sub_swap _ (ZTau.mul x x) _, boost11_preserves_Q t y, sub_sub_swap _ (ZTau.mul y y) _]

theorem boostZ_preserves_Q (e : Event31) : minkowskiQ31 (boostZ e) = minkowskiQ31 e := by
  cases e with | mk t x y z =>
  simp only [minkowskiQ31, boostZ]
  rw [sub_sub_swap _ (ZTau.mul y y) _,
      sub_sub_swap _ (ZTau.mul x x) _,
      boost11_preserves_Q t z,
      sub_sub_swap _ (ZTau.mul z z) _,
      sub_sub_swap _ (ZTau.mul z z) _]

theorem rotXYZ_preserves_Q (e : Event31) : minkowskiQ31 (rotXYZ e) = minkowskiQ31 e := by
  cases e with | mk t x y z =>
  simp only [minkowskiQ31, rotXYZ]
  rw [sub_sub_swap _ (ZTau.mul z z) (ZTau.mul x x),
      sub_sub_swap _ (ZTau.mul y y) (ZTau.mul x x)]

theorem golden_boosts_31_preserve_interval_and_shadow_proof (e : Event31) :
    (minkowskiQ31 (boostX e) = minkowskiQ31 e ∧ shadowNormSq (boostX e) = shadowNormSq e) ∧
    (minkowskiQ31 (boostY e) = minkowskiQ31 e ∧ shadowNormSq (boostY e) = shadowNormSq e) ∧
    (minkowskiQ31 (boostZ e) = minkowskiQ31 e ∧ shadowNormSq (boostZ e) = shadowNormSq e) ∧
    (minkowskiQ31 (rotXYZ e) = minkowskiQ31 e ∧ shadowNormSq (rotXYZ e) = shadowNormSq e) := by
  have hx := boostX_preserves_Q e
  have hy := boostY_preserves_Q e
  have hz := boostZ_preserves_Q e
  have hr := rotXYZ_preserves_Q e
  exact ⟨⟨hx, by simp [shadowNormSq, hx]⟩,
         ⟨hy, by simp [shadowNormSq, hy]⟩,
         ⟨hz, by simp [shadowNormSq, hz]⟩,
         ⟨hr, by simp [shadowNormSq, hr]⟩⟩

theorem boostXInv_preserves_Q (e : Event31) : minkowskiQ31 (boostXInv e) = minkowskiQ31 e := by
  have h := boostX_preserves_Q (boostXInv e)
  rw [boostX_inv_right e] at h
  exact h.symm

theorem boostYInv_preserves_Q (e : Event31) : minkowskiQ31 (boostYInv e) = minkowskiQ31 e := by
  have h := boostY_preserves_Q (boostYInv e)
  rw [boostY_inv_right e] at h
  exact h.symm

theorem golden_boosts_nonabelian_thomas_wigner_proof :
    ∃ e : Event31,
      boostX (boostY e) ≠ boostY (boostX e) ∧
      minkowskiQ31 (boostX (boostY (boostXInv (boostYInv e)))) = minkowskiQ31 e ∧
      shadowNormSq (boostX (boostY (boostXInv (boostYInv e)))) = shadowNormSq e := by
  refine ⟨⟨ZTau.one, ZTau.zero, ZTau.zero, ZTau.zero⟩, by decide, ?_, ?_⟩
  · rw [boostX_preserves_Q, boostY_preserves_Q, boostXInv_preserves_Q, boostYInv_preserves_Q]
  · simp only [shadowNormSq]
    rw [boostX_preserves_Q, boostY_preserves_Q, boostXInv_preserves_Q, boostYInv_preserves_Q]

private def nonnegTX (e : Event31) : Prop :=
  0 ≤ e.t.a ∧ 0 ≤ e.t.b ∧ 0 ≤ e.x.a ∧ 0 ≤ e.x.b ∧ 1 ≤ e.t.a + e.t.b

private theorem boostXInv_step_nonneg (e : Event31) (h : nonnegTX e) :
    nonnegTX (boostXInv e) ∧
    (boostXInv e).t.a + (boostXInv e).t.b + (boostXInv e).x.a + (boostXInv e).x.b >
      e.t.a + e.t.b + e.x.a + e.x.b := by
  cases e with | mk t x y z =>
  cases t with | mk ta tb =>
  cases x with | mk xa xb =>
  simp only [nonnegTX, boostXInv, ZTau.add, ZTau.mul, ZTau.tau] at h ⊢
  omega

private theorem iter_boostXInv_grows (n : Nat) :
    let e0 : Event31 := ⟨ZTau.one, ZTau.zero, ZTau.zero, ZTau.zero⟩
    nonnegTX (iter boostXInv n e0) ∧
    (iter boostXInv n e0).t.a + (iter boostXInv n e0).t.b +
      (iter boostXInv n e0).x.a + (iter boostXInv n e0).x.b ≥ 1 + n := by
  induction n with
  | zero =>
    simp [iter, nonnegTX, ZTau.one, ZTau.zero]
  | succ k ih =>
    rcases ih with ⟨hnn, hge⟩
    have ⟨hnn', hgt⟩ := boostXInv_step_nonneg _ hnn
    refine ⟨hnn', ?_⟩
    simp only [iter]
    omega

private theorem iter_boostX_boostXInv (n : Nat) (e : Event31) :
    iter boostX n (iter boostXInv n e) = e := by
  induction n generalizing e with
  | zero => rfl
  | succ k ih =>
    have hcomm : ∀ m x, iter boostX m (boostX x) = boostX (iter boostX m x) := by
      intro m
      induction m with
      | zero => intro _; rfl
      | succ j ihj => intro x; simp only [iter]; rw [ihj x]
    simp only [iter]
    rw [← hcomm k (boostXInv (iter boostXInv k e)), boostX_inv_right]
    exact ih e

theorem golden_boost_infinite_order_proof (n : Nat) (hn : n ≥ 1) :
    ∃ e : Event31, iter boostX n e ≠ e := by
  let e0 : Event31 := ⟨ZTau.one, ZTau.zero, ZTau.zero, ZTau.zero⟩
  refine ⟨iter boostXInv n e0, ?_⟩
  rw [iter_boostX_boostXInv n e0]
  intro heq
  have ⟨_, hge⟩ := iter_boostXInv_grows n
  rw [← heq] at hge
  simp [e0, ZTau.one, ZTau.zero] at hge
  omega

end GoldenQuasicrystal

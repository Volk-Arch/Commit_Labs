module

public import GoldenCrystal.GoldenRing

/-!
# LorentzBoost: Exact discrete 1+1D Lorentz symmetry on Z[τ]².

Proves exact discrete 1+1D Lorentz invariance in both coordinate representations:
1. **Physical golden boost `Λ_τ` (`cosh η₀ = τ`, `v/c = 1/√τ ≈ 0.786`)** on `(t, x) ∈ Z[τ]²`
   with the crystal Minkowski form `Q(t, x) = τ t² - x²` (Paper I, Eq. (2)):
     `Λ_τ(t, x) = (τ t - x, -τ t + τ x)`,  `Λ_τ⁻¹(t, x) = (τ t + x, τ t + τ x)`.
   We prove `det(Λ_τ) = τ² - τ = 1`, exact bijection `Λ_τ⁻¹ ∘ Λ_τ = id`,
   exact preservation of `Q(Λ_τ e) = Q(e)`, and exact preservation of the Galois
   conjugate shadow form `σ(Q(Λ_τ e)) = σ(Q(e))` (`-σ(Q) = τ⁻¹ t̃² + x̃²`, an ellipse in
   raw shadow coordinates `(t̃, x̃)` that becomes a Euclidean circle after rescaling
   `t̃ ↦ τ⁻¹/² t̃`, with shadow rotation identity `τ⁻² + τ⁻¹ = 1`).
   *Scope note:* this module formalizes the abelian 1+1D cyclic boost subgroup; the
   non-abelian (3+1)D system of three axial boosts over `Z[τ]⁴` is formalized separately
   in `lean/Palomar/`.
2. **Light-cone boost `Λ_lc` (`cosh η = (τ + τ⁻¹)/2 = √5/2`, `v/c = 1/√5`)** on
   `(u, v) ∈ Z[τ]²` with `s² = u * v`: `(u, v) ↦ (τ u, τ⁻¹ v)`.
-/

@[expose] public section

namespace GoldenCrystal

open ZTau

structure Event11TX where
  t : ZTau
  x : ZTau
  deriving DecidableEq, Repr

/-- Exact golden boost `Λ_τ : (t, x) ↦ (τ t - x, -τ t + τ x)` with `cosh η₀ = τ`, `sinh η₀ = √τ`. -/
def goldenBoost (e : Event11TX) : Event11TX :=
  ⟨sub (mul tau e.t) e.x, sub (mul tau e.x) (mul tau e.t)⟩

/-- Exact inverse golden boost `Λ_τ⁻¹ : (t, x) ↦ (τ t + x, τ t + τ x)`. -/
def goldenBoostInv (e : Event11TX) : Event11TX :=
  ⟨add (mul tau e.t) e.x, add (mul tau e.t) (mul tau e.x)⟩

/-- Crystal Minkowski quadratic form `Q(t, x) = τ t² - x²` in `Z[τ]`. -/
def minkowskiQ (e : Event11TX) : ZTau :=
  sub (mul tau (mul e.t e.t)) (mul e.x e.x)

/-- Exact ring identities: `det(Λ_τ) = τ² - τ = 1` and shadow rotation `τ⁻² + τ⁻¹ = 1`. -/
theorem goldenBoost_det_and_rotation :
    sub (mul tau tau) tau = one ∧
    add (mul tauInv tauInv) tauInv = one := by
  decide

/-- Theorem 1a: `goldenBoost` and `goldenBoostInv` form an exact bijection `Z[τ]² → Z[τ]²`. -/
theorem goldenBoost_inv_left (e : Event11TX) : goldenBoostInv (goldenBoost e) = e := by
  cases e with | mk t x =>
  cases t with | mk t1 t2 =>
  cases x with | mk x1 x2 =>
  simp [goldenBoost, goldenBoostInv, mul, add, sub, tau]
  constructor <;> constructor <;> omega

theorem goldenBoost_inv_right (e : Event11TX) : goldenBoost (goldenBoostInv e) = e := by
  cases e with | mk t x =>
  cases t with | mk t1 t2 =>
  cases x with | mk x1 x2 =>
  simp [goldenBoost, goldenBoostInv, mul, add, sub, tau]
  constructor <;> constructor <;> omega

/-- Theorem 1b: Exact preservation of `Q(t, x) = τ t² - x²` under `Λ_τ` (`cosh η₀ = τ`). -/
theorem goldenBoost_preserves_Q (e : Event11TX) :
    minkowskiQ (goldenBoost e) = minkowskiQ e := by
  cases e with | mk t x =>
  cases t with | mk t1 t2 =>
  cases x with | mk x1 x2 =>
  simp [minkowskiQ, goldenBoost, mul, sub, tau]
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

/-- Theorem 1c: Exact preservation of the Galois shadow quadratic form `σ(Q(Λ_τ e)) = σ(Q(e))`
    (`-σ(Q) = τ⁻¹ t̃² + x̃²`, Euclidean circle after rescaling `t̃ ↦ τ⁻¹/² t̃`). -/
theorem goldenBoost_preserves_shadow_sphere (e : Event11TX) :
    conj (minkowskiQ (goldenBoost e)) = conj (minkowskiQ e) := by
  rw [goldenBoost_preserves_Q e]

structure Event11 where
  u : ZTau
  v : ZTau
  deriving DecidableEq, Repr

/-- Exact light-cone boost `(u, v) ↦ (τ u, τ⁻¹ v)` with `e^η = τ` (`cosh η = √5/2`, `v/c = 1/√5`). -/
def boost (e : Event11) : Event11 :=
  ⟨mul tau e.u, mul tauInv e.v⟩

/-- Inverse light-cone boost `(u, v) ↦ (τ⁻¹ u, τ v)`. -/
def boostInv (e : Event11) : Event11 :=
  ⟨mul tauInv e.u, mul tau e.v⟩

/-- Minkowski light-cone interval `s² = u * v` in Z[τ]. -/
def interval (e : Event11) : ZTau :=
  mul e.u e.v

private theorem mul_assoc_zt (x y z : ZTau) :
    mul (mul x y) z = mul x (mul y z) := by
  cases x with | mk x1 x2 =>
  cases y with | mk y1 y2 =>
  cases z with | mk z1 z2 =>
  simp [mul]
  constructor
  · simp only [Int.add_mul, Int.mul_add, Int.mul_assoc]; omega
  · simp only [Int.add_mul, Int.mul_add, Int.mul_assoc]; omega

private theorem mul_comm_zt (x y : ZTau) : mul x y = mul y x := by
  cases x with | mk x1 x2 =>
  cases y with | mk y1 y2 =>
  simp [mul]
  constructor
  · rw [Int.mul_comm x1 y1, Int.mul_comm x2 y2]
  · rw [Int.mul_comm x1 y2, Int.mul_comm x2 y1, Int.mul_comm x2 y2]; omega

private theorem one_mul_zt (x : ZTau) : mul one x = x := by
  cases x with | mk a b => simp [mul, one]

/-- Theorem 1: `boost` and `boostInv` form an exact bijection `Z[τ]² → Z[τ]²`. -/
theorem boost_inv_left (e : Event11) : boostInv (boost e) = e := by
  cases e with | mk u v =>
  simp [boost, boostInv]
  constructor
  · rw [← mul_assoc_zt, mul_comm_zt tauInv tau, tau_mul_inv, one_mul_zt]
  · rw [← mul_assoc_zt, tau_mul_inv, one_mul_zt]

theorem boost_inv_right (e : Event11) : boost (boostInv e) = e := by
  cases e with | mk u v =>
  simp [boost, boostInv]
  constructor
  · rw [← mul_assoc_zt, tau_mul_inv, one_mul_zt]
  · rw [← mul_assoc_zt, mul_comm_zt tauInv tau, tau_mul_inv, one_mul_zt]

/-- Theorem 2: The golden boost preserves the Minkowski interval identically:
    `interval (boost e) = interval e`. -/
theorem boost_preserves_interval (e : Event11) :
    interval (boost e) = interval e := by
  cases e with | mk u v =>
  simp [interval, boost]
  calc mul (mul tau u) (mul tauInv v)
      = mul tau (mul u (mul tauInv v)) := mul_assoc_zt tau u (mul tauInv v)
    _ = mul tau (mul (mul tauInv v) u) := by rw [mul_comm_zt u (mul tauInv v)]
    _ = mul tau (mul tauInv (mul v u)) := by rw [mul_assoc_zt tauInv v u]
    _ = mul (mul tau tauInv) (mul v u) := by rw [← mul_assoc_zt tau tauInv (mul v u)]
    _ = mul one (mul v u)              := by rw [tau_mul_inv]
    _ = mul v u                        := one_mul_zt (mul v u)
    _ = mul u v                        := mul_comm_zt v u

end GoldenCrystal

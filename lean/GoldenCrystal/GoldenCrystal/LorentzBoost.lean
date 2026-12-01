import GoldenCrystal.GoldenRing

/-!
# LorentzBoost: Exact discrete Lorentz symmetry ch η = τ on Z[τ]².

In light-cone coordinates `(u, v) ∈ Z[τ] × Z[τ]`, the Minkowski quadratic form is `Q(u, v) = u * v`.
The golden Lorentz boost `Λ_τ : (u, v) ↦ (τ * u, τ⁻¹ * v)` is an exact bijection of `Z[τ]²`
preserving the Minkowski interval identically (det = 1, `Λ_τ⁻¹ ∘ Λ_τ = id`).
-/

namespace GoldenCrystal

open ZTau

structure Event11 where
  u : ZTau
  v : ZTau
  deriving DecidableEq, Repr

/-- Exact golden Lorentz boost `(u, v) ↦ (τ u, τ⁻¹ v)` with `ch η = τ`. -/
def boost (e : Event11) : Event11 :=
  ⟨mul tau e.u, mul tauInv e.v⟩

/-- Inverse golden Lorentz boost `(u, v) ↦ (τ⁻¹ u, τ v)`. -/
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
  · rw [Int.add_mul, Int.add_mul, Int.add_mul, Int.mul_add, Int.mul_add, Int.mul_add]
    simp only [Int.mul_assoc]
    omega
  · rw [Int.add_mul, Int.add_mul, Int.add_mul, Int.add_mul, Int.mul_add, Int.mul_add, Int.mul_add, Int.mul_add]
    simp only [Int.mul_assoc]
    omega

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

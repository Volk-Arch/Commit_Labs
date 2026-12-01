import GoldenCrystal.GoldenRing

/-!
# GoldenWindow: Algebraic derivation of ρ* = τ⁻³ = p(1 - p) and λ_L = 2/τ = τ³ - 3.

All identities are proved EXACTLY inside the ring `Z[τ]` (no floating-point approximations):
1. `p = 1 - τ⁻² = τ⁻¹` (fraction of a 2D plane outside the compressed circle `r/τ`).
2. `ρ* = p · (1 - p) = τ⁻¹ · τ⁻² = τ⁻³` (`= 0.23606798…`, exact golden density on plateau 5917).
3. Lepton/quark orbit ratio (§550):
     lepton `{000, 111}` weight: `p³ + (1 - p)³ = 1 - 3 ρ*`
     quark  `{100, 011}` weight: `p(1 - p) = ρ*`
   and `(1 - 3 ρ*) = λ_L · ρ*` with exact **`λ_L = τ³ - 3 = 2 · τ⁻¹`**!
-/

namespace GoldenCrystal

open ZTau

def tau2    : ZTau := mul tau tau          -- τ² = τ + 1
def tau3    : ZTau := mul tau tau2         -- τ³ = 2τ + 1
def tauInv2 : ZTau := mul tauInv tauInv    -- τ⁻² = 2 - τ
def tauInv3 : ZTau := mul tauInv tauInv2   -- τ⁻³ = 2τ - 3

/-- Fraction `p = 1 - τ⁻²` of a shadow plane outside `r/τ`. -/
def pPlane : ZTau := sub one tauInv2

/-- Exact golden density `ρ* = p(1 - p)`. -/
def rhoStar : ZTau := mul pPlane (sub one pPlane)

/-- Exact lepton shift `λ_L = τ³ - 3 = 2 τ⁻¹`. -/
def lambdaL : ZTau := sub tau3 ⟨3, 0⟩

/-- Theorem 1: `p = 1 - τ⁻² = τ⁻¹` exactly in `Z[τ]`. -/
theorem pPlane_eq_tauInv : pPlane = tauInv := by decide

/-- Theorem 2: `ρ* = p(1 - p) = τ⁻³` exactly in `Z[τ]`. -/
theorem rhoStar_eq_tauInv3 : rhoStar = tauInv3 := by decide

/-- Theorem 3: `τ³ · ρ* = 1`. -/
theorem tau3_mul_rhoStar : mul tau3 rhoStar = one := by decide

/-- Theorem 4: Lepton orbit weight identity `p³ + (1 - p)³ = 1 - 3 ρ*`. -/
theorem lepton_orbit_weight :
    add (mul pPlane (mul pPlane pPlane))
        (mul (sub one pPlane) (mul (sub one pPlane) (sub one pPlane)))
    = sub one (mul ⟨3, 0⟩ rhoStar) := by decide

/-- Theorem 5: Exact lepton/quark orbit ratio `(1 - 3 ρ*) = λ_L · ρ*` and `λ_L = 2 τ⁻¹`. -/
theorem lambdaL_eq_two_tauInv : lambdaL = mul ⟨2, 0⟩ tauInv := by decide

theorem lepton_to_quark_ratio :
    sub one (mul ⟨3, 0⟩ rhoStar) = mul lambdaL rhoStar := by decide

/-- Theorem 6: `M_Δ / M_X = 1 / λ_L = τ / 2`, equivalently `λ_L · τ = 2`. -/
theorem lambdaL_mul_tau : mul lambdaL tau = ⟨2, 0⟩ := by decide

end GoldenCrystal

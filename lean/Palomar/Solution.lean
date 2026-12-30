module

public import GoldenQuasicrystal

/-!
# Solution: Complete Proofs Matching `Challenge.lean`

Connects every advertised theorem of `Challenge.lean` to its machine-checked
proof in `GoldenQuasicrystal.Core`, using zero external dependencies, zero
`sorry`, and zero custom axioms.
-/

public section

namespace GoldenQuasicrystal

theorem no_null_elements_ztau (x : ZTau) :
    ZTau.norm x = 0 ↔ x = ZTau.zero :=
  no_null_elements_ztau_proof x

theorem aperiodic_no_window_period_4d (T : Event31) (hT : T ≠ Event31.zero) (R : Nat) :
    (ZTau.norm (ZTau.scale (R + 1 : Int) T.t)).natAbs > R * R ∨
    (ZTau.norm (ZTau.scale (R + 1 : Int) T.x)).natAbs > R * R ∨
    (ZTau.norm (ZTau.scale (R + 1 : Int) T.y)).natAbs > R * R ∨
    (ZTau.norm (ZTau.scale (R + 1 : Int) T.z)).natAbs > R * R :=
  aperiodic_no_window_period_4d_proof T hT R

theorem shadow_form_positive_definite (e : Event31) (he : e ≠ Event31.zero) :
    ZTau.isPos (shadowNormSq e) :=
  shadow_form_positive_definite_proof e he

theorem golden_boosts_31_bijections :
    (ZTau.sub (ZTau.mul ZTau.tau ZTau.tau) ZTau.tau = ZTau.one ∧
     ZTau.add (ZTau.mul ZTau.tauInv ZTau.tauInv) ZTau.tauInv = ZTau.one) ∧
    (∀ e : Event31, boostXInv (boostX e) = e ∧ boostX (boostXInv e) = e) ∧
    (∀ e : Event31, boostYInv (boostY e) = e ∧ boostY (boostYInv e) = e) ∧
    (∀ e : Event31, boostZInv (boostZ e) = e ∧ boostZ (boostZInv e) = e) :=
  golden_boosts_31_bijections_proof

theorem golden_boosts_31_preserve_interval_and_shadow (e : Event31) :
    (minkowskiQ31 (boostX e) = minkowskiQ31 e ∧ shadowNormSq (boostX e) = shadowNormSq e) ∧
    (minkowskiQ31 (boostY e) = minkowskiQ31 e ∧ shadowNormSq (boostY e) = shadowNormSq e) ∧
    (minkowskiQ31 (boostZ e) = minkowskiQ31 e ∧ shadowNormSq (boostZ e) = shadowNormSq e) ∧
    (minkowskiQ31 (rotXYZ e) = minkowskiQ31 e ∧ shadowNormSq (rotXYZ e) = shadowNormSq e) :=
  golden_boosts_31_preserve_interval_and_shadow_proof e

theorem golden_boosts_nonabelian_thomas_wigner :
    ∃ e : Event31,
      boostX (boostY e) ≠ boostY (boostX e) ∧
      minkowskiQ31 (boostX (boostY (boostXInv (boostYInv e)))) = minkowskiQ31 e ∧
      shadowNormSq (boostX (boostY (boostXInv (boostYInv e)))) = shadowNormSq e :=
  golden_boosts_nonabelian_thomas_wigner_proof

theorem golden_boost_infinite_order (n : Nat) (hn : n ≥ 1) :
    ∃ e : Event31, iter boostX n e ≠ e :=
  golden_boost_infinite_order_proof n hn

end GoldenQuasicrystal

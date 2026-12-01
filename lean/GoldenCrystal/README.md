# GoldenCrystal (Lean 4 Formal Algebraic Core)

Zero-dependency, zero-`sorry` Lean 4 formalization of the exact algebraic theorems underlying the 10D golden quasicrystal model:

| Module | Proved Theorems |
|---|---|
| `GoldenCrystal/GoldenRing.lean` | Ring `Z[τ]` (`τ² = τ + 1`), Galois involution `σ² = id`, norm identity `x·σ(x) = N(x)`, **absence of null intervals** `a² + ab − b² = 0 ↔ a = b = 0` (descent mod 5) |
| `GoldenCrystal/LorentzBoost.lean` | Exact bijection `Λ_τ : (u,v) ↦ (τu, τ⁻¹v)` on `Z[τ]²` (`Λ_τ⁻¹ ∘ Λ_τ = id`) preserving the Minkowski interval identically |
| `GoldenCrystal/GoldenWindow.lean` | Exact `p = 1 − τ⁻² = τ⁻¹`, golden density `ρ* = p(1−p) = τ⁻³`, lepton orbit weight `p³ + (1−p)³ = 1 − 3ρ*`, exact shift `λ_L = τ³ − 3 = 2τ⁻¹`, and `λ_L · τ = 2` |
| `GoldenCrystal/SpinorBits.lean` | 5 shadow bits → exactly `16` even-parity states of `SO(10)`, exact anomaly cancellation (`Tr Y = Tr Y³ = Tr T₃² Y = Tr T_a² Y = 0`), **R-parity theorem** (`P_R = −1` for Majorana 0-form dark fermion `D`, `P_R = +1` for all SM states, conserved under `Δ(B−L) = ±2`) |
| `GoldenCrystal/RadionAttractor.lean` | `4 + d` KK reduction `α(d) = (d+2)/(3d)` (`α(1) = 1`, **`α(6) = 4/9`**, `12α(6) = 16/3`), Einstein-frame plateau identity, and exact cancellation of `M_k` and `T_RH` in `Ω_c / Ω_b` |

## Build & Verify
```bash
# Install elan/lean4 once: https://github.com/leanprover/elan
cd lean/GoldenCrystal
lake build
```

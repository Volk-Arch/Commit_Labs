# GoldenCrystal (Lean 4 Formal Algebraic Core)

Zero-dependency, zero-`sorry` Lean 4 formalization of the exact algebraic theorems underlying the 10D golden quasicrystal model:

| Module | Proved Theorems |
|---|---|
| `GoldenCrystal/GoldenRing.lean` | Ring `Z[τ]` (`τ² = τ + 1`), Galois involution `σ² = id`, norm identity `x·σ(x) = N(x)`, **absence of null intervals** `a² + ab − b² = 0 ↔ a = b = 0` (descent mod 5) |
| `GoldenCrystal/LorentzBoost.lean` | Exact bijection `Λ_τ : (u,v) ↦ (τu, τ⁻¹v)` on `Z[τ]²` (`Λ_τ⁻¹ ∘ Λ_τ = id`) preserving the Minkowski interval identically |
| `GoldenCrystal/GoldenWindow.lean` | Exact `p = 1 − τ⁻² = τ⁻¹`, golden density `ρ* = p(1−p) = τ⁻³`, lepton orbit weight `p³ + (1−p)³ = 1 − 3ρ*`, exact shift `λ_L = τ³ − 3 = 2τ⁻¹`, and `λ_L · τ = 2` |
| `GoldenCrystal/SpinorBits.lean` | 5 shadow bits → exactly `16` even-parity states of `SO(10)`, exact anomaly cancellation (`Tr Y = Tr Y³ = Tr T₃² Y = Tr T_a² Y = 0`), **R-parity theorem** (`P_R = −1` for Majorana 0-form dark fermion `D`, `P_R = +1` for all SM states, conserved under `Δ(B−L) = ±2`) |
| `GoldenCrystal/RadionAttractor.lean` | `4 + d` KK reduction `α(d) = (d+2)/(3d)` (`α(1) = 1`, **`α(6) = 4/9`**, `12α(6) = 16/3`), Einstein-frame plateau identity, and exact cancellation of `M_k` and `T_RH` in `Ω_c / Ω_b` |
| `GoldenCrystal/YangMillsGap.lean` | Exact non-abelian Wilson plaquette gauge invariance (`U'_□ = g_x U_□ g_x⁻¹`), `SU(N_c)` asymptotic freedom (`11 N_c − 2 N_f > 0`), transfer-matrix exponential decay & discrete strong-coupling mass gap (`Δ > 0`), canonical golden RG step `× τ`, and explicit conditional Clay Millennium theorem (`ClayContinuumBridge`) |
| `GoldenCrystal/GoldenRGAttack.lean` | Constructive RG-flow reduction (`rg_flow_reaches_strong_coupling`, exact `L^{K(β₀)}` cancellation via `dimensional_transmutation_floor`, and `golden_rg_implies_mass_gap`), isolating the Millennium continuum wall to two explicit analytic lemmas |
| `GoldenCrystal/CrystalYangMills.lean` | **Unconditional** Doeblin–Dobrushin transfer-matrix mass gap (`crystal_slice_unconditional_gap`) on every finite causal slice of `Z[τ]¹⁰` for EVERY finite coupling `β ≥ 0`, exact unconditional 2D continuum YM gap (`ym2d_unconditional_continuum_gap`), and FSS susceptibility theorem (`smooth_crossover_forbids_first_order`) |
| `GoldenCrystal/SymmetryProtection.lean` | Strong CP `θ_QCD = 0` from CP-even real action (`strong_cp_theta_zero`), strict aperiodicity of `Z[τ]` bypassing the Nielsen–Ninomiya Brillouin torus (`aperiodic_no_window_period`), exact charge quantization & H/n neutrality (`hydrogen_and_neutron_exact_neutrality`), and exact `9/4` CMB tensor ratio (`tensor_ratio_starobinsky_vs_crystal`) |

## Build & Verify
```bash
# Install elan/lean4 once: https://github.com/leanprover/elan
cd lean/GoldenCrystal
lake build
```

# Commit Labs — 10D Golden Quasicrystal Causal Set Physics (`goldlab`)

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25250690.svg)](https://doi.org/10.5281/zenodo.25250690)
[![Verify Lean 4, Reproduce Paper & Build PDFs](https://github.com/Volk-Arch/Commit_Labs/actions/workflows/verify.yml/badge.svg)](https://github.com/Volk-Arch/Commit_Labs/actions/workflows/verify.yml)
![Lean 4](https://img.shields.io/badge/Lean%204-9%20modules%20%7C%200%20sorry%20%7C%200%20axiom-2e7d32)
![Reproducible](https://img.shields.io/badge/Reproducible-Python%20%2B%20LaTeX%20%2B%20Lean%204-1565c0)

> **English:** [Overview Article (`article.en.md`)](article.en.md) · [English Docs (`docs/en/`)](docs/en/00-README.md) · **Русский:** [Статья-обзор (`article.md`)](article.md) · [Документация (`docs/00-README.md`)](docs/00-README.md)

> **10D deterministic golden-ratio quasicrystal** (`Z[τ]¹⁰ = 4 thick + 6 thin axes`), **machine-verified Lean 4.37.1 algebraic core** (`lean/GoldenCrystal/` + `(3+1)D` `lean/Palomar/`, `0 sorry`, `0 axiom`, zero external deps), **4 arXiv-formatted LaTeX papers** (auto-compiled to PDF in GitHub Actions), **209 reproducible Python/CUDA experiments**, and an **interactive 3D Studio** (bilingual **RU / EN**) with explicit honesty boundaries.

```text
τ = (1 + √5)/2,   τ′ = −1/τ,   ρ* = τ⁻³ = p(1 − p) = 0.23606798…
Event exists  ⟺  |shadow| ≤ r       (goldlab/goldlab/world/core.py)
A ≺ B         ⟺  B − A inside future light cone
```

## Proved vs. Measured vs. Open (Honesty First)

| Status | Contents | Verification |
|---|---|---|
| **Machine-proved in Lean 4 (`0 sorry`, `0 axiom`)** | No null pairs (`\|Δs²\|\|Δs′²\| ≥ 1`), exact discrete Lorentz boosts `Λ_τ` (`cosh η₀ = τ`, `v/c = 1/√τ ≈ 0.786` on `Q = τt² − x²`, preserving the shadow ellipse `−σ(Q) = τ⁻¹t̃² + x̃²` → Euclidean circle after `t̃ ↦ τ⁻¹/²t̃`) in `1+1D` and non-abelian `(3+1)D` (`lean/Palomar/`) + `Λ_lc` (`cosh η = √5/2`), strict aperiodicity (no Brillouin torus), `ρ* = τ⁻³`, `λ_L = 2/τ`, `SO(10)` 16-plet anomaly/charge/R-parity algebra, KK identity `α = (d+2)/(3d) = 4/9` at `d = 6`, non-abelian Wilson diamond gauge invariance, `SU(N_c)` asymptotic freedom, finite-slice Doeblin contraction gap at any `β ≥ 0` (standard for finite graphs with compact groups; continuum `V → ∞, a → 0` is open), elementary `L^{2k}` area-scaling & weighted-sum positivity lemmas, and bare `θ_QCD = 0` for CP-even real action | [`lean/GoldenCrystal/`](lean/GoldenCrystal/), [`lean/Palomar/`](lean/Palomar/) (`lake build`) |
| **Direct 3+1 crystal simulations** | Hydrogen `K⁻²` resolvent check `E_1s = −13.545 eV` (`+0.39%`, consistent with derived `α_em⁻¹ = 137.27`), `H..Ne` bound states (`10/10`) + crystal `V(R)` (`H₂`), 4D symplectic Sorkin `Λ` (`ν = 0.978`), local `SU(3)` YM smooth crossover (`χ_max = 0.44`, hyst. `0.0010`), `9/9` positive MCRG flow (`min Δβ = +0.3926`), `0⁺⁺` glueball gap | `reproduce_paper.py`, `ym_*31.py`, `periodic_table31.py` |
| **Falsifiable predictions (minimal structural ansatz)** | **CMB `r ≈ 0.0019–0.0020`** (`2.25×` below 4D Starobinsky — LiteBIRD / CMB-S4), **`w = −1` exact** (DESI), **`Σm_ν ≈ 59 meV`** (normal ordering), **zero vacuum dispersion** *(structural inputs: `4+6` split, discrete exponents e.g. `τ⁻²⁰`, 1-loop band `c_y ∈ [4,5]`, potential ansatz `V_J = V₀(Ω²−1)²`, experimental `M_t` in NNLO Higgs matching)* | [`docs/ПРЕДСКАЗАНИЯ.md`](docs/ПРЕДСКАЗАНИЯ.md), Paper III |
| **Explicitly open / discarded dead ends** | 4D continuous `ℝ⁴` Clay Millennium continuum limit (`a → 0, V → ∞`) + lattice OS reflection positivity on an aperiodic quasicrystal (lacking an exact mirror hyperplane) isolated into 2 open analytic lemmas (`GoldenRGAttack.lean`); macroscopic Lorentz-invariance / GRB bounds for discrete boost step `0.786 c`; discarded bare `R²` inflation, TeV WIMPs, non-local 131-diamond mean-field action, factoring dead ends | [`papers/REVIEWER_AUDIT.md`](papers/REVIEWER_AUDIT.md), [`docs/сводка/03-ТУПИКИ-И-ОТМЕНЫ.md`](docs/сводка/03-ТУПИКИ-И-ОТМЕНЫ.md) |

## Key Live-Reproduced Results (`reproduce_paper.py`)

> **Scope note on parameters:** no continuous parameters are fitted to low-energy data, while explicit discrete/structural choices are fixed and documented in [`papers/REVIEWER_AUDIT.md`](papers/REVIEWER_AUDIT.md): the `(4+6)` axis split, discrete algebraic exponents (e.g. `τ⁻²⁰`), the 1-loop trace band `c_y ∈ [4, 5]`, the symmetric potential ansatz `V_J = V₀(Ω² − 1)²`, and experimental `M_t = 172.57 GeV` in standard NNLO Higgs-criticality matching.

| Sector | Model Output (`goldlab`) | Observation / Target | Deviation / Status |
|---|---|---|---|
| **Gauge ratio (`ρ* = τ⁻³`)** | `y₂/x₂ = 1.260925` | 2-loop PS-D `1.260945` | **`−16.4 ppm`** |
| **SM couplings (no gauge inputs)** | `α_s=0.1170`, `Λ_QCD=0.376 GeV`, `α_em⁻¹=137.27`, `sin²θ_W=0.23173` (top-down `M_Δ/M_X=0.788`, 1-loop band `c_y∈[4,5]`) | PDG (`0.11800`, `0.3939`, `137.036`, `0.23122`) | **`0.17%–0.85%`** (inside 1-loop band) |
| **Higgs criticality (`λ(M_UV)=0`)** | **`M_h = 125.00 ± 0.3 GeV`** (`higgs_31`, Shaposhnikov–Wetterich / Buttazzo NNLO matching at exp. `M_t = 172.57 GeV`) | `125.25 ± 0.17 GeV` | **`−0.20%`** (UV boundary check) |
| **Fermions & Neutrinos** | 9 charged fermions within `1.45%` RMS (discrete ladder ansatz); `m_ν3 = 0.0499 eV`, `Σm_ν ≈ 59 meV` | PDG (`0.0501 eV`) | **`−0.40%`** |
| **Hydrogen & `H..Ne` (`3+1`)** | Direct `K⁻²` resolvent check with `α_em⁻¹=137.27`: **`E_1s = −13.545 eV`** (`+0.39%`, dominated by `(137.27/137.036)²−1=+0.34%`); `H..Ne` (`10/10`) + `V(R)` | `−13.598 eV` | **Solver convergence check** |
| **10D Radion Inflation (`α=4/9`)** | Standard 4+d KK identity `α=(d+2)/(3d)=4/9` (`d=6`), ansatz `V_E=V₀(1−Ω⁻²)²`: `N_e=51.15`, `n_s=0.9618`, **`r = 0.00189`** | Planck `0.9649±0.0042` | **LiteBIRD / CMB-S4** |
| **Dark Matter `D` (`P_R=−1`)** | Majorana 0-form `m_D = 2 M_G τ⁻²⁰ = 8.61·10¹³ GeV`; radion Bogoliubov **`Ω_D h² = 0.132`** (continuous reheating) | Planck `0.120` | **`+10%`** |
| **Dark Energy `Λ` (`signs4d`)** | 4D symplectic Sorkin cat map: `ν=0.978`, `α=0.0256`, **`w = −1` exact** | `α∈[0.02,0.04]` | **DESI falsifier** |
| **3+1 `SU(3)` Yang–Mills** | Local action (`span<1.65`, `4.6` dia./link): smooth crossover `χ_max=0.44`, **`9/9` `Δβ>0`** (`min +0.39`), `m_0++>0` | Gauge inv. `7.2×10⁻¹⁶` | **Lean 4 + 3+1 MC** |

## Papers Suite (Auto-Built to PDF in GitHub Actions)

Download compiled PDFs from the latest green **Actions → `Verify Lean 4, Reproduce Paper & Build PDFs` → `goldencrystal-papers-pdf`** artifact:

1. **Paper I** — [`papers/paper1_crystal_core.tex`](papers/paper1_crystal_core.tex): 10D Golden Quasicrystal Causal Set, Exact Discrete Lorentz Symmetry, Three Generations, and `SO(10)` Matter from Five Shadow Bits.
2. **Paper II** — [`papers/paper2_sm_hydrogen.tex`](papers/paper2_sm_hydrogen.tex): Minimal-Ansatz Standard Model Couplings, Higgs Criticality (`125.00 GeV`), Fermion Spectrum, and Direct 3+1 Crystal Hydrogen.
3. **Paper III** — [`papers/paper3_cosmology_dark.tex`](papers/paper3_cosmology_dark.tex): 10D Radion `α`-Attractor Inflation (`α = 4/9`), R-Parity-Protected Majorana Dark Matter, and 4D Symplectic Sorkin Dark Energy.
4. **Paper IV** — [`papers/paper4_yang_mills_crystal.tex`](papers/paper4_yang_mills_crystal.tex): Yang–Mills Gauge Theory and the Mass Gap on a 10D Golden Quasicrystal (Lean 4 Proofs, Finite-Slice Doeblin Contraction, Golden RG Reduction, and 3+1 `SU(3)` Monte Carlo).
5. **Overview & Audit** — [`papers/overview_whitepaper.tex`](papers/overview_whitepaper.tex), [`papers/REVIEWER_AUDIT.md`](papers/REVIEWER_AUDIT.md).

## Repository Structure

| Path | Description |
|---|---|
| `lean/GoldenCrystal/` | **9 self-contained Lean 4.37.1 modules** (`0 sorry`, `0 axiom`, zero external deps) |
| `lean/Palomar/` | Standalone `(3+1)D` Lorentzian golden quasicrystal formalization (`7` theorems, `lake comparator --paranoid`) |
| `goldlab/` | Core engine (`world/`), instruments (`instruments/`), SM/YM/cosmology (`physics/`), 200+ experiments (`experiments/`), classical GPU quantum-circuit simulator (`quantum/`), and interactive 3D Studio (`lab/`) |
| `papers/` | Modular `revtex4-2` LaTeX suite (Papers I–IV + Overview + 12 vector PDF figures in `papers/generated/`) |
| `reproduce_paper.py` | One-command reproduction of core experiments + automatic LaTeX table generation |
| `docs/сводка/` | Distilled summaries: `01-УСПЕШНЫЕ-ВЫВОДЫ`, `02-ТАБЛИЦА-ЗАМЕРОВ`, `03-ТУПИКИ-И-ОТМЕНЫ` |
| `docs/канон/` | Ten self-contained physics chapters (`01`–`10`) + English companion in `docs/en/` |
| `docs/engine/` | Compute architecture, CPU/GPU benchmarks (`architecture-and-compute.md`), and AST code map (`code-map.md`) |
| `docs/applied/` | Exploratory engineering prototypes (separate from Papers I–IV): classical GPU circuit simulator, toy BdG/photonic models, causal arbiter & cache |

## Quick Start (CPU, NVIDIA GPU & Lean 4)

### 1. Python Environment (CPU — works out of the box)
```bash
git clone https://github.com/Volk-Arch/Commit_Labs.git
cd Commit_Labs
python -m venv .venv
# Windows PowerShell: .venv\Scripts\Activate.ps1
# Linux / macOS:      source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 2. Optional NVIDIA GPU Acceleration (CuPy + Raw CUDA Kernels)
`goldlab` automatically detects an NVIDIA GPU via CuPy (`GOLDLAB_BACKEND=auto`, with graceful CPU fallback if CuPy is absent) to accelerate 3+1 quantum marches (`pair_evolve`, `packet_march`), `K⁻²` resolvent, 10D quantum statevector/Shor kernels, and emission integrals. Pick the wheel matching your CUDA version (`nvidia-smi`):

```bash
pip install cupy-cuda13x   # CUDA 13.x (e.g. RTX 50xx / Blackwell)
# pip install cupy-cuda12x # CUDA 12.x (e.g. RTX 30xx / 40xx)
# pip install cupy-cuda11x # CUDA 11.x (older drivers)

# Verify GPU detection:
python -c "import sys; sys.path.insert(0, 'goldlab'); from goldlab.world.compute import device_info; print(device_info())"
```
You can override the backend at any time via `GOLDLAB_BACKEND=gpu` / `cpu` / `auto` or switch it live inside the 3D Studio top bar.

### 3. Run Studio, Experiments & Formal Lean 4 Proofs
```bash
# Launch the interactive 3D Golden Crystal Studio (http://localhost:8765)
cd goldlab && python -m goldlab

# Reproduce core paper tables & checks (~1 min; from repo root)
python reproduce_paper.py --fast

# Run standalone 3+1 highlights (periodic table, black-hole bounce, local YM MCRG)
python goldlab/goldlab/scripts/periodic_table31.py
python goldlab/goldlab/scripts/bh_interior31.py
python goldlab/goldlab/scripts/ym_rg_flow31.py

# Verify all 9 Lean 4 modules + Palomar comparator package (0 sorry, 0 axiom; requires elan / Lean 4.37.1)
cd lean/GoldenCrystal && lake build
cd ../Palomar && lake build
```

See [`docs/00-README.md`](docs/00-README.md) for full Russian navigation and [`CITATION.cff`](CITATION.cff) for citation metadata.

## License

Apache License 2.0 — Copyright 2026 Igor Kriusov (`kriusovia@gmail.com`). See [`LICENSE`](LICENSE) and [`NOTICE`](NOTICE).



# Commit Labs — Formal & Computational Testbed for Lorentzian Quasicrystals (`goldlab`)

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25250690.svg)](https://doi.org/10.5281/zenodo.25250690)
[![Verify Lean 4, Reproduce Paper & Build PDFs](https://github.com/Volk-Arch/Commit_Labs/actions/workflows/verify.yml/badge.svg)](https://github.com/Volk-Arch/Commit_Labs/actions/workflows/verify.yml)
![Lean 4.37.1](https://img.shields.io/badge/Lean%204.37.1-0%20sorry%20%7C%200%20axiom%20%7C%20Palomar%206--kernel-2e7d32)
![Reproducible](https://img.shields.io/badge/Reproducible-Python%20%2B%20CUDA%20%2B%20LaTeX%20%2B%20Lean%204-1565c0)

> **English:** [Overview (`article.en.md`)](article.en.md) · [English Docs (`docs/en/`)](docs/en/00-README.md) · **Русский:** [Обзор (`article.md`)](article.md) · [Документация (`docs/00-README.md`)](docs/00-README.md)

**Commit Labs** is an open formal-verification and GPU simulation testbed for **deterministic Lorentzian cut-and-project quasicrystals** over the golden-ratio integer ring $\mathbb{Z}[\tau]^d$ ($\tau = (1+\sqrt{5})/2$, Galois conjugate $\tau' = -1/\tau$).

```text
Event exists  ⟺  |shadow| ≤ r       (goldlab/goldlab/world/core.py)
A ≺ B         ⟺  B − A inside future light cone
```

Rather than presenting a closed "theory of everything", this repository explicitly separates **(1) machine-verified algebra**, **(2) direct 3+1 lattice gauge & spectral simulations**, **(3) exploratory phenomenological models**, and **(4) applied software prototypes**, together with a full ledger of open mathematical problems and discarded dead ends ([`papers/REVIEWER_AUDIT.md`](papers/REVIEWER_AUDIT.md), [`docs/сводка/03-ТУПИКИ-И-ОТМЕНЫ.md`](docs/сводка/03-ТУПИКИ-И-ОТМЕНЫ.md)).

---

## Core Pillar 1 — Machine-Verified Algebra in Lean 4.37.1 (`0 sorry`, `0 axiom`)

Zero external Lean dependencies; checked continuously in GitHub Actions:

1. **Standalone `(3+1)D` Lorentzian Quasicrystal Package (`lean/Palomar/`, 7 theorems, 6-kernel `lake comparator --paranoid`):**
   - Absence of null elements in $\mathbb{Z}[\tau]$ ($N(x)=0 \iff x=0$ via $\bmod 5$ descent);
   - Strict `(3+1)D` aperiodicity for any bounded Galois shadow window (no periodic Brillouin torus $\mathbb{T}^4$);
   - Strict positive-definiteness of the negated Galois shadow form $-\sigma(Q_{3,1}(t,x,y,z)) = \tau^{-1}t'^2 + x'^2 + y'^2 + z'^2 > 0$ in pure integer arithmetic (shadow ellipsoid becoming a Euclidean sphere after rescaling $t' \mapsto \tau^{-1/2}t'$);
   - Exact bijectivity and joint preservation of $Q_{3,1}$ and $-\sigma(Q_{3,1})$ under all three axial golden boosts $\Lambda_{\tau,x},\Lambda_{\tau,y},\Lambda_{\tau,z}$ ($\cosh\eta_0 = \tau$, $v/c = 1/\sqrt{\tau} \approx 0.786$) and cyclic spatial permutations;
   - Strict non-commutativity ($\Lambda_{\tau,x}\Lambda_{\tau,y} \neq \Lambda_{\tau,y}\Lambda_{\tau,x}$, discrete Thomas–Wigner commutator) and infinite order ($\Lambda_{\tau,x}^n \neq \mathrm{id}$).
2. **Extended Algebraic Core (`lean/GoldenCrystal/`, 9 modules):**
   - `1+1D` boosts $\Lambda_\tau$ and $\Lambda_{\mathrm{lc}}$ ($\cosh\eta = \sqrt{5}/2$), $\rho_* = \tau^{-3}$, $\lambda_L = 2/\tau$;
   - `SO(10)` 16-plet anomaly/charge/R-parity algebra from 5 shadow bits and the standard $(4+d)$ Kaluza–Klein identity $\alpha = (d+2)/(3d) = 4/9$ at $d=6$;
   - Non-abelian Wilson causal-diamond gauge covariance ($U'_\square = g_x U_\square g_x^{-1}$), `SU(N_c)` 1-loop asymptotic freedom, bare $\theta_{\mathrm{QCD}} = 0$ for CP-even real actions, finite-slice Doeblin contraction at any $\beta \ge 0$, and elementary `L^{2k}` scaling / weighted-sum sanity checks.

*Explicit mathematical boundaries:* discrete boost invariance does not by itself rule out emergent macroscopic Lorentz violation (GRB bounds); finite-slice Doeblin contraction is a standard finite-volume property; the 4D continuum limit ($a\to 0, V\to\infty$) and lattice OS reflection factorization on an aperiodic graph (lacking an exact mirror hyperplane) remain open (`GoldenRGAttack.lean`, Open Lemmas 1–2).

---

## Core Pillar 2 — Aperiodic 3+1 Lattice Gauge & Spectral Engine (`goldlab`)

Direct numerical experiments on deterministic $\mathbb{Z}[\tau]^4$ causal graphs (CPU / optional NVIDIA CuPy CUDA):

- **3+1 `SU(3)` Yang–Mills Monte Carlo (`ym_fss31.py`, `ym_rg_flow31.py`, `ym_massgap31.py`):**
  - Cabibbo–Marinari pseudo-heatbath on conflict-colored causal diamonds (local gauge invariance to `7.2×10⁻¹⁶`);
  - Finite-size scaling shows the full nonlocal diamond graph (`131` diamonds/link) suffers a mean-field jump (`χ_P = 922.7`, hysteresis `0.022`), while restricting to **local diamonds (`span < 1.65`, `4.6` diamonds/link)** restores a smooth crossover (`χ_max = 0.44`, hysteresis `0.0010`);
  - Fused 6-link double Wilson loops yield **`9/9` strictly positive MCRG shifts** ($\min\Delta\beta = +0.3926$ across $\beta \in [0.40, 5.50]$) and a positive $0^{++}$ scalar glueball correlator gap.
- **Order-Only Spectral Resolvent $K^{-2}$ (`a4_rg_bridge31.py`, `periodic_table31.py`):**
  - Eigenmodes and Coulomb Green's function extracted purely from the causal order matrix on `mir31` (`43,849` events) with monotonic continuum convergence ($0.6418 \to 0.8526$ across $L = 1.2\dots 3.5$) and bound multi-body states (`H..Ne`, `H₂` potential curve $V(R)$).
- **4D Symplectic Sorkin Counting (`signs4d`):** eliminates $(y,z)$-sheet correlations in 3+1 causal-diamond sign fluctuations ($\nu = 0.978 \approx 1$).

---

## Exploratory Phenomenology & Toy Models (Papers II–III)

On top of the `(4+6)` structural ansatz ($\mathbb{Z}[\tau]^4_{\mathrm{thick}} \times \mathbb{Z}[\tau]^6_{\mathrm{thin}}$), the repository explores phenomenological toy models reproduced live by `reproduce_paper.py` (`83/83 ok`):

> **Parameter transparency:** no continuous parameters are fitted to low-energy data, while explicit discrete/structural choices are fixed and audited in [`papers/REVIEWER_AUDIT.md`](papers/REVIEWER_AUDIT.md): the `(4+6)` split, discrete exponents (e.g. `τ⁻²⁰`), the 1-loop trace band `c_y ∈ [4, 5]`, the symmetric potential ansatz `V_J = V₀(Ω² − 1)²`, and experimental `M_t = 172.57 GeV` in standard NNLO Higgs-criticality matching.

| Sector | Model Output (`reproduce_paper.py`) | Reference / Experimental Test |
|---|---|---|
| **PS-D / SM RGE running** | Top-down from `ρ* = τ⁻³` (`y₂/x₂ = 1.260925`, `−16.4 ppm`), radiative `M_Δ/M_X = 0.788` (`c_y ∈ [4, 5]`): `α_s = 0.1170`, `Λ_QCD = 0.376 GeV`, `α_em⁻¹ = 137.27`, `sin²θ_W = 0.23173` | PDG within 1-loop band |
| **Higgs criticality check** | UV boundary `λ(M_UV) = 0` + Shaposhnikov–Wetterich / Buttazzo NNLO matching at exp. `M_t = 172.57 GeV` → `M_h = 125.00 ± 0.3 GeV` | `125.25 ± 0.17 GeV` (UV boundary test) |
| **Fermion & neutrino ansatz** | Discrete ladder (`1.45%` RMS across 9 charged fermions); type-I seesaw `m_ν3 = 0.0499 eV`, normal ordering, `Σm_ν ≈ 59 meV` | JUNO / DESI / Euclid |
| **10D radion inflation** | Standard KK identity `α = (d+2)/(3d) = 4/9` (`d=6`), ansatz `V_E = V₀(1−Ω⁻²)²` → `n_s = 0.9618`, **`r = 0.00189`** (`9/4×` below 4D Starobinsky) | **LiteBIRD / CMB-S4** falsifier |
| **Dark sector** | Majorana `D` (`P_R = −1`, `m_D = 2M_G τ⁻²⁰`) Bogoliubov `Ω_D h² = 0.132`; unimodular Sorkin `Λ` (`α = 0.0256`, **`w = −1`**) | **DESI** (`w = −1`) / direct DM |

---

## Papers Suite & Applied Prototypes

Compiled PDFs are built via GitHub Actions (**Actions → `Verify Lean 4 & Build PDFs` → `goldencrystal-papers-pdf`**):

1. **Paper I** — [`papers/paper1_crystal_core.tex`](papers/paper1_crystal_core.tex): 10D Golden Quasicrystal Causal Set, Discrete Lorentz Symmetry, Three Generations, and `SO(10)` Algebra.
2. **Paper II** — [`papers/paper2_sm_hydrogen.tex`](papers/paper2_sm_hydrogen.tex): Minimal-Ansatz Standard Model Running, Higgs Criticality, Fermion Ladder, and 3+1 Crystal Hydrogen.
3. **Paper III** — [`papers/paper3_cosmology_dark.tex`](papers/paper3_cosmology_dark.tex): 10D Radion `α`-Attractor Inflation, R-Parity-Protected Majorana Dark Matter, and 4D Symplectic Sorkin Dark Energy.
4. **Paper IV** — [`papers/paper4_yang_mills_crystal.tex`](papers/paper4_yang_mills_crystal.tex): Yang–Mills Gauge Theory on a 10D Golden Quasicrystal (Lean 4 Proofs, Local 3+1 `SU(3)` Monte Carlo, and Open Continuum Lemmas).
5. **Audit & Applied Prototypes (separate from Papers I–IV):** [`papers/REVIEWER_AUDIT.md`](papers/REVIEWER_AUDIT.md) · [`docs/applied/README.md`](docs/applied/README.md) (classical GPU/CPU quantum-circuit simulator `goldlab/quantum/`, toy BdG/photonic lattice models, causal DAG arbiter & cache).

## Repository Structure

| Path | Description |
|---|---|
| `lean/Palomar/` | Standalone `(3+1)D` Lorentzian golden quasicrystal package (`7` theorems, Lean `4.37.1`, `lake comparator --paranoid`) |
| `lean/GoldenCrystal/` | 9 self-contained Lean `4.37.1` modules (`0 sorry`, `0 axiom`, zero external deps) |
| `goldlab/` | Causal-set & lattice gauge engine (`world/`, `physics/`), 200+ experiments (`experiments/`), classical GPU circuit simulator (`quantum/`), 3D Studio (`lab/`) |
| `papers/` | Modular `revtex4-2` LaTeX suite (Papers I–IV + Overview + vector figures in `papers/generated/`) |
| `reproduce_paper.py` | One-command reproduction of numerical checks + automatic LaTeX table generation |
| `docs/` | Core guides (`00-README.md`), 10-chapter canon (`канон/`), summaries (`сводка/`), English companion (`en/`), engine docs (`engine/`), applied prototypes (`applied/`) |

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



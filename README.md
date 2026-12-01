# Commit Labs — 10D Golden Quasicrystal Causal Set Physics (`goldlab`)

> **RU / EN** · Unified 10D golden-ratio quasicrystal engine (`Z[τ]¹⁰ = 4 thick + 6 thin axes`), 204 registered experiments, interactive 3D Universe Studio, formal Lean 4 algebraic core, and arXiv paper suite.

```
τ = (1 + √5)/2,   τ′ = −1/τ,   ρ* = τ⁻³ = p(1 − p) = 0.23606798…
Event exists  ⟺  |shadow| ≤ r      (goldlab/goldlab/world/core.py)
A ≺ B         ⟺  B − A inside future light cone
```

## Key Zero-Parameter Results (`reproduce_paper.py`)

| Sector | Prediction from 10D Crystal | Observation / Target | Deviation / Test |
|---|---|---|---|
| **Gauge ratio (`ρ* = τ⁻³`)** | `y₂/x₂ = 1.260925` | 2-loop PS-D `1.260945` | **`−16.4 ppm`** |
| **SM couplings (0 inputs)** | `α_s=0.11805`, `Λ_QCD=0.3948 GeV`, `α_em⁻¹=137.059`, `sin²θ_W=0.23148` | PDG (`0.11800`, `0.3939`, `137.036`, `0.23122`) | **`0.02%–0.23%`** |
| **Higgs mass (`λ(M_UV)=0`)** | **`M_h = 125.00 ± 0.3 GeV`** | `125.25 ± 0.17 GeV` | **`−0.20%`** |
| **Fermions & Neutrinos** | 9 charged fermions within `1.45%` RMS; `m_ν3 = 0.0499 eV`, `Σm_ν ≈ 59 meV` | PDG (`0.0501 eV`) | **`−0.34%`** |
| **Hydrogen on 3+1 Crystal** | Direct `K⁻²` resolvent on `мир31` (114-step golden RG bridge): **`E_1s = −13.587 eV`** | `−13.598 eV` | **`−0.08%`** |
| **10D Radion Inflation (`α=4/9`)** | `V_E = V₀(1−Ω⁻²)²`, wall `V(1.60)/V₀=3681`, `N_e=51.15`, `n_s=0.9618`, **`r = 0.00189`** | Planck `0.9649±0.0042` | **LiteBIRD / CMB-S4** |
| **Dark Matter `D` (`P_R=−1`)** | Majorana 0-form `m_D = 8.61·10¹³ GeV`; radion Bogoliubov **`Ω_D h² = 0.132`** (0 params) | Planck `0.120` | **`+10%`** |
| **Dark Energy `Λ` (`signs4d`)** | 4D symplectic Sorkin cat map: `ν=0.978`, `α=0.0256`, **`w = −1` exact** | `α∈[0.02,0.04]` | **DESI falsifier** |

## Repository Structure

| Path | Description |
|---|---|
| `goldlab/` | Core engine (`world/`), instruments (`instruments/`), SM/PS running (`physics/`), 204 experiments (`experiments/`), and interactive 3D Studio (`lab/`) |
| `reproduce_paper.py` | One-command reproduction of core experiments + automatic LaTeX table generation (`papers/generated/`) |
| `lean/GoldenCrystal/` | Formal Lean 4 proofs of the algebraic core (`Z[τ]`, Lorentz boost, `ρ*=τ⁻³`, `λ_L=2/τ`, `SO(10)` anomalies & R-parity `P_R=−1`, `α=4/9`) |
| `papers/` | Modular arXiv LaTeX suite (Papers I–III + Short Overview + Reviewer Audit) |
| `docs/сводка/` | Clean distilled summaries: `01-УСПЕШНЫЕ-ВЫВОДЫ`, `02-ТАБЛИЦА-ЗАМЕРОВ`, `03-ТУПИКИ-И-ОТМЕНЫ` |
| `docs/канон/` | Canon v2 — 10 self-contained thematic chapters (`01`…`10`) |
| `docs/журнал/` | Primary chronological lab notebook (`track31-doc.md`, §§1–920) + auto-generated `INDEX-track31.md` |

## Quick Start

```bash
pip install -r requirements.txt

# 1. Reproduce all paper tables & verify 0 failing checks (~1 min)
python reproduce_paper.py

# 2. Launch the interactive 3D Universe Studio (http://localhost:8765)
cd goldlab && python -m goldlab
```

See `docs/00-README.md` for full Russian navigation and `CITATION.cff` for citation metadata.


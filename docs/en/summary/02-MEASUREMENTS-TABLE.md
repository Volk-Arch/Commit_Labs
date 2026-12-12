# 02. Master Measurements Table (`§§1–922`)

> *All active numerical checks: Model vs Experiment / Reference, Deviation, Registry Experiment ID, and Provenance Status.*

## 1. Core, Geometry & Symmetry
| Quantity | Model | Experiment / Target | Deviation | Experiment / Proof | Status |
|---|---:|---:|---:|---|---|
| Emergent dimension $\hat d$ (3+1) | `4.026` | `4.000` | `+0.65%` | `propagator31` | exact from order |
| Discrete boost preservation ($\cosh\eta_0=\tau$) | `17,497 / 17,497` | `100%` | `0` | `whytau`, `LorentzBoost.lean` | proved |
| Null pairs in $\mathbb{Z}[\tau]$ | `0` | `0` | `0` | `nonull`, `GoldenRing.lean` | proved |
| 3+1 dispersion $\omega/\omega_0$ (anisotropy) | `0.9947` (`0.001`) | `1.000` (`0`) | `−0.53%` | `propagator31` | from order |
| Shadow moment ratio $y_2/x_2$ at $\rho^*=\tau^{-3}$ | `1.260925` | `1.260945` (PS-D) | **`−16.4 ppm`** | `a4_rg_bridge31` | from order (`d_thick=4`) |
| Lepton orbit shift $\lambda_L = 1/\rho^* - 3$ | `1.236068` | `1.236 ± 0.012` | `0.005%` | `GoldenWindow.lean` | proved identity |

## 2. Standard Model Couplings, Higgs & Fermion Masses
| Quantity | Model | Experiment (PDG) | Deviation | Experiment | Status |
|---|---:|---:|---:|---|---|
| $\alpha_s(M_Z)$ (0 coupling inputs) | `0.11805 ± 0.0021` | `0.11800 ± 0.0009` | **`+0.04%`** | `a4_rg_bridge31` | 0 coupling inputs |
| $\Lambda_{\text{QCD}}$ | `0.3948 ± 0.038 GeV` | `0.3939 GeV` | **`+0.23%`** | `a4_rg_bridge31` | 0 coupling inputs |
| $\alpha_{\text{em}}(0)^{-1}$ | `137.059 ± 0.42` | `137.036` | **`+0.017%`** | `a4_rg_bridge31` | 0 coupling inputs |
| $\sin^2\theta_W(M_Z)$ | `0.23148 ± 0.00050` | `0.23122` | **`+0.11%`** | `a4_rg_bridge31` | 0 coupling inputs |
| Higgs pole mass $M_h$ ($\lambda(M_{\text{UV}})=0$) | `125.00 ± 0.3 GeV` | `125.25 ± 0.17 GeV` | **`−0.20%`** | `higgs_31` | flat-window prediction |
| 9 charged fermions (`u..τ`) mean / RMS | `1.0048` / `1.45%` | `1.000` | `1.45%` RMS | `masses_31` | from ladder |
| Neutrino $m_{\nu 3}$ (seesaw) | `0.04993 eV` | `0.0501 eV` | `−0.34%` | `masses_31` | prediction |
| Neutrino ratio $\Delta m^2_{21}/\Delta m^2_{31}$ | `0.02834` | `0.0295` | `−3.9%` | `masses_31` | prediction |
| Neutrino mass sum $\sum m_\nu$ (NH) | `~59 meV` | `< 72 meV` (DESI) | testable | `masses_31` | falsifiable |
| Top pole mass $M_t(\text{pole})$ (from $M_h=125.25$) | `171.6 ± 0.5 GeV` | `172.6 ± 0.3 GeV` | `~1.6σ` | `higgs_31` | FCC-ee test |

## 3. Quantum Mechanics, Atoms (`H..Ca`), Yang–Mills & Quantum PC
| Quantity | Model | Target | Deviation | Experiment | Status |
|---|---:|---:|---:|---|---|
| Hydrogen $E_{1s}$ on 3+1 crystal `mir31` | **`−13.587 eV`** | `−13.598 eV` | **`−0.081%`** | `a4_rg_bridge31` | 114-step RG bridge |
| Periodic Table `H..Ca` ($Z=1\dots 20$) | `20 / 20` bound ($B>0$) | `20 / 20` | — | `periodic31` | crystal units |
| Crystal-native $H_2$ bond curve $V(R)$ | `R_eq = 3.24` (`ΔE=−0.1305`) | bound minimum | — | `periodic31` | no Lennard-Jones |
| Double slit (Kirchhoff corr / visibility) | `0.982` / `0.975` | `1.00` / `1.00` | `1.8%` | `twoslit_crystal31` | 3+1 packet march |
| Bell CHSH (closed crystal + shadow) | `2.8284` (`2√2`) | `2√2` | `< 10⁻¹²` | `bell31` | exact |
| 3+1 local `SU(3)` YM crossover $\chi_{\max}$ | `0.44` (hyst `0.001`) | smooth | — | `ym_fss31` | local `span<1.65` |
| 3+1 local `SU(3)` MCRG flow $\Delta\beta(\beta)$ | `9/9 > 0` (`min +0.393`) | `> 0` | — | `ym_rg_flow31` | local action |
| 3+1 `0++` glueball gap $m_{0^{++}}$ | `6.39–10.34` | `> 0` | — | `ym_massgap31` | finite slice |
| 10D Quantum PC (HOM dip / 128-rail `DFT`) | `2.96e-30` / `1.6e-14` | `0` / `0` | `~10⁻¹⁵` | `quantum10d` | 20/20 OK |

## 4. Gravity, Black Hole Interior & Cosmology
| Quantity | Model | Experiment / GR | Deviation | Experiment | Status |
|---|---:|---:|---:|---|---|
| Vacuum slice law $\gamma^*$ | `1.34 ± 0.30` | `1.00` (`7.8σ` vs `−1`) | `1.1σ` | `slicerule31` | live |
| Inserted-mass gravity equivalence | `1.015 / 1.029` | `1.000` | `1.5–2.9%` | `gatom31` | live |
| Sliceless clocks $\kappa_\Phi$ from $K^{-2}$ | `1.032 ± 0.037` | `1.000` | `0.9σ` | `clock_gr31` | live (`GM=0.35`) |
| Shapiro front calibration (Ein / Newt / Nord) | `1.051 / 0.548 / 0.000` | `1.000 / 0.500 / 0.000` | `5%` | `clock_gr31` | parametric cone |
| GW quadrupole ratio (`wave / static`) | `1.00 ± 0.02` | `1.00` | `2%` | `gwzonefast_31` | live |
| BH interior bounce (`M=1.5`: $r_{\min}$, $K_{\max}$) | `0.630 > 0`, `24.75 < ∞` | no singularity | — | `bh_interior31` | 6D wall `3681` |
| Native 3+1 BH graph (`trap_out`, area law) | `0`, `r_+^{2.113±0.076}` | `0`, `r_+^2` | `>11σ` vs $r^3$ | `bh_crystal31` | fixed $v(r)$ bg |
| CMB spectral index $n_s$ ($N_e = 51.15$) | `0.9618` | `0.9649 ± 0.0042` | `−0.73σ` | `bigbang31` | 0 params |
| CMB tensor-to-scalar ratio $r$ ($\alpha=4/9$) | **`0.00189`** | `< 0.036` (BICEP) | `9/4×` vs Star. | `bigbang31` | LiteBIRD test |
| Dark matter $\Omega_D h^2$ ($T_{\text{RH}}^{\text{cont}}$) | **`0.132`** | `0.120 ± 0.001` | `+10%` | `bigbang31` | 0 params |
| Baryons $\eta_B^{\max}$ (2-flavor $N_2$ ODE) | `(0.88–1.40)·10⁻⁹` | `6.12·10⁻¹⁰` | `O(1)` $\delta_{\text{CP}}$ | `bigbang31` | single regime |
| Dark energy $\alpha_\Lambda$ (`signs4d`, $w=-1$) | `0.0256` ($\Lambda A_{\max}=3.75$) | `0.02–0.04` (`4.20`) | `−11%` | `cosmo_dark31` | DESI test |

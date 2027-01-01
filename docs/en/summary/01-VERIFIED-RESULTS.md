# 01. Verified Standing Results

> *Only active, unrevoked results. Discarded hypotheses are listed in [03-DEAD-ENDS-AND-REVISIONS.md](03-DEAD-ENDS-AND-REVISIONS.md).*

## Block 1. Core, Causal Order & Spacetime
- **Two-line rule (`core.py`):** event iff 10D shadow lies in ball $|p'|^2 \le r^2$; order $A \prec B$ iff $B - A$ lies inside the future light cone.
- **No null pairs & Golden Inequality (`nonull`, `GoldenRing.lean`):** $|\Delta s^2| \cdot |\Delta s'^2| \ge 1$.
- **Exact discrete Lorentz symmetry (`whytau`, `bd6_31`, `LorentzBoost.lean`):** boost $\cosh\eta_0 = \tau$ ($0.786c$) maps crystal onto itself (`17,497/17,497`); Zariski-dense $\Gamma \subset SO(3,1)$ forbids vacuum dispersion.
- **Strict aperiodicity (`SymmetryProtection.lean`):** no nonzero period preserves the shadow window $\implies$ no compact Brillouin torus $\mathbb{T}^4$ (bypasses Nielsen–Ninomiya fermion doubling).
- **Dimension, layers & scale iterator:** $\hat d = 4.026$ (`propagator31`), exact $\tau \cdot W_r = W_{r/\tau}$ (`lupa11`), fundamental length $\bar{a}_4 / \ell_P = \pi\sqrt{2}$, mass grain $M_G = 6.5135\times 10^{17}\text{ GeV}$.

## Block 2. Thin Space, Three Generations & `SO(10)`
- **3-generation threshold:** discontinuous onset at $r = \tau = 1.61803$ ($73 \to 3813 \to 5917$); plateau $r^2 \in (3, 3 + \tau^{-4})$ gives $5917 \to 245 \to 13 \to 1$.
- **Exact golden density & lepton shift (`GoldenWindow.lean`):** $\rho^* = p(1-p) = \tau^{-3} = 0.23606798$ and $\lambda_L = 1/\rho^* - 3 = 2/\tau = 1.236068$ (single algebraic identity).
- **Five shadow bits (`where31`, `dz_31`, `SpinorBits.lean`, `SymmetryProtection.lean`):** 16 states of `SO(10)`, exact anomaly cancellation, $Q \in \frac{1}{3}\mathbb{Z}$, $Q(p)+Q(e^-)=0$, $Q(n)=0$, and PS-D breaking.

## Block 3. Fermion Masses, Neutrinos & Mixing
- **Mass ladder (`masses_31`):** $n(F,f,a) = 20(1+a) + 10F + (4-2a)f$ reproduces all 9 charged fermions with mean ratio `1.0048` and log-RMS `1.45%`.
- **Seesaw neutrinos:** $m_{\nu 3} = 0.04993\text{ eV}$ (`−0.34%`), $m_{\nu 2} = 0.00842\text{ eV}$, normal ordering, $\sum m_\nu \approx 59\text{ meV}$.
- **CKM & PMNS (`ckmedge_31`):** 6 CKM elements within `2–13%`; PMNS $30^\circ/46^\circ/9^\circ$.

## Block 4. Gauge Couplings (0 Coupling Inputs), Higgs & Yang–Mills
- **Exact `d_thick = 4` fixation:** 10D ball weight $\operatorname{Vol}(B_4) \propto (r^2 - |y'|^2)^2$ gives $y_2/x_2 = 1.260925$ vs 2-loop PS-D `1.260945` (`−16.4 ppm`, $112\text{–}537\times$ sharper than any other $d_{\text{thick}}$).
- **Radiative $\Delta_R$ threshold (`a4_rg_bridge31`):** $\lambda_\Delta(M_{\text{UV}})=0, y_M(M_{\text{UV}})=\lambda_L$ run strictly top-down $\implies M_\Delta/M_X = 0.788$ (1-loop band $[0.664, 0.908]$), predicting $\alpha_s(M_Z) = 0.11700$ (`−0.85%`), $\Lambda_{\text{QCD}} = 0.3760\text{ GeV}$ (`−4.54%`), $\alpha_{\text{em}}(0)^{-1} = 137.270$ (`+0.17%`), $\sin^2\theta_W = 0.23173$ (`+0.22%`).
- **Higgs mass (`higgs_31`):** $\lambda(M_{\text{UV}})=0 \implies M_h = 125.00 \pm 0.3\text{ GeV}$ (exp `125.25 GeV`); reverse prediction $M_t(\text{pole}) \approx 171.6 \pm 0.5\text{ GeV}$.
- **Yang–Mills (`Paper IV`, `CrystalYangMills.lean`):** machine-proved unconditional mass gap $\Delta_\Sigma(\beta)>0$ on every finite causal slice at any $\beta \ge 0$, strong CP $\theta_{\text{QCD}}=0$, 2D scaling bridge (given input $\sigma_{\text{phys}}>0$) + discrete OS quadratic positivity $\sum w_i f_i^2 \ge 0$; on 3+1 local action (`span < 1.65`) smooth crossover ($\chi_{\max}=0.44$), 9/9 positive MCRG flow ($\min\Delta\beta = +0.3926$), and $0^{++}$ glueball gap.

## Block 5. Quantum Mechanics, Atoms (`H..Ca`) & 10D Quantum PC
- **Direct Hydrogen on 3+1 crystal (`a4_rg_bridge31`):** 114-step golden RG bridge + `resolvent.levels` ($K^{-2}$) on `mir31` $\implies E_{1s} = -13.545\text{ eV}$ (`+0.39%`, monotonic over $L=1.2\dots 3.5$).
- **Periodic Table `H..Ca` (`periodic31`):** 20/20 bound elements ($Z=1\dots 20$) in crystal units + crystal-native $H_2$ curve $V(R)$.
- **Quantum optics & Bell:** `twoslit_crystal31` (`0.982` Kirchhoff corr), `observer_crystal31`, `hom_crystal31`, `bell31` ($S = 2\sqrt{2}$), `quantum10d` (10D diamond-DAG QC, 128-rail zero-statevector waveguide, unitary Shor).

## Block 6. Gravity, GR & Black Hole Interior
- **GR laws:** Weyl term $1 + r_w^2 R/12$ (`window31`), vacuum slice $\gamma^* = 1.34 \pm 0.30$ (`7.8σ` vs Nordström, `slicerule31`), inserted-mass equivalence `1.015/1.029` (`gatom31`), sliceless clocks $\kappa_\Phi = 1.032 \pm 0.037$ & Shapiro calibration `1.051` (`clock_gr31`), GW speed $c$ & GR quadrupole `1.00 ± 0.02` (`gwzonefast_31`).
- **No singularity inside black holes (`bh_interior31`, `bh_crystal31`):** 6D wall $V_E(1.60)/V_0 = 3681.38$ halts collapse at $r_{\min} > 0$, finite $K_{\max}$; on 4,251 real $\mathbb{Z}[\tau]^4$ events: 0 outward links across $r_+$, area law $N_{\text{cross}} \propto r_+^{2.113 \pm 0.076}$ ($>11\sigma$ vs volume), live packet halting at $\langle r\rangle_{\min}=1.408$.

## Block 7. Cosmology & Dark Sector
- **10D radion ($\alpha = 4/9$, `bigbang31`):** $V_E = V_0(1-\Omega^{-2})^2$ protects 3 generations ($V_E(1.60)/V_0 = 3681$) and predicts $n_s = 0.9618$, **$r = 0.00189$** (`9/4×` below 4D Starobinsky).
- **Dark matter `D` & baryons:** R-parity $P_R = -1$ Majorana fermion ($m_D = 8.61\times 10^{13}\text{ GeV}$, $M_r/m_D = \tau/4 < 2$ forbids $r\to DD$); 0-parameter Bogoliubov gives $\Omega_D h^2 = 0.132$ at $T_{\text{RH}}^{\text{cont}}=3.19\times 10^9\text{ GeV}$; 2-flavor $N_2$ Boltzmann ODE spans Planck $\eta_B$ and $\Omega_c/\Omega_b = 5.90$ at $O(1)$ CP phase.
- **Dark energy $\Lambda$ (`cosmo_dark31`):** 4D symplectic Sorkin cat (`signs4d`) gives $\nu = 0.978$, $\alpha_\Lambda = 0.0256$, $\Lambda A_{\max} = 3.75$, exact $w = -1$.

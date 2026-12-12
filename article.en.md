# Ten-Dimensional Golden Quasicrystal: From Two Rules to the Standard Model, Gravity, and Cosmology

> **Living overview for a physicist (v3)** · Verified against live code and machine-checked **Lean 4** proofs (`lean/GoldenCrystal/`, **9 modules, 0 `sorry`, 0 `axiom`**) · One-command reproduction: `python reproduce_paper.py` (**76/76 `ok`**) · Interactive 3D Studio: `cd goldlab && python -m goldlab`.
>
> *[Русская версия](article.md) · [English Docs Index](docs/en/00-README.md) · [arXiv Papers I–IV](papers/)*

---

## 0. What This Model Is — and How to Read the Provenance Tags

Every claim below carries an explicit tag:
- **[from order]** — derived algebraically or numerically from the two discrete crystal rules (zero fitted physical parameters);
- **[semi-derived / structural choice]** — uses a minimal explicitly stated boundary choice or 1-loop scheme conversion;
- **[known physics]** — standard textbook QFT/RG/GR machinery applied to crystal-derived inputs.

No background fields, external metric, Dirac sea, or fitted gauge couplings enter the core.

---

## 1. The Core: Two Lines of Code

Let $\tau = (1 + \sqrt{5})/2$ be the golden ratio and $\tau' = -1/\tau$ its Galois conjugate in $\mathbb{Q}(\sqrt{5})$. Consider $\mathbb{Z}[\tau]^{10}$ split into **4 thick spacetime axes** $(t, x, y, z)$ and **6 thin internal axes** $y_1,\dots,y_6$, with time scaled by $\sqrt{\tau}$ (and its shadow by $\sqrt{|\tau'|}$). Two rules define the universe (`goldlab/world/core.py`):

1. **Event existence:** $p \in \mathbb{Z}[\tau]^{10}$ is an event of the world iff its 10D Galois shadow $p'$ lies in the Euclidean ball $|p'|^2 \le r^2$.
2. **Causal order:** $A \prec B$ iff $B - A$ lies inside the future Minkowski light cone ($t_B - t_A > |\mathbf{x}_B - \mathbf{x}_A|$).

### Exact Algebraic Consequences (`GoldenRing.lean`, `LorentzBoost.lean`, `SymmetryProtection.lean`) **[from order]**
- **No null pairs & Golden Inequality:** for any $A \neq B$, the $\mathbb{Q}(\sqrt{5})$ norm of their interval is a nonzero integer, so $|\Delta s^2| \cdot |\Delta s'^2| \ge 1$ (`nonull`, `GoldenRing.lean`).
- **Exact discrete Lorentz symmetry:** the boost with rapidity $\eta_0 = \operatorname{arcosh}(\tau) = 1.0613$ ($\cosh\eta_0 = \tau$, $v/c = 1/\sqrt{\tau} \approx 0.786$) maps the crystal **bijectively onto itself** ($17{,}497/17{,}497$ in 3+1, `whytau`, `bd6_31`, `LorentzBoost.lean`). $\Gamma = O(Q, \mathbb{Z}[\tau])$ is Zariski-dense in $SO(3,1)$, forbidding vacuum dispersion of light and gravitational waves to all orders.
- **Strict aperiodicity (bypassing Nielsen–Ninomiya):** no nonzero shift $T \in \mathbb{Z}[\tau]$ preserves the bounded shadow ball (`aperiodic_no_window_period`, `SymmetryProtection.lean`) — there is no compact periodic Brillouin torus $\mathbb{T}^4$ and no fermion doubling.
- **Euclidean shadow & spherical window:** $N(\tau) = -1 \implies \tau' < 0$ (positive-definite shadow); Lorentz boosts act as irrational shadow rotations, forcing a spherical window.
- **Emergent dimension & exact scale iterator:** diamond counting gives $\hat d = 4.026$ (`propagator31`); scaling by $\tau$ yields exact self-similarity $\tau \cdot W_r = W_{r/\tau}$ (`lupa11`).
- **Fundamental unit & mass grain:** counting elementary turns fixes $G = \bar{a}_4^2/(2\pi^2) \implies \bar{a}_4/\ell_P = \pi\sqrt{2} = 4.44288$, and discrete time-layer spacing $k_2 = 2/\sqrt{\pi}$ yields **$M_G = M_P k_2/(\pi\sqrt{2}\,N_{\text{eff}}^{1/4}) = 6.5135\times 10^{17}\text{ GeV}$**.

---

## 2. Six Thin Axes, Three Generations, and `SO(10) → PS-D → SM`

### Three-Generation Threshold & Exact Golden Density $\rho^* = \tau^{-3}$ **[from order]**
Under $\times\tau$ on the 6 thin axes:
- For $r < \tau = 1.61803$, only 1–2 generations exist ($1 \to 73$ labels).
- **At $r = \tau$, three generations switch on discontinuously** ($73 \to 3813 \to 5917$).
- On the plateau $r^2 \in (3, 3 + \tau^{-4})$, the thin alphabet stays fixed at **5,917 labels**, giving **$5917 \to 245 \to 13 \to 1$**.

With single-plane exterior probability $p = 1 - \tau^{-2} = \tau^{-1}$, the unique golden occupancy variance inside the plateau (`GoldenWindow.lean`) is:
$$\rho^* = p(1-p) = \tau^{-3} = 0.23606798\dots \qquad (r_* = 1.762511,\; N_{\text{eff}} = 513.572).$$

### Five Shadow Bits → `SO(10)` Spinor `16` & Lepton Shift $\lambda_L = 1/\rho^* - 3$ **[from order]**
Three color bits $(r, g, b)$ from 6 thin axes + two weak bits $(u, d)$ from 4 thick axes with even parity yield exactly $2^4 = 16$ fermion states (`where31`, `dz_31`, `SpinorBits.lean`, `SymmetryProtection.lean`):
- $Q = T_3 + Y$ ($Y = -n_{\text{color}}/3 + n_{\text{weak}}/2$) proves third-integer charge quantization $Q \in \frac{1}{3}\mathbb{Z}$, exact neutrality $Q(p)+Q(e^-)=0$, $Q(n)=0$, electron stability, and exact cancellation of all 4 gauge/gravitational anomalies.
- The $4+6$ split selects Pati–Salam **PS-D** ($SU(4)_C \times SU(2)_L \times SU(2)_R$ with $\Delta_L+\Delta_R=(10,3,1)+(10,1,3)$ and $(1,2,2)$).
- The ratio of colorless $\{000,111\}$ to colored $\{100,011\}$ orbits is an exact identity of $\rho^*$ (`lambdaL_from_rhoStar_inv`, not a second input!):
  $$\lambda_L = \frac{1 - 3\rho^*}{\rho^*} = \frac{1}{\rho^*} - 3 = \tau^3 - 3 = \frac{2}{\tau} = 1.236068 \quad (\text{exp: } 1.236 \pm 0.012).$$

---

## 3. Gauge Couplings (Zero Experimental Coupling Inputs), Higgs Mass, and QCD

### Kaluza–Klein Shadow Moments & Exact Fixation of `d_thick = 4` **[from order]**
In the 10D shadow ball $|x'|^2 + |y'|^2 \le r^2$, for each thin label $y'$ the allowed 4D shadow fills a 4-ball of radius $R_4(y') = \sqrt{r^2 - |y'|^2}$ whose volume is $\operatorname{Vol}(B_4(R_4)) \propto (r^2 - |y'|^2)^2$ (exponent $d_{\text{thick}}/2 = 2$, not a free choice). Scanning $d_{\text{thick}}$ at $\rho^* = \tau^{-3}$ (adjusting both $\operatorname{Vol}(B_d)$ and $\langle x'_\mu{}^2\rangle = R_d^2/(d+2)$) locks onto $d_{\text{thick}} = 4$ with **$112\times\text{–}537\times$** better precision than neighboring dimensions:

| $d_{\text{thick}}$ | $y_2 / x_2$ | Deviation from 2-loop PS-D (`1.260945`) |
|---:|---:|---:|
| 2 | 1.223577 | −29,635 ppm |
| 3 | 1.249848 | −8,801 ppm |
| **4** | **1.260925** | **−16.4 ppm** |
| 5 | 1.264437 | +2,769 ppm |
| 6 | 1.263262 | +1,837 ppm |

Meanwhile $d_{\text{thin}} = 6$ is selected independently by three generations ($5917 \to 245 \to 13 \to 1$) and $\operatorname{Spin}(6) \cong SU(4)_C$.

### Radiative $\Delta_R$ Threshold & All Four SM Couplings (`a4_rg_bridge31`) **[semi-derived + known physics]**
At the UV crystal grain $M_{\text{UV}} = M_P/(\pi\sqrt{2}) = 2.748 \times 10^{18}\text{ GeV}$, **zero** experimental gauge couplings enter as inputs — only two structural boundary conditions:
1. **Flat window:** $\lambda_\Delta(M_{\text{UV}}) = \lambda(M_{\text{UV}}) = 0$ (no bare shadow potential);
2. **Lepton-orbit Majorana Yukawa:** $y_M(M_{\text{UV}}) = \lambda_L = 2/\tau = 1.23607$.

Running the coupled 1-loop $(y_M, \lambda_\Delta)$ RGE in $SU(4)\times SU(2)_R$ down to $M_{\text{pair}} = 4.306 \times 10^{13}\text{ GeV}$ yields $y_M(M_R) = 1.125$ and $M_\Delta / M_X = 0.853$. Subsequent 2-loop PS-D $\to$ 2-loop SM $\to$ 4-loop QCD running predicts (with full 1-loop scheme uncertainty band $c_y \in [4, 5]$):

| Observable | Crystal prediction (0 coupling inputs) | Experiment (PDG) | Relative error |
|---|---:|---:|---:|
| $\alpha_s(M_Z)$ | **`0.11805 ± 0.0021`** (`0.1158…0.1200`) | `0.11800 ± 0.0009` | **`+0.04%`** |
| $\Lambda_{\text{QCD}}$ | **`0.3948 ± 0.038 GeV`** (`0.356…0.431`) | `0.3939 GeV` | **`+0.23%`** |
| $\alpha_{\text{em}}(0)^{-1}$ | **`137.059 ± 0.42`** (`136.68…137.52`) | `137.036` | **`+0.017%`** |
| $\sin^2\theta_W(M_Z)$ | **`0.23148 ± 0.00050`** (`0.23102…0.23202`) | `0.23122` | **`+0.11%`** |
| **Higgs pole mass $M_h$** | **`125.00 ± 0.3 GeV`** (`higgs_31`, $\lambda(M_{\text{UV}})=0$) | `125.25 ± 0.17 GeV` | **`−0.20%`** |

*(Reverse prediction: requiring $\lambda(M_{\text{UV}}) = 0 \to M_h = 125.25\text{ GeV}$ predicts **$M_t(\text{pole}) \approx 171.6 \pm 0.5\text{ GeV}$** vs current PDG $172.6 \pm 0.3\text{ GeV}$ — a $1.6\sigma$ tension directly testable at the FCC-ee / ILC $t\bar t$ threshold to $\pm 0.05\text{ GeV}$.)*

---

## 4. Fermion Mass Ladder, Neutrinos, and Mixing (`masses_31`, `ckmedge_31`)

Mass is the turn frequency of a causal chain at deep events ($m = \theta \cdot p$). Each elementary bivector turn $\exp(\Gamma_a\Gamma_b)$ requires a deep pair ($\tau^{-20}$ base):
$$n(F, f, a) = 20(1 + a) + 10 F + (4 - 2a) f, \qquad a \in \{0, 1, 2\}.$$
- **All 9 charged fermions (`u, c, t, d, s, b, e, μ, τ`):** mean ratio **`1.0048`** (`+0.48%`), log-RMS spread **`1.45%`**, worst deviation `2.5%`, invariant $(\mu/e)/(s/d) = 10.6$ (exp $10.61 \pm 0.2$).
- **Type-I seesaw neutrinos:** $M_R(k) = 2 M_G \tau^{-20} \lambda_L \tau^{-20k}$ gives $M_3 = 1.064\times 10^{14}$, $M_2 = 7.037\times 10^9$, $M_1 = 4.652\times 10^5\text{ GeV}$, yielding **$m_{\nu 3} = 0.04993\text{ eV}$** (exp `0.0501 eV`, `−0.34%`), $m_{\nu 2} = 0.00842\text{ eV}$, $\Delta m^2_{21}/\Delta m^2_{31} = 0.02834$ (exp `0.0295`), **normal ordering**, and **$\sum m_\nu \approx 59\text{ meV}$**.
- **CKM & PMNS:** CKM edge rule reproduces all 6 elements within `2–13%`; PMNS $\theta_{12}\approx 30^\circ, \theta_{23}\approx 46^\circ, \theta_{13}\approx 9^\circ$ (exp `33°/49°/8.6°`).

---

## 5. Sliceless Dynamics, Quantum Mechanics, Periodic Table (`H..Ca`), and Yang–Mills

### Unified 3+1 Engine (`ExchangeWorld` & Resolvent $K^{-2}$) **[from order]**
- **Dispersion & quantum optics:** 3+1 propagator reproduces $\omega^2 - k^2 = m^2$ (`propagator31`: $\omega/\omega_0 = 0.9947$, anisotropy `0.001`), double-slit interference (`twoslit_crystal31`, Kirchhoff corr `0.982`, visibility `0.975`), quantum eraser (`observer_crystal31`), Hong–Ou–Mandel dip (`hom_crystal31`), spin-statistics (`spinstat31`), and closed-system Bell CHSH **$S = 2\sqrt{2} = 2.8284$** (`bell11`, `bell31`).
- **114-step golden RG bridge to physical Hydrogen (`a4_rg_bridge31`):** exact self-similarity $\tau^{114.22}\bar{a}_4 = a_0$ connects the Planck grain to the Bohr radius. Evaluating `resolvent.levels` ($K^{-2}$, **no hardcoded $1/r$**) on the real 3+1 crystal `mir31` with the *derived* $\alpha_{\text{em}}(0)^{-1} = 137.059$ and $m_e$ gives monotonic convergence across $L = 1.2\dots 3.5$ (`0.6418 → 0.8526`, ratio `1.0055` at $1/L\to 0$) $\implies$ **$E_{1s}(\text{H}) = -13.587\text{ eV}$** vs experiment **$-13.598\text{ eV}$** (`−0.081%`). *(This verifies continuum convergence of the discrete $K^{-2}$ resolvent using the derived $\alpha_{\text{em}}$, not an independent second measurement of $\alpha_{\text{em}}$.)*
- **Periodic Table `Z = 1..20` (`H..Ca`, `periodic31`) & crystal-native $V(R)$:** in dimensionless crystal units ($m_{\text{lat}}=1, \alpha_{\text{lat}}=0.20\dots 0.80$), `resolvent.atom_fci` produces strictly bound ground states ($B > 0$, `20/20 ok`) from Hydrogen through Calcium, plus the covalent $H_2$ curve $V(R)$ ($R_{\text{eq}} = 3.24$ crystal steps $\approx 2.59\,a_0$, $\Delta E = -0.1305$) driving interatomic forces in the 3D simulator without a hand-written Lennard-Jones potential.
- **10D Crystal Quantum Computer (`quantum10d`):** 11-event diamond cells in $\mathbb{Z}[\tau]^{10}$ yield exact $U(2)$ gates (leakage $\le 1.3\times 10^{-15}$), HOM dip $2.96\times 10^{-30}$, Knill `CSign` ($p = 2/27$), deterministic exchange `CNOT`, 128-rail zero-statevector waveguide (`CrystalWaveMesh`), and honest 2-register unitary Shor ($N \le 63$).
- **Yang–Mills & Mass Gap (`Paper IV` + 3 Lean 4 modules):**
  - *Machine-proved (`0 sorry, 0 axiom`):* exact Wilson plaquette invariance, asymptotic freedom $3b_0 = 11 N_c > 0$, strong CP $\theta_{\text{QCD}} = 0$ for CP-even real crystal action (`SymmetryProtection.lean`), **unconditional mass gap $\Delta_\Sigma(\beta) > 0$ on every finite causal slice at any $\beta \ge 0$** via Doeblin–Dobrushin contraction (`CrystalYangMills.lean`), unconditional 2D continuum limit, and conditional 4D RG reduction (`GoldenRGAttack.lean`).
  - *3+1 crystal `SU(3)` Monte Carlo (`ym_fss31`, `ym_rg_flow31`, `ym_massgap31`):* finite-size scaling exposed a mean-field artifact in the full nonlocal graph (131 diamonds/link, $\chi_P = 922.7$); restricting to the **local action** (`span < 1.65`, 4.6 diamonds/link) yields a smooth crossover ($\chi_{\max} = 0.44$, hysteresis `0.0010`), positive MCRG flow across 9/9 couplings ($\min \Delta\beta = +0.3926$), and a $0^{++}$ glueball gap $m_{0^{++}} \in [6.39, 10.34]$.
  - *Honest boundary:* the Clay Millennium continuum problem on $\mathbb{R}^4$ ($a\to 0, V\to\infty$ simultaneously) remains open in two explicit analytic lemmas (absence of real-axis Lee–Yang zeros at $V\to\infty$ and non-perturbative control of irrelevant operators + OS reflection positivity).

---

## 6. Gravity, GR, Black Hole Interior, and Gravitational Waves

- **Einstein–Hilbert action & vacuum slice law (`window31`, `slicerule31`, `slicerank31`, `countvol31`):** Weyl tube volume around a curved slice yields $1 + r_w^2 R/12$; the vacuum diamond rule selects $\gamma^* = 1.34 \pm 0.30$ ($7.8\sigma$ against Nordström $\gamma = -1$); embedding matter rank is 3; outside mass, event counting enforces $f\cdot h = 1$.
- **Inserted-mass gravity & sliceless clocks (`gatom31`, `clock_gr31`):**
  - Gravity generated purely from the worldline of an inserted mass (`ExchangeWorld.level(rate=1+κM·UL)`) confirms equivalence (`1.015/1.029`, `gatom31`).
  - In `clock_gr31`, $\Phi_{\text{order}}(r)$ is read via $K^{-2}$ on `mir31` (input mass weight $GM=0.35$), giving clock rate **$\kappa_\Phi = 1.032 \pm 0.037$** (GR `1.000`); Shapiro front calibration on $\mathbb{Z}[\tau]^4$ gives Einstein **`1.051 ± 0.032`**, Newton `0.548`, Nordström `0.000`.
- **Gravitational waves (`gwpair31`, `gwworld31`, `gwzonefast_31`):** exact speed $v_{\text{GW}} = c$ (from discrete Lorentz group $\Gamma$, matching GW170817) and GR quadrupole ratio `wave/static = 1.00 ± 0.02`.
- **Black hole interior without singularity (`bh_interior31`, `bh_crystal31`):**
  - Both $\bar{a}_4 = \pi\sqrt{2}\ell_P$ and the discrete 6D thin-window wall ($V_E(1.60)/V_0 = 3681.38$) halt collapse at a regular 6D core: `bh_interior31` shows smooth horizon crossing and bounce ($M=1.5 \implies r_{\min}=0.630 > 0$, $K_{\max}=24.75 < \infty$).
  - `bh_crystal31` runs directly on **4,251 real $\mathbb{Z}[\tau]^4$ events (77,099 causal links)**: strictly **0 outward links** from inside $r_+$, direct Bekenstein–Hawking **area law $N_{\text{cross}} \propto r_+^{2.113 \pm 0.076}$** ($>11\sigma$ against volume law), and a live 3+1 quantum packet halting at $\langle r\rangle_{\min}=1.408 > 0$ with $\max|\psi|^2 = 0.3424 < \infty$. *(Honest boundary: fixed background cone tilt $v(r)$, without full quantum-gravity superposition over geometries $\sum_G e^{iS[G]}|G\rangle$.)*

---

## 7. Cosmology: 10D Radion ($\alpha = 4/9$), Dark Matter `D`, Baryons, and $\Lambda$ (`bigbang31`, `cosmo_dark31`)

### Non-Perturbative Window Potential from Pair Counting **[from order + known physics]**
As the 6D thin-window radius $r(\eta)$ varies, the 4D event density scales as $\Omega^2(r) = (r/r_*)^6$. Balancing 2-body causal-pair repulsion ($\propto \Omega^4$) and 1-body event attraction ($\propto \Omega^2$) around $\rho^* = \tau^{-3}$ yields $V_J(r) = V_0(\Omega^2 - 1)^2$. In the Einstein frame ($g_E = \Omega^2 g_J$, canonical 10D radion $\phi/M_{\text{Pl}} = \sqrt{24}\ln(r/r_*)$ for $d=6$):
$$V_E(r) = V_0\left(1 - \frac{1}{\Omega^2(r)}\right)^2 = V_0\left(1 - e^{-\sqrt{3/2}\,\phi/M_{\text{Pl}}}\right)^2.$$
1. **$r < \tau = 1.618$ (3-generation barrier):** 6D alphabet collapse ($5917 \to 73 \to 1$) erects a quantum wall **$V_E(1.60)/V_0 = 3681 \to +\infty$**.
2. **$r = r_* = 1.7625$ (today):** exact classical vacuum $V_E = V_E' = 0$.
3. **$r > r_*$ (inflation):** exact **$\alpha$-attractor with $\alpha = (d+2)/(3d) = 4/9$** (`RadionAttractor.lean`).

With radion mass $M_r = M_{\text{pair}}/\lambda_L = 3.484\times 10^{13}\text{ GeV}$ and gravitational decay $r \to 4h$ (continuous reheating $T_{\text{RH}}^{\text{cont}} = 3.19\times 10^9\text{ GeV}$, instantaneous upper bound $T_{\text{RH}}^{\text{inst}} = 5.80\times 10^9\text{ GeV}$), self-consistent e-folding gives $N_e = 51.15$:
- **Full potential solution:** **$n_s = 0.9618$** ($-0.73\sigma$ Planck), **$r = 0.00189$** (vs 4D Starobinsky $0.00402$, ratio `2.13×`), $A_s = 2.40\times 10^{-9}$ (Planck `2.10e-9`).
- **Large-$N_e$ asymptotic limit:** $n_s = 1 - 2/N_e = 0.9609$, $r = (16/3)/N_e^2 = 0.00204$ vs Starobinsky $12/N_e^2 = 0.00459$ — exact ratio **$9/4 = 2.25\times$** (`tensor_ratio_starobinsky_vs_crystal`, directly testable by **LiteBIRD / CMB-S4**).

### R-Parity-Protected Majorana Dark Matter `D` & Single-Regime Baryons **[from order + known physics]**
- **Exact stability (`SpinorBits.lean`):** PS-D breaking ($\Delta(B-L)=\pm 2$) preserves exact R-parity $P_R = (-1)^{3(B-L)+2s}$. The 0-form **Majorana fermion `D`** $(\mathbf{1}, s=\tfrac{1}{2}, B-L=0)$ has **$P_R = -1$** $\implies$ `D → SM` is strictly forbidden even by Planck-scale operators. *(TeV WIMPs in $\mathbf{10}/\mathbf{45}$ break PS-D running by $12.7\%/14.7\%$.)*
- **Mass & kinematic protection (`GoldenWindow.lean`):** $m_D = 2 M_G \tau^{-20} = 8.612\times 10^{13}\text{ GeV}$; $M_r/m_D = 1/(2\lambda_L) = \tau/4 \approx 0.405 < 2$ forbids direct decay $r \to DD$ identically (margin `4.94×`).
- **0-parameter Bogoliubov abundance:** 2nd-order adiabatic Bogoliubov integration on real 10D radion oscillations $\phi(t)$ with conformal mass $m_D(\phi) = m_D/\Omega(\phi)$ yields, at primary continuous reheating $T_{\text{RH}}^{\text{cont}} = 3.19\times 10^9\text{ GeV}$, **$\Omega_D h^2 = 0.132$** (`+10%` vs Planck `0.120`, reheating systematic; instantaneous upper bound `0.240`).
- **Single-regime 2-flavor $N_2$ leptogenesis:** $M_2 = 7.04\times 10^9\text{ GeV}$ lies in the 2-flavor window $(10^9, 10^{12})\text{ GeV}$ (while $N_3$ is suppressed by $e^{-70}$ and $N_1$/resonance are closed by $\tau^{-20}$). Coupled 2-flavor Boltzmann ODEs with $N_1$-washout give $\eta_B^{\max} = (0.88\text{–}1.40)\times 10^{-9}$, spanning Planck $\eta_B = 6.12\times 10^{-10}$ and **$\Omega_c/\Omega_b = 5.90$** (Planck `5.36`, `+10%`) within the **same** radion regime at natural $O(1)$ CP phase $|\sin\delta_{\text{eff}}| = 0.44\text{–}0.70$ ($\delta_{\text{CP}}$ itself is not yet derived).

### Dark Energy $\Lambda$ ($w = -1$) — 4D Sorkin Cat (`cosmo_dark31`) **[semi-derived]**
An empty crystal is flat ($V_E(r_*)=0$); unimodular gravity leaves $\Lambda$ as an integration constant with exact **$w = -1$**. A 4D symplectic Arnold cat over all 4 shadow axes (`world/sign.py: signs4d`) eliminates $(y,z)$ layer correlation blow-up and yields $\nu = 0.978 \approx 1$, **$\alpha_\Lambda = 1/(4\pi^2\sqrt{\nu}) = 0.0256$** (observed `0.02–0.04`), and $\Lambda A_{\max} = 3.75$ (Planck `4.20`).

---

## 8. Falsifiable Predictions & Honest Open Boundaries

| # | Prediction | Value | Experiment | Falsifier (`✗`) |
|---|---|---|---|---|
| 1 | CMB tensor-to-scalar ratio $r$ | **`0.00189`** (`9/4×` below 4D Starobinsky) | **LiteBIRD, CMB-S4** | $r > 0.004$ or $r < 0.001$ |
| 2 | Dark energy equation of state $w$ | **`w = −1` exact** ($w_a = 0$) | **DESI, Euclid, Rubin** | $>5\sigma$ confirmation of $w(z) \neq -1$ |
| 3 | Neutrino ordering & sum | **Normal**, $\sum m_\nu \approx 59\text{ meV}$ | **JUNO, DESI, Euclid** | Inverted ordering or $\sum m_\nu < 50\text{ meV}$ |
| 4 | Absence of TeV electroweak WIMPs | Heavy Majorana `D` ($8.61\times 10^{13}\text{ GeV}$) | **LZ, XENONnT, HL-LHC** | Discovery of thermal Higgsino/Wino WIMP |
| 5 | Top-quark pole mass (flat window) | **$M_t(\text{pole}) \approx 171.6 \pm 0.5\text{ GeV}$** | **FCC-ee / ILC** ($t\bar t$) | Precision $M_t(\text{pole})$ outside $171.6 \pm 1.0\text{ GeV}$ |
| 6 | Proton lifetime & vacuum dispersion | $\tau_p \sim 10^{43}\text{ yr}$, $v_\gamma = v_{\text{GW}} = c$ | **Hyper-K, LIGO, LHAASO** | Proton decay $< 10^{35}\text{ yr}$ or Lorentz dispersion |

### Honest Open Boundaries
1. **Clay Yang–Mills continuum limit on $\mathbb{R}^4$:** reduced in Lean 4 to two explicit analytic lemmas (real-axis Lee–Yang zero-freeness at $V\to\infty$ and non-perturbative control of irrelevant operators + OS reflection positivity).
2. **Full quantum-gravity superposition over geometries** ($\sum_G e^{iS[G]}|G\rangle$ inside black holes) is not simulated — `bh_crystal31` evolves a live 3+1 packet on a fixed cone-tilt background.
3. **Neutrino CP phase $\delta_{\text{CP}}$** is not yet derived from order (giving an $O(1)$ window for $\eta_B$ rather than a zero-phase point prediction).
4. **Discarded dead ends** (13 tested & rejected hypotheses — scalar `D`, 2D Sorkin cat in 3+1, bare $R^2$ inflation, TeV WIMPs, nonlocal 131-diamond YM mean-field artifact, etc.) are preserved transparently in `docs/en/summary/03-DEAD-ENDS-AND-REVISIONS.md`.

---

## 9. Quick Reproduction & Verification

```bash
# 1. CPU dependencies (optional NVIDIA GPU: pip install cupy-cuda13x or cupy-cuda12x)
pip install -r requirements.txt

# 2. Machine-checked Lean 4 core (9 modules, 0 sorry, 0 axiom)
cd lean/GoldenCrystal && lake build && cd ../..

# 3. Reproduce key paper tables & numbers (76/76 ok)
python reproduce_paper.py --fast

# 4. Launch interactive 3D Studio (RU / EN switcher in header)
cd goldlab && python -m goldlab
```

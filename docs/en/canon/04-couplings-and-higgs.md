# 04. Gauge Couplings (0 Coupling Inputs), Higgs Boson, and QCD

> **Canon v2 (EN)** · Code: `goldlab/physics/sm_running.py`, `goldlab/scripts/a4_rg_bridge31.py`, `goldlab/scripts/ym_lambda31.py` · Tests: `a4_rg_bridge31`, `higgs_31`, `ym_lambda31`, `pdecay_31`.

## 1. Gauge Couplings from 10D Shadow Geometry (`−16.4 ppm`) & Fixation of `d_thick = 4`
Kaluza–Klein reduction of 10D Einstein–Hilbert geometry ($1/g^2 = \langle|K|^2\rangle/(16\pi G)$) at $\bar{a}_4/\ell_P = \pi\sqrt{2}$ yields inverse couplings directly from second shadow moments $x_2, y_2$ weighted by the exact 4-ball volume $\operatorname{Vol}(B_4(R_4)) \propto (r^2 - |y'|^2)^2$:
- $\alpha_4^{-1}(M_{\text{KK}}) = y_2 (\pi\sqrt{2}/\bar{a}_4)^2/4 + C_2(SU(4))/(12\pi)$ ($\overline{\text{DR}} \to \overline{\text{MS}}$),
- $\alpha_L^{-1}(M_{\text{KK}}) = \alpha_R^{-1}(M_{\text{KK}}) = x_2 (\pi\sqrt{2}/\bar{a}_4)^2/4 + C_2(SU(2))/(12\pi)$.

At $\rho^* = \tau^{-3}$, $y_2/x_2 = 1.260925$ matches 2-loop PS-D (`1.260945`) to **`−16.4 ppm`** — `$112\text{–}537\times$` sharper than any other $d_{\text{thick}} \neq 4$.

## 2. Radiative $\Delta_R$ Threshold & Zero-Input SM Couplings (`a4_rg_bridge31`)
At the UV grain $M_{\text{UV}} = M_P/(\pi\sqrt{2}) = 2.748\times 10^{18}\text{ GeV}$, two structural boundary conditions hold ($\lambda_\Delta(M_{\text{UV}}) = 0$ and $y_M(M_{\text{UV}}) = \lambda_L = 2/\tau$). Coupled 1-loop $(y_M, \lambda_\Delta)$ RGE integrated strictly top-down from $M_{\text{KK}}$ to $M_R$ (zero experimental gauge inputs) gives **$M_\Delta/M_X = 0.788$** (1-loop band $[0.664, 0.908]$ for $c_y \in [4, 5]$, enclosing $\tau/2 = 0.809$). Running 2-loop PS-D $\to$ 2-loop SM $\to$ 4-loop QCD predicts:
- **$\alpha_s(M_Z) = 0.11700$** (exp `0.11800`, **`−0.85%`**);
- **$\Lambda_{\text{QCD}} = 0.3760\text{ GeV}$** (exp `0.3939`, **`−4.54%`**);
- **$\alpha_{\text{em}}(0)^{-1} = 137.270$** (exp `137.036`, **`+0.17%`**);
- **$\sin^2\theta_W(M_Z) = 0.23173$** (exp `0.23122`, **`+0.22%`**).

## 3. Higgs Mass $M_h = 125.00\text{ GeV}$ & Top-Mass Prediction
The same flat-window condition $\lambda(M_{\text{UV}}) = 0$ + 2-loop PS-D + 3-loop NNLO SM running yields **$M_h = 125.00 \pm 0.3\text{ GeV}$** (exp `125.25 ± 0.17 GeV`, `higgs_31`), and inversely predicts **$M_t(\text{pole}) \approx 171.6 \pm 0.5\text{ GeV}$** (testable at FCC-ee / ILC).

## 4. QCD Confinement, Yang–Mills Mass Gap & Proton Stability
- 3+1 `SU(3)` crystal action exhibits linear string tension $V(r)=\sigma r$, flux tube $E^2$, 3-quark baryon singlet (`ym31`, `ymtube_crystal31`, `baryon_tucker31`), smooth local crossover ($\chi_{\max}=0.44$), 9/9 positive MCRG flow (`ym_rg_flow31`), $0^{++}$ glueball gap (`ym_massgap31`), and machine-proved finite-slice gap + strong CP $\theta_{\text{QCD}}=0$ in Lean 4 (`CrystalYangMills.lean`, `SymmetryProtection.lean`).
- $R = \sigma(e^+e^- \to \text{hadrons})/\sigma(\mu^+\mu^-) = 3\sum Q^2 = 2 \to 10/3 \to 11/3$ (`rratio`).
- Proton lifetime $\tau_p \sim 10^{43}\text{ yr}$ (`pdecay_31`).

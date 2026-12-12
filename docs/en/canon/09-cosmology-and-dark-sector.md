# 09. Cosmology, 10D Radion ($\alpha = 4/9$), Dark Matter `D`, and Dark Energy $\Lambda$

> **Canon v2 (EN)** · Code: `goldlab/lab/cosmo.py`, `goldlab/world/sign.py`, `goldlab/instruments/jitter.py`, `goldlab/instruments/dark.py` · Tests: `cosmo_dark31`, `bigbang31`, `dark31`.

## 1. Non-Perturbative Window Potential from Pair Counting
With 4D event density $\Omega^2(r) = (r/r_*)^6$ on 6 thin axes, balancing 2-body pair repulsion ($\propto \Omega^4$) and 1-body event attraction ($\propto \Omega^2$) around $\rho^* = \tau^{-3}$ gives $V_J(r) = V_0(\Omega^2 - 1)^2$. In the Einstein frame ($g_E = \Omega^2 g_J$, canonical 10D radion $\phi/M_{\text{Pl}} = \sqrt{24}\ln(r/r_*)$):
$$V_E(r) = V_0\left(1 - \frac{1}{\Omega^2(r)}\right)^2 = V_0\left(1 - e^{-\sqrt{3/2}\,\phi/M_{\text{Pl}}}\right)^2.$$
1. **$r < \tau = 1.618$:** 6D alphabet collapse ($5917 \to 73 \to 1$) builds a quantum wall **$V_E(1.60)/V_0 = 3681 \to +\infty$** protecting 3 generations.
2. **$r = r_* = 1.7625$:** exact classical minimum $V_E = V_E' = 0$.
3. **$r > r_*$:** exact **$\alpha$-attractor with $\alpha = (d+2)/(3d) = 4/9$** (`RadionAttractor.lean`).

## 2. CMB Observables & Reheating (0 Free Parameters)
Radion mass $M_r = M_{\text{pair}}/\lambda_L = 3.484\times 10^{13}\text{ GeV}$ and gravitational decay $r \to 4h$ ($T_{\text{RH}}^{\text{cont}} = 3.19\times 10^9\text{ GeV}$, instantaneous upper bound $5.80\times 10^9\text{ GeV}$) fix $N_e = 51.15$:
- Full potential: **$n_s = 0.9618$** (`−0.73σ` Planck), **$r = 0.00189$** (vs 4D Starobinsky `0.00402`, `2.13×`), $A_s = 2.40\times 10^{-9}$ (Planck `2.10e-9`).
- Asymptotic limit: $n_s = 1 - 2/N_e = 0.9609$, $r = (16/3)/N_e^2 = 0.00204$ — exactly **$9/4 = 2.25\times$** below 4D Starobinsky (`SymmetryProtection.lean`, **LiteBIRD / CMB-S4** test).

## 3. R-Parity Dark Matter `D` & 2-Flavor Single-Regime Baryons
- **Stability:** PS-D breaking preserves $P_R = (-1)^{3(B-L)+2s}$; 0-form **Majorana fermion `D`** $(\mathbf{1}, s=\frac{1}{2}, B-L=0)$ has **$P_R = -1$** (strictly stable). TeV WIMPs in $\mathbf{10}/\mathbf{45}$ are ruled out by PS-D running (`12.7%/14.7%`).
- **Kinematic protection:** $m_D = 2 M_G \tau^{-20} = 8.612\times 10^{13}\text{ GeV}$; $M_r/m_D = \tau/4 < 2$ forbids $r \to DD$ identically (`GoldenWindow.lean`).
- **0-parameter Bogoliubov abundance:** at primary $T_{\text{RH}}^{\text{cont}} = 3.19\times 10^9\text{ GeV}$, **$\Omega_D h^2 = 0.132$** (`+10%` vs Planck `0.120`, reheating systematic).
- **2-flavor $N_2$ leptogenesis (same radion regime):** $M_2 = 7.04\times 10^9\text{ GeV} \in (10^9, 10^{12})\text{ GeV}$ gives coupled 2-flavor Boltzmann $\eta_B^{\max} = (0.88\text{–}1.40)\times 10^{-9}$, matching Planck $\eta_B = 6.12\times 10^{-10}$ and **$\Omega_c/\Omega_b = 5.90$** (Planck `5.36`) at natural $|\sin\delta_{\text{eff}}| = 0.44\text{–}0.70$.

## 4. Dark Energy $\Lambda$ ($w = -1$) — 4D Sorkin Cat (`cosmo_dark31`)
Unimodular gravity leaves $\Lambda$ as an integration constant with exact **$w = -1$**. A 4D symplectic Arnold cat (`world/sign.py: signs4d`) gives $\nu = 0.978$, **$\alpha_\Lambda = 1/(4\pi^2\sqrt{\nu}) = 0.0256$** (window `0.02–0.04`), and $\Lambda A_{\max} = 3.75$ (Planck `4.20`). The `+3.5%` residual in 3D `dustball` is diagnosed via Lagrange–Jacobi as peculiar-velocity Buchert backreaction.

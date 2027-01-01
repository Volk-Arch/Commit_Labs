# Cosmology and the Dark Sector in the 10D Golden Quasicrystal

> *English companion to `docs/КОСМОЛОГИЯ-И-ТЁМНЫЙ-СЕКТОР.md` · Code: `goldlab/lab/cosmo.py`, `goldlab/world/sign.py`, `goldlab/instruments/jitter.py`, `goldlab/instruments/dark.py` · Tests: `cosmo_dark31` (8/8 ok), `bigbang31` (18/18 ok), `dark31` (18/18 ok).*

## 1. Decomposition of the 11 + 45 Geometric Parameters of the Window Rule
The discrete window rule $|x' - s|^2 \le r^2$ in 10D has exactly 45 frame rotations and 11 translational/radial degrees of freedom:
- **45 frame rotations (`SO(10)`):** gauge fields $\mathbf{45}$;
- **4 thick phasons:** electroweak Higgs bidoublet $(1, 2, 2)$;
- **6 thin phasons:** colored triplet $(6, 1, 1)$;
- **1 window radius $r(\eta)$:** conformal 10D radion / dilaton $\mathbf{1}$.

## 2. 10D Radion Inflation ($\alpha = 4/9$) & Protection of Three Generations
With 4D density $\Omega^2(r) = (r/r_*)^6$ on 6 thin axes, the balance between 2-body causal-pair repulsion ($\propto\Omega^4$) and 1-body event attraction ($\propto\Omega^2$) around $\rho^* = \tau^{-3}$ yields in the Einstein frame:
$$V_E(r) = V_0\left(1 - \frac{1}{\Omega^2(r)}\right)^2 = V_0\left(1 - e^{-\sqrt{3/2}\,\phi/M_{\text{Pl}}}\right)^2.$$
- **$r < \tau = 1.618$:** discrete 6D alphabet collapse ($5917 \to 73 \to 1$) erects a quantum wall **$V_E(1.60)/V_0 = 3681 \to +\infty$** forbidding collapse below 3 generations.
- **$r = r_* = 1.7625$:** exact classical minimum ($V_E = V_E' = 0$).
- **$r > r_*$:** exact 10D $\alpha$-attractor with **$\alpha = (d+2)/(3d) = 4/9$** ($d=6$, `RadionAttractor.lean`).
- With $M_r = M_{\text{pair}}/\lambda_L = 3.484\times 10^{13}\text{ GeV}$ and gravitational decay $r \to 4h$ ($T_{\text{RH}}^{\text{cont}} = 3.19\times 10^9\text{ GeV}$, instantaneous upper bound $5.80\times 10^9\text{ GeV}$), self-consistent $N_e = 51.15$ gives **$n_s = 0.9618$**, **$r = 0.00189$** (full potential; asymptotic $9/4\times$ below 4D Starobinsky — LiteBIRD/CMB-S4 test), and $A_s = 2.40\times 10^{-9}$.

## 3. R-Parity-Protected Majorana Dark Matter `D` & Single-Regime Baryons
- **Why scalar `D` failed & why TeV WIMPs are excluded:** PS-D breaking ($\Delta(B-L)=\pm 2$) preserves exact $P_R = (-1)^{3(B-L)+2s}$. Scalar `D` ($s=0$) has $P_R = +1$ and decays via Planck operators in $3.1\times 10^{-26}\text{ s}$; TeV Higgsino/Wino WIMPs ($\mathbf{10}/\mathbf{45}$) break PS-D running by `12.7%/14.7%`.
- **The structural winner — 0-form Majorana fermion `D` $(\mathbf{1}, s=\frac{1}{2}, B-L=0)$:** has **$P_R = -1$** (strictly stable), derived mass **$m_D = 2 M_G \tau^{-20} = 8.612\times 10^{13}\text{ GeV}$**, and automatic kinematic protection against $r \to DD$ via $M_r/m_D = \tau/4 < 2$ (`GoldenWindow.lean`).
- **Bogoliubov abundance (no continuous fitting parameters):** 2nd-order adiabatic integration on real 10D radion oscillations gives **$\Omega_D h^2 = 0.132$** (`+10%` vs Planck `0.120`) at primary continuous reheating $T_{\text{RH}}^{\text{cont}} = 3.19\times 10^9\text{ GeV}$ (`0.240` instantaneous upper bound).
- **2-flavor $N_2$ leptogenesis:** $M_2 = 7.04\times 10^9\text{ GeV}$ lies in the 2-flavor window $(10^9, 10^{12})\text{ GeV}$ (while $N_3$ is suppressed by $e^{-70}$ and $N_1$/resonance are ruled out by $\tau^{-20}$). Exact coupled 2-flavor Boltzmann ODEs with $N_1$-washout give $\eta_B^{\max} = (0.88\text{–}1.40)\times 10^{-9}$, matching Planck $\eta_B = 6.12\times 10^{-10}$ and **$\Omega_c/\Omega_b = 5.90$** (Planck `5.36`) in the same radion regime at natural $O(1)$ CP phase $|\sin\delta_{\text{eff}}| = 0.44\text{–}0.70$.

## 4. Dark Energy $\Lambda$ ($w = -1$) & Buchert Backreaction
- **4D Symplectic Sorkin Cat (`world/sign.py: signs4d`):** pairing all 4 shadow axes eliminates the 2D-cat $(y,z)$ correlation blow-up and yields $\nu = 0.978$, **$\alpha_\Lambda = 1/(4\pi^2\sqrt{\nu}) = 0.0256$** (window `0.02–0.04`), $\Lambda A_{\max} = 3.75$ (Planck `4.20`), and exact **$w = -1$** (direct DESI test).
- **Diagnosis of the `+3.5%` residual in 3D `dustball`:** proved via the exact Lagrange–Jacobi identity to be peculiar-velocity dispersion $\langle v_{\text{pec}}^2\rangle$ (Buchert N-body backreaction), shrinking with particle number $N$.

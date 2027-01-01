# Standard Model Couplings and Direct 3+1 Crystal Hydrogen

This guide summarizes the top-down derivation of low-energy Standard Model gauge couplings and the ground-state Hydrogen energy $E_{1s}(\mathrm{H})$ directly from the geometry of the 10D golden quasicrystal $\mathbb{Z}[\tau]^{10}$ with **zero experimental gauge couplings as inputs**.

> **Reproduction:** `python reproduce_paper.py --fast` (experiment `a4_rg_bridge31`, `goldlab/goldlab/scripts/a4_rg_bridge31.py`; full formal paper in [`../../papers/paper2_sm_hydrogen.tex`](../../papers/paper2_sm_hydrogen.tex)).

---

## 1. UV Boundary Conditions from 10D Geometry

At the equilibrium golden density $\rho^* = \tau^{-3} \approx 0.23606798$ and fundamental crystal spacing $\bar{a}_4 / \ell_P = \pi\sqrt{2}$, Kaluza–Klein reduction over the 6 thin internal axes expresses the inverse gauge couplings at $M_{\mathrm{KK}}$ directly from the second moments of the shadow ball ($x_2 = \langle x'^2\rangle/6$, $y_2 = \langle y'^2\rangle/6$):

$$\alpha_4^{-1}(M_{\mathrm{KK}}) = \frac{y_2}{4}\left(\frac{\pi\sqrt{2}}{\bar{a}_4}\right)^2 + \frac{C_2(SU(4))}{12\pi}, \qquad \alpha_L^{-1}(M_{\mathrm{KK}}) = \alpha_R^{-1}(M_{\mathrm{KK}}) = \frac{x_2}{4}\left(\frac{\pi\sqrt{2}}{\bar{a}_4}\right)^2 + \frac{C_2(SU(2))}{12\pi}.$$

The ratio $y_2 / x_2 = 1.260925$ matches 2-loop Pati–Salam running with D-parity (PS-D, `1.260945`) to **`−16.4 ppm`**.

For the symmetry-breaking scalar $\Delta_R = (10, 1, 3)$, the flat-window UV boundary condition at $M_{\mathrm{UV}} = M_P/(\pi\sqrt{2})$ fixes $\lambda_\Delta(M_{\mathrm{UV}}) = 0$ and sets the Majorana Yukawa coupling to the geometric lepton-orbit factor $y_M(M_{\mathrm{UV}}) = \lambda_L = 2/\tau \approx 1.23607$. Integrating the coupled 1-loop RGE for $(y_M, \lambda_\Delta)$ strictly **top-down** from $M_{\mathrm{KK}}$ to $M_R$ yields $M_\Delta / M_X = 0.788$ (1-loop scheme band $[0.664,\; 0.908]$ for $c_y \in [4, 5]$, enclosing $\tau/2 = 0.809$).

---

## 2. Low-Energy SM Couplings and Higgs Pole Mass

Running top-down through `2-loop PS-D → Δ_L, Δ_R thresholds → 2-loop SM → 4-loop QCD` yields:

| Observable | Crystal Prediction (top-down, 0 gauge inputs) | Experiment (PDG) | Relative Deviation |
|---|---:|---:|---:|
| $\alpha_s(M_Z)$ | **`0.11700`** | `0.11800` | `−0.85%` |
| $\Lambda_{\mathrm{QCD}}^{(3)}$ ($\overline{\text{MS}}$) | **`0.3760 GeV`** | `0.3939 GeV` | `−4.54%` |
| $\alpha_{\mathrm{em}}(0)^{-1}$ | **`137.270`** | `137.036` | `+0.17%` |
| $\sin^2\theta_W(M_Z)$ | **`0.23173`** | `0.23122` | `+0.22%` |

All four PDG values lie inside the 1-loop theoretical band $c_y \in [4, 5]$. In the Higgs sector, the same flat-window condition $\lambda(M_{\mathrm{UV}}) = 0$ combined with 2-loop PS-D running and 3-loop NNLO SM matching (Buttazzo et al.) at $M_t = 172.57\text{ GeV}$ yields **`M_h = 125.00 ± 0.3 GeV`** (experiment: `125.25 ± 0.17 GeV`, `−0.20%`).

---

## 3. 114-Step Golden RG Bridge and 3+1 Crystal Hydrogen

The physical Bohr radius $a_0 = 1/(m_e \alpha_{\mathrm{em}}) \approx 5.29 \times 10^{-11}\text{ m}$ is linked to $\bar{a}_4 = \pi\sqrt{2}\,\ell_P$ by exactly **$114.22$ iterations** of the self-similar crystal scale map ($\tau^{114.22}\bar{a}_4 = a_0$). Running the derived electron Yukawa ($0.99742$ of the SM value) down to the physical pole with leptonic thresholds (`lepton_pole_from_lread`) gives $m_e(\text{pole}) = 0.5097\text{ MeV}$.

Substituting the derived $\alpha_{\mathrm{em}}(0)^{-1} = 137.270$ and $m_e(\text{pole})$ into the order-only spectral resolvent $K^{-2}$ on the real 3+1 quasicrystal $\mathbb{Z}[\tau]^4$ (`instruments/resolvent.py`, no hardcoded Euclidean $1/r$) across six box scales $L / a_0 \in \{1.2,\; 1.5,\; 2.0,\; 2.5,\; 3.0,\; 3.5\}$ shows strictly monotonic convergence ($0.6418 \to 0.6918 \to 0.7620 \to 0.8113 \to 0.8383 \to 0.8526$). Quadratic extrapolation $1/L \to 0$ gives **`E_1s(H) = −13.545 eV`** (linear limit `-13.289 eV`, analytic reference `-13.471 eV`) versus experiment **`−13.598 eV`** (**`+0.39%`**).

# 06. Atoms (`H..Ca`) and the 114-Step Golden RG Bridge

> **Canon v2 (EN)** · Code: `goldlab/instruments/resolvent.py`, `goldlab/scripts/a4_rg_bridge31.py`, `goldlab/scripts/periodic_table31.py`, `goldlab/scripts/atom3d_crystal31.py`, `goldlab/scripts/h2show_crystal31.py` · Tests: `a4_rg_bridge31`, `periodic31`, `atom3d_crystal31`, `helium31`, `h2show_crystal31`.

## 1. The $K^{-2}$ Resolvent — Field Without Euclidean Distance
On the 3+1 crystal antichain `mir31`, the common-future operator $Q$ defines eigenmodes $V$ and spectrum $k(\lambda)$ purely from causal order (no external ruler). Its resolvent $G = K^{-2}$ reproduces the Coulomb $- \alpha/r$ potential to `< 1%` without hardcoding Euclidean distance (`resolvent.field`).

## 2. 114-Step Golden RG Bridge to Physical Hydrogen (`E_1s = −13.587 eV`)
The physical Bohr radius $a_0 = 1/(m_e \alpha) \approx 5.29\times 10^{-11}\text{ m}$ is $\sim 10^{24}\times$ larger than $\bar{a}_4 = \pi\sqrt{2}\ell_P$. Direct enumeration of $10^{96}$ events is impossible, but exact crystal self-similarity $\tau \cdot W_r = W_{r/\tau}$ (`lupa11`) bridges the scales in **114.22 steps** ($\tau^{114.22}\bar{a}_4 = a_0$):
- Evaluating `resolvent.levels` ($K^{-2}$) on the real 3+1 crystal `mir31` with the derived $\alpha_{\text{em}}(0)^{-1} = 137.059$ and $m_e$ across 6 box scales $L = 1.2, 1.5, 2.0, 2.5, 3.0, 3.5$ gives strictly monotonic convergence (`0.6418 → 0.6918 → 0.7620 → 0.8113 → 0.8383 → 0.8526`, `mono = 1`).
- Quadratic extrapolation $1/L \to 0$ yields ratio `1.0055` $\implies$ **$E_{1s}(\text{H}) = -13.587\text{ eV}$** vs experiment **$-13.598\text{ eV}$** (`−0.081%`, zero experimental coupling inputs).

## 3. Periodic Table `Z = 1..20` (`H..Ca`) and Crystal-Native Bonding $V(R)$
- **All 20 elements (`H..Ca`, `periodic31`):** in dimensionless crystal units ($m_{\text{lat}}=1, \alpha_{\text{lat}}=0.20\dots 0.80$), `resolvent.atom_fci` with frozen noble-gas cores (`[He]`, `[Ne]`, `[Ar]`) yields **20/20 strictly bound ground states ($B > 0$)** from Hydrogen (`1s¹`) to Calcium (`[Ar] 4s²`).
- **Molecules & crystal-native $V(R)$:** `resolvent.h2_binding` yields the covalent $H_2$ curve ($R_{\text{eq}} = 3.24$ crystal steps $\approx 2.59\,a_0$, $\Delta E = -0.1305$), whose gradient $-\mathrm{d}V/\mathrm{d}R$ directly drives 3D molecular presets (`H₂O`, `CH₄`, `NH₃`, `CO₂`, `NaCl`, `SiO₂`, `C×12` lattice) without a hand-written Lennard-Jones formula.

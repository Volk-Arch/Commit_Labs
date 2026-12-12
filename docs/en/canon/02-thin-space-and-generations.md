# 02. Thin Space (6 Axes), Three Generations, and `SO(10) → PS-D → SM`

> **Canon v2 (EN)** · Code: `goldlab/world/iterate.py`, `goldlab/instruments/thin_families.py`, `goldlab/instruments/spinor10.py`, `goldlab/instruments/unit.py` · Tests: `masses_31`, `a4_rg_bridge31`, `where31`, `dz_31` + Lean 4 (`SpinorBits.lean`, `GoldenWindow.lean`, `SymmetryProtection.lean`).

## 1. Thin Window & Phase Threshold of Three Generations
On the 6 thin axes ($y \in \mathbb{Z}[\tau]^6$), the window is two-sided: self-dual cube $|y_a|, |y'_a| \le r$ and shadow ball $|y'|^2 < r^2$. Under $\times\tau$:
- For $r < \tau = 1.61803$, only 1–2 generations exist ($1 \to 73$ labels).
- **Exactly at $r = \tau$, three generations switch on discontinuously** ($73 \to 3813 \to 5917$).
- On the plateau $r^2 \in (3, 3 + \tau^{-4})$, the thin alphabet stays fixed at **5,917 labels**, yielding **$5917 \to 245 \to 13 \to 1$**.

## 2. Exact Golden Density $\rho^* = \tau^{-3}$
With single-plane exterior probability $p = 1 - \tau^{-2} = \tau^{-1}$, the mixed occupancy probability is:
$$\rho^* = p(1 - p) = \tau^{-3} = 0.23606798\dots \qquad (r_* = 1.762511,\; r_*^2 = 3.10644,\; N_{\text{eff}} = 513.572).$$

## 3. Five Shadow Bits → 16 Fermions of `SO(10)`
Three color bits $(r, g, b)$ from the 6 thin axes + two weak bits $(u, d)$ from the 4 thick axes with even parity yield exactly $2^4 = 16$ states (`where31`, `dz_31`, `SpinorBits.lean`):
- $Q = T_3 + Y$ with $Y = -n_{\text{color}}/3 + n_{\text{weak}}/2$ gives exact quarks, leptons, right-handed $\nu^c$, third-integer quantization $Q \in \frac{1}{3}\mathbb{Z}$, exact $Q(p)+Q(e^-)=0$, $Q(n)=0$, and electron charge protection (`SymmetryProtection.lean`).
- All four gauge and gravitational anomalies vanish identically.
- The $4+6$ split breaks `SO(10)` to Pati–Salam **PS-D** ($SU(4)_C \times SU(2)_L \times SU(2)_R$ with $\Delta_L+\Delta_R=(10,3,1)+(10,1,3)$ and $(1,2,2)$).

## 4. Exact Lepton Shift $\lambda_L = 1/\rho^* - 3 = 2/\tau$
Colorless lepton orbits $\{000,111\}$ occupy $p^3+(1-p)^3 = 1-3\rho^*$, while colored quark orbits $\{100,011\}$ occupy $\rho^*$. Their ratio is an exact identity of $\rho^*$ (`lambdaL_from_rhoStar_inv`):
$$\lambda_L = \frac{1 - 3\rho^*}{\rho^*} = \frac{1}{\rho^*} - 3 = \tau^3 - 3 = \frac{2}{\tau} = \sqrt{5} - 1 = 1.236068 \quad (\text{exp: } 1.236 \pm 0.012).$$

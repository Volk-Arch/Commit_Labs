# 01. Core, Causal Order, and the Lorentz Group

> **Canon v2 (EN)** · Code: `goldlab/world/core.py`, `goldlab/world/regions.py`, `goldlab/world/iterate.py` · Tests: `whytau`, `nonull`, `propagator31`, `layers11`, `lupa11`, `bd6_31` + Lean 4 (`GoldenRing.lean`, `LorentzBoost.lean`, `SymmetryProtection.lean`).

## 1. The World Rule (Two Lines)
The entire 10D world is defined by the golden-ratio ring $\mathbb{Z}[\tau]$ ($\tau = (1+\sqrt{5})/2$, Galois conjugate $\tau' = -1/\tau$) on 4 thick spacetime axes and 6 thin internal axes:
1. **Existence:** $x \in \mathbb{Z}[\tau]^{10}$ (time scaled by $\sqrt{\tau}$, time shadow by $\sqrt{|\tau'|}$) is an event iff its shadow $x'$ lies in the ball $|x'|^2 \le r^2$.
2. **Causal order:** $A \prec B$ iff $B - A$ lies strictly inside the future Minkowski light cone ($t_B - t_A > |\mathbf{x}_B - \mathbf{x}_A|$).

No background fields, external metrics, or random seeds enter the core.

## 2. Exact Consequences
- **No null pairs & Golden Inequality:** for any $A \neq B$, the $\mathbb{Q}(\sqrt{5})$ norm is a nonzero integer $\implies |\Delta s^2| \cdot |\Delta s'^2| \ge 1$ (`nonull`, `GoldenRing.lean`).
- **Exact discrete Lorentz symmetry:** boost $\cosh\eta_0 = \tau$ ($v/c = 1/\sqrt{\tau} \approx 0.786$) maps the crystal bijectively onto itself (`17,497/17,497`, `whytau`, `bd6_31`, `LorentzBoost.lean`). $\Gamma = O(Q, \mathbb{Z}[\tau])$ is Zariski-dense in $SO(3,1)$, preventing vacuum dispersion to all orders.
- **Strict aperiodicity:** no nonzero translation preserves the bounded shadow ball (`aperiodic_no_window_period`, `SymmetryProtection.lean`), removing the compact Brillouin torus $\mathbb{T}^4$ and fermion doubling.
- **Euclidean shadow & spherical window:** $N(\tau)=-1 \implies \tau'<0$ (positive-definite shadow); boosts act as irrational rotations in shadow, forcing $|x'| \le r$.
- **Dimension, time layers & scale iterator:** causal diamond fraction gives $\hat d = 4.026$ (`propagator31`); longest chains visit every discrete time layer (`layers11`, $k_2 = 2/\sqrt{\pi}$); scaling by $\tau$ yields exact self-similarity $\tau \cdot W_r = W_{r/\tau}$ (`lupa11`).
- **Planck unit & mass grain:** turn-counting gravity fixes $G = \bar{a}_4^2/(2\pi^2) \implies \bar{a}_4/\ell_P = \pi\sqrt{2} = 4.44288$ and **$M_G = M_P k_2 / (\pi\sqrt{2}\,N_{\text{eff}}^{1/4}) = 6.5135\times 10^{17}\text{ GeV}$**.

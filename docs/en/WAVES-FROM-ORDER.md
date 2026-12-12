# Waves Across All Scales from a Single Causal Order

> *Companion to `docs/ВОЛНЫ-ИЗ-ПОРЯДКА.md` · Core: `goldlab/world/core.py` (`|shadow| ≤ r`, `i ≺ j`).*

A single unifying observation runs through all 209 tests of `goldlab`: **six distinct wave equations of physics emerge as scale projections of the same causal order `i ≺ j` on the self-similar ladder $\tau^k$**, without putting PDEs or background fields into the core.

| Scale | Physical Wave Regime | How It Emerges from `i ≺ j` | Verified Metric | Experiment |
|---|---|---|---|---|
| **1. Planck ($\bar{a}_4$)** | 10D diamond-DAG wave packets | Polar transfer $V = A B^\dagger$ on causal links of $\mathbb{Z}[\tau]^{10}$ | 128 rails, `DFT` err `1.6e-14`, leak $\le 8.9\times 10^{-16}$ | `quantum10d` |
| **2. Microscopic (1+1 & 3+1)** | Free Klein–Gordon / Dirac waves | Retarded sum over causal chains `ExchangeWorld` | $\omega/\omega_0 = 0.9947$, anisotropy `0.001` | `disp11`, `propagator31` |
| **3. Quantum Optics** | Double slit, eraser, HOM, Bell | Coherent sum of causal amplitudes + closed system | Kirchhoff `0.982`, vis `0.975`, HOM `2.96e-30`, $S = 2\sqrt{2}$ | `twoslit_crystal31`, `hom_crystal31`, `bell31` |
| **4. Atomic ($a_0 = \tau^{114.22}\bar{a}_4$)** | Standing electron orbitals | Resolvent $K^{-2}$ of causal future operator on `mir31` | Hydrogen $E_{1s} = -13.587\text{ eV}$ (`−0.081%`), `H..Ca` `20/20` | `a4_rg_bridge31`, `periodic31` |
| **5. Macroscopic / GR** | EM & Gravitational waves | Event-rate counting + discrete Lorentz group $\Gamma$ | $v_{\text{GW}} = c$ exact, GR quadrupole `1.00 ± 0.02` | `tt31`, `emit31`, `gwpair31`, `gwzonefast_31` |
| **6. Cosmological ($H_{\text{inf}}$)** | Bogoliubov modes & CMB spectrum | Expanding window radius $r(\eta)$, 10D radion $\alpha = 4/9$ | $n_s = 0.9618$, $r = 0.00189$, $A_s = 2.40\times 10^{-9}$, $\Omega_D h^2 = 0.132$ | `bigbang31`, `cosmo_dark31` |

## Why There Is No Lattice Dispersion
On a cubic lattice $\mathbb{Z}^4$, waves travel at different speeds along axes vs diagonals. On $\mathbb{Z}[\tau]^{10}$:
- The discrete boost group $\Gamma = O(Q, \mathbb{Z}[\tau])$ is Zariski-dense in $SO(3,1)$ (`LorentzBoost.lean`), eliminating vacuum dispersion to all orders.
- Strict aperiodicity (`aperiodic_no_window_period`, `SymmetryProtection.lean`) removes the compact Brillouin torus $\mathbb{T}^4$ and fermion doubling.
- Exact self-similarity $\tau \cdot W_r = W_{r/\tau}$ links all six scales without hand-stitched grid seams.

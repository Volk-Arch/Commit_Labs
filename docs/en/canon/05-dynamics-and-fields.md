# 05. Sliceless Dynamics (`ExchangeWorld`), Fields, and Interactions

> **Canon v2 (EN)** · Code: `goldlab/world/engine/`, `goldlab/world/particle.py`, `goldlab/instruments/resolvent.py`, `goldlab/lab/play.py` · Tests: `disp11`, `propagator31`, `helium31`, `pairs31`, `weakengine31`, `w4_31`.

## 1. Unified Sliceless Engine
No independent background fields and no Dirac sea exist in the core. Dynamics proceeds by marching over causal order (`world/engine/: ExchangeWorld`):
- **Free propagation:** retarded amplitude sum reproduces exact relativistic dispersion $\omega^2 - k^2 = m^2$ (`disp11`, `propagator31`: $\omega/\omega_0 = 0.9947$, anisotropy `0.001`).
- **Fields as event counts:** EM potential $U$, Yukawa field, gravitational rate $\Phi$, and color string emerge from past-cone event counting and the exact order resolvent $K^{-2}$.
- **Spin & color:** Pauli spin-orbit/spin-spin coupling $\boldsymbol{\sigma}\cdot\nabla U$ acts on top of `ExchangeWorld`; color factors bind singlets (`R+G+B`, `q q̄`) and repel non-singlets (`R+R+R`).

## 2. All Four Fundamental Forces in One Scheme
| Force | Mechanism in Crystal | Verified Benchmarks |
|---|---|---|
| **Electromagnetism ($U(1)$)** | Past-cone charge count / $K^{-2}$ resolvent | Coulomb $1/r$, retardation, Lamb shift, $e^-e^+\to\gamma\gamma$, capture $e^-+p^+\to H+\gamma$ |
| **Strong ($SU(3)_C$)** | 3 thin color bits + linear string $\sigma r$ | Mesons $q\bar q$, baryons $uud/udd$, $E^2$ tube, confinement, $\Lambda_{\text{QCD}} = 0.395\text{ GeV}$ |
| **Weak ($SU(2)_L, V-A$)** | 2 weak bits + chiral $W/Z$ vertex | Beta decay $n\to p e^-\bar\nu$, chiral `pair_weak_chiral`, LEP $Z(91.2)$ |
| **Gravity (GR)** | Event rate $f = 1 + 2\Phi$ + volume law | Inserted-mass `gatom31`, $K^{-2}$ clocks $\kappa_\Phi = 1.032\pm 0.037$ & Shapiro `1.051` (`clock_gr31`), slice $\gamma^* = 1.34\pm 0.30$ (`slicerule31`), GWs ($v=c$), BH + Hawking + 6D bounce (`bh_interior31`, `bh_crystal31`) |

## 3. Pair Production Without a Dirac Sea & Fast World Enumeration
Pairs arise from exchange vertices (flipping negative-frequency propagator legs) without an infinite filled sea (`pairs11_order`, `pairs31`, `pairscount31` PV-3 threshold `1370×`). Local `O(N)` window enumeration renders $N \sim 10^6$ crystal events in fractions of a second, while exact GPU/CPU quantum solvers (`pair_sparse`, `three_body_tucker`, `packet_march_fast`, `resolvent`) run on demand.

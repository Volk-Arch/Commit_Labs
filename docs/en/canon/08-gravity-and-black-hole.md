# 08. Gravity, GR, Black Hole Interior, and Gravitational Waves

> **Canon v2 (EN)** · Code: `goldlab/world/law.py`, `goldlab/world/frw.py`, `goldlab/lab/blackhole.py`, `goldlab/scripts/clock_gr31.py`, `goldlab/scripts/gwzonefast_31.py`, `goldlab/scripts/bh_interior31.py`, `goldlab/scripts/bh_crystal31.py` · Live tests: `clock_gr31`, `slicerule31`, `slicerank31`, `countvol31`, `window31`, `gatom31`, `gwpair31`, `gwworld31`, `gwzonefast_31`, `bh_interior31`, `bh_crystal31`.

## 1. Gravity as Event Rate and Slice Curvature
- **Newton's constant from turn counting:** $G = \bar{a}_4^2/(2\pi^2)$ ($\bar{a}_4 = \pi\sqrt{2}\ell_P$).
- **Einstein–Hilbert term in window counting (`window31`, `window11`):** Weyl tube volume around a curved slice yields the exact term **$1 + r_w^2 R/12$** in 3+1 (`1 + r²R/8` in 1+1).

## 2. Live GR Tests Reproducible in `registry.py`
- **Vacuum slice law (`slicerule31`, `slicerank31`, `countvol31`):** small causal diamonds outside matter are flat $\implies \gamma^* = 1.34 \pm 0.30$ (`7.8σ` against Nordström $\gamma = -1$); embedding rank is `3`; event count outside mass enforces $f\cdot h = 1$.
- **Inserted-mass gravity (`gatom31`):** `ExchangeWorld.level(rate = 1 + κM·UL)` confirms gravitational/electric binding equivalence (`1.015 / 1.029`) from the inserted worldline alone.
- **Sliceless clocks from $K^{-2}$ & Shapiro calibration (`clock_gr31`):**
  - *Clocks $\kappa_\Phi$:* $\Phi_{\text{order}}(r)$ read via $K^{-2}$ on `mir31` (input mass weight $GM=0.35$) gives **$\kappa_\Phi = 1.032 \pm 0.037$** (GR `1.000`).
  - *Shapiro calibration on $\mathbb{Z}[\tau]^4$:* parametric cone `c_eff = √((1+2Φ)/(1−2γΦ))` ($GM=0.45$) yields Einstein **`1.051 ± 0.032`**, Newton `0.548 ± 0.019`, Nordström `0.000`.
- **Gravitational waves (`gwpair31`, `gwworld31`, `gwzonefast_31`):** exact speed $v_{\text{GW}} = c$ (from discrete Lorentz group $\Gamma$, matching GW170817) and GR quadrupole `wave/static = 1.00 ± 0.02`.

## 3. Black Hole Interior Without Singularity (`bh_interior31`, `bh_crystal31`)
Singularity ($r \to 0, K \to \infty$) is structurally forbidden by both $\bar{a}_4 = \pi\sqrt{2}\ell_P$ (`GoldenRing.lean`) and the discrete 6D thin-window wall ($V_E(1.60)/V_0 = 3681.38$ as $r_w < \tau$):
- **`bh_interior31` (1D semiclassical geodesic + live 6D wall):** smooth crossing of $r_+$, halt and bounce at $r_{\min} > 0$ with finite Kretschmann curvature ($M=1.5 \implies r_{\min} = 0.630$, $K_{\max} = 24.75 < \infty$ vs GR `1608` at $r_{\min}$ and `∞` at center). Accretion disk in 3D Studio is sampled directly from real $\mathbb{Z}[\tau]^4$ slice nodes (`ISCO = 6M..13.5M`).
- **`bh_crystal31` (native 3+1 $\mathbb{Z}[\tau]^4$ graph, 4,251 events / 77,099 links):**
  - strictly **`0` outward causal links** from inside $r_+$ (`3,526` inward);
  - direct **Bekenstein–Hawking area law** $N_{\text{cross}} \propto r_+^{2.113 \pm 0.076}$ (`>11σ` against volume law);
  - live 3+1 quantum packet halts at $\langle r\rangle_{\min} = 1.408 > 0$ with finite $\max|\psi|^2 = 0.3424 < \infty$.
  - *(Honest boundary: fixed background cone tilt $v(r)$, without full quantum-gravity superposition over graph geometries $\sum_G e^{iS[G]}|G\rangle$.)*

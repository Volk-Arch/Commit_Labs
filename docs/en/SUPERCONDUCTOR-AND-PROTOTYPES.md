# $\mathbb{Z}[\tau]^2$ Superconductor, Exotic Quasicrystal Materials, and Causal Prototypes

> *English companion to `docs/СВЕРХПРОВОДНИК-И-ПРОТОТИПЫ.md` · Reproduction: `python reproduce.py --project all` & `python prototypes/quasicrystal_materials.py` · Studio tab: **🧩 Prototypes**.*

## 1. Self-Consistent Complex BdG + Josephson Supercurrent on $\mathbb{Z}[\tau]^2$
Using gauge-invariant phase twists on equal-bandwidth ($W = 8.0$) lattices ($N = 144$), we measure true superfluid stiffness $D_s(T)$, Berezinskii–Kosterlitz–Thouless temperature $T_{\text{BKT}}$ ($D_s(T) = 2T/\pi$), global median gap $T_{\text{glob}}$, and local pairing onset $T_{\text{onset}}$:
- **2D Monolayer (`U = 1.5`):** $\mathbb{Z}[\tau]^2$ boosts local pairing onset **`×2.08`** (`0.2173` vs `0.1044` on $\mathbb{Z}^2$; at weak coupling `U = 1.0`, **`×3.22`**) and opens a wide pseudogap (`2.97×–4.54×`), while lower stiffness caps monolayer $T_{\text{BKT}}$ at `0.88×` of $\mathbb{Z}^2$. Under non-magnetic disorder ($W_{\text{dis}} = 1.5$), $\mathbb{Z}[\tau]^2$ retains **`77%`** of $D_s$ vs **`65%`** on $\mathbb{Z}^2$.
- **Breakthrough — Phason-Shifted AB Bilayer (`t_z = 0.85`):** stacking a second $\mathbb{Z}[\tau]^2$ layer with an internal window phason shift shunts weak links without coherent band splitting:
  - at $U = 1.5$: **$T_{\text{BKT}} = 0.0721$** — **`+15.2%`** above $\mathbb{Z}^2$ bilayer (`0.0626`) and **`+53.7%`** above aligned AA (`0.0469`), forming a broad plateau across $t_z \in [0.65, 0.95]$;
  - at weak BCS coupling $U = 1.0$: **$T_{\text{BKT}} = 0.0320$** — **`×3.28` (`+228%`)** above $\mathbb{Z}^2$ (`0.0098`) and **`×3.64`** above AA (`0.0088`).
  - *(Honest bound: dimensionless electronic Hubbard model without phonons — not a claim of 300 K room-temperature superconductivity.)*

## 2. Two Additional Materials from $\mathbb{Q}(\tau)$
- **2D Photonic Band Gap (Si $\varepsilon = 11.5$):** $\mathbb{Z}^2$ gives the widest gap (`36.0%`) with strong 4-fold anisotropy; rectangular $\mathbb{Z}[\tau]^2$ gives `8.51%` (6 peaks), whereas the **10-fold Penrose section of the same parent $\mathbb{Q}(\tau)$ crystal** gives **`13.34%`** with 10-fold isotropy (`CV = 2.02`, vs `4.42%` Poisson). Different physical phenomena resonate with different 2D shadows of $\mathbb{Z}[\tau]^{10}$ without contradiction.
- **Class-D Topological Superconductor ($p + ip$) & Majorana Modes without a Brillouin Zone ($N = 300$):** local Bianco–Resta Chern marker $C = +0.919$, chiral edge weight `75.7%`, isolated vortex zero mode $E_0 = 0.0032$ ($E_1/E_0 \approx 19.7\times$, `76.9%` in vortex core), surviving disorder up to $W \approx 1.5\Delta$ (core collapses at $W = 2.0\Delta$).

## 3. Two Applied Causal-DAG Prototypes (`prototypes/arbiter.py`, `prototypes/cache.py`)
- **Causal Concurrency Arbiter (`6/6` controls K1–K6 PASS):** version = `SHA-256(sorted(frontier))`, strict check order `DUPLICATE → REJECTED → CAS/CONFLICT`, built-in causal audit naming the exact concurrent winner event.
- **Causal Invalidation Cache (`6/6` controls K1–K6 PASS):** compact `derived_from` antichain + reverse `dependents` index + `gc()` preserving DAG history; eliminates both stale windows and unnecessary recomputations compared to fixed `TTL = 5 s`.

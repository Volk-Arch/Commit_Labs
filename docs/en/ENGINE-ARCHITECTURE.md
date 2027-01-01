# Compute Engine Architecture and Performance

This guide documents the computational design of `goldlab`: separating $O(N)$ world evolution from on-demand readout, matrix-free solvers, CPU/GPU backend dispatch, and the live query layer. The full auto-generated AST map of all active modules lives in [`../engine/code-map.md`](../engine/code-map.md).

---

## 1. Separation of Evolution and Readout

The 10D golden quasicrystal (`goldlab/world/core.py`) is defined locally by $|x' - s|^2 \le r^2$ and $i \prec j \iff j - i \in V^+$. Consequently:
- **Enumeration and evolution scale linearly as $O(N)$:** generating $2.6 \times 10^6$ events takes $0.25\text{ s}$ (`world_show31`), and 3D slice visualization requires no interaction matrices.
- **Correlation and spectral readouts are performed separately on demand:** $O(N^3)$ or multi-particle complexity belongs to measuring correlations, not to evolving the causal set.

| Mode | Evolution / Construction | On-Demand Readout |
|---|---|---|
| Classical live world (`play.Sim`) | `step()` without instruments | `snapshot` / `bodies_out()` at chosen frames |
| Quantum causal march (`ExchangeWorld`) | Matrix-free amplitude propagation along `i ≺ j` | Frequency extraction `chan` + `read` |
| Stationary resolvent (`instruments/resolvent.py`) | Eigenmodes of the common-future operator $Q$ on a 3+1 antichain | Binding energies via $G = K^{-2}$ without time marching |

---

## 2. Matrix-Free and Sparse Acceleration

To prevent memory blow-up at large $N$ or high spectral bandwidth $K$ (`goldlab/world/engine/fast.py`, `instruments/resolvent.py`):
- **`pair_sparse`:** exact sparse 2-body march over causal edges ($E \ll N^2$, CUDA SDDMM), cutting memory by 30–50× (relative error $\sim 3 \times 10^{-7}$).
- **`three_body_tucker`:** Tucker-compressed 3-body exchange march (`1.18 MB` instead of `213.6 GB` at $N = 2989$, relative error $\sim 1.2 \times 10^{-5}$).
- **`packet_march_fast`:** $O(N \log N)$ single-particle march combining exact local links with a 3D FFT tail accumulator.
- **Matrix-free Lanczos (`mf_pot`):** applies kinetic terms diagonally in mode space and 2-body potentials in coordinate space without storing $K^4$ tensors (`~128 MB` for full bandwidth $K = 370$).

---

## 3. CPU / GPU Backend Dispatch (`GOLDLAB_BACKEND`)

Controlled by `GOLDLAB_BACKEND=auto|gpu|cpu` (`DTYPE=32|64`):
- **`auto` (default):** runs memory-bound quantum marches and fermion determinants on GPU (`CuPy`, `complex64`, 14–28× faster on RTX 5060 Ti with $\le 10^{-9}$ energy agreement vs CPU `complex128`), and keeps stochastic QCD heatbath / string tension on CPU (`NumPy`/`Numba`, where small 3×3 updates avoid GPU launch overhead). Automatically falls back to CPU if `CuPy` is absent.
- **Query & trigger layer (`goldlab/lab/query.py`):** filters local particle attributes per frame (`bodies_out`, `events`, `run_until`) while caching global spectral readouts (`quantum_catalog`) for interactive 3D Studio queries (`POST /api/query`).

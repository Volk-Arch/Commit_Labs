# Classical GPU/CPU Simulator of 10D Golden Crystal Quantum Circuits (`goldlab/quantum/`)

> *Status: exploratory applied software prototype (classical CPU/GPU circuit simulator, NOT physical quantum hardware and separate from the core physics suite Papers I–IV). English companion to `docs/applied/quantum-computer.md` · Verifier: `python goldlab/goldlab/scripts/quantum_computer31.py` (**20/20 OK**) · Studio tab: **⚛ Quantum PC** (`/#qc`).*

## 1. 10D Causal Diamond Cell (`Z[τ]¹⁰`, $\rho^* = \tau^{-3}$)
- On the $(t, x)$ plane of the canonical 10D crystal $\mathbb{Z}[\tau]^{10}$, two spacelike rails ($x_L = -1$, $x_R = +\tau$) coupled through a central line ($x_C = 0$) form an exact causal diamond: transitive reduction removes direct jumps, leaving strictly 4 edges — a pure polar `2→2` transfer operator $V = A B^\dagger$ with **zero shadow leakage** ($\le 1.3\times 10^{-15}$).
- Three cascaded diamonds (11 events, 12 links) cover **100% of $U(2)$ in closed analytic form** (`worst_err = 1.41e-14`) without optimization and cascade forward in time in a single DAG without event reuse.

## 2. Verified Quantum Gates & Algorithms (20/20 OK)
- **Two honest 2Q entanglers:** 100% linear-optical 10D Knill `CSign` ($p_{\text{succ}} = 2/27$, `err = 1.29e-14`, 10D HOM dip $P(1,1) = 2.96\times 10^{-30}$) and deterministic 10D exchange `CZ` / `CNOT` ($J = 0.146\text{ Ha}$ from `mir31`, `err = 5.56e-15`).
- **100% Native Zero-Statevector Waveguide (`CrystalWaveMesh`, Clements topology):**
  - `M = 4` (66 events) → `DFT` err `5.9e-16`, Grover `P = 1.0000`;
  - `M = 8` (290 events) → `DFT` err `1.0e-15`, wave Shor `15 = 3 × 5`;
  - `M = 128` (81,686 real 10D events, 105,942 links) → `DFT` err `1.6e-14`, leakage `8.9e-16`, wave Grover `P = 0.9878`, wave Shor `143 = 11 × 13`.
- **Full algorithms:** honest 2-register unitary Shor with zero period peeking ($N \le 63$: `15, 21, 35`), GPU in-place CUDA `QFT†` scaling up to $t=30$ counting qubits ($N = 999{,}634{,}589 = 31{,}607 \times 31{,}627$ in `6.88 s` on RTX 5060 Ti), `VQE H₂` (`max_err = 9.21e-15 Ha`), `QAOA Max-Cut` (`0.948`), `Teleportation + 10D DAG arbiter` (`F = 1.000`), `BB84 QKD`, `1D Ising Trotter`, `QPE`, `QEC [[5,1,3]]`, and bit-packed `uint64` Clifford (`50,000` qubits / `10,000` QEC blocks in `1.29 s`).

## 3. Honesty Tiers & Classical Simulation Limits
Every task in Studio (`/#qc`) displays an explicit honesty badge separating:
1. **💎 100% 10D crystal (0 statevector):** `CrystalWaveMesh`;
2. **🔷 10D DAG gates + statevector:** `VQE`, `QAOA`, `Teleport`, `Ising`, `BB84`, `QPE`, unitary Shor ($N \le 63$);
3. **🟡 Hybrid (10D calibration + GPU/CPU):** large Shor ($N > 63$, `y=1` branch), large Grover ($n > 3$);
4. **⚪ Classical simulator (no 10D DAG):** `Clifford uint64`, `QEC` Pauli sweep.

On a physical 10D crystal, resources scale linearly $O(N)$ (`3` rails/qubit); on classical silicon, arbitrary entangled simulation obeys the fundamental $2^n$ wall (`#P`-hardness of `perm(U)` / `BQP` vs `P`).

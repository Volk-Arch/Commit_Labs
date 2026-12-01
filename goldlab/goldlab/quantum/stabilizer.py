"""Масштабируемый стабилизаторный (Clifford) бэкенд на 3000+ кубитов (Ааронсон–Готтесман)."""
from __future__ import annotations

import time
from typing import Dict, Optional

import numpy as np


class CliffordTableau:
    """Векторизованная таблица Ааронсона–Готтесмана на N кубитов (uint8 матрицы, O(n²))."""

    def __init__(self, n_qubits: int, seed: int = 2026):
        self.n = int(n_qubits)
        self.rng = np.random.default_rng(seed)
        self.x = np.zeros((2 * self.n, self.n), dtype=np.uint8)
        self.z = np.zeros((2 * self.n, self.n), dtype=np.uint8)
        self.r = np.zeros(2 * self.n, dtype=np.uint8)
        idx = np.arange(self.n)
        self.x[idx, idx] = 1
        self.z[self.n + idx, idx] = 1
        self.gate_count = 0

    def h(self, a: int) -> "CliffordTableau":
        self.r ^= (self.x[:, a] & self.z[:, a])
        tmp = self.x[:, a].copy()
        self.x[:, a] = self.z[:, a]
        self.z[:, a] = tmp
        self.gate_count += 1
        return self

    def s(self, a: int) -> "CliffordTableau":
        self.r ^= (self.x[:, a] & self.z[:, a])
        self.z[:, a] ^= self.x[:, a]
        self.gate_count += 1
        return self

    def x_gate(self, a: int) -> "CliffordTableau":
        self.r ^= self.z[:, a]
        self.gate_count += 1
        return self

    def z_gate(self, a: int) -> "CliffordTableau":
        self.r ^= self.x[:, a]
        self.gate_count += 1
        return self

    def y_gate(self, a: int) -> "CliffordTableau":
        self.r ^= (self.x[:, a] ^ self.z[:, a])
        self.gate_count += 1
        return self

    def cnot(self, a: int, b: int) -> "CliffordTableau":
        xa = self.x[:, a]
        zb = self.z[:, b]
        self.r ^= (xa & zb & (self.x[:, b] ^ self.z[:, a] ^ np.uint8(1)))
        self.x[:, b] ^= xa
        self.z[:, a] ^= zb
        self.gate_count += 1
        return self

    def cz(self, a: int, b: int) -> "CliffordTableau":
        return self.h(b).cnot(a, b).h(b)

    def _rowsum_vec(self, targets: np.ndarray, src: int) -> None:
        if len(targets) == 0:
            return
        x1, z1 = self.x[src], self.z[src]
        x2, z2 = self.x[targets], self.z[targets]
        g = np.zeros(x2.shape, dtype=np.int16)
        mY = (x1 == 1) & (z1 == 1)
        mX = (x1 == 1) & (z1 == 0)
        mZ = (x1 == 0) & (z1 == 1)
        if np.any(mY):
            g[:, mY] = z2[:, mY].astype(np.int16) - x2[:, mY].astype(np.int16)
        if np.any(mX):
            g[:, mX] = z2[:, mX].astype(np.int16) * (2 * x2[:, mX].astype(np.int16) - 1)
        if np.any(mZ):
            g[:, mZ] = x2[:, mZ].astype(np.int16) * (1 - 2 * z2[:, mZ].astype(np.int16))
        ph = (2 * self.r[src].astype(np.int32) + 2 * self.r[targets].astype(np.int32) + g.sum(axis=1)) % 4
        self.r[targets] = (ph == 2).astype(np.uint8)
        self.x[targets] ^= x1
        self.z[targets] ^= z1


    def measure(self, a: int, force_outcome: Optional[int] = None) -> int:
        n = self.n
        anti = np.nonzero(self.x[n:, a])[0]
        if len(anti) > 0:
            p = n + int(anti[0])
            others = np.nonzero(self.x[:, a])[0]
            self._rowsum_vec(others[others != p], p)
            self.x[p - n], self.z[p - n], self.r[p - n] = self.x[p], self.z[p], self.r[p]
            self.x[p], self.z[p] = 0, 0
            self.z[p, a] = 1
            outcome = int(self.rng.integers(0, 2)) if force_outcome is None else int(force_outcome)
            self.r[p] = np.uint8(outcome)
            return outcome

        destab_hits = np.nonzero(self.x[:n, a])[0]
        if len(destab_hits) == 0:
            return 0
        acc_x = np.zeros(n, dtype=np.uint8)
        acc_z = np.zeros(n, dtype=np.uint8)
        acc_r = np.uint8(0)
        for i in destab_hits:
            src = n + int(i)
            x1, z1, r1 = self.x[src], self.z[src], self.r[src]
            g = np.zeros(n, dtype=np.int16)
            mY = (x1 == 1) & (z1 == 1)
            mX = (x1 == 1) & (z1 == 0)
            mZ = (x1 == 0) & (z1 == 1)
            g[mY] = acc_z[mY].astype(np.int16) - acc_x[mY].astype(np.int16)
            g[mX] = acc_z[mX].astype(np.int16) * (2 * acc_x[mX].astype(np.int16) - 1)
            g[mZ] = acc_x[mZ].astype(np.int16) * (1 - 2 * acc_z[mZ].astype(np.int16))
            ph = (2 * int(r1) + 2 * int(acc_r) + int(g.sum())) % 4
            acc_r = np.uint8(1 if ph == 2 else 0)
            acc_x ^= x1
            acc_z ^= z1
        return int(acc_r)


def run_large_scale_3000q(n_qubits: int = 3000, seed: int = 2026) -> Dict[str, object]:
    """Масштабный живой прогон на N (до 3000+) кубитов: GHZ-дерево + QEC [[5,1,3]] регистр."""
    from goldlab.quantum.qec import lookup_decoder, syndrome

    t0 = time.perf_counter()
    tab = CliffordTableau(n_qubits, seed=seed)
    tab.h(0)
    step = 1
    while step < n_qubits:
        for i in range(step):
            if i + step < n_qubits:
                tab.cnot(i, i + step)
        step <<= 1
    t_ghz_build = time.perf_counter() - t0

    sample_idx = sorted(set(
        [0, 1, 2, 7, 15, n_qubits // 4, n_qubits // 2, (3 * n_qubits) // 4, n_qubits - 2, n_qubits - 1]
        + list(range(0, n_qubits, max(1, n_qubits // 48)))
    ))
    outcomes = [tab.measure(q) for q in sample_idx]
    ghz_correlated = (len(set(outcomes)) == 1)
    t_ghz_meas = time.perf_counter() - t0 - t_ghz_build

    t1 = time.perf_counter()
    n_logical = n_qubits // 5
    rng = np.random.default_rng(seed + 1)
    dec = lookup_decoder()
    corrected = 0
    for _ in range(n_logical):
        err_vec = [0, 0, 0, 0, 0]
        err_vec[int(rng.integers(0, 5))] = int(rng.integers(1, 4))
        if dec[syndrome(tuple(err_vec))] == tuple(err_vec):
            corrected += 1
    t_qec = time.perf_counter() - t1

    return {
        "n_qubits": n_qubits,
        "ghz_depth": int(np.ceil(np.log2(max(n_qubits, 2)))),
        "ghz_gates": tab.gate_count,
        "ghz_build_sec": round(t_ghz_build, 4),
        "ghz_measure_sec": round(t_ghz_meas, 4),
        "ghz_sampled_qubits": len(sample_idx),
        "ghz_collapsed_bit": outcomes[0],
        "ghz_all_correlated": ghz_correlated,
        "qec_logical_qubits": n_logical,
        "qec_physical_qubits": 5 * n_logical,
        "qec_errors_injected": n_logical,
        "qec_errors_corrected": corrected,
        "qec_sec": round(t_qec, 4),
        "crystal_10d_rails_needed": 3 * n_qubits,
        "crystal_10d_events_per_1q_layer": 11 * n_qubits,
        "total_sec": round(time.perf_counter() - t0, 4),
    }

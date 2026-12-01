"""Масштабируемый стабилизаторный (Clifford) бэкенд на 50 000+ кубитов (bit-packed uint64)."""
from __future__ import annotations

import time
from typing import Dict, Optional

import numpy as np

_ALL_ONES = np.uint64(0xFFFFFFFFFFFFFFFF)


def _row_mul_phase(x1: np.ndarray, z1: np.ndarray, r1: int, x2: np.ndarray, z2: np.ndarray, r2: int) -> int:
    """Точная фаза произведения двух Pauli-строк: r_new ∈ {0, 1}."""
    x1i, z1i = x1.astype(np.int16), z1.astype(np.int16)
    x2i, z2i = x2.astype(np.int16), z2.astype(np.int16)
    # g(x1, z1, x2, z2): Y->(z2-x2), X->z2*(2*x2-1), Z->x2*(1-2*z2)
    g = (
        (x1i & z1i) * (z2i - x2i)
        + (x1i & (1 - z1i)) * (z2i * (2 * x2i - 1))
        + ((1 - x1i) & z1i) * (x2i * (1 - 2 * z2i))
    )
    return 1 if ((2 * r1 + 2 * r2 + int(g.sum())) % 4 == 2) else 0


class CliffordTableau:
    """Bit-packed uint64 таблица Ааронсона–Готтесмана на N кубитов (до 50 000+ кубитов)."""

    def __init__(self, n_qubits: int, seed: int = 2026):
        self.n = int(n_qubits)
        self.rng = np.random.default_rng(seed)
        self.w = (2 * self.n + 63) // 64
        self.x = np.zeros((self.n, self.w), dtype=np.uint64)
        self.z = np.zeros((self.n, self.w), dtype=np.uint64)
        self.r = np.zeros(self.w, dtype=np.uint64)
        idx = np.arange(self.n, dtype=np.int64)
        self.x[idx, idx >> 6] |= (np.uint64(1) << (idx & 63).astype(np.uint64))
        sidx = idx + self.n
        self.z[idx, sidx >> 6] |= (np.uint64(1) << (sidx & 63).astype(np.uint64))
        self.gate_count = 0

    def h(self, a: int) -> "CliffordTableau":
        self.r ^= (self.x[a] & self.z[a])
        tmp = self.x[a].copy()
        self.x[a] = self.z[a]
        self.z[a] = tmp
        self.gate_count += 1
        return self

    def s(self, a: int) -> "CliffordTableau":
        self.r ^= (self.x[a] & self.z[a])
        self.z[a] ^= self.x[a]
        self.gate_count += 1
        return self

    def x_gate(self, a: int) -> "CliffordTableau":
        self.r ^= self.z[a]
        self.gate_count += 1
        return self

    def z_gate(self, a: int) -> "CliffordTableau":
        self.r ^= self.x[a]
        self.gate_count += 1
        return self

    def y_gate(self, a: int) -> "CliffordTableau":
        self.r ^= (self.x[a] ^ self.z[a])
        self.gate_count += 1
        return self

    def cnot(self, a: int, b: int) -> "CliffordTableau":
        xa = self.x[a]
        zb = self.z[b]
        self.r ^= (xa & zb & (self.x[b] ^ self.z[a] ^ _ALL_ONES))
        self.x[b] ^= xa
        self.z[a] ^= zb
        self.gate_count += 1
        return self

    def cz(self, a: int, b: int) -> "CliffordTableau":
        return self.h(b).cnot(a, b).h(b)

    def _get_row(self, row: int):
        w, bit = row >> 6, np.uint64(1 << (row & 63))
        rx = ((self.x[:, w] & bit) != 0).astype(np.uint8)
        rz = ((self.z[:, w] & bit) != 0).astype(np.uint8)
        rr = int((self.r[w] & bit) != 0)
        return rx, rz, rr

    def _set_row(self, row: int, rx: np.ndarray, rz: np.ndarray, rr: int) -> None:
        w, bit = row >> 6, np.uint64(1 << (row & 63))
        inv = ~bit
        self.x[:, w] = (self.x[:, w] & inv) | (rx.astype(np.uint64) * bit)
        self.z[:, w] = (self.z[:, w] & inv) | (rz.astype(np.uint64) * bit)
        if rr:
            self.r[w] |= bit
        else:
            self.r[w] &= inv

    def _col_hits(self, col_arr: np.ndarray, start_row: int, end_row: int):
        hits = []
        w0, w1 = start_row >> 6, (end_row - 1) >> 6
        for w in range(w0, w1 + 1):
            val = int(col_arr[w])
            if val == 0:
                continue
            base = w << 6
            while val:
                lsb = val & -val
                row = base + lsb.bit_length() - 1
                if start_row <= row < end_row:
                    hits.append(row)
                val ^= lsb
        return hits

    def measure(self, a: int, force_outcome: Optional[int] = None) -> int:
        n = self.n
        anti = self._col_hits(self.x[a], n, 2 * n)
        if anti:
            p = anti[0]
            px, pz, pr = self._get_row(p)
            others = [row for row in self._col_hits(self.x[a], 0, 2 * n) if row != p]
            for row in others:
                tx, tz, tr = self._get_row(row)
                nr = _row_mul_phase(px, pz, pr, tx, tz, tr)
                self._set_row(row, tx ^ px, tz ^ pz, nr)
            self._set_row(p - n, px, pz, pr)
            zx = np.zeros(n, dtype=np.uint8)
            zz = np.zeros(n, dtype=np.uint8)
            zz[a] = 1
            outcome = int(self.rng.integers(0, 2)) if force_outcome is None else int(force_outcome)
            self._set_row(p, zx, zz, outcome)
            return outcome

        destab_hits = self._col_hits(self.x[a], 0, n)
        if not destab_hits:
            return 0
        acc_x = np.zeros(n, dtype=np.uint8)
        acc_z = np.zeros(n, dtype=np.uint8)
        acc_r = 0
        for i in destab_hits:
            x1, z1, r1 = self._get_row(n + i)
            acc_r = _row_mul_phase(x1, z1, r1, acc_x, acc_z, acc_r)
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
    ram_mb = round((tab.x.nbytes + tab.z.nbytes + tab.r.nbytes) / (1024 ** 2), 2)

    return {
        "n_qubits": n_qubits,
        "ghz_depth": int(np.ceil(np.log2(max(n_qubits, 2)))),
        "ghz_gates": tab.gate_count,
        "ghz_build_sec": round(t_ghz_build, 4),
        "ghz_measure_sec": round(t_ghz_meas, 4),
        "ghz_sampled_qubits": len(sample_idx),
        "ghz_collapsed_bit": outcomes[0],
        "ghz_all_correlated": ghz_correlated,
        "tableau_ram_mb": ram_mb,
        "qec_logical_qubits": n_logical,
        "qec_physical_qubits": 5 * n_logical,
        "qec_errors_injected": n_logical,
        "qec_errors_corrected": corrected,
        "qec_sec": round(t_qec, 4),
        "crystal_10d_rails_needed": 3 * n_qubits,
        "crystal_10d_events_per_1q_layer": 11 * n_qubits,
        "total_sec": round(time.perf_counter() - t0, 4),
    }

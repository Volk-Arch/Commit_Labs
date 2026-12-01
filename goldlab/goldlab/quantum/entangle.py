"""Двухкубитные запутывающие операции на 10D золотом кристалле."""
from __future__ import annotations

import itertools
import math
from typing import Dict, List, Tuple

import numpy as np

from goldlab.quantum.crystal_dag import CrystalQubitChain


def knill_u4_matrix() -> np.ndarray:
    """Точная 4×4 ортогональная матрица Knill (2002) CSign (p_succ = 2/27) в радикалах."""
    s2 = math.sqrt(2.0)
    a = math.sqrt(3.0 + math.sqrt(6.0))
    b = math.sqrt(3.0 - math.sqrt(6.0))
    return np.array(
        [
            [-1.0, s2, s2, -2.0],
            [-s2, -1.0, 2.0, s2],
            [a, b, a / s2, b / s2],
            [-b, a, -b / s2, a / s2],
        ],
        dtype=complex,
    ) / 3.0


def reck_decompose(U: np.ndarray) -> Tuple[List[Tuple[int, int, np.ndarray]], np.ndarray]:
    """Точное разложение Река N×N унитарной матрицы на N(N−1)/2 2×2 блоков + диагональные фазы."""
    n = U.shape[0]
    W = np.array(U, dtype=complex, copy=True)
    ops: List[Tuple[int, int, np.ndarray]] = []
    for j in range(n - 1):
        for i in range(n - 1, j, -1):
            a, b = W[i - 1, j], W[i, j]
            r = math.hypot(abs(a), abs(b))
            if r < 1e-15:
                G = np.eye(2, dtype=complex)
            else:
                M = np.array([[a.conj(), b.conj()], [-b, a]], dtype=complex) / r
                W[[i - 1, i], :] = M @ W[[i - 1, i], :]
                G = M.conj().T
            ops.append((i - 1, i, G))
    return ops, np.diag(W).copy()


def permanent(A: np.ndarray) -> complex:
    """Точный перманент малой комплексной матрицы (n ≤ 6)."""
    n = A.shape[0]
    if n == 0:
        return 1.0 + 0j
    total = 0j
    for perm in itertools.permutations(range(n)):
        prod = 1.0 + 0j
        for r, c in enumerate(perm):
            prod *= A[r, c]
        total += prod
    return total


def hong_ou_mandel_10d(cell: CrystalQubitChain) -> Dict[str, float]:
    """2-бозонный эффект Хонга–Оу–Мандела (HOM) на нативном 10D 50:50 делителе."""
    H = np.array([[1.0, 1.0], [1.0, -1.0]], dtype=complex) / math.sqrt(2.0)
    U_H, uerr, leak, _ = cell.execute_unitary([H])
    amp_11 = U_H[0, 0] * U_H[1, 1] + U_H[0, 1] * U_H[1, 0]
    amp_20 = math.sqrt(2.0) * U_H[0, 0] * U_H[0, 1]
    amp_02 = math.sqrt(2.0) * U_H[1, 0] * U_H[1, 1]
    return {
        "P_11_coincidence": float(abs(amp_11) ** 2),
        "P_20_bunched": float(abs(amp_20) ** 2),
        "P_02_bunched": float(abs(amp_02) ** 2),
        "H_error": float(np.max(np.abs(U_H - H))),
        "unitarity_error": uerr,
        "shadow_leak": leak,
    }


def native_10d_knill_csign(
    cell: CrystalQubitChain,
    U4_exact: np.ndarray | None = None,
) -> Dict[str, object]:
    """100% нативный 10D Knill CSign: все 6 блоков 2×2 реально исполняются через 10D DAG."""
    if U4_exact is None:
        U4_exact = knill_u4_matrix()
    ops, diag_phases = reck_decompose(U4_exact)
    U4_native = np.diag(diag_phases)
    max_block_uerr = 0.0
    max_block_leak = 0.0
    for i, j, G in reversed(ops):
        G_c, uerr, leak, _ = cell.execute_unitary([G])
        max_block_uerr = max(max_block_uerr, uerr)
        max_block_leak = max(max_block_leak, leak)
        M = np.eye(4, dtype=complex)
        M[np.ix_([i, j], [i, j])] = G_c
        U4_native = M @ U4_native

    amps = {
        label: permanent(U4_native[np.ix_(modes, modes)])
        for label, modes in (("00", [2, 3]), ("01", [1, 2, 3]), ("10", [0, 2, 3]), ("11", [0, 1, 2, 3]))
    }
    p_succ = float(abs(amps["00"]) ** 2)
    diag_norm = np.array([amps[k] / amps["00"] for k in ("00", "01", "10", "11")], dtype=complex)
    csign_matrix = np.diag(diag_norm)
    csign_exact = np.diag([1.0, 1.0, 1.0, -1.0])

    psi_out = csign_matrix @ (np.ones(4, dtype=complex) / 2.0)
    psi_out /= np.linalg.norm(psi_out)
    concurrence = float(2.0 * abs(psi_out[0] * psi_out[3] - psi_out[1] * psi_out[2]))

    return {
        "U4_error": float(np.max(np.abs(U4_native - U4_exact))),
        "p_succ": p_succ,
        "p_succ_exact": 2.0 / 27.0,
        "p_succ_error": abs(p_succ - 2.0 / 27.0),
        "csign_error": float(np.max(np.abs(csign_matrix - csign_exact))),
        "concurrence_on_plus_plus": concurrence,
        "max_block_unitarity_error": max_block_uerr,
        "max_block_shadow_leak": max_block_leak,
        "reck_2x2_blocks": len(ops),
        "csign_matrix": csign_matrix,
    }


def deterministic_10d_exchange_cz_cnot(
    cell: CrystalQubitChain,
    J_exchange: float = 0.146,
) -> Dict[str, object]:
    """Детерминированный CZ/CNOT: обмен √SWAP (мир31, J=0.146 Ha) + нативные 10D 1Q-гейты."""
    t_gate = (math.pi / 2.0) / J_exchange
    sqrt_swap = np.array(
        [
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 0.5 * (1.0 + 1j), 0.5 * (1.0 - 1j), 0.0],
            [0.0, 0.5 * (1.0 - 1j), 0.5 * (1.0 + 1j), 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ],
        dtype=complex,
    )

    def rz(theta: float) -> np.ndarray:
        return np.diag([np.exp(-0.5j * theta), np.exp(0.5j * theta)])

    I2 = np.eye(2, dtype=complex)
    Z_t = np.diag([1.0, -1.0])
    H_t = np.array([[1.0, 1.0], [1.0, -1.0]], dtype=complex) / math.sqrt(2.0)

    Z_c, u1, l1, _ = cell.execute_unitary([Z_t])
    Rzm_c, u2, l2, _ = cell.execute_unitary([rz(-math.pi / 2.0)])
    Rzp_c, u3, l3, _ = cell.execute_unitary([rz(+math.pi / 2.0)])
    Rzpi_c, u4, l4, _ = cell.execute_unitary([rz(-math.pi)])
    H_c, u5, l5, _ = cell.execute_unitary([H_t])
    I_c, u6, l6, _ = cell.execute_unitary([I2])

    CZ_c = (
        np.kron(Z_c, Z_c)
        @ np.kron(Rzm_c, Rzp_c)
        @ sqrt_swap
        @ np.kron(Rzpi_c, I_c)
        @ sqrt_swap
    )
    CZ_c = CZ_c * np.exp(-1j * np.angle(CZ_c[0, 0]))
    CNOT_c = np.kron(I_c, H_c) @ CZ_c @ np.kron(I_c, H_c)

    CZ_exact = np.diag([1.0, 1.0, 1.0, -1.0])
    CNOT_exact = np.array(
        [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 0, 1], [0, 0, 1, 0]],
        dtype=complex,
    )

    psi_in = np.kron(H_c @ np.array([1.0, 0.0]), np.array([1.0, 0.0]))
    bell = CNOT_c @ psi_in
    bell_exact = np.array([1.0, 0.0, 0.0, 1.0], dtype=complex) / math.sqrt(2.0)
    concurrence = float(2.0 * abs(bell[0] * bell[3] - bell[1] * bell[2]))

    return {
        "J_exchange_Ha": J_exchange,
        "exchange_time_au": t_gate,
        "CZ_error": float(np.max(np.abs(CZ_c - CZ_exact))),
        "CNOT_error": float(np.max(np.abs(CNOT_c - CNOT_exact))),
        "CZ_unitarity_error": float(np.max(np.abs(CZ_c.conj().T @ CZ_c - np.eye(4)))),
        "CNOT_unitarity_error": float(np.max(np.abs(CNOT_c.conj().T @ CNOT_c - np.eye(4)))),
        "bell_error": float(np.max(np.abs(bell - bell_exact))),
        "bell_concurrence": concurrence,
        "max_1q_unitarity_error": max(u1, u2, u3, u4, u5, u6),
        "max_1q_shadow_leak": max(l1, l2, l3, l4, l5, l6),
        "CZ_matrix": CZ_c,
        "CNOT_matrix": CNOT_c,
    }

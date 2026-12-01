"""Пятикубитный стабилизаторный код [[5, 1, 3]] с отказоустойчивым повторным считыванием синдромов."""
from __future__ import annotations

import itertools
import math
from typing import Dict, List, Tuple

import numpy as np


# Симплектическое представление генераторов [[5,1,3]]: XZZXI, IXZZX, XIXZZ, ZXIXZ
# Кодирование Паули: 0=I, 1=X, 2=Z, 3=Y (x_bit = p & 1, z_bit = (p >> 1) & 1)
GENERATORS = (
    (1, 2, 2, 1, 0),  # X Z Z X I
    (0, 1, 2, 2, 1),  # I X Z Z X
    (1, 0, 1, 2, 2),  # X I X Z Z
    (2, 1, 0, 1, 2),  # Z X I X Z
)
LOGICAL_Z = (2, 2, 2, 2, 2)
LOGICAL_X = (1, 1, 1, 1, 1)


def _anticommutes(a: Tuple[int, ...], b: Tuple[int, ...]) -> int:
    parity = 0
    for pa, pb in zip(a, b):
        xa, za = pa & 1, (pa >> 1) & 1
        xb, zb = pb & 1, (pb >> 1) & 1
        parity ^= (xa & zb) ^ (za & xb)
    return parity


def syndrome(pauli: Tuple[int, ...]) -> Tuple[int, int, int, int]:
    return tuple(_anticommutes(pauli, g) for g in GENERATORS)  # type: ignore[return-value]


def _mul_pauli(a: Tuple[int, ...], b: Tuple[int, ...]) -> Tuple[int, ...]:
    return tuple(pa ^ pb for pa, pb in zip(a, b))


def _is_stabilizer(pauli: Tuple[int, ...]) -> bool:
    if any(syndrome(pauli)):
        return False
    return (_anticommutes(pauli, LOGICAL_Z) == 0) and (_anticommutes(pauli, LOGICAL_X) == 0)


def lookup_decoder() -> Dict[Tuple[int, int, int, int], Tuple[int, ...]]:
    """Таблица идеального декодера: 16 синдромов -> (I или одна из 15 одиночных Pauli-ошибок)."""
    table: Dict[Tuple[int, int, int, int], Tuple[int, ...]] = {(0, 0, 0, 0): (0, 0, 0, 0, 0)}
    for q in range(5):
        for p in (1, 2, 3):
            err = [0, 0, 0, 0, 0]
            err[q] = p
            et = tuple(err)
            syn = syndrome(et)
            table[syn] = et
    assert len(table) == 16
    return table


def _majority_flip_prob(p_bit: float, repeats: int) -> float:
    """Вероятность ошибки одного бита синдрома после majority vote по нечётному числу повторов."""
    k_min = repeats // 2 + 1
    total = 0.0
    for k in range(k_min, repeats + 1):
        total += math.comb(repeats, k) * (p_bit ** k) * ((1.0 - p_bit) ** (repeats - k))
    return total


def evaluate_513_readout_channel(
    p_data: float,
    p_readout: float,
    repeats_list: Tuple[int, ...] = (1, 3, 5),
) -> Dict[str, float]:
    """Точный перебор всех 1024 Pauli-строк + независимый шум считывания синдромов."""
    dec = lookup_decoder()
    all_paulis = list(itertools.product((0, 1, 2, 3), repeat=5))

    # Предвычисляем веса данных и точные синдромы
    data_weights = []
    data_syns = []
    for err in all_paulis:
        wt = sum(1 for x in err if x != 0)
        w = ((1.0 - p_data) ** (5 - wt)) * ((p_data / 3.0) ** wt)
        data_weights.append(w)
        data_syns.append(syndrome(err))

    # Идеальное считывание (p_readout = 0)
    p_ideal = 0.0
    for err, w, syn in zip(all_paulis, data_weights, data_syns):
        res = _mul_pauli(err, dec[syn])
        if not _is_stabilizer(res):
            p_ideal += w

    out: Dict[str, float] = {"p_data": p_data, "p_readout": p_readout, "ideal_readout": p_ideal}

    flips = list(itertools.product((0, 1), repeat=4))
    for rep in repeats_list:
        pf = _majority_flip_prob(p_readout, rep)
        flip_w = [((pf ** sum(fl)) * ((1.0 - pf) ** (4 - sum(fl)))) for fl in flips]
        p_log = 0.0
        for err, wd, syn in zip(all_paulis, data_weights, data_syns):
            for fl, wf in zip(flips, flip_w):
                obs = tuple(s ^ f for s, f in zip(syn, fl))
                res = _mul_pauli(err, dec[obs])
                if not _is_stabilizer(res):
                    p_log += wd * wf
        out[f"repeats_{rep}"] = p_log
    return out


def encode_513_statevectors() -> Tuple[np.ndarray, np.ndarray]:
    """Точные 32-мерные логические базисные состояния |0_L⟩ и |1_L⟩ кода [[5, 1, 3]]."""
    I2 = np.eye(2, dtype=complex)
    X = np.array([[0, 1], [1, 0]], dtype=complex)
    Z = np.array([[1, 0], [0, -1]], dtype=complex)
    Y = np.array([[0, -1j], [1j, 0]], dtype=complex)
    pmap = {0: I2, 1: X, 2: Z, 3: Y}

    def op5(p: Tuple[int, ...]) -> np.ndarray:
        M = pmap[p[0]]
        for x in p[1:]:
            M = np.kron(M, pmap[x])
        return M

    # Проектор на кодовое пространство P_code = prod_i (I + g_i) / 2
    P = np.eye(32, dtype=complex)
    for g in GENERATORS:
        P = P @ (0.5 * (np.eye(32, dtype=complex) + op5(g)))
    P_z0 = P @ (0.5 * (np.eye(32, dtype=complex) + op5(LOGICAL_Z)))
    P_z1 = P @ (0.5 * (np.eye(32, dtype=complex) - op5(LOGICAL_Z)))

    v0 = P_z0[:, 0]
    v0 = v0 / np.linalg.norm(v0)
    v1 = op5(LOGICAL_X) @ v0
    v1 = v1 / np.linalg.norm(v1)
    assert float(np.max(np.abs(P_z1 @ v1 - v1))) < 1e-13
    return v0, v1

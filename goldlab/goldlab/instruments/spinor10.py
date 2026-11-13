"""СПИНОР ТЕНИ SO(10) — пять битов, по одному на плоскость (бывшая алгебра сценария pairing_31; журнал §413, §476).
Плоскость j — оси 2j, 2j + 1. 16 — состояния с Γ₁₁ = +1. C — по одному Γ на плоскость (переворачивает все пять битов).
Событие с определёнными битами — чистый спинор; форма связи ψᵀCΓ^(r)ψ с r индексами сводит события, различающиеся в F плоскостях:
r = 1 (10, дираковские) — F = 4; r = 3 (120) — 2 или 4; r = 5 (126, ν^cν^c) — 0, 2 или 4."""
import itertools
import numpy as np

sx = np.array([[0, 1], [1, 0]], complex); sy = np.array([[0, -1j], [1j, 0]]); sz = np.diag([1, -1]).astype(complex); I2 = np.eye(2)

def kron(*a):
    r = np.eye(1)
    for x in a: r = np.kron(r, x)
    return r

G = [m for j in range(5) for m in (kron(*[sz] * j, sx, *[I2] * (4 - j)), kron(*[sz] * j, sy, *[I2] * (4 - j)))]
G11 = np.eye(32, dtype=complex)
for _g in G: G11 = G11 @ _g
G11 *= 1j ** 5
bits = [tuple((n >> (4 - j)) & 1 for j in range(5)) for n in range(32)]
S16 = [i for i in range(32) if G11[i, i].real > 0]
C = G[1] @ G[3] @ G[5] @ G[7] @ G[9]

def F_of_form(r):
    """множество F (число различающихся плоскостей у сводимых пар 16 × 16) для формы связи с r индексами."""
    out = set()
    for ax in itertools.combinations(range(10), r):
        M = C.copy()
        for a in ax: M = M @ G[a]
        for i in S16:
            for k in S16:
                if abs(M[i, k]) > 1e-9: out.add(sum(x != y for x, y in zip(bits[i], bits[k])))
    return sorted(out)

"""ГРУППЫ ТЕНИ R¹⁰ — so(10) образующие, Γ-матрицы Жордана—Вигнера, спинорное представление, киральность (§742, восстановлено из архива worldgen31; для k6_31 выделения SU(3)).
so_gens(n): образующие so(n) (антисимметричные n×n, плоскости (i,j)). gammas(n): эрмитовы γ₁…γₙ ({γᵢ,γⱼ}=2δ) по Жордану—Вигнеру на ⌈n/2⌉ модах; γ₂ⱼ₋₁±iγ₂ⱼ — моды фермионов (биты).
spin_rep(A,G)=¼Σ Aᵢⱼ γᵢγⱼ — спинорное представление so(n). chiral_P(G): проекторы киральности Γ₇=±1. Фоковское пространство 5 мод = 32 состояния тени R¹⁰ (§77)."""
import itertools
import numpy as np


def so_gens(n):
    G = []
    for i, j in itertools.combinations(range(n), 2):
        A = np.zeros((n, n)); A[i, j] = 1; A[j, i] = -1; G.append(A)
    return G


def gammas(n):
    m = (n + 1) // 2; X = np.array([[0, 1], [1, 0]], complex); Y = np.array([[0, -1j], [1j, 0]]); Z = np.diag([1, -1]).astype(complex); I = np.eye(2)
    def kr(ops):
        out = np.ones((1, 1), complex)
        for o in ops: out = np.kron(out, o)
        return out
    G = []
    for j in range(m):
        G.append(kr([Z] * j + [X] + [I] * (m - j - 1))); G.append(kr([Z] * j + [Y] + [I] * (m - j - 1)))
    return G[:n], m


def spin_rep(A, G):
    n = len(G); return 0.25 * sum(A[i, j] * G[i] @ G[j] for i in range(n) for j in range(n) if A[i, j] != 0)


def chiral_P(Gm):
    n = len(Gm); Gam = np.eye(Gm[0].shape[0], dtype=complex)
    for g in Gm: Gam = Gam @ g
    Gam = Gam * (1j) ** (n // 2) if n % 2 == 0 else None
    if Gam is None: return None, None
    w, V = np.linalg.eigh((Gam + Gam.conj().T) / 2); return V[:, w > 0], V[:, w < 0]

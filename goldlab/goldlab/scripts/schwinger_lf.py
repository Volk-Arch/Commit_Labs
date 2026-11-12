"""Модель Швингера — эталон в непрерывной форме, тем же смыслом, что машина пары: пара фермион + антифермион, линейный обмен (t-канал) и аннигиляция (s-канал).
Уравнение Бергкноффа (световой фронт; x — доля импульса P⁺ у фермиона), единицы e²/π = 1:
  μ²φ(x) = (m² − 1)(1/x + 1/(1 − x))φ(x) − P∫₀¹ φ(y)/(x − y)² dy + ∫₀¹ φ(y) dy.
Без последнего члена (аннигиляции) — уравнение т’Хоофта: при m = 0 основное μ = 0 (безмассовый «пион»); с ним — μ² = e²/π ровно (масса Швингера).
Галёркин: φ_n = [x(1 − x)]^β·P_n(2x − 1), πβ·ctg(πβ) = 1 − m² (поведение у концов); матрица:
  H_kn = m²∫φ_kφ_n w + ½∬(φ_k(x) − φ_k(y))(φ_n(x) − φ_n(y))/(x − y)² + (∫φ_k)(∫φ_n),  w = 1/x + 1/(1 − x);  H c = μ² S c."""
import os as _os, sys as _sys
_HERE = _os.path.dirname(_os.path.abspath(__file__)); _ROOT = _os.path.abspath(_os.path.join(_HERE, '..', '..'))
_sys.path[:0] = [_HERE, _ROOT]
import numpy as np
from scipy.optimize import brentq
from scipy.linalg import eigh
def beta_of(m):
    if m == 0: return 0.0
    f = lambda b: np.pi * b / np.tan(np.pi * b) - (1 - m * m)
    return brentq(f, 1e-9, 0.999999)
def solve(m, nb=14, nq=400, annihilation=True):
    b = beta_of(m); th = (np.arange(nq) + 0.5) * np.pi / (2 * nq); xq = np.sin(th) ** 2; wq = np.sin(2 * th) * np.pi / (2 * nq)   # x = sin²θ — сгущение у концов
    P = np.array([np.polynomial.legendre.Legendre.basis(k)(2 * xq - 1) for k in range(nb)]) * (xq * (1 - xq)) ** b      # nb × nq
    S = (P * wq) @ P.T; W = 1 / xq + 1 / (1 - xq)
    H = m * m * (P * wq * W) @ P.T
    X, Y = np.meshgrid(xq, xq, indexing='ij'); D = X - Y; np.fill_diagonal(D, 1.0)
    for k in range(nb):
        dk = (P[k][:, None] - P[k][None, :]) / D
        for n_ in range(k, nb):
            dn = (P[n_][:, None] - P[n_][None, :]) / D
            val = 0.5 * np.einsum('i,ij,j->', wq, dk * dn * (1 - np.eye(nq)), wq); H[k, n_] += val
            if n_ != k: H[n_, k] += val
    if annihilation:
        a = P @ wq; H += np.outer(a, a)
    return eigh(H, S, eigvals_only=True)[:3], b
if __name__ == '__main__':
    print('единицы μ₀ = e/√π; m — масса фермиона в тех же единицах')
    for m in (0.0, 0.1, 0.25, 0.5, 1.0):
        (mu2, *_), b = solve(m); mu2t, _ = solve(m, annihilation=False)
        print('m = %.2f (β = %.3f): с аннигиляцией μ² = %.4f (μ = %.4f), следующие %s; без аннигиляции (т’Хоофт) μ² = %.4f' % (
            m, b, mu2, np.sqrt(max(mu2, 0)), np.round(solve(m)[0][1:], 3).tolist(), mu2t[0]), flush=True)

#!/usr/bin/env python3
"""Четвёртое направление тени: срез (t, r n, A e^{iωt}, B(r), D(r)) в R^{1,7}. Сколько свободных τ (3 − ранг)?
Если кривая (B, D) изогнута, ∂tt, ∂rr, ∂θθ после проекции на нормали обычно независимы ⇒ τ = 0 (ровно Эйнштейн)."""
import numpy as np
E = np.diag([1, -1, -1, -1, -1, -1, -1, -1.0])
def free_tau(r, A, Ap, App, Bp, Bpp, Dp, Dpp, w):
    T = np.array([[1, 0, 0, 0, 0, A * w, 0, 0], [0, 1, 0, 0, Ap, 0, Bp, Dp], [0, 0, 0, -r, 0, 0, 0, 0], [0, 0, r, 0, 0, 0, 0, 0.]])
    N = np.linalg.svd(T @ E)[2][4:]
    vecs = [np.array([0, 0, 0, 0, -A * w * w, 0, 0, 0]), np.array([0, 0, 0, 0, App, 0, Bpp, Dpp]), np.array([0, -r, 0, 0, 0, 0, 0, 0.])]
    Mx = np.array([[v @ E @ n for v in vecs] for n in N]); s = np.linalg.svd(Mx, compute_uv=False)
    return s / s[0]
M, w, r = 1.0, 1.0, 20.0
A = np.sqrt(2 * M / r) / w; Ap = -0.5 * A / r; App = 0.75 * A / r ** 2
L = np.sqrt(2 * M / (r - 2 * M) - Ap ** 2); Lp = (-2 * M / (r - 2 * M) ** 2 - 2 * Ap * App) / (2 * L)   # длина |(B',D')| и её производная
for name, phi, phip in (('D = 0 (наш класс)', 0, 0), ('прямая под 30°', 0.5, 0), ('изогнутая, φ′ = 0.01', 0.5, 0.01), ('изогнутая, φ′ = 0.1', 0.5, 0.1)):
    Bp, Dp = L * np.cos(phi), L * np.sin(phi)
    Bpp = Lp * np.cos(phi) - L * np.sin(phi) * phip; Dpp = Lp * np.sin(phi) + L * np.cos(phi) * phip
    s = free_tau(r, A, Ap, App, Bp, Bpp, Dp, Dpp, w)
    print(f'{name:24s}: сингулярные числа условий {" ".join(f"{x:.1e}" for x in s)} ⇒ свободных τ: {int((s < 1e-9).sum())}')

#!/usr/bin/env python3
"""ТОЧНАЯ СВЯЗЬ ПОЛЯ В 1+1: «уголковая» нить Вильсона + вставка напряжённости.
Световые координаты u = t − x, v = t + x. Оператор КГ с полем: D_tD_t − D_xD_x = 4D_uD_v + iκE·(…) — точнее
2(D_uD_v + D_vD_u) = 4D_uD_v + m² − i U′(x) для статического потенциала U = κA⁰ (E = −∂ₓA⁰).
Функция Грина 4D_uD_v в любом поле: G_c(x, y) = ½·exp(i∫U dt) вдоль светового уголка y → (u_x, v_y) → x (выводится в калибровке
A_v = 0). Остаток −iU′ — вставка в вершине, как масса у Джонстона: K = Φ(I − BΦ)⁻¹, Φ_yx = ½·W_уголок, B_z = −(m² − iU′(z))/ρ.
Схема точна в континууме при любом поле (ряд Дайсона), а прямую нить на длинном прыжке больше не используем.
Для статического U: ∫U dt по уголку = P(x_y) + P(x_x) − 2P(x_c), P′ = U, x_c = ((t_y + x_y) − (t_x − x_x))/2."""
import numpy as np
def corner_total(P, ty, xy, tx, xx):
    xc = 0.5 * ((ty + xy) - (tx - xx)); return P(xy) + P(xx) - 2 * P(xc)
def dense(X, P, dU, m, rho):
    """Φ (с фазами уголка) и вектор вставок B для плотных опытов (SJ). C[i, j] = 1, если i ≺ j."""
    t, x = X[:, 0], X[:, 1]; d = X[None, :, :] - X[:, None, :]; C = d[..., 0] > np.abs(d[..., 1]) + 1e-12
    tot = corner_total(P, t[:, None], x[:, None], t[None, :], x[None, :])
    Phi = 0.5 * C * np.exp(1j * tot); B = -(m * m - 1j * dU(x)) / rho
    return Phi, B
def K_of(Phi, B):
    n = len(B); return np.linalg.solve((np.eye(n) - Phi * B[None, :]).T, Phi.T).T     # K = Φ(I − BΦ)⁻¹ = (I − ΦB)⁻¹Φ
def respond(X, P, dU, m, rho, f):
    """φ = Kᵀ f прямой подстановкой по времени (X отсортирован по t): φ_j = Σ_{i≺j} Φ_ij (f_i + B_i φ_i)."""
    t, x = X[:, 0], X[:, 1]; n = len(X); phi = np.zeros(n, complex); src = f.astype(complex).copy(); B = -(m * m - 1j * dU(x)) / rho
    for j in range(n):
        idx = np.nonzero(t[j] - t[:j] > np.abs(x[j] - x[:j]) + 1e-12)[0]
        if len(idx):
            phi[j] = 0.5 * (np.exp(1j * corner_total(P, t[idx], x[idx], t[j], x[j])) * src[idx]).sum()
        src[j] = f[j] + B[j] * phi[j]
    return phi

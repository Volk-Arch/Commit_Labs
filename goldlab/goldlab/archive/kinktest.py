#!/usr/bin/env python3
"""Ошибка излома: фаза длинного прыжка через заряд. Потенциал V-образный, A = −E|x − Xc|. Сравниваем фазу прыжка
(а) по трапеции (среднее по концам, как раньше) и (б) точный интеграл ∫|x(s) − Xc| dt вдоль прямого прыжка.
Если эффект ∝ q² исчезает в (б) — это была ошибка прыжков через излом, а не физика."""
import numpy as np
import chargeforce as CF
t, x, C, n = CF.t, CF.x, CF.C, CF.n
E, Xc, x0, t0 = 0.420, -3.0, 1.0, -6.0; steps = np.array([2.0, 4.0, 6.0, 8.0])
u = x - Xc; ui, uj = u[:, None], u[None, :]; dT = t[None, :] - t[:, None]
same = ui * uj >= 0
with np.errstate(divide='ignore', invalid='ignore'):
    exact_abs = np.where(same, 0.5 * np.abs(ui + uj), (ui ** 2 + uj ** 2) / (2 * np.abs(uj - ui)))     # среднее |u| вдоль прыжка
trap_abs = 0.5 * (np.abs(ui) + np.abs(uj))
cross = (~same) & (C > 0)
print(f'прыжков через заряд: {cross.sum()} из {int(C.sum())}; среднее расхождение |u| (трапеция − точно) на них: {np.mean((trap_abs - exact_abs)[cross]):.3f}')
def packet(Abar, q):
    U = np.exp(+1j * q * Abar * dT); Phi = 0.5 * C * U; b = -CF.m ** 2 / CF.rho
    K = np.linalg.solve((np.eye(n) - b * Phi).T, Phi.T).T
    lam, V = np.linalg.eigh(1j * (K - K.conj().T)); pos = lam > 0
    W = (V[:, pos] * lam[pos]) @ V[:, pos].conj().T
    f = np.where(np.abs(t - t0) < 0.45, np.exp(-(x - x0) ** 2 / (2 * 1.2 ** 2)), 0).astype(complex)
    return W.T @ f
base = CF.centers(packet(np.zeros((n, n)), 0.0), t0, steps)
for name, ab in (('трапеция', trap_abs), ('точный интеграл', exact_abs)):
    Abar = -E * ab
    d = {q: CF.centers(packet(Abar, q), t0, steps) - base for q in (0.1, -0.1)}
    print(f'{name}: одноим. ' + ' '.join(f'{v:+.3f}' for v in d[0.1]) + ' | разноим. ' + ' '.join(f'{v:+.3f}' for v in d[-0.1])
          + ' | нечётная ' + ' '.join(f'{v:+.3f}' for v in (d[0.1] - d[-0.1]) / 2) + ' | чётная ' + ' '.join(f'{v:+.3f}' for v in (d[0.1] + d[-0.1]) / 2))
print('классическое облако (тот же разброс): нечётная +0.061 +0.247 +0.552 +0.966; чётная 0.00')

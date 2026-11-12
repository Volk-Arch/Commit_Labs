#!/usr/bin/env python3
"""ДВУХЧАСТИЧНЫЙ ПРОПАГАТОР С ВЕТВЬЮ ЧАСТИЦЫ: P(i → j) = c·W₊(i, j)·θ(t_j − t_i), W₊ — положительная часть iΔ (вакуум SJ).
Нет античастиц ⇒ нет парных каналов; упорядочен по времени ⇒ прежняя прогонка по среднему времени верна.
c (≈ ±i) — из сравнения со свободным K Джонстона на одной частице (без подгонки к спектру). Вершина — как в `twoprop.py`."""
import os, sys, math, time, numpy as np
os.environ.setdefault('LW', '20')
import twoprop as TP
from scipy.linalg import eigh
t, x, n, I1, I2, tb, ts, Lw, rho, dl = TP.t, TP.x, TP.n, TP.I1, TP.I2, TP.tb, TP.ts, TP.Lw, TP.rho, TP.dl
later = (t[None, :] > t[:, None])
cache = {}
def Pmat(m):
    if m in cache: return cache[m]
    K = TP.johnston(m); lam, V = eigh(1j * (K - K.T)); pos = lam > 0
    W = (V[:, pos] * lam[pos]) @ V[:, pos].conj().T
    P0 = W * later
    # c: согласовать P с ветвью частицы K на свободной частице (источник покоя в центре, поздняя область)
    f = np.where(np.abs(t - ts) < 0.45, np.exp(-x * x / 8), 0); a = K.T @ f; b = P0.T @ f
    sel = (t > ts + 3) & (np.abs(x) < 5)
    om = np.linspace(m - 0.3, m + 0.6, 181)
    def branch(y):   # компонента y на частотах ветви частицы (e^{+iEt}) — проекция на неё
        return np.array([(y[sel] * np.exp(-1j * w * t[sel])).sum() for w in om])
    A, B = branch(a), branch(b); c = (np.conj(B) @ A) / (np.conj(B) @ B)
    print(f'm = {m}: c = {c.real:+.3f}{c.imag:+.3f}i (|c| = {abs(c):.3f}, фаза {math.degrees(math.atan2(c.imag, c.real)):+.0f}°); '
          f'остаток после согласования {np.linalg.norm(A - c * B) / np.linalg.norm(A):.2f}'); sys.stdout.flush()
    cache[m] = c * P0; return cache[m]
def run(m1, m2, sgn, parity, F):
    P1, P2 = Pmat(m1), Pmat(m2)
    r = x[I1] - x[I2]; R = 0.5 * (x[I1] + x[I2]); h = (r if parity == 'odd' else 1.0) * np.exp(-r * r / (2 * 1.5 ** 2))
    src = (np.abs(t[I1] - ts) < 0.45) & (np.abs(t[I2] - ts) < 0.45)
    Xm = np.zeros((n, n), complex); Xm[I1[src], I2[src]] = (h * np.exp(-R * R / 18))[src]; Y = Xm @ P2
    w = sgn * 1j * 4 * m1 * m2 * F * np.abs(r) / (2 * dl * rho ** 2); psi = np.zeros(len(I1), complex)
    for k in range(len(I1)):
        a, b = I1[k], I2[k]; psi[k] = P1[:, a] @ Y[:, b]
        if w[k] != 0: add = w[k] * psi[k]; Y[a, :] += add * P2[b, :]
    sel = (tb > ts + 1.5) & (tb < Lw - 5); tt = tb[sel]; sig = (h * np.exp(-R * R / 18))[sel] * psi[sel]
    u = (tt - tt.min()) / np.ptp(tt); win = np.where(u < 0.15, np.sin(np.pi * u / 0.3) ** 2, np.where(u > 0.85, np.sin(np.pi * (1 - u) / 0.3) ** 2, 1.0))
    om = np.linspace(m1 + m2 - 0.4, m1 + m2 + 1.2, 1601); S = np.array([abs((win * sig * np.exp(-1j * w_ * tt)).sum()) ** 2 for w_ in om])
    return [(om[i] + 0.5 * (S[i - 1] - S[i + 1]) / (S[i - 1] - 2 * S[i] + S[i + 1]) * (om[1] - om[0]) - m1 - m2, S[i] / S.max())
            for i in range(1, len(om) - 1) if S[i] > S[i - 1] and S[i] > S[i + 1] and S[i] > 0.1 * S.max()], np.abs(psi).max()
fmt = lambda pk: ' '.join(f'{e:.3f}({h:.2f})' for e, h in pk)
if __name__ == '__main__':
    F = 0.08
    for par in ('even', 'odd'):
        pk0, _ = run(1.0, 1.0, +1, par, 0.0); print(f'(1, 1) {par}: F = 0 (контроль): {fmt(pk0)}')
        for sgn in (+1, -1):
            pk, am = run(1.0, 1.0, sgn, par, F); print(f'(1, 1) {par}: знак {sgn:+d}: {fmt(pk)}  |ψ|max {am:.1e}')
        print(f'   Солпитер: ' + ' '.join(f'{e - 2:.3f}' for e in TP.salpeter(1.0, 1.0, par))); sys.stdout.flush()

#!/usr/bin/env python3
"""(1) ОТКУДА ЭФФЕКТ ∝ q²: калибровка и источник пакета.
Калибровка (а) — поле как собрано по кристаллу: A⁰ растёт со временем (чистая калибровка ≈ (Q/2)t) и велико у пакета.
Калибровка (б) — то же поле минус λ̇ = c·t + c₀, подобрано, чтобы A⁰ ≈ 0 в точке старта пакета. Это ТОЧНОЕ калибровочное
преобразование на кристалле (трапеция точна для линейной функции времени).
(в) — калибровка (а), но источник пакета преобразован вместе с полем: f → e^{iqλ} f. Должно совпасть с (б) до машинной точности.
Если чётная по q часть исчезает в (б) — эффект ∝ q² был от некалибровочного источника, а не от физики."""
import sys, numpy as np
import chargeforce as CF
t, x = CF.t, CF.x
t0, x0, Xc = -6.0, 1.0, -3.0; steps = np.array([2.0, 4.0, 6.0, 8.0])
A0, _ = CF.field(Xc, 1.0)
# подгонка чистой калибровочной части: A⁰ ≈ c t + (функция x) в области пакета; c — наклон по времени при фиксированном x
S = (np.abs(x - x0) < 1.5) & (t > t0 - 1) & (t < t0 + 9)
G = np.c_[t[S], x[S], np.ones(S.sum())]; c, _, _ = np.linalg.lstsq(G, A0[S], rcond=None)[0]
band = (np.abs(t - t0) < 0.45) & (np.abs(x - x0) < 1.0)
c0 = (A0[band] - c * t[band]).mean()
lam = 0.5 * c * t ** 2 + c0 * t                     # λ̇ = c t + c₀
Ab = A0 - (c * t + c0)
print(f'наклон чистой калибровки c = {c:.3f} (ожидание Q/2 = 0.5·0.85); A⁰ у пакета: (а) {A0[band].mean():+.2f}, (б) {Ab[band].mean():+.3f}')
def packet_f(A, q, fphase):
    U = np.exp(+1j * q * 0.5 * (A[:, None] + A[None, :]) * (t[None, :] - t[:, None]))
    Phi = 0.5 * CF.C * U; b = -CF.m ** 2 / CF.rho
    K = np.linalg.solve((np.eye(CF.n) - b * Phi).T, Phi.T).T
    lam_, V = np.linalg.eigh(1j * (K - K.conj().T)); pos = lam_ > 0
    W = (V[:, pos] * lam_[pos]) @ V[:, pos].conj().T
    bnd = np.abs(t - t0) < 0.45; f = np.where(bnd, np.exp(-(x - x0) ** 2 / (2 * 1.2 ** 2)), 0) * fphase
    return W.T @ f
base = CF.centers(packet_f(Ab, 0.0, 1.0), t0, steps)
res = {}
for q in (0.1, -0.1):
    pa = packet_f(A0, q, 1.0); pb = packet_f(Ab, q, 1.0); pc = packet_f(A0, q, np.exp(1j * q * lam))
    dev = np.abs(np.abs(pc) ** 2 - np.abs(pb) ** 2).max() / (np.abs(pb) ** 2).max()
    res[q] = [CF.centers(p, t0, steps) - base for p in (pa, pb)]
    print(f'q = {q:+.1f}: |ψ|² в (в) против (б): отклонение {dev:.1e}')
    for name, dx in zip(('(а)', '(б)'), res[q]): print(f'   {name} сдвиг центра ' + ' '.join(f'{v:+.3f}' for v in dx))
for i, name in enumerate(('(а)', '(б)')):
    odd = (res[0.1][i] - res[-0.1][i]) / 2; even = (res[0.1][i] + res[-0.1][i]) / 2
    print(f'{name}: нечётная (сила) ' + ' '.join(f'{v:+.3f}' for v in odd) + ';  чётная (∝ q²) ' + ' '.join(f'{v:+.3f}' for v in even))
E = -np.polyfit(x[(np.abs(t - 2) < 0.5) & (x > -2) & (x < 3)], A0[(np.abs(t - 2) < 0.5) & (x > -2) & (x < 3)], 1)[0]
g = lambda s: (np.sqrt(1 + (0.1 * E * s) ** 2) - 1) / (0.1 * E)
print(f'релятивистское движение в поле кристалла (E = {E:.3f}): ' + ' '.join(f'{g(s):+.3f}' for s in steps))

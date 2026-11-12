#!/usr/bin/env python3
"""ЗАРЯД ИЗ ГЕОМЕТРИИ: квант с целым числом оборотов m фазы вокруг окна в поле, которое — связность нормалей изогнутого среза.
Срез: y(T, x) = (T, x, h₁, h₂) в R^{1,3}, h₁ = κ(T² + x²)/2, h₂ = κTx (`gauge-doc`). Нормальная рамка N₁, N₂ (Грам–Шмидт),
связность A_μ = ⟨N₁, ∂_μN₂⟩ (численно). Квант: фаза пути m·∫A по световому уголку, вставка в узле — m·E (E = F_Tx той же
связности). Никакого «q»: только целое m и форма среза. Проверка: (1) F = −2κ² (как в gauge-doc); (2) сила ∝ m."""
import os, sys, math, numpy as np
import chargeforce as CF
from corner import K_of
t, x, n, X = CF.t, CF.x, CF.n, CF.X
kap = float(os.environ.get('KAP', 0.055)); eta = np.diag([1.0, -1, -1, -1])
def frame(T, x_):
    eT = np.array([1, 0, kap * T, kap * x_]); ex = np.array([0, 1, kap * x_, kap * T])
    # ортогонализуем тангенс (метрика eta) и проектируем пробные нормали
    def ip(a, b): return a @ eta @ b
    tang = [eT, ex]; G = np.array([[ip(a, b) for b in tang] for a in tang]); Gi = np.linalg.inv(G)
    def proj(v): c = Gi @ np.array([ip(a, v) for a in tang]); return v - c[0] * eT - c[1] * ex
    N1 = proj(np.array([0, 0, 1.0, 0])); N1 /= math.sqrt(-ip(N1, N1))
    N2 = proj(np.array([0, 0, 0, 1.0])); N2 = N2 - (ip(N2, N1) / ip(N1, N1)) * N1; N2 /= math.sqrt(-ip(N2, N2))
    return N1, N2
def A_at(T, x_, h=1e-4):
    N1, _ = frame(T, x_); ip = lambda a, b: -(a @ eta @ b)       # евклидово скалярное в нормальной плоскости (нормали пространственны)
    _, N2p = frame(T + h, x_); _, N2m = frame(T - h, x_); AT = ip(N1, (N2p - N2m) / (2 * h))
    _, N2p = frame(T, x_ + h); _, N2m = frame(T, x_ - h); Ax = ip(N1, (N2p - N2m) / (2 * h))
    return AT, Ax
# (1) кривизна
h = 1e-3
for (T0, x0) in ((0, 0), (1.0, 0.5), (-2.0, 1.5)):
    AT_xp, _ = A_at(T0, x0 + h); AT_xm, _ = A_at(T0, x0 - h); _, Ax_Tp = A_at(T0 + h, x0); _, Ax_Tm = A_at(T0 - h, x0)
    Fx = (Ax_Tp - Ax_Tm) / (2 * h) - (AT_xp - AT_xm) / (2 * h)
    print(f'кривизна нормальной связности в ({T0}, {x0}): F_Tx = {Fx:+.5f}; −2κ² = {-2 * kap * kap:+.5f}')
sys.stdout.flush()
# сетка A на области мира (интерполяция) — чтобы считать ∫A по уголкам векторно
Lw = CF.Lw; g = np.linspace(-Lw - 1, Lw + 1, 161)
AT_g = np.zeros((161, 161)); Ax_g = np.zeros((161, 161))
for i, Tq in enumerate(g):
    for j, xq in enumerate(g):
        try: AT_g[i, j], Ax_g[i, j] = A_at(Tq, xq)
        except ValueError: AT_g[i, j] = Ax_g[i, j] = 0.0          # вне области, где срез времениподобен (вне мира)
from scipy.interpolate import RegularGridInterpolator
fAT = RegularGridInterpolator((g, g), AT_g); fAx = RegularGridInterpolator((g, g), Ax_g)
dg = g[1] - g[0]; FT = np.gradient(Ax_g, dg, axis=0) - np.gradient(AT_g, dg, axis=1); fF = RegularGridInterpolator((g, g), FT)
gx, gw = np.polynomial.legendre.leggauss(6)
def seg(t0_, x0_, t1_, x1_):
    tot = 0
    for xg, wg in zip(gx, gw):
        s = 0.5 * (xg + 1); Tq = t0_ + s * (t1_ - t0_); xq = x0_ + s * (x1_ - x0_)
        pts = np.stack([Tq, xq], -1); tot = tot + 0.5 * wg * (fAT(pts) * (t1_ - t0_) + fAx(pts) * (x1_ - x0_))   # A_μdx^μ: A_T, A_x — уже нижние индексы (∂_T, ∂_x)
    return tot
d = X[None, :, :] - X[:, None, :]; Cm = d[..., 0] > np.abs(d[..., 1]) + 1e-12; del d
I, J = np.nonzero(Cm); ty, xy, tx, xx = t[I], x[I], t[J], x[J]
tc = 0.5 * ((ty - xy) + (tx + xx)); xc = 0.5 * ((ty + xy) - (tx - xx))
W1 = np.empty(len(I))
for s0 in range(0, len(I), 300000):
    sl = slice(s0, s0 + 300000); W1[sl] = seg(ty[sl], xy[sl], tc[sl], xc[sl]) + seg(tc[sl], xc[sl], tx[sl], xx[sl])
Ev = fF(np.stack([t, x], -1))                                                     # напряжённость в узлах
print(f'A_x у источника (t₀ = −6, x₀ = 1): {fAx(np.array([[-6.0, 1.0]]))[0]:+.4f}; ∫A по уголкам посчитан ({len(I)} пар); E в узлах: среднее {Ev.mean():+.4f}, разброс {Ev.std():.1e}'); sys.stdout.flush()
t0, x0 = -6.0, 1.0; steps = np.array([2.0, 4.0, 6.0, 8.0])
def packet(mq):
    Phi = np.zeros((n, n), complex); Phi[I, J] = 0.5 * np.exp(1j * mq * W1); B = -(CF.m ** 2 - 1j * mq * (-Ev)) / CF.rho
    K = K_of(Phi, B); lam, V = np.linalg.eigh(1j * (K - K.conj().T)); pos = lam > 0
    W = (V[:, pos] * lam[pos]) @ V[:, pos].conj().T
    Ax0 = fAx(np.array([[t0, x0]]))[0]                         # ковариантный источник: кинетический импульс 0 (D_x f ≈ 0)
    f = np.where(np.abs(t - t0) < 0.45, np.exp(-(x - x0) ** 2 / (2 * 1.2 ** 2)) * np.exp(1j * mq * Ax0 * (x - x0)), 0).astype(complex); psi = W.T @ f
    return np.array([(lambda S: (np.abs(psi[S]) ** 2 * x[S]).sum() / (np.abs(psi[S]) ** 2).sum())(np.abs(t - (t0 + s)) < 0.5) for s in steps])
c0 = packet(0)
res = {mq: packet(mq) - c0 for mq in (1, -1, 2, -2, 3, -3)}
for mq in (1, 2, 3):
    odd = (res[mq] - res[-mq]) / 2; even = (res[mq] + res[-mq]) / 2
    print(f'm = ±{mq}: сдвиг (нечётная) ' + ' '.join(f'{v:+.3f}' for v in odd) + ';  чётная ' + ' '.join(f'{v:+.3f}' for v in even)); sys.stdout.flush()
o1 = (res[1] - res[-1]) / 2
for mq in (2, 3): print(f'отношение m = {mq} к m = 1 (нечётные): ' + ' '.join(f'{a / b:.2f}' for a, b in zip((res[mq] - res[-mq]) / 2, o1)) + f'  (линейно: {mq})')

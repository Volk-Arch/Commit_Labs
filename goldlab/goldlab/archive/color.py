#!/usr/bin/env python3
"""КВАНТ С «ЦВЕТОМ» В НЕАБЕЛЕВОМ ПОЛЕ ИЗ ФОРМЫ СРЕЗА (1+1, тень R⁴, группа SO(4)).
Амплитуда — 4-вектор «цвета». Перенос вдоль светового уголка — упорядоченная экспонента U = P exp(−∫A) (D = ∂ + A, A ∈ so(4) —
связность нормалей среза, `nonab.py`); вставка в узле B = −(m² − F_Tx)/ρ (матрица; абелев предел совпадает с `corner.py`).
Частица — положительная часть iΔ (вакуум SJ). Источник ковариантный: f = g(x)·exp(−A_x(x₀)(x − x₀))·c.
Наблюдаемое (калибровочно-инвариантное): «заряд по полю» q(t) = Im⟨ψ, F̂ψ⟩/|ψ|², F̂ = F/|F| в точке, и сдвиг центра.
(i) Плоскости изгиба неподвижны (абелево): цвета (e₁ ± ie₂)/√2 — заряды ±, e₃ — нейтрален, q сохраняется.
(ii) Плоскости поворачиваются (неабелево): q меняется по ходу движения — цвет прецессирует относительно поля."""
import os, sys, math, time, numpy as np
os.environ.setdefault('LW', '14')
import chargeforce as CF
import nonab as NB
from scipy.interpolate import RegularGridInterpolator
from scipy.linalg import expm
t, x, n = CF.t, CF.x, CF.n; Lw = CF.Lw; m = 1.0; rho = CF.rho
k = float(os.environ.get('KC', 0.05))
h_fix = lambda T, x_: k * ((T * T + x_ * x_) / 2 * np.array([1.0, 0, 0, 0]) + T * x_ * np.array([0, 1.0, 0, 0]))
OM = float(os.environ.get('OM', 0.12))
h_rot = lambda T, x_: k * ((T * T + x_ * x_) / 2 * np.array([np.cos(OM * x_), 0, np.sin(OM * x_), 0]) + T * x_ * np.array([0, np.cos(OM * T), 0, np.sin(OM * T)]))
def fields(h, N=71):
    g = np.linspace(-Lw - 0.5, Lw + 0.5, N); AT = np.zeros((N, N, 4, 4)); Ax = np.zeros((N, N, 4, 4)); F = np.zeros((N, N, 4, 4))
    for i, Tq in enumerate(g):
        for j, xq in enumerate(g):
            if abs(Tq) + abs(xq) > Lw + 1.5: continue
            AT[i, j], Ax[i, j] = NB.conn(h, Tq, xq)
    dg = g[1] - g[0]
    F = np.gradient(Ax, dg, axis=0) - np.gradient(AT, dg, axis=1) + np.einsum('ijab,ijbc->ijac', AT, Ax) - np.einsum('ijab,ijbc->ijac', Ax, AT)
    return RegularGridInterpolator((g, g), AT), RegularGridInterpolator((g, g), Ax), RegularGridInterpolator((g, g), F)
def transport(fAT, fAx, ty, xy, tx, xx, sub=8):
    """U = P exp(−∫A) по уголку y → (u_x, v_y) → x, для массивов пар; второй порядок на подшаг."""
    tc = 0.5 * ((ty - xy) + (tx + xx)); xc = 0.5 * ((ty + xy) - (tx - xx)); U = np.broadcast_to(np.eye(4), (len(ty), 4, 4)).copy()
    for (a0, b0, a1, b1) in ((ty, xy, tc, xc), (tc, xc, tx, xx)):
        for s in range(sub):
            sm = (s + 0.5) / sub; Tq = a0 + sm * (a1 - a0); xq = b0 + sm * (b1 - b0); pts = np.stack([Tq, xq], -1)
            M = -(fAT(pts) * ((a1 - a0) / sub)[:, None, None] + fAx(pts) * ((b1 - b0) / sub)[:, None, None])
            E = np.eye(4) + M + 0.5 * M @ M + M @ M @ M / 6
            U = E @ U
    return U
def build_W(h):
    fAT, fAx, fF = fields(h)
    d = CF.X[None, :, :] - CF.X[:, None, :]; I, J = np.nonzero(d[..., 0] > np.abs(d[..., 1]) + 1e-12); del d
    Ut = np.empty((len(I), 4, 4))
    for s0 in range(0, len(I), 200000):
        sl = slice(s0, s0 + 200000); Ut[sl] = transport(fAT, fAx, t[I[sl]], x[I[sl]], t[J[sl]], x[J[sl]])
    Phi = np.zeros((4 * n, 4 * n))
    # блок «из i в j»: Φ[(i,a),(j,b)] = ½ U_{i→j}[b, a]
    for a in range(4):
        for b in range(4): Phi[4 * I + a, 4 * J + b] = 0.5 * Ut[:, b, a]
    Fz = fF(np.stack([t, x], -1)); Bz = np.zeros((4 * n, 4 * n))
    for z in range(n): Bz[4 * z:4 * z + 4, 4 * z:4 * z + 4] = (-(m * m * np.eye(4) - Fz[z]) / rho).T
    K = np.linalg.solve((np.eye(4 * n) - Phi @ Bz).T, Phi.T).T                # K = (I − ΦB)⁻¹Φ
    lam, V = np.linalg.eigh(1j * (K - K.conj().T)); pos = lam > 0
    return (V[:, pos] * lam[pos]) @ V[:, pos].conj().T, fAx, fF
t0, x0 = -5.0, 0.0; steps = np.array([1.5, 3.0, 4.5, 6.0, 7.5])
def run(W, fAx, fF, c):
    A0 = fAx(np.array([[t0, x0]]))[0]; f = np.zeros(4 * n, complex)
    for z in np.nonzero(np.abs(t - t0) < 0.45)[0]:
        f[4 * z:4 * z + 4] = math.exp(-(x[z] - x0) ** 2 / (2 * 1.2 ** 2)) * (expm(-A0 * (x[z] - x0)) @ c)
    psi = (W.T @ f).reshape(n, 4); out = []
    for s in steps:
        S = np.nonzero(np.abs(t - (t0 + s)) < 0.5)[0]; P = (np.abs(psi[S]) ** 2).sum(1)
        Fz = fF(np.stack([t[S], x[S]], -1)); Fn = Fz / np.maximum(np.abs(Fz).max(axis=(1, 2)), 1e-12)[:, None, None]
        q = np.einsum('za,zab,zb->z', psi[S].conj(), Fn, psi[S]).imag
        out.append(((P * x[S]).sum() / P.sum(), q.sum() / P.sum()))
    return np.array(out)
if __name__ == '__main__':
    print(f'событий {n} (амплитуда 4n = {4 * n}); κ = {k}'); sys.stdout.flush()
    colors = {'(e₁ + ie₂)/√2': np.array([1, 1j, 0, 0]) / math.sqrt(2), '(e₁ − ie₂)/√2': np.array([1, -1j, 0, 0]) / math.sqrt(2), 'e₃': np.array([0, 0, 1.0, 0])}
    cases = (('неподвижные плоскости (абелево)', h_fix), ('поворачивающиеся плоскости (неабелево)', h_rot))
    if os.environ.get('ONLY') == 'rot': cases = cases[1:]
    for name, h in cases:
        T0 = time.time(); W, fAx, fF = build_W(h); print(f'{name}: построено за {time.time() - T0:.0f} с'); sys.stdout.flush()
        res = {nm: run(W, fAx, fF, c) for nm, c in colors.items()}
        base = res['e₃'][:, 0]
        for nm, r in res.items():
            print(f'   цвет {nm:14s}: сдвиг от нейтрального ' + ' '.join(f'{v - b:+.3f}' for v, b in zip(r[:, 0], base)) + ' | заряд по полю q(t) ' + ' '.join(f'{v:+.3f}' for v in r[:, 1]))
        sys.stdout.flush()

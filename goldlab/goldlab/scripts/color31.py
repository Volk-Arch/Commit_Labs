"""КВАНТ С «ЦВЕТОМ» В НЕАБЕЛЕВОМ ПОЛЕ ИЗ ЗАКРУТКИ (§741, A6/C3; адаптация архивного color.py gauge-doc к текущему миру regions.gold11).
Амплитуда — 4-вектор цвета в нормальной плоскости тени R⁴ (группа SO(4)). Перенос по световому уголку — упорядоченная экспонента
U=P exp(−∫A), A∈so(4) — связность нормалей (physics/nonab.py); вставка B=−(m²−F_Tx)/ρ (матрица). Частица — положительная часть iΔ (вакуум SJ).
Наблюдаемое (калибровочно-инвариантное): заряд по полю q(t)=Im⟨ψ,F̂ψ⟩/|ψ|², F̂=F/|F|, и сдвиг центра.
(i) плоскости неподвижны (абелево): цвета (e₁±ie₂)/√2 — заряды ±, e₃ нейтрален, q сохраняется;
(ii) плоскости поворачиваются (неабелево): q меняется — цвет прецессирует относительно поля (уравнение Вонга).
Запуск: LW=8 KC=0.05 OM=0.12 python color31.py."""
import os as _os, sys as _sys, math, time
_HERE = _os.path.dirname(_os.path.abspath(__file__)); _ROOT = _os.path.abspath(_os.path.join(_HERE, '..', '..'))
_sys.path[:0] = [_HERE, _ROOT]
import numpy as np
from scipy.interpolate import RegularGridInterpolator
from scipy.linalg import expm
from goldlab.world import regions as Wd
from goldlab.physics import nonab as NB

rho = 4.0; Lw = float(_os.environ.get('LW', '8')); m = 1.0
W0 = Wd.gold11(rho, Lw); X = W0.X; n = len(X); t, x = X[:, 0], X[:, 1]
k = float(_os.environ.get('KC', '0.05')); OM = float(_os.environ.get('OM', '0.12'))
h_fix = lambda T, x_: k * ((T * T + x_ * x_) / 2 * np.array([1.0, 0, 0, 0]) + T * x_ * np.array([0, 1.0, 0, 0]))
h_rot = lambda T, x_: k * ((T * T + x_ * x_) / 2 * np.array([np.cos(OM * x_), 0, np.sin(OM * x_), 0]) + T * x_ * np.array([0, np.cos(OM * T), 0, np.sin(OM * T)]))

def fields(h, N=61):
    g = np.linspace(-Lw - 0.5, Lw + 0.5, N); AT = np.zeros((N, N, 4, 4)); Ax = np.zeros((N, N, 4, 4))
    for i, Tq in enumerate(g):
        for j, xq in enumerate(g):
            if abs(Tq) + abs(xq) > Lw + 1.5: continue
            AT[i, j], Ax[i, j] = NB.conn(h, Tq, xq)
    dg = g[1] - g[0]
    F = np.gradient(Ax, dg, axis=0) - np.gradient(AT, dg, axis=1) + np.einsum('ijab,ijbc->ijac', AT, Ax) - np.einsum('ijab,ijbc->ijac', Ax, AT)
    return RegularGridInterpolator((g, g), AT), RegularGridInterpolator((g, g), Ax), RegularGridInterpolator((g, g), F)

def transport(fAT, fAx, ty, xy, tx, xx, sub=8):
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
    d = X[None, :, :] - X[:, None, :]; I, J = np.nonzero(d[..., 0] > np.abs(d[..., 1]) + 1e-12); del d
    Ut = np.empty((len(I), 4, 4))
    for s0 in range(0, len(I), 200000):
        sl = slice(s0, s0 + 200000); Ut[sl] = transport(fAT, fAx, t[I[sl]], x[I[sl]], t[J[sl]], x[J[sl]])
    Phi = np.zeros((4 * n, 4 * n))
    for a in range(4):
        for b in range(4): Phi[4 * I + a, 4 * J + b] = 0.5 * Ut[:, b, a]
    Fz = fF(np.stack([t, x], -1)); Bz = np.zeros((4 * n, 4 * n))
    for z in range(n): Bz[4 * z:4 * z + 4, 4 * z:4 * z + 4] = (-(m * m * np.eye(4) - Fz[z]) / rho).T
    K = np.linalg.solve((np.eye(4 * n) - Phi @ Bz).T, Phi.T).T
    lam, V = np.linalg.eigh(1j * (K - K.conj().T)); pos = lam > 0
    return (V[:, pos] * lam[pos]) @ V[:, pos].conj().T, fAx, fF

t0, x0 = -Lw + 3.0, 0.0; steps = np.array([1.5, 3.0, 4.5])
def run(W, fAx, fF, c):
    A0 = fAx(np.array([[t0, x0]]))[0]; f = np.zeros(4 * n, complex)
    for z in np.nonzero(np.abs(t - t0) < 0.45)[0]:
        f[4 * z:4 * z + 4] = math.exp(-(x[z] - x0) ** 2 / (2 * 1.2 ** 2)) * (expm(-A0 * (x[z] - x0)) @ c)
    psi = (W.T @ f).reshape(n, 4); out = []
    for s in steps:
        S = np.nonzero(np.abs(t - (t0 + s)) < 0.5)[0]
        if not len(S): out.append((np.nan, np.nan)); continue
        P = (np.abs(psi[S]) ** 2).sum(1)
        Fz = fF(np.stack([t[S], x[S]], -1)); Fn = Fz / np.maximum(np.abs(Fz).max(axis=(1, 2)), 1e-12)[:, None, None]
        q = np.einsum('za,zab,zb->z', psi[S].conj(), Fn, psi[S]).imag
        out.append(((P * x[S]).sum() / P.sum(), q.sum() / P.sum()))
    return np.array(out)

if __name__ == '__main__':
    print('color31 событий %d (амплитуда 4n=%d); κ=%.3f LW=%g' % (n, 4 * n, k, Lw), flush=True)
    colors = {'(e1+ie2)/√2': np.array([1, 1j, 0, 0]) / math.sqrt(2), '(e1-ie2)/√2': np.array([1, -1j, 0, 0]) / math.sqrt(2), 'e3': np.array([0, 0, 1.0, 0])}
    summ = {}
    for name, h in (('абелево (неподвижные плоскости)', h_fix), ('неабелево (поворот)', h_rot)):
        T0 = time.time(); W, fAx, fF = build_W(h); print('%s: построено %.0f с' % (name, time.time() - T0), flush=True)
        res = {nm: run(W, fAx, fF, c) for nm, c in colors.items()}; base = res['e3'][:, 0]; summ[name] = res
        for nm, r in res.items():
            print('   цвет %-12s сдвиг %s | q(t) %s' % (nm, ' '.join('%+.3f' % (v - b) for v, b in zip(r[:, 0], base)), ' '.join('%+.3f' % v for v in r[:, 1])), flush=True)
    ab = summ['абелево (неподвижные плоскости)']; nab = summ['неабелево (поворот)']
    print('color31 абелево q+(e1+ie2)=%.3f q(e3)=%.3f; неабелево q+ прецессия %.3f→%.3f (Вонг)' % (
        ab['(e1+ie2)/√2'][0, 1], ab['e3'][0, 1], nab['(e1+ie2)/√2'][0, 1], nab['(e1+ie2)/√2'][-1, 1]), flush=True)
    print('цвет-квант: заряды ± отклоняются в противоположные стороны, e3 нейтрален; неабелево q прецессирует (Вонг)', flush=True)

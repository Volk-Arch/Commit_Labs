"""Цвет-1+1, Г9: барион из трёх тяжёлых кварков на кристалле. Каждый кварк — только положительной частью SJ (K₊ = −i·W₊·θ, вакуум заполнен).
Вершина — на срезе (все три кварка в одном слое; для пары эта вершина и вершина «настоящее» дают одно и то же, §50.6), с цветовым множителем пары в барионе
σ/2 = (π/4)g² на каждую пару. Нужны только амплитуды «все три в одном слое»: слой l′ = свободное произведение + Σ_{l<l′} K₊⊗K₊⊗K₊ (вершина × амплитуда слоя l).
Норма вершины трёх тел: W₃ = i^s·8m³V/(ρ³dt²) — проверяется тестом Уорда (постоянный V0 обязан сдвинуть тройку на V0), фаза i^s — им же.
Режимы: VTX = const (Уорд) / baryon / meson2 (пара из тех же кварков, третий свободен — контроль: сдвиг мезона)."""
import os as _os, sys as _sys
_HERE = _os.path.dirname(_os.path.abspath(__file__)); _ROOT = _os.path.abspath(_os.path.join(_HERE, '..', '..'))
_sys.path[:0] = [_HERE, _ROOT]
import sys, os, math, time, numpy as np
sys.path.insert(0, _ROOT); sys.path.insert(0, _HERE)
from goldlab.world import regions as Wd
from scipy.linalg import solve_triangular
rho = float(os.environ.get('RHO', '8')); L = float(os.environ.get('LL', '16')); kap = 0.25; g = float(os.environ.get('G', '0.2')); XW = float(os.environ.get('XW', '8'))
VTX = os.environ.get('VTX', 'baryon'); V0 = float(os.environ.get('V0', '0.05')); PH = complex(os.environ.get('PH', '-1')); T0 = time.time()
m = math.sqrt(kap * rho); sig = math.pi / 2 * g * g
if os.environ.get('WORLD') == 'grid':
    DT0 = float(os.environ.get('DT0', '0.25')); DX0 = 1 / (rho * DT0); TT, XX = np.meshgrid(np.arange(-L, L + 1e-9, DT0), np.arange(-L, L + 1e-9, DX0) + 0.5 * DX0, indexing='ij')
    X = np.c_[TT.ravel(), XX.ravel()]; X = X[np.abs(X[:, 0]) + np.abs(X[:, 1]) <= L]
else: X = Wd.gold11(rho, L).X
o = np.argsort(X[:, 0], kind='stable'); X = X[o]; t, x = X[:, 0], X[:, 1]; n = len(X)
dt_ = t[None, :] - t[:, None]; dx_ = x[None, :] - x[:, None]; Phi = 0.5 * ((dt_ > 1e-12) & (dt_ ** 2 - dx_ ** 2 > 1e-12)); del dt_, dx_
K = solve_triangular(np.eye(n) + kap * Phi, Phi, lower=False, unit_diagonal=True); del Phi
if os.environ.get('WORDER'):   # вакуум из порядка (§56)
    from goldlab.instruments import vacuum11 as OV; from goldlab.instruments.vacuum11 import wplus_order
    if os.environ.get('TAUX'): OV.EXACT_TAU = np.sqrt(np.maximum((t[None, :] - t[:, None]) ** 2 - (x[None, :] - x[:, None]) ** 2, 1e-9))   # контроль: τ точный, а не счётом
    Cb = (t[None, :] - t[:, None] > 1e-12) & ((t[None, :] - t[:, None]) ** 2 - (x[None, :] - x[:, None]) ** 2 > 1e-12); Wp = wplus_order(Cb, rho, m, float(os.environ.get('OA', '1'))); del Cb
elif os.environ.get('WFRAME'):   # контроль (не из порядка): вакуум Минковского на событиях
    from scipy.special import k0, y0, j0
    rg = np.random.default_rng(5); tq = t + float(os.environ.get('TN', '0')) * rg.standard_normal(n); xq = x + float(os.environ.get('XN', '0')) * rg.standard_normal(n)
    dtm = tq[None, :] - tq[:, None]; dxm = xq[None, :] - xq[:, None]; s2 = dxm ** 2 - dtm ** 2; Wp = np.zeros((n, n), complex)
    sp = s2 > 1e-12; tl = s2 < -1e-12; s2n = s2 * float(os.environ.get('SB', '1')) * (1 + float(os.environ.get('SN', '0')) * np.random.default_rng(1).standard_normal(s2.shape)); s2n = 0.5 * (s2n + s2n.T); Wp[sp] = k0(m * np.sqrt(np.maximum(s2n[sp], 1e-6))) / (2 * np.pi); tau = np.sqrt(-s2[tl]); Wp[tl] = -0.25 * y0(m * tau) + 0.25j * np.sign(dtm[tl]) * j0(m * tau); del dtm, dxm, s2
else:
    lam, V = np.linalg.eigh(1j * (K - K.T)); s = lam > 0; Wp = (V[:, s] * lam[s]) @ V[:, s].conj().T; del V
if True: Kp = -1j * Wp * (t[None, :] > t[:, None] + 1e-12); del K
TRAP = bool(os.environ.get('TRAP'))   # трапеция: член «тот же слой» с весом ½ (θ(0) = ½ у тройного ядра) — шаг становится унитарным (Кэли), а не явным Эйлером
print('мир ρ=%g L=%g: %d событий, m = %.3f, g = %.2f (m/g = %.1f), σ = %.4f; режим %s   %.0f с' % (rho, L, n, m, g, m / g, sig, VTX, time.time() - T0), flush=True)
lv, inv = np.unique(np.round(t, 9), return_inverse=True); dtl = np.gradient(lv)
ts = -L + 6; gsrc = np.exp(-(x / 3.0) ** 2); f = np.where(np.abs(t - ts) < 0.45, gsrc, 0.0); phi = Kp.T @ f
lay = [j for j in range(len(lv)) if ts + 0.5 < lv[j] < L - 4]
Z = {j: np.nonzero((inv == j) & (np.abs(x) < XW))[0] for j in lay}
def vertex(j):
    xs = x[Z[j]]; a, b, c = np.meshgrid(xs, xs, xs, indexing='ij')
    if VTX == 'const': Vv = V0 * np.ones_like(a)
    elif VTX == 'meson2': Vv = sig * np.abs(a - b)
    elif VTX == 'b12': Vv = 0.5 * sig * np.abs(a - b)
    elif VTX == 'b2': Vv = 0.5 * sig * (np.abs(a - b) + np.abs(b - c))
    elif VTX == 'b13': Vv = 0.5 * sig * np.abs(a - c)
    elif VTX == 'b13x': Vv = 0.5 * sig * (np.abs(a - b) + np.abs(a - c))
    elif VTX == 'free': Vv = 0 * a
    else: Vv = 0.5 * sig * (np.abs(a - b) + np.abs(b - c) + np.abs(a - c))
    if os.environ.get('DENS') == 'count':   # мера слоя — счётом: число событий слоя на единицу длины (у золотых слоёв ±20 %), а не ρ·dt
        dens = (inv == j).sum() / (2 * (L - abs(lv[j]))); return PH * 8 * m ** 3 * Vv * dtl[j] / dens ** 3
    return PH * 8 * m ** 3 * Vv / (rho ** 3 * dtl[j] ** 2)
A, Bv, ss, tt = {}, {}, [], []
gr = lambda j: gsrc[Z[j]]
for jj, j in enumerate(lay):
    p = phi[Z[j]]; Aj = np.einsum('i,j,k->ijk', p, p, p)
    for l in lay[:jj]:
        if not np.any(Bv[l]): continue
        M = Kp[np.ix_(Z[l], Z[j])]
        Aj = Aj + np.einsum('abc,ai,bj,ck->ijk', Bv[l], M, M, M, optimize=True)
    if TRAP:
        from scipy.sparse.linalg import LinearOperator, gmres
        Ms = -1j * Wp[np.ix_(Z[j], Z[j])]; Wv_ = vertex(j); sh = Aj.shape; nz = Aj.size
        dens_ = (inv == j).sum() / (2 * (L - abs(lv[j]))) if os.environ.get('DENS') == 'count' else rho * dtl[j]
        M3 = (-1j * dens_ / (2 * m)) * np.eye(len(Z[j])) if os.environ.get('SPECI') else Ms   # контроль: «зритель» (3-я частица) проходит слой тождественно
        def op(v):
            X3 = v.reshape(sh); return (X3 - 0.5 * np.einsum('abc,ai,bj,ck->ijk', Wv_ * X3, Ms, Ms, M3, optimize=True)).ravel()
        sol, info = gmres(LinearOperator((nz, nz), matvec=op, dtype=complex), Aj.ravel(), rtol=1e-8, restart=60, maxiter=400)
        Aj = sol.reshape(sh)
    A[j] = Aj; Bv[j] = vertex(j) * Aj
    if ts + 2 < lv[j] < L - 5:
        w_ = gr(j); tt.append(lv[j]); ss.append(np.einsum('ijk,i,j,k->', Aj, w_, w_, w_) / w_.sum() ** 3)
    if jj % 10 == 0: print('   слой %d/%d (t = %.2f)   %.0f с' % (jj, len(lay), lv[j], time.time() - T0), flush=True)
tt, ss = np.array(tt), np.array(ss)
best = None
for Om in np.linspace(3 * m - 0.3, 3 * m + 0.8, 2201):
    for sgn in (1, -1):
        A_ = np.c_[np.exp(1j * sgn * Om * tt), np.ones_like(tt)]; cf = np.linalg.lstsq(A_, ss, rcond=None)[0]; r_ = np.linalg.norm(A_ @ cf - ss) / np.linalg.norm(ss)
        if best is None or r_ < best[0]: best = (r_, Om, sgn)
np.save('baryon11_%s.npy' % VTX, np.c_[tt, ss.real, ss.imag])
if os.environ.get('DUMP'):   # амплитуды троек на части слоёв — для сверки с непрерывной волновой функцией
    keep = [j for j in lay if ts + 2 < lv[j] < L - 5][::3]
    np.savez('dump_%s.npz' % VTX, ts=np.array([lv[j] for j in keep]), **{'x%d' % k: x[Z[j]] for k, j in enumerate(keep)}, **{'a%d' % k: A[j] for k, j in enumerate(keep)})
print('ИТОГ %s: частота тройки %.4f (знак %+d, невязка %.3f), над 3m = %+.4f   %.0f с' % (VTX, best[1], best[2], best[0], best[1] - 3 * m, time.time() - T0), flush=True)

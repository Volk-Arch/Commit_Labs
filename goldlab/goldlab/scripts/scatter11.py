"""Трек 1+1, В7: рассеяние частица–частица. Две тяжёлые частицы (масса из порядка, k = 0) летят навстречу с импульсами ±p; между ними — отталкивание
обменом массивного бозона (масса μ — как бозон Швингера, §53): потенциал Юкавы 1+1 V(r) = g²e^{−μ|r|}/2μ (статический предел обмена суммой цепочек массы μ).
Вакуум частиц — из порядка (§57), вершина — на срезе с трапецией (§55.1). Читаем долю прошедших T(t) = Σ_{x₁ > x₂}|A|² / Σ|A|² после встречи (частицы различимы).
Эталон — та же пара в непрерывной среде (√(p₁² + m²) + √(p₂² + m²) + V) тем же источником и тем же чтением (scatter_emulate.py)."""
import os as _os, sys as _sys
_HERE = _os.path.dirname(_os.path.abspath(__file__)); _ROOT = _os.path.abspath(_os.path.join(_HERE, '..', '..'))
_sys.path[:0] = [_HERE, _ROOT]
import sys, os, math, time, numpy as np
sys.path.insert(0, _ROOT); sys.path.insert(0, _HERE)
from goldlab.world import regions as Wd
from scipy.linalg import solve_triangular
from scipy.sparse.linalg import LinearOperator, gmres
from goldlab.instruments.vacuum11 import wplus_order, counts
rho = float(os.environ.get('RHO', '8')); L = float(os.environ.get('LL', '16')); kap = 0.25; m = math.sqrt(kap * rho)
mu = float(os.environ.get('MU', '1.0')); g2 = float(os.environ.get('G2', '0.8')); PS = [float(v) for v in os.environ.get('PS', '0.6,0.9,1.2').split(',')]
D0 = float(os.environ.get('D0', '4')); WID = float(os.environ.get('WID', '2')); T0 = time.time()
X = Wd.gold11(rho, L).X; o = np.argsort(X[:, 0], kind='stable'); X = X[o]; t, x = X[:, 0], X[:, 1]; n = len(X)
dt_ = t[None, :] - t[:, None]; dx_ = x[None, :] - x[:, None]; C = (dt_ > 1e-12) & (dt_ ** 2 - dx_ ** 2 > 1e-12); del dt_, dx_
Phi = 0.5 * C.astype(float); K = solve_triangular(np.eye(n) + kap * Phi, Phi, lower=False, unit_diagonal=True)
os.environ.setdefault('OCOORD', '1'); os.environ.setdefault('OKFORM', '1'); os.environ.setdefault('SMTH', '1')
Wp = wplus_order(C, rho, m, 1.0, counts(C), K); fwd = t[None, :] > t[:, None] + 1e-12; Kp = -1j * Wp * fwd
lv, inv = np.unique(np.round(t, 9), return_inverse=True); dtl = np.gradient(lv); layers = [np.nonzero(inv == j)[0] for j in range(len(lv))]
ts = -L + 6; src = np.abs(t - ts) < 0.45
print('мир ρ=%g L=%g: %d событий, m = %.3f, обмен μ = %g, g² = %g (барьер g²/2μ = %.3f)   %.0f с' % (rho, L, n, m, mu, g2, g2 / (2 * mu), time.time() - T0), flush=True)
Vy = lambda r: g2 * np.exp(-mu * np.abs(r)) / (2 * mu)
RET = bool(os.environ.get('RET'))
if RET:   # запаздывающий обмен: сумма цепочек массы μ между событиями двух частиц, ½(запазд. + опережающий), по всем сравнимым парам (статический предел — Юкава)
    Kmu = solve_triangular(np.eye(n) + (mu * mu / rho) * Phi, Phi, lower=False, unit_diagonal=True); Gs = 0.5 * (Kmu + Kmu.T); del Kmu
    Wx = 4 * m * m * g2 * Gs / rho ** 2; del Gs
    print('   обмен — запаздывающий (сумма цепочек массы μ по сравнимым парам)', flush=True)
for p in PS:
    res = {}
    for on in (0, 1):
        f1 = np.where(src, np.exp(-((x + D0) / WID) ** 2 - 1j * p * x), 0); f2 = np.where(src, np.exp(-((x - D0) / WID) ** 2 + 1j * p * x), 0)
        A = np.zeros((n, n), complex); H = np.zeros((n, n), complex); TT = []
        for j, Zl in enumerate(layers):
            A[Zl] = Kp[:, Zl].T @ H; G = np.outer(f1[Zl], f2)
            if on and RET and lv[j] > ts + 0.5:
                G = G - 1j * Wx[Zl] * A[Zl]
            elif on and lv[j] > ts + 0.5:
                cc = 4 * m * m * Vy(x[Zl][:, None] - x[Zl][None, :]) / (rho * rho * dtl[j]); Ms = -1j * Wp[np.ix_(Zl, Zl)]; rhs = A[Zl][:, Zl].copy(); sh = rhs.shape
                op = lambda v: (v.reshape(sh) - 0.5 * (Ms.T @ (-1j * cc * v.reshape(sh)) @ Ms)).ravel()
                sol, info = gmres(LinearOperator((rhs.size, rhs.size), matvec=op, dtype=complex), rhs.ravel(), rtol=1e-9, restart=80, maxiter=300)
                Ab = A[Zl]; Ab[:, Zl] = sol.reshape(sh); A[Zl] = Ab; G[:, Zl] = G[:, Zl] - 1j * cc * A[Zl][:, Zl]
            if np.any(G): H[Zl] = G @ Kp
            if ts + 1 < lv[j] < L - 2:
                B = np.abs(A[Zl][:, Zl]) ** 2; xa = x[Zl]; ok = (np.abs(xa) < L - abs(lv[j]) - 1)
                Bo = B[np.ix_(ok, ok)]; X1, X2 = np.meshgrid(xa[ok], xa[ok], indexing='ij')
                if Bo.sum() > 0: TT.append((lv[j], Bo[X1 > X2].sum() / Bo.sum(), (Bo * X1).sum() / Bo.sum(), (Bo * X2).sum() / Bo.sum()))
        res[on] = np.array(TT)
    late = (res[1][:, 0] > float(os.environ.get('TR0', '0'))) & (res[1][:, 0] < float(os.environ.get('TR1', '4')))
    print('p = %.2f: прошедших T (поздние слои) = %.3f; без взаимодействия %.3f; центры в конце: x₁ = %+.2f, x₂ = %+.2f (без: %+.2f / %+.2f)   %.0f с' % (
        p, res[1][late, 1].mean(), res[0][late, 1].mean(), res[1][late, 2].mean(), res[1][late, 3].mean(), res[0][late, 2].mean(), res[0][late, 3].mean(), time.time() - T0), flush=True)
    np.save('scatter11_p%.2f.npy' % p, res[1])

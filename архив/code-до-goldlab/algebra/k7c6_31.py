"""К7в-6: вторая щель массы стенки на шести тонких осях — сколько видов частиц становятся лёгкими вместе; со «спариванием» осей в три комплексные плоскости
(инвариант Σ_j y²_{2j}y²_{2j+1}, малый ε) пятёрка должна расщепиться на 3 + 2 (журнал `track31-doc` §133). LOBPCG для H², тёплый старт от предыдущего M."""
import os, sys, time, numpy as np, scipy.sparse as sp, scipy.sparse.linalg as sla
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from k10_31 import thin_set
from k10b_31 import dirac
from k7a_31 import groups
if __name__ == '__main__':
    T0 = time.time(); eps = float(os.environ.get('EPS', '0.1')); nv = int(os.environ.get('NV', '64'))
    Ms = [float(x) for x in os.environ.get('MS', '10,11,12,13,14,15').split(',')]
    r, c, cp, I, w = thin_set(0.24); H0, G7, d = dirac(c, I, w, 1.0); Y = c[I]
    P = sum(Y[:, 2 * j] ** 2 * Y[:, 2 * j + 1] ** 2 for j in range(3)); P = P - P.mean()
    Vp = (sp.kron(sp.diags(P), sp.identity(d)) @ G7).tocsr()
    X = (lambda rs: rs.normal(size=(H0.shape[0], nv)) + 1j * rs.normal(size=(H0.shape[0], nv)))(np.random.default_rng(7))
    wf = os.environ.get('WARM')                                                     # тёплый старт с диска (векторы прошлого прогона)
    if wf and os.path.exists(wf):
        Xw = np.load(wf); X[:, :min(nv, Xw.shape[1])] = Xw[:, :min(nv, Xw.shape[1])]
    for M in Ms:
        H = (H0 - M * G7 - eps * Vp).tocsr(); N = H.shape[0]; dg = np.asarray(abs(H).power(2).sum(1)).ravel()
        A = sla.LinearOperator((N, N), matvec=lambda x: H @ (H @ x), dtype=complex); Mp = sla.LinearOperator((N, N), matvec=lambda x: x / (dg + 0.05), dtype=complex)
        lam, X = sla.lobpcg(A, X, M=Mp, largest=False, tol=1e-7, maxiter=int(os.environ.get('ITER', '1500')), verbosityLevel=0)
        a = np.sort(np.sqrt(np.clip(lam, 0, None)))[:nv - 8]
        if wf: np.save(wf, X)
        print('К7в-6. ε = %.2f, M = %.3f: группы |λ| × кратность: %s   %.0f с' % (eps, M, ', '.join('%.4f×%d' % g for g in groups(a, 3e-3)), time.time() - T0), flush=True)

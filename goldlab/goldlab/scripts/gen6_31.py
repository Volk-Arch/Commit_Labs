"""К7а-6: спектр тонкого Дирака на шести осях в M* = 4.7653 — 48 низших мод (LOBPCG для H²), группы и кратности (журнал `track31-doc` §131)."""
import os, sys, time, numpy as np, scipy.sparse.linalg as sla
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from k10_31 import thin_set
from k10b_31 import dirac
from k7a_31 import groups
if __name__ == '__main__':
    T0 = time.time(); Ms = float(os.environ.get('MSTAR', '4.7653')); nv = int(os.environ.get('NV', '56'))
    r, c, cp, I, w = thin_set(0.24); H0, G7, d = dirac(c, I, w, 1.0); H = (H0 - Ms * G7).tocsr(); N = H.shape[0]; dg = np.asarray(abs(H).power(2).sum(1)).ravel()
    A = sla.LinearOperator((N, N), matvec=lambda x: H @ (H @ x), dtype=complex); Mp = sla.LinearOperator((N, N), matvec=lambda x: x / (dg + 0.05), dtype=complex)
    X = (lambda rs: rs.normal(size=(N, nv)) + 1j * rs.normal(size=(N, nv)))(np.random.default_rng(7))
    lam, V = sla.lobpcg(A, X, M=Mp, largest=False, tol=1e-8, maxiter=int(os.environ.get('ITER', '3000')), verbosityLevel=0)
    a = np.sort(np.sqrt(np.clip(lam, 0, None)))[:nv - 6]
    print('К7а-6. k = 6, M* = %.4f: группы |λ| × кратность (низшие %d): %s   %.0f с' % (Ms, len(a), ', '.join('%.4f×%d' % g for g in groups(a, 3e-3)), time.time() - T0), flush=True)

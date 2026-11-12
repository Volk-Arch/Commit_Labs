"""К2г: шесть тонких осей целиком (золотой алфавит, 5917 меток × 8) — Вильсон + масса стенки, LOBPCG для H² (журнал `track31-doc` §117).
Масса — постоянная (MASS=постоянная) или профиль окна; MU — величина. Вопрос: ровно ли 8 лёгких мод (4 ⊕ 4̄ — одно поколение) и щель."""
import os, sys, time, numpy as np, scipy.sparse as sp, scipy.sparse.linalg as sla
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from k10_31 import thin_set
from k10b_31 import dirac
if __name__ == '__main__':
    T0 = time.time(); mu = float(os.environ.get('MU', '4.75'))
    r, c, cp, I, w = thin_set(0.24); H0, G7, d = dirac(c, I, w, 1.0); n = len(I)
    prof = (1 - (cp[I] ** 2).sum(1) / r ** 2) if os.environ.get('MASS', 'постоянная') == 'профиль' else np.ones(n); P = sp.kron(sp.diags(prof), sp.identity(d), format='csr') @ G7
    H = (H0 - mu * P).tocsc(); print('К2г. матрица %d × %d, ненулевых %d   %.0f с' % (H.shape[0], H.shape[1], H.nnz, time.time() - T0), flush=True)
    # без разложения (заполнение 6D-графа съедает память): LOBPCG для H² с предобуславливателем Якоби
    Hc = H.tocsr(); N = Hc.shape[0]; dg = np.asarray(abs(Hc).power(2).sum(1)).ravel()
    A = sla.LinearOperator((N, N), matvec=lambda x: Hc @ (Hc @ x), dtype=complex)
    Mp = sla.LinearOperator((N, N), matvec=lambda x: x / (dg + 0.05), dtype=complex)
    rs = np.random.default_rng(3); X = rs.normal(size=(N, 20)) + 1j * rs.normal(size=(N, 20))
    lam, vecs = sla.lobpcg(A, X, M=Mp, largest=False, tol=1e-7, maxiter=int(os.environ.get('ITER', '1500')), verbosityLevel=0)
    a = np.sort(np.sqrt(np.clip(lam, 0, None))); light = int((a < 0.1).sum())
    print('К2г. шесть тонких осей, масса — ' + os.environ.get('MASS', 'постоянная') + ', μ = %.2f: низшие |λ| %s; лёгких (< 0.1) — %d (ожидание 4 ⊕ 4̄ = 8); щель до следующих ×%.0f   %.0f с'
          % (mu, ' '.join('%.4f' % x for x in a[:14]), light, a[light] / max(a[light - 1], 1e-12) if 0 < light < len(a) else float('nan'), time.time() - T0), flush=True)

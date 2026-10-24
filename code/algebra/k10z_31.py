"""К2е: масса стенки — та, при которой поколение точно безмассово (журнал `track31-doc` §123).
У доменной стенки на конечном тонком слое остаточная масса лёгкой группы λ(M) колеблется с M и переходит через нуль в одной точке M* (при прочих M — остаётся 0.01–0.2 в единицах мира, т.е.
10¹⁵–10¹⁷ ГэВ). Масса поколения до ломки SU(2)_L × SU(2)_R и SU(4) обязана быть нулём (её дают только поля Хиггса) ⇒ мир стоит в M*. Считаем M*: k = 2, 4 — точно (полная диагонализация,
минимум |λ_d|); k = 6 (47 336 строк) — LOBPCG для H², затем знаковая масса из отношения Рэлея на лёгком подпространстве и шаг Ньютона: M* = M₀ + λ/⟨Γ₇⟩."""
import os, sys, time, numpy as np, scipy.linalg as la, scipy.sparse as sp, scipy.sparse.linalg as sla
from scipy.optimize import minimize_scalar
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from k10k_util import dense_dirac
from k10_31 import thin_set
from k10b_31 import dirac
from b3_31 import numbers

def mstar_dense(k, r):
    c, cp = numbers(-r, r, -r, r); o = np.argsort(c); c, cp = c[o], cp[o]; m = len(c)
    I = np.indices((m,) * k).reshape(k, -1).T; Q = (cp[I] ** 2).sum(1); ok = Q < r * r; I = I[ok]; w = (r * r - Q[ok]) ** 2; w = w / w.sum()
    H0, Gk, d = dense_dirac(c, I, w, k, 1.0); f = lambda M: np.sort(np.abs(la.eigvalsh(H0 - M * Gk)))[d - 1]
    grid = np.arange(0.05, 5.0, 0.05); vals = np.array([f(M) for M in grid]); zs = []
    for i in range(1, len(grid) - 1):
        if vals[i] <= vals[i - 1] and vals[i] <= vals[i + 1] and vals[i] < 0.1:
            res = minimize_scalar(f, bracket=(grid[i - 1], grid[i], grid[i + 1]), tol=1e-12)
            if res.fun < 1e-6: zs.append((res.x, res.fun, np.sort(np.abs(la.eigvalsh(H0 - res.x * Gk)))[d]))
    return zs, len(I), d

def light6(M, X0=None, it=2500, tol=1e-9):
    r, c, cp, I, w = thin_set(0.24); H0, G7, d = dirac(c, I, w, 1.0); H = (H0 - M * G7).tocsr(); N = H.shape[0]
    dg = np.asarray(abs(H).power(2).sum(1)).ravel()
    A = sla.LinearOperator((N, N), matvec=lambda x: H @ (H @ x), dtype=complex); Mp = sla.LinearOperator((N, N), matvec=lambda x: x / (dg + 0.05), dtype=complex)
    X = X0 if X0 is not None else (lambda rs: rs.normal(size=(N, 16)) + 1j * rs.normal(size=(N, 16)))(np.random.default_rng(5))
    lam, V = sla.lobpcg(A, X, M=Mp, largest=False, tol=tol, maxiter=it, verbosityLevel=0)
    o = np.argsort(lam); lam, V = lam[o], V[:, o]; Vl = V[:, :8]; Vl, _ = np.linalg.qr(Vl)
    h = Vl.conj().T @ (H @ Vl); g = Vl.conj().T @ (G7 @ Vl); ev, U = np.linalg.eigh((h + h.conj().T) / 2); pg = np.real(np.einsum('ik,ij,jk->k', U.conj(), g, U))
    return ev, pg, np.sqrt(np.clip(lam, 0, None)), V

if __name__ == '__main__':
    T0 = time.time(); r = 1.7654                                                                # r при измеренной плотности ρ* = 0.24 (вариант D, золотой алфавит)
    for k in ([2, 4] if os.environ.get('DENSE', '1') == '1' else []):
        zs, n, d = mstar_dense(k, r)
        print('К2е-%d. k = %d (меток %d, d = %d), r = %.4f: точная безмассовость поколения при M* = %s   %.0f с'
              % (k, k, n, d, r, '; '.join('%.6f (|λ| %.0e, следующая %.3f)' % z for z in zs), time.time() - T0), flush=True)
    if os.environ.get('K6', '1') == '1':
        M0 = float(os.environ.get('M0', '4.70')); X = None; hist = []
        for step in range(int(os.environ.get('NEWTON', '3'))):
            ev, pg, a, V = light6(M0, X); X = V; dM = float(np.mean(ev / pg)); hist.append((M0, dM, a[8]))
            print('К2е-6. k = 6, M = %.5f: знаковые массы лёгкой восьмёрки %s; ⟨Γ₇⟩ у них %s (4 и 4̄ — противоположные); девятая |λ| = %.3f; шаг Ньютона %+.5f   %.0f с'
                  % (M0, ' '.join('%+.5f' % x for x in ev), ' '.join('%+.2f' % x for x in pg), a[8], dM, time.time() - T0), flush=True)
            M0 = M0 + dM
        print('К2е-6-итог. k = 6: M* ≈ %.4f' % M0, flush=True)

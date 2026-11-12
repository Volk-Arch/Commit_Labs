"""К7в-6 (уточнение): точки M, где моды тонкого Дирака на шести осях точно безмассовы — обобщённая задача H₀v = M·Γ₇v в подпространстве низших мод (тёплые векторы
прогона `k7c6_31`), затем проверка невязкой полного оператора (журнал `track31-doc` §133)."""
import os, sys, time, numpy as np, scipy.linalg as la, scipy.sparse as sp
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from k10_31 import thin_set
from k10b_31 import dirac
from k7a_31 import groups
if __name__ == '__main__':
    T0 = time.time(); eps = float(os.environ.get('EPS', '0'))
    r, c, cp, I, w = thin_set(0.24); H0, G7, d = dirac(c, I, w, 1.0); Y = c[I]
    P = sum(Y[:, 2 * j] ** 2 * Y[:, 2 * j + 1] ** 2 for j in range(3)); P = P - P.mean(); Vp = (sp.kron(sp.diags(P), sp.identity(d)) @ G7).tocsr()
    Hb = (H0 - eps * Vp).tocsr()
    X = np.load(os.environ.get('WARM', '/home/claude/goldlab/work/k7c6_X0.npy')); Q, _ = np.linalg.qr(X)
    A = Q.conj().T @ (Hb @ Q); B = Q.conj().T @ (G7 @ Q); A = (A + A.conj().T) / 2; B = (B + B.conj().T) / 2
    mu, U = la.eig(A, B); ok = np.abs(mu.imag) < 1e-6 * (1 + np.abs(mu.real)); mu = mu.real[ok]; U = U[:, ok]
    lo, hi = float(os.environ.get('MLO', '10.5')), float(os.environ.get('MHI', '13'))
    sel = (mu > lo) & (mu < hi); mu, U = mu[sel], U[:, sel]; o = np.argsort(mu); mu, U = mu[o], U[:, o]
    res = []
    for k in range(len(mu)):
        v = Q @ U[:, k]; v /= np.linalg.norm(v); rv = Hb @ v - mu[k] * (G7 @ v); res.append(np.linalg.norm(rv))
    print('К7в-6м. ε = %.2f: точки M (H₀v = MΓ₇v) в [%.1f, %.1f] и невязка: %s   %.0f с' % (eps, lo, hi, '; '.join('%.4f (%.1e)' % (m_, r_) for m_, r_ in zip(mu, res)), time.time() - T0), flush=True)
    g = groups(np.array(mu), 2e-4); print('К7в-6м. группы точек M × кратность: %s' % ', '.join('%.4f×%d' % gg for gg in g), flush=True)

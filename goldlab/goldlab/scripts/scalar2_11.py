"""СКАЛЯР С ДВУМЯ СОРТАМИ ОСТАНОВОК (журнал §572). K = Φ(I + WΦ)⁻¹, Φ = ½C, W — веса остановок на событиях. Масса — подгонкой K ≈ ½J0(mτ) на сравнимых парах.
(а) остановки на всех событиях с весом w: m² = wρ? (б) два сорта остановок на двух непересекающихся золотых подмножествах — складываются m² или перемножаются?
Запуск: python scalar2_11.py (~1 мин)."""
import sys, math, numpy as np
sys.path.insert(0, __import__('os').path.join(__import__('os').path.dirname(__import__('os').path.abspath(__file__)), '..', '..'))
from scipy.special import j0
from scipy.optimize import minimize_scalar
from goldlab.world import stream as WS
from goldlab.world.core import crystal, r_for_density
tau = (1 + 5 ** .5) / 2
h = 14.0; rho = 4.0; r = r_for_density(rho, 2)
X, S = crystal([(-h, h)] * 2, r, shadow=True); k = np.abs(X[:, 0]) + np.abs(X[:, 1]) < h; X, S = X[k], S[k]; o = np.argsort(X[:, 0]); X, S = X[o], S[o]
n = len(X); C = WS.prec(X, X).astype(float); Phi = 0.5 * C; print('событий', n, 'ρ = %.3f' % (n / (2 * h * h)))
sh = np.hypot(S[:, 0], S[:, 1]); i0 = np.argmin(np.abs(X[:, 0] + h + 1) + np.abs(X[:, 1]))     # источник у низа
d = X - X[i0]; t2 = d[:, 0] ** 2 - d[:, 1] ** 2; fut = (d[:, 0] > 0) & (t2 > 0); tt = np.sqrt(np.where(fut, t2, 0)); sel = fut & (tt > 3) & (tt < 2 * h - 4)
def mass(W):
    K = np.linalg.solve(np.eye(n) + Phi @ np.diag(W), Phi[:, :]).T if False else None
    row = np.zeros(n); row[i0] = 1.0
    # K = Φ(I + WΦ)⁻¹ ⇒ строка источника: k = e_i0 Φ (I + WΦ)⁻¹ ⇒ k (I + WΦ) = e_i0 Φ
    b = Phi[i0]; A = (np.eye(n) + np.diag(W) @ Phi); kk = np.linalg.solve(A.T, b)
    f = lambda m: ((kk[sel] - 0.5 * j0(m * tt[sel])) ** 2).sum()
    best = min((minimize_scalar(f, bounds=(lo, lo + 0.25), method='bounded') for lo in np.arange(0.0, 2.0, 0.25)), key=lambda r: r.fun)
    return best.x
for w in (0.01, 0.04, 0.09):
    m = mass(np.full(n, w)); print('(а) все события, w = %.2f: m² = %.4f, wρ = %.4f' % (w, m * m, w * n / (2 * h * h)))
A = sh < r / tau ** 2; B = (sh > r / tau ** 2) & (sh < r / tau); fA, fB = A.mean(), B.mean(); print('доли подмножеств A, B: %.3f, %.3f' % (fA, fB))
wA, wB = 0.16, 0.09; ra = n / (2 * h * h)
mA = mass(np.where(A, wA, 0.0)); mB = mass(np.where(B, wB, 0.0)); mAB = mass(np.where(A, wA, 0.0) + np.where(B, wB, 0.0))
print('(б) только A: m² = %.4f (w·ρ_A = %.4f); только B: m² = %.4f (%.4f); оба: m² = %.4f; сумма %.4f; произведение m_A·m_B = %.4f' % (mA ** 2, wA * fA * ra, mB ** 2, wB * fB * ra, mAB ** 2, mA ** 2 + mB ** 2, mA * mB))

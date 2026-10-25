"""К7к: комплексная структура J как магнитный поток в тонких плоскостях (журнал `track31-doc` §140). Тонкий Дирак с Вильсоном и массой стенки, фазы Пайерлса
в симметричной калибровке A = (B_j/2)(−y, x) в каждой плоскости (x, y) = (y_{2j}, y_{2j+1}) — поток сохраняет повороты на 90°. Вопросы: (1) сколько точно безмассовых состояний
и при какой массе стенки — растёт ли число с потоком (индекс: N квантов ⇒ N нулевых мод); (2) где они сидят в плоскости и как перекрываются.
Счёт плотный: k = 2 (одна плоскость) и k = 4 (две плоскости)."""
import os, sys, time, numpy as np, scipy.linalg as la
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from b3_31 import numbers
from worldgen31 import gammas
from k10b_31 import edges
from k7a_31 import groups
def world(k, r=1.7654):
    c, cp = numbers(-r, r, -r, r); o = np.argsort(c); c, cp = c[o], cp[o]; m = len(c)
    I = np.indices((m,) * k).reshape(k, -1).T; Q = (cp[I] ** 2).sum(1); ok = Q < r * r; I = I[ok]; w = (r * r - Q[ok]) ** 2; return c, I, w / w.sum()
def flux_dirac(c, I, w, k, B, wilson=1.0):
    G, _ = gammas(k); G = [np.array(g, complex) for g in G]; d = G[0].shape[0]; n = len(I)
    gk = np.eye(d, dtype=complex)
    for g in G: gk = gk @ g
    gk = gk / np.sqrt((gk @ gk)[0, 0])
    if np.abs(gk - gk.conj().T).max() > 1e-9: gk = 1j * gk
    Y = c[I]; E = edges(c, I); sq = np.sqrt(w); H = np.zeros((n * d, n * d), complex)
    for i, j, ax, h in E:
        p = ax // 2; x0, y0, x1, y1 = Y[i, 2*p], Y[i, 2*p+1], Y[j, 2*p], Y[j, 2*p+1]
        U = np.exp(1j * 0.5 * B[p] * (x0 * y1 - y0 * x1))                                    # ∫A·dl по отрезку i → j
        kap = 0.5 * (w[i] + w[j]) / h / (sq[i] * sq[j]); blk = 1j * kap * G[ax] * 0.5
        H[i*d:(i+1)*d, j*d:(j+1)*d] += blk * U; H[j*d:(j+1)*d, i*d:(i+1)*d] -= blk * np.conj(U)
        if wilson:
            kap2 = wilson * 0.5 * (w[i] + w[j]) / h ** 2
            H[i*d:(i+1)*d, i*d:(i+1)*d] += kap2 / w[i] * gk; H[j*d:(j+1)*d, j*d:(j+1)*d] += kap2 / w[j] * gk
            H[i*d:(i+1)*d, j*d:(j+1)*d] -= kap2 / (sq[i] * sq[j]) * gk * U; H[j*d:(j+1)*d, i*d:(i+1)*d] -= kap2 / (sq[i] * sq[j]) * gk * np.conj(U)
    H = 0.5 * (H + H.conj().T); return H, np.kron(np.eye(n), gk), d
def zero_points(H0, Gk, Ms, tol):
    low = np.array([np.sort(np.abs(la.eigvalsh(H0 - M * Gk)))[:24] for M in Ms]); out = []
    for q in range(1, len(Ms) - 1):
        if low[q, 0] < low[q-1, 0] and low[q, 0] <= low[q+1, 0]:
            f = lambda M: np.sort(np.abs(la.eigvalsh(H0 - M * Gk)))[0]
            import scipy.optimize as so
            rr = so.minimize_scalar(f, bounds=(Ms[q-1], Ms[q+1]), method='bounded', options={'xatol': 1e-6})
            a = np.sort(np.abs(la.eigvalsh(H0 - rr.x * Gk)))[:24]; out.append((rr.x, a[0], int((a < tol).sum()), a))
    return out
if __name__ == '__main__':
    T0 = time.time(); k = int(os.environ.get('K', '2'))
    c, I, w = world(k); n = len(I); Y = c[I]
    area = 0.0
    print('k = %d: меток %d; значения оси %s' % (k, n, np.round(c, 3).tolist()), flush=True)
    for Bv in [float(x) for x in os.environ.get('BS', '0,0.5,1,1.5,2,3').split(',')]:
        sgn = [float(x) for x in os.environ.get('SGN', '1,1,1').split(',')]
        B = [Bv * sgn[p] for p in range(k // 2)]
        H0, Gk, d = flux_dirac(c, I, w, k, B)
        Ms = np.arange(0.0, float(os.environ.get('MMAX', '14')), float(os.environ.get('DM', '0.25')))
        zp = zero_points(H0, Gk, Ms, 1e-3)
        print('B = %.2f (знаки %s): нуль-точки M (|λ| мин, мод с |λ| < 1e-3): %s   %.0f с' % (Bv, sgn[:k//2], '; '.join('%.4f (%.1e, %d)' % (a, b, cc) for a, b, cc, _ in zp), time.time() - T0), flush=True)

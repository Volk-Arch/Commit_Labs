"""К7г: глубина ямок и M (журнал `track31-doc` §157). (1) Два лица меток ямок: тень (положение в окне q = Q/r², вес w) и значение (тонкие координаты y) — что делает ямку ямкой.
(2) Задают ли ямки сами нуль-точки массы стенки: оператор H₀ (Вильсон, без спаривания) обрезается на метки ямки (центральная W = 8.3, боковые W = 9.1 по группам, все вместе,
с соседями); нуль-точки обрезанного H(M) = H₀ − M·Γ₇ — вещественные собственные числа Γ₇H₀|ямка. Сравнение с полными: одно поколение M₁* ≈ 4.69–4.77, тройка M₂* ≈ 11.72."""
import os, sys, time, numpy as np, scipy.linalg as la, scipy.sparse as sp
_D = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, _D); T0 = time.time()
src = open(os.path.join(_D, 'sec6_31.py'), encoding='utf-8').read().split('# нуль тройки')[0]
src = src.split('H0, G7, d = dirac(c, I, w, 1.0)')[0] + 'H0, G7, d = dirac(c, I, w, 1.0)\n'
exec(src)
Y = c[I]; n = len(I); Qn = (cp[I] ** 2).sum(1) / r ** 2; wn = w / w.max(); Hc = H0.tocsr(); g7 = G7[:d, :d].toarray()
Wl = np.array([np.real(np.trace(g7 @ Hc[i*d:(i+1)*d, i*d:(i+1)*d].toarray())) / d for i in range(n)]); Wr = np.round(Wl, 1)
yp = np.stack([Y[:, 2*j] ** 2 + Y[:, 2*j+1] ** 2 for j in range(3)], 1)
print('метки ямок — два лица:', flush=True)
for wv in (8.3, 9.1, 9.4, 9.5, 12.7, 12.9):
    s_ = Wr == wv
    if s_.any():
        print('  W = %.1f (%d): тень — q от %.3f до %.3f, w/w_max %.4f…%.4f; значение — |y| по осям: %s; y² по плоскостям (средн.) %s'
              % (wv, s_.sum(), Qn[s_].min(), Qn[s_].max(), wn[s_].min(), wn[s_].max(), sorted(set(np.round(np.abs(Y[s_]).ravel(), 3)))[:6], ' / '.join('%.2f' % x for x in yp[s_].mean(0))), flush=True)
print('  все значения тонкой координаты c: %s; их тени cp: %s; r = %.3f' % (np.round(c, 3), np.round(cp, 3), r), flush=True)
def cross(lab, nm):
    idx = (lab[:, None] * d + np.arange(d)[None, :]).ravel(); Hs = Hc[idx][:, idx].toarray(); G = np.kron(np.eye(len(lab)), g7)
    ev = la.eigvals(G @ Hs); re_ = np.sort(ev[np.abs(ev.imag) < 1e-6].real); re_ = re_[(re_ > 0) & (re_ < 25)]
    vals, cnts = np.unique(np.round(re_, 3), return_counts=True)
    print('  %-34s (%4d меток): нуль-точки M на (0, 25): %s' % (nm, len(lab), '  '.join('%.3f×%d' % (v, k) for v, k in zip(vals, cnts))[:400]), flush=True)
cen = np.where(Wr == 8.3)[0]; side = np.where(Wr == 9.1)[0]; grp = [side[np.argmin(yp[side], 1) == j] for j in range(3)]
print('нуль-точки массы стенки у оператора, обрезанного на ямки (полные: одно поколение ≈ 4.7, тройка 11.72):', flush=True)
cross(cen, 'центральная ямка W = 8.3')
for j in range(3): cross(grp[j], 'боковая ямка плоскости %d' % j)
cross(side, 'три боковые вместе'); cross(np.concatenate([cen, side]), 'все четыре ямки')
# ямки + ближайшие соседи по графу оператора — точно через дополнение Шура на ямки (соседи исключены разреженным LU), скан по M; включается SCHUR=1 (~15 мин)
if os.environ.get('SCHUR'):
    from scipy.sparse.linalg import splu
    pk = np.concatenate([cen, side]); B_ = abs(Hc).tocsr(); rr, cc = B_.nonzero(); lr, lc = rr // d, cc // d; m_ = lr != lc
    adj = sp.csr_matrix((np.ones(m_.sum()), (lr[m_], lc[m_])), shape=(n, n)); nbo = np.setdiff1d(np.unique(adj[pk].nonzero()[1]), pk)
    ip = (pk[:, None] * d + np.arange(d)[None, :]).ravel(); io = (nbo[:, None] * d + np.arange(d)[None, :]).ravel()
    App = Hc[ip][:, ip].toarray(); Bpo = Hc[ip][:, io].tocsc(); Coo = Hc[io][:, io].tocsc()
    Gp = np.kron(np.eye(len(pk)), g7); Go = sp.kron(sp.identity(len(nbo)), sp.csr_matrix(g7)).tocsc(); Ms = np.arange(2.0, 14.0, 0.1); out = []
    for M in Ms:
        X = splu((Coo - M * Go).tocsc()).solve(Bpo.conj().T.toarray()); S = App - M * Gp - Bpo @ X; out.append(np.abs(la.eigvalsh(0.5 * (S + S.conj().T))).min())
    out = np.array(out); mins = [i for i in range(1, len(Ms) - 1) if out[i] < out[i-1] and out[i] < out[i+1]]
    print('ямки (%d) + соседи (%d), точно по Шуру: минимумы наименьшего |λ| по M: %s' % (len(pk), len(nbo), '  '.join('M=%.1f (%.1e)' % (Ms[i], out[i]) for i in mins)), flush=True)
print('К7г-итог. готово   %.0f с' % (time.time() - T0))

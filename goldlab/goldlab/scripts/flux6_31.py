"""К7к-6: поток J в трёх тонких плоскостях на шести осях — все нуль-точки массы стенки сразу (журнал `track31-doc` §140).
Нуль-точки H(M) = H₀ − M·Γ₇ — это вещественные собственные числа M пучка H₀v = M·Γ₇v, то есть собственные числа Γ₇H₀ (Γ₇² = 1); в каждом из 64 секторов зарядов поворотов
(поток в симметричной калибровке повороты сохраняет) — одна плотная задача. Поток B_j в плоскости j (фазы Пайерлса, A = (B_j/2)(−y, x)), знаки — ориентации J.
Печать: нуль-точки в окнах около одного поколения (M₁*) и тройки (M₂*) с кратностями и составом по видам (плоскость, вдоль которой рябь)."""
import os, sys, time, numpy as np, scipy.linalg as la, scipy.sparse as sp
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from k10b_31 import edges as _edges
from worldgen31 import gammas as _gammas
def dirac_flux(c, I, w, wilson, B):
    G, _ = _gammas(6); G = [np.array(g, complex) for g in G]; n = len(I); d = G[0].shape[0]
    g7 = np.eye(d, dtype=complex)
    for g in G: g7 = g7 @ g
    g7 = g7 * (1j ** 3); g7 = g7 / np.sqrt(np.abs((g7 @ g7)[0, 0]))
    E = _edges(c, I); sq = np.sqrt(w); Y = c[I]; R, C, V = [], [], []
    bi, bj = np.meshgrid(np.arange(d), np.arange(d), indexing='ij'); bi, bj = bi.ravel(), bj.ravel()
    def put(a_, b_, blk): R.append(a_ * d + bi); C.append(b_ * d + bj); V.append(blk.ravel())
    for i, j, ax, h in E:
        p = ax // 2; U = np.exp(0.5j * B[p] * (Y[i, 2*p] * Y[j, 2*p+1] - Y[i, 2*p+1] * Y[j, 2*p]))
        kap = 0.5 * (w[i] + w[j]) / h / (sq[i] * sq[j]); blk = 1j * kap * G[ax] * 0.5
        put(i, j, blk * U); put(j, i, -blk * np.conj(U))
        kap2 = wilson * 0.5 * (w[i] + w[j]) / h ** 2
        put(i, i, kap2 / w[i] * g7); put(j, j, kap2 / w[j] * g7); put(i, j, -kap2 / (sq[i] * sq[j]) * g7 * U); put(j, i, -kap2 / (sq[i] * sq[j]) * g7 * np.conj(U))
    H = sp.coo_matrix((np.concatenate(V), (np.concatenate(R), np.concatenate(C))), shape=(n * d, n * d)).tocsr(); H = 0.5 * (H + H.conj().T)
    return H, sp.kron(sp.identity(n, format='csr'), sp.csr_matrix(g7), format='csr'), d
BFL = [float(x) for x in os.environ.get('B', '0,0,0').split(',')]
_src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'sec6_31.py')).read().split('# нуль тройки')[0]
_src = _src.replace('H0, G7, d = dirac(c, I, w, 1.0)', 'H0, G7, d = dirac_flux(c, I, w, 1.0, BFL)')
exec(_src)
# нуль-точки по секторам
cross = []
for kk, (h0, g7, vp) in blk.items():
    A = g7 @ (h0 - eb * vp); ev = la.eigvals(A)
    for e in ev:
        if abs(e.imag) < 1e-7 * max(1, abs(e.real)) and 0 < e.real < 14: cross.append((e.real, kk))
cross.sort()
def species(kk):
    s = [j for j in range(3) if kk[j] in (3, 5)]
    return 'вид%d' % s[0] if len(s) == 1 else ('одиночка/двойка' if len(s) == 0 else 'смеш%s' % s)
def clusters(lo, hi, tol=2e-4):
    sel = [(m_, kk) for m_, kk in cross if lo <= m_ <= hi]; out = []
    for m_, kk in sel:
        if out and m_ - out[-1][0][-1] < tol: out[-1][0].append(m_); out[-1][1].append(kk)
        else: out.append(([m_], [kk]))
    return [(np.mean(a), len(a), b) for a, b in out]
print('B = %s: всего нуль-точек на (0, 14): %d   %.0f с' % (BFL, len(cross), time.time() - T0), flush=True)
for nm, lo, hi in (('около одного поколения', 4.0, 5.6), ('около тройки', 11.3, 12.2)):
    cl = clusters(lo, hi)
    txt = []
    for m_, cnt, kks in cl:
        sp_ = {}
        for kk in kks: sp_[species(kk)] = sp_.get(species(kk), 0) + 1
        txt.append('%.4f×%d %s' % (m_, cnt, dict(sorted(sp_.items()))))
    print('  %s: %s' % (nm, '; '.join(txt)), flush=True)
print('К7к-6-итог. B = %s   %.0f с' % (BFL, time.time() - T0))

"""Д1/Т1: лестница поколений на периодическом куске D + 6 (D = DTH толстых осей, 1…4) — без края, состояние k = 0 точное (журнал `track31-doc` §276; к §272, §275).
Толстая часть — периодический аппроксимант 3D-среза (как `checks/dirac3p_31`, другая сессия): τ → p/q, точки a + b·p/q с тенью a − b·q/p, период L = q + p²/q, тень в шаре R
(тот же радиус, что у тонкого окна, как в моделях 1 + 6, 2 + 6). Тонкий мир события — метки с |y′|² < R² − |x′|²; перенос по событиям — семейства и перекрытия O (`transport_31`, NLEV = 1).
Спинор 8 ⊗ 2^⌊D/2⌋, толстые Γ₇ ⊗ γ_μ (γ — Клиффорд D осей; D = 4 — спинор 32, наш мир); нить оси μ для оболочки s — события ряда, мир которых содержит s, замкнутая (периодический синк по номеру).
Низшие моды |E| (без края — ветвь k = 0); масса слоя k — первый порядок спаривания C = U ⊗ X на них (X — из произведений γ, C Γ* C† = +Γ для всех); правила глубины: шар и раздельно. Сравнение с оценкой §272 (D = 3: ×343, ×190 / ×39, ×97)."""
import os, sys, time, itertools, math, numpy as np, scipy.linalg as la, scipy.sparse as sp, scipy.sparse.linalg as sla
_D = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, _D); T0 = time.time()
os.environ['NLEV'] = '1'
src = open(os.path.join(_D, 'transport_31.py'), encoding='utf-8').read(); src = src[:src.index('# цепочка событий')]
g = {'__file__': os.path.join(_D, 'transport_31.py'), '__name__': 'tr'}; exec(compile(src, 'transport_31.py', 'exec'), g)
WS, O, sh, edges, NW, R0, R2, TAU, y2, G = (g[k] for k in ('WS', 'O', 'sh', 'edges', 'NW', 'R0', 'R2', 'TAU', 'y2', 'G'))
p, q = [int(x) for x in os.environ.get('PQ', '5/3').split('/')]; Lp = q + p * p / q; NE = int(os.environ.get('NEIG', '32'))
ax = sorted(set((round(a + b * p / q, 9), round(a - b * q / p, 9)) for a in range(-6 * int(Lp) - 10, 6 * int(Lp) + 10) for b in range(-6 * int(Lp) - 10, 6 * int(Lp) + 10)
                if 0 <= a + b * p / q < Lp - 1e-9 and abs(a - b * q / p) < R0))
x1 = np.array([v[0] for v in ax]); s1 = np.array([v[1] for v in ax])
DT = int(os.environ.get('DTH', '3')); I3 = np.array(np.meshgrid(*[np.arange(len(ax))] * DT, indexing='ij')).reshape(DT, -1).T; S2 = (s1[I3] ** 2).sum(1); keep = S2 < R2; I3, S2 = I3[keep], S2[keep]; X = x1[I3]; n = len(X)
wid = np.array([max(i for i in range(NW) if edges[i] < R2 - r) for r in S2]); d = 8
sys.path.insert(0, os.path.join(_D, '..', '..')); from goldlab.lab.core import gammas
GT = gammas(DT) if DT > 1 else [np.ones((1, 1), complex)]; dt = GT[0].shape[0]; dd = d * dt; N = dd * n
print('D = %d, аппроксимант %d/%d: период %.3f, точек на оси %d, событий %d, состояний %d; доли глубоких 1–3 (шар тени): %s   %.0f с' %
      (DT, p, q, Lp, len(ax), n, N, ' '.join('%.3f' % (S2 < R2 * TAU ** (-2 * k)).mean() for k in (1, 2, 3)), time.time() - T0), flush=True)
Sg = [np.array(m, complex) for m in ([[0, 1], [1, 0]], [[0, -1j], [1j, 0]], [[1, 0], [0, -1]])]
def Dper(M):
    dd_ = np.arange(M)[:, None] - np.arange(M)[None, :]; D = np.zeros((M, M)); off = dd_ != 0
    D[off] = (np.pi / M) * (-1.0) ** dd_[off] / (np.sin(np.pi * dd_[off] / M) if M % 2 else np.tan(np.pi * dd_[off] / M)); return D
Ah = []                                                                                   # H = Σ_μ A_μ ⊗ γ_μ, A_μ — блоки 8 × 8 на событиях (память — без спинора толстых)
for mu in range(DT):
    oth = [a for a in range(DT) if a != mu]; rows = {}; blocks = {}
    for i in range(n): rows.setdefault(tuple(I3[i, oth]), []).append(i)
    for idx in rows.values():
        idx = sorted(idx, key=lambda i: X[i, mu])
        for s in range(NW):
            thr = [i for i in idx if wid[i] >= s]
            if len(thr) < 2: continue
            D = Dper(len(thr))
            for a_, i in enumerate(thr):
                for b_, j in enumerate(thr):
                    if a_ != b_:
                        B = 1j * D[a_, b_] * O[wid[i], wid[j]][s]; key = (i, j)
                        blocks[key] = blocks[key] + B if key in blocks else B
    ii = np.array([k[0] for k in blocks]); jj = np.array([k[1] for k in blocks]); Bs = np.array(list(blocks.values())); del blocks
    r_ = (ii[:, None, None] * d + np.arange(d)[None, :, None]).repeat(d, 2); c_ = (jj[:, None, None] * d + np.arange(d)[None, None, :]).repeat(d, 1)
    A = sp.csr_matrix((Bs.ravel(), (r_.ravel(), c_.ravel())), shape=(n * d, n * d)); del Bs, r_, c_
    Ah.append(((A + A.conj().T) / 2).tocsr().astype(np.complex64 if os.environ.get('FP32') else complex))   # FP32=1 — память вдвое меньше (большие куски)
print('оператор: ненулевых (без спинора толстых) %d   %.0f с' % (sum(a.nnz for a in Ah), time.time() - T0), flush=True)
GTt = [g_.T.copy() for g_ in GT]
def Hmv(v):
    Xv = v.reshape(n * d, dt); return sum(Ah[mu] @ Xv @ GTt[mu] for mu in range(DT)).ravel()
FD = np.complex64 if os.environ.get('FP32') else complex; GTt = [g_.astype(FD) for g_ in GTt]
op = sla.LinearOperator((N, N), matvec=lambda v: Hmv(Hmv(v.astype(FD))), dtype=FD)
w, V = sla.eigsh(op, k=NE, which='SA', ncv=int(os.environ.get('NCV', max(4 * NE, 80))), tol=(1e-5 if os.environ.get('FP32') else 1e-10), maxiter=100000); V = V.astype(complex); o = np.argsort(w); E = np.sqrt(np.clip(w[o], 0, None)); V = V[:, o]
print('низшие |E|: %s   %.0f с' % (' '.join('%.4f' % x for x in E), time.time() - T0), flush=True)
def Umat(eps):
    for rr in range(7):
        for Sx in itertools.combinations(range(6), rr):
            M = np.eye(d, dtype=complex)
            for i in Sx: M = M @ G[i]
            if all(np.allclose(M @ a.conj() @ M.conj().T, eps * a) for a in G): return M
U = Umat(1); G7 = np.eye(d, dtype=complex)
for g_ in G: G7 = G7 @ g_
G7 = G7 / np.sqrt(complex((G7 @ G7)[0, 0])); G7 = (G7 + G7.conj().T) / 2; s7 = 1 if np.allclose(U @ G7.conj() @ U.conj().T, G7) else -1
Xc = None
for rr in range(DT + 1):
    for Sx in itertools.combinations(range(DT), rr):
        M = np.eye(dt, dtype=complex)
        for i in Sx: M = M @ GT[i]
        if all(np.allclose(M @ gm.conj() @ M.conj().T, s7 * gm) for gm in GT): Xc = M; break
    if Xc is not None: break
if Xc is None and DT == 1: Xc = np.ones((1, 1), complex)                             # 1 + 6: C = U, как в `stops10_31`
print('спаривание C = U ⊗ X: найдено %s' % (Xc is not None), flush=True)
UPw = [np.einsum('ab,lbn->lan', U, WS[w_][1].conj()) for w_ in range(NW)]
DL = {}
def pert(fev, Vb):
    M = 0
    for i in range(n):
        f = fev(i)
        if not f.any(): continue
        P = WS[wid[i]][1]; Dl = np.kron(P.reshape(-1, 8).conj().T @ (UPw[wid[i]] * f[:, None, None]).reshape(-1, 8), Xc)
        M = M + Vb[dd * i:dd * i + dd].conj().T @ Dl @ Vb[dd * i:dd * i + dd].conj()
    return la.svdvals(M).max()
for nb in [int(x) for x in os.environ.get('NB', '8,16').split(',')]:
    Vb = V[:, :nb]
    for rule in ('ball', 'sep'):
        rows = []
        for k in range(4):
            rk2 = R2 * TAU ** (-2 * k)
            fev = (lambda i: ((rk2 - S2[i] - y2) > 0).astype(float)) if rule == 'ball' else (lambda i: float(S2[i] < rk2) * (y2 < rk2).astype(float))
            rows.append(pert(fev, Vb))
        r_ = np.array(rows) / rows[0]
        print('низших мод %2d, %-9s: %s (шаги ×%.0f, ×%.0f, ×%.0f)   %.0f с' % (nb, 'шар' if rule == 'ball' else 'раздельно', ' : '.join('%.2e' % x for x in r_), r_[0] / r_[1], r_[1] / r_[2], r_[2] / r_[3], time.time() - T0), flush=True)
print('периодический кусок D + 6: готово   %.0f с' % (time.time() - T0))

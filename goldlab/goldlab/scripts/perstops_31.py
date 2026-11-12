"""Д1/Т1: лестница поколений на периодическом куске D + 6 (D = DTH толстых осей, 1…4) — без края, состояние k = 0 точное (журнал `track31-doc` §276; к §272, §275).
Толстая часть — периодический аппроксимант 3D-среза (как `checks/dirac3p_31`, другая сессия): τ → p/q, точки a + b·p/q с тенью a − b·q/p, период L = q + p²/q, тень в шаре R
(тот же радиус, что у тонкого окна, как в моделях 1 + 6, 2 + 6). Тонкий мир события — метки с |y′|² < R² − |x′|²; перенос по событиям — семейства и перекрытия O (`transport_31`, NLEV = 1).
Спинор 8 ⊗ 2^⌊D/2⌋, толстые Γ₇ ⊗ γ_μ (γ — Клиффорд D осей; D = 4 — спинор 32, наш мир); нить оси μ для оболочки s — события ряда, мир которых содержит s, замкнутая (периодический синк по номеру).
Низшие моды |E| (без края — ветвь k = 0); масса слоя k — первый порядок спаривания C = U ⊗ X на них (X — из произведений γ, C Γ* C† = +Γ для всех); правила глубины: шар и раздельно. Сравнение с оценкой §272 (D = 3: ×343, ×190 / ×39, ×97)."""
import os, sys, time, itertools, math, numpy as np, scipy.linalg as la, scipy.sparse as sp, scipy.sparse.linalg as sla
_D = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, _D); T0 = time.time()
os.environ.setdefault('NLEV', '1')                                                       # NLEV = 2 — семейство + следующий уровень тонкого мира (башня)
src = open(os.path.join(_D, 'transport_31.py'), encoding='utf-8').read(); src = src[:src.index('# цепочка событий')]
g = {'__file__': os.path.join(_D, 'transport_31.py'), '__name__': 'tr'}; exec(compile(src, 'transport_31.py', 'exec'), g)
WS, O, sh, edges, NW, R0, R2, TAU, y2, G = (g[k] for k in ('WS', 'O', 'sh', 'edges', 'NW', 'R0', 'R2', 'TAU', 'y2', 'G'))
p, q = [int(x) for x in os.environ.get('PQ', '5/3').split('/')]; Lp = q + p * p / q; NE = int(os.environ.get('NEIG', '32'))
ax = sorted(set((round(a + b * p / q, 9), round(a - b * q / p, 9)) for a in range(-6 * int(Lp) - 10, 6 * int(Lp) + 10) for b in range(-6 * int(Lp) - 10, 6 * int(Lp) + 10)
                if 0 <= a + b * p / q < Lp - 1e-9 and abs(a - b * q / p) < R0))
x1 = np.array([v[0] for v in ax]); s1 = np.array([v[1] for v in ax])
DT = int(os.environ.get('DTH', '3')); I3 = np.array(np.meshgrid(*[np.arange(len(ax))] * DT, indexing='ij')).reshape(DT, -1).T; S2 = (s1[I3] ** 2).sum(1); keep = S2 < R2; I3, S2 = I3[keep], S2[keep]; X = x1[I3]; n = len(X)
wid = np.array([max(i for i in range(NW) if edges[i] < R2 - r) for r in S2]); d = 8
sys.path.insert(0, os.path.join(_D, '..', '..')); from goldlab.world.threads import gammas
GT = gammas(DT) if DT > 1 else [np.ones((1, 1), complex)]; dt = GT[0].shape[0]
NS_ = np.array([WS[w_][1].shape[2] for w_ in wid]); off = np.concatenate([[0], np.cumsum(NS_)]); NT = int(off[-1]); N = NT * dt
Ed = np.concatenate([WS[w_][0] for w_ in wid])                                            # уровни тонкого мира (нули семейства — 0)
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
    if np.all(NS_ == d):
        ii = np.array([k[0] for k in blocks]); jj = np.array([k[1] for k in blocks]); Bs = np.array(list(blocks.values())); del blocks
        r_ = (ii[:, None, None] * d + np.arange(d)[None, :, None]).repeat(d, 2); c_ = (jj[:, None, None] * d + np.arange(d)[None, None, :]).repeat(d, 1)
        A = sp.csr_matrix((Bs.ravel(), (r_.ravel(), c_.ravel())), shape=(NT, NT)); del Bs, r_, c_
    else:
        R_, C_, V_ = [], [], []
        for (i, j), B in blocks.items():
            a, b = np.meshgrid(np.arange(off[i], off[i + 1]), np.arange(off[j], off[j + 1]), indexing='ij'); R_.append(a.ravel()); C_.append(b.ravel()); V_.append(B.ravel())
        del blocks; A = sp.csr_matrix((np.concatenate(V_), (np.concatenate(R_), np.concatenate(C_))), shape=(NT, NT)); del R_, C_, V_
    Ah.append(((A + A.conj().T) / 2).tocsr().astype(np.complex64 if os.environ.get('FP32') else complex))   # FP32=1 — память вдвое меньше (большие куски)
print('оператор: ненулевых (без спинора толстых) %d   %.0f с' % (sum(a.nnz for a in Ah), time.time() - T0), flush=True)
GTt = [g_.T.copy() for g_ in GT]
def Hmv(v):
    Xv = v.reshape(NT, dt); return (sum(Ah[mu] @ Xv @ GTt[mu] for mu in range(DT)) + Ed[:, None] * Xv).ravel()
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
IDX = [np.where(y2 <= sh[w_] + 1e-9)[0] for w_ in range(NW)]                            # метки мира (память: только они)
PW = [WS[w_][1][IDX[w_]] for w_ in range(NW)]; UPw = [np.einsum('ab,lbn->lan', U, PW[w_].conj()) for w_ in range(NW)]
DL = {}
def pert(fev, Vb):
    M = 0
    for i in range(n):
        f = fev(i)
        if not f.any(): continue
        w_ = wid[i]; P = PW[w_]; Nw = P.shape[2]; fw = f[IDX[w_]]; Dl = np.kron(P.reshape(-1, Nw).conj().T @ (UPw[w_] * fw[:, None, None]).reshape(-1, Nw), Xc)
        sl = slice(off[i] * dt, off[i + 1] * dt); M = M + Vb[sl].conj().T @ Dl @ Vb[sl].conj()
    return la.svdvals(M).max()
for nb in [int(x) for x in os.environ.get('NB', '8,16').split(',')]:
    Vb = V[:, :nb]
    for rule in os.environ.get('RULES', 'ball,sep').split(',') + ['p%s' % x for x in os.environ.get('LPS', '').split(',') if x]:   # tk — глубина только по толстым, tn — только по тонким (§297)          # pP — норма L_P: (|x′|^{2P} + |y′|^{2P})^{1/P} < r_k² (P = 1 — шар, ∞ — раздельно)
        rows = []
        for k in range(4):
            rk2 = R2 * TAU ** (-2 * k)
            if rule == 'ball': fev = lambda i: ((rk2 - S2[i] - y2) > 0).astype(float)
            elif rule == 'sep': fev = lambda i: float(S2[i] < rk2) * (y2 < rk2).astype(float)
            elif rule == 'tk': fev = lambda i: float(S2[i] < rk2) * (y2 < R2 - S2[i]).astype(float)
            elif rule == 'tn': fev = lambda i: (y2 < min(rk2, R2 - S2[i])).astype(float)
            else: P_ = float(rule[1:]); fev = lambda i: ((S2[i] ** P_ + y2 ** P_) ** (1 / P_) < rk2).astype(float)
            rows.append(pert(fev, Vb))
        r_ = np.array(rows) / rows[0]
        print('низших мод %2d, %-9s: %s (шаги ×%.0f, ×%.0f, ×%.0f)   %.0f с' % (nb, {'ball': 'шар', 'sep': 'раздельно', 'tk': 'толст.', 'tn': 'тонк.'}.get(rule, 'L_' + rule[1:]), ' : '.join('%.2e' % x for x in r_), r_[0] / r_[1], r_[1] / r_[2], r_[2] / r_[3], time.time() - T0), flush=True)
print('периодический кусок D + 6: готово   %.0f с' % (time.time() - T0))
if os.environ.get('CH15'):                                                                 # части 10 (U) и 15 (U·J) на мультиплете k = 0: отношение по сортам и по глубине
    J = sum(1j * G[2 * a] @ G[2 * a + 1] / 2 for a in range(3)); nb = int(os.environ.get('NB', '16').split(',')[0]); Vb = V[:, :nb]
    Jb = np.zeros((nb, nb), complex)
    for i in range(n):
        w_ = wid[i]; P = PW[w_]; Nw = P.shape[2]; Jw = np.kron(P.reshape(-1, Nw).conj().T @ np.einsum('ab,lbn->lan', J, P).reshape(-1, Nw), np.eye(dt))
        sl = slice(off[i] * dt, off[i + 1] * dt); Jb += Vb[sl].conj().T @ Jw @ Vb[sl]
    ej, EJ = la.eigh((Jb + Jb.conj().T) / 2); Vj = Vb @ EJ; lep = np.abs(np.abs(ej) - 1.5) < 0.3; qu = np.abs(np.abs(ej) - 0.5) < 0.3
    print('J на мультиплете k = 0: %s' % ' '.join('%+.2f' % x for x in ej), flush=True)
    UJw = [np.einsum('ab,lbn->lan', U @ J, PW[w_].conj()) for w_ in range(NW)]
    for rule in ('ball', 'sep'):
        for k in range(3):
            rk2 = R2 * TAU ** (-2 * k); Ms = []
            for UPx in (UPw, UJw):
                M = 0
                for i in range(n):
                    f = ((rk2 - S2[i] - y2) > 0).astype(float) if rule == 'ball' else float(S2[i] < rk2) * (y2 < rk2).astype(float)
                    if not f.any(): continue
                    w_ = wid[i]; P = PW[w_]; Nw = P.shape[2]; fw = f[IDX[w_]]
                    Dl = np.kron(P.reshape(-1, Nw).conj().T @ (UPx[w_] * fw[:, None, None]).reshape(-1, Nw), Xc); sl = slice(off[i] * dt, off[i + 1] * dt)
                    M = M + Vj[sl].conj().T @ Dl @ Vj[sl].conj()
                Ms.append(M)
            sv = lambda M, m: la.svdvals(M[np.ix_(m, m)]).max() if m.any() else 0.0
            ph = lambda m: np.angle(np.trace(Ms[1][np.ix_(m, m)].conj().T @ Ms[0][np.ix_(m, m)])) if m.any() else 0.0
            print('   %-9s k = %d: часть 10 — лептон %.3e, кварк %.3e; часть 15 — лептон %.3e, кварк %.3e; 15/10: лептон %.2f, кварк %.2f; фаза 15 против 10: лептон %+.0f°, кварк %+.0f°' %
                  ('шар' if rule == 'ball' else 'раздельно', k, sv(Ms[0], lep), sv(Ms[0], qu), sv(Ms[1], lep), sv(Ms[1], qu), sv(Ms[1], lep) / max(sv(Ms[0], lep), 1e-300), sv(Ms[1], qu) / max(sv(Ms[0], qu), 1e-300),
                     np.degrees(ph(lep)), np.degrees(ph(qu))), flush=True)

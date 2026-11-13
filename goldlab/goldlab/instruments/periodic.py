"""ПЕРИОДИЧЕСКИЙ КУСОК D + 6 — прибор для лестницы поколений без края (бывшая голова сценария perstops_31, §264–§304; им пользуются perstops_31 и chanstops_31).
Толстая часть — периодический аппроксимант среза (τ → p/q, тень в окне), D = DTH толстых осей; тонкий мир события — instruments.event_worlds; нити по оболочкам — синк-производная
на кольце (Dper); H = Σ_μ A_μ ⊗ γ_μ + уровни тонкого мира. Низшие моды |E| (ветвь k = 0) и спаривание C = U ⊗ X на них — pert(fev, Vb).
build() читает те же переменные окружения, что сценарий (DTH, PQ, NEIG, NLEV, NCV, FP32), печатает ход и возвращает все величины словарём."""
import os, sys, time, itertools, math, numpy as np, scipy.linalg as la, scipy.sparse as sp, scipy.sparse.linalg as sla
from goldlab.instruments.event_worlds import states, overlaps, sh, edges, NW, R0, R2, TAU, y2, G
from goldlab.world.threads import gammas

def build(T0=None):
    T0 = time.time() if T0 is None else T0
    os.environ.setdefault('NLEV', '1')                                                       # NLEV = 2 — семейство + следующий уровень тонкого мира (башня)
    WS = states(int(os.environ['NLEV'])); print('состояния миров (NLEV = %d): %s   %.0f с' % (int(os.environ['NLEV']), ' '.join('%d' % len(w[0]) for w in WS), time.time() - T0), flush=True)
    O = overlaps(WS)
    p, q = [int(x) for x in os.environ.get('PQ', '5/3').split('/')]; Lp = q + p * p / q; NE = int(os.environ.get('NEIG', '32'))
    ax = sorted(set((round(a + b * p / q, 9), round(a - b * q / p, 9)) for a in range(-6 * int(Lp) - 10, 6 * int(Lp) + 10) for b in range(-6 * int(Lp) - 10, 6 * int(Lp) + 10)
                    if 0 <= a + b * p / q < Lp - 1e-9 and abs(a - b * q / p) < R0))
    x1 = np.array([v[0] for v in ax]); s1 = np.array([v[1] for v in ax])
    DT = int(os.environ.get('DTH', '3')); I3 = np.array(np.meshgrid(*[np.arange(len(ax))] * DT, indexing='ij')).reshape(DT, -1).T; S2 = (s1[I3] ** 2).sum(1); keep = S2 < R2; I3, S2 = I3[keep], S2[keep]; X = x1[I3]; n = len(X)
    wid = np.array([max(i for i in range(NW) if edges[i] < R2 - r) for r in S2]); d = 8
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
    w, V = sla.eigsh(op, k=NE, which='SA', ncv=int(os.environ.get('NCV', max(4 * NE, 80))), tol=(1e-5 if os.environ.get('FP32') else 1e-10), maxiter=100000); V = V.astype(complex); o = np.argsort(w); E = np.sqrt(np.clip(w[o], 0, None)); V = V[:, o]; V = np.linalg.qr(V)[0]   # ARPACK в вырожденном нуле отдаёт неортогональные векторы (§488) — ортонормировка по порядку |E| сохраняет каждое собственное подпространство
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
    out = dict(locals()); out.update(sh=sh, edges=edges, NW=NW, R0=R0, R2=R2, TAU=TAU, y2=y2, G=G); return out
